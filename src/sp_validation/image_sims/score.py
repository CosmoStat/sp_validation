"""Multiplicative and additive shear bias scoring for five-band UNIONS image simulations.

Computes ``m`` and ``c`` via :func:`sp_validation.response.shear_bias` with
``across=True`` (``R_across / (1 + g^2)``) and the 4-simulation mean response
variant, under both the survey's own mask/weight config
(``config/calibration/mask_per_image_detection_im_sim.yaml``) and an unweighted
``S/N > 10`` control (plus, when ``z`` was fitted, the survey's weights with
the lower S/N cut on the other choice of bands).

Every tile is clipped to its own ``0.5 deg x 0.5 deg`` cell in RA and Dec,
masked around simulated stars (:func:`apply_star_mask`) and bright-star bodies
(``MASK_NATIVE & 2 == 0``), and grouped into 5' cells (6 x 6 per tile) so both
delete-one-pair and delete-one-5'-cell jackknife errors are computed from one
accumulation pass. Supports global scoring, splits by true magnitude, true
redshift, measured r-band S/N (``NGMIX_SNR_R`` where z was fitted), and r-band
depth, as well as paired ``--against`` run differences. ``--r-limit`` scores the
galaxies brighter than a measured r magnitude, taken on each metacal image as the
3x2pt takes it for its sources.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np
import yaml
from astropy.wcs import WCS
from scipy.spatial import cKDTree

from .. import response
from ..full_area_3x2pt import (
    DEFAULT_FIVEBAND_BIN_EDGES,
    METACAL_STEP,
    _assign_bins_fiveband_branch,
)
from ..sample import pipeline
from .truth import apply_star_light_mask, apply_star_mask, match_truth

SHEARS = ("1p2z", "1m2z", "1z2p", "1z2m")
G_DEFAULT = 0.025
R_LIMIT_DEFAULT = 24.5
MIN_STEP_SHARE = 0.002
MIN_CELL_COUNT = 500
BINS = dict(
    photoz=DEFAULT_FIVEBAND_BIN_EDGES,
    magnitude=(18.0, 22.0, 23.0, 23.75, 26.0),
    redshift=DEFAULT_FIVEBAND_BIN_EDGES,
    snr=(7.0, 10.0, 15.0, 30.0, 500.0),
)
TRUTH_COL = dict(magnitude="gal_MAG", redshift="gal_Z")
DEPTH_GRID = np.mgrid[-14.5:15, -14.5:15] / 60.0  # one arcminute over a 0.5 deg tile
CELLS = 6  # jackknife cells along a tile's side (5' each)

ROOT = Path(response.__file__).resolve().parents[2]
DEFAULT_MASK_CONFIG = ROOT / "config/calibration/mask_per_image_detection_im_sim.yaml"
PLAIN_METACAL = dict(
    gal_snr="NGMIX_SNR",
    gal_snr_min=10,
    gal_snr_max=500,
    gal_rel_size_min=0.4,
    gal_rel_size_max=9,
    gal_size_corr_ell=False,
    weight_scheme="des",
    des_num_bins=1,
)
SURVEY_LABEL = "survey cuts and weights"
PLAIN_LABEL = "S/N > 10, equal weights"
BOTH_LABEL = "survey cuts and weights, lower S/N cut on r and z together"
R_LABEL = "survey cuts and weights, lower S/N cut on r alone"
SNR_CUT_FACTORS = tuple(float(f) for f in np.round(np.arange(0.94, 1.061, 0.01), 3))
SNR_CUT_KEY = "m (13 S/N cuts)"

FORMAT = {
    "response, across": (1, "", 4),
    "response, 4-sim mean": (1, "", 4),
    "galaxies": (1, "", 0),
    "mean S/N": (1, "", 2),
    "PSF leakage 1": (1, "", 4),
    "PSF leakage 2": (1, "", 4),
    "shear information": (1, "", 0),
}


def load_selection(mask_config: str | Path | None = None) -> dict[str, Any]:
    """Load the image-simulation selection/mask YAML (defaults to per-image detection config)."""
    path = Path(mask_config) if mask_config is not None else DEFAULT_MASK_CONFIG
    if not path.is_absolute() and not path.is_file():
        path = ROOT / path
    return yaml.safe_load(path.read_text())


def samples_for(
    by: str,
    split: float | None = None,
    *,
    z_bin_edges: Sequence[float] | None = None,
) -> list[tuple[str, list[tuple[str, float, float]]]]:
    """Return ``[(name, [(quantity, low, high), ...])]``: ``all``, then each bin of ``by``."""
    edges_map = dict(BINS)
    if z_bin_edges is not None:
        custom = tuple(float(e) for e in z_bin_edges)
        edges_map["redshift"] = custom
        edges_map["photoz"] = custom

    def _bins(q: str) -> list[tuple[str, float, float]]:
        e = edges_map[q]
        return [(q, lo, hi) for lo, hi in zip(e, e[1:], strict=False)]

    def _fmt(q: str, lo: float, hi: float) -> str:
        return f"{q} {lo:.3f}-{hi:.3f}" if q == "photoz" else f"{q} {lo:.2f}-{hi:.2f}"

    if by != "depth":
        return [
            ("all", []),
            *((_fmt(q, lo, hi), [(q, lo, hi)]) for q, lo, hi in _bins(by)),
        ]
    halves = [("shallow", ("depth", -np.inf, split)), ("deep", ("depth", split, np.inf))]
    return [
        ("all", []),
        *((f"depth {h}", [c]) for h, c in halves),
        *(
            (f"depth {h}, redshift {lo:.2f}-{hi:.2f}", [c, (q, lo, hi)])
            for h, c in halves
            for q, lo, hi in _bins("redshift")
        ),
    ]


def tile_depth(
    ra: np.ndarray, dec: np.ndarray, cfg: dict[str, Any], tile: str
) -> np.ndarray:
    """r-band depth: ``1.25 log10`` of the summed ``1/rms^2`` of covering CCDs."""
    ivar = np.zeros(np.shape(ra))
    for exp in cfg["tile_exposures"][tile]:
        for box, rms in zip(
            np.array(cfg["exposure_corners"][exp]).reshape(-1, 4, 2),
            cfg["rms"][exp],
            strict=True,
        ):
            (r0, d0), (r1, d1) = box.min(0), box.max(0)
            ivar += ((ra > r0) & (ra < r1) & (dec > d0) & (dec < d1)) / rms**2
    with np.errstate(divide="ignore"):
        return np.where(ivar > 0, 1.25 * np.log10(ivar), np.nan)


def median_depth(set_dir: Path, tiles: set[str]) -> float:
    """Median r-band depth over the area of ``tiles``, on a 1' grid."""
    found = []
    for path in sorted((set_dir / "blocks").glob("*.json")):
        cfg = json.loads(path.read_text())
        for tile, (ra, dec) in zip(cfg["tiles"], cfg["tile_centres"], strict=True):
            if tile in tiles:
                y, x = DEPTH_GRID
                found.append(
                    tile_depth(ra + x / np.cos(np.radians(dec)), dec + y, cfg, tile).ravel()
                )
    d = np.concatenate(found)
    return float(np.median(d[np.isfinite(d)]))


def other_bands(metacal: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """The label and config of ``metacal`` with its lower S/N cut on the other bands."""
    both = metacal.get("gal_snr_min_band", "r") == "both"
    return (R_LABEL if both else BOTH_LABEL), metacal | dict(
        gal_snr_min_band="r" if both else "both"
    )


def weightings(
    selection: dict[str, Any],
    *,
    with_z: bool = False,
    include_plain: bool = True,
) -> dict[str, tuple[response.Weighting, response.Table]]:
    """Build ``{name: (Weighting, Table)}`` for the survey config, optional plain control, and, with z, the lower S/N cut on the bands the config does not use."""
    survey = response.Weighting.from_config(selection["metacal"])
    survey_table = (
        survey.fixed
        if survey.fixed is not None
        else response.unit_table(survey.edges)._replace(snr=survey.cuts.snr)
    )
    out: dict[str, tuple[response.Weighting, response.Table]] = {
        SURVEY_LABEL: (survey, survey_table)
    }
    if include_plain:
        plain = response.Weighting.from_config(PLAIN_METACAL)
        out[PLAIN_LABEL] = (
            plain,
            response.unit_table(plain.edges)._replace(snr=plain.cuts.snr),
        )
    if with_z:
        label, metacal = other_bands(selection["metacal"])
        other = response.Weighting.from_config(metacal)
        other_table = (
            other.fixed
            if other.fixed is not None
            else response.unit_table(other.edges)._replace(snr=other.cuts.snr)
        )
        out[label] = (other, other_table)
    return out


def snr_cut_weightings(
    selection: dict[str, Any],
    *,
    with_z: bool = False,
    include_plain: bool = True,
) -> dict[tuple[str, float], tuple[response.Weighting, response.Table]]:
    """Off-center (f != 1.0) weightings scaling ``gal_snr_min`` by ``SNR_CUT_FACTORS``."""
    base = selection["metacal"]
    cfgs: list[tuple[str, dict[str, Any], bool]] = [(SURVEY_LABEL, base, False)]
    if include_plain:
        cfgs.append((PLAIN_LABEL, PLAIN_METACAL, True))
    if with_z:
        cfgs.append((*other_bands(base), False))
    out: dict[tuple[str, float], tuple[response.Weighting, response.Table]] = {}
    for name, cfg, unit in cfgs:
        for f in SNR_CUT_FACTORS:
            if f == 1.0:
                continue
            w = response.Weighting.from_config(cfg | {"gal_snr_min": cfg["gal_snr_min"] * f})
            t = (
                response.unit_table(w.edges)._replace(snr=w.cuts.snr)
                if unit or w.fixed is None
                else w.fixed
            )
            out[(name, f)] = (w, t)
    return out


def _sample_uses_snr_scan(conds: Sequence[tuple[str, float, float]]) -> bool:
    return not any(q == "snr" for q, _, _ in conds)


def tangent_plane(ra: float, dec: float) -> WCS:
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval, w.wcs.crpix, w.wcs.cdelt = (
        ["RA---TAN", "DEC--TAN"],
        [ra, dec],
        [1, 1],
        [-1, 1],
    )
    return w


def in_tile(ra: np.ndarray, dec: np.ndarray, centre: Sequence[float]) -> np.ndarray:
    """Whether each ``(RA, Dec)`` lies inside this tile's own ``0.5 deg x 0.5 deg`` cell."""
    dra = ((np.asarray(ra) - centre[0] + 180.0) % 360.0 - 180.0) * np.cos(
        np.radians(centre[1])
    )
    ddec = np.asarray(dec) - centre[1]
    return (dra >= -0.25) & (dra < 0.25) & (ddec >= -0.25) & (ddec < 0.25)


def snr_r(rows: dict[str, np.ndarray], suffix: str) -> np.ndarray:
    """r-band S/N of one metacal branch (``NGMIX_SNR_R`` where z was fitted, else ``NGMIX_SNR``)."""
    col = f"NGMIX_SNR_R_{suffix}"
    return rows[col] if col in rows else rows[f"NGMIX_SNR_{suffix}"]


def read_tile_catalogue(path: str | Path) -> dict[str, np.ndarray]:
    """Read 1D columns of a ShapePipe ``final_cat-<tile>.hdf5``, dropping ``PRIMARY`` for uniform tile borders."""
    with h5py.File(path) as f:
        rows = {k: f[k][:] for k in f if f[k].ndim == 1}
    rows.pop("PRIMARY", None)
    return rows


def _ensure_per_image_photometry(rows: dict[str, np.ndarray], path: str | Path) -> None:
    """Attach sibling ``aperture_phot-<tile>.parquet`` if ``rows`` lacks per-image photometry."""
    from ..nz import inputs as nz_inputs

    if not nz_inputs.of_each_image(rows):
        beside = Path(path).name.replace("final_cat", "aperture_phot")
        ap_path = Path(path).with_name(beside).with_suffix(".parquet")
        if not ap_path.is_file():
            raise FileNotFoundError(
                f"{path} lacks per-image photometry (Z_PHOT_NOSHEAR) and sibling "
                f"{ap_path} does not exist"
            )
        nz_inputs.add_photometry_beside(rows, ap_path)


def cut_on_r(rows: dict[str, np.ndarray], path: str | Path, limit: float) -> None:
    """Flag, on each metacal image, the rows whose r magnitude there is not below ``limit``."""
    from ..nz import inputs as nz_inputs

    _ensure_per_image_photometry(rows, path)
    nz_inputs.cut_on_r(rows, limit)


def _simulated_star_keep(
    set_dir: Path,
    block: str,
    ra: np.ndarray,
    dec: np.ndarray,
    truth: Any,
    *,
    star_mask: str,
    star_light: bool,
) -> np.ndarray:
    """Star-body (``bright_stars`` + ``truth``) and faint-star-light (``gaia_stars``) keep mask."""
    n = len(ra)
    keep = np.ones(n, dtype=bool)
    if star_mask and star_mask != "none":
        bright_path = set_dir / "bright_stars" / f"{block}.npz"
        if not bright_path.is_file():
            raise FileNotFoundError(
                f"star_mask={star_mask!r} requires bright-star catalogue {bright_path} "
                "(pass star_mask='none' to opt out explicitly)"
            )
        bright = np.load(bright_path)
        b_ra = np.asarray(
            bright["ra"] if "ra" in bright.files else bright["star_ra"], dtype=float
        )
        b_dec = np.asarray(
            bright["dec"] if "dec" in bright.files else bright["star_dec"], dtype=float
        )
        b_mag = np.asarray(bright["star_r"], dtype=float)

        sky = tangent_plane(*truth["centre"])
        f_x = np.asarray(truth["star_X"], dtype=float)
        f_y = np.asarray(truth["star_Y"], dtype=float)
        f_mag = np.asarray(truth["star_MAG"], dtype=float)
        if len(f_x):
            f_ra, f_dec = sky.all_pix2world(np.stack([f_x, f_y], 1) / 3600.0, 0).T
        else:
            f_ra, f_dec = np.empty(0, dtype=float), np.empty(0, dtype=float)

        if len(b_mag) == 0 and len(f_mag) == 0:
            raise ValueError(
                f"star_mask={star_mask!r} requested for block {block!r}, "
                "but neither bright_stars nor truth contains any stars"
            )
        all_ra = np.concatenate([b_ra, f_ra])
        all_dec = np.concatenate([b_dec, f_dec])
        all_mag = np.concatenate([b_mag, f_mag])
        keep &= apply_star_mask(ra, dec, all_ra, all_dec, all_mag, star_mask=star_mask)

    if star_light:
        gaia_path = set_dir / "gaia" / block / "gaia_stars.npz"
        if not gaia_path.is_file():
            fallback = set_dir / "gaia_stars.npz"
            if fallback.is_file():
                gaia_path = fallback
            else:
                raise FileNotFoundError(
                    f"star_light=True requires Gaia star catalogue {gaia_path} "
                    "(pass star_light=False / --no-star-light to opt out explicitly)"
                )
        gaia = np.load(gaia_path)
        keep &= apply_star_light_mask(
            ra, dec, gaia["ra"], gaia["dec"], gaia["phot_g_mean_mag"]
        )
    return keep


def _response_cell_spec(
    selection: dict[str, Any], response_cells: bool
) -> tuple[tuple[float, ...], tuple[float, ...], int, tuple[int, ...]]:
    """Return ``(seeing_edges, psf_ratio_edges, n_steps, fallback_widths)``."""
    metacal = selection.get("metacal", {})
    if not response_cells or not metacal.get("seeing_edges"):
        return (), (), 0, ()
    seeing_edges = tuple(float(x) for x in metacal["seeing_edges"])
    psf_ratio_edges = tuple(float(x) for x in metacal.get("psf_ratio_edges", ()))
    n_r = len(seeing_edges) + 1
    if psf_ratio_edges:
        n_q = len(psf_ratio_edges) + 1
        return seeing_edges, psf_ratio_edges, n_r * n_q * response.N_BAND_SETS, (1, n_r, n_r * n_q)
    return seeing_edges, (), n_r, (1,)


def discover_tasks(
    set_dir: Path,
    run_dir: Path,
    *,
    pairs: Sequence[str] | None = None,
    shears: Sequence[str] = SHEARS,
) -> list[tuple[str, list[str], str]]:
    """Return ``(block, pair_tiles, shear)`` in deterministic block order."""
    out: list[tuple[str, list[str]]] = []
    pair_filter = set(pairs) if pairs is not None else None
    for block in sorted((set_dir / "blocks").glob("*.json")):
        if pair_filter is not None and block.stem not in pair_filter:
            continue
        tiles = json.loads(block.read_text())["tiles"]
        out += [(block.stem, tiles[i : i + 2]) for i in range(0, len(tiles), 2)]
    run_json = run_dir / "run.json"
    limit = json.loads(run_json.read_text()).get("tiles") if run_json.is_file() else None
    if limit and pair_filter is None:
        out = out[: limit // 2]
    return [(b, t, s) for b, t in out for s in shears]


def task_outdir(run_dir: Path, task: tuple[str, list[str], str]) -> Path:
    block, tiles, shear = task
    return run_dir / "out" / f"{block}_{tiles[0]}_{shear}"


def finished_tiles(
    set_dir: Path,
    run_dir: Path,
    *,
    pairs: Sequence[str] | None = None,
    shears: Sequence[str] = SHEARS,
) -> set[str]:
    """Tiles whose every shear job has finished (``COMPLETE.json`` present)."""
    ok: dict[str, bool] = {}
    for task in discover_tasks(set_dir, run_dir, pairs=pairs, shears=shears):
        done = (task_outdir(run_dir, task) / "COMPLETE.json").exists()
        for t in task[1]:
            ok[t] = ok.get(t, True) and done
    return {t for t, v in ok.items() if v}


def run_fits_z(
    set_dir: Path,
    run_dir: Path,
    tiles: Sequence[str],
    *,
    pairs: Sequence[str] | None = None,
    shears: Sequence[str] = SHEARS,
) -> bool:
    """Detect whether a run fitted Subaru ``z`` (from config or HDF5 ``NGMIX_SNR_R_NOSHEAR``)."""
    cfg_path = run_dir / "config.yaml"
    if cfg_path.is_file():
        cfg = yaml.safe_load(cfg_path.read_text()) or {}
        if cfg.get("hsc_z_dir") and cfg.get("hsc_z_fit", True):
            return True
    for task in discover_tasks(set_dir, run_dir, pairs=pairs, shears=shears):
        _, pair_tiles, _ = task
        for t in pair_tiles:
            if t in tiles:
                cat = task_outdir(run_dir, task) / f"products/tiles/{t[:2]}/{t}/final_cat-{t}.hdf5"
                if cat.is_file():
                    with h5py.File(cat) as f:
                        return "NGMIX_SNR_R_NOSHEAR" in f
    return False


def _locate_uninjected_catalogue(uninjected_dir: Path, block: str, tile: str) -> Path:
    """Locate the uninjected ``final_cat-<tile>.hdf5`` for ``(block, tile)``."""
    rel = Path("tiles") / tile[:2] / tile / f"final_cat-{tile}.hdf5"
    candidates = [
        uninjected_dir / block / "products" / rel,
        uninjected_dir / block / rel,
        uninjected_dir / f"{block}_{tile}_uninjected" / "products" / rel,
        uninjected_dir / "products" / rel,
        uninjected_dir / rel,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Uninjected catalogue for tile {tile} (block {block}) not found under {uninjected_dir}"
    )


def _accumulate_one(job: tuple) -> tuple[str, str, str, dict[tuple[str, str], Any]]:
    """Accumulate cell-grouped response sums, survey response-cell sums, and PSF/SNR moments."""
    (
        set_dir,
        block,
        tile,
        shear,
        cat_path,
        tiles,
        by,
        with_z,
        split,
        selection,
        z_bin_edges,
        z_match,
        include_plain,
        star_mask,
        star_light,
        scan_cuts,
        r_limit,
        matched_only,
        uninjected_dir,
        exclude_radius_arcsec,
        response_cells,
    ) = job
    rows = read_tile_catalogue(cat_path)
    truth = np.load(set_dir / f"truth/{block}.npz")
    cfg = json.loads((set_dir / f"blocks/{block}.json").read_text())
    derived, kept = pipeline.preselect(rows, selection, tiles)
    if r_limit is not None or by == "photoz":
        _ensure_per_image_photometry(rows, cat_path)
    if r_limit is not None:
        cut_on_r(rows, cat_path, r_limit)

    sky = tangent_plane(*truth["centre"])

    def radec(x, y):
        return sky.all_pix2world(
            np.stack([truth[x], truth[y]], 1).astype(float) / 3600.0, 0
        ).T

    centre = cfg["tile_centres"][cfg["tiles"].index(tile)]
    star_keep = _simulated_star_keep(
        set_dir,
        block,
        derived["RA"],
        derived["Dec"],
        truth,
        star_mask=star_mask,
        star_light=star_light,
    )
    has_survey_star_mask = any(
        c.get("col_name") == "MASK_4_Stars" for c in selection.get("dat", ())
    )
    native_keep = (
        np.ones(len(derived["RA"]), dtype=bool)
        if has_survey_star_mask
        else ((rows["MASK_NATIVE"] & 2) == 0)
    )
    keep = (
        kept[-1]
        & in_tile(derived["RA"], derived["Dec"], centre)
        & star_keep
        & native_keep
    )

    xy = tangent_plane(*centre).all_world2pix(
        np.stack([derived["RA"], derived["Dec"]], 1), 0
    )
    i, j = np.clip((xy + 0.25) * 2 * CELLS, 0, CELLS - 1).astype(int).T
    local_cell = i * CELLS + j
    cell = tiles.index(tile) * CELLS**2 + local_cell

    stratum = "r" + "".join(
        b.lower() for b in "GZ" if np.any(rows.get(f"NGMIX_HSC_{b}_NOSHEAR", False))
    )

    tile_plane = tangent_plane(*centre)
    uninjected_tree: cKDTree | None = None
    if uninjected_dir is not None and exclude_radius_arcsec > 0.0:
        u_path = _locate_uninjected_catalogue(Path(uninjected_dir), block, tile)
        with h5py.File(u_path, "r") as uf:
            u_ra = uf["RA"][:] if "RA" in uf else uf["XWIN_WORLD"][:]
            u_dec = uf["DEC"][:] if "DEC" in uf else uf["YWIN_WORLD"][:]
        ok_u = np.isfinite(u_ra) & np.isfinite(u_dec)
        if np.any(ok_u):
            u_xy = tile_plane.all_world2pix(
                np.column_stack([u_ra[ok_u], u_dec[ok_u]]), 0
            ) * 3600.0
            uninjected_tree = cKDTree(u_xy)

    def galaxies(q: str) -> np.ndarray:
        g = np.array(
            [
                *radec(f"gal_X_{shear}", f"gal_Y_{shear}"),
                truth[TRUTH_COL[q]],
                10.0 ** (-0.4 * (truth["gal_MAG"] - 30.0)),
            ]
        )
        if matched_only and "gal_SLICE" in truth:
            g = g[:, truth["gal_SLICE"] == 1]  # a twin's truth holds its sky too
        g = g[:, (np.abs(tile_plane.all_world2pix(g[:2].T, 0)) < 0.3).all(1)]
        if uninjected_tree is not None and g.shape[1] > 0:
            g_xy = tile_plane.all_world2pix(g[:2].T, 0) * 3600.0
            dist_as, _ = uninjected_tree.query(g_xy)
            g = g[:, dist_as > exclude_radius_arcsec]
        return g

    wanted = samples_for(by, split, z_bin_edges=z_bin_edges)
    per_image = "NGMIX_SLOT" in rows
    match_key = f"z_{z_match}"
    needed_q = {c[0] for _, conds in wanted for c in conds}
    if matched_only:
        needed_q.add("magnitude")
    photoz_edges = tuple(float(e) for e in z_bin_edges) if z_bin_edges is not None else BINS["photoz"]
    value: dict[str, dict[str, np.ndarray]] = {q: {} for q in needed_q}
    for b, s in response.SUFFIX.items():
        at = (
            (rows[f"NGMIX_RA_{s}"], rows[f"NGMIX_DEC_{s}"])
            if per_image
            else (derived["RA"], derived["Dec"])
        )
        seen = keep & np.isfinite(at[0]) & np.isfinite(at[1])
        for q, v in value.items():
            if q == "snr":
                v[b] = snr_r(rows, s)
            elif q == "depth":
                v[b] = tile_depth(at[0], at[1], cfg, tile)
            elif q == "photoz":
                v[b] = _assign_bins_fiveband_branch(rows, b, photoz_edges)
            elif per_image or not v:
                v[b] = np.full(len(keep), np.nan)
                v[b][seen] = match_truth(at[0][seen], at[1][seen], *galaxies(q))[match_key]
            else:
                v[b] = v["ns"]

    sample_cuts: dict[str, dict[str, np.ndarray]] = {}
    photoz_idx = {
        (lo, hi): idx
        for idx, (lo, hi) in enumerate(zip(photoz_edges, photoz_edges[1:], strict=False))
    }
    for sample, conds in wanted:
        cut = dict(rows)
        for b, s in response.SUFFIX.items():
            inside = np.isfinite(value["magnitude"][b]) if matched_only else np.ones(len(keep), bool)
            for q, lo, hi in conds:
                if q == "photoz":
                    inside &= value[q][b] == photoz_idx[(lo, hi)]
                else:
                    inside &= (value[q][b] >= lo) & (value[q][b] < hi)
            cut[f"NGMIX_FLAGS_{s}"] = np.where(inside, rows[f"NGMIX_FLAGS_{s}"], 1)
        sample_cuts[sample] = cut

    seeing_edges, psf_ratio_edges, n_steps, _ = _response_cell_spec(selection, response_cells)
    step_by_br: list[np.ndarray] | None = None
    if n_steps > 0:
        t_psf = np.asarray(derived["T_PSF"], dtype=np.float64)
        tile_use_eff = bool(psf_ratio_edges) and pipeline.has_effective_psf(rows)
        step_by_br = [
            response.seeing_step(
                t_psf,
                seeing_edges,
                response.effective_psf_area(rows, branch=br) if tile_use_eff else None,
                psf_ratio_edges if tile_use_eff else None,
                response.hsc_bands(rows, branch=br) if tile_use_eff else None,
            ).astype(np.int16)
            for br in response.BRANCHES
        ]

    out: dict[tuple[Any, str], Any] = {}
    n_cells_total = len(tiles) * CELLS**2
    n_local = CELLS**2
    for name, (weighting, table) in weightings(
        selection, with_z=with_z, include_plain=include_plain
    ).items():
        use_cells = step_by_br is not None and name != PLAIN_LABEL
        for sample, _ in wanted:
            sc = sample_cuts[sample]
            out[name, sample] = weighting.accumulate(sc, preselection=keep, groups=cell)
            if use_cells:
                sw_c = np.zeros((n_local, n_steps, 5), dtype=np.float64)
                swe1_c = np.zeros_like(sw_c)
                swe2_c = np.zeros_like(sw_c)
                cnt_c = np.zeros((n_local, n_steps), dtype=np.int32)
                for br_idx, br in enumerate(response.BRANCHES):
                    bc = weighting.branch(sc, br)
                    m = keep & response.select(bc, weighting.cuts)
                    if not np.any(m):
                        continue
                    w_b = table.evaluate(bc["snr"][m], bc["size"][m]).astype(np.float64)
                    e1_b = np.nan_to_num(np.asarray(bc["g1"][m], dtype=np.float64))
                    e2_b = np.nan_to_num(np.asarray(bc["g2"][m], dtype=np.float64))
                    idx_cs = local_cell[m] * n_steps + step_by_br[br_idx][m]
                    sw_c[:, :, br_idx] = np.bincount(
                        idx_cs, weights=w_b, minlength=n_local * n_steps
                    ).reshape(n_local, n_steps)
                    swe1_c[:, :, br_idx] = np.bincount(
                        idx_cs, weights=w_b * e1_b, minlength=n_local * n_steps
                    ).reshape(n_local, n_steps)
                    swe2_c[:, :, br_idx] = np.bincount(
                        idx_cs, weights=w_b * e2_b, minlength=n_local * n_steps
                    ).reshape(n_local, n_steps)
                    if br_idx == 0:
                        cnt_c = np.bincount(idx_cs, minlength=n_local * n_steps).astype(
                            np.int32
                        ).reshape(n_local, n_steps)
                out[(name, "cells"), sample] = (sw_c, swe1_c, swe2_c, cnt_c)
        c = weighting.branch(rows, "ns")
        on = keep & response.select(c, weighting.cuts)
        w = table.evaluate(c["snr"][on], c["size"][on])
        e = np.stack([c["g1"], c["g2"]])[:, on]
        p = np.stack([derived["e1_PSF"], derived["e2_PSF"]])[:, on]
        terms = [np.ones(len(w)), *e, *p, *(e * p), *(p * p)]
        out[name, "psf"] = np.stack(
            [np.bincount(cell[on], w * t, n_cells_total) for t in terms], 1
        )
        out[name, "snr"] = np.stack(
            [
                np.bincount(cell[on], t, n_cells_total)
                for t in (np.ones(len(w)), c["snr"][on], (w * e[0]) ** 2 + (w * e[1]) ** 2)
            ],
            1,
        )
    if scan_cuts:
        for (name, f), (weighting, _) in snr_cut_weightings(
            selection, with_z=with_z, include_plain=include_plain
        ).items():
            for sample, conds in wanted:
                if _sample_uses_snr_scan(conds):
                    out[(name, f), sample] = weighting.accumulate(
                        sample_cuts[sample], preselection=keep, groups=cell
                    )
    return tile, shear, stratum, out


def _r_joint_vec(sw: np.ndarray, swe1: np.ndarray, swe2: np.ndarray) -> np.ndarray:
    """Vectorized 2x2 joint metacal response ``(..., 2, 2)`` from ``(..., 5)`` branch sums."""
    with np.errstate(divide="ignore", invalid="ignore"):
        m1 = swe1 / sw
        m2 = swe2 / sw
    inv_2h = 1.0 / (2.0 * METACAL_STEP)
    r = np.empty((*sw.shape[:-1], 2, 2), dtype=np.float64)
    r[..., 0, 0] = (m1[..., 1] - m1[..., 2]) * inv_2h
    r[..., 0, 1] = (m1[..., 3] - m1[..., 4]) * inv_2h
    r[..., 1, 0] = (m2[..., 1] - m2[..., 2]) * inv_2h
    r[..., 1, 1] = (m2[..., 3] - m2[..., 4]) * inv_2h
    bad = np.any(sw[..., 1:] <= 0, axis=-1)
    r[bad] = np.nan
    return r


def _solve_2x2_comp(r: np.ndarray, e1: np.ndarray, e2: np.ndarray, comp: int) -> np.ndarray:
    """Component ``comp`` (0 or 1) of ``R^-1 @ [e1, e2]`` for batched ``(..., 2, 2)`` matrices."""
    det = r[..., 0, 0] * r[..., 1, 1] - r[..., 0, 1] * r[..., 1, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        if comp == 0:
            return (r[..., 1, 1] * e1 - r[..., 0, 1] * e2) / det
        return (-r[..., 1, 0] * e1 + r[..., 0, 0] * e2) / det


def _fallback_groups_for_stratum(
    tot_sw: np.ndarray,
    tot_swe1: np.ndarray,
    tot_swe2: np.ndarray,
    tot_cnt: np.ndarray,
    widths: Sequence[int],
    g_in: float,
    min_step_share: float,
    min_cell_count: int,
) -> list[slice]:
    """Hierarchical fallback slice per response cell for one stratum, symmetric across shears."""
    n_steps = tot_sw.shape[1]
    mean_cnt = tot_cnt.mean(axis=0)
    total_n = float(mean_cnt.sum())
    thresh = max(min_step_share * total_n, float(min_cell_count))
    groups: list[slice] = []
    for st in range(n_steps):
        chosen = slice(0, n_steps)
        for width in widths:
            grp = slice(st // width * width, (st // width + 1) * width)
            if mean_cnt[grp].sum() < thresh:
                continue
            g_sw = tot_sw[:, grp, :].sum(axis=1)
            if np.any(g_sw[:, 1:] <= 0):
                continue
            g_e1 = tot_swe1[:, grp, :].sum(axis=1)
            g_e2 = tot_swe2[:, grp, :].sum(axis=1)
            r_arm = _r_joint_vec(g_sw, g_e1, g_e2)
            r0 = 0.5 * (r_arm[2] + r_arm[3]) / (1.0 + g_in**2)
            r1 = 0.5 * (r_arm[0] + r_arm[1]) / (1.0 + g_in**2)
            d0 = r0[0, 0] * r0[1, 1] - r0[0, 1] * r0[1, 0]
            d1 = r1[0, 0] * r1[1, 1] - r1[0, 1] * r1[1, 0]
            if np.all(np.isfinite(r0)) and np.all(np.isfinite(r1)) and abs(d0) > 1e-12 and abs(d1) > 1e-12:
                chosen = grp
                break
        groups.append(chosen)
    return groups


def cell_shear_bias(
    tot_sw: np.ndarray,
    tot_swe1: np.ndarray,
    tot_swe2: np.ndarray,
    tot_cnt: np.ndarray,
    widths: Sequence[int],
    *,
    g_in: float = G_DEFAULT,
    min_step_share: float = MIN_STEP_SHARE,
    min_cell_count: int = MIN_CELL_COUNT,
    group_maps: Sequence[Sequence[slice]] | None = None,
) -> tuple[dict[str, float], list[list[slice]]]:
    """Stratified 96-cell shear bias matching ``full_area_3x2pt.py``, with ``across=True``.

    Inputs have shape ``(4, n_strata, n_steps, 5)`` (``tot_cnt`` has ``(4, n_strata, n_steps)``).
    Returns ``({"m", "m1", "c1", "m2", "c2"}, group_maps)``.
    """
    n_strata = tot_sw.shape[1]
    all_sw = tot_sw.sum(axis=(1, 2))
    all_e1 = tot_swe1.sum(axis=(1, 2))
    all_e2 = tot_swe2.sum(axis=(1, 2))
    r_all = _r_joint_vec(all_sw, all_e1, all_e2)
    r_all_across = [
        0.5 * (r_all[2] + r_all[3]) / (1.0 + g_in**2),
        0.5 * (r_all[0] + r_all[1]) / (1.0 + g_in**2),
    ]

    num = np.zeros(4, dtype=np.float64)
    den = np.zeros(4, dtype=np.float64)
    used_maps: list[list[slice]] = []
    for s_idx in range(n_strata):
        if tot_sw[:, s_idx, :, 0].sum() == 0:
            used_maps.append([slice(0, tot_sw.shape[2])] * tot_sw.shape[2])
            continue
        gmap = (
            list(group_maps[s_idx])
            if group_maps is not None
            else _fallback_groups_for_stratum(
                tot_sw[:, s_idx],
                tot_swe1[:, s_idx],
                tot_swe2[:, s_idx],
                tot_cnt[:, s_idx],
                widths,
                g_in,
                min_step_share,
                min_cell_count,
            )
        )
        used_maps.append(gmap)
        uniq: dict[tuple[int, int], int] = {}
        step_u = np.empty(len(gmap), dtype=np.int32)
        for st, sl in enumerate(gmap):
            key = (sl.start, sl.stop)
            if key not in uniq:
                uniq[key] = len(uniq)
            step_u[st] = uniq[key]
        u_slices = [slice(a, b) for a, b in uniq]
        u_sw = np.stack([tot_sw[:, s_idx, sl, :].sum(axis=1) for sl in u_slices], axis=1)
        u_e1 = np.stack([tot_swe1[:, s_idx, sl, :].sum(axis=1) for sl in u_slices], axis=1)
        u_e2 = np.stack([tot_swe2[:, s_idx, sl, :].sum(axis=1) for sl in u_slices], axis=1)
        r_u = _r_joint_vec(u_sw, u_e1, u_e2)
        r_u_across = [
            0.5 * (r_u[2] + r_u[3]) / (1.0 + g_in**2),
            0.5 * (r_u[0] + r_u[1]) / (1.0 + g_in**2),
        ]
        # Sum NOSHEAR e1, e2, w over steps sharing each unique fallback response group
        for u_idx in range(len(u_slices)):
            st_mask = step_u == u_idx
            e1_u = tot_swe1[:, s_idx, st_mask, 0].sum(axis=1)
            e2_u = tot_swe2[:, s_idx, st_mask, 0].sum(axis=1)
            w_u = tot_sw[:, s_idx, st_mask, 0].sum(axis=1)
            for a in range(4):
                comp = a // 2
                r_mat = r_u_across[comp][u_idx]
                det = r_mat[0, 0] * r_mat[1, 1] - r_mat[0, 1] * r_mat[1, 0]
                if not (np.all(np.isfinite(r_mat)) and abs(det) > 1e-12):
                    r_mat = r_all_across[comp]
                num[a] += _solve_2x2_comp(r_mat, e1_u[a], e2_u[a], comp)
                den[a] += w_u[a]

    g = num / den
    m1 = (g[0] - g[1]) / (2.0 * g_in) - 1.0
    c1 = (g[0] + g[1]) / 2.0
    m2 = (g[2] - g[3]) / (2.0 * g_in) - 1.0
    c2 = (g[2] + g[3]) / 2.0
    return dict(m=0.5 * (m1 + m2), m1=float(m1), c1=float(c1), m2=float(m2), c2=float(c2)), used_maps


def _cell_jackknife_5arcmin(
    cell_sw: np.ndarray,
    cell_swe1: np.ndarray,
    cell_swe2: np.ndarray,
    cell_cnt: np.ndarray,
    cell_stratum: np.ndarray,
    n_strata: int,
    widths: Sequence[int],
    *,
    g_in: float = G_DEFAULT,
    min_step_share: float = MIN_STEP_SHARE,
    min_cell_count: int = MIN_CELL_COUNT,
) -> tuple[dict[str, float], np.ndarray]:
    """Full stratified 96-cell shear bias and vectorized delete-one-5'-cell jackknife."""
    n_cells, n_steps = cell_sw.shape[1], cell_sw.shape[2]
    tot_sw = np.zeros((4, n_strata, n_steps, 5), dtype=np.float64)
    tot_swe1 = np.zeros_like(tot_sw)
    tot_swe2 = np.zeros_like(tot_sw)
    tot_cnt = np.zeros((4, n_strata, n_steps), dtype=np.float64)
    for s_idx in range(n_strata):
        m = cell_stratum == s_idx
        if np.any(m):
            tot_sw[:, s_idx] = cell_sw[:, m].sum(axis=1)
            tot_swe1[:, s_idx] = cell_swe1[:, m].sum(axis=1)
            tot_swe2[:, s_idx] = cell_swe2[:, m].sum(axis=1)
            tot_cnt[:, s_idx] = cell_cnt[:, m].sum(axis=1)

    full, group_maps = cell_shear_bias(
        tot_sw,
        tot_swe1,
        tot_swe2,
        tot_cnt,
        widths,
        g_in=g_in,
        min_step_share=min_step_share,
        min_cell_count=min_cell_count,
    )
    keys = ("m", "m1", "c1", "m2", "c2")
    full_vec = np.array([full[k] for k in keys], dtype=np.float64)
    deleted = np.broadcast_to(full_vec, (n_cells, 5)).copy()

    all_sw = tot_sw.sum(axis=(1, 2))
    all_e1 = tot_swe1.sum(axis=(1, 2))
    all_e2 = tot_swe2.sum(axis=(1, 2))
    r_all = _r_joint_vec(all_sw, all_e1, all_e2)
    r_all_ac = [
        0.5 * (r_all[2] + r_all[3]) / (1.0 + g_in**2),
        0.5 * (r_all[0] + r_all[1]) / (1.0 + g_in**2),
    ]

    # Precompute each stratum's full (num, den) contribution so deleting one cell only updates its own stratum.
    strat_num = np.zeros((n_strata, 4), dtype=np.float64)
    strat_den = np.zeros((n_strata, 4), dtype=np.float64)
    strat_info: list[tuple[list[slice], list[np.ndarray]] | None] = []
    for s_idx in range(n_strata):
        if tot_sw[:, s_idx, :, 0].sum() == 0:
            strat_info.append(None)
            continue
        gmap = group_maps[s_idx]
        uniq: dict[tuple[int, int], int] = {}
        step_u = np.empty(n_steps, dtype=np.int32)
        for st, sl in enumerate(gmap):
            key = (sl.start, sl.stop)
            if key not in uniq:
                uniq[key] = len(uniq)
            step_u[st] = uniq[key]
        u_slices = [slice(a, b) for a, b in uniq]
        u_masks = [step_u == u_idx for u_idx in range(len(u_slices))]
        strat_info.append((u_slices, u_masks))
        u_sw = np.stack([tot_sw[:, s_idx, sl, :].sum(axis=1) for sl in u_slices], axis=1)
        u_e1 = np.stack([tot_swe1[:, s_idx, sl, :].sum(axis=1) for sl in u_slices], axis=1)
        u_e2 = np.stack([tot_swe2[:, s_idx, sl, :].sum(axis=1) for sl in u_slices], axis=1)
        r_u = _r_joint_vec(u_sw, u_e1, u_e2)
        r_u_ac = [
            0.5 * (r_u[2] + r_u[3]) / (1.0 + g_in**2),
            0.5 * (r_u[0] + r_u[1]) / (1.0 + g_in**2),
        ]
        for u_idx, mask in enumerate(u_masks):
            e1_u = tot_swe1[:, s_idx, mask, 0].sum(axis=1)
            e2_u = tot_swe2[:, s_idx, mask, 0].sum(axis=1)
            w_u = tot_sw[:, s_idx, mask, 0].sum(axis=1)
            for a in range(4):
                comp = a // 2
                r_mat = r_u_ac[comp][u_idx]
                det = r_mat[0, 0] * r_mat[1, 1] - r_mat[0, 1] * r_mat[1, 0]
                if not (np.all(np.isfinite(r_mat)) and abs(det) > 1e-12):
                    r_mat = r_all_ac[comp]
                strat_num[s_idx, a] += _solve_2x2_comp(r_mat, e1_u[a], e2_u[a], comp)
                strat_den[s_idx, a] += w_u[a]

    tot_num_all = strat_num.sum(axis=0)
    tot_den_all = strat_den.sum(axis=0)
    for s_idx in range(n_strata):
        info = strat_info[s_idx]
        if info is None:
            continue
        idx_cells = np.flatnonzero((cell_stratum == s_idx) & (cell_sw[:, :, :, 0].sum(axis=(0, 2)) > 0))
        if not len(idx_cells):
            continue
        u_slices, u_masks = info
        n_u = len(u_slices)
        g_s = len(idx_cells)
        c_sw = cell_sw[:, idx_cells]
        c_e1 = cell_swe1[:, idx_cells]
        c_e2 = cell_swe2[:, idx_cells]

        del_u_sw = np.empty((4, g_s, n_u, 5), dtype=np.float64)
        del_u_e1 = np.empty_like(del_u_sw)
        del_u_e2 = np.empty_like(del_u_sw)
        del_ns_w = np.empty((4, g_s, n_u), dtype=np.float64)
        del_ns_e1 = np.empty_like(del_ns_w)
        del_ns_e2 = np.empty_like(del_ns_w)
        for u_idx, (sl, mask) in enumerate(zip(u_slices, u_masks, strict=True)):
            del_u_sw[:, :, u_idx, :] = tot_sw[:, s_idx, sl, :].sum(axis=1)[:, None, :] - c_sw[:, :, sl, :].sum(axis=2)
            del_u_e1[:, :, u_idx, :] = tot_swe1[:, s_idx, sl, :].sum(axis=1)[:, None, :] - c_e1[:, :, sl, :].sum(axis=2)
            del_u_e2[:, :, u_idx, :] = tot_swe2[:, s_idx, sl, :].sum(axis=1)[:, None, :] - c_e2[:, :, sl, :].sum(axis=2)
            del_ns_w[:, :, u_idx] = tot_sw[:, s_idx, mask, 0].sum(axis=1)[:, None] - c_sw[:, :, mask, 0].sum(axis=2)
            del_ns_e1[:, :, u_idx] = tot_swe1[:, s_idx, mask, 0].sum(axis=1)[:, None] - c_e1[:, :, mask, 0].sum(axis=2)
            del_ns_e2[:, :, u_idx] = tot_swe2[:, s_idx, mask, 0].sum(axis=1)[:, None] - c_e2[:, :, mask, 0].sum(axis=2)

        r_u = _r_joint_vec(del_u_sw, del_u_e1, del_u_e2)
        r_ac0 = 0.5 * (r_u[2] + r_u[3]) / (1.0 + g_in**2)
        r_ac1 = 0.5 * (r_u[0] + r_u[1]) / (1.0 + g_in**2)
        other_num = tot_num_all - strat_num[s_idx]
        other_den = tot_den_all - strat_den[s_idx]
        g_del = np.empty((4, g_s), dtype=np.float64)
        for a in range(4):
            comp = a // 2
            r_ac = r_ac0 if comp == 0 else r_ac1
            det = r_ac[..., 0, 0] * r_ac[..., 1, 1] - r_ac[..., 0, 1] * r_ac[..., 1, 0]
            bad = ~np.all(np.isfinite(r_ac), axis=(-2, -1)) | (np.abs(det) <= 1e-12)
            if np.any(bad):
                r_ac = np.where(bad[..., None, None], r_all_ac[comp], r_ac)
            s_num = _solve_2x2_comp(r_ac, del_ns_e1[a], del_ns_e2[a], comp).sum(axis=1)
            s_den = del_ns_w[a].sum(axis=1)
            g_del[a] = (other_num[a] + s_num) / (other_den[a] + s_den)
        m1 = (g_del[0] - g_del[1]) / (2.0 * g_in) - 1.0
        c1 = (g_del[0] + g_del[1]) / 2.0
        m2 = (g_del[2] - g_del[3]) / (2.0 * g_in) - 1.0
        c2 = (g_del[2] + g_del[3]) / 2.0
        deleted[idx_cells, 0] = 0.5 * (m1 + m2)
        deleted[idx_cells, 1] = m1
        deleted[idx_cells, 2] = c1
        deleted[idx_cells, 3] = m2
        deleted[idx_cells, 4] = c2
    return full, deleted


def _cell_jackknife_pairs(
    cell_sw: np.ndarray,
    cell_swe1: np.ndarray,
    cell_swe2: np.ndarray,
    cell_cnt: np.ndarray,
    cell_stratum: np.ndarray,
    n_strata: int,
    pair_cells: Sequence[np.ndarray],
    widths: Sequence[int],
    *,
    g_in: float = G_DEFAULT,
    min_step_share: float = MIN_STEP_SHARE,
    min_cell_count: int = MIN_CELL_COUNT,
) -> tuple[dict[str, float], np.ndarray]:
    """Full stratified 96-cell shear bias and delete-one-pair jackknife (re-evaluating fallback)."""
    n_pairs, n_steps = len(pair_cells), cell_sw.shape[2]
    pair_sw = np.zeros((4, n_pairs, n_strata, n_steps, 5), dtype=np.float64)
    pair_swe1 = np.zeros_like(pair_sw)
    pair_swe2 = np.zeros_like(pair_sw)
    pair_cnt = np.zeros((4, n_pairs, n_strata, n_steps), dtype=np.float64)
    for p_idx, c_idx in enumerate(pair_cells):
        cs = cell_stratum[c_idx]
        for s_idx in range(n_strata):
            m = c_idx[cs == s_idx]
            if len(m):
                pair_sw[:, p_idx, s_idx] = cell_sw[:, m].sum(axis=1)
                pair_swe1[:, p_idx, s_idx] = cell_swe1[:, m].sum(axis=1)
                pair_swe2[:, p_idx, s_idx] = cell_swe2[:, m].sum(axis=1)
                pair_cnt[:, p_idx, s_idx] = cell_cnt[:, m].sum(axis=1)

    tot_sw = pair_sw.sum(axis=1)
    tot_swe1 = pair_swe1.sum(axis=1)
    tot_swe2 = pair_swe2.sum(axis=1)
    tot_cnt = pair_cnt.sum(axis=1)
    full, _ = cell_shear_bias(
        tot_sw,
        tot_swe1,
        tot_swe2,
        tot_cnt,
        widths,
        g_in=g_in,
        min_step_share=min_step_share,
        min_cell_count=min_cell_count,
    )
    keys = ("m", "m1", "c1", "m2", "c2")
    full_vec = np.array([full[k] for k in keys], dtype=np.float64)
    deleted = np.full((n_pairs, 5), np.nan, dtype=np.float64)
    occ = pair_sw[:, :, :, :, 0].sum(axis=(0, 2, 3)) > 0
    if occ.sum() < 2:
        return full, deleted
    for p_idx in range(n_pairs):
        if occ[p_idx]:
            d_res, _ = cell_shear_bias(
                tot_sw - pair_sw[:, p_idx],
                tot_swe1 - pair_swe1[:, p_idx],
                tot_swe2 - pair_swe2[:, p_idx],
                tot_cnt - pair_cnt[:, p_idx],
                widths,
                g_in=g_in,
                min_step_share=min_step_share,
                min_cell_count=min_cell_count,
            )
            deleted[p_idx] = [d_res[k] for k in keys]
        else:
            deleted[p_idx] = full_vec
    return full, deleted


def score_numbers(
    sims: Sequence[response.Sums],
    extra: Sequence[np.ndarray] | None,
    table: response.Table,
    *,
    g_in: float = G_DEFAULT,
    across: bool = True,
) -> dict[str, float]:
    """Compute m, c, responses, counts, leakage, S/N, and shear information from the four shear sums."""
    out = response.shear_bias({0: sims[:2], 1: sims[2:]}, g_in, table, across=across)
    est = [response.estimate(s, table) for s in sims]
    shared = np.mean([e["joint"] for e in est], 0)
    g = [np.linalg.solve(shared, e["c_e"]) for e in est]
    quiet = ((g[0] - g[1])[0] + (g[2] - g[3])[1]) / (4.0 * g_in) - 1.0
    out = {"m": (out["m1"] + out["m2"]) / 2.0, "m, one response": quiet} | out
    r_across = (
        est[2]["joint"][0, 0]
        + est[3]["joint"][0, 0]
        + est[0]["joint"][1, 1]
        + est[1]["joint"][1, 1]
    ) / (4.0 * (1.0 + g_in**2))
    r_mean = float(np.trace(shared) / 2.0)
    out |= {
        "response, across": float(r_across),
        "response, 4-sim mean": r_mean,
        "galaxies": sum(e["counts"]["ns"] for e in est) / 4.0,
    }
    if extra is not None:
        psf, snr = extra
        w, e, p, ep, pp = psf[:, :1], psf[:, 1:3], psf[:, 3:5], psf[:, 5:7], psf[:, 7:9]
        alpha = (ep - e * p / w).sum(0) / (pp - p * p / w).sum(0) / r_across
        out |= {
            "PSF leakage 1": float(alpha[0]),
            "PSF leakage 2": float(alpha[1]),
            "mean S/N": float(snr[:, 1].sum() / snr[:, 0].sum()),
            "shear information": float((r_across * w.sum()) ** 2 / (snr[:, 2].sum() / 2.0) / 4.0),
        }
    return out


def score_sums(
    sums: dict[str, response.Sums],
    extra: Sequence[np.ndarray] | None,
    table: response.Table,
    *,
    shears: Sequence[str] = SHEARS,
    g_in: float = G_DEFAULT,
    across: bool = True,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Return ``(full_numbers, deleted_array, occupied_mask)`` for delete-one-group jackknife."""
    sims = [sums[s] for s in shears]
    full = score_numbers(
        [s.total() for s in sims],
        None if extra is None else [x.sum(1) for x in extra],
        table,
        g_in=g_in,
        across=across,
    )
    occupied = sum(s.arrays["count"].sum((0, 2)) for s in sims) > 0
    if occupied.sum() < 2:
        return full, np.full((len(occupied), len(full)), np.nan), occupied
    deleted = []
    for k, left in enumerate(zip(*(s.deletions() for s in sims), strict=True)):
        if occupied[k]:
            deleted.append(
                [
                    *score_numbers(
                        left,
                        None if extra is None else [x.sum(1) - x[:, k] for x in extra],
                        table,
                        g_in=g_in,
                        across=across,
                    ).values()
                ]
            )
        else:
            deleted.append([*full.values()])
    return full, np.array(deleted), occupied


def jackknife_error(deleted: np.ndarray, used: np.ndarray) -> np.ndarray:
    d, n = deleted[used], int(used.sum())
    if n < 2:
        return np.full(deleted.shape[1], np.nan)
    return np.sqrt((n - 1) / n * ((d - d.mean(0)) ** 2).sum(0))


def _jackknife_error_1d(deleted: np.ndarray, used: np.ndarray) -> float:
    d, n = deleted[used], int(used.sum())
    if n < 2:
        return float("nan")
    return float(np.sqrt((n - 1) / n * ((d - d.mean()) ** 2).sum()))


def average_m_cuts(
    cut_results: Sequence[dict[float, tuple[tuple[dict[str, float], np.ndarray, np.ndarray], tuple[dict[str, float], np.ndarray, np.ndarray]]]],
) -> list[tuple[float, float, float]]:
    """Average ``m`` and its cell/pair jackknife replicates across ``SNR_CUT_FACTORS`` per run (plus paired difference)."""
    runs_avg = []
    for by_f in cut_results:
        ms, dcs, dps = [], [], []
        for f in SNR_CUT_FACTORS:
            (full, dc, _), (_, dp, _) = by_f[f]
            key = "m, global response" if "m, global response" in full else "m"
            im = list(full).index(key)
            ms.append(full[key])
            dcs.append(dc[:, im])
            dps.append(dp[:, im])
        (_, _, uc_ref), (_, _, up_ref) = by_f[1.0]
        runs_avg.append(
            (float(np.mean(ms)), np.mean(dps, axis=0), up_ref, np.mean(dcs, axis=0), uc_ref)
        )
    cols = [
        (m, _jackknife_error_1d(dp, up), _jackknife_error_1d(dc, uc))
        for m, dp, up, dc, uc in runs_avg
    ]
    if len(runs_avg) > 1:
        (ma, dap, uap, dac, uac), (mb, dbp, ubp, dbc, ubc) = runs_avg[:2]
        cols.append(
            (
                ma - mb,
                _jackknife_error_1d(dap - dbp, uap | ubp),
                _jackknife_error_1d(dac - dbc, uac | ubc),
            )
        )
    return cols


def tile_pairs(
    set_dir: Path,
    run_dir: Path,
    tiles: Sequence[str],
    *,
    pairs: Sequence[str] | None = None,
    shears: Sequence[str] = SHEARS,
) -> list[np.ndarray]:
    """Cell-index arrays for each scored tile pair, in block order."""
    seen: set[tuple[str, tuple[str, ...]]] = set()
    cells: list[np.ndarray] = []
    for block, pair, _ in discover_tasks(set_dir, run_dir, pairs=pairs, shears=shears):
        key = (block, tuple(pair))
        if key not in seen:
            seen.add(key)
            present = [t for t in pair if t in tiles]
            if present:
                cells.append(
                    np.concatenate(
                        [np.arange(CELLS**2) + tiles.index(t) * CELLS**2 for t in present]
                    )
                )
    return cells


def group_by_pair(
    sums: dict[str, response.Sums],
    extra: Sequence[np.ndarray] | None,
    pair_cells: Sequence[np.ndarray],
) -> tuple[dict[str, response.Sums], list[np.ndarray] | None]:
    """Collapse 5'-cell-grouped sums and extras into one group per tile pair."""
    labels = np.arange(len(pair_cells))
    grouped = {
        shear: replace(
            s,
            arrays={
                k: np.stack([a[..., c, :].sum(axis=-2) for c in pair_cells], axis=-2)
                for k, a in s.arrays.items()
            },
            labels=labels,
        )
        for shear, s in sums.items()
    }
    grouped_extra = (
        None
        if extra is None
        else [np.stack([x[:, c, :].sum(axis=1) for c in pair_cells], axis=1) for x in extra]
    )
    return grouped, grouped_extra


def _merge_cell_metrics(
    base_res: tuple[dict[str, float], np.ndarray, np.ndarray],
    cell_full: dict[str, float],
    cell_del: np.ndarray,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Overlay stratified 96-cell ``(m, m1, c1, m2, c2)`` onto a ``score_sums`` result,
    preserving the unstratified global ``across`` value as ``"m, global response"``."""
    base_full, base_del, occ = base_res
    base_keys = list(base_full)
    cell_order = ("m", "m1", "c1", "m2", "c2")
    cell_idx = {k: i for i, k in enumerate(cell_order)}

    new_full: dict[str, float] = {}
    cols: list[np.ndarray] = []
    for k_i, k in enumerate(base_keys):
        if k == "m":
            new_full["m"] = cell_full["m"]
            cols.append(cell_del[:, 0])
            new_full["m, global response"] = base_full["m"]
            cols.append(base_del[:, k_i])
        elif k in cell_idx:
            new_full[k] = cell_full[k]
            cols.append(cell_del[:, cell_idx[k]])
        else:
            new_full[k] = base_full[k]
            cols.append(base_del[:, k_i])
    return new_full, np.column_stack(cols), occ


def score_with_pairs(
    sums: dict[str, response.Sums],
    extra: Sequence[np.ndarray] | None,
    table: response.Table,
    pair_cells: Sequence[np.ndarray],
    *,
    shears: Sequence[str] = SHEARS,
    g_in: float = G_DEFAULT,
    across: bool = True,
    cell_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, Sequence[int]] | None = None,
    min_step_share: float = MIN_STEP_SHARE,
    min_cell_count: int = MIN_CELL_COUNT,
):
    """Score with both 5'-cell jackknife and tile-pair jackknife."""
    cell = score_sums(sums, extra, table, shears=shears, g_in=g_in, across=across)
    pair_sums, pair_extra = group_by_pair(sums, extra, pair_cells)
    pair = score_sums(pair_sums, pair_extra, table, shears=shears, g_in=g_in, across=across)
    if cell_data is not None and across:
        c_sw, c_e1, c_e2, c_cnt, c_stratum, n_strata, widths = cell_data
        full_c, del_c = _cell_jackknife_5arcmin(
            c_sw,
            c_e1,
            c_e2,
            c_cnt,
            c_stratum,
            n_strata,
            widths,
            g_in=g_in,
            min_step_share=min_step_share,
            min_cell_count=min_cell_count,
        )
        full_p, del_p = _cell_jackknife_pairs(
            c_sw,
            c_e1,
            c_e2,
            c_cnt,
            c_stratum,
            n_strata,
            pair_cells,
            widths,
            g_in=g_in,
            min_step_share=min_step_share,
            min_cell_count=min_cell_count,
        )
        cell = _merge_cell_metrics(cell, full_c, del_c)
        pair = _merge_cell_metrics(pair, full_p, del_p)
    return cell, pair


def pair_error_uncertainty(n_pairs: int) -> float:
    """Fractional standard uncertainty ``1 / sqrt(2 (K - 1))`` on a standard error from K pairs."""
    return float(1.0 / np.sqrt(2 * (n_pairs - 1))) if n_pairs >= 2 else float("nan")


def core_hours(
    set_dir: Path,
    run_dir: Path,
    tiles: set[str],
    *,
    pairs: Sequence[str] | None = None,
    shears: Sequence[str] = SHEARS,
) -> float | None:
    """Allocated core-hours per tile and simulation, or ``None`` if unavailable."""
    status = []
    for t in discover_tasks(set_dir, run_dir, pairs=pairs, shears=shears):
        if set(t[1]) & tiles:
            p = task_outdir(run_dir, t) / "COMPLETE.json"
            if p.is_file():
                status.append(json.loads(p.read_text()))
    if not status or not all("seconds" in s and "cores" in s and "n_tiles" in s for s in status):
        return None
    denom = sum(s["n_tiles"] for s in status)
    return sum(s["seconds"] * s["cores"] for s in status) / 3600.0 / denom if denom else None


def _json_num(x: float) -> float | None:
    return None if not np.isfinite(x) else float(x)


def _fmt_col(v: float, ep: float, ec: float, unit: float, digits: int, show_pair: bool) -> str:
    if not show_pair:
        return f"{v * unit:>+13.{digits}f} +- {ec * unit:<7.{digits}f}"
    p = f"{ep * unit:<7.{digits}f}" if np.isfinite(ep) else f"{'—':<7s}"
    c = f"({ec * unit:.{digits}f})" if np.isfinite(ec) else "(—)"
    return f"{v * unit:>+10.{digits}f} +- {p} {c:<9s}"


def _load_run(
    set_dir: Path,
    run_dir: Path,
    tiles: list[str],
    pool: ProcessPoolExecutor | None,
    *,
    by: str,
    with_z: bool,
    split: float | None,
    selection: dict[str, Any],
    z_bin_edges: Sequence[float] | None,
    z_match: str,
    include_plain: bool,
    star_mask: str,
    star_light: bool,
    pairs: Sequence[str] | None,
    shears: Sequence[str],
    scan_cuts: bool = False,
    r_limit: float | None = R_LIMIT_DEFAULT,
    matched_only: bool = False,
    uninjected_dir: Path | None = None,
    exclude_radius_arcsec: float = 1.5,
    response_cells: bool = True,
):
    jobs = []
    for task in discover_tasks(set_dir, run_dir, pairs=pairs, shears=shears):
        block, pair, shear = task
        for t in pair:
            if t in tiles:
                cat = task_outdir(run_dir, task) / f"products/tiles/{t[:2]}/{t}/final_cat-{t}.hdf5"
                jobs.append(
                    (
                        set_dir,
                        block,
                        t,
                        shear,
                        cat,
                        tiles,
                        by,
                        with_z,
                        split,
                        selection,
                        z_bin_edges,
                        z_match,
                        include_plain,
                        star_mask,
                        star_light,
                        scan_cuts,
                        r_limit,
                        matched_only,
                        uninjected_dir,
                        exclude_radius_arcsec,
                        response_cells,
                    )
                )
    done = list(pool.map(_accumulate_one, jobs)) if pool is not None else [_accumulate_one(j) for j in jobs]
    labels = np.arange(len(tiles) * CELLS**2)
    tile_index = {t: idx for idx, t in enumerate(tiles)}
    shear_index = {s: idx for idx, s in enumerate(shears)}
    tile_strata = [""] * len(tiles)
    for t, shear, stratum, _ in done:
        if not tile_strata[tile_index[t]]:
            tile_strata[tile_index[t]] = stratum
    strata_names = sorted(set(tile_strata))
    cell_stratum = np.repeat(
        [strata_names.index(s) for s in tile_strata], CELLS**2
    ).astype(np.int8)

    _, _, n_steps, widths = _response_cell_spec(selection, response_cells)
    sums: dict[tuple[Any, str], dict[str, response.Sums]] = {}
    cell_sums: dict[tuple[Any, str], tuple] = {}
    extra: dict[str, list[np.ndarray]] = {}
    wt_names = list(weightings(selection, with_z=with_z, include_plain=include_plain))
    wanted = samples_for(by, split, z_bin_edges=z_bin_edges)
    for name in wt_names:
        use_cells = n_steps > 0 and name != PLAIN_LABEL
        for sample, _ in wanted:
            sums[name, sample] = {
                s: response.Sums.gather(
                    [o[name, sample] for _, shear, _, o in done if shear == s], labels
                )
                for s in shears
            }
            if use_cells:
                n_cells = len(tiles) * CELLS**2
                c_sw = np.zeros((len(shears), n_cells, n_steps, 5), dtype=np.float64)
                c_e1 = np.zeros_like(c_sw)
                c_e2 = np.zeros_like(c_sw)
                c_cnt = np.zeros((len(shears), n_cells, n_steps), dtype=np.int32)
                for t, shear, _, o in done:
                    si = shear_index[shear]
                    c0 = tile_index[t] * CELLS**2
                    c1 = c0 + CELLS**2
                    sw_t, e1_t, e2_t, cnt_t = o[(name, "cells"), sample]
                    c_sw[si, c0:c1] = sw_t
                    c_e1[si, c0:c1] = e1_t
                    c_e2[si, c0:c1] = e2_t
                    c_cnt[si, c0:c1] = cnt_t
                cell_sums[name, sample] = (
                    c_sw,
                    c_e1,
                    c_e2,
                    c_cnt,
                    cell_stratum,
                    len(strata_names),
                    widths,
                )
        extra[name] = [
            np.stack([sum(o[name, k] for _, shear, _, o in done if shear == s) for s in shears])
            for k in ("psf", "snr")
        ]
    if scan_cuts:
        for key in snr_cut_weightings(selection, with_z=with_z, include_plain=include_plain):
            for sample, conds in wanted:
                if _sample_uses_snr_scan(conds):
                    sums[key, sample] = {
                        s: response.Sums.gather(
                            [o[key, sample] for _, shear, _, o in done if shear == s], labels
                        )
                        for s in shears
                    }
    return sums, extra, cell_sums


def _resolve_run_dir(set_dir: Path, run: str | Path) -> Path:
    p = Path(run)
    if p.is_dir():
        return p.resolve()
    cand = set_dir / "runs" / str(run)
    if cand.is_dir():
        return cand.resolve()
    raise FileNotFoundError(f"Run directory not found: {run!r} (also tried {cand})")


def _build_yaml_summary(
    record: dict[str, Any],
    run_names: list[str],
    g_in: float,
    selection_path: str,
) -> dict[str, Any]:
    """Structured YAML summary mirroring ``m_bias_results.yaml`` conventions."""
    primary = record.get(SURVEY_LABEL, {})
    all_sec = primary.get("all", {})

    def _entry(vals_list: list[list[float | None]], idx: int) -> dict[str, float | None]:
        v, ep, ec = vals_list[idx]
        errs = [e for e in (ep, ec) if e is not None]
        return {
            "value": v,
            "pair_jk": ep,
            "cell_jk": ec,
            "err": max(errs) if errs else None,
        }

    out: dict[str, Any] = {
        "tiles": record["tiles"],
        "n_tiles": len(record["tiles"]),
        "n_pairs": record["n_pairs"],
        "shear_amplitude": g_in,
        "response_across_shear": True,
        "response_cells": record.get("response_cells", False),
        "r_limit": record.get("r_limit"),
        "star_mask": record.get("star_mask"),
        "star_light": record.get("star_light"),
        "score_by": record.get("score_by"),
        "mask_config": selection_path,
        "runs": run_names,
    }
    if all_sec:
        for key in ("m", "m1", "c1", "m2", "c2"):
            if key in all_sec:
                e = _entry(all_sec[key], 0)
                out[key] = e["value"]
                out[f"{key}_err"] = e["err"]
                out[f"{key}_pair_jk"] = e["pair_jk"]
                out[f"{key}_cell_jk"] = e["cell_jk"]
        for src, dst in (
            ("m, global response", "m_global_response"),
            ("m, one response", "m_one_response"),
            ("response, across", "response_across"),
            ("response, 4-sim mean", "response_mean"),
            ("galaxies", "galaxies"),
            ("mean S/N", "mean_snr"),
            ("PSF leakage 1", "psf_leakage_1"),
            ("PSF leakage 2", "psf_leakage_2"),
            ("shear information", "shear_information"),
        ):
            if src in all_sec:
                out[dst] = _entry(all_sec[src], 0)
        if len(run_names) > 1:
            out["against"] = {
                "run": run_names[1],
                "difference": {
                    key: _entry(all_sec[key], 2)
                    for key in ("m", "m, global response", SNR_CUT_KEY, "m1", "c1", "m2", "c2", "response, across", "galaxies")
                    if key in all_sec
                },
            }
    splits = {}
    for sample, metrics in primary.items():
        if sample == "all":
            continue
        row: dict[str, Any] = {
            key: _entry(metrics[key], 0)
            for key in ("m", "m, global response", "m1", "c1", "m2", "c2", "response, across", "galaxies")
            if key in metrics
        }
        if len(run_names) > 1:
            row["difference"] = {
                key: _entry(metrics[key], 2)
                for key in ("m", "m, global response", SNR_CUT_KEY, "m1", "c1", "m2", "c2")
                if key in metrics
            }
        splits[sample] = row
    if splits:
        out["splits"] = splits
    return out


def score_runs(
    set_dir: str | Path,
    runs: Sequence[str | Path],
    *,
    by: str = "photoz",
    tiles: Sequence[str] | None = None,
    pairs: Sequence[str] | None = None,
    shears: Sequence[str] = SHEARS,
    g_in: float = G_DEFAULT,
    mask_config: str | Path | None = None,
    z_bin_edges: Sequence[float] | None = None,
    z_match: str = "brightest",
    include_plain: bool = True,
    star_mask: str = "mask4",
    star_light: bool | None = None,
    r_limit: float | None = R_LIMIT_DEFAULT,
    matched_only: bool = False,
    uninjected_dir: str | Path | None = None,
    exclude_radius_arcsec: float = 1.5,
    response_cells: bool = True,
    min_cell_count: int = MIN_CELL_COUNT,
    workers: int = 1,
    json_out: str | Path | None = None,
    yaml_out: str | Path | None = None,
    text_out: str | Path | None = None,
) -> tuple[dict[str, Any], str]:
    """Score one run or two paired runs on a Narcissus five-band simulation set."""
    set_root = Path(set_dir).resolve()
    run_dirs = [_resolve_run_dir(set_root, r) for r in runs]
    resolved_uninjected: Path | None = None
    if uninjected_dir is not None:
        resolved_uninjected = Path(uninjected_dir).resolve()
        if not resolved_uninjected.is_dir():
            raise FileNotFoundError(f"Uninjected directory not found: {resolved_uninjected}")
    elif matched_only and (set_root / "uninjected").is_dir():
        resolved_uninjected = (set_root / "uninjected").resolve()
    selection = load_selection(mask_config)
    selection_label = str(mask_config or DEFAULT_MASK_CONFIG)
    use_star_light = (star_mask != "none") if star_light is None else bool(star_light)
    _, _, n_steps, _ = _response_cell_spec(selection, response_cells)
    use_cells = n_steps > 0

    done_sets = [finished_tiles(set_root, r, pairs=pairs, shears=shears) for r in run_dirs]
    scored_tiles = sorted(
        set.intersection(*done_sets) & set(tiles or done_sets[0])
    )
    runs_parent = set_root / "runs"
    n_variants = (
        sum(1 for d in runs_parent.iterdir() if d.is_dir() and (d / "run.json").exists())
        if runs_parent.is_dir()
        else len(run_dirs)
    )

    lines: list[str] = []

    def emit(msg: str = "") -> None:
        lines.append(msg)
        print(msg)

    if not scored_tiles:
        emit(
            f"0 tiles, four simulations each ({n_variants} tested variants). "
            "m and c in units of 0.001."
        )
        return dict(tiles=[], n_pairs=0, runs={}), "\n".join(lines) + "\n"

    pair_cells = tile_pairs(set_root, run_dirs[0], scored_tiles, pairs=pairs, shears=shears)
    n_pairs = len(pair_cells)
    rel_unc = pair_error_uncertainty(n_pairs)
    show_pair = n_pairs >= 2
    emit(
        f"{len(scored_tiles)} tiles in {n_pairs} pairs, four simulations each "
        f"({n_variants} tested variants). m and c in units of 0.001."
    )
    if show_pair:
        emit(
            f"Errors: +- pair ({n_pairs}-pair delete-one jackknife, itself uncertain to "
            f"~{100 * rel_unc:.0f}% = 1/sqrt(2(K-1))) and (5' cell jackknife). "
            "Limits use the larger."
        )
    else:
        emit(
            f"Errors: +- 5' cell jackknife (only {n_pairs} pair; pair scatter needs at least 2 pairs)."
        )
    if use_cells:
        emit(
            f"m uses survey {n_steps}-cell response calibration (R_across / (1 + g^2) per stratum); "
            "m, global response is unstratified R_across; m, one response uses 4-sim mean."
        )
    else:
        emit(
            "response, across is R_across / (1 + g^2), used by m; "
            "response, 4-sim mean is the mean over all four simulations, used by m, one response."
        )

    record: dict[str, Any] = dict(
        tiles=scored_tiles,
        n_pairs=n_pairs,
        pair_error_rel_unc=_json_num(rel_unc),
        error_columns=["value", "pair_jk", "cell_jk"],
        n_variants=n_variants,
        r_limit=r_limit,
        star_mask=star_mask,
        star_light=use_star_light,
        response_cells=use_cells,
        score_by=by,
        runs={},
    )
    if r_limit is not None:
        emit(f"Only galaxies with r < {r_limit:g} on each metacal image.")
    else:
        emit("All magnitudes (r_limit disabled).")
    emit(f"Star masks: bodies={star_mask}, star_light(14<G<19.5, 4.5\")={use_star_light}.")
    if resolved_uninjected is not None and exclude_radius_arcsec > 0.0:
        emit(
            f"Excluded injected positions within {exclude_radius_arcsec:g}\" of an uninjected detection "
            f"({resolved_uninjected})."
        )
    with_z = any(
        run_fits_z(set_root, r, scored_tiles, pairs=pairs, shears=shears) for r in run_dirs
    )
    for r in run_dirs:
        facts = (
            json.loads((r / "run.json").read_text())
            if (r / "run.json").is_file()
            else {"commit": "unknown", "edited": False}
        )
        cost = core_hours(set_root, r, set(scored_tiles), pairs=pairs, shears=shears)
        cfg_file = r / "config.yaml"
        cfg_obj = yaml.safe_load(cfg_file.read_text()) if cfg_file.is_file() else {}
        cost_str = f"{cost:.2f} core-hours per tile and simulation" if cost is not None else "n/a"
        emit(
            f"  {r.name}: ShapePipe {str(facts.get('commit', 'unknown'))[:9]}"
            f"{' (edited)' if facts.get('edited') else ''}, {cost_str}, "
            f"settings {json.dumps(cfg_obj)}"
        )
        record["runs"][r.name] = facts | (dict(core_hours=cost) if cost is not None else {})

    split = None
    if by == "depth":
        split = median_depth(set_root, set(scored_tiles))
        emit(f"  depth halves split at r depth {split:.3f} (the median over the tiles' area)")
        record["depth split"] = split

    col_w = 31 if show_pair else 24
    headers = [r.name for r in run_dirs] + (["difference"] if len(run_dirs) > 1 else [])
    wt_map = weightings(selection, with_z=with_z, include_plain=include_plain)
    scan_cuts = len(run_dirs) > 1
    scan_wts = (
        snr_cut_weightings(selection, with_z=with_z, include_plain=include_plain)
        if scan_cuts
        else {}
    )
    sample_list = samples_for(by, split, z_bin_edges=z_bin_edges)

    pool_ctx = ProcessPoolExecutor(workers) if workers > 1 else None
    try:
        loaded = [
            _load_run(
                set_root,
                r,
                scored_tiles,
                pool_ctx,
                by=by,
                with_z=with_z,
                split=split,
                selection=selection,
                z_bin_edges=z_bin_edges,
                z_match=z_match,
                include_plain=include_plain,
                star_mask=star_mask,
                star_light=use_star_light,
                pairs=pairs,
                shears=shears,
                scan_cuts=scan_cuts,
                r_limit=r_limit,
                matched_only=matched_only,
                uninjected_dir=resolved_uninjected,
                exclude_radius_arcsec=exclude_radius_arcsec,
                response_cells=response_cells,
            )
            for r in run_dirs
        ]
        for name, (_, table) in wt_map.items():
            has_scan = scan_cuts and any(k[0] == name for k in scan_wts)
            if pool_ctx is not None:
                scored = {
                    sample: [
                        pool_ctx.submit(
                            score_with_pairs,
                            sums[name, sample],
                            extra[name] if sample == "all" else None,
                            table,
                            pair_cells,
                            shears=shears,
                            g_in=g_in,
                            across=True,
                            cell_data=cell_sums.get((name, sample)),
                            min_cell_count=min_cell_count,
                        )
                        for sums, extra, cell_sums in loaded
                    ]
                    for sample, _ in sample_list
                }
                scan_scored = {
                    sample: {
                        f: [
                            pool_ctx.submit(
                                score_with_pairs,
                                sums[(name, f), sample],
                                None,
                                scan_wts[(name, f)][1],
                                pair_cells,
                                shears=shears,
                                g_in=g_in,
                                across=True,
                            )
                            for sums, _, _ in loaded
                        ]
                        for f in SNR_CUT_FACTORS
                        if f != 1.0
                    }
                    for sample, conds in sample_list
                    if has_scan and _sample_uses_snr_scan(conds)
                }
            for sample, conds in sample_list:
                results = []
                err_exc = None
                if pool_ctx is not None:
                    futures = scored[sample]
                    for fut in futures:
                        exc = fut.exception()
                        if exc is not None:
                            err_exc = exc
                            break
                    if err_exc is None:
                        results = [fut.result() for fut in futures]
                else:
                    for sums, extra, cell_sums in loaded:
                        try:
                            res = score_with_pairs(
                                sums[name, sample],
                                extra[name] if sample == "all" else None,
                                table,
                                pair_cells,
                                shears=shears,
                                g_in=g_in,
                                across=True,
                                cell_data=cell_sums.get((name, sample)),
                                min_cell_count=min_cell_count,
                            )
                            results.append(res)
                        except Exception as exc:  # noqa: BLE001
                            err_exc = exc
                            break
                if err_exc is not None:
                    emit(f"\n{name}, {sample}: no galaxies in some run ({err_exc})")
                    continue
                scan_cols = None
                if has_scan and _sample_uses_snr_scan(conds):
                    if pool_ctx is not None:
                        futs_by_f = scan_scored[sample]
                        if not any(fut.exception() for futs in futs_by_f.values() for fut in futs):
                            by_run = [
                                {1.0: results[r], **{f: futs_by_f[f][r].result() for f in futs_by_f}}
                                for r in range(len(run_dirs))
                            ]
                            scan_cols = average_m_cuts(by_run)
                    else:
                        try:
                            by_run = [{1.0: results[r]} for r in range(len(run_dirs))]
                            for f in SNR_CUT_FACTORS:
                                if f == 1.0:
                                    continue
                                for r, (sums, _, _) in enumerate(loaded):
                                    by_run[r][f] = score_with_pairs(
                                        sums[(name, f), sample],
                                        None,
                                        scan_wts[(name, f)][1],
                                        pair_cells,
                                        shears=shears,
                                        g_in=g_in,
                                        across=True,
                                    )
                            scan_cols = average_m_cuts(by_run)
                        except Exception:  # noqa: BLE001
                            scan_cols = None
                emit(f"\n{name}, {sample}\n  {'':22s}" + "".join(f"{h:>{col_w}s}" for h in headers))
                if show_pair:
                    emit(f"  {'':22s}" + "".join(f"{'val +- pair (cell)':>{col_w}s}" for _ in headers))
                cell_errs = [jackknife_error(dc, uc) for (_, dc, uc), _ in results]
                pair_errs = [jackknife_error(dp, up) for _, (_, dp, up) in results]
                for k, key in enumerate(results[0][0][0]):
                    unit, _, digits = FORMAT.get(key, (1e3, "", 2))
                    cols = [
                        (full[key], ep[k], ec[k])
                        for ((full, _, _), _), ep, ec in zip(results, pair_errs, cell_errs, strict=True)
                    ]
                    if len(run_dirs) > 1:
                        ((a, dac, uac), (_, dap, uap)), ((b, dbc, ubc), (_, dbp, ubp)) = results
                        cols.append(
                            (
                                a[key] - b[key],
                                jackknife_error(dap - dbp, uap | ubp)[k],
                                jackknife_error(dac - dbc, uac | ubc)[k],
                            )
                        )
                    emit(
                        f"  {key:22s}"
                        + "".join(_fmt_col(v, ep, ec, unit, digits, show_pair) for v, ep, ec in cols)
                    )
                    record.setdefault(name, {}).setdefault(sample, {})[key] = [
                        [_json_num(v), _json_num(ep), _json_num(ec)] for v, ep, ec in cols
                    ]
                    if key == "m" and scan_cols is not None:
                        emit(
                            f"  {SNR_CUT_KEY:22s}"
                            + "".join(_fmt_col(v, ep, ec, 1e3, 2, show_pair) for v, ep, ec in scan_cols)
                        )
                        record.setdefault(name, {}).setdefault(sample, {})[SNR_CUT_KEY] = [
                            [_json_num(v), _json_num(ep), _json_num(ec)] for v, ep, ec in scan_cols
                        ]
    finally:
        if pool_ctx is not None:
            pool_ctx.shutdown()

    text = "\n".join(lines) + "\n"
    if json_out is not None:
        jp = Path(json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(record, indent=1))
    if yaml_out is not None:
        yp = Path(yaml_out)
        yp.parent.mkdir(parents=True, exist_ok=True)
        summary = _build_yaml_summary(record, [r.name for r in run_dirs], g_in, selection_label)
        yp.write_text(yaml.safe_dump(summary, sort_keys=False))
    if text_out is not None:
        tp = Path(text_out)
        tp.parent.mkdir(parents=True, exist_ok=True)
        tp.write_text(text)
    return record, text


def _parse_r_limit(val: str) -> float | None:
    if val.strip().lower() in ("none", "null", "off"):
        return None
    return float(val)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("set_dir", type=Path, help="Simulation set directory (blocks/, truth/, ...)")
    p.add_argument("run", help="Run name under set_dir/runs/ or path to a run directory")
    p.add_argument("--against", default=None, help="Optional second run for paired differences")
    p.add_argument("--by", choices=[*BINS, "depth"], default="photoz")
    p.add_argument("--tiles", nargs="+", default=None)
    p.add_argument("--pairs", nargs="+", default=None)
    p.add_argument("--mask", default=None, help="Selection/mask YAML config")
    p.add_argument("--z-bin-edges", type=float, nargs="+", default=None)
    p.add_argument("--z-match", default="brightest")
    p.add_argument("--shear-amplitude", type=float, default=G_DEFAULT)
    p.add_argument("--star-mask", default="mask4")
    p.add_argument(
        "--no-star-light",
        dest="star_light",
        action="store_const",
        const=False,
        default=None,
        help="Disable 4.5\" MASK_STAR_LIGHT cut around simulated 14 < G < 19.5 Gaia stars",
    )
    p.add_argument(
        "--r-limit",
        type=_parse_r_limit,
        default=R_LIMIT_DEFAULT,
        help=f"Per-branch r-band magnitude limit (default: {R_LIMIT_DEFAULT}; 'none' for all)",
    )
    p.add_argument(
        "--no-r-limit",
        dest="r_limit",
        action="store_const",
        const=None,
        help="Score all magnitudes without the survey r < 24.5 cut",
    )
    p.add_argument(
        "--no-response-cells",
        dest="response_cells",
        action="store_false",
        default=True,
        help="Use one global response instead of the survey seeing/PSF-ratio/band cells",
    )
    p.add_argument(
        "--matched-only",
        action="store_true",
        help="Score only detections matched to injected truth galaxies (real-sky Balrog)",
    )
    p.add_argument("-j", "--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    p.add_argument("--json", type=Path, default=None, help="Output score.json path")
    p.add_argument("--yaml", "-o", type=Path, default=None, help="Output m_bias_results.yaml path")
    p.add_argument("--text", type=Path, default=None, help="Output formatted score.txt path")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    runs = [args.run] + ([args.against] if args.against else [])
    score_runs(
        args.set_dir,
        runs,
        by=args.by,
        tiles=args.tiles,
        pairs=args.pairs,
        g_in=args.shear_amplitude,
        mask_config=args.mask,
        z_bin_edges=args.z_bin_edges,
        z_match=args.z_match,
        star_mask=args.star_mask,
        star_light=args.star_light,
        r_limit=args.r_limit,
        matched_only=args.matched_only,
        response_cells=args.response_cells,
        workers=args.workers,
        json_out=args.json,
        yaml_out=args.yaml,
        text_out=args.text,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
