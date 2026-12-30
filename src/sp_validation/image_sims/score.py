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

from .. import response
from ..sample import pipeline
from .truth import apply_star_mask, match_truth
from scipy.spatial import cKDTree

SHEARS = ("1p2z", "1m2z", "1z2p", "1z2m")
G_DEFAULT = 0.025
BINS = dict(
    magnitude=(18.0, 22.0, 23.0, 23.75, 26.0),
    redshift=(0.10, 0.38, 0.55, 0.75, 1.20),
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
        edges_map["redshift"] = tuple(float(e) for e in z_bin_edges)

    def _bins(q: str) -> list[tuple[str, float, float]]:
        e = edges_map[q]
        return [(q, lo, hi) for lo, hi in zip(e, e[1:], strict=False)]

    if by != "depth":
        return [
            ("all", []),
            *((f"{q} {lo:.2f}-{hi:.2f}", [(q, lo, hi)]) for q, lo, hi in _bins(by)),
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


def cut_on_r(rows: dict[str, np.ndarray], path: str | Path, limit: float) -> None:
    """Flag, on each metacal image, the rows whose r magnitude there is not below ``limit``."""
    from ..nz import inputs as nz_inputs

    if not nz_inputs.of_each_image(rows):
        beside = Path(path).name.replace("final_cat", "aperture_phot")
        nz_inputs.add_photometry_beside(rows, Path(path).with_name(beside).with_suffix(".parquet"))
    nz_inputs.cut_on_r(rows, limit)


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
        uninjected_dir / "products" / rel,
        uninjected_dir / rel,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Uninjected catalogue for tile {tile} (block {block}) not found under {uninjected_dir}"
    )


def _accumulate_one(job: tuple) -> tuple[str, str, dict[tuple[str, str], Any]]:
    """Accumulate cell-grouped response sums and PSF/SNR moments for one tile and shear."""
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
        scan_cuts,
        r_limit,
        matched_only,
        uninjected_dir,
        exclude_radius_arcsec,
    ) = job
    rows = read_tile_catalogue(cat_path)
    truth = np.load(set_dir / f"truth/{block}.npz")
    cfg = json.loads((set_dir / f"blocks/{block}.json").read_text())
    derived, kept = pipeline.preselect(rows, selection, tiles)
    if r_limit is not None:
        cut_on_r(rows, cat_path, r_limit)
    sky = tangent_plane(*truth["centre"])

    def radec(x, y):
        return sky.all_pix2world(
            np.stack([truth[x], truth[y]], 1).astype(float) / 3600.0, 0
        ).T
    centre = cfg["tile_centres"][cfg["tiles"].index(tile)]
    has_stars = len(truth["star_X"]) > 0
    star_keep = (
        apply_star_mask(
            derived["RA"],
            derived["Dec"],
            *radec("star_X", "star_Y"),
            truth["star_MAG"],
            star_mask=star_mask,
        )
        if has_stars
        else np.ones(len(derived["RA"]), dtype=bool)
    )
    keep = (
        kept[-1]
        & in_tile(derived["RA"], derived["Dec"], centre)
        & star_keep
        & ((rows["MASK_NATIVE"] & 2) == 0)
    )

    xy = tangent_plane(*centre).all_world2pix(
        np.stack([derived["RA"], derived["Dec"]], 1), 0
    )
    i, j = np.clip((xy + 0.25) * 2 * CELLS, 0, CELLS - 1).astype(int).T
    cell = tiles.index(tile) * CELLS**2 + i * CELLS + j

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
            elif per_image or not v:
                v[b] = np.full(len(keep), np.nan)
                v[b][seen] = match_truth(at[0][seen], at[1][seen], *galaxies(q))[match_key]
            else:
                v[b] = v["ns"]

    sample_cuts: dict[str, dict[str, np.ndarray]] = {}
    for sample, conds in wanted:
        cut = dict(rows)
        for b, s in response.SUFFIX.items():
            inside = np.isfinite(value["magnitude"][b]) if matched_only else np.ones(len(keep), bool)
            for q, lo, hi in conds:
                inside &= (value[q][b] >= lo) & (value[q][b] < hi)
            cut[f"NGMIX_FLAGS_{s}"] = np.where(inside, rows[f"NGMIX_FLAGS_{s}"], 1)
        sample_cuts[sample] = cut

    out: dict[tuple[Any, str], Any] = {}
    n_cells_total = len(tiles) * CELLS**2
    for name, (weighting, table) in weightings(
        selection, with_z=with_z, include_plain=include_plain
    ).items():
        for sample, _ in wanted:
            out[name, sample] = weighting.accumulate(sample_cuts[sample], preselection=keep, groups=cell)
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
    return tile, shear, out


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
            im = list(full).index("m")
            ms.append(full["m"])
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


def score_with_pairs(
    sums: dict[str, response.Sums],
    extra: Sequence[np.ndarray] | None,
    table: response.Table,
    pair_cells: Sequence[np.ndarray],
    *,
    shears: Sequence[str] = SHEARS,
    g_in: float = G_DEFAULT,
    across: bool = True,
):
    """Score with both 5'-cell jackknife and tile-pair jackknife."""
    cell = score_sums(sums, extra, table, shears=shears, g_in=g_in, across=across)
    pair_sums, pair_extra = group_by_pair(sums, extra, pair_cells)
    pair = score_sums(pair_sums, pair_extra, table, shears=shears, g_in=g_in, across=across)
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
    pairs: Sequence[str] | None,
    shears: Sequence[str],
    scan_cuts: bool = False,
    r_limit: float | None = None,
    matched_only: bool = False,
    uninjected_dir: Path | None = None,
    exclude_radius_arcsec: float = 1.5,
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
                        scan_cuts,
                        r_limit,
                        matched_only,
                        uninjected_dir,
                        exclude_radius_arcsec,
                    )
                )
    done = list(pool.map(_accumulate_one, jobs)) if pool is not None else [_accumulate_one(j) for j in jobs]
    labels = np.arange(len(tiles) * CELLS**2)
    sums: dict[tuple[Any, str], dict[str, response.Sums]] = {}
    extra: dict[str, list[np.ndarray]] = {}
    wt_names = list(weightings(selection, with_z=with_z, include_plain=include_plain))
    wanted = samples_for(by, split, z_bin_edges=z_bin_edges)
    for name in wt_names:
        for sample, _ in wanted:
            sums[name, sample] = {
                s: response.Sums.gather(
                    [o[name, sample] for _, shear, o in done if shear == s], labels
                )
                for s in shears
            }
        extra[name] = [
            np.stack([sum(o[name, k] for _, shear, o in done if shear == s) for s in shears])
            for k in ("psf", "snr")
        ]
    if scan_cuts:
        for key in snr_cut_weightings(selection, with_z=with_z, include_plain=include_plain):
            for sample, conds in wanted:
                if _sample_uses_snr_scan(conds):
                    sums[key, sample] = {
                        s: response.Sums.gather(
                            [o[key, sample] for _, shear, o in done if shear == s], labels
                        )
                        for s in shears
                    }
    return sums, extra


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
                    for key in ("m", SNR_CUT_KEY, "m1", "c1", "m2", "c2", "response, across", "galaxies")
                    if key in all_sec
                },
            }
    splits = {}
    for sample, metrics in primary.items():
        if sample == "all":
            continue
        row: dict[str, Any] = {
            key: _entry(metrics[key], 0)
            for key in ("m", "m1", "c1", "m2", "c2", "response, across", "galaxies")
            if key in metrics
        }
        if len(run_names) > 1:
            row["difference"] = {
                key: _entry(metrics[key], 2)
                for key in ("m", SNR_CUT_KEY, "m1", "c1", "m2", "c2")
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
    by: str = "magnitude",
    tiles: Sequence[str] | None = None,
    pairs: Sequence[str] | None = None,
    shears: Sequence[str] = SHEARS,
    g_in: float = G_DEFAULT,
    mask_config: str | Path | None = None,
    z_bin_edges: Sequence[float] | None = None,
    z_match: str = "brightest",
    include_plain: bool = True,
    star_mask: str = "mask4",
    r_limit: float | None = None,
    matched_only: bool = False,
    uninjected_dir: str | Path | None = None,
    exclude_radius_arcsec: float = 1.5,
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
        runs={},
    )
    if r_limit is not None:
        emit(f"Only galaxies with r < {r_limit:g} on each metacal image.")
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
                pairs=pairs,
                shears=shears,
                scan_cuts=scan_cuts,
                r_limit=r_limit,
                matched_only=matched_only,
                uninjected_dir=resolved_uninjected,
                exclude_radius_arcsec=exclude_radius_arcsec,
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
                        )
                        for sums, extra in loaded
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
                            for sums, _ in loaded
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
                    for sums, extra in loaded:
                        try:
                            res = score_with_pairs(
                                sums[name, sample],
                                extra[name] if sample == "all" else None,
                                table,
                                pair_cells,
                                shears=shears,
                                g_in=g_in,
                                across=True,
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
                                for r, (sums, _) in enumerate(loaded):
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("set_dir", type=Path, help="Simulation set directory (blocks/, truth/, ...)")
    p.add_argument("run", help="Run name under set_dir/runs/ or path to a run directory")
    p.add_argument("--against", default=None, help="Optional second run for paired differences")
    p.add_argument("--by", choices=[*BINS, "depth"], default="magnitude")
    p.add_argument("--tiles", nargs="+", default=None)
    p.add_argument("--pairs", nargs="+", default=None)
    p.add_argument("--mask", default=None, help="Selection/mask YAML config")
    p.add_argument("--z-bin-edges", type=float, nargs="+", default=None)
    p.add_argument("--z-match", default="brightest")
    p.add_argument("--shear-amplitude", type=float, default=G_DEFAULT)
    p.add_argument("--star-mask", default="mask4")
    p.add_argument("--r-limit", type=float, default=None, help="Score galaxies brighter than this r magnitude")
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
        r_limit=args.r_limit,
        matched_only=args.matched_only,
        workers=args.workers,
        json_out=args.json,
        yaml_out=args.yaml,
        text_out=args.text,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
