"""Real-versus-simulated validation statistics for UNIONS image simulations.

Computes per-pair histograms, weighted/unweighted summary statistics, and
metacalibration shear responses on simulated calibration tiles paired against
their own real UNIONS donor tiles under identical cuts and weights. Storing
per-pair arrays allows exact delete-one-pair jackknife uncertainties on every
distribution, ratio, and difference.

Subcommands
-----------
galaxies
    Galaxy magnitudes, colors, photo-z, sizes, full ellipticity distributions,
    Sérsic indices, S/N, band shares, shear weights, blending/nearest-neighbor
    statistics, and shear response R binned by each property.
stars
    Star counts and colors, PSF size and ellipticity per band and across the
    MegaCam focal plane, held-out star PSF model residuals, and chromatic star
    size residuals.
images
    100-pair tile-level sky noise, 5-sigma depth, leftover sky, exposure/visit
    counts, and masked area fraction, optionally merged with pixel-level
    exposure and artifact measurements from redrawn pairs.
pixels
    Pixel-level exposure and coadd measurements on a subset of redrawn pairs
    against their own real exposures and coadds: blank-sky noise and skewness,
    pixel-to-pixel noise autocorrelation, cosmic rays (count, length,
    brightness, and serial CTI trail), satellite trails, bad columns, bright
    saturated star profiles/spikes/bleeds, and 2D CCD sky slopes.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import yaml
from scipy.spatial import cKDTree

from .. import response

DEFAULT_MASK_CONFIG = (
    Path(response.__file__).resolve().parents[2]
    / "config/calibration/mask_per_image_detection_im_sim.yaml"
)
R_LIMIT_DEFAULT = 24.5
TILE_DEG2 = (10000 * 0.1857 / 3600.0) ** 2
ALL_BANDS = ("u", "g", "r", "i", "z", "z2")
COLOR_PAIRS = ("u-g", "g-r", "r-i", "i-z", "i-z2")
BAND_MINUS_R = ("u", "g", "i", "z", "z2")
COLOR_MAG_EDGES = np.arange(19.0, 25.0, 1.0)
TOMO_EDGES = np.asarray((0.100, 0.460, 0.590, 0.834, 1.200), dtype=float)

# Shared histogram bin definitions (edges as lists for JSON serialization).
GALAXY_HISTS: dict[str, np.ndarray] = {
    **{f"mag_{b}": np.arange(17.0, 26.01, 0.5) for b in ALL_BANDS},
    **{f"mag_det_{b}": np.arange(17.0, 26.01, 0.5) for b in ALL_BANDS},
    "color_u-g": np.linspace(-0.5, 2.5, 25),
    "color_g-r": np.linspace(-0.3, 1.9, 23),
    "color_r-i": np.linspace(-0.4, 1.4, 25),
    "color_i-z": np.linspace(-0.6, 1.0, 25),
    "color_i-z2": np.linspace(-0.6, 1.0, 25),
    "photoz": np.linspace(0.0, 2.0, 41),
    "tomo_bin": TOMO_EDGES,
    "size_ratio": np.array(
        [0.2, 0.35, 0.55, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.5, 7.0, 9.0]
    ),
    "t_gal": np.array(
        [0.02, 0.05, 0.08, 0.12, 0.17, 0.23, 0.30, 0.40, 0.55, 0.75, 1.0, 1.5]
    ),
    "ellip_abs": np.linspace(0.0, 1.0, 26),
    "ellip_abs_unweighted": np.linspace(0.0, 1.0, 26),
    "ellip_abs_compact": np.linspace(0.0, 1.0, 21),
    "ellip_abs_resolved": np.linspace(0.0, 1.0, 21),
    "ellip_abs_bright": np.linspace(0.0, 1.0, 21),
    "ellip_abs_faint": np.linspace(0.0, 1.0, 21),
    "ellip_g1": np.linspace(-0.85, 0.85, 35),
    "ellip_g2": np.linspace(-0.85, 0.85, 35),
    "sersic_n": np.linspace(0.2, 6.0, 30),
    "sersic_n_bright": np.linspace(0.2, 6.0, 21),
    "sersic_n_faint": np.linspace(0.2, 6.0, 21),
    "snr": np.geomspace(7.0, 500.0, 25),
    "snr_r": np.geomspace(2.0, 500.0, 25),
    "snr_g_over_r": np.linspace(0.0, 3.0, 25),
    "snr_z_over_r": np.linspace(0.0, 3.0, 25),
    "g_share": np.linspace(0.0, 1.0, 21),
    "z_share": np.linspace(0.0, 1.0, 21),
    "band_combo": np.array([0.0, 1.0, 2.0, 3.0, 4.0]),  # r, r+g, r+z, r+g+z
    "weight": np.linspace(0.0, 40.0, 25),
    "score_factor": np.linspace(0.0, 1.5, 25),
    "nearest_neighbor": np.linspace(0.0, 8.0, 33),
    "n_blend": np.array([0.5, 1.5, 2.5, 3.5, 4.5, 6.5]),
    "fracflux_r": np.array(
        [0.0, 1e-4, 1e-3, 5e-3, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.5, 3.0]
    ),
}

# Bins in which metacalibration response R is evaluated.
RESPONSE_BINS: dict[str, np.ndarray] = {
    "all": np.array([-1e9, 1e9]),
    "r": np.array([18.0, 21.0, 22.0, 23.0, 23.75, 24.5]),
    "T/T_PSF": np.array([0.2, 0.55, 1.0, 1.5, 2.0, 3.0, 9.0]),
    "T_gal": np.array([0.02, 0.07, 0.12, 0.18, 0.27, 0.45, 1.5]),
    "S/N": np.array([7.0, 10.0, 15.0, 30.0, 60.0, 500.0]),
    "sersic_n": np.array([0.2, 0.8, 1.2, 2.0, 3.5, 8.0]),
    "photoz": TOMO_EDGES,
    "d_nn": np.array([0.0, 1.5, 2.5, 4.0, 6.0, 100.0]),
    "n_blend": np.array([0.5, 1.5, 2.5, 100.0]),
    "g_share": np.array([0.0, 0.05, 0.25, 0.45, 0.70, 1.01]),
    "weight": np.array([0.0, 5.0, 10.0, 15.0, 22.0, 100.0]),
    "bands": np.array([0.0, 1.0, 2.0, 3.0, 4.0]),
}
MATCHED_G_EDGES = np.array([0.0, 0.10, 0.20, 0.30, 0.40, 0.52, 0.65, 1.0])

STAR_HISTS: dict[str, np.ndarray] = {
    **{f"star_mag_{b}": np.arange(16.0, 23.51, 0.5) for b in ("r", "g", "i", "z")},
    "gaia_mag_r": np.arange(15.0, 22.51, 0.5),
    "star_g-r": np.linspace(-0.2, 2.0, 23),
    "star_r-i": np.linspace(-0.2, 2.2, 25),
    "psf_fwhm_r": np.linspace(0.40, 1.15, 31),
    "psf_fwhm_g": np.linspace(0.40, 1.35, 31),
    "psf_fwhm_z": np.linspace(0.40, 1.25, 31),
    "psf_e_r": np.linspace(0.0, 0.12, 25),
    "psf_e_g": np.linspace(0.0, 0.12, 25),
    "psf_e_z": np.linspace(0.0, 0.12, 25),
    "psf_e1_r": np.linspace(-0.10, 0.10, 26),
    "psf_e2_r": np.linspace(-0.10, 0.10, 26),
    "psf_dt_over_t": np.linspace(-0.08, 0.08, 33),
    "psf_de1": np.linspace(-0.04, 0.04, 33),
    "psf_de2": np.linspace(-0.04, 0.04, 33),
    "psf_dt_loo": np.linspace(-0.08, 0.08, 33),
    "psf_de1_loo": np.linspace(-0.04, 0.04, 33),
    "psf_de2_loo": np.linspace(-0.04, 0.04, 33),
}
FP_RAD_EDGES = np.linspace(0.0, 0.72, 10)
STAR_RESID_MAG_EDGES = np.array([16.5, 18.0, 19.0, 20.0, 21.0, 22.0])
STAR_COLOR_EDGES = np.array([0.2, 0.55, 0.85, 1.15, 1.40, 1.80])
DUST_EGR_EDGES = np.array([0.0, 0.015, 0.025, 0.040, 0.065, 0.14])

IMAGE_HISTS: dict[str, np.ndarray] = {
    **{f"skysig_{b}": np.linspace(-3.0, 3.0, 31) for b in ALL_BANDS},
    "n_epoch": np.arange(0.5, 8.6, 1.0),
    "n_visits_g": np.arange(-0.5, 12.6, 1.0),
    "n_visits_z": np.arange(-0.5, 12.6, 1.0),
    "masked_fraction": np.linspace(0.0, 0.45, 16),
    "depth_r": np.linspace(22.5, 25.5, 25),
    "depth_g": np.linspace(23.5, 27.0, 25),
    "depth_z": np.linspace(22.0, 25.5, 25),
}


def discover_first_tile_pairs(
    set_dir: str | Path,
    *,
    run_name: str = "survey-4",
    pairs_filter: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Find completed first-tile simulated pairs and their real donor tiles.

    Only the first tile of each pair uses its own coadds in all bands, so
    comparing first tiles against their own real tiles is strictly matched in
    seeing, depth, dust, and band coverage.
    """
    base = Path(set_dir)
    pattern = str(
        base / "runs" / run_name / "out" / "*" / "products" / "tiles" / "*" / "*" / "final_cat-*.hdf5"
    )
    sim_by_pair: dict[str, list[str]] = {}
    tile_by_pair: dict[str, str] = {}
    for path in sorted(glob.glob(pattern)):
        m = re.search(
            r"/out/(\d{3})_([^_/]+)_[^/]+/.*final_cat-(\S+)\.hdf5$", path
        )
        if not m or m.group(2) != m.group(3):
            continue
        pair, tile = m.group(1), m.group(2)
        if pairs_filter and pair not in pairs_filter:
            continue
        sim_by_pair.setdefault(pair, []).append(path)
        tile_by_pair[pair] = tile

    records: list[dict[str, Any]] = []
    for pair in sorted(sim_by_pair):
        sim_paths = sorted(sim_by_pair[pair])
        if len(sim_paths) != 4:
            continue
        tile = tile_by_pair[pair]
        real_path = base / "real" / "catalogues" / f"final_cat-{tile}.hdf5"
        if not real_path.is_file():
            continue
        block_path = base / "blocks" / f"{pair}.json"
        exps: list[str] = []
        bands: list[str] = []
        if block_path.is_file():
            blk = json.loads(block_path.read_text())
            exps = list(blk.get("tile_exposures", {}).get(tile, []))
            bands = list(blk.get("bands", []))
        sim_starcats = []
        for sp in sim_paths:
            run_dir = Path(sp).parents[4]
            sc = sorted((run_dir / "products").glob("full_starcat_*.hdf5"))
            if sc:
                sim_starcats.append(str(sc[0]))
        records.append(
            {
                "pair": pair,
                "tile": tile,
                "bands": bands,
                "exposures": exps,
                "sim_cats": sim_paths,
                "real_cat": str(real_path),
                "sim_starcats": sim_starcats,
            }
        )
    return records


def jackknife_mean_and_ratio(
    sim_per_pair: np.ndarray,
    real_per_pair: np.ndarray,
    *,
    mode: str = "ratio",
    normalize: bool = False,
) -> dict[str, list[float]]:
    """Compute ensemble mean and delete-one-pair jackknife errors.

    Parameters
    ----------
    sim_per_pair, real_per_pair
        Arrays of shape ``(n_pairs, ...)`` containing per-pair additive sums
        (or densities when ``normalize=False``). Pairs with NaN in either
        array are excluded for that bin so partial-band tiles (e.g. ``z`` vs
        ``z2``) are handled cleanly.
    mode
        ``"ratio"`` computes ``sim / real``; ``"diff"`` computes ``sim - real``.
    normalize
        If True, divide each summed histogram by its total across the last
        axis before taking the ratio/difference (for probability densities).
    """
    sim = np.asarray(sim_per_pair, dtype=np.float64)
    real = np.asarray(real_per_pair, dtype=np.float64)
    if sim.shape != real.shape:
        raise ValueError(f"Shape mismatch: {sim.shape} vs {real.shape}")

    def _agg(s: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        valid = np.isfinite(s) & np.isfinite(r)
        cnt = np.maximum(valid.sum(axis=0), 1)
        sm = np.where(valid, s, 0.0).sum(axis=0) / cnt
        rm = np.where(valid, r, 0.0).sum(axis=0) / cnt
        any_v = valid.any(axis=0)
        sm = np.where(any_v, sm, np.nan)
        rm = np.where(any_v, rm, np.nan)
        if normalize and sm.ndim >= 1:
            st = np.nansum(sm, axis=-1, keepdims=True)
            rt = np.nansum(rm, axis=-1, keepdims=True)
            with np.errstate(invalid="ignore", divide="ignore"):
                sm = np.where(st > 0, sm / st, np.nan)
                rm = np.where(rt > 0, rm / rt, np.nan)
        return sm, rm

    def _cmp(sm: np.ndarray, rm: np.ndarray) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            if mode == "ratio":
                return np.where(rm != 0, sm / rm, np.nan)
            return sm - rm

    s_all, r_all = _agg(sim, real)
    c_all = _cmp(s_all, r_all)
    n = sim.shape[0]
    if n < 2:
        nan_like = np.full_like(s_all, np.nan)
        return {
            "sim": s_all.tolist(),
            "sim_err": nan_like.tolist(),
            "real": r_all.tolist(),
            "real_err": nan_like.tolist(),
            "cmp": c_all.tolist(),
            "cmp_err": nan_like.tolist(),
            "n_pairs": int(n),
        }

    idx = np.arange(n)
    jk_s = np.empty((n, *s_all.shape), dtype=np.float64)
    jk_r = np.empty((n, *r_all.shape), dtype=np.float64)
    jk_c = np.empty((n, *c_all.shape), dtype=np.float64)
    for i in range(n):
        keep = idx != i
        si, ri = _agg(sim[keep], real[keep])
        jk_s[i], jk_r[i], jk_c[i] = si, ri, _cmp(si, ri)

    def _jk_err(arr: np.ndarray) -> np.ndarray:
        # Handle partial-band NaNs: count finite jackknife samples per bin.
        fin = np.isfinite(arr)
        m = fin.sum(axis=0)
        mean = np.nanmean(arr, axis=0, keepdims=True)
        ss = np.nansum((arr - mean) ** 2, axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(m > 1, np.sqrt((m - 1.0) / m * ss), np.nan)

    return {
        "sim": s_all.tolist(),
        "sim_err": _jk_err(jk_s).tolist(),
        "real": r_all.tolist(),
        "real_err": _jk_err(jk_r).tolist(),
        "cmp": c_all.tolist(),
        "cmp_err": _jk_err(jk_c).tolist(),
        "n_pairs": int(n),
    }


def _load_real_v4_photoz(
    tile: str, object_ids: np.ndarray, photoz_dir: str | None
) -> np.ndarray | None:
    if not photoz_dir:
        return None
    path = Path(photoz_dir) / f"{tile}.npz"
    if not path.is_file():
        return None
    z = np.load(path)
    z_ids = z["OBJECT_ID"]
    z_val = z["Z_PHOT"]
    order = np.argsort(z_ids)
    pos = np.searchsorted(z_ids, object_ids, sorter=order)
    pos_clipped = np.clip(pos, 0, len(z_ids) - 1)
    matched = z_ids[order[pos_clipped]] == object_ids
    out = np.full(len(object_ids), np.nan, dtype=np.float64)
    out[matched] = z_val[order[pos_clipped[matched]]]
    return out


def _hist1d(
    values: np.ndarray,
    edges: np.ndarray,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    mask = np.isfinite(values)
    if weights is not None:
        mask &= np.isfinite(weights) & (weights >= 0)
        w = weights[mask]
    else:
        w = None
    h, _ = np.histogram(values[mask], bins=edges, weights=w)
    return h.astype(np.float64)


def _measure_galaxy_catalog(
    path: str,
    tile: str,
    *,
    selection: dict[str, Any],
    photoz_dir: str | None = None,
    r_limit: float = R_LIMIT_DEFAULT,
) -> dict[str, Any]:
    """Accumulate galaxy distributions and 5-branch response sums for one catalog."""
    np.seterr(all="ignore")
    W = response.Weighting.from_config(selection["metacal"])
    with h5py.File(path, "r") as f:
        d = {k: f[k][:] for k in f if f[k].ndim == 1}
    d.pop("PRIMARY", None)
    n_rows = len(d["RA"])

    # Like-with-like v4 photo-z replacement on real tiles when supplied.
    z_v4 = _load_real_v4_photoz(tile, d["OBJECT_ID"], photoz_dir)
    z_phot_obj = z_v4 if z_v4 is not None else d["Z_PHOT"].astype(np.float64)

    # Open-sky detection masks & area.
    det0 = d["NGMIX_DETECTED_NOSHEAR"] == 1
    open_sky = d["MASK_NATIVE"] == 0
    mag_auto = d["MAG_AUTO"]
    faint_det = det0 & (mag_auto > 22.0) & (mag_auto < 25.0)
    open_share = float(np.mean(open_sky[faint_det])) if np.any(faint_det) else np.nan
    area = TILE_DEG2 * open_share if np.isfinite(open_share) and open_share > 0 else np.nan

    # Nearest detection distance on open-sky detections (same definition as against_real).
    det_idx = np.flatnonzero(det0)
    d_nn_all = np.full(n_rows, np.nan, dtype=np.float64)
    if len(det_idx) >= 2:
        ra0 = np.median(d["RA"][det_idx])
        dec0 = np.median(d["DEC"][det_idx])
        x_arc = (d["RA"][det_idx] - ra0) * np.cos(np.radians(dec0)) * 3600.0
        y_arc = d["DEC"][det_idx] * 3600.0
        tree = cKDTree(np.c_[x_arc, y_arc])
        d_nn_all[det_idx] = tree.query(np.c_[x_arc, y_arc], k=2)[0][:, 1]

    # Pre-shear-cut open-sky galaxy counts by band magnitude (deduplicated by OBJECT_ID).
    first_obj = np.zeros(n_rows, dtype=bool)
    _, first_rows = np.unique(d["OBJECT_ID"], return_index=True)
    first_obj[first_rows] = True
    det_gal = det0 & open_sky & (d["STAR_FLAG"] == 0)
    det_gal_unique = first_obj & open_sky & (d["STAR_FLAG"] == 0)

    # Dust-corrected fluxes (uJy) for colors and band magnitudes.
    flux_corr = {}
    mag_band = {}
    band_ok = {}
    for b in ALL_BANDS:
        fk = f"FLUX_{b}"
        ek = f"EXTINCTION_{b}"
        ok_k = f"OK_{b}"
        if fk in d and ek in d:
            fc = d[fk].astype(np.float64) * 10.0 ** (0.4 * d[ek].astype(np.float64))
            flux_corr[b] = fc
            mag_band[b] = np.where(fc > 0, 23.9 - 2.5 * np.log10(fc), np.nan)
            band_ok[b] = (
                (d[ok_k] == 1) if ok_k in d else np.isfinite(fc)
            )
        else:
            flux_corr[b] = np.full(n_rows, np.nan)
            mag_band[b] = np.full(n_rows, np.nan)
            band_ok[b] = np.zeros(n_rows, dtype=bool)

    hists: dict[str, np.ndarray] = {}
    for b in ALL_BANDS:
        # Only count a band on tiles where that band actually covers >= 50% of galaxies.
        cov = np.mean(band_ok[b][det_gal] & np.isfinite(flux_corr[b][det_gal])) if np.any(det_gal) else 0.0
        if cov >= 0.5 and np.isfinite(area):
            hists[f"mag_det_{b}"] = _hist1d(
                mag_band[b][det_gal], GALAXY_HISTS[f"mag_det_{b}"]
            ) / area
        else:
            hists[f"mag_det_{b}"] = np.full(len(GALAXY_HISTS[f"mag_det_{b}"]) - 1, np.nan)

    # Dust-corrected resolved-galaxy color medians vs r magnitude (deduplicated).
    resolved_gal = det_gal_unique & (d["TRACTOR_RE"] > 0.1)
    color_vs_r = np.full((len(BAND_MINUS_R) + 1, len(COLOR_MAG_EDGES) - 1), np.nan)
    r_bin_res = np.digitize(mag_band["r"], COLOR_MAG_EDGES) - 1
    for j in range(len(COLOR_MAG_EDGES) - 1):
        here = resolved_gal & (r_bin_res == j)
        n_here = int(here.sum())
        if n_here < 10:
            continue
        for i, b in enumerate(BAND_MINUS_R):
            ratio = flux_corr[b][here] / flux_corr["r"][here]
            good = np.isfinite(ratio) & (ratio != 0)
            if good.sum() > 0.8 * n_here:
                med = np.median(ratio[good])
                if med > 0:
                    color_vs_r[i, j] = -2.5 * np.log10(med)
        zp_here = z_phot_obj[here]
        if np.isfinite(zp_here).sum() > 0.5 * n_here:
            color_vs_r[-1, j] = float(np.nanmean(zp_here))

    # Survey preselection and 5-branch metacal selection/weights.
    from ..nz import inputs as nz_inputs
    from ..sample import pipeline

    keep = pipeline.preselect(d, selection, [tile])[1][-1] & open_sky
    pick = np.flatnonzero(keep)
    rows = {k: v[pick] for k, v in d.items()}
    z_pick = z_phot_obj[pick]
    dnn_pick = d_nn_all[pick]
    n_blend_pick = rows["N_BLEND"].astype(np.float64)
    fracflux_pick = rows["FRACFLUX_r"].astype(np.float64) if "FRACFLUX_r" in rows else np.full(len(pick), np.nan)
    mag_pick = {b: mag_band[b][pick] for b in ALL_BANDS}
    ok_pick = {b: band_ok[b][pick] for b in ALL_BANDS}

    # Response accumulators: sums[b] = [count, sum_w, sum_w_e1_score, sum_w_e2_score,
    #                                   sum_w_g1_raw, sum_w_g2_raw, sum_g1_raw, sum_g2_raw]
    resp_sums: dict[str, np.ndarray] = {
        k: np.zeros((len(edges) - 1, 5, 8), dtype=np.float64)
        for k, edges in RESPONSE_BINS.items()
    }
    matched_g_sums = np.zeros((len(MATCHED_G_EDGES) - 1, 5, 8), dtype=np.float64)
    # Also store per-branch matched selection for R_shear vs R_sel on key slices.
    branch_sel: list[np.ndarray] = []
    branch_w: list[np.ndarray] = []
    branch_g1s: list[np.ndarray] = []
    branch_g2s: list[np.ndarray] = []
    branch_g1r: list[np.ndarray] = []
    branch_g2r: list[np.ndarray] = []
    branch_r: list[np.ndarray] = []

    for b_idx, B in enumerate(response.BRANCHES):
        c = W.branch(d, B, selection=pick)
        r_b = nz_inputs.row_photometry(rows, B)[0][:, 2]
        s = response.select(c, W.cuts) & (r_b < r_limit)
        w = np.where(s, W.fixed.evaluate(c["snr"], c["size"]), 0.0)
        suffix = response.SUFFIX[B]
        g1_raw = np.nan_to_num(rows[f"NGMIX_G1_{suffix}"])
        g2_raw = np.nan_to_num(rows[f"NGMIX_G2_{suffix}"])
        g1_sc = np.nan_to_num(c["g1"])
        g2_sc = np.nan_to_num(c["g2"])

        branch_sel.append(s)
        branch_w.append(w)
        branch_g1s.append(g1_sc)
        branch_g2s.append(g2_sc)
        branch_g1r.append(g1_raw)
        branch_g2r.append(g2_raw)
        branch_r.append(r_b)

        # Band combination and g/z S/N shares on this branch.
        has_g = (
            (rows[f"NGMIX_HSC_G_{suffix}"] == 1)
            if f"NGMIX_HSC_G_{suffix}" in rows
            else np.zeros(len(pick), dtype=bool)
        )
        has_z = (
            (rows[f"NGMIX_HSC_Z_{suffix}"] == 1)
            if f"NGMIX_HSC_Z_{suffix}" in rows
            else np.zeros(len(pick), dtype=bool)
        )
        snr_r = np.maximum(np.nan_to_num(rows[f"NGMIX_SNR_R_{suffix}"]), 0.0)
        snr_g = (
            np.where(has_g, np.maximum(np.nan_to_num(rows[f"NGMIX_SNR_G_{suffix}"]), 0.0), 0.0)
            if f"NGMIX_SNR_G_{suffix}" in rows
            else np.zeros(len(pick))
        )
        snr_z = (
            np.where(has_z, np.maximum(np.nan_to_num(rows[f"NGMIX_SNR_Z_{suffix}"]), 0.0), 0.0)
            if f"NGMIX_SNR_Z_{suffix}" in rows
            else np.zeros(len(pick))
        )
        snr2_tot = snr_r**2 + snr_g**2 + snr_z**2
        g_share = np.where(snr2_tot > 0, snr_g**2 / snr2_tot, 0.0)
        z_share = np.where(snr2_tot > 0, snr_z**2 / snr2_tot, 0.0)
        combo = np.where(
            has_g & has_z, 3.5, np.where(has_z, 2.5, np.where(has_g, 1.5, 0.5))
        )

        # Isolated Tractor Sersic index validity mask.
        r_tractor = 23.9 - 2.5 * np.log10(np.maximum(rows["FLUX_r"], 1e-30))
        alone = np.abs(r_b - r_tractor) < 0.2
        sersic_b = np.where(alone, rows["TRACTOR_N"], np.nan)

        q_map = {
            "all": np.zeros(len(pick)),
            "r": r_b,
            "T/T_PSF": c["size"],
            "T_gal": rows[f"NGMIX_T_{suffix}"],
            "S/N": c["snr"],
            "sersic_n": sersic_b,
            "photoz": z_pick,
            "d_nn": dnn_pick,
            "n_blend": n_blend_pick,
            "g_share": g_share,
            "weight": w,
            "bands": combo,
        }
        for name, edges in RESPONSE_BINS.items():
            idx = np.digitize(q_map[name], edges) - 1
            for j in range(len(edges) - 1):
                m = s & (idx == j)
                if not np.any(m):
                    continue
                wm = w[m]
                resp_sums[name][j, b_idx] = [
                    float(m.sum()),
                    float(wm.sum()),
                    float((wm * g1_sc[m]).sum()),
                    float((wm * g2_sc[m]).sum()),
                    float((wm * g1_raw[m]).sum()),
                    float((wm * g2_raw[m]).sum()),
                    float(g1_raw[m].sum()),
                    float(g2_raw[m].sum()),
                ]

        if b_idx == 0:
            # NOSHEAR weighted galaxy distributions (what enters the shear!).
            sel0 = s
            w0 = w[sel0]
            g_abs = np.hypot(g1_raw[sel0], g2_raw[sel0])
            g_sc_abs = np.hypot(g1_sc[sel0], g2_sc[sel0])
            score_fac = np.where(g_abs > 1e-4, g_sc_abs / g_abs, 1.0)
            sz0 = c["size"][sel0]
            r0 = r_b[sel0]
            snr0 = c["snr"][sel0]
            snr_r0 = snr_r[sel0]

            for b in ALL_BANDS:
                cov_s = np.mean(ok_pick[b][sel0] & np.isfinite(mag_pick[b][sel0])) if np.any(sel0) else 0.0
                if cov_s >= 0.5 and np.isfinite(area):
                    hists[f"mag_{b}"] = _hist1d(
                        mag_pick[b][sel0], GALAXY_HISTS[f"mag_{b}"], weights=w0
                    ) / area
                else:
                    hists[f"mag_{b}"] = np.full(len(GALAXY_HISTS[f"mag_{b}"]) - 1, np.nan)

            for pair_name in COLOR_PAIRS:
                b1, b2 = pair_name.split("-")
                col = mag_pick[b1][sel0] - mag_pick[b2][sel0]
                cov_c = np.mean(np.isfinite(col)) if len(col) else 0.0
                if cov_c >= 0.5:
                    hists[f"color_{pair_name}"] = _hist1d(
                        col, GALAXY_HISTS[f"color_{pair_name}"], weights=w0
                    )
                else:
                    hists[f"color_{pair_name}"] = np.full(
                        len(GALAXY_HISTS[f"color_{pair_name}"]) - 1, np.nan
                    )

            hists["photoz"] = _hist1d(z_pick[sel0], GALAXY_HISTS["photoz"], weights=w0)
            hists["tomo_bin"] = _hist1d(z_pick[sel0], GALAXY_HISTS["tomo_bin"], weights=w0)
            hists["size_ratio"] = _hist1d(sz0, GALAXY_HISTS["size_ratio"], weights=w0)
            hists["t_gal"] = _hist1d(rows["NGMIX_T_NOSHEAR"][sel0], GALAXY_HISTS["t_gal"], weights=w0)
            hists["ellip_abs"] = _hist1d(g_abs, GALAXY_HISTS["ellip_abs"], weights=w0)
            hists["ellip_abs_unweighted"] = _hist1d(g_abs, GALAXY_HISTS["ellip_abs_unweighted"])
            hists["ellip_abs_compact"] = _hist1d(
                g_abs[sz0 < 1.5], GALAXY_HISTS["ellip_abs_compact"], weights=w0[sz0 < 1.5]
            )
            hists["ellip_abs_resolved"] = _hist1d(
                g_abs[sz0 >= 1.5], GALAXY_HISTS["ellip_abs_resolved"], weights=w0[sz0 >= 1.5]
            )
            hists["ellip_abs_bright"] = _hist1d(
                g_abs[r0 < 23.0], GALAXY_HISTS["ellip_abs_bright"], weights=w0[r0 < 23.0]
            )
            hists["ellip_abs_faint"] = _hist1d(
                g_abs[r0 >= 23.0], GALAXY_HISTS["ellip_abs_faint"], weights=w0[r0 >= 23.0]
            )
            hists["ellip_g1"] = _hist1d(g1_raw[sel0], GALAXY_HISTS["ellip_g1"], weights=w0)
            hists["ellip_g2"] = _hist1d(g2_raw[sel0], GALAXY_HISTS["ellip_g2"], weights=w0)

            sersic0 = sersic_b[sel0]
            hists["sersic_n"] = _hist1d(sersic0, GALAXY_HISTS["sersic_n"], weights=w0)
            hists["sersic_n_bright"] = _hist1d(
                sersic0[r0 < 21.0], GALAXY_HISTS["sersic_n_bright"], weights=w0[r0 < 21.0]
            )
            hists["sersic_n_faint"] = _hist1d(
                sersic0[r0 >= 21.0], GALAXY_HISTS["sersic_n_faint"], weights=w0[r0 >= 21.0]
            )

            hists["snr"] = _hist1d(snr0, GALAXY_HISTS["snr"], weights=w0)
            hists["snr_r"] = _hist1d(snr_r0, GALAXY_HISTS["snr_r"], weights=w0)
            has_g0 = has_g[sel0]
            has_z0 = has_z[sel0]
            if np.mean(has_g0) >= 0.5:
                hists["snr_g_over_r"] = _hist1d(
                    (snr_g[sel0] / np.maximum(snr_r0, 1e-6))[has_g0],
                    GALAXY_HISTS["snr_g_over_r"],
                    weights=w0[has_g0],
                )
            else:
                hists["snr_g_over_r"] = np.full(len(GALAXY_HISTS["snr_g_over_r"]) - 1, np.nan)
            if np.mean(has_z0) >= 0.5:
                hists["snr_z_over_r"] = _hist1d(
                    (snr_z[sel0] / np.maximum(snr_r0, 1e-6))[has_z0],
                    GALAXY_HISTS["snr_z_over_r"],
                    weights=w0[has_z0],
                )
            else:
                hists["snr_z_over_r"] = np.full(len(GALAXY_HISTS["snr_z_over_r"]) - 1, np.nan)

            hists["g_share"] = _hist1d(g_share[sel0], GALAXY_HISTS["g_share"], weights=w0)
            hists["z_share"] = _hist1d(z_share[sel0], GALAXY_HISTS["z_share"], weights=w0)
            hists["band_combo"] = _hist1d(combo[sel0], GALAXY_HISTS["band_combo"], weights=w0)
            hists["weight"] = _hist1d(w0, GALAXY_HISTS["weight"])
            hists["score_factor"] = _hist1d(score_fac, GALAXY_HISTS["score_factor"], weights=w0)
            hists["nearest_neighbor"] = _hist1d(
                dnn_pick[sel0], GALAXY_HISTS["nearest_neighbor"], weights=w0
            )
            hists["n_blend"] = _hist1d(
                np.clip(n_blend_pick[sel0], 1.0, 6.0), GALAXY_HISTS["n_blend"], weights=w0
            )
            hists["fracflux_r"] = _hist1d(
                np.clip(fracflux_pick[sel0], 0.0, 2.99), GALAXY_HISTS["fracflux_r"], weights=w0
            )

            # Scalar weighted diagnostics for summary & mismatch ranking.
            w_sum = float(w0.sum())
            scalars = {
                "area_deg2": float(area),
                "masked_fraction": float(1.0 - open_share) if np.isfinite(open_share) else np.nan,
                "n_selected": float(sel0.sum()),
                "w_sum": w_sum,
                "w_e2_sum": float((w0 * g_abs**2).sum()),
                "e2_sum": float((g_abs**2).sum()),
                "w_g_sc2_sum": float((w0 * g_sc_abs**2).sum()),
                "w_snr_sum": float((w0 * snr0).sum()),
                "w_size_sum": float((w0 * sz0).sum()),
                "w_z_sum": float(np.nansum(w0 * z_pick[sel0])),
                "w_z_valid": float(w0[np.isfinite(z_pick[sel0])].sum()),
                "w_close_2arcsec": float(w0[dnn_pick[sel0] < 2.0].sum()),
                "w_blended": float(w0[n_blend_pick[sel0] > 1].sum()),
            }

    # Matched R_shear binned by NOSHEAR |g| (objects passing both NOSHEAR and each sheared branch).
    g_abs_0 = np.hypot(branch_g1r[0], branch_g2r[0])
    g_bin = np.digitize(g_abs_0, MATCHED_G_EDGES) - 1
    sel0 = branch_sel[0]
    w0_full = branch_w[0]
    for b_idx in range(5):
        m_common = sel0 & branch_sel[b_idx]
        for j in range(len(MATCHED_G_EDGES) - 1):
            m = m_common & (g_bin == j)
            if not np.any(m):
                continue
            wm = w0_full[m]
            matched_g_sums[j, b_idx] = [
                float(m.sum()),
                float(wm.sum()),
                float((wm * branch_g1s[b_idx][m]).sum()),
                float((wm * branch_g2s[b_idx][m]).sum()),
                float((wm * branch_g1r[b_idx][m]).sum()),
                float((wm * branch_g2r[b_idx][m]).sum()),
                float(branch_g1r[b_idx][m].sum()),
                float(branch_g2r[b_idx][m].sum()),
            ]

    return {
        "hists": hists,
        "resp_sums": resp_sums,
        "matched_g_sums": matched_g_sums,
        "color_vs_r": color_vs_r,
        "scalars": scalars,
    }


def _average_sim_galaxy_results(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """Average the 4 sheared simulated catalogs of a pair's first tile."""
    hists = {
        k: np.nanmean([p["hists"][k] for p in parts], axis=0)
        for k in parts[0]["hists"]
    }
    resp_sums = {
        k: np.mean([p["resp_sums"][k] for p in parts], axis=0)
        for k in parts[0]["resp_sums"]
    }
    matched_g_sums = np.mean([p["matched_g_sums"] for p in parts], axis=0)
    color_vs_r = np.nanmean([p["color_vs_r"] for p in parts], axis=0)
    scalars = {
        k: float(np.nanmean([p["scalars"][k] for p in parts]))
        for k in parts[0]["scalars"]
    }
    return {
        "hists": hists,
        "resp_sums": resp_sums,
        "matched_g_sums": matched_g_sums,
        "color_vs_r": color_vs_r,
        "scalars": scalars,
    }


def _response_from_sums(sums: np.ndarray) -> dict[str, np.ndarray]:
    """Compute R_score, R_cell_raw, R_raw, and R_shear/R_sel proxy from (..., 5, 8) sums."""
    # Columns: [0:n, 1:w, 2:w*e1s, 3:w*e2s, 4:w*g1r, 5:w*g2r, 6:g1r, 7:g2r]
    n = sums[..., :, 0]
    w = sums[..., :, 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        e1s = sums[..., :, 2] / w
        e2s = sums[..., :, 3] / w
        g1c = sums[..., :, 4] / w
        g2c = sums[..., :, 5] / w
        g1r = sums[..., :, 6] / n
        g2r = sums[..., :, 7] / n
        r_score = ((e1s[..., 1] - e1s[..., 2]) + (e2s[..., 3] - e2s[..., 4])) / 0.04
        r_cell_raw = ((g1c[..., 1] - g1c[..., 2]) + (g2c[..., 3] - g2c[..., 4])) / 0.04
        r_raw = ((g1r[..., 1] - g1r[..., 2]) + (g2r[..., 3] - g2r[..., 4])) / 0.04
    return {
        "R_score": r_score,
        "R_cell_raw": r_cell_raw,
        "R_raw": r_raw,
        "count": n[..., 0],
        "weight_sum": w[..., 0],
    }


def _jackknife_response(
    sim_sums: np.ndarray,
    real_sums: np.ndarray,
) -> dict[str, dict[str, list[float]]]:
    """Delete-one-pair jackknife on R_score, R_cell_raw, and R_raw."""
    n = sim_sums.shape[0]
    s_tot = _response_from_sums(sim_sums.sum(axis=0))
    r_tot = _response_from_sums(real_sums.sum(axis=0))
    out: dict[str, dict[str, list[float]]] = {}
    idx = np.arange(n)
    for key in ("R_score", "R_cell_raw", "R_raw"):
        s_val = s_tot[key]
        r_val = r_tot[key]
        with np.errstate(invalid="ignore", divide="ignore"):
            rat = np.where(r_val != 0, s_val / r_val, np.nan)
        jk_s = np.empty((n, *s_val.shape))
        jk_r = np.empty((n, *r_val.shape))
        jk_rat = np.empty((n, *rat.shape))
        for i in range(n):
            keep = idx != i
            si = _response_from_sums(sim_sums[keep].sum(axis=0))[key]
            ri = _response_from_sums(real_sums[keep].sum(axis=0))[key]
            jk_s[i] = si
            jk_r[i] = ri
            with np.errstate(invalid="ignore", divide="ignore"):
                jk_rat[i] = np.where(ri != 0, si / ri, np.nan)
        fac = np.sqrt((n - 1.0) / n) if n > 1 else np.nan
        out[key] = {
            "sim": s_val.tolist(),
            "sim_err": (fac * np.sqrt(np.sum((jk_s - jk_s.mean(0)) ** 2, axis=0))).tolist(),
            "real": r_val.tolist(),
            "real_err": (fac * np.sqrt(np.sum((jk_r - jk_r.mean(0)) ** 2, axis=0))).tolist(),
            "cmp": rat.tolist(),
            "cmp_err": (fac * np.sqrt(np.sum((jk_rat - jk_rat.mean(0)) ** 2, axis=0))).tolist(),
            "sim_count": s_tot["count"].tolist(),
            "real_count": r_tot["count"].tolist(),
        }
    return out


def _galaxy_pair_worker(
    rec: dict[str, Any],
    *,
    selection: dict[str, Any],
    photoz_dir: str | None,
    r_limit: float,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    tile = rec["tile"]
    sim_parts = [
        _measure_galaxy_catalog(p, tile, selection=selection, photoz_dir=None, r_limit=r_limit)
        for p in rec["sim_cats"]
    ]
    sim_avg = _average_sim_galaxy_results(sim_parts)
    real_res = _measure_galaxy_catalog(
        rec["real_cat"], tile, selection=selection, photoz_dir=photoz_dir, r_limit=r_limit
    )
    return rec["pair"], sim_avg, real_res


def run_galaxies(
    set_dir: str | Path,
    out_path: str | Path,
    *,
    run_name: str = "survey-4",
    mask_config: str | Path | None = None,
    real_photoz_dir: str | Path | None = None,
    r_limit: float = R_LIMIT_DEFAULT,
    pairs_filter: list[str] | None = None,
    cores: int = 32,
) -> dict[str, Any]:
    """Compute galaxy population and response validation across all first-tile pairs."""
    base = Path(set_dir)
    if real_photoz_dir is None and (base / "real" / "z_phot_v4").is_dir():
        real_photoz_dir = base / "real" / "z_phot_v4"
    selection = yaml.safe_load(Path(mask_config or DEFAULT_MASK_CONFIG).read_text())
    pairs = discover_first_tile_pairs(base, run_name=run_name, pairs_filter=pairs_filter)
    if not pairs:
        raise RuntimeError(f"No completed first-tile pairs found in {base}")

    worker = partial(
        _galaxy_pair_worker,
        selection=selection,
        photoz_dir=str(real_photoz_dir) if real_photoz_dir else None,
        r_limit=r_limit,
    )
    with ProcessPoolExecutor(min(cores, len(pairs))) as pool:
        results = list(pool.map(worker, pairs))

    pair_ids = [r[0] for r in results]
    sim_list = [r[1] for r in results]
    real_list = [r[2] for r in results]

    # Histograms with paired delete-one-pair jackknife.
    # Magnitude counts are density per deg² (not normalized); shape/color/etc. are normalized PDFs
    # AND raw densities are retained for counts.
    density_keys = {f"mag_{b}" for b in ALL_BANDS} | {f"mag_det_{b}" for b in ALL_BANDS}
    hist_out: dict[str, Any] = {}
    for k, edges in GALAXY_HISTS.items():
        s_arr = np.array([x["hists"][k] for x in sim_list])
        r_arr = np.array([x["hists"][k] for x in real_list])
        norm = k not in density_keys
        jk = jackknife_mean_and_ratio(s_arr, r_arr, mode="ratio", normalize=norm)
        if norm:
            widths = np.diff(edges)
            for field in ("sim", "sim_err", "real", "real_err"):
                jk[field] = (np.asarray(jk[field]) / widths).tolist()
        hist_out[k] = {"edges": edges.tolist(), "normalized": norm, **jk}

    # Dust-corrected resolved galaxy colors & v4 photo-z vs r magnitude (difference sim - real).
    s_col = np.array([x["color_vs_r"] for x in sim_list])
    r_col = np.array([x["color_vs_r"] for x in real_list])
    color_vs_r_out: dict[str, Any] = {"r_edges": COLOR_MAG_EDGES.tolist()}
    for i, label in enumerate((*(f"{b}-r" for b in BAND_MINUS_R), "photoz")):
        color_vs_r_out[label] = jackknife_mean_and_ratio(
            s_col[:, i, :], r_col[:, i, :], mode="diff", normalize=False
        )

    # Metacalibration shear response R across all slices.
    resp_out: dict[str, Any] = {}
    for k, edges in RESPONSE_BINS.items():
        s_sums = np.array([x["resp_sums"][k] for x in sim_list])
        r_sums = np.array([x["resp_sums"][k] for x in real_list])
        resp_out[k] = {"edges": edges.tolist(), **_jackknife_response(s_sums, r_sums)}
    s_mg = np.array([x["matched_g_sums"] for x in sim_list])
    r_mg = np.array([x["matched_g_sums"] for x in real_list])
    resp_out["ellip_matched"] = {
        "edges": MATCHED_G_EDGES.tolist(),
        **_jackknife_response(s_mg, r_mg),
    }

    # Headline weighted summary scalars with delete-one-pair jackknife.
    def _summary_vec(items: list[dict[str, Any]]) -> np.ndarray:
        n = len(items)
        out = np.empty((n, 9), dtype=np.float64)
        for i, it in enumerate(items):
            sc = it["scalars"]
            w = max(sc["w_sum"], 1e-30)
            out[i] = [
                sc["n_selected"] / sc["area_deg2"],
                sc["w_sum"] / sc["area_deg2"],
                np.sqrt(sc["w_e2_sum"] / w),
                np.sqrt(sc["e2_sum"] / max(sc["n_selected"], 1.0)),
                sc["w_snr_sum"] / w,
                sc["w_size_sum"] / w,
                sc["w_z_sum"] / max(sc["w_z_valid"], 1e-30),
                sc["w_close_2arcsec"] / w,
                sc["w_blended"] / w,
            ]
        return out

    summary_names = (
        "n_gal_per_deg2",
        "weight_per_deg2",
        "rms_g_weighted",
        "rms_g_unweighted",
        "mean_snr_weighted",
        "mean_size_ratio_weighted",
        "mean_photoz_weighted",
        "close_neighbor_2arcsec_weighted",
        "blended_fraction_weighted",
    )
    s_vec = _summary_vec(sim_list)
    r_vec = _summary_vec(real_list)
    scalars_out = {}
    for i, name in enumerate(summary_names):
        scalars_out[name] = jackknife_mean_and_ratio(
            s_vec[:, i], r_vec[:, i], mode="ratio", normalize=False
        )

    payload = {
        "kind": "galaxy_populations",
        "set_dir": str(base),
        "run_name": run_name,
        "r_limit": float(r_limit),
        "n_pairs": len(pair_ids),
        "pairs": pair_ids,
        "tiles": [p["tile"] for p in pairs],
        "weighting": "score_weighted (W(S/N, T/T_PSF) with radial score shapes, r < 24.5, MASK_NATIVE == 0)",
        "histograms": hist_out,
        "color_vs_r": color_vs_r_out,
        "response": resp_out,
        "scalars": scalars_out,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(payload, indent=1))
    return payload


# ---------------------------------------------------------------------------
# Stars and PSF validation
# ---------------------------------------------------------------------------


def _build_real_starcat_index(set_dir: Path) -> dict[str, str]:
    """Map exposure ID -> real full_starcat HDF5 path."""
    exp_map: dict[str, str] = {}
    for p in sorted((set_dir / "real" / "runs").glob("shard_*/products/full_starcat_*.hdf5")):
        with h5py.File(p, "r") as f:
            if "exposures" in f:
                for exp in f["exposures"].keys():
                    exp_map[exp] = str(p)
    return exp_map


def _measure_star_and_psf_catalog(
    cat_path: str,
    starcat_paths: dict[str, str],
    exposures: list[str],
    tile: str,
    selection: dict[str, Any],
    r_limit: float = R_LIMIT_DEFAULT,
) -> dict[str, Any]:
    """Measure star counts/colors, per-band PSF, focal-plane PSF, and held-out star errors."""
    np.seterr(all="ignore")
    W = response.Weighting.from_config(selection["metacal"])
    with h5py.File(cat_path, "r") as f:
        d = {k: f[k][:] for k in f if f[k].ndim == 1}
    d.pop("PRIMARY", None)
    det0 = d["NGMIX_DETECTED_NOSHEAR"] == 1
    open_sky = d["MASK_NATIVE"] == 0
    mag_auto = d["MAG_AUTO"]
    faint_det = det0 & (mag_auto > 22.0) & (mag_auto < 25.0)
    open_share = float(np.mean(open_sky[faint_det])) if np.any(faint_det) else np.nan
    area = TILE_DEG2 * open_share if np.isfinite(open_share) and open_share > 0 else np.nan

    stars = det0 & open_sky & (d["STAR_FLAG"] == 1)
    gaia_stars = det0 & open_sky & (d["GAIA_STAR"] > 0) if "GAIA_STAR" in d else np.zeros(len(mag_auto), bool)

    mag_b = {}
    ok_b = {}
    for b in ("r", "g", "i", "z"):
        if f"FLUX_{b}" in d and f"EXTINCTION_{b}" in d:
            fc = d[f"FLUX_{b}"].astype(np.float64) * 10.0 ** (0.4 * d[f"EXTINCTION_{b}"].astype(np.float64))
            mag_b[b] = np.where(fc > 0, 23.9 - 2.5 * np.log10(fc), np.nan)
            ok_b[b] = (d[f"OK_{b}"] == 1) if f"OK_{b}" in d else np.isfinite(fc)
        else:
            mag_b[b] = np.full(len(mag_auto), np.nan)
            ok_b[b] = np.zeros(len(mag_auto), dtype=bool)

    hists: dict[str, np.ndarray] = {}
    for b in ("r", "g", "i", "z"):
        cov = np.mean(ok_b[b][stars] & np.isfinite(mag_b[b][stars])) if np.any(stars) else 0.0
        if cov >= 0.5 and np.isfinite(area):
            hists[f"star_mag_{b}"] = _hist1d(mag_b[b][stars], STAR_HISTS[f"star_mag_{b}"]) / area
        else:
            hists[f"star_mag_{b}"] = np.full(len(STAR_HISTS[f"star_mag_{b}"]) - 1, np.nan)
    hists["gaia_mag_r"] = (
        _hist1d(mag_b["r"][gaia_stars], STAR_HISTS["gaia_mag_r"]) / area
        if np.isfinite(area)
        else np.full(len(STAR_HISTS["gaia_mag_r"]) - 1, np.nan)
    )

    star_bright = stars & (mag_b["r"] >= 18.0) & (mag_b["r"] < 21.5)
    for pair_name in ("g-r", "r-i"):
        b1, b2 = pair_name.split("-")
        col = mag_b[b1][star_bright] - mag_b[b2][star_bright]
        if len(col) and np.mean(np.isfinite(col)) >= 0.5:
            hists[f"star_{pair_name}"] = _hist1d(col, STAR_HISTS[f"star_{pair_name}"])
        else:
            hists[f"star_{pair_name}"] = np.full(len(STAR_HISTS[f"star_{pair_name}"]) - 1, np.nan)

    # Red-dwarf observed (un-dereddened) g - r vs predicted SFD E(g - r) on this tile.
    red_dwarf_egr = np.nan
    red_dwarf_gr_obs = np.nan
    if all(k in d for k in ("FLUX_g", "FLUX_r", "FLUX_i", "EXTINCTION_g", "EXTINCTION_r")):
        ri_corr = mag_b["r"] - mag_b["i"]
        mdwarf = star_bright & (ri_corr > 0.7) & (d["FLUX_g"] > 0) & (d["FLUX_r"] > 0)
        if mdwarf.sum() >= 15:
            gr_obs = -2.5 * np.log10(d["FLUX_g"][mdwarf] / d["FLUX_r"][mdwarf])
            egr = d["EXTINCTION_g"][mdwarf] - d["EXTINCTION_r"][mdwarf]
            ok_m = np.isfinite(gr_obs) & np.isfinite(egr)
            if ok_m.sum() >= 15:
                red_dwarf_egr = float(np.median(egr[ok_m]))
                red_dwarf_gr_obs = float(np.median(gr_obs[ok_m]))

    # Chromatic PSF size residual at stars in joint fit (T/T_PSF vs g-r).
    size_all = d["NGMIX_T_NOSHEAR"] / d["NGMIX_T_PSF_RECONV_NOSHEAR"]
    gr_all = mag_b["g"] - mag_b["r"]
    chrom_good = (
        stars
        & (mag_auto >= 18.5)
        & (mag_auto < 20.5)
        & (d["NGMIX_FLAGS_NOSHEAR"] == 0)
        & np.isfinite(gr_all)
        & np.isfinite(size_all)
        & (np.abs(size_all) < 0.3)
    )
    star_size_by_color = np.full(len(STAR_COLOR_EDGES) - 1, np.nan)
    if chrom_good.sum() >= 10:
        cbin = np.digitize(gr_all[chrom_good], STAR_COLOR_EDGES) - 1
        sz_c = size_all[chrom_good]
        for j in range(len(STAR_COLOR_EDGES) - 1):
            m = cbin == j
            if m.sum() >= 3:
                star_size_by_color[j] = float(np.median(sz_c[m]))

    # PSF size & ellipticity per band, weighted as the shear sample enters the shear!
    from ..nz import inputs as nz_inputs
    from ..sample import pipeline

    keep = pipeline.preselect(d, selection, [tile])[1][-1] & open_sky
    pick = np.flatnonzero(keep)
    rows = {k: v[pick] for k, v in d.items()}
    b0 = response.BRANCHES[0]
    c0 = W.branch(d, b0, selection=pick)
    r0 = nz_inputs.row_photometry(rows, b0)[0][:, 2]
    sel0 = response.select(c0, W.cuts) & (r0 < r_limit)
    w0 = W.fixed.evaluate(c0["snr"][sel0], c0["size"][sel0])

    for b, tcol, g1col, g2col, hsc_col in (
        ("r", "NGMIX_T_PSF_ORIG_NOSHEAR", "NGMIX_G1_PSF_ORIG_NOSHEAR", "NGMIX_G2_PSF_ORIG_NOSHEAR", None),
        ("g", "NGMIX_T_PSF_ORIG_G", "NGMIX_G1_PSF_ORIG_G", "NGMIX_G2_PSF_ORIG_G", "NGMIX_HSC_G_NOSHEAR"),
        ("z", "NGMIX_T_PSF_ORIG_Z", "NGMIX_G1_PSF_ORIG_Z", "NGMIX_G2_PSF_ORIG_Z", "NGMIX_HSC_Z_NOSHEAR"),
    ):
        if tcol in rows and (hsc_col is None or hsc_col in rows):
            ok_band = np.ones(sel0.sum(), dtype=bool) if hsc_col is None else (rows[hsc_col][sel0] == 1)
            if ok_band.mean() >= 0.5:
                t_val = rows[tcol][sel0][ok_band]
                fwhm = 2.355 * np.sqrt(np.maximum(t_val, 0.0) / 2.0)
                e1 = rows[g1col][sel0][ok_band]
                e2 = rows[g2col][sel0][ok_band]
                wb = w0[ok_band]
                hists[f"psf_fwhm_{b}"] = _hist1d(fwhm, STAR_HISTS[f"psf_fwhm_{b}"], weights=wb)
                hists[f"psf_e_{b}"] = _hist1d(np.hypot(e1, e2), STAR_HISTS[f"psf_e_{b}"], weights=wb)
                if b == "r":
                    hists["psf_e1_r"] = _hist1d(e1, STAR_HISTS["psf_e1_r"], weights=wb)
                    hists["psf_e2_r"] = _hist1d(e2, STAR_HISTS["psf_e2_r"], weights=wb)
                continue
        hists[f"psf_fwhm_{b}"] = np.full(len(STAR_HISTS[f"psf_fwhm_{b}"]) - 1, np.nan)
        hists[f"psf_e_{b}"] = np.full(len(STAR_HISTS[f"psf_e_{b}"]) - 1, np.nan)
        if b == "r":
            hists["psf_e1_r"] = np.full(len(STAR_HISTS["psf_e1_r"]) - 1, np.nan)
            hists["psf_e2_r"] = np.full(len(STAR_HISTS["psf_e2_r"]) - 1, np.nan)

    # Focal-plane PSF and held-out star PSF model errors from full_starcat.
    ccd_sum = np.zeros((40, 8), dtype=np.float64)  # [n, T_psf, e1_psf, e2_psf, |e_psf|, dT/T, de1, de2]
    fp_sum = np.zeros((len(FP_RAD_EDGES) - 1, 9), dtype=np.float64)  # [n, T_psf, |e_psf|, dT/T, (dT/T)^2, de1, de2, de1^2, de2^2]
    mag_res_sum = np.zeros((len(STAR_RESID_MAG_EDGES) - 1, 7), dtype=np.float64)  # [n, dT/T, (dT/T)^2, de1, de2, de1^2, de2^2]
    dt_hist = np.zeros(len(STAR_HISTS["psf_dt_over_t"]) - 1, dtype=np.float64)
    de1_hist = np.zeros(len(STAR_HISTS["psf_de1"]) - 1, dtype=np.float64)
    de2_hist = np.zeros(len(STAR_HISTS["psf_de2"]) - 1, dtype=np.float64)
    dt_loo_hist = np.zeros(len(STAR_HISTS["psf_dt_loo"]) - 1, dtype=np.float64)
    de1_loo_hist = np.zeros(len(STAR_HISTS["psf_de1_loo"]) - 1, dtype=np.float64)
    de2_loo_hist = np.zeros(len(STAR_HISTS["psf_de2_loo"]) - 1, dtype=np.float64)

    # Open each needed starcat file once.
    by_file: dict[str, list[str]] = {}
    for exp in exposures:
        sp = starcat_paths.get(exp)
        if sp:
            by_file.setdefault(sp, []).append(exp)

    for sp, exp_list in by_file.items():
        with h5py.File(sp, "r") as f:
            for exp in exp_list:
                if "exposures" in f and exp in f["exposures"]:
                    arr = f["exposures"][exp][:]
                    ok = (
                        (arr["HSM_FLAG_STAR"] == 0)
                        & (arr["HSM_FLAG_PSF"] == 0)
                        & (arr["GAIA_BINARY"] == 0)
                        & np.isfinite(arr["HSM_T_PSF"])
                        & (arr["HSM_T_PSF"] > 0.02)
                        & (arr["HSM_T_STAR"] > 0.02)
                    )
                    if np.any(ok):
                        a = arr[ok]
                        t_p = a["HSM_T_PSF"]
                        t_s = a["HSM_T_STAR"]
                        e1_p, e2_p = a["HSM_G1_PSF"], a["HSM_G2_PSF"]
                        e1_s, e2_s = a["HSM_G1_STAR"], a["HSM_G2_STAR"]
                        dt = (t_s - t_p) / t_p
                        de1 = e1_s - e1_p
                        de2 = e2_s - e2_p
                        e_abs = np.hypot(e1_p, e2_p)

                        dt_hist += _hist1d(dt, STAR_HISTS["psf_dt_over_t"])
                        de1_hist += _hist1d(de1, STAR_HISTS["psf_de1"])
                        de2_hist += _hist1d(de2, STAR_HISTS["psf_de2"])

                        # Exposure focal-plane center via circular mean of RA.
                        ra_rad = np.radians(a["RA"])
                        ra_c = np.degrees(np.arctan2(np.mean(np.sin(ra_rad)), np.mean(np.cos(ra_rad)))) % 360.0
                        dec_c = float(np.mean(a["DEC"]))
                        dra = ((a["RA"] - ra_c + 180.0) % 360.0 - 180.0) * np.cos(np.radians(dec_c))
                        ddec = a["DEC"] - dec_c
                        r_fp = np.hypot(dra, ddec)

                        clean_res = (np.abs(dt) < 0.25) & (np.abs(de1) < 0.15) & (np.abs(de2) < 0.15)
                        ccd = a["CCD_NB"]
                        for c_id in np.unique(ccd):
                            if 0 <= c_id < 40:
                                m = (ccd == c_id) & clean_res
                                if np.any(m):
                                    ccd_sum[c_id] += [
                                        float(m.sum()),
                                        float(t_p[m].sum()),
                                        float(e1_p[m].sum()),
                                        float(e2_p[m].sum()),
                                        float(e_abs[m].sum()),
                                        float(dt[m].sum()),
                                        float(de1[m].sum()),
                                        float(de2[m].sum()),
                                    ]
                        rbin = np.digitize(r_fp, FP_RAD_EDGES) - 1
                        for j in range(len(FP_RAD_EDGES) - 1):
                            m = (rbin == j) & clean_res
                            if np.any(m):
                                fp_sum[j] += [
                                    float(m.sum()),
                                    float(t_p[m].sum()),
                                    float(e_abs[m].sum()),
                                    float(dt[m].sum()),
                                    float((dt[m] ** 2).sum()),
                                    float(de1[m].sum()),
                                    float(de2[m].sum()),
                                    float((de1[m] ** 2).sum()),
                                    float((de2[m] ** 2).sum()),
                                ]
                        mbin = np.digitize(a["MAG"], STAR_RESID_MAG_EDGES) - 1
                        for j in range(len(STAR_RESID_MAG_EDGES) - 1):
                            m = (mbin == j) & clean_res
                            if np.any(m):
                                mag_res_sum[j] += [
                                    float(m.sum()),
                                    float(dt[m].sum()),
                                    float((dt[m] ** 2).sum()),
                                    float(de1[m].sum()),
                                    float(de2[m].sum()),
                                    float((de1[m] ** 2).sum()),
                                    float((de2[m] ** 2).sum()),
                                ]

                if "psfex_stars" in f and exp in f["psfex_stars"]:
                    ps = f["psfex_stars"][exp][:]
                    ok_p = (
                        (ps["SINGLE"] == 1)
                        & np.isfinite(ps["DT_LOO"])
                        & np.isfinite(ps["DG1_LOO"])
                        & np.isfinite(ps["DG2_LOO"])
                        & (ps["Y_T"] > 0.02)
                    )
                    if np.any(ok_p):
                        dt_loo_hist += _hist1d(ps["DT_LOO"][ok_p] / ps["Y_T"][ok_p], STAR_HISTS["psf_dt_loo"])
                        de1_loo_hist += _hist1d(ps["DG1_LOO"][ok_p], STAR_HISTS["psf_de1_loo"])
                        de2_loo_hist += _hist1d(ps["DG2_LOO"][ok_p], STAR_HISTS["psf_de2_loo"])

    hists["psf_dt_over_t"] = dt_hist
    hists["psf_de1"] = de1_hist
    hists["psf_de2"] = de2_hist
    hists["psf_dt_loo"] = dt_loo_hist
    hists["psf_de1_loo"] = de1_loo_hist
    hists["psf_de2_loo"] = de2_loo_hist
    return {
        "hists": hists,
        "ccd_sum": ccd_sum,
        "fp_sum": fp_sum,
        "mag_res_sum": mag_res_sum,
        "star_size_by_color": star_size_by_color,
        "red_dwarf_egr": red_dwarf_egr,
        "red_dwarf_gr_obs": red_dwarf_gr_obs,
    }


def _star_pair_worker(
    rec: dict[str, Any],
    *,
    real_exp_map: dict[str, str],
    selection: dict[str, Any],
    r_limit: float,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    tile = rec["tile"]
    exps = rec["exposures"]
    # For simulated starcats, each of the 4 shear runs has full_starcat with the same exposures.
    sim_parts = []
    for cat_p, sc_p in zip(rec["sim_cats"], rec["sim_starcats"], strict=False):
        sim_exp_map = {e: sc_p for e in exps}
        sim_parts.append(
            _measure_star_and_psf_catalog(
                cat_p, sim_exp_map, exps, tile, selection, r_limit=r_limit
            )
        )
    sim_avg = {
        "hists": {
            k: np.nanmean([p["hists"][k] for p in sim_parts], axis=0)
            for k in sim_parts[0]["hists"]
        },
        "ccd_sum": np.mean([p["ccd_sum"] for p in sim_parts], axis=0),
        "fp_sum": np.mean([p["fp_sum"] for p in sim_parts], axis=0),
        "mag_res_sum": np.mean([p["mag_res_sum"] for p in sim_parts], axis=0),
        "star_size_by_color": np.nanmean(
            [p["star_size_by_color"] for p in sim_parts], axis=0
        ),
        "red_dwarf_egr": float(np.nanmean([p["red_dwarf_egr"] for p in sim_parts])),
        "red_dwarf_gr_obs": float(np.nanmean([p["red_dwarf_gr_obs"] for p in sim_parts])),
    }
    real_res = _measure_star_and_psf_catalog(
        rec["real_cat"], real_exp_map, exps, tile, selection, r_limit=r_limit
    )
    return rec["pair"], sim_avg, real_res


def _jackknife_weighted_moments(
    sim_sums: np.ndarray,
    real_sums: np.ndarray,
    col_num: int,
    *,
    col_sq: int | None = None,
    mode: str = "diff",
    fwhm: bool = False,
) -> dict[str, list[float]]:
    """Jackknife on mean (or rms if col_sq is given, or FWHM if fwhm=True) from additive sums."""
    n = sim_sums.shape[0]
    idx = np.arange(n)

    def _eval(arr: np.ndarray) -> np.ndarray:
        tot = arr.sum(axis=0)
        cnt = tot[..., 0]
        with np.errstate(invalid="ignore", divide="ignore"):
            if col_sq is not None:
                m = tot[..., col_num] / cnt
                v = np.maximum(tot[..., col_sq] / cnt - m**2, 0.0)
                return np.where(cnt > 0, np.sqrt(v), np.nan)
            val = np.where(cnt > 0, tot[..., col_num] / cnt, np.nan)
            if fwhm:
                val = 2.355 * np.sqrt(np.maximum(val, 0.0) / 2.0)
            return val

    s_all = _eval(sim_sums)
    r_all = _eval(real_sums)
    with np.errstate(invalid="ignore", divide="ignore"):
        c_all = np.where(r_all != 0, s_all / r_all, np.nan) if mode == "ratio" else s_all - r_all

    jk_s = np.empty((n, *s_all.shape))
    jk_r = np.empty((n, *r_all.shape))
    jk_c = np.empty((n, *c_all.shape))
    for i in range(n):
        keep = idx != i
        si, ri = _eval(sim_sums[keep]), _eval(real_sums[keep])
        jk_s[i], jk_r[i] = si, ri
        with np.errstate(invalid="ignore", divide="ignore"):
            jk_c[i] = np.where(ri != 0, si / ri, np.nan) if mode == "ratio" else si - ri

    fac = np.sqrt((n - 1.0) / n) if n > 1 else np.nan

    def _err(a: np.ndarray) -> list[float]:
        return (fac * np.sqrt(np.nansum((a - np.nanmean(a, axis=0)) ** 2, axis=0))).tolist()

    return {
        "sim": s_all.tolist(),
        "sim_err": _err(jk_s),
        "real": r_all.tolist(),
        "real_err": _err(jk_r),
        "cmp": c_all.tolist(),
        "cmp_err": _err(jk_c),
    }


def run_stars(
    set_dir: str | Path,
    out_path: str | Path,
    *,
    run_name: str = "survey-4",
    mask_config: str | Path | None = None,
    r_limit: float = R_LIMIT_DEFAULT,
    pairs_filter: list[str] | None = None,
    cores: int = 32,
) -> dict[str, Any]:
    """Compute star counts, per-band PSF, focal-plane PSF, and held-out star errors."""
    base = Path(set_dir)
    selection = yaml.safe_load(Path(mask_config or DEFAULT_MASK_CONFIG).read_text())
    pairs = discover_first_tile_pairs(base, run_name=run_name, pairs_filter=pairs_filter)
    if not pairs:
        raise RuntimeError(f"No completed first-tile pairs found in {base}")
    real_exp_map = _build_real_starcat_index(base)

    worker = partial(
        _star_pair_worker,
        real_exp_map=real_exp_map,
        selection=selection,
        r_limit=r_limit,
    )
    with ProcessPoolExecutor(min(cores, len(pairs))) as pool:
        results = list(pool.map(worker, pairs))

    pair_ids = [r[0] for r in results]
    sim_list = [r[1] for r in results]
    real_list = [r[2] for r in results]

    density_keys = {f"star_mag_{b}" for b in ("r", "g", "i", "z")} | {"gaia_mag_r"}
    hist_out: dict[str, Any] = {}
    for k, edges in STAR_HISTS.items():
        s_arr = np.array([x["hists"][k] for x in sim_list])
        r_arr = np.array([x["hists"][k] for x in real_list])
        norm = k not in density_keys
        jk = jackknife_mean_and_ratio(s_arr, r_arr, mode="ratio", normalize=norm)
        if norm:
            widths = np.diff(edges)
            for field in ("sim", "sim_err", "real", "real_err"):
                jk[field] = (np.asarray(jk[field]) / widths).tolist()
        hist_out[k] = {"edges": edges.tolist(), "normalized": norm, **jk}

    s_ccd = np.array([x["ccd_sum"] for x in sim_list])
    r_ccd = np.array([x["ccd_sum"] for x in real_list])
    s_fp = np.array([x["fp_sum"] for x in sim_list])
    r_fp = np.array([x["fp_sum"] for x in real_list])
    s_mr = np.array([x["mag_res_sum"] for x in sim_list])
    r_mr = np.array([x["mag_res_sum"] for x in real_list])
    s_col = np.array([x["star_size_by_color"] for x in sim_list])
    r_col = np.array([x["star_size_by_color"] for x in real_list])

    # Red-dwarf observed g - r vs SFD E(g - r) binned across tiles + linear slope with JK.
    egr_arr = np.array([x["red_dwarf_egr"] for x in real_list], dtype=float)
    s_rd = np.array([x["red_dwarf_gr_obs"] for x in sim_list], dtype=float)
    r_rd = np.array([x["red_dwarf_gr_obs"] for x in real_list], dtype=float)
    n_eb = len(DUST_EGR_EDGES) - 1
    s_rd_mat = np.full((len(pair_ids), n_eb), np.nan)
    r_rd_mat = np.full((len(pair_ids), n_eb), np.nan)
    ebin = np.digitize(egr_arr, DUST_EGR_EDGES) - 1
    for i in range(len(pair_ids)):
        j = ebin[i]
        if 0 <= j < n_eb and np.isfinite(s_rd[i]) and np.isfinite(r_rd[i]):
            s_rd_mat[i, j] = s_rd[i]
            r_rd_mat[i, j] = r_rd[i]
    rd_valid = np.isfinite(egr_arr) & np.isfinite(s_rd) & np.isfinite(r_rd)
    rd_slopes: dict[str, Any] = {}
    if rd_valid.sum() >= 5:
        ex, sy, ry = egr_arr[rd_valid], s_rd[rd_valid], r_rd[rd_valid]
        s_sl = float(np.polyfit(ex, sy, 1)[0])
        r_sl = float(np.polyfit(ex, ry, 1)[0])
        m_v = len(ex)
        jk_s = np.array([np.polyfit(np.delete(ex, i), np.delete(sy, i), 1)[0] for i in range(m_v)])
        jk_r = np.array([np.polyfit(np.delete(ex, i), np.delete(ry, i), 1)[0] for i in range(m_v)])
        fac_v = np.sqrt((m_v - 1.0) / m_v)
        rd_slopes = {
            "sim": s_sl,
            "sim_err": float(fac_v * np.sqrt(np.sum((jk_s - jk_s.mean()) ** 2))),
            "real": r_sl,
            "real_err": float(fac_v * np.sqrt(np.sum((jk_r - jk_r.mean()) ** 2))),
            "diff": float(s_sl - r_sl),
            "diff_err": float(fac_v * np.sqrt(np.sum(((jk_s - jk_r) - np.mean(jk_s - jk_r)) ** 2))),
            "n_tiles": int(m_v),
        }

    payload = {
        "kind": "star_psf_validation",
        "set_dir": str(base),
        "run_name": run_name,
        "n_pairs": len(pair_ids),
        "pairs": pair_ids,
        "histograms": hist_out,
        "focal_plane_radial": {
            "edges_deg": FP_RAD_EDGES.tolist(),
            "fwhm": _jackknife_weighted_moments(s_fp, r_fp, 1, mode="ratio", fwhm=True),
            "e_abs": _jackknife_weighted_moments(s_fp, r_fp, 2, mode="ratio"),
            "dt_over_t_mean": _jackknife_weighted_moments(s_fp, r_fp, 3, mode="diff"),
            "dt_over_t_rms": _jackknife_weighted_moments(s_fp, r_fp, 3, col_sq=4, mode="ratio"),
            "de1_rms": _jackknife_weighted_moments(s_fp, r_fp, 5, col_sq=7, mode="ratio"),
            "de2_rms": _jackknife_weighted_moments(s_fp, r_fp, 6, col_sq=8, mode="ratio"),
        },
        "per_ccd": {
            "ccd_ids": list(range(40)),
            "fwhm": _jackknife_weighted_moments(s_ccd, r_ccd, 1, mode="ratio", fwhm=True),
            "e1": _jackknife_weighted_moments(s_ccd, r_ccd, 2, mode="diff"),
            "e2": _jackknife_weighted_moments(s_ccd, r_ccd, 3, mode="diff"),
            "e_abs": _jackknife_weighted_moments(s_ccd, r_ccd, 4, mode="ratio"),
            "dt_over_t": _jackknife_weighted_moments(s_ccd, r_ccd, 5, mode="diff"),
        },
        "residuals_by_mag": {
            "mag_edges": STAR_RESID_MAG_EDGES.tolist(),
            "dt_over_t_mean": _jackknife_weighted_moments(s_mr, r_mr, 1, mode="diff"),
            "dt_over_t_rms": _jackknife_weighted_moments(s_mr, r_mr, 1, col_sq=2, mode="ratio"),
            "de1_rms": _jackknife_weighted_moments(s_mr, r_mr, 3, col_sq=5, mode="ratio"),
            "de2_rms": _jackknife_weighted_moments(s_mr, r_mr, 4, col_sq=6, mode="ratio"),
        },
        "star_size_by_color": {
            "gr_edges": STAR_COLOR_EDGES.tolist(),
            **jackknife_mean_and_ratio(s_col, r_col, mode="diff", normalize=False),
        },
        "red_dwarf_dust": {
            "egr_edges": DUST_EGR_EDGES.tolist(),
            **jackknife_mean_and_ratio(s_rd_mat, r_rd_mat, mode="diff", normalize=False),
            "slope": rd_slopes,
        },
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(payload, indent=1))
    return payload


# ---------------------------------------------------------------------------
# Tile-level image conditions (100 pairs) + pixel-level exposure/artifact stats
# ---------------------------------------------------------------------------


def _measure_tile_image_conditions(path: str) -> dict[str, Any]:
    """Sky noise, 5-sigma depth, leftover sky, exposures/visits, and masked area on one tile."""
    np.seterr(all="ignore")
    with h5py.File(path, "r") as f:
        d = {k: f[k][:] for k in f if f[k].ndim == 1}
    det0 = d["NGMIX_DETECTED_NOSHEAR"] == 1
    open_sky = d["MASK_NATIVE"] == 0
    mag = d["MAG_AUTO"]
    gal = det0 & open_sky & (d["STAR_FLAG"] == 0)
    faint = gal & (mag >= 24.0) & (mag < 25.0)
    faint_all = det0 & (mag >= 22.0) & (mag < 25.0)
    masked_frac = float(1.0 - np.mean(open_sky[faint_all])) if np.any(faint_all) else np.nan

    noise_uJy: dict[str, float] = {}
    depth_5sig: dict[str, float] = {}
    skysig_med: dict[str, float] = {}
    hists: dict[str, np.ndarray] = {}

    for b in ALL_BANDS:
        fek = f"FLUXERR_{b}"
        sk = f"SKYSIG_{b}"
        ok_k = f"OK_{b}"
        has_band = False
        if fek in d and np.any(faint):
            ok_m = (d[ok_k][faint] == 1) if ok_k in d else np.ones(faint.sum(), bool)
            fe = d[fek][faint][ok_m]
            fe = fe[np.isfinite(fe) & (fe > 0) & (fe < 50.0)]
            if len(fe) >= max(50, int(0.5 * faint.sum())):
                has_band = True
                med_fe = float(np.median(fe))
                noise_uJy[b] = med_fe
                depth_5sig[b] = float(23.9 - 2.5 * np.log10(5.0 * med_fe))
        if not has_band:
            noise_uJy[b] = np.nan
            depth_5sig[b] = np.nan

        if has_band and sk in d:
            sv = d[sk][gal]
            sv = sv[np.isfinite(sv)]
            if len(sv) >= 50:
                skysig_med[b] = float(np.median(sv))
                hists[f"skysig_{b}"] = _hist1d(sv, IMAGE_HISTS[f"skysig_{b}"])
            else:
                skysig_med[b] = np.nan
                hists[f"skysig_{b}"] = np.full(len(IMAGE_HISTS[f"skysig_{b}"]) - 1, np.nan)
        else:
            skysig_med[b] = np.nan
            hists[f"skysig_{b}"] = np.full(len(IMAGE_HISTS[f"skysig_{b}"]) - 1, np.nan)

    hists["n_epoch"] = _hist1d(d["N_EPOCH"][gal], IMAGE_HISTS["n_epoch"])
    if "NGMIX_N_VISITS_G" in d and np.any(d["NGMIX_N_VISITS_G"][gal] > 0):
        hists["n_visits_g"] = _hist1d(d["NGMIX_N_VISITS_G"][gal], IMAGE_HISTS["n_visits_g"])
    else:
        hists["n_visits_g"] = np.full(len(IMAGE_HISTS["n_visits_g"]) - 1, np.nan)
    if "NGMIX_N_VISITS_Z" in d and np.any(d["NGMIX_N_VISITS_Z"][gal] > 0):
        hists["n_visits_z"] = _hist1d(d["NGMIX_N_VISITS_Z"][gal], IMAGE_HISTS["n_visits_z"])
    else:
        hists["n_visits_z"] = np.full(len(IMAGE_HISTS["n_visits_z"]) - 1, np.nan)

    ivar_med = {}
    for b in ("R", "G", "Z"):
        ik = f"NGMIX_IVAR_{b}"
        if ik in d:
            iv = d[ik][gal]
            iv = iv[np.isfinite(iv) & (iv > 0)]
            ivar_med[b.lower()] = float(np.median(iv)) if len(iv) >= 50 else np.nan
        else:
            ivar_med[b.lower()] = np.nan

    return {
        "noise_uJy": noise_uJy,
        "depth_5sig": depth_5sig,
        "skysig_med": skysig_med,
        "ivar_med": ivar_med,
        "masked_fraction": masked_frac,
        "mean_n_epoch": float(np.mean(d["N_EPOCH"][gal])) if np.any(gal) else np.nan,
        "hists": hists,
    }


def _image_pair_worker(rec: dict[str, Any]) -> tuple[str, dict[str, Any], dict[str, Any]]:
    sim_parts = [_measure_tile_image_conditions(p) for p in rec["sim_cats"]]
    sim_avg = {
        "noise_uJy": {b: float(np.nanmean([p["noise_uJy"][b] for p in sim_parts])) for b in ALL_BANDS},
        "depth_5sig": {b: float(np.nanmean([p["depth_5sig"][b] for p in sim_parts])) for b in ALL_BANDS},
        "skysig_med": {b: float(np.nanmean([p["skysig_med"][b] for p in sim_parts])) for b in ALL_BANDS},
        "ivar_med": {b: float(np.nanmean([p["ivar_med"][b] for p in sim_parts])) for b in ("r", "g", "z")},
        "masked_fraction": float(np.nanmean([p["masked_fraction"] for p in sim_parts])),
        "mean_n_epoch": float(np.nanmean([p["mean_n_epoch"] for p in sim_parts])),
        "hists": {
            k: np.nanmean([p["hists"][k] for p in sim_parts], axis=0)
            for k in sim_parts[0]["hists"]
        },
    }
    real_res = _measure_tile_image_conditions(rec["real_cat"])
    return rec["pair"], sim_avg, real_res


def run_images(
    set_dir: str | Path,
    out_path: str | Path,
    *,
    run_name: str = "survey-4",
    pixel_stats_path: str | Path | None = None,
    pairs_filter: list[str] | None = None,
    cores: int = 32,
) -> dict[str, Any]:
    """Compute 100-pair tile image conditions and merge pixel-level exposure stats if given."""
    base = Path(set_dir)
    pairs = discover_first_tile_pairs(base, run_name=run_name, pairs_filter=pairs_filter)
    if not pairs:
        raise RuntimeError(f"No completed first-tile pairs found in {base}")

    with ProcessPoolExecutor(min(cores, len(pairs))) as pool:
        results = list(pool.map(_image_pair_worker, pairs))

    pair_ids = [r[0] for r in results]
    sim_list = [r[1] for r in results]
    real_list = [r[2] for r in results]

    noise_by_band = {}
    depth_by_band = {}
    skysig_by_band = {}
    for b in ALL_BANDS:
        noise_by_band[b] = jackknife_mean_and_ratio(
            np.array([x["noise_uJy"][b] for x in sim_list]),
            np.array([x["noise_uJy"][b] for x in real_list]),
            mode="ratio",
        )
        depth_by_band[b] = jackknife_mean_and_ratio(
            np.array([x["depth_5sig"][b] for x in sim_list]),
            np.array([x["depth_5sig"][b] for x in real_list]),
            mode="diff",
        )
        skysig_by_band[b] = jackknife_mean_and_ratio(
            np.array([x["skysig_med"][b] for x in sim_list]),
            np.array([x["skysig_med"][b] for x in real_list]),
            mode="diff",
        )

    hist_out: dict[str, Any] = {}
    for k in (*(f"skysig_{b}" for b in ALL_BANDS), "n_epoch", "n_visits_g", "n_visits_z"):
        edges = IMAGE_HISTS[k]
        s_arr = np.array([x["hists"][k] for x in sim_list])
        r_arr = np.array([x["hists"][k] for x in real_list])
        jk = jackknife_mean_and_ratio(s_arr, r_arr, mode="ratio", normalize=True)
        widths = np.diff(edges)
        for field in ("sim", "sim_err", "real", "real_err"):
            jk[field] = (np.asarray(jk[field]) / widths).tolist()
        hist_out[k] = {"edges": edges.tolist(), "normalized": True, **jk}

    # Per-tile distributions of masked fraction and 5-sigma depths across the 100 pairs.
    for key, getter in (
        ("masked_fraction", lambda x: x["masked_fraction"]),
        ("depth_r", lambda x: x["depth_5sig"]["r"]),
        ("depth_g", lambda x: x["depth_5sig"]["g"]),
        ("depth_z", lambda x: x["depth_5sig"]["z"]),
    ):
        edges = IMAGE_HISTS[key]
        sv = np.array([getter(x) for x in sim_list])
        rv = np.array([getter(x) for x in real_list])
        # Build per-pair 1-hot histograms so delete-one-pair jackknife gives exact tile-count errors.
        s_oh = np.array([_hist1d(np.array([v]), edges) if np.isfinite(v) else np.full(len(edges) - 1, np.nan) for v in sv])
        r_oh = np.array([_hist1d(np.array([v]), edges) if np.isfinite(v) else np.full(len(edges) - 1, np.nan) for v in rv])
        jk = jackknife_mean_and_ratio(s_oh, r_oh, mode="ratio", normalize=True)
        widths = np.diff(edges)
        for field in ("sim", "sim_err", "real", "real_err"):
            jk[field] = (np.asarray(jk[field]) / widths).tolist()
        hist_out[key] = {"edges": edges.tolist(), "normalized": True, **jk}

    scalars = {
        "masked_fraction": jackknife_mean_and_ratio(
            np.array([x["masked_fraction"] for x in sim_list]),
            np.array([x["masked_fraction"] for x in real_list]),
            mode="ratio",
        ),
        "mean_n_epoch": jackknife_mean_and_ratio(
            np.array([x["mean_n_epoch"] for x in sim_list]),
            np.array([x["mean_n_epoch"] for x in real_list]),
            mode="ratio",
        ),
        "ngmix_noise_r": jackknife_mean_and_ratio(
            np.array([1.0 / np.sqrt(x["ivar_med"]["r"]) for x in sim_list]),
            np.array([1.0 / np.sqrt(x["ivar_med"]["r"]) for x in real_list]),
            mode="ratio",
        ),
        "ngmix_noise_g": jackknife_mean_and_ratio(
            np.array([1.0 / np.sqrt(x["ivar_med"]["g"]) for x in sim_list]),
            np.array([1.0 / np.sqrt(x["ivar_med"]["g"]) for x in real_list]),
            mode="ratio",
        ),
        "ngmix_noise_z": jackknife_mean_and_ratio(
            np.array([1.0 / np.sqrt(x["ivar_med"]["z"]) for x in sim_list]),
            np.array([1.0 / np.sqrt(x["ivar_med"]["z"]) for x in real_list]),
            mode="ratio",
        ),
    }

    payload: dict[str, Any] = {
        "kind": "image_exposure_validation",
        "set_dir": str(base),
        "run_name": run_name,
        "n_pairs": len(pair_ids),
        "pairs": pair_ids,
        "noise_uJy_by_band": noise_by_band,
        "depth_5sig_by_band": depth_by_band,
        "skysig_med_by_band": skysig_by_band,
        "histograms": hist_out,
        "scalars": scalars,
    }
    if pixel_stats_path is not None and Path(pixel_stats_path).is_file():
        payload["pixels"] = json.loads(Path(pixel_stats_path).read_text())

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(payload, indent=1))
    return payload


# ---------------------------------------------------------------------------
# Pixel-level image & exposure artifact measurements on redrawn pairs
# ---------------------------------------------------------------------------


def _blank_sky_stats(img: np.ndarray, bad: np.ndarray | None = None) -> dict[str, Any]:
    """White noise, pixel MAD, skewness, 2D sky slope, and lag-(dx,dy) autocorrelation."""
    a = np.asarray(img, dtype=np.float64)
    ny, nx = a.shape
    mask = np.isfinite(a) & (a != 0.0)
    if bad is not None:
        mask &= ~bad
    # Trim 32-pixel prescan/overscan borders when full MegaCam CCD size.
    if nx >= 2112:
        mask[:, :32] = False
        mask[:, -32:] = False
    vals = a[mask]
    if len(vals) < 1000:
        return {"ok": False}
    med = float(np.median(vals))
    mad = float(1.4826 * np.median(np.abs(vals - med)))
    if not np.isfinite(mad) or mad <= 0:
        return {"ok": False}
    # Blank-sky pixels: within +-3.5 sigma of median, dilated 1 px to reject source wings.
    blank = mask & (np.abs(a - med) < 3.5 * mad)
    # Vertical-difference white noise (immune to row-correlated pickup / serial CTI).
    v_ok = blank[1:, :] & blank[:-1, :]
    dv = a[1:, :][v_ok] - a[:-1, :][v_ok]
    white_rms = float(1.4826 * np.median(np.abs(dv)) / np.sqrt(2.0)) if len(dv) > 500 else np.nan
    bvals = a[blank] - med
    std_b = float(np.std(bvals))
    skew = float(np.mean((bvals / std_b) ** 3)) if std_b > 0 else np.nan

    # 2D linear sky slope over 4x8 coarse blocks (fraction of white noise across CCD).
    gy, gx = 8, 4
    by_s, bx_s = ny // gy, nx // gx
    xs, ys, zs = [], [], []
    for iy in range(gy):
        for ix in range(gx):
            sub = a[iy * by_s : (iy + 1) * by_s, ix * bx_s : (ix + 1) * bx_s]
            sb = blank[iy * by_s : (iy + 1) * by_s, ix * bx_s : (ix + 1) * bx_s]
            if sb.sum() > 200:
                xs.append((ix + 0.5) / gx - 0.5)
                ys.append((iy + 0.5) / gy - 0.5)
                zs.append(float(np.median(sub[sb]) - med))
    z = a - med
    if len(zs) >= 6 and np.isfinite(white_rms) and white_rms > 0:
        X = np.c_[np.ones(len(zs)), xs, ys]
        coef, *_ = np.linalg.lstsq(X, zs, rcond=None)
        slope_pct = float(100.0 * np.hypot(coef[1], coef[2]) / white_rms)
        # Subtract 2D linear sky plane so pixel autocorrelation measures noise correlation, not sky slope.
        xx_n = (np.arange(nx, dtype=np.float64) + 0.5) / nx - 0.5
        yy_n = (np.arange(ny, dtype=np.float64) + 0.5) / ny - 0.5
        plane = coef[0] + coef[1] * xx_n[None, :] + coef[2] * yy_n[:, None]
        z_flat = z - plane
    else:
        slope_pct = np.nan
        z_flat = z

    # Pixel-to-pixel autocorrelation on plane-subtracted blank sky at lags (1,0), (2,0), (0,1), (0,2), (1,1).
    var = float(np.mean(z_flat[blank] ** 2))
    acorr = {}
    for name, (dy, dx) in (
        ("dx1", (0, 1)),
        ("dx2", (0, 2)),
        ("dy1", (1, 0)),
        ("dy2", (2, 0)),
        ("diag", (1, 1)),
    ):
        s0 = (slice(0, ny - dy), slice(0, nx - dx))
        s1 = (slice(dy, ny), slice(dx, nx))
        ok = blank[s0] & blank[s1]
        if ok.sum() > 1000 and var > 0:
            acorr[name] = float(np.mean(z_flat[s0][ok] * z_flat[s1][ok]) / var)
        else:
            acorr[name] = np.nan

    # Dead pixels (exact 0 ADU inside science area) & adjacent sky profile 1..8 px.
    sci = np.ones((ny, nx), dtype=bool)
    if nx >= 2112:
        sci[:, :32] = False
        sci[:, -32:] = False
    dead = sci & (a == 0.0)
    dead_frac = float(dead.sum() / sci.sum())
    adj_prof = np.full(8, np.nan)
    if dead.sum() >= 50:
        # Columns with many dead pixels (bad columns).
        bad_cols = np.flatnonzero(dead.mean(axis=0) > 0.05)
        if len(bad_cols):
            for dist in range(1, 9):
                vals_d = []
                for col in bad_cols:
                    for c2 in (col - dist, col + dist):
                        if 32 <= c2 < nx - 32:
                            ok_c = blank[:, c2] & ~dead[:, c2]
                            if ok_c.sum() > 50:
                                vals_d.append(np.median(z[ok_c, c2]) / white_rms)
                if vals_d:
                    adj_prof[dist - 1] = float(np.median(vals_d))

    # Saturated/bleeding pixels (MegaCam delivered ceiling ~32,760 ADU).
    sat_frac = float((sci & (a >= 30000.0)).sum() / sci.sum())

    return {
        "ok": True,
        "white_rms": white_rms,
        "mad": mad,
        "skewness": skew,
        "acorr": acorr,
        "sky_slope_pct": slope_pct,
        "dead_frac": dead_frac,
        "bad_col_adj_sigma": adj_prof.tolist(),
        "sat_frac": sat_frac,
    }


def _detect_cr_and_trails_ccd(
    img: np.ndarray,
    white_rms: float,
    exptime: float,
    *,
    sat_thresh: float = 50000.0,
) -> dict[str, Any]:
    """Detect sharp cosmic-ray hits, serial CTI trails, and long linear satellite trails on one CCD.

    Uses identical Laplacian sharpness & connected-component criteria on real
    and simulated exposures (avoiding external binary dependencies while matching
    weightmask's sharpness detection physics).
    """
    from scipy.ndimage import label, median_filter

    a = np.asarray(img, dtype=np.float64)
    ny, nx = a.shape
    x0, x1 = (32, nx - 32) if nx >= 2112 else (0, nx)
    sub = a[:, x0:x1]
    med = float(np.median(sub[sub != 0.0])) if np.any(sub != 0.0) else 0.0
    z = sub - med
    if not np.isfinite(white_rms) or white_rms <= 0:
        return {"n_cr_150s": np.nan, "cr_area": [], "cr_length": [], "cr_flux": [], "cti_trail": np.full(7, np.nan).tolist(), "has_trail": 0.0}

    # 3x3 median difference isolates sharp cosmic-ray spikes cleanly from smooth stars/galaxies.
    bg3 = median_filter(z, size=3)
    lap = z - bg3
    # Exclude bright star cores where PSF core gradients are large.
    cr_pix = (lap > 7.0 * white_rms) & (z > 8.0 * white_rms) & (bg3 < 40.0 * white_rms) & (sub != 0.0)
    lbl, n_comp = label(cr_pix)
    areas, lengths, fluxes = [], [], []
    # Also accumulate serial CTI trail (lag 2..8 along rows behind isolated sharp hits).
    cti_num = np.zeros(7, dtype=np.float64)
    cti_den = np.zeros(7, dtype=np.float64)
    if n_comp > 0:
        from scipy.ndimage import find_objects

        slices = find_objects(lbl)
        h_s, w_s = z.shape
        for cid, sl in enumerate(slices, start=1):
            if sl is None:
                continue
            sy, sx = sl
            comp = lbl[sy, sx] == cid
            npix = int(comp.sum())
            dy = sy.stop - sy.start
            dx = sx.stop - sx.start
            length = float(np.hypot(dy, dx))
            flux = float(z[sy, sx][comp].sum())
            areas.append(npix)
            lengths.append(length)
            fluxes.append(flux)
            # Isolated compact CR hit for serial CTI trail (along +x readout direction vs -x).
            if 1 <= npix <= 6 and 1000.0 < flux < sat_thresh:
                cy = (sy.start + sy.stop) // 2
                cx = (sx.start + sx.stop) // 2
                if 10 <= cx < w_s - 10 and 2 <= cy < h_s - 2:
                    # Ensure clean local background around the hit.
                    if np.max(np.abs(z[cy - 2 : cy + 3, cx - 9 : cx - 1])) < 8.0 * white_rms:
                        for lag_i, lag in enumerate(range(2, 9)):
                            diff = z[cy, cx + lag] - z[cy, cx - lag]
                            if abs(diff) < 10.0 * white_rms:
                                cti_num[lag_i] += diff * flux
                                cti_den[lag_i] += flux * flux

    n_cr_150s = float(len(areas) * (150.0 / max(exptime, 1.0)))
    cti_trail = np.where(cti_den > 0, 1e4 * cti_num / cti_den, np.nan)

    # Satellite trail check: long non-vertical linear ridge (>300 px, dx > 25 px so vertical star bleeds are excluded).
    ridge = (z > 2.5 * white_rms) & (z < 5000.0) & (sub != 0.0)
    rlbl, rn = label(ridge)
    has_trail = 0.0
    if rn > 0:
        from scipy.ndimage import find_objects

        for rid, sl in enumerate(find_objects(rlbl), start=1):
            if sl is None:
                continue
            dy = sl[0].stop - sl[0].start
            dx = sl[1].stop - sl[1].start
            span = float(np.hypot(dy, dx))
            if span < 300.0 or dx < 25 or dy < 25:
                continue
            comp = rlbl[sl] == rid
            npix = int(comp.sum())
            # Exclude bright star bleeding cores inside the bounding box.
            if np.max(sub[sl]) > 25000.0:
                continue
            if npix >= 200 and (span * span / max(npix, 1)) > 12.0:
                has_trail = 1.0
                break

    return {
        "n_cr_150s": n_cr_150s,
        "cr_area": areas,
        "cr_length": lengths,
        "cr_flux": fluxes,
        "cti_trail": cti_trail.tolist(),
        "has_trail": has_trail,
    }


def _bright_star_radial_profile(
    exp_fits_path: str,
    gaia_h5_path: str | None,
    *,
    max_stars: int = 8,
) -> tuple[np.ndarray, float]:
    """Measure median radial surface brightness profile (2" to 70") around G=9..12.5 stars."""
    from astropy.io import fits
    from astropy.wcs import WCS

    rad_edges_arcsec = np.geomspace(2.0, 70.0, 15)
    rad_edges_px = rad_edges_arcsec / 0.1857
    prof_rows = []
    spike_ratios = []

    if gaia_h5_path is None or not Path(gaia_h5_path).is_file():
        return np.full(len(rad_edges_arcsec) - 1, np.nan), np.nan

    # Read bright Gaia stars from gaia_dr4.h5, gaia_dr3_colours_unions.h5, or bright_stars/*.npz.
    ra_s, dec_s, g_s = [], [], []
    gp = Path(gaia_h5_path)
    if gp.suffix == ".npz":
        z = np.load(gp)
        g = z["phot_g_mean_mag"]
        m = (g >= 8.5) & (g <= 12.8)
        if np.any(m):
            ra_s.append(z["ra"][m])
            dec_s.append(z["dec"][m])
            g_s.append(g[m])
    else:
        with h5py.File(gp, "r") as gf:
            keys_low = {k.lower(): k for k in gf.keys()}
            if {"ra", "dec", "phot_g_mean_mag"} <= set(keys_low):
                g = gf[keys_low["phot_g_mean_mag"]][:]
                m = (g >= 8.5) & (g <= 12.8)
                if np.any(m):
                    ra_s.append(gf[keys_low["ra"]][:][m])
                    dec_s.append(gf[keys_low["dec"]][:][m])
                    g_s.append(g[m])
            else:
                for k in gf.keys():
                    obj = gf[k]
                    if isinstance(obj, h5py.Group):
                        gk = {c.lower(): c for c in obj.keys()}
                        if {"ra", "dec", "phot_g_mean_mag"} <= set(gk):
                            g = obj[gk["phot_g_mean_mag"]][:]
                            m = (g >= 8.5) & (g <= 12.8)
                            if np.any(m):
                                ra_s.append(obj[gk["ra"]][:][m])
                                dec_s.append(obj[gk["dec"]][:][m])
                                g_s.append(g[m])
    if not ra_s:
        return np.full(len(rad_edges_arcsec) - 1, np.nan), np.nan
    s_ra = np.concatenate(ra_s)
    s_dec = np.concatenate(dec_s)
    s_g = np.concatenate(g_s)

    with fits.open(exp_fits_path, memmap=False) as hdul:
        for hdu in hdul[1:]:
            if hdu.data is None or hdu.data.ndim != 2:
                continue
            w = WCS(hdu.header)
            ny, nx = hdu.data.shape
            px, py = w.all_world2pix(s_ra, s_dec, 0)
            inside = (px > 420) & (px < nx - 420) & (py > 420) & (py < ny - 420)
            if not np.any(inside):
                continue
            a = hdu.data.astype(np.float64)
            med = float(np.median(a[a != 0.0]))
            zp = float(hdu.header.get("PHOT_ZP", 30.0))
            for x0, y0, gm in zip(px[inside], py[inside], s_g[inside], strict=False):
                ix, iy = int(round(x0)), int(round(y0))
                R = 390
                cut = a[iy - R : iy + R + 1, ix - R : ix + R + 1] - med
                yy, xx = np.mgrid[-R : R + 1, -R : R + 1]
                rr = np.hypot(xx, yy)
                # Normalize by total star flux expected from G mag (approx r ~ G).
                flux_ref = 10.0 ** (0.4 * (zp - gm))
                if flux_ref <= 0:
                    continue
                # Exclude vertical bleeding strip (|dx| <= 4) from circular halo profile.
                no_bleed = np.abs(xx) > 4
                row = np.full(len(rad_edges_px) - 1, np.nan)
                for j in range(len(rad_edges_px) - 1):
                    ring = no_bleed & (rr >= rad_edges_px[j]) & (rr < rad_edges_px[j + 1])
                    if ring.sum() > 20:
                        row[j] = float(np.median(cut[ring]) / flux_ref)
                prof_rows.append(row)
                # Diffraction spikes (horizontal |dy| <= 3, 25 < |dx| < 120) vs diagonal at same radius.
                sp_mask = (np.abs(yy) <= 3) & (np.abs(xx) > 25) & (np.abs(xx) < 120)
                dg_mask = (np.abs(np.abs(xx) - np.abs(yy)) <= 4) & (rr > 25) & (rr < 120)
                if sp_mask.sum() > 20 and dg_mask.sum() > 20:
                    spike_ratios.append(
                        float((np.median(cut[sp_mask]) - np.median(cut[dg_mask])) / flux_ref)
                    )
                if len(prof_rows) >= max_stars:
                    break
            if len(prof_rows) >= max_stars:
                break

    if not prof_rows:
        return np.full(len(rad_edges_arcsec) - 1, np.nan), np.nan
    return np.nanmedian(prof_rows, axis=0), float(np.nanmedian(spike_ratios)) if spike_ratios else np.nan


def _measure_single_exposure_pair(
    sim_fits: str,
    real_fits: str,
    *,
    sim_gaia: str | None = None,
    real_gaia: str | None = None,
    ccd_stride: int = 2,
) -> dict[str, Any]:
    """Measure blank-sky noise, correlations, CRs, trails, bad columns, and bright stars on one exposure pair."""
    from astropy.io import fits

    cr_len_edges = np.geomspace(1.0, 60.0, 19)
    cr_flux_edges = np.geomspace(200.0, 2e5, 21)
    cr_count_edges = np.linspace(0.0, 1200.0, 25)
    slope_edges = np.linspace(0.0, 20.0, 21)

    out = {}
    for which, path, gaia_p in (("sim", sim_fits, sim_gaia), ("real", real_fits, real_gaia)):
        white_list, mad_list, skew_list, slope_list, dead_list, sat_list = [], [], [], [], [], []
        acorr_lists: dict[str, list[float]] = {k: [] for k in ("dx1", "dx2", "dy1", "dy2", "diag")}
        adj_list = []
        cr_counts, cr_lens, cr_fluxes, cti_list, trail_flags = [], [], [], [], []
        with fits.open(path, memmap=False) as hdul:
            exptime = float(hdul[0].header.get("EXPTIME", hdul[1].header.get("EXPTIME", 150.0)))
            hdus = [h for h in hdul[1:] if h.data is not None and h.data.ndim == 2]
            for hdu in hdus[:: max(1, ccd_stride)]:
                st = _blank_sky_stats(hdu.data)
                if not st.get("ok"):
                    continue
                white_list.append(st["white_rms"])
                mad_list.append(st["mad"])
                skew_list.append(st["skewness"])
                slope_list.append(st["sky_slope_pct"])
                dead_list.append(st["dead_frac"])
                sat_list.append(st["sat_frac"])
                adj_list.append(st["bad_col_adj_sigma"])
                for k, v in st["acorr"].items():
                    acorr_lists[k].append(v)
                cr = _detect_cr_and_trails_ccd(hdu.data, st["white_rms"], exptime)
                cr_counts.append(cr["n_cr_150s"])
                cr_lens.extend(cr["cr_length"])
                cr_fluxes.extend(cr["cr_flux"])
                cti_list.append(cr["cti_trail"])
                trail_flags.append(cr["has_trail"])

        star_prof, spike_excess = _bright_star_radial_profile(path, gaia_p)
        out[which] = {
            "white_rms": float(np.nanmedian(white_list)) if white_list else np.nan,
            "mad": float(np.nanmedian(mad_list)) if mad_list else np.nan,
            "skewness": float(np.nanmedian(skew_list)) if skew_list else np.nan,
            "sky_slope_pct": float(np.nanmedian(slope_list)) if slope_list else np.nan,
            "dead_frac": float(np.nanmean(dead_list)) if dead_list else np.nan,
            "sat_frac": float(np.nanmean(sat_list)) if sat_list else np.nan,
            "acorr": {k: float(np.nanmedian(v)) if v else np.nan for k, v in acorr_lists.items()},
            "bad_col_adj_sigma": np.nanmedian(adj_list, axis=0).tolist() if adj_list else [np.nan] * 8,
            "cr_per_ccd_150s": float(np.nanmedian(cr_counts)) if cr_counts else np.nan,
            "trail_ccd_rate": float(np.nanmean(trail_flags)) if trail_flags else np.nan,
            "cti_trail": np.nanmedian(cti_list, axis=0).tolist() if cti_list else [np.nan] * 7,
            "star_profile": star_prof.tolist(),
            "spike_excess": float(spike_excess) if np.isfinite(spike_excess) else np.nan,
            "hists": {
                "cr_count": _hist1d(np.asarray(cr_counts), cr_count_edges).tolist(),
                "cr_length": _hist1d(np.asarray(cr_lens), cr_len_edges).tolist(),
                "cr_flux": _hist1d(np.asarray(cr_fluxes), cr_flux_edges).tolist(),
                "sky_slope": _hist1d(np.asarray(slope_list), slope_edges).tolist(),
            },
        }
    return out


def _run_one_pixel_job(
    args: tuple[str, str, str | None, str | None, int],
) -> dict[str, Any]:
    s_f, r_f, sg, rg, stride = args
    return _measure_single_exposure_pair(
        s_f, r_f, sim_gaia=sg, real_gaia=rg, ccd_stride=stride
    )


def _coadd_blank_acorr(fits_path: str) -> dict[str, float]:
    """Measure blank-sky white noise, MAD, and lag-1 pixel autocorrelation on a coadd cutout."""
    from astropy.io import fits

    with fits.open(fits_path, memmap=False) as hdul:
        img = None
        for hdu in hdul:
            if hdu.data is not None and hdu.data.ndim == 2:
                img = hdu.data
                break
    if img is None:
        return {"mad": np.nan, "dx1": np.nan, "dy1": np.nan, "diag": np.nan}
    ny, nx = img.shape
    # Sample central 2048x2048 region for fast, clean blank-sky statistics.
    cy, cx = ny // 2, nx // 2
    hw = min(1024, cy, cx)
    st = _blank_sky_stats(img[cy - hw : cy + hw, cx - hw : cx + hw])
    if not st.get("ok"):
        return {"mad": np.nan, "dx1": np.nan, "dy1": np.nan, "diag": np.nan}
    return {
        "mad": st["mad"],
        "dx1": st["acorr"]["dx1"],
        "dy1": st["acorr"]["dy1"],
        "diag": st["acorr"]["diag"],
    }


def run_pixels(
    manifest_path: str | Path,
    out_path: str | Path,
    *,
    ccd_stride: int = 2,
    cores: int = 16,
) -> dict[str, Any]:
    """Run pixel-level exposure & artifact comparison from a JSON manifest of redrawn pairs.

    The manifest maps ``pairs`` -> list of ``{"pair": ..., "tile": ...,
    "exposures": [{"exp": ..., "sim": ..., "real": ...}], "sim_gaia": ...,
    "real_gaia": ..., "coadds": {"r": {"sim": ..., "real": ...}, ...}}``, plus
    optional ``opt_in`` dictionary recording measured rates/bounds for effects
    that stay off by default in calibration pairs (asteroids, Subaru ghosts,
    cirrus glow, dust-map mismatch).
    """
    manifest = json.loads(Path(manifest_path).read_text())
    pair_entries = manifest["pairs"]
    jobs = []
    job_meta = []
    for p_rec in pair_entries:
        for e in p_rec["exposures"]:
            jobs.append(
                (e["sim"], e["real"], p_rec.get("sim_gaia"), p_rec.get("real_gaia"), ccd_stride)
            )
            job_meta.append((p_rec["pair"], e["exp"]))

    with ProcessPoolExecutor(min(cores, max(1, len(jobs)))) as pool:
        exp_results = list(pool.map(_run_one_pixel_job, jobs))

    # Optional coadd noise correlation per band.
    coadd_bands = sorted(
        {b for p_rec in pair_entries for b in p_rec.get("coadds", {}).keys()}
    )
    coadd_acorr_out: dict[str, Any] = {}
    if coadd_bands:
        for b in coadd_bands:
            s_dx, r_dx, s_dy, r_dy, s_mad, r_mad = [], [], [], [], [], []
            for p_rec in pair_entries:
                cb = p_rec.get("coadds", {}).get(b)
                if cb and Path(cb["sim"]).is_file() and Path(cb["real"]).is_file():
                    sc = _coadd_blank_acorr(cb["sim"])
                    rc = _coadd_blank_acorr(cb["real"])
                    s_dx.append(sc["dx1"])
                    r_dx.append(rc["dx1"])
                    s_dy.append(sc["dy1"])
                    r_dy.append(rc["dy1"])
                    s_mad.append(sc["mad"])
                    r_mad.append(rc["mad"])
            if s_dx:
                coadd_acorr_out[b] = {
                    "dx1": jackknife_mean_and_ratio(np.array(s_dx), np.array(r_dx), mode="diff"),
                    "dy1": jackknife_mean_and_ratio(np.array(s_dy), np.array(r_dy), mode="diff"),
                    "mad": jackknife_mean_and_ratio(np.array(s_mad), np.array(r_mad), mode="ratio"),
                }

    # Aggregate per pair so jackknife is over pairs of tiles.
    by_pair: dict[str, list[dict[str, Any]]] = {}
    for (pair, _), res in zip(job_meta, exp_results, strict=True):
        by_pair.setdefault(pair, []).append(res)

    pair_ids = sorted(by_pair)
    cr_len_edges = np.geomspace(1.0, 60.0, 19).tolist()
    cr_flux_edges = np.geomspace(200.0, 2e5, 21).tolist()
    cr_count_edges = np.linspace(0.0, 1200.0, 25).tolist()
    slope_edges = np.linspace(0.0, 20.0, 21).tolist()
    star_rad_edges = np.geomspace(2.0, 70.0, 15).tolist()

    def _pair_scalar(which: str, key: str) -> np.ndarray:
        return np.array([np.nanmean([r[which][key] for r in by_pair[p]]) for p in pair_ids])

    def _pair_vec(which: str, key: str) -> np.ndarray:
        return np.array([np.nanmean([r[which][key] for r in by_pair[p]], axis=0) for p in pair_ids])

    def _pair_hist(which: str, key: str) -> np.ndarray:
        return np.array([np.nansum([r[which]["hists"][key] for r in by_pair[p]], axis=0) for p in pair_ids])

    scalars = {}
    for key in ("white_rms", "mad", "skewness", "sky_slope_pct", "dead_frac", "sat_frac", "cr_per_ccd_150s", "trail_ccd_rate", "spike_excess"):
        scalars[key] = jackknife_mean_and_ratio(_pair_scalar("sim", key), _pair_scalar("real", key), mode="ratio")

    acorr_lags = ("dx1", "dx2", "dy1", "dy2", "diag")
    acorr = {
        lag: jackknife_mean_and_ratio(
            np.array([np.nanmean([r["sim"]["acorr"][lag] for r in by_pair[p]]) for p in pair_ids]),
            np.array([np.nanmean([r["real"]["acorr"][lag] for r in by_pair[p]]) for p in pair_ids]),
            mode="diff",
        )
        for lag in acorr_lags
    }

    hists = {}
    for key, edges in (
        ("cr_count", cr_count_edges),
        ("cr_length", cr_len_edges),
        ("cr_flux", cr_flux_edges),
        ("sky_slope", slope_edges),
    ):
        jk = jackknife_mean_and_ratio(_pair_hist("sim", key), _pair_hist("real", key), mode="ratio", normalize=True)
        widths = np.diff(edges)
        for field in ("sim", "sim_err", "real", "real_err"):
            jk[field] = (np.asarray(jk[field]) / widths).tolist()
        hists[key] = {"edges": edges, "normalized": True, **jk}

    payload = {
        "kind": "pixel_exposure_validation",
        "n_pairs": len(pair_ids),
        "n_exposures": len(jobs),
        "pairs": pair_ids,
        "scalars": scalars,
        "acorr": acorr,
        "coadd_acorr": coadd_acorr_out,
        "bad_col_adj_sigma": {
            "dist_px": list(range(1, 9)),
            **jackknife_mean_and_ratio(
                _pair_vec("sim", "bad_col_adj_sigma"),
                _pair_vec("real", "bad_col_adj_sigma"),
                mode="diff",
            ),
        },
        "cti_trail": {
            "lag_px": list(range(2, 9)),
            **jackknife_mean_and_ratio(
                _pair_vec("sim", "cti_trail"),
                _pair_vec("real", "cti_trail"),
                mode="diff",
            ),
        },
        "bright_star_profile": {
            "radius_arcsec_edges": star_rad_edges,
            **jackknife_mean_and_ratio(
                _pair_vec("sim", "star_profile"),
                _pair_vec("real", "star_profile"),
                mode="ratio",
            ),
        },
        "histograms": hists,
        "opt_in_effects": manifest.get("opt_in", {}),
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(payload, indent=1))
    return payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name in ("galaxies", "stars", "images"):
        p = sub.add_parser(name)
        p.add_argument("--set-dir", required=True, help="Calibration-pair directory (or fetch manifest JSON)")
        p.add_argument("--run-name", default="survey-4")
        p.add_argument("--pairs", nargs="*", default=None)
        p.add_argument("--cores", type=int, default=32)
        p.add_argument("--out", required=True)
        if name in ("galaxies", "stars"):
            p.add_argument("--mask-config", default=None)
            p.add_argument("--r-limit", type=float, default=R_LIMIT_DEFAULT)
        if name == "galaxies":
            p.add_argument("--real-photoz", default=None)
        if name == "images":
            p.add_argument("--pixel-stats", default=None)

    pp = sub.add_parser("pixels")
    pp.add_argument("--manifest", required=True)
    pp.add_argument("--ccd-stride", type=int, default=2)
    pp.add_argument("--cores", type=int, default=16)
    pp.add_argument("--out", required=True)

    args = parser.parse_args(argv)

    def _resolve_set_dir(val: str) -> str:
        p = Path(val)
        if p.is_file() and p.suffix == ".json":
            from .. import fetch

            return str(fetch.product(p))
        return val

    if args.cmd == "galaxies":
        run_galaxies(
            _resolve_set_dir(args.set_dir),
            args.out,
            run_name=args.run_name,
            mask_config=args.mask_config,
            real_photoz_dir=args.real_photoz,
            r_limit=args.r_limit,
            pairs_filter=args.pairs,
            cores=args.cores,
        )
    elif args.cmd == "stars":
        run_stars(
            _resolve_set_dir(args.set_dir),
            args.out,
            run_name=args.run_name,
            mask_config=args.mask_config,
            r_limit=args.r_limit,
            pairs_filter=args.pairs,
            cores=args.cores,
        )
    elif args.cmd == "images":
        run_images(
            _resolve_set_dir(args.set_dir),
            args.out,
            run_name=args.run_name,
            pixel_stats_path=args.pixel_stats,
            pairs_filter=args.pairs,
            cores=args.cores,
        )
    elif args.cmd == "pixels":
        run_pixels(
            args.manifest,
            args.out,
            ccd_stride=args.ccd_stride,
            cores=args.cores,
        )


if __name__ == "__main__":
    main()
