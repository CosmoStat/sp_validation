#!/usr/bin/env python3
"""River 4 Wave 13 (Stage 2): Catalogue-Level frostz L1-L5 Forensics:
  A2. w_sys (OFF vs Linear Ridge vs OOF Neural MLP), residual C_ell^{g,sys} across 26 SP maps,
      and 8 sky-footprint splits of w(theta) across L1-L5.
  B1. Direct L1-L5 n_L(z) width audit vs DESI DR1 spec-z matches (BGS/LRG/ELG/QSO) AND
      DESI DR1 clustering-z (w_z) + spec.npz validation: sigma_DESI/sigma_SOM, W_eff ratio,
      predicted X_lens_nz, and 3-sigma outlier-tail fraction.
  B2. Euclid DR1 Wide North MER/VIS (north_h225, 183.9 deg^2, STRICTLY DR1, ZERO Q1)
      spatially-clustered star/artifact/QSO/blend purity, spatial Var(f_star), w_star(theta),
      independent Euclid DR1 photo-z width check, and 6-band colour/magnitude locus.

HARD BLINDING WALL & HYGIENE:
  - ZERO UNIONS galaxy shear columns touched (only RA/Dec lens positions, photometry, SP maps,
    DESI DR1 spec-z, and Euclid DR1 MER/VIS).
  - Strictly Euclid DR1-only (north_h225, ZERO Q1).
  - All temporary files live in $SLURM_TMPDIR.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import h5py
import healpy as hp
import jax
import numpy as np
import treecorr
from astropy.io import fits
from scipy.spatial import cKDTree

jax.config.update("jax_enable_x64", True)

BV_DIR = Path(__file__).resolve().parent
R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
DATA_DIR = R4_DIR / "data"
HW_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")
TMP_DIR = Path(os.environ.get("SLURM_TMPDIR", "/tmp/r4w13_tmp"))
SHAPE_FITS = Path("/project/6001537/cdaley/cosmo-val-v2-tomo-alltiles/catalogue/shape_catalog_tomo.fits")
ZSED_PHOT_DIR = Path("/project/6001537/cmurray/zsed_unions/data/phot_full")
DESI_LSS_DIR = Path("/project/6001537/cdaley/desi-dr1/LSScats-v1.5")
DR1_NORTH_H225_DIR = Path("/project/6001537/cmurray/euclid_spherex/data/galaxies_dr1/north_h225")

if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

_wsys_spec = importlib.util.spec_from_file_location(
    "narcissus_wsys",
    "/project/6001537/cmurray/holiday_watershed/narcissus-river4/src/narcissus/wsys.py",
)
wsys = importlib.util.module_from_spec(_wsys_spec)
_wsys_spec.loader.exec_module(wsys)

from bright_star_mask import (  # noqa: E402
    BIT_TIER2_RECOMMENDED,
    apply_burst5b_healpix_mask,
    load_burst5b_healpix_bitmask,
)
from theory_3x2pt import load_analysis_config  # noqa: E402
from wave4_wsys_and_measure import make_uniform_randoms  # noqa: E402
from wave13_xlens_forensics_model import (  # noqa: E402
    FROSTZ_EDGES_4BIN,
    compute_composite_depth_and_seeing,
    compute_nz_width_metrics,
    predict_xlens_from_clustered_stars,
    predict_xlens_from_nz_ratio,
    select_depth_stratified_quality,
)

THREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def radec_to_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra = np.deg2rad(ra_deg)
    dec = np.deg2rad(dec_deg)
    cd = np.cos(dec)
    return np.column_stack([cd * np.cos(ra), cd * np.sin(ra), np.sin(dec)])


def measure_w_single(
    ra: np.ndarray,
    dec: np.ndarray,
    w: np.ndarray | None,
    rc: treecorr.Catalog,
    rr: treecorr.NNCorrelation,
    tc_nn: dict,
) -> tuple[np.ndarray, np.ndarray]:
    dc = treecorr.Catalog(ra=ra, dec=dec, w=w, ra_units="deg", dec_units="deg")
    dd = treecorr.NNCorrelation(**tc_nn)
    dr = treecorr.NNCorrelation(**tc_nn)
    dd.process(dc)
    dr.process(dc, rc)
    xi, varxi = dd.calculateXi(rr=rr, dr=dr)
    return np.asarray(xi, dtype=np.float64), np.sqrt(np.maximum(np.asarray(varxi, dtype=np.float64), 0.0))


def compute_cl_gsys(
    counts_pix: np.ndarray,
    w_pix: np.ndarray,
    pix_ids: np.ndarray,
    sp_std: np.ndarray,
    feat_names: list[str],
    nside: int = 256,
) -> dict[str, Any]:
    """Compute pixel-level Pearson r(delta_g, SP) and angular cross-power C_ell^{g,sys}
    at nside=256 (ell in [20, 400]) before and after w_sys across all 26 SP maps.
    """
    npix_lo = hp.nside2npix(nside)
    # Downgrade 1024 -> 256 by averaging inside footprint
    th, ph = hp.pix2ang(1024, pix_ids)
    p256 = hp.ang2pix(nside, th, ph)

    # Pixel-level Pearson r at nside=1024
    y_raw = np.asarray(counts_pix, dtype=np.float64)
    y_w = y_raw * np.asarray(w_pix, dtype=np.float64)
    d_raw = y_raw / max(float(np.mean(y_raw)), 1e-12) - 1.0
    d_w = y_w / max(float(np.mean(y_w)), 1e-12) - 1.0
    std_raw = max(float(np.std(d_raw)), 1e-12)
    std_w = max(float(np.std(d_w)), 1e-12)

    # Build nside=256 maps
    cnt_256 = np.bincount(p256, minlength=npix_lo).astype(np.float64)
    mask_256 = cnt_256 > 0
    f_sky = float(np.mean(mask_256))
    m_raw = np.zeros(npix_lo, dtype=np.float64)
    m_w = np.zeros(npix_lo, dtype=np.float64)
    m_raw[mask_256] = np.bincount(p256, weights=d_raw, minlength=npix_lo)[mask_256] / cnt_256[mask_256]
    m_w[mask_256] = np.bincount(p256, weights=d_w, minlength=npix_lo)[mask_256] / cnt_256[mask_256]
    m_raw[mask_256] -= np.mean(m_raw[mask_256])
    m_w[mask_256] -= np.mean(m_w[mask_256])

    lmax = 400
    cl_gg_raw = hp.anafast(m_raw, lmax=lmax) / max(f_sky, 1e-6)
    cl_gg_w = hp.anafast(m_w, lmax=lmax) / max(f_sky, 1e-6)
    ell_band = (np.arange(lmax + 1) >= 20) & (np.arange(lmax + 1) <= 300)

    # Compute C_ell^{g,sys}^2 / (C_ell^{sys,sys} * C_ell^{gg}) fractional systematic power for key maps
    per_feat = {}
    for j, fn in enumerate(feat_names):
        s = sp_std[:, j]
        r_raw = float(np.mean(d_raw * s) / std_raw)
        r_w = float(np.mean(d_w * s) / std_w)
        # Only compute anafast for top drivers or all 26 (26 calls at nside=256 takes ~0.5s total!)
        m_s = np.zeros(npix_lo, dtype=np.float64)
        m_s[mask_256] = np.bincount(p256, weights=s, minlength=npix_lo)[mask_256] / cnt_256[mask_256]
        m_s[mask_256] -= np.mean(m_s[mask_256])
        cl_ss = hp.anafast(m_s, lmax=lmax) / max(f_sky, 1e-6)
        cl_gs_raw = hp.anafast(m_raw, m_s, lmax=lmax) / max(f_sky, 1e-6)
        cl_gs_w = hp.anafast(m_w, m_s, lmax=lmax) / max(f_sky, 1e-6)
        # Fractional systematic power C_ell^{g,sys}^2 / (C_ell^{sys,sys} * C_ell^{gg}) averaged over ell in [20, 300]
        frac_raw = float(np.mean((cl_gs_raw[ell_band] ** 2) / np.maximum(cl_ss[ell_band] * np.maximum(cl_gg_raw[ell_band], 1e-12), 1e-24)))
        frac_w = float(np.mean((cl_gs_w[ell_band] ** 2) / np.maximum(cl_ss[ell_band] * np.maximum(cl_gg_w[ell_band], 1e-12), 1e-24)))
        per_feat[fn] = {
            "r_raw": round(r_raw, 5),
            "r_wsys": round(r_w, 5),
            "cl_sys_frac_raw": round(frac_raw, 5),
            "cl_sys_frac_wsys": round(frac_w, 5),
        }

    # Sort top 6 by |r_raw| and |r_wsys|
    top_raw = sorted(per_feat.items(), key=lambda kv: abs(kv[1]["r_raw"]), reverse=True)[:6]
    top_wsys = sorted(per_feat.items(), key=lambda kv: abs(kv[1]["r_wsys"]), reverse=True)[:6]
    max_cl_frac_raw = max(v["cl_sys_frac_raw"] for v in per_feat.values())
    max_cl_frac_wsys = max(v["cl_sys_frac_wsys"] for v in per_feat.values())
    return {
        "max_abs_r_raw": round(max(abs(v["r_raw"]) for v in per_feat.values()), 5),
        "max_abs_r_wsys": round(max(abs(v["r_wsys"]) for v in per_feat.values()), 5),
        "max_cl_sys_frac_raw": round(max_cl_frac_raw, 5),
        "max_cl_sys_frac_wsys": round(max_cl_frac_wsys, 5),
        "top_raw": [{ "feature": k, **v } for k, v in top_raw],
        "top_wsys": [{ "feature": k, **v } for k, v in top_wsys],
        "per_feature": per_feat,
    }


def main() -> None:
    t0 = time.time()
    cfg = load_analysis_config()
    tb = cfg["survey"]["theta_binning"]
    tc_nn = {
        "min_sep": float(tb["min_arcmin"]),
        "max_sep": float(tb["max_arcmin"]),
        "nbins": int(tb["nbins"]),
        "sep_units": "arcmin",
        "bin_slop": 0.1,
        "num_threads": THREADS,
    }

    # Load hybrid bundle SOM n_L(z) and theta_arcmin for reference
    hyb = np.load(DATA_DIR / "unions_3x2pt_frostz_prod_5bin_l5_unwise_bright_hybrid_cov_blinded.npz", allow_pickle=True)
    z_l_grid = np.asarray(hyb["z_l"], dtype=np.float64)
    nz_l_som = np.asarray(hyb["nz_l"], dtype=np.float64)
    if nz_l_som.shape[0] == z_l_grid.size and nz_l_som.shape[1] != z_l_grid.size:
        nz_l_som = nz_l_som.T  # -> (5, Nz)
    theta_bundle = np.asarray(hyb["theta_arcmin"], dtype=np.float64)
    w_bundle = np.asarray(hyb["w"], dtype=np.float64)  # (5, 20)
    log(f"Loaded production hybrid bundle SOM nz_l {nz_l_som.shape}, theta {theta_bundle.shape}", t0)

    # -------------------------------------------------------------------------
    # 1. Load clean_5b SP map, Burst 5b mask, and reconstruct exact opt_4bin_strat_q70 (L1-L4) + L5
    # -------------------------------------------------------------------------
    with h5py.File(HW_DATA_DIR / "unions_v2_multiband_sp_nside1024.h5", "r") as hf:
        fp_pix = hf["pix"][:]
        clean_5b = hf["clean_5b"][:].astype(bool)
        all_sp_mat = hf["features"][:].astype(np.float64)
        feat_names = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["feature_names"][:]]

    pix_5b = fp_pix[clean_5b]
    sp_5b = all_sp_mat[clean_5b]
    n_5b = len(pix_5b)
    X_5b, _, _ = wsys.standardize_features(sp_5b)
    fold_5b = wsys.assign_spatial_folds(pix_5b, nside_in=1024, nside_patch=8, n_folds=5, seed=20261214)
    f5b_col = sp_5b[:, feat_names.index("f_5b")]
    depth_5b, seeing_5b = compute_composite_depth_and_seeing(sp_5b, feat_names)
    gal_b_5b = sp_5b[:, feat_names.index("gal_b")]
    stardens_5b = sp_5b[:, feat_names.index("star_density")]
    ebv_5b = sp_5b[:, feat_names.index("ebv_dust")]

    # Compute interior vs boundary flag at nside=1024 (all 8 HEALPix neighbours inside clean_5b)
    pix_set_mask = np.zeros(hp.nside2npix(1024), dtype=bool)
    pix_set_mask[pix_5b] = True
    nbrs = hp.get_all_neighbours(1024, pix_5b)  # (8, n_5b)
    interior_5b = np.all(np.where(nbrs >= 0, pix_set_mask[np.maximum(nbrs, 0)], True), axis=0)
    del pix_set_mask, nbrs

    nside_b5, b5_pix, b5_bits = load_burst5b_healpix_bitmask()

    prep = np.load(TMP_DIR / "frostz_w13_rows.npz")
    fr_rows = prep["rows"]
    with fits.open(SHAPE_FITS, memmap=True) as hdul:
        d = hdul[1].data
        ra_full = np.asarray(d["RA"], dtype=np.float32)
        dec_full = np.asarray(d["Dec"], dtype=np.float32)
        fr_ra = ra_full[fr_rows]
        fr_dec = dec_full[fr_rows]
        del ra_full, dec_full
    gc.collect()

    fr_pix = hp.ang2pix(1024, fr_ra.astype(np.float64), fr_dec.astype(np.float64), lonlat=True)
    idx_5b_raw = np.searchsorted(pix_5b, fr_pix)
    in_5b = (idx_5b_raw < n_5b) & (pix_5b[np.minimum(idx_5b_raw, n_5b - 1)] == fr_pix)
    ra_5b = fr_ra[in_5b]
    dec_5b = fr_dec[in_5b]
    idx_5b = idx_5b_raw[in_5b].astype(np.int32)
    rows_5b = fr_rows[in_5b]
    z50_5b = prep["z50"][in_5b].astype(np.float64)
    sig_5b = prep["sig_rel"][in_5b].astype(np.float64)
    odds_5b = prep["odds"][in_5b].astype(np.float64)
    mref_5b = prep["mref"][in_5b].astype(np.float64)
    del fr_ra, fr_dec, fr_pix, idx_5b_raw, in_5b, fr_rows, prep
    gc.collect()

    keep_rec = apply_burst5b_healpix_mask(ra_5b, dec_5b, nside_b5, b5_pix, b5_bits, bits=BIT_TIER2_RECOMMENDED)
    ra_l = ra_5b[keep_rec].astype(np.float64)
    dec_l = dec_5b[keep_rec].astype(np.float64)
    idx_l = idx_5b[keep_rec]
    rows_l = rows_5b[keep_rec]
    z50_l = z50_5b[keep_rec]
    sig_l = sig_5b[keep_rec]
    odds_l = odds_5b[keep_rec]
    mref_l = mref_5b[keep_rec]
    del ra_5b, dec_5b, idx_5b, rows_5b, z50_5b, sig_5b, odds_5b, mref_5b, keep_rec
    gc.collect()

    sel_4b = select_depth_stratified_quality(
        z50_l, sig_l, odds_l, depth_5b[idx_l], seeing_5b[idx_l],
        bin_edges=FROSTZ_EDGES_4BIN, keep_frac=0.70,
    )
    log(f"Reconstructed opt_4bin_strat_q70 L1-L4 counts: {[int(sel_4b[:, k].sum()) for k in range(4)]}", t0)

    # Load L5_unwise_bright
    l5_cat = np.load(DATA_DIR / "l5_unwise_bright_clean_lens_cat.npz", allow_pickle=True)
    l5_ra = np.asarray(l5_cat["ra"], dtype=np.float64)
    l5_dec = np.asarray(l5_cat["dec"], dtype=np.float64)
    l5_w_prod = np.asarray(l5_cat["w_sys"], dtype=np.float64)
    l5_row = np.asarray(l5_cat["row"], dtype=np.int64)
    l5_z50 = np.asarray(l5_cat["z50"], dtype=np.float64)
    l5_mref = np.asarray(l5_cat["mref"], dtype=np.float64)
    l5_pix = hp.ang2pix(1024, l5_ra, l5_dec, lonlat=True)
    l5_idx_raw = np.searchsorted(pix_5b, l5_pix)
    l5_in_5b = (l5_idx_raw < n_5b) & (pix_5b[np.minimum(l5_idx_raw, n_5b - 1)] == l5_pix)
    l5_idx_5b = np.where(l5_in_5b, l5_idx_raw, 0).astype(np.int32)
    log(f"Loaded L5_unwise_bright: {len(l5_ra):,} lenses (in clean_5b: {int(l5_in_5b.sum()):,})", t0)

    # Build randoms on clean_5b + tier2_recommended
    ran_ra, ran_dec = make_uniform_randoms(pix_5b, 3_000_000, seed=20261218)
    keep_r = apply_burst5b_healpix_mask(ran_ra, ran_dec, nside_b5, b5_pix, b5_bits, bits=BIT_TIER2_RECOMMENDED)
    ran_ra = ran_ra[keep_r]
    ran_dec = ran_dec[keep_r]
    ran_pix = hp.ang2pix(1024, ran_ra, ran_dec, lonlat=True)
    ran_idx = np.searchsorted(pix_5b, ran_pix).astype(np.int32)
    del keep_r, ran_pix
    gc.collect()

    rc_full = treecorr.Catalog(ra=ran_ra, dec=ran_dec, ra_units="deg", dec_units="deg")
    rr_full = treecorr.NNCorrelation(**tc_nn)
    rr_full.process(rc_full)
    theta_tc = np.asarray(rr_full.meanr, dtype=np.float64)
    log(f"Processed full RR on {len(ran_ra):,} randoms.", t0)

    # -------------------------------------------------------------------------
    # 2. AXIS A2: w_sys (OFF vs Linear Ridge vs OOF Neural MLP) & Residual C_ell^{g,sys}
    # -------------------------------------------------------------------------
    log("[Axis A2] Fitting w_sys (OFF / Linear Ridge / OOF MLP) & measuring w(theta) + C_ell^{g,sys}...", t0)
    wsys_forensics: dict[str, Any] = {}
    w_mlp_per_bin: list[np.ndarray] = []

    for k in range(4):
        mk = sel_4b[:, k]
        counts = np.bincount(idx_l[mk], minlength=n_5b).astype(np.float64)
        res_lin = wsys.fit_ridge_wsys(counts, X_5b, l2=25.0, clip=(0.5, 2.0), completeness=f5b_col)
        res_mlp = wsys.fit_mlp_sysnet_wsys(
            counts, X_5b, fold_5b, hidden_dims=(32, 16), l2=5e-3, lr=3e-3,
            n_epochs=80, batch_size=16384, n_ensemble=2, seed=20261218 + k,
            clip=(0.5, 2.0), completeness=f5b_col,
        )
        w_lin_pix = np.asarray(res_lin["weights"], dtype=np.float64)
        w_mlp_pix = np.asarray(res_mlp["weights"], dtype=np.float64)
        w_mlp_per_bin.append(w_mlp_pix)

        ra_k, dec_k, idx_k = ra_l[mk], dec_l[mk], idx_l[mk]
        w_off, _ = measure_w_single(ra_k, dec_k, None, rc_full, rr_full, tc_nn)
        w_lin, _ = measure_w_single(ra_k, dec_k, w_lin_pix[idx_k], rc_full, rr_full, tc_nn)
        w_mlp, _ = measure_w_single(ra_k, dec_k, w_mlp_pix[idx_k], rc_full, rr_full, tc_nn)

        cl_diag = compute_cl_gsys(counts, w_mlp_pix, pix_5b, X_5b, feat_names, nside=256)
        clip_frac = float(np.mean((w_mlp_pix <= 0.501) | (w_mlp_pix >= 1.999)))
        wsys_forensics[f"L{k+1}"] = {
            "n_lenses": int(mk.sum()),
            "ridge_r2": round(float(res_lin["r2"]), 5),
            "wsys_mlp_std": round(float(np.std(w_mlp_pix)), 5),
            "wsys_mlp_clip_frac": round(clip_frac, 5),
            "w_off": [round(float(x), 7) for x in w_off],
            "w_lin": [round(float(x), 7) for x in w_lin],
            "w_mlp": [round(float(x), 7) for x in w_mlp],
            "ratio_mlp_over_off_20_100": round(float(np.mean(w_mlp[(theta_tc >= 20) & (theta_tc <= 100)] / np.maximum(w_off[(theta_tc >= 20) & (theta_tc <= 100)], 1e-12))), 4),
            "ratio_mlp_over_lin_20_100": round(float(np.mean(w_mlp[(theta_tc >= 20) & (theta_tc <= 100)] / np.maximum(w_lin[(theta_tc >= 20) & (theta_tc <= 100)], 1e-12))), 4),
            "ratio_mlp_over_bundle_20_100": round(float(np.mean(w_mlp[(theta_tc >= 20) & (theta_tc <= 100)] / np.maximum(w_bundle[k, (theta_tc >= 20) & (theta_tc <= 100)], 1e-12))), 4),
            "sp_cross_corr": cl_diag,
        }
        log(
            f"  L{k+1}: n={int(mk.sum()):,}, ridge_R2={res_lin['r2']:.4f}, w_mlp_std={np.std(w_mlp_pix):.4f}, "
            f"w_mlp/w_off(20-100')={wsys_forensics[f'L{k+1}']['ratio_mlp_over_off_20_100']:.3f}, "
            f"max|r|: {cl_diag['max_abs_r_raw']:.3f} -> {cl_diag['max_abs_r_wsys']:.3f}, "
            f"max C_l_sys_frac: {cl_diag['max_cl_sys_frac_raw']:.4f} -> {cl_diag['max_cl_sys_frac_wsys']:.4f}",
            t0,
        )

    # L5 w_sys diagnostics (on L5 footprint pix_5b_wise)
    pix_l5_fp = np.asarray(l5_cat["pix_5b_wise"], dtype=np.int64)
    ran_l5_ra, ran_l5_dec = make_uniform_randoms(pix_l5_fp, 1_500_000, seed=20261219)
    keep_r5 = apply_burst5b_healpix_mask(ran_l5_ra, ran_l5_dec, nside_b5, b5_pix, b5_bits, bits=BIT_TIER2_RECOMMENDED)
    ran_l5_ra, ran_l5_dec = ran_l5_ra[keep_r5], ran_l5_dec[keep_r5]
    rc_l5 = treecorr.Catalog(ra=ran_l5_ra, dec=ran_l5_dec, ra_units="deg", dec_units="deg")
    rr_l5 = treecorr.NNCorrelation(**tc_nn)
    rr_l5.process(rc_l5)
    w5_off, _ = measure_w_single(l5_ra, l5_dec, None, rc_l5, rr_l5, tc_nn)
    w5_mlp, _ = measure_w_single(l5_ra, l5_dec, l5_w_prod, rc_l5, rr_l5, tc_nn)
    # Pixel-level SP cross-corr for L5 on pix_5b intersection
    counts_l5 = np.bincount(l5_idx_5b[l5_in_5b], minlength=n_5b).astype(np.float64)
    wsum_l5 = np.bincount(l5_idx_5b[l5_in_5b], weights=l5_w_prod[l5_in_5b], minlength=n_5b).astype(np.float64)
    l5_fp_mask = np.isin(pix_5b, pix_l5_fp)
    w_pix_l5 = np.where(counts_l5 > 0, wsum_l5 / np.maximum(counts_l5, 1.0), 1.0)
    cl_l5 = compute_cl_gsys(counts_l5[l5_fp_mask], w_pix_l5[l5_fp_mask], pix_5b[l5_fp_mask], X_5b[l5_fp_mask], feat_names, nside=256)
    wsys_forensics["L5"] = {
        "n_lenses": int(len(l5_ra)),
        "wsys_mlp_std": round(float(np.std(l5_w_prod)), 5),
        "w_off": [round(float(x), 7) for x in w5_off],
        "w_mlp": [round(float(x), 7) for x in w5_mlp],
        "ratio_mlp_over_off_20_100": round(float(np.mean(w5_mlp[(theta_tc >= 20) & (theta_tc <= 100)] / np.maximum(w5_off[(theta_tc >= 20) & (theta_tc <= 100)], 1e-12))), 4),
        "sp_cross_corr": cl_l5,
    }
    log(
        f"  L5: n={len(l5_ra):,}, w_mlp_std={np.std(l5_w_prod):.4f}, "
        f"w_mlp/w_off(20-100')={wsys_forensics['L5']['ratio_mlp_over_off_20_100']:.3f}, "
        f"max|r|: {cl_l5['max_abs_r_raw']:.3f} -> {cl_l5['max_abs_r_wsys']:.3f}",
        t0,
    )

    # -------------------------------------------------------------------------
    # 3. AXIS A2b: 8 Sky-Footprint Splits of w(theta) across L1-L4 (and L5)
    # -------------------------------------------------------------------------
    log("[Axis A2b] Running 8 sky-footprint splits of w(theta) across L1-L4...", t0)
    ra_pix_5b, dec_pix_5b = hp.pix2ang(1024, pix_5b, lonlat=True)
    split_defs: dict[str, np.ndarray] = {
        "north_vs_south": dec_pix_5b >= np.median(dec_pix_5b),
        "east_vs_west": ra_pix_5b >= np.median(ra_pix_5b),
        "high_vs_low_galb": np.abs(gal_b_5b) >= np.median(np.abs(gal_b_5b)),
        "low_vs_high_stardens": stardens_5b <= np.median(stardens_5b),
        "deep_vs_shallow": depth_5b >= np.median(depth_5b),
        "good_vs_poor_seeing": seeing_5b <= np.median(seeing_5b),
        "low_vs_high_ebv": ebv_5b <= np.median(ebv_5b),
        "interior_vs_boundary": interior_5b,
    }
    footprint_splits: dict[str, Any] = {}
    band_m = (theta_tc >= 15.0) & (theta_tc <= 100.0)
    band_s = (theta_tc >= 6.0) & (theta_tc < 20.0)
    band_l = (theta_tc >= 20.0) & (theta_tc <= 100.0)

    for sname, pix_flag_a in split_defs.items():
        r_a = pix_flag_a[ran_idx]
        r_b = ~r_a
        if int(r_a.sum()) < 50_000 or int(r_b.sum()) < 50_000:
            continue
        rc_a = treecorr.Catalog(ra=ran_ra[r_a], dec=ran_dec[r_a], ra_units="deg", dec_units="deg")
        rr_a = treecorr.NNCorrelation(**tc_nn)
        rr_a.process(rc_a)
        rc_b = treecorr.Catalog(ra=ran_ra[r_b], dec=ran_dec[r_b], ra_units="deg", dec_units="deg")
        rr_b = treecorr.NNCorrelation(**tc_nn)
        rr_b.process(rc_b)

        footprint_splits[sname] = {"frac_A": round(float(np.mean(pix_flag_a)), 4), "bins": {}}
        summary_parts = []
        for k in range(4):
            mk = sel_4b[:, k]
            ra_k, dec_k, idx_k = ra_l[mk], dec_l[mk], idx_l[mk]
            wk = w_mlp_per_bin[k][idx_k]
            fa = pix_flag_a[idx_k]
            wa, _ = measure_w_single(ra_k[fa], dec_k[fa], wk[fa], rc_a, rr_a, tc_nn)
            wb, _ = measure_w_single(ra_k[~fa], dec_k[~fa], wk[~fa], rc_b, rr_b, tc_nn)
            w_ref = np.asarray(wsys_forensics[f"L{k+1}"]["w_mlp"], dtype=np.float64)
            # Fractional difference (w_A - w_B) / w_full in small/large/full bands
            d_all = float(np.mean((wa[band_m] - wb[band_m]) / np.maximum(np.abs(w_ref[band_m]), 1e-6)))
            d_s = float(np.mean((wa[band_s] - wb[band_s]) / np.maximum(np.abs(w_ref[band_s]), 1e-6)))
            d_l = float(np.mean((wa[band_l] - wb[band_l]) / np.maximum(np.abs(w_ref[band_l]), 1e-6)))
            footprint_splits[sname]["bins"][f"L{k+1}"] = {
                "w_A": [round(float(x), 7) for x in wa],
                "w_B": [round(float(x), 7) for x in wb],
                "rel_diff_15_100": round(d_all, 4),
                "rel_diff_6_20": round(d_s, 4),
                "rel_diff_20_100": round(d_l, 4),
            }
            summary_parts.append(f"L{k+1}:{d_all:+.3f}")
        log(f"  Split {sname:22s} (A-B)/full [15-100']: " + ", ".join(summary_parts), t0)

    del ran_ra, ran_dec, ran_idx, rc_full, rr_full, ran_l5_ra, ran_l5_dec, rc_l5, rr_l5
    gc.collect()

    # -------------------------------------------------------------------------
    # 4. TEST B1: Direct L1-L5 n_L(z) Width vs DESI DR1 Spec-z Matches & DESI Clustering-z (w_z)
    # -------------------------------------------------------------------------
    log("[Test B1] Cross-matching L1-L5 against DESI DR1 LSS spec-z (BGS/LRG/ELG/QSO) + auditing DESI w_z...", t0)
    desi_ra_l, desi_dec_l, desi_z_l, desi_tr_l = [], [], [], []
    tracers = ["BGS_BRIGHT", "LRG", "ELG_LOPnotqso", "QSO"]
    for tr_idx, tr in enumerate(tracers):
        for cap in ("NGC", "SGC"):
            p = DESI_LSS_DIR / f"{tr}_{cap}_clustering.dat.fits"
            if not p.exists():
                continue
            with fits.open(p, memmap=True) as hdul:
                dd = hdul[1].data
                desi_ra_l.append(np.asarray(dd["RA"], dtype=np.float64))
                desi_dec_l.append(np.asarray(dd["DEC"], dtype=np.float64))
                desi_z_l.append(np.asarray(dd["Z"], dtype=np.float64))
                desi_tr_l.append(np.full(len(dd), tr_idx, dtype=np.int8))
    desi_ra = np.concatenate(desi_ra_l)
    desi_dec = np.concatenate(desi_dec_l)
    desi_z = np.concatenate(desi_z_l)
    desi_tr = np.concatenate(desi_tr_l)
    del desi_ra_l, desi_dec_l, desi_z_l, desi_tr_l
    log(f"  Loaded {len(desi_ra):,} DESI DR1 LSS spec-z galaxies (BGS/LRG/ELG/QSO).", t0)

    desi_tree = cKDTree(radec_to_xyz(desi_ra, desi_dec))
    r_match_rad = np.deg2rad(1.0 / 3600.0)  # 1.0 arcsec

    # Load DESI clustering-z JSONs + wave8 spec.npz calibration JSON
    wz_4b = json.loads((DATA_DIR / "wave10_desi_clustering_z.json").read_text())
    wz_l5 = json.loads((DATA_DIR / "wave12_l5_bright_desi_wz.json").read_text())
    spec_cal = json.loads((DATA_DIR / "wave8_frostz_selection_nz.json").read_text())

    desi_width_audit: dict[str, Any] = {"z_grid": [round(float(x), 4) for x in z_l_grid], "bins": {}}
    z_edges_hist = np.linspace(0.0, 1.5, 151)
    z_mids_hist = 0.5 * (z_edges_hist[:-1] + z_edges_hist[1:])

    for b_idx in range(5):
        if b_idx < 4:
            mk = sel_4b[:, b_idx]
            ra_b, dec_b = ra_l[mk], dec_l[mk]
        else:
            ra_b, dec_b = l5_ra, l5_dec

        # Production SOM n(z) metrics
        som_m = compute_nz_width_metrics(z_l_grid, nz_l_som[b_idx])

        # Direct DESI DR1 LSS spec-z cross-match (query in chunks to keep RAM low)
        n_b = len(ra_b)
        matched_z_list, matched_tr_list = [], []
        chunk = 500_000
        for s0 in range(0, n_b, chunk):
            xyz = radec_to_xyz(ra_b[s0 : s0 + chunk], dec_b[s0 : s0 + chunk])
            dists, idxs = desi_tree.query(xyz, distance_upper_bound=r_match_rad, workers=THREADS)
            hit = np.isfinite(dists) & (idxs < len(desi_z))
            if np.any(hit):
                matched_z_list.append(desi_z[idxs[hit]])
                matched_tr_list.append(desi_tr[idxs[hit]])
        mz = np.concatenate(matched_z_list) if matched_z_list else np.array([], dtype=np.float64)
        mtr = np.concatenate(matched_tr_list) if matched_tr_list else np.array([], dtype=np.int8)

        hist_spec, _ = np.histogram(mz, bins=z_edges_hist, density=True)
        spec_m = compute_nz_width_metrics(z_mids_hist, hist_spec) if len(mz) > 50 else compute_nz_width_metrics(z_mids_hist, np.zeros_like(z_mids_hist))
        tracer_counts = {tracers[t]: int(np.sum(mtr == t)) for t in range(len(tracers))}

        # DESI clustering-z (w_z) curve from Wave 10 (L1-L4) or Wave 12 (L5)
        if b_idx < 4:
            wz_entry = wz_4b["schemes"]["opt_4bin_strat_q70"][b_idx]
            z_wz = np.asarray(wz_4b["z_mids"], dtype=np.float64)
            y_wz = np.asarray(wz_entry["y_wz_1_5"], dtype=np.float64)
            y_wz_err = np.asarray(wz_entry["y_err_1_5"], dtype=np.float64)
            stretch_wz = float(wz_entry["scale_1_5_hmpc"]["stretch_wz"])
            stretch_wz_err = float(wz_entry["scale_1_5_hmpc"]["stretch_wz_err"])
            dz_wz = float(wz_entry["scale_1_5_hmpc"]["dz_wz"])
            # Also spec.npz val curve from wave8_frostz_selection_nz.json
            sp_curve = spec_cal["opt_4bin_strat_q70"]["nz_curves"][str(b_idx + 1)]
            z_sp = np.asarray(sp_curve["z"], dtype=np.float64)
            nz_sp_deep = np.asarray(sp_curve["nz_deep"], dtype=np.float64)
            nz_sp_all = np.asarray(sp_curve["nz_all"], dtype=np.float64)
            sp_deep_m = compute_nz_width_metrics(z_sp, nz_sp_deep)
            sp_all_m = compute_nz_width_metrics(z_sp, nz_sp_all)
        else:
            z_wz = np.asarray(wz_l5["z_mids"], dtype=np.float64)
            y_wz = np.asarray(wz_l5["y_wz_1_5"], dtype=np.float64)
            y_wz_err = np.asarray(wz_l5["y_err_1_5"], dtype=np.float64)
            stretch_wz = float("nan")
            stretch_wz_err = float("nan")
            dz_wz = float("nan")
            sp_deep_m = None
            sp_all_m = None

        # Evaluate DESI w_z width on positive slices & compare SOM on the SAME z-window (crucial apples-to-apples!)
        valid_wz = np.isfinite(y_wz) & np.isfinite(y_wz_err) & (y_wz_err > 0)
        z_wz_v = z_wz[valid_wz]
        y_wz_pos = np.maximum(y_wz[valid_wz], 0.0)
        wz_range = (float(z_wz_v.min()), float(z_wz_v.max())) if z_wz_v.size >= 2 else None
        wz_m = compute_nz_width_metrics(z_wz_v, y_wz_pos)
        som_in_wz_m = compute_nz_width_metrics(z_l_grid, nz_l_som[b_idx], z_range=wz_range)

        # Predicted X_lens from each n(z) reference
        xl_pred_wz_full = predict_xlens_from_nz_ratio(wz_m["w_eff"], som_m["w_eff"])
        xl_pred_wz_win = predict_xlens_from_nz_ratio(wz_m["w_eff"], som_in_wz_m["w_eff"])
        xl_pred_spec = predict_xlens_from_nz_ratio(spec_m["w_eff"], som_m["w_eff"])
        xl_pred_spdeep = predict_xlens_from_nz_ratio(sp_deep_m["w_eff"], som_m["w_eff"]) if sp_deep_m else float("nan")
        xl_pred_spall = predict_xlens_from_nz_ratio(sp_all_m["w_eff"], som_m["w_eff"]) if sp_all_m else float("nan")

        desi_width_audit["bins"][f"L{b_idx+1}"] = {
            "som_full": {k: round(v, 5) for k, v in som_m.items()},
            "som_in_wz_window": {k: round(v, 5) for k, v in som_in_wz_m.items()},
            "desi_wz_1_5": {
                **{k: round(v, 5) for k, v in wz_m.items()},
                "z_window": list(wz_range) if wz_range else None,
                "stretch_wz_fit": round(stretch_wz, 5) if np.isfinite(stretch_wz) else None,
                "stretch_wz_err": round(stretch_wz_err, 5) if np.isfinite(stretch_wz_err) else None,
                "dz_wz_fit": round(dz_wz, 5) if np.isfinite(dz_wz) else None,
                "z_mids": [round(float(x), 4) for x in z_wz_v],
                "y_wz": [round(float(x), 6) for x in y_wz[valid_wz]],
                "y_wz_err": [round(float(x), 6) for x in y_wz_err[valid_wz]],
            },
            "desi_lss_spec_match": {
                "n_matched": int(len(mz)),
                "tracer_counts": tracer_counts,
                **{k: round(v, 5) for k, v in spec_m.items()},
                "z_mids_hist": [round(float(x), 4) for x in z_mids_hist],
                "nz_hist": [round(float(x), 5) for x in hist_spec],
            },
            "spec_npz_val_deep": {k: round(v, 5) for k, v in sp_deep_m.items()} if sp_deep_m else None,
            "spec_npz_val_all": {k: round(v, 5) for k, v in sp_all_m.items()} if sp_all_m else None,
            "ratios": {
                "sigma_wz_over_som_full": round(wz_m["z_std"] / max(som_m["z_std"], 1e-6), 4),
                "sigma68_wz_over_som_full": round(wz_m["sigma_68"] / max(som_m["sigma_68"], 1e-6), 4),
                "weff_wz_over_som_full": round(wz_m["w_eff"] / max(som_m["w_eff"], 1e-6), 4),
                "weff_wz_over_som_window": round(wz_m["w_eff"] / max(som_in_wz_m["w_eff"], 1e-6), 4),
                "xlens_pred_wz_vs_som_full": round(xl_pred_wz_full, 4),
                "xlens_pred_wz_vs_som_window": round(xl_pred_wz_win, 4),
                "xlens_pred_desi_spec": round(xl_pred_spec, 4),
                "xlens_pred_spec_npz_deep": round(xl_pred_spdeep, 4) if np.isfinite(xl_pred_spdeep) else None,
                "xlens_pred_spec_npz_all": round(xl_pred_spall, 4) if np.isfinite(xl_pred_spall) else None,
            },
        }
        log(
            f"  L{b_idx+1}: SOM(std={som_m['z_std']:.4f}, sig68={som_m['sigma_68']:.4f}, Weff={som_m['w_eff']:.4f}, tail={som_m['tail_frac_3sig']:.3f}) | "
            f"DESI_wz(Weff={wz_m['w_eff']:.4f}, X_pred_full={xl_pred_wz_full:.3f}, X_pred_win={xl_pred_wz_win:.3f}) | "
            f"DESI_spec(n={len(mz):,}, Weff={spec_m['w_eff']:.4f}, X_pred={xl_pred_spec:.3f})",
            t0,
        )

    del desi_tree, desi_ra, desi_dec, desi_z, desi_tr
    gc.collect()

    # -------------------------------------------------------------------------
    # 5. TEST B2: Euclid DR1 Wide North MER/VIS (north_h225, STRICTLY DR1, ZERO Q1)
    #    Spatially-Clustered Star/Artifact Purity, Euclid Photo-z & 6-Band Colour Locus
    # -------------------------------------------------------------------------
    log("[Test B2] Loading Euclid DR1 Wide North (north_h225, STRICTLY DR1, ZERO Q1)...", t0)
    dr1_files = sorted(DR1_NORTH_H225_DIR.glob("dr1_*.fits"))
    dr1_ra_l, dr1_dec_l, dr1_pstar_l, dr1_clstar_l, dr1_clqso_l, dr1_spur_l, dr1_pz_l, dr1_vis_l = (
        [], [], [], [], [], [], [], []
    )
    for fp in dr1_files:
        with fits.open(fp, memmap=True) as hdul:
            dd = hdul[1].data
            dr1_ra_l.append(np.asarray(dd["m_right_ascension"], dtype=np.float64))
            dr1_dec_l.append(np.asarray(dd["m_declination"], dtype=np.float64))
            dr1_pstar_l.append(np.asarray(dd["m_point_like_prob"], dtype=np.float32))
            dr1_clstar_l.append(np.asarray(dd["cl_phz_star_prob"], dtype=np.float32))
            dr1_clqso_l.append(np.asarray(dd["cl_phz_qso_prob"], dtype=np.float32))
            dr1_spur_l.append(np.asarray(dd["m_spurious_flag"], dtype=np.int16))
            dr1_pz_l.append(np.asarray(dd["pz_phz_median"], dtype=np.float32))
            dr1_vis_l.append(np.asarray(dd["pz_flux_vis_unif"], dtype=np.float32))
    dr1_ra = np.concatenate(dr1_ra_l)
    dr1_dec = np.concatenate(dr1_dec_l)
    dr1_pstar = np.concatenate(dr1_pstar_l)
    dr1_clstar = np.concatenate(dr1_clstar_l)
    dr1_clqso = np.concatenate(dr1_clqso_l)
    dr1_spur = np.concatenate(dr1_spur_l)
    dr1_pz = np.concatenate(dr1_pz_l)
    dr1_vis = np.concatenate(dr1_vis_l)
    del dr1_ra_l, dr1_dec_l, dr1_pstar_l, dr1_clstar_l, dr1_clqso_l, dr1_spur_l, dr1_pz_l, dr1_vis_l
    gc.collect()

    ra_min_d, ra_max_d = float(dr1_ra.min()), float(dr1_ra.max())
    dec_min_d, dec_max_d = float(dr1_dec.min()), float(dr1_dec.max())
    log(f"  Loaded {len(dr1_ra):,} Euclid DR1 north_h225 objects in RA=[{ra_min_d:.2f},{ra_max_d:.2f}], Dec=[{dec_min_d:.2f},{dec_max_d:.2f}].", t0)

    dr1_tree = cKDTree(radec_to_xyz(dr1_ra, dr1_dec))
    r_blend_2 = np.deg2rad(2.0 / 3600.0)

    # Build north_h225 overlap randoms for w_star(theta)
    dr1_pix256 = np.unique(hp.ang2pix(256, dr1_ra, dr1_dec, lonlat=True))
    pix_5b_in_dr1_mask = np.isin(hp.ang2pix(256, ra_pix_5b, dec_pix_5b, lonlat=True), dr1_pix256)
    pix_overlap = pix_5b[pix_5b_in_dr1_mask]
    ran_ov_ra, ran_ov_dec = make_uniform_randoms(pix_overlap, 400_000, seed=20261220)
    keep_rov = apply_burst5b_healpix_mask(ran_ov_ra, ran_ov_dec, nside_b5, b5_pix, b5_bits, bits=BIT_TIER2_RECOMMENDED)
    ran_ov_ra, ran_ov_dec = ran_ov_ra[keep_rov], ran_ov_dec[keep_rov]
    rc_ov = treecorr.Catalog(ra=ran_ov_ra, dec=ran_ov_dec, ra_units="deg", dec_units="deg")
    rr_ov = treecorr.NNCorrelation(**tc_nn)
    rr_ov.process(rc_ov)

    # Load 6-band GAaP fluxes (memmap) for colour-magnitude locus comparison
    f_mmap = np.load(ZSED_PHOT_DIR / "f.npy", mmap_mode="r")
    ok_mmap = np.load(ZSED_PHOT_DIR / "ok.npy", mmap_mode="r")

    euclid_purity: dict[str, Any] = {
        "euclid_release": "EUCLID_DR1_ONLY_NO_Q1",
        "n_dr1_sources": int(len(dr1_ra)),
        "overlap_area_deg2": round(float(len(pix_overlap) * hp.nside2pixarea(1024, degrees=True)), 2),
        "bins": {},
    }

    for b_idx in range(5):
        if b_idx < 4:
            mk = sel_4b[:, b_idx]
            ra_b, dec_b, row_b = ra_l[mk], dec_l[mk], rows_l[mk]
        else:
            ra_b, dec_b, row_b = l5_ra, l5_dec, l5_row

        # Colour-magnitude locus on 100k random subsample across full footprint
        rng_c = np.random.default_rng(20261221 + b_idx)
        sub_c = rng_c.choice(len(row_b), size=min(100_000, len(row_b)), replace=False)
        rows_c = np.sort(row_b[sub_c])
        fc = np.asarray(f_mmap[rows_c], dtype=np.float64)
        okc = np.asarray(ok_mmap[rows_c], dtype=bool)
        with np.errstate(divide="ignore", invalid="ignore"):
            mc = np.where(okc & (fc > 0), 23.9 - 2.5 * np.log10(np.maximum(fc, 1e-30)), np.nan)
        ug = mc[:, 0] - mc[:, 1]
        gr = mc[:, 1] - mc[:, 2]
        ri = mc[:, 2] - mc[:, 3]
        iz = mc[:, 3] - mc[:, 4]
        mi = mc[:, 3]
        colour_locus = {
            "g_minus_r_med": round(float(np.nanmedian(gr)), 4),
            "g_minus_r_iqr": round(float(np.nanpercentile(gr, 75) - np.nanpercentile(gr, 25)), 4),
            "r_minus_i_med": round(float(np.nanmedian(ri)), 4),
            "r_minus_i_iqr": round(float(np.nanpercentile(ri, 75) - np.nanpercentile(ri, 25)), 4),
            "i_minus_z_med": round(float(np.nanmedian(iz)), 4),
            "i_minus_z_iqr": round(float(np.nanpercentile(iz, 75) - np.nanpercentile(iz, 25)), 4),
            "u_minus_g_med": round(float(np.nanmedian(ug)), 4),
            "i_mag_med": round(float(np.nanmedian(mi)), 4),
            "i_mag_q90": round(float(np.nanpercentile(mi, 90)), 4),
        }

        # Restrict to north_h225 footprint
        in_box = (ra_b >= ra_min_d) & (ra_b <= ra_max_d) & (dec_b >= dec_min_d) & (dec_b <= dec_max_d)
        ra_ov, dec_ov = ra_b[in_box], dec_b[in_box]
        p256_ov = hp.ang2pix(256, ra_ov, dec_ov, lonlat=True)
        in_dr1_fp = np.isin(p256_ov, dr1_pix256)
        ra_ov, dec_ov = ra_ov[in_dr1_fp], dec_ov[in_dr1_fp]

        xyz_ov = radec_to_xyz(ra_ov, dec_ov)
        # Query k=2 nearest neighbours: 1st = match (<=1"), 2nd = close companion (<=2" blend)
        dists, idxs = dr1_tree.query(xyz_ov, k=2, distance_upper_bound=r_blend_2, workers=THREADS)
        hit1 = np.isfinite(dists[:, 0]) & (dists[:, 0] <= r_match_rad) & (idxs[:, 0] < len(dr1_ra))
        hit2 = hit1 & np.isfinite(dists[:, 1]) & (dists[:, 1] <= r_blend_2) & (idxs[:, 1] < len(dr1_ra))

        idx1 = idxs[hit1, 0]
        is_star_pt90 = (dr1_pstar[idx1] > 0.90)
        is_star_pt50 = (dr1_pstar[idx1] > 0.50)
        is_star_cl50 = (dr1_clstar[idx1] > 0.50)
        is_qso_cl50 = (dr1_clqso[idx1] > 0.50)
        is_spurious = (dr1_spur[idx1] != 0)
        f_star_90 = float(np.mean(is_star_pt90)) if len(idx1) > 0 else 0.0
        f_star_50 = float(np.mean(is_star_pt50)) if len(idx1) > 0 else 0.0
        f_star_cl = float(np.mean(is_star_cl50)) if len(idx1) > 0 else 0.0
        f_qso = float(np.mean(is_qso_cl50)) if len(idx1) > 0 else 0.0
        f_spur = float(np.mean(is_spurious)) if len(idx1) > 0 else 0.0
        f_blend2 = float(np.sum(hit2) / max(int(np.sum(hit1)), 1))

        # Spatial variance of f_star across nside=64 cells
        p64 = hp.ang2pix(64, ra_ov[hit1], dec_ov[hit1], lonlat=True)
        u64, inv64, cnt64 = np.unique(p64, return_inverse=True, return_counts=True)
        star64 = np.bincount(inv64, weights=is_star_pt50.astype(np.float64), minlength=len(u64))
        good64 = cnt64 >= 20
        f64 = star64[good64] / cnt64[good64] if np.any(good64) else np.array([0.0])
        var_fstar_obs = float(np.var(f64))
        var_fstar_shot = float(np.mean(f_star_50 * (1.0 - f_star_50) / np.maximum(cnt64[good64], 1))) if np.any(good64) else 0.0
        var_fstar_excess = max(var_fstar_obs - var_fstar_shot, 0.0)

        # Measure w_star(theta) of Euclid DR1-identified stars (m_point_like_prob > 0.5) inside this lens bin
        ra_st = ra_ov[hit1][is_star_pt50]
        dec_st = dec_ov[hit1][is_star_pt50]
        if len(ra_st) >= 50:
            w_st, _ = measure_w_single(ra_st, dec_st, None, rc_ov, rr_ov, tc_nn)
            w_st_20_100 = float(np.nanmean(w_st[(theta_tc >= 20) & (theta_tc <= 100)]))
        else:
            w_st = np.zeros_like(theta_tc)
            w_st_20_100 = 0.0
        w_gg_20_100 = float(np.nanmean(w_bundle[b_idx, (theta_tc >= 20) & (theta_tc <= 100)]))
        w_ratio_ss_gg = max(w_st_20_100, 0.0) / max(w_gg_20_100, 1e-6)
        xl_pred_star = predict_xlens_from_clustered_stars(f_star_50, w_ratio_ss_gg)

        # Independent Euclid DR1 photo-z (pz_phz_median) width check on matched galaxies (non-stars)
        pz_gal = dr1_pz[idx1][(~is_star_pt50) & np.isfinite(dr1_pz[idx1]) & (dr1_pz[idx1] > 0.01) & (dr1_pz[idx1] < 2.0)]
        hist_epz, _ = np.histogram(pz_gal, bins=z_edges_hist, density=True)
        epz_m = compute_nz_width_metrics(z_mids_hist, hist_epz) if len(pz_gal) > 100 else compute_nz_width_metrics(z_mids_hist, np.zeros_like(z_mids_hist))
        som_m = compute_nz_width_metrics(z_l_grid, nz_l_som[b_idx])
        xl_pred_epz = predict_xlens_from_nz_ratio(epz_m["w_eff"], som_m["w_eff"])

        euclid_purity["bins"][f"L{b_idx+1}"] = {
            "n_in_dr1_fp": int(len(ra_ov)),
            "n_matched_1arcsec": int(np.sum(hit1)),
            "match_rate": round(float(np.mean(hit1)) if len(ra_ov) > 0 else 0.0, 4),
            "f_star_pt90": round(f_star_90, 5),
            "f_star_pt50": round(f_star_50, 5),
            "f_star_cl50": round(f_star_cl, 5),
            "f_qso_cl50": round(f_qso, 5),
            "f_spurious": round(f_spur, 5),
            "f_blend_2arcsec": round(f_blend2, 5),
            "n_stars_pt50": int(len(ra_st)),
            "var_fstar_nside64_obs": round(var_fstar_obs, 7),
            "var_fstar_nside64_excess": round(var_fstar_excess, 7),
            "w_star_20_100": round(w_st_20_100, 5),
            "w_gg_20_100": round(w_gg_20_100, 5),
            "xlens_pred_clustered_stars": round(xl_pred_star, 6),
            "euclid_dr1_pz": {
                "n_gal": int(len(pz_gal)),
                **{k: round(v, 5) for k, v in epz_m.items()},
                "xlens_pred_epz_vs_som": round(xl_pred_epz, 4),
            },
            "colour_locus": colour_locus,
        }
        log(
            f"  L{b_idx+1}: match={float(np.mean(hit1)):.3f}, f_star(pt90/pt50/cl)={f_star_90:.4f}/{f_star_50:.4f}/{f_star_cl:.4f}, "
            f"f_qso={f_qso:.4f}, f_spur={f_spur:.4f}, f_blend2\"={f_blend2:.4f}, "
            f"X_pred_star={xl_pred_star:.5f} | DR1_pz(Weff={epz_m['w_eff']:.4f}, X_pred={xl_pred_epz:.3f})",
            t0,
        )

    out = {
        "euclid_release": "EUCLID_DR1_ONLY_NO_Q1",
        "blinding_statement": "STRICTLY BLIND: ZERO galaxy shear columns touched; lens positions, SP maps, DESI DR1 spec-z/w_z, and Euclid DR1 MER/VIS only.",
        "theta_arcmin": [round(float(x), 4) for x in theta_tc],
        "wsys_forensics": wsys_forensics,
        "footprint_splits": footprint_splits,
        "desi_nz_width_audit": desi_width_audit,
        "euclid_dr1_purity": euclid_purity,
        "wall_time_s": round(time.time() - t0, 2),
    }
    out_p = DATA_DIR / "wave13_catalogue_forensics.json"
    out_p.write_text(json.dumps(out, indent=2))
    log(f"Wrote {out_p} in {time.time() - t0:.1f}s", t0)


if __name__ == "__main__":
    main()
