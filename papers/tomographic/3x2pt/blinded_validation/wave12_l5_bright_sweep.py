#!/usr/bin/env python3
"""River 2 Wave 5 (Part 1): Bright Optical + WISE Completeness Cut Sweep and
Expanded Neural w_sys Mitigation for High-z `L5_unwise` (z in [0.80, 1.05]).

Sweeps brighter optical (`mref`) and unWISE (`W1 SNR`) completeness cuts, optional
shallow-depth footprint trimming, and expanded optical+WISE+Galactic-extinction
out-of-fold neural `w_sys` on the disjoint `L5_unwise` sample. Measures for every
candidate:
  - `w(theta)` (raw and `w_sys`) and single-bin `w_l5_rchi2` on EFT 8 Mpc/h scales
  - Optical-depth split `dw(theta)` and WISE-W1-depth split `dw(theta)` on [10', 100']
  - `gamma_x(theta)` B-mode null (theta >= 7') and `boost(theta)`
  - Strictly blinded `gamma_t(theta)` (atomic in-memory Muir blind; never unblinded!)

Selects the winning `L5_unwise_bright` candidate that passes strict production
clustering gates (`w_l5_rchi2 < 2.0`, optical & WISE depth-split `med|dw| < 0.005`,
clean `gamma_x`) while maximizing high-z lens number density, and exports its clean
lens catalogue + blinded init 5-bin DV for SOM/DESI/alpha_mag calibration and closure.

HARD BLINDING WALL:
- Enforces `require_blind_stamp` on every real-data file.
- Applies exact sealed Muir-style 3x2pt blind atomically in memory to L5 gamma_t.
- NEVER prints, logs, or writes unblinded gamma_t or absolute (Omega_m, S_8).
- Uses $SLURM_TMPDIR for all temporary intermediates (zero /scratch usage).
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

BV_DIR = Path(__file__).resolve().parent
R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
DATA_DIR = R4_DIR / "data"
HW_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")
UNWISE_CAT = Path("/project/6001537/cmurray/highz_frostz_unwise/products/highz_unions_frostz_unwise_clean_z04_14.parquet")
WF_DIR = Path("/project/6001537/cmurray/highz_frostz_unwise/data/widefield_unwise")
SHAPE_FITS = Path("/project/6001537/cdaley/cosmo-val-v2-tomo-alltiles/catalogue/shape_catalog_tomo.fits")

L5_Z_MIN = 0.80
L5_Z_MAX = 1.05

# Candidate grid for bright optical + WISE completeness sweep
SWEEP_CANDIDATES = [
    {
        "name": "w11_ref_m23p5_snr0",
        "mref_max": 23.5,
        "w1_snr_min": 0.0,
        "keep_frac": 0.70,
        "opt_depth_q_min": 0.0,
        "wsys_mode": "w11_base",
    },
    {
        "name": "m23p0_snr5_q70",
        "mref_max": 23.0,
        "w1_snr_min": 5.0,
        "keep_frac": 0.70,
        "opt_depth_q_min": 0.0,
        "wsys_mode": "expanded_nn",
    },
    {
        "name": "m22p8_snr5_q70",
        "mref_max": 22.8,
        "w1_snr_min": 5.0,
        "keep_frac": 0.70,
        "opt_depth_q_min": 0.0,
        "wsys_mode": "expanded_nn",
    },
    {
        "name": "m22p7_snr8_q70",
        "mref_max": 22.7,
        "w1_snr_min": 8.0,
        "keep_frac": 0.70,
        "opt_depth_q_min": 0.0,
        "wsys_mode": "expanded_nn",
    },
    {
        "name": "m22p5_snr5_q70",
        "mref_max": 22.5,
        "w1_snr_min": 5.0,
        "keep_frac": 0.70,
        "opt_depth_q_min": 0.0,
        "wsys_mode": "expanded_nn",
    },
    {
        "name": "m22p8_snr10_q70",
        "mref_max": 22.8,
        "w1_snr_min": 10.0,
        "keep_frac": 0.70,
        "opt_depth_q_min": 0.0,
        "wsys_mode": "expanded_nn",
    },
    {
        "name": "m22p8_snr5_q80",
        "mref_max": 22.8,
        "w1_snr_min": 5.0,
        "keep_frac": 0.80,
        "opt_depth_q_min": 0.0,
        "wsys_mode": "expanded_nn",
    },
    {
        "name": "m23p0_snr5_dopt15_q70",
        "mref_max": 23.0,
        "w1_snr_min": 5.0,
        "keep_frac": 0.70,
        "opt_depth_q_min": 0.15,
        "wsys_mode": "expanded_nn",
    },
    {
        "name": "m22p8_snr5_dopt15_q70",
        "mref_max": 22.8,
        "w1_snr_min": 5.0,
        "keep_frac": 0.70,
        "opt_depth_q_min": 0.15,
        "wsys_mode": "expanded_nn",
    },
    {
        "name": "m22p7_snr8_dopt15_q70",
        "mref_max": 22.7,
        "w1_snr_min": 8.0,
        "keep_frac": 0.70,
        "opt_depth_q_min": 0.15,
        "wsys_mode": "expanded_nn",
    },
]


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def run_prep_parquet(tmp_dir: Path) -> None:
    """Extract L5_unwise disjoint pool + W1 flux/SNR into $SLURM_TMPDIR (requires pyarrow)."""
    import pyarrow.parquet as pq

    t0 = time.time()
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cols = [
        "row", "ra", "dec", "z50", "szn", "odds", "chi2_min",
        "nband_opt", "mref", "psfdepth_w1", "wise_matched", "has_w1", "has_w2", "z50_opt",
    ]
    t = pq.read_table(UNWISE_CAT, columns=cols)
    z50 = t["z50"].to_numpy().astype(np.float32)
    z50_opt = t["z50_opt"].to_numpy().astype(np.float32)
    mref = t["mref"].to_numpy().astype(np.float32)
    wm = t["wise_matched"].to_numpy().astype(bool)
    nb = t["nband_opt"].to_numpy().astype(np.int8)
    odds = t["odds"].to_numpy().astype(np.float32)
    chi2 = t["chi2_min"].to_numpy().astype(np.float32)
    szn = t["szn"].to_numpy().astype(np.float32)

    m_z = (z50 >= L5_Z_MIN) & (z50 < L5_Z_MAX) & wm & (nb >= 5) & (odds >= 0.90) & (chi2 < 12.5) & (szn <= 0.030)
    # Disjoint from 4-bin opt_4bin_strat_q70 (17.5 < mref < 22.5, z50_opt in [0.20, 0.85))
    in_4bin_opt = (z50_opt >= 0.20) & (z50_opt < 0.85) & (mref > 17.5) & (mref < 22.5)
    m_disj = m_z & (~in_4bin_opt)

    rows_d = t["row"].to_numpy()[m_disj].astype(np.int64)

    # Match W1/W2 fluxes & SNR from widefield_unwise/
    wf_row = np.load(WF_DIR / "row.npy", mmap_mode="r")
    wf_f = np.load(WF_DIR / "f.npy", mmap_mode="r")
    wf_e = np.load(WF_DIR / "e.npy", mmap_mode="r")
    pos = np.searchsorted(wf_row, rows_d)
    assert np.all(wf_row[pos] == rows_d), "Row mismatch in widefield_unwise/row.npy!"
    f_w1 = np.asarray(wf_f[pos, 6], dtype=np.float32)
    e_w1 = np.asarray(wf_e[pos, 6], dtype=np.float32)
    snr_w1 = (f_w1 / np.maximum(e_w1, 1e-12)).astype(np.float32)

    out_npz = tmp_dir / "l5_unwise_bright_pool.npz"
    np.savez(
        out_npz,
        row=rows_d,
        ra=t["ra"].to_numpy()[m_disj].astype(np.float32),
        dec=t["dec"].to_numpy()[m_disj].astype(np.float32),
        z50=z50[m_disj],
        szn=szn[m_disj],
        odds=odds[m_disj],
        mref=mref[m_disj],
        psfdepth_w1=t["psfdepth_w1"].to_numpy()[m_disj].astype(np.float32),
        f_w1=f_w1,
        snr_w1=snr_w1,
        has_w1=t["has_w1"].to_numpy()[m_disj].astype(bool),
        has_w2=t["has_w2"].to_numpy()[m_disj].astype(bool),
        n_total_zbin=np.int64(m_z.sum()),
        n_overlap_4bin=np.int64((m_z & in_4bin_opt).sum()),
    )
    log(
        f"Extracted L5_unwise bright sweep pool: {len(rows_d):,} / {m_z.sum():,} "
        f"(excluded {(m_z & in_4bin_opt).sum():,} overlapping 4-bin opt lenses) -> {out_npz}",
        t0,
    )


def select_winner(results: list[dict]) -> tuple[dict, bool]:
    """Select the winning L5_unwise_bright candidate maximizing n_selected among
    those passing all strict production clustering gates:
      - w_l5_rchi2 < 2.0
      - opt_depth_split med|dw| < 0.005 (10'-100')
      - wise_w1_depth_split med|dw| < 0.005 (10'-100')
      - gamma_x B-mode null rchi2 < 1.6 (or pte > 0.005)
    If none pass all 4 simultaneously, return the best-scoring candidate with passes_all=False.
    """
    passing = [
        r for r in results
        if r["passes_w_rchi2"] and r["passes_opt_dw"] and r["passes_wise_dw"] and r["passes_gx_null"]
    ]
    if passing:
        # Maximize lens count (high-z leverage) among strict passers
        passing.sort(key=lambda r: (r["n_selected"], -r["w_l5_rchi2"]), reverse=True)
        return passing[0], True

    # Fallback: rank by number of gates passed, then composite residual metric
    def _score(r: dict) -> tuple[int, float]:
        n_pass = int(r["passes_w_rchi2"]) + int(r["passes_opt_dw"]) + int(r["passes_wise_dw"]) + int(r["passes_gx_null"])
        pen = r["w_l5_rchi2"] + 200.0 * (r["opt_depth_med_abs_dw"] + r["wise_w1_med_abs_dw"])
        return (n_pass, -pen)

    ranked = sorted(results, key=_score, reverse=True)
    return ranked[0], False


def run_sweep(tmp_dir: Path) -> None:
    import h5py
    import healpy as hp
    import jax
    import treecorr
    from astropy.io import fits
    from scipy.stats import chi2 as chi2_dist

    jax.config.update("jax_enable_x64", True)
    if str(BV_DIR) not in sys.path:
        sys.path.insert(0, str(BV_DIR))

    _wsys_spec = importlib.util.spec_from_file_location(
        "narcissus_wsys",
        "/project/6001537/cmurray/holiday_watershed/narcissus-river4/src/narcissus/wsys.py",
    )
    wsys = importlib.util.module_from_spec(_wsys_spec)
    _wsys_spec.loader.exec_module(wsys)

    from blinding import apply_blind_atomic, require_blind_stamp  # noqa: E402
    from bright_star_mask import (  # noqa: E402
        BIT_TIER2_RECOMMENDED,
        apply_burst5b_healpix_mask,
        load_burst5b_healpix_bitmask,
    )
    from depth_invariant_selection import (  # noqa: E402
        compute_composite_depth_and_seeing,
        depth_selection_coupling_slope,
        select_depth_stratified_quality,
    )
    from theory_3x2pt import ThreeByTwoEngine, build_scale_cut_mask, load_analysis_config  # noqa: E402
    from wave3_verify_cov_and_chains import compute_physical_covariance  # noqa: E402
    from wave4_wsys_and_measure import make_uniform_randoms  # noqa: E402
    from wave5_frostz_closure import build_custom_scale_mask  # noqa: E402

    t0 = time.time()
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))
    cfg = load_analysis_config()
    fid = cfg["fiducial_cosmology"]
    area_cs = float(cfg["survey"]["area_tomo_deg2"])
    tb = cfg["survey"]["theta_binning"]
    nb = int(tb["nbins"])

    # 1. Verify Hard Blinding Wall on Wave 10 4-bin production bundle
    prod4_stamp = json.loads((DATA_DIR / "unions_3x2pt_frostz_prod_4bin_blinded.stamp.json").read_text())
    require_blind_stamp(prod4_stamp)
    d4 = np.load(DATA_DIR / "unions_3x2pt_frostz_prod_4bin_blinded.npz")
    blinded_xip = np.asarray(d4["xi_p"], dtype=np.float64)
    blinded_xim = np.asarray(d4["xi_m"], dtype=np.float64)
    blinded_gt4 = np.asarray(d4["gt"], dtype=np.float64)
    w4 = np.asarray(d4["w"], dtype=np.float64)
    theta_meas = np.asarray(d4["theta_arcmin"], dtype=np.float64)
    z_l_4 = np.asarray(d4["z_l"], dtype=np.float64)
    nz_l_4 = np.asarray(d4["nz_l"], dtype=np.float64)
    alpha_4 = np.asarray(d4["alpha_mag"], dtype=np.float64)
    dz_sig_4 = np.asarray(d4["dz_sigma"], dtype=np.float64)
    nbar_4 = np.asarray(d4["n_bar_arcmin2"], dtype=np.float64)

    # 2. Load clean_5b SP map & build zero-leakage NSIDE=256 unWISE depth + matched-fraction maps
    with h5py.File(HW_DATA_DIR / "unions_v2_multiband_sp_nside1024.h5", "r") as hf:
        fp_pix = hf["pix"][:]
        clean_5b = hf["clean_5b"][:].astype(bool)
        all_sp_mat = hf["features"][:].astype(np.float64)
        feat_names = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["feature_names"][:]]

    pix_5b_all = fp_pix[clean_5b]
    sp_5b_all = all_sp_mat[clean_5b]

    wf_ra = np.load(WF_DIR / "ra.npy", mmap_mode="r")
    wf_dec = np.load(WF_DIR / "dec.npy", mmap_mode="r")
    wf_w1 = np.load(WF_DIR / "psfdepth_w1.npy", mmap_mode="r")
    wf_wm = np.load(WF_DIR / "wise_matched.npy", mmap_mode="r")
    npix256 = hp.nside2npix(256)
    w1_sum256 = np.zeros(npix256, dtype=np.float64)
    w1_cnt256 = np.zeros(npix256, dtype=np.int64)
    tot_cnt256 = np.zeros(npix256, dtype=np.int64)
    for s in range(0, len(wf_ra), 5_000_000):
        sl = slice(s, min(s + 5_000_000, len(wf_ra)))
        ra_s = np.asarray(wf_ra[sl], dtype=np.float64)
        dec_s = np.asarray(wf_dec[sl], dtype=np.float64)
        p256_all = hp.ang2pix(256, ra_s, dec_s, lonlat=True)
        tot_cnt256 += np.bincount(p256_all, minlength=npix256)
        mw = np.asarray(wf_wm[sl], dtype=bool) & np.isfinite(wf_w1[sl]) & (wf_w1[sl] > 0)
        w1_sum256 += np.bincount(p256_all[mw], weights=np.asarray(wf_w1[sl][mw], dtype=np.float64), minlength=npix256)
        w1_cnt256 += np.bincount(p256_all[mw], minlength=npix256)
    del wf_ra, wf_dec, wf_w1, wf_wm

    th_5b, ph_5b = hp.pix2ang(1024, pix_5b_all)
    p256_5b = hp.ang2pix(256, th_5b, ph_5b)
    has_wise = w1_cnt256[p256_5b] >= 10
    pix_5b = pix_5b_all[has_wise]
    sp_5b = sp_5b_all[has_wise]
    p256_keep = p256_5b[has_wise]
    w1_map_5b = w1_sum256[p256_keep] / np.maximum(w1_cnt256[p256_keep], 1)
    w1_frac_5b = w1_cnt256[p256_keep] / np.maximum(tot_cnt256[p256_keep], 1)
    log_w1_5b = np.log10(np.maximum(w1_map_5b, 1e-3))
    w1_std_5b = (log_w1_5b - float(np.median(log_w1_5b))) / max(float(np.std(log_w1_5b)), 1e-6)
    del pix_5b_all, sp_5b_all, th_5b, ph_5b, p256_5b, p256_keep, w1_sum256, w1_cnt256, tot_cnt256

    n_5b = len(pix_5b)
    area_5b = float(n_5b * hp.nside2pixarea(1024, degrees=True))
    f5b_col = sp_5b[:, feat_names.index("f_5b")]
    ebv_col = sp_5b[:, feat_names.index("ebv_dust")]
    star_col = sp_5b[:, feat_names.index("star_density")]
    depth_opt_5b, seeing_5b = compute_composite_depth_and_seeing(sp_5b, feat_names)
    depth_comb_5b = 0.75 * depth_opt_5b + 0.25 * w1_std_5b
    nside_b5, b5_pix, b5_bits = load_burst5b_healpix_bitmask()
    log(f"Built zero-leakage unWISE NSIDE=256 maps ({area_5b:.1f} deg^2 pre-bstar).", t0)

    # Expanded feature matrix for neural w_sys:
    # 26 optical SP + log_w1 + w1_frac + depth_opt + seeing + key nonlinear interactions
    sp_w11_5b = np.column_stack([sp_5b, log_w1_5b])
    X_w11_5b, _, _ = wsys.standardize_features(sp_w11_5b)

    sp_exp_5b = np.column_stack([
        sp_5b,
        log_w1_5b,
        w1_frac_5b,
        depth_opt_5b,
        seeing_5b,
        depth_opt_5b * w1_std_5b,
        depth_opt_5b * ebv_col,
        w1_std_5b * star_col,
        depth_opt_5b ** 2,
        w1_std_5b ** 2,
    ])
    X_exp_5b, _, _ = wsys.standardize_features(sp_exp_5b)
    fold_5b = wsys.assign_spatial_folds(pix_5b, nside_in=1024, nside_patch=8, n_folds=5, seed=20261215)

    # 3. Load L5_unwise disjoint pool from $SLURM_TMPDIR & apply clean_5b_wise + tier2_recommended mask
    pool = np.load(tmp_dir / "l5_unwise_bright_pool.npz")
    ra_p = pool["ra"].astype(np.float64)
    dec_p = pool["dec"].astype(np.float64)
    n_total_zbin = int(pool["n_total_zbin"])
    n_overlap_4bin = int(pool["n_overlap_4bin"])

    pix_p = hp.ang2pix(1024, ra_p, dec_p, lonlat=True)
    idx_raw = np.searchsorted(pix_5b, pix_p)
    in_5b = (idx_raw < n_5b) & (pix_5b[np.minimum(idx_raw, n_5b - 1)] == pix_p)

    ra_5b = ra_p[in_5b]
    dec_5b = dec_p[in_5b]
    idx_5b = idx_raw[in_5b].astype(np.int32)
    row_5b = pool["row"][in_5b]
    z50_5b = pool["z50"][in_5b].astype(np.float64)
    szn_5b = pool["szn"][in_5b].astype(np.float64)
    odds_5b = pool["odds"][in_5b].astype(np.float64)
    mref_5b = pool["mref"][in_5b].astype(np.float64)
    w1d_5b = pool["psfdepth_w1"][in_5b].astype(np.float64)
    f_w1_5b = pool["f_w1"][in_5b].astype(np.float64)
    snr_w1_5b = pool["snr_w1"][in_5b].astype(np.float64)
    del pool, ra_p, dec_p, pix_p, idx_raw, in_5b
    gc.collect()

    keep_rec = apply_burst5b_healpix_mask(ra_5b, dec_5b, nside_b5, b5_pix, b5_bits, bits=BIT_TIER2_RECOMMENDED)
    ra_l = ra_5b[keep_rec]
    dec_l = dec_5b[keep_rec]
    idx_l = idx_5b[keep_rec]
    row_l = row_5b[keep_rec]
    z50_l = z50_5b[keep_rec]
    szn_l = szn_5b[keep_rec]
    odds_l = odds_5b[keep_rec]
    mref_l = mref_5b[keep_rec]
    w1d_l = w1d_5b[keep_rec]
    f_w1_l = f_w1_5b[keep_rec]
    snr_w1_l = snr_w1_5b[keep_rec]
    del ra_5b, dec_5b, idx_5b, row_5b, z50_5b, szn_5b, odds_5b, mref_5b, w1d_5b, f_w1_5b, snr_w1_5b, keep_rec
    gc.collect()

    depth_opt_l = depth_opt_5b[idx_l]
    w1_std_l = w1_std_5b[idx_l]
    depth_comb_l = depth_comb_5b[idx_l]
    seeing_l = seeing_5b[idx_l]
    log(f"Loaded {len(ra_l):,} disjoint L5_unwise pool galaxies in clean_5b_wise + tier2_recommended.", t0)

    # 4. Load UNIONS v2.0.0 tomographic sources once for gamma_t / gamma_x / boost
    with fits.open(SHAPE_FITS, memmap=True) as hdul:
        d = hdul[1].data
        tbin = np.asarray(d["TOM_BIN_ID"], dtype=np.int8)
        sel_s = tbin >= 1
        ra_s = np.asarray(d["RA"][sel_s], dtype=np.float32)
        dec_s = np.asarray(d["Dec"][sel_s], dtype=np.float32)
        e1_s = np.asarray(d["e1"][sel_s], dtype=np.float32)
        e2_s = np.asarray(d["e2"][sel_s], dtype=np.float32)
        w_s = np.asarray(d["w_des"][sel_s], dtype=np.float32)
        tbin = tbin[sel_s]

    src_cats = []
    for k in range(1, 5):
        mk = tbin == k
        wk = w_s[mk].astype(np.float64)
        wsum = max(float(wk.sum()), 1e-12)
        c1 = float(np.sum(wk * e1_s[mk], dtype=np.float64) / wsum)
        c2 = float(np.sum(wk * e2_s[mk], dtype=np.float64) / wsum)
        src_cats.append(treecorr.Catalog(
            ra=ra_s[mk], dec=dec_s[mk],
            g1=(e1_s[mk] - c1).astype(np.float64),
            g2=(e2_s[mk] - c2).astype(np.float64),
            w=wk, ra_units="deg", dec_units="deg",
        ))
    del ra_s, dec_s, e1_s, e2_s, w_s, tbin
    gc.collect()
    log("Loaded UNIONS v2.0.0 tomographic source catalogs.", t0)

    # 5. Pre-build randoms & RR / RG caches for each unique opt_depth_q_min footprint (0.0 and 0.15)
    tc_nn = dict(min_sep=tb["min_arcmin"], max_sep=tb["max_arcmin"], nbins=nb, sep_units="arcmin", bin_slop=0.15, num_threads=threads)
    tc_ng = dict(min_sep=tb["min_arcmin"], max_sep=tb["max_arcmin"], nbins=nb, sep_units="arcmin", bin_slop=0.25, num_threads=threads)

    fp_cache: dict[float, dict] = {}
    for qmin in sorted({c["opt_depth_q_min"] for c in SWEEP_CANDIDATES}):
        dopt_cut = float(np.quantile(depth_opt_5b, qmin)) if qmin > 0.0 else -1e9
        pix_mask = depth_opt_5b >= dopt_cut
        pix_sub = pix_5b[pix_mask]
        area_sub_pre = float(len(pix_sub) * hp.nside2pixarea(1024, degrees=True))
        ran_ra, ran_dec = make_uniform_randoms(pix_sub, 3_000_000, seed=20261270 + int(round(100 * qmin)))
        keep_r = apply_burst5b_healpix_mask(ran_ra, ran_dec, nside_b5, b5_pix, b5_bits, bits=BIT_TIER2_RECOMMENDED)
        ran_ra, ran_dec = ran_ra[keep_r], ran_dec[keep_r]
        area_eff = float(area_sub_pre * float(keep_r.mean()))
        ran_pix = hp.ang2pix(1024, ran_ra.astype(np.float64), ran_dec.astype(np.float64), lonlat=True)
        ran_idx = np.clip(np.searchsorted(pix_5b, ran_pix), 0, n_5b - 1)
        ran_dopt = depth_opt_5b[ran_idx]
        ran_dw1 = w1_std_5b[ran_idx]
        del ran_pix, ran_idx, keep_r

        rc = treecorr.Catalog(ra=ran_ra, dec=ran_dec, ra_units="deg", dec_units="deg")
        rr = treecorr.NNCorrelation(**tc_nn)
        rr.process(rc)

        # Depth-split randoms for opt_depth & wise_w1
        med_dopt = float(np.median(ran_dopt))
        med_dw1 = float(np.median(ran_dw1))
        splits = {}
        for sname, vals, med in [("opt_depth", ran_dopt, med_dopt), ("wise_w1", ran_dw1, med_dw1)]:
            m_hi, m_lo = vals >= med, vals < med
            rc_hi = treecorr.Catalog(ra=ran_ra[m_hi], dec=ran_dec[m_hi], ra_units="deg", dec_units="deg")
            rc_lo = treecorr.Catalog(ra=ran_ra[m_lo], dec=ran_dec[m_lo], ra_units="deg", dec_units="deg")
            rr_hi = treecorr.NNCorrelation(**tc_nn); rr_hi.process(rc_hi)
            rr_lo = treecorr.NNCorrelation(**tc_nn); rr_lo.process(rc_lo)
            splits[sname] = {"med": med, "rc_hi": rc_hi, "rc_lo": rc_lo, "rr_hi": rr_hi, "rr_lo": rr_lo}

        rgs = []
        for j in range(4):
            rg = treecorr.NGCorrelation(**tc_ng)
            rg.process(rc, src_cats[j])
            rgs.append(rg)

        fp_cache[qmin] = {
            "dopt_cut": dopt_cut,
            "pix_mask": pix_mask,
            "pix_sub": pix_sub,
            "area_eff": area_eff,
            "Wr": float(len(ran_ra)),
            "rc": rc,
            "rr": rr,
            "splits": splits,
            "rgs": rgs,
        }
        log(f"Prepared randoms/RR/RG cache for opt_depth_q_min={qmin:.2f} (area_eff={area_eff:.1f} deg^2).", t0)

    def _measure_w_one(ra_d: np.ndarray, dec_d: np.ndarray, w_d: np.ndarray, rc_u: treecorr.Catalog, rr_u: treecorr.NNCorrelation) -> tuple[np.ndarray, np.ndarray]:
        dc = treecorr.Catalog(ra=ra_d, dec=dec_d, w=w_d, ra_units="deg", dec_units="deg")
        dd = treecorr.NNCorrelation(**tc_nn)
        dr = treecorr.NNCorrelation(**tc_nn)
        dd.process(dc)
        dr.process(dc, rc_u)
        xi, varxi = dd.calculateXi(rr=rr_u, dr=dr)
        return np.asarray(xi, dtype=np.float64), np.asarray(np.sqrt(np.maximum(varxi, 1e-18)), dtype=np.float64)

    # Helper: compute single-bin w_l5_rchi2 on EFT 8 Mpc/h scale cut (theta <= 100')
    def _eval_w_l5_rchi2(w_meas: np.ndarray, z50_sel: np.ndarray, nbar_l5: float, area_eff: float) -> tuple[float, float, int, float, np.ndarray, np.ndarray]:
        z_m = float(np.mean(z50_sel))
        z_s = max(float(np.std(z50_sel)), 0.05)
        nz_l5_g = np.exp(-0.5 * ((z_l_4 - z_m) / z_s) ** 2)
        nz_l5_g /= max(float(np.trapezoid(nz_l5_g, z_l_4)), 1e-12)
        nz_5b = np.column_stack([nz_l_4, nz_l5_g])
        nbar_5b = list(nbar_4) + [nbar_l5]
        alpha_5b = list(alpha_4) + [2.7]
        dz_5b = list(dz_sig_4) + [0.015]
        z_means = [float(np.trapezoid(z_l_4 * nz_5b[:, k], z_l_4)) for k in range(5)]

        eng = ThreeByTwoEngine.create("frostz", cfg)
        eng.z_l = z_l_4
        eng.nz_l = nz_5b
        eng.lens_meta = dict(eng.lens_meta)
        eng.lens_meta["n_bins"] = 5
        eng.lens_meta["z_means"] = z_means
        eng.lens_meta["n_bar_arcmin2"] = nbar_5b
        eng.lens_meta["dz_sigma"] = dz_5b
        eng.lens_meta["b1_fid"] = [1.25 + 0.65 * zm for zm in z_means]
        eng.lens_meta["alpha_mag"] = alpha_5b

        b1_fid = np.asarray(eng.lens_meta["b1_fid"], dtype=np.float64)
        cov5 = compute_physical_covariance(
            eng, fid["omega_m"], fid["S_8"], b1_fid,
            area_cs_deg2=area_cs, area_lens_deg2=area_eff, area_overlap_deg2=area_eff,
            n_lens_arcmin2_override=nbar_5b, include_ssc=True, include_cng=True,
        )["cov_total"]
        masks_86 = build_custom_scale_mask(eng.theta_arcmin, eng.lens_meta["z_means"], cfg, 8.0, 6.0, 100.0)
        mw = masks_86["w"][4]
        idx = np.flatnonzero(mw)

        n_cs = 2 * 10 * nb
        n_gt = 5 * 4 * nb
        i0 = n_cs + n_gt + 4 * nb
        C_w5 = cov5[i0 : i0 + nb, i0 : i0 + nb]
        C_sub = 0.5 * (C_w5[np.ix_(idx, idx)] + C_w5[np.ix_(idx, idx)].T) + 1e-18 * np.eye(idx.size)
        L = np.linalg.cholesky(C_sub)

        # Predict unit-bias w_l5 template and solve optimal b1^2 analytically
        pred_fid = eng.predict_real_space(omega_m=fid["omega_m"], S_8=fid["S_8"], b1=b1_fid)
        w_tpl = np.asarray(pred_fid["w"][4], dtype=np.float64) / (b1_fid[4] ** 2)
        y_w = np.linalg.solve(L, w_meas[idx])
        t_w = np.linalg.solve(L, w_tpl[idx])
        b1_sq = max(float(np.dot(t_w, y_w) / max(float(np.dot(t_w, t_w)), 1e-18)), 0.25)
        b1_fit = float(np.sqrt(b1_sq))
        res = y_w - b1_sq * t_w
        c2 = float(np.sum(res ** 2))
        rchi2 = c2 / max(idx.size - 1, 1)  # 1 fitted parameter (b1_5)
        rchi2_raw_n = c2 / max(idx.size, 1)
        return rchi2, rchi2_raw_n, int(idx.size), b1_fit, nz_l5_g, (b1_sq * w_tpl)

    # 6. Sweep all candidates
    ms_10_100 = (theta_meas >= 10.0) & (theta_meas <= 100.0)
    ms_g = theta_meas >= 7.0
    sweep_results = []
    cand_artifacts = {}

    for ci, cand in enumerate(SWEEP_CANDIDATES):
        cname = cand["name"]
        qmin = cand["opt_depth_q_min"]
        fp = fp_cache[qmin]
        dopt_cut = fp["dopt_cut"]
        pix_mask = fp["pix_mask"]
        area_eff = fp["area_eff"]

        # Apply optical mref, W1 SNR, and footprint cuts
        m_pool = (mref_l <= cand["mref_max"]) & (depth_opt_l >= dopt_cut)
        if cand["w1_snr_min"] > 0.0:
            m_pool &= (f_w1_l > 0.0) & (snr_w1_l >= cand["w1_snr_min"])
        idx_p = np.flatnonzero(m_pool)
        if len(idx_p) < 5000:
            log(f"  [SKIP {cname}] too few galaxies ({len(idx_p)})", t0)
            continue

        # Depth-stratified q_keep on (depth_comb, seeing)
        mask_strat_2d = select_depth_stratified_quality(
            z50_l[idx_p], szn_l[idx_p], odds_l[idx_p], depth_comb_l[idx_p], seeing_l[idx_p],
            [L5_Z_MIN, L5_Z_MAX], keep_frac=cand["keep_frac"], n_depth_bins=10, n_seeing_bins=3,
        )
        m_sel_sub = mask_strat_2d[:, 0]
        idx_sel_gal = idx_p[m_sel_sub]
        n_sel = int(len(idx_sel_gal))
        nbar_l5 = float(n_sel / (area_eff * 3600.0))

        # Depth coupling check
        base_sub = np.ones(len(idx_p), dtype=bool)
        dc_opt = depth_selection_coupling_slope(m_sel_sub, base_sub, depth_opt_l[idx_p])
        dc_w1 = depth_selection_coupling_slope(m_sel_sub, base_sub, w1_std_l[idx_p])
        dc_comb = depth_selection_coupling_slope(m_sel_sub, base_sub, depth_comb_l[idx_p])

        # Train neural w_sys on active footprint pixels
        idx_pix_sel = idx_l[idx_sel_gal]
        cnt_full = np.bincount(idx_pix_sel, minlength=n_5b).astype(np.float64)
        cnt_sub = cnt_full[pix_mask]
        f5b_sub = f5b_col[pix_mask]
        fold_sub = fold_5b[pix_mask]
        if cand["wsys_mode"] == "w11_base":
            X_sub = X_w11_5b[pix_mask]
            res_ws = wsys.fit_mlp_sysnet_wsys(
                cnt_sub, X_sub, fold_sub, completeness=f5b_sub,
                hidden_dims=(32, 16), l2=2e-4, lr=5e-3, n_epochs=25, batch_size=65536, n_ensemble=2, seed=9805,
            )
        else:
            X_sub = X_exp_5b[pix_mask]
            res_ws = wsys.fit_mlp_sysnet_wsys(
                cnt_sub, X_sub, fold_sub, completeness=f5b_sub,
                hidden_dims=(64, 32), l2=1e-4, lr=4e-3, n_epochs=45, batch_size=32768, n_ensemble=3,
                clip=(0.35, 3.0), seed=9900 + ci,
            )
        w_pix_full = np.ones(n_5b, dtype=np.float64)
        w_pix_full[pix_mask] = np.asarray(res_ws["weights"], dtype=np.float64)
        w_sys_sel = w_pix_full[idx_pix_sel]

        ra_sel = ra_l[idx_sel_gal]
        dec_sel = dec_l[idx_sel_gal]
        dopt_sel = depth_opt_l[idx_sel_gal]
        dw1_sel = w1_std_l[idx_sel_gal]

        # Measure w(theta) raw & w_sys
        w_wsys, w_err = _measure_w_one(ra_sel, dec_sel, w_sys_sel, fp["rc"], fp["rr"])
        w_raw, _ = _measure_w_one(ra_sel, dec_sel, np.ones_like(w_sys_sel), fp["rc"], fp["rr"])

        # Optical-depth and WISE-W1-depth split null tests
        split_out = {}
        for sname, vals_l in [("opt_depth", dopt_sel), ("wise_w1", dw1_sel)]:
            sp_c = fp["splits"][sname]
            m_hi = vals_l >= sp_c["med"]
            m_lo = ~m_hi
            w_hi, e_hi = _measure_w_one(ra_sel[m_hi], dec_sel[m_hi], w_sys_sel[m_hi], sp_c["rc_hi"], sp_c["rr_hi"])
            w_lo, e_lo = _measure_w_one(ra_sel[m_lo], dec_sel[m_lo], w_sys_sel[m_lo], sp_c["rc_lo"], sp_c["rr_lo"])
            dw = w_hi - w_lo
            edw = np.sqrt(e_hi ** 2 + e_lo ** 2)
            c2_shot = float(np.sum((dw[ms_10_100] / np.maximum(edw[ms_10_100], 1e-8)) ** 2))
            split_out[sname] = {
                "w_high": w_hi.round(7).tolist(),
                "w_low": w_lo.round(7).tolist(),
                "dw": dw.round(7).tolist(),
                "dw_shot_err": edw.round(7).tolist(),
                "med_abs_dw_10_100": round(float(np.median(np.abs(dw[ms_10_100]))), 5),
                "max_abs_dw_10_100": round(float(np.max(np.abs(dw[ms_10_100]))), 5),
                "mean_dw_10_100": round(float(np.mean(dw[ms_10_100])), 5),
                "rchi2_shot_10_100": round(c2_shot / int(ms_10_100.sum()), 3),
            }

        # Measure gamma_t (raw in memory ONLY for atomic blinding!), gamma_x, boost
        dc_c = treecorr.Catalog(ra=ra_sel, dec=dec_sel, w=w_sys_sel, ra_units="deg", dec_units="deg")
        Wd = float(np.sum(w_sys_sel))
        gt_raw = np.zeros((4, nb), dtype=np.float64)
        gx = np.zeros((4, nb), dtype=np.float64)
        gx_err = np.zeros((4, nb), dtype=np.float64)
        boost = np.ones((4, nb), dtype=np.float64)
        for j in range(4):
            dg = treecorr.NGCorrelation(**tc_ng)
            dg.process(dc_c, src_cats[j])
            gt_raw[j] = dg.xi - fp["rgs"][j].xi
            gx[j] = dg.xi_im - fp["rgs"][j].xi_im
            gx_err[j] = np.sqrt(np.maximum(dg.varxi + fp["rgs"][j].varxi, 1e-18))
            boost[j] = (fp["Wr"] / max(Wd, 1e-12)) * (dg.weight / np.maximum(fp["rgs"][j].weight, 1e-12))

        gx_chi2 = float(np.sum((gx[:, ms_g] / gx_err[:, ms_g]) ** 2))
        gx_dof = int(4 * ms_g.sum())
        gx_rchi2 = gx_chi2 / max(gx_dof, 1)
        gx_pte = float(chi2_dist.sf(gx_chi2, gx_dof))

        # Evaluate single-bin w_l5_rchi2 against EFT 8 Mpc/h theory + physical cov
        w_rchi2_dof, w_rchi2_n, w_n, b1_est, nz_l5_init, w_model = _eval_w_l5_rchi2(w_wsys, z50_l[idx_sel_gal], nbar_l5, area_eff)

        opt_med_dw = split_out["opt_depth"]["med_abs_dw_10_100"]
        wise_med_dw = split_out["wise_w1"]["med_abs_dw_10_100"]
        passes_w = bool(w_rchi2_n < 2.0)
        passes_opt = bool(opt_med_dw < 0.005)
        passes_wise = bool(wise_med_dw < 0.005)
        passes_gx = bool(gx_rchi2 < 1.6 or gx_pte > 0.005)

        rec = {
            "name": cname,
            "mref_max": cand["mref_max"],
            "w1_snr_min": cand["w1_snr_min"],
            "keep_frac": cand["keep_frac"],
            "opt_depth_q_min": qmin,
            "wsys_mode": cand["wsys_mode"],
            "area_eff_deg2": round(area_eff, 2),
            "n_pool": int(len(idx_p)),
            "n_selected": n_sel,
            "n_bar_arcmin2": round(nbar_l5, 5),
            "z50_mean": round(float(np.mean(z50_l[idx_sel_gal])), 5),
            "z50_std": round(float(np.std(z50_l[idx_sel_gal])), 5),
            "wsys_r2_oof": round(float(res_ws["r2_oof"]), 5),
            "wsys_w_std": round(float(res_ws["w_std"]), 4),
            "depth_coupling": {
                "opt_slope": dc_opt["slope_per_sigma_depth"],
                "w1_slope": dc_w1["slope_per_sigma_depth"],
                "comb_slope": dc_comb["slope_per_sigma_depth"],
            },
            "w_wsys": w_wsys.round(7).tolist(),
            "w_raw": w_raw.round(7).tolist(),
            "w_err": w_err.round(7).tolist(),
            "w_model": w_model.round(7).tolist(),
            "b1_est_from_w": round(b1_est, 3),
            "w_l5_n": w_n,
            "w_l5_rchi2": round(w_rchi2_n, 3),
            "w_l5_rchi2_dof": round(w_rchi2_dof, 3),
            "opt_depth_med_abs_dw": opt_med_dw,
            "wise_w1_med_abs_dw": wise_med_dw,
            "opt_depth_split": split_out["opt_depth"],
            "wise_w1_split": split_out["wise_w1"],
            "gamma_x_theta_ge_7": {
                "chi2": round(gx_chi2, 2),
                "dof": gx_dof,
                "rchi2": round(gx_rchi2, 3),
                "pte": round(gx_pte, 4),
            },
            "boost_max_theta_ge_7": round(float(np.max(boost[:, ms_g])), 4),
            "boost_med_theta_ge_7": round(float(np.median(boost[:, ms_g])), 4),
            "passes_w_rchi2": passes_w,
            "passes_opt_dw": passes_opt,
            "passes_wise_dw": passes_wise,
            "passes_gx_null": passes_gx,
            "passes_all_gates": bool(passes_w and passes_opt and passes_wise and passes_gx),
        }
        sweep_results.append(rec)

        # Atomically blind gt_raw in memory right now so unblinded gt NEVER persists!
        nz_5b_init = np.column_stack([nz_l_4, nz_l5_init])
        nbar_5b = list(nbar_4) + [nbar_l5]
        alpha_5b_init = list(alpha_4) + [2.7]
        dz_sig_5b_init = list(dz_sig_4) + [0.020]
        z_means_5b = [float(np.trapezoid(z_l_4 * nz_5b_init[:, k], z_l_4)) for k in range(5)]

        eng_init = ThreeByTwoEngine.create("frostz", cfg)
        eng_init.z_l = z_l_4
        eng_init.nz_l = nz_5b_init
        eng_init.lens_meta = dict(eng_init.lens_meta)
        eng_init.lens_meta["n_bins"] = 5
        eng_init.lens_meta["z_means"] = z_means_5b
        eng_init.lens_meta["n_bar_arcmin2"] = nbar_5b
        eng_init.lens_meta["dz_sigma"] = dz_sig_5b_init
        eng_init.lens_meta["b1_fid"] = [1.25 + 0.65 * zm for zm in z_means_5b]
        eng_init.lens_meta["alpha_mag"] = alpha_5b_init
        masks_init_eft = build_scale_cut_mask(eng_init.theta_arcmin, eng_init.lens_meta["z_means"], cfg, "eft_1loop")
        zeros_5b = {
            "xi_p": np.zeros_like(blinded_xip),
            "xi_m": np.zeros_like(blinded_xim),
            "gt": np.zeros((5, 4, nb), dtype=np.float64),
            "w": np.zeros((5, nb), dtype=np.float64),
        }
        shift_5b, blind_stamp = apply_blind_atomic(zeros_5b, eng_init, masks_init_eft)
        gt_l5_bl = gt_raw + np.asarray(shift_5b["gt"][4], dtype=np.float64)
        del gt_raw, shift_5b, zeros_5b

        cand_artifacts[cname] = {
            "idx_sel_gal": idx_sel_gal,
            "idx_p": idx_p,
            "w_sys_sel": w_sys_sel,
            "pix_sub": fp["pix_sub"],
            "dopt_cut": dopt_cut,
            "gt_l5_bl": gt_l5_bl,
            "w_wsys": w_wsys,
            "w_raw": w_raw,
            "w_err": w_err,
            "gx": gx,
            "gx_err": gx_err,
            "boost": boost,
            "nz_5b_init": nz_5b_init,
            "nbar_5b": nbar_5b,
            "alpha_5b_init": alpha_5b_init,
            "dz_sig_5b_init": dz_sig_5b_init,
            "blind_stamp": blind_stamp,
        }

        status_str = "PASS ALL" if rec["passes_all_gates"] else f"w:{int(passes_w)} opt:{int(passes_opt)} w1:{int(passes_wise)} gx:{int(passes_gx)}"
        log(
            f"[{cname:24s}] N={n_sel:7,d} (nbar={nbar_l5:.4f}) | w_rchi2={w_rchi2_n:5.2f} (b1={b1_est:.2f}) | "
            f"opt_dw={opt_med_dw:.5f} w1_dw={wise_med_dw:.5f} | gx_rchi2={gx_rchi2:.2f} (pte={gx_pte:.3f}) | "
            f"wsys_r2={res_ws['r2_oof']:.4f} w_std={res_ws['w_std']:.3f} | {status_str}",
            t0,
        )

    # 7. Select winning L5_unwise_bright candidate & export its clean lens cat + blinded init 5-bin DV
    winner, passes_all = select_winner(sweep_results)
    wname = winner["name"]
    art = cand_artifacts[wname]
    idx_sel_w = art["idx_sel_gal"]
    idx_p_w = art["idx_p"]
    blind_stamp = art["blind_stamp"]

    cat_out = DATA_DIR / "l5_unwise_bright_clean_lens_cat.npz"
    np.savez_compressed(
        cat_out,
        row=row_l[idx_sel_w].astype(np.int64),
        ra=ra_l[idx_sel_w].astype(np.float32),
        dec=dec_l[idx_sel_w].astype(np.float32),
        w_sys=art["w_sys_sel"].astype(np.float32),
        z50=z50_l[idx_sel_w].astype(np.float32),
        szn=szn_l[idx_sel_w].astype(np.float32),
        odds=odds_l[idx_sel_w].astype(np.float32),
        mref=mref_l[idx_sel_w].astype(np.float32),
        f_w1=f_w1_l[idx_sel_w].astype(np.float32),
        snr_w1=snr_w1_l[idx_sel_w].astype(np.float32),
        psfdepth_w1=w1d_l[idx_sel_w].astype(np.float32),
        depth_opt=depth_opt_l[idx_sel_w].astype(np.float32),
        depth_comb=depth_comb_l[idx_sel_w].astype(np.float32),
        seeing=seeing_l[idx_sel_w].astype(np.float32),
        pix_5b_wise=art["pix_sub"].astype(np.int64),
        pool_depth_comb_q=np.quantile(depth_comb_l[idx_p_w], np.linspace(0.0, 1.0, 11)),
        pool_seeing_q=np.quantile(seeing_l[idx_p_w], np.linspace(0.0, 1.0, 4)),
        winner_name=wname,
        mref_max=np.float64(winner["mref_max"]),
        w1_snr_min=np.float64(winner["w1_snr_min"]),
        keep_frac=np.float64(winner["keep_frac"]),
        opt_depth_q_min=np.float64(winner["opt_depth_q_min"]),
        dopt_cut=np.float64(art["dopt_cut"]),
    )

    out_stem = "unions_3x2pt_frostz_w12_4bin_plus_l5_unwise_bright_init_blinded"
    gt_5b_bl = np.concatenate([blinded_gt4, art["gt_l5_bl"][None, :, :]], axis=0)
    w_5b = np.concatenate([w4, art["w_wsys"][None, :]], axis=0)
    np.savez_compressed(
        DATA_DIR / f"{out_stem}.npz",
        xi_p=blinded_xip,
        xi_m=blinded_xim,
        gt=gt_5b_bl,
        w=w_5b,
        w_l5_raw=art["w_raw"],
        w_l5_err=art["w_err"],
        gx_l5=art["gx"],
        gx_err_l5=art["gx_err"],
        boost_l5=art["boost"],
        theta_arcmin=theta_meas,
        z_l=z_l_4,
        nz_l_init=art["nz_5b_init"],
        alpha_mag_init=np.asarray(art["alpha_5b_init"], dtype=np.float64),
        dz_sigma_init=np.asarray(art["dz_sig_5b_init"], dtype=np.float64),
        n_bar_arcmin2=np.asarray(art["nbar_5b"], dtype=np.float64),
        blind_id=blind_stamp["BLIND_ID"],
    )
    (DATA_DIR / f"{out_stem}.stamp.json").write_text(json.dumps(blind_stamp, indent=2))

    summary = {
        "blind_id": blind_stamp["BLIND_ID"],
        "blind_sha256": blind_stamp["BLIND_SHA256"],
        "blind_mode": blind_stamp["BLIND_MODE"],
        "z_edges_l5": [L5_Z_MIN, L5_Z_MAX],
        "n_total_zbin_wide": n_total_zbin,
        "n_excluded_overlap_4bin": n_overlap_4bin,
        "n_pool_clean5b_tier2": int(len(ra_l)),
        "theta_arcmin": theta_meas.round(4).tolist(),
        "winner_name": wname,
        "winner_passes_all_gates": passes_all,
        "winner": winner,
        "candidates": sweep_results,
        "clean_cat_npz": str(cat_out),
        "init_blinded_dv_npz": str(DATA_DIR / f"{out_stem}.npz"),
        "wall_time_s": round(time.time() - t0, 1),
    }
    out_json = DATA_DIR / "wave12_l5_bright_sweep.json"
    out_json.write_text(json.dumps(summary, indent=2))
    log(
        f"WINNER: {wname} (passes_all_gates={passes_all}, N={winner['n_selected']:,}, "
        f"w_rchi2={winner['w_l5_rchi2']:.2f}, opt_dw={winner['opt_depth_med_abs_dw']:.5f}, "
        f"w1_dw={winner['wise_w1_med_abs_dw']:.5f}, gx_rchi2={winner['gamma_x_theta_ge_7']['rchi2']:.2f}) -> {out_json}",
        t0,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["prep-parquet", "sweep"], required=True)
    ap.add_argument("--tmp-dir", type=Path, required=True)
    args = ap.parse_args()
    if args.mode == "prep-parquet":
        run_prep_parquet(args.tmp_dir)
    else:
        run_sweep(args.tmp_dir)


if __name__ == "__main__":
    main()
