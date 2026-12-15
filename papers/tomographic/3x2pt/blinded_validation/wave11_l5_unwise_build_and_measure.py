#!/usr/bin/env python3
"""River 2 Wave 4 (Part 2A): Build depth-invariant high-z `L5_unwise` lens bin
(z in [0.80, 1.05], disjoint from 4-bin `opt_4bin_strat_q70`) on the exact UNIONS
clean_5b + tier2_recommended footprint, train optical+WISE neural `w_sys`, and
measure w(theta), strictly-blinded gamma_t(theta), gamma_x(theta), boost(theta),
and optical/WISE depth-split w(theta) null tests.

HARD BLINDING WALL:
- Enforces `require_blind_stamp` on every real-data file.
- Applies exact sealed Muir-style 3x2pt blind atomically in memory to L5_unwise gamma_t.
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
SHAPE_FITS = Path("/project/6001537/cdaley/cosmo-val-v2-tomo-alltiles/catalogue/shape_catalog_tomo.fits")

L5_Z_MIN = 0.80
L5_Z_MAX = 1.05
L5_KEEP_FRAC = 0.70


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def run_prep_parquet(tmp_dir: Path) -> None:
    """Extract L5_unwise candidate pool from parquet into $SLURM_TMPDIR (requires pyarrow)."""
    import pyarrow.parquet as pq

    t0 = time.time()
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cols = [
        "row", "ra", "dec", "z50", "szn", "odds", "chi2_min",
        "nband_opt", "mref", "psfdepth_w1", "wise_matched", "z50_opt",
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

    out_npz = tmp_dir / "l5_unwise_pool.npz"
    np.savez(
        out_npz,
        row=t["row"].to_numpy()[m_disj].astype(np.int64),
        ra=t["ra"].to_numpy()[m_disj].astype(np.float32),
        dec=t["dec"].to_numpy()[m_disj].astype(np.float32),
        z50=z50[m_disj],
        szn=szn[m_disj],
        odds=odds[m_disj],
        mref=mref[m_disj],
        psfdepth_w1=t["psfdepth_w1"].to_numpy()[m_disj].astype(np.float32),
        n_total_zbin=np.int64(m_z.sum()),
        n_overlap_4bin=np.int64((m_z & in_4bin_opt).sum()),
    )
    log(
        f"Extracted L5_unwise disjoint pool: {m_disj.sum():,} / {m_z.sum():,} "
        f"(excluded {(m_z & in_4bin_opt).sum():,} overlapping 4-bin opt lenses) -> {out_npz}",
        t0,
    )


def run_build_and_measure(tmp_dir: Path) -> None:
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
    from wave4_wsys_and_measure import make_uniform_randoms  # noqa: E402

    t0 = time.time()
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))
    cfg = load_analysis_config()
    tb = cfg["survey"]["theta_binning"]
    nb = int(tb["nbins"])

    # 1. Verify Hard Blinding Wall on Wave 10 4-bin production bundle
    prod4_stamp = json.loads((DATA_DIR / "unions_3x2pt_frostz_prod_4bin_blinded.stamp.json").read_text())
    require_blind_stamp(prod4_stamp)
    prod4_meta = json.loads((DATA_DIR / "unions_3x2pt_frostz_prod_4bin_blinded.json").read_text())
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

    # 2. Load clean_5b SP map & Delta Burst 5b tier2_recommended bitmask
    with h5py.File(HW_DATA_DIR / "unions_v2_multiband_sp_nside1024.h5", "r") as hf:
        fp_pix = hf["pix"][:]
        clean_5b = hf["clean_5b"][:].astype(bool)
        all_sp_mat = hf["features"][:].astype(np.float64)
        feat_names = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["feature_names"][:]]

    pix_5b_all = fp_pix[clean_5b]
    sp_5b_all = all_sp_mat[clean_5b]

    # Build ZERO-LEAKAGE NSIDE=256 psfdepth_w1 map & exact unWISE coverage mask from all 43.5M widefield galaxies
    wf_dir = Path("/project/6001537/cmurray/highz_frostz_unwise/data/widefield_unwise")
    wf_ra = np.load(wf_dir / "ra.npy", mmap_mode="r")
    wf_dec = np.load(wf_dir / "dec.npy", mmap_mode="r")
    wf_w1 = np.load(wf_dir / "psfdepth_w1.npy", mmap_mode="r")
    wf_wm = np.load(wf_dir / "wise_matched.npy", mmap_mode="r")
    npix256 = hp.nside2npix(256)
    w1_sum256 = np.zeros(npix256, dtype=np.float64)
    w1_cnt256 = np.zeros(npix256, dtype=np.int64)
    for s in range(0, len(wf_ra), 5_000_000):
        sl = slice(s, min(s + 5_000_000, len(wf_ra)))
        mw = np.asarray(wf_wm[sl], dtype=bool) & np.isfinite(wf_w1[sl]) & (wf_w1[sl] > 0)
        p256 = hp.ang2pix(
            256,
            np.asarray(wf_ra[sl][mw], dtype=np.float64),
            np.asarray(wf_dec[sl][mw], dtype=np.float64),
            lonlat=True,
        )
        w1_sum256 += np.bincount(p256, weights=np.asarray(wf_w1[sl][mw], dtype=np.float64), minlength=npix256)
        w1_cnt256 += np.bincount(p256, minlength=npix256)
    del wf_ra, wf_dec, wf_w1, wf_wm

    th_5b, ph_5b = hp.pix2ang(1024, pix_5b_all)
    p256_5b = hp.ang2pix(256, th_5b, ph_5b)
    has_wise = w1_cnt256[p256_5b] >= 10
    pix_5b = pix_5b_all[has_wise]
    sp_5b = sp_5b_all[has_wise]
    p256_keep = p256_5b[has_wise]
    w1_map_5b = w1_sum256[p256_keep] / np.maximum(w1_cnt256[p256_keep], 1)
    log_w1_5b = np.log10(np.maximum(w1_map_5b, 1e-3))
    w1_std_5b = (log_w1_5b - float(np.median(log_w1_5b))) / max(float(np.std(log_w1_5b)), 1e-6)
    del pix_5b_all, sp_5b_all, th_5b, ph_5b, p256_5b, p256_keep, w1_sum256, w1_cnt256

    n_5b = len(pix_5b)
    area_5b = float(n_5b * hp.nside2pixarea(1024, degrees=True))
    f5b_col = sp_5b[:, feat_names.index("f_5b")]
    depth_opt_5b, seeing_5b = compute_composite_depth_and_seeing(sp_5b, feat_names)
    nside_b5, b5_pix, b5_bits = load_burst5b_healpix_bitmask()
    log(f"Built zero-leakage NSIDE=256 unWISE depth map & footprint: {100.0*has_wise.mean():.2f}% of clean_5b ({area_5b:.1f} deg^2 pre-bstar).", t0)

    # 3. Load L5_unwise disjoint pool from $SLURM_TMPDIR & apply clean_5b_wise + tier2_recommended mask
    pool = np.load(tmp_dir / "l5_unwise_pool.npz")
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
    del ra_5b, dec_5b, idx_5b, row_5b, z50_5b, szn_5b, odds_5b, mref_5b, w1d_5b, keep_rec
    gc.collect()

    # Combined optical + WISE composite depth for depth-stratified q70
    depth_comb_5b = 0.75 * depth_opt_5b + 0.25 * w1_std_5b

    depth_opt_l = depth_opt_5b[idx_l]
    w1_std_l = w1_std_5b[idx_l]
    depth_comb_l = depth_comb_5b[idx_l]
    seeing_l = seeing_5b[idx_l]
    base_all = np.ones(len(ra_l), dtype=bool)

    # Compare raw szn <= 0.025 vs depth_stratified_q70 on BOTH optical depth and WISE depth!
    mask_raw_025 = szn_l <= 0.025
    mask_strat_2d = select_depth_stratified_quality(
        z50_l, szn_l, odds_l, depth_comb_l, seeing_l, [L5_Z_MIN, L5_Z_MAX],
        keep_frac=L5_KEEP_FRAC, n_depth_bins=10, n_seeing_bins=3,
    )
    mask_l5 = mask_strat_2d[:, 0]

    depth_coupling = {
        "raw_szn025_vs_opt_depth": depth_selection_coupling_slope(mask_raw_025, base_all, depth_opt_l),
        "raw_szn025_vs_wise_w1_depth": depth_selection_coupling_slope(mask_raw_025, base_all, w1_std_l),
        "q70_vs_opt_depth": depth_selection_coupling_slope(mask_l5, base_all, depth_opt_l),
        "q70_vs_wise_w1_depth": depth_selection_coupling_slope(mask_l5, base_all, w1_std_l),
        "q70_vs_comb_depth": depth_selection_coupling_slope(mask_l5, base_all, depth_comb_l),
    }
    for k, v in depth_coupling.items():
        log(f"  [Depth coupling {k:28s}] slope/sig={v['slope_per_sigma_depth']:+.5f}, max-min={v['max_min_frac_diff']:.4f}", t0)

    # 4. Train neural w_sys (optical SP + psfdepth_w1) for L5_unwise
    sp_ext_5b = np.column_stack([sp_5b, log_w1_5b])
    X_ext_5b, _, _ = wsys.standardize_features(sp_ext_5b)
    fold_5b = wsys.assign_spatial_folds(pix_5b, nside_in=1024, nside_patch=8, n_folds=5, seed=20261215)

    idx_sel = idx_l[mask_l5]
    cnt_l5 = np.bincount(idx_sel, minlength=n_5b).astype(np.float64)
    res_wsys = wsys.fit_mlp_sysnet_wsys(
        cnt_l5, X_ext_5b, fold_5b, completeness=f5b_col,
        hidden_dims=(32, 16), l2=2e-4, lr=5e-3, n_epochs=25, batch_size=65536, n_ensemble=2, seed=9805,
    )
    w_mlp_pix = np.asarray(res_wsys["weights"], dtype=np.float64)
    w_sys_l5 = w_mlp_pix[idx_sel]
    log(
        f"L5_unwise selected: {int(mask_l5.sum()):,} / {len(ra_l):,} lenses | "
        f"neural w_sys (opt+W1): r2_oof={res_wsys['r2_oof']:.5f}, w_std={res_wsys['w_std']:.4f}",
        t0,
    )

    # Save compact clean L5_unwise catalogue for Job 2B (SOM+alpha) and Job 2C (DESI w_ur)
    cat_out = DATA_DIR / "l5_unwise_clean_lens_cat.npz"
    np.savez_compressed(
        cat_out,
        row=row_l[mask_l5].astype(np.int64),
        ra=ra_l[mask_l5].astype(np.float32),
        dec=dec_l[mask_l5].astype(np.float32),
        w_sys=w_sys_l5.astype(np.float32),
        z50=z50_l[mask_l5].astype(np.float32),
        szn=szn_l[mask_l5].astype(np.float32),
        odds=odds_l[mask_l5].astype(np.float32),
        mref=mref_l[mask_l5].astype(np.float32),
        psfdepth_w1=w1d_l[mask_l5].astype(np.float32),
        depth_opt=depth_opt_l[mask_l5].astype(np.float32),
        depth_comb=depth_comb_l[mask_l5].astype(np.float32),
        seeing=seeing_l[mask_l5].astype(np.float32),
        idx_5b=idx_sel.astype(np.int32),
        pix_5b_wise=pix_5b.astype(np.int64),
        pool_depth_comb_q=np.quantile(depth_comb_l, np.linspace(0.0, 1.0, 11)),
        pool_seeing_q=np.quantile(seeing_l, np.linspace(0.0, 1.0, 4)),
    )
    log(f"Saved clean L5_unwise lens catalogue to {cat_out}", t0)

    # 5. Build uniform randoms on exact clean_5b + tier2_recommended footprint
    ran_ra, ran_dec = make_uniform_randoms(pix_5b, 4_000_000, seed=20261216)
    keep_r_rec = apply_burst5b_healpix_mask(ran_ra, ran_dec, nside_b5, b5_pix, b5_bits, bits=BIT_TIER2_RECOMMENDED)
    ran_ra = ran_ra[keep_r_rec]
    ran_dec = ran_dec[keep_r_rec]
    area_eff = float(area_5b * float(keep_r_rec.mean()))
    Wr = float(len(ran_ra))
    n_l5 = int(mask_l5.sum())
    nbar_l5 = float(n_l5 / (area_eff * 3600.0))
    del keep_r_rec

    # Map randoms to pix_5b for optical-depth & WISE-depth split null tests
    ran_pix = hp.ang2pix(1024, ran_ra.astype(np.float64), ran_dec.astype(np.float64), lonlat=True)
    ran_idx = np.clip(np.searchsorted(pix_5b, ran_pix), 0, n_5b - 1)
    ran_dopt = depth_opt_5b[ran_idx]
    ran_dw1 = w1_std_5b[ran_idx]
    del ran_pix, ran_idx

    # 6. Measure w(theta) (raw + w_sys), optical-depth split w(theta), and WISE-depth split w(theta)
    tc_nn = dict(min_sep=tb["min_arcmin"], max_sep=tb["max_arcmin"], nbins=nb, sep_units="arcmin", bin_slop=0.15, num_threads=threads)
    tc_ng = dict(min_sep=tb["min_arcmin"], max_sep=tb["max_arcmin"], nbins=nb, sep_units="arcmin", bin_slop=0.25, num_threads=threads)

    ra_sel = ra_l[mask_l5]
    dec_sel = dec_l[mask_l5]
    dopt_sel = depth_opt_l[mask_l5]
    dw1_sel = w1_std_l[mask_l5]

    rc = treecorr.Catalog(ra=ran_ra, dec=ran_dec, ra_units="deg", dec_units="deg")
    rr = treecorr.NNCorrelation(**tc_nn)
    rr.process(rc)

    def _measure_w_one(ra_d: np.ndarray, dec_d: np.ndarray, w_d: np.ndarray, rc_use: treecorr.Catalog, rr_use: treecorr.NNCorrelation) -> tuple[np.ndarray, np.ndarray]:
        dc = treecorr.Catalog(ra=ra_d, dec=dec_d, w=w_d, ra_units="deg", dec_units="deg")
        dd = treecorr.NNCorrelation(**tc_nn)
        dr = treecorr.NNCorrelation(**tc_nn)
        dd.process(dc)
        dr.process(dc, rc_use)
        xi, varxi = dd.calculateXi(rr=rr_use, dr=dr)
        return np.asarray(xi, dtype=np.float64), np.asarray(np.sqrt(np.maximum(varxi, 1e-18)), dtype=np.float64)

    w_l5_wsys, w_l5_err = _measure_w_one(ra_sel, dec_sel, w_sys_l5, rc, rr)
    w_l5_raw, _ = _measure_w_one(ra_sel, dec_sel, np.ones_like(w_sys_l5), rc, rr)
    log(f"Measured L5_unwise w(theta): w_wsys[0]={w_l5_wsys[0]:.4f}, w_wsys[10]={w_l5_wsys[10]:.5f}", t0)

    # Optical-depth and WISE-W1-depth split null tests
    def _depth_split_null(vals_l: np.ndarray, vals_r: np.ndarray, label: str) -> dict:
        med = float(np.median(vals_r))
        m_hi_l, m_lo_l = vals_l >= med, vals_l < med
        m_hi_r, m_lo_r = vals_r >= med, vals_r < med
        rc_hi = treecorr.Catalog(ra=ran_ra[m_hi_r], dec=ran_dec[m_hi_r], ra_units="deg", dec_units="deg")
        rc_lo = treecorr.Catalog(ra=ran_ra[m_lo_r], dec=ran_dec[m_lo_r], ra_units="deg", dec_units="deg")
        rr_hi = treecorr.NNCorrelation(**tc_nn); rr_hi.process(rc_hi)
        rr_lo = treecorr.NNCorrelation(**tc_nn); rr_lo.process(rc_lo)
        w_hi, e_hi = _measure_w_one(ra_sel[m_hi_l], dec_sel[m_hi_l], w_sys_l5[m_hi_l], rc_hi, rr_hi)
        w_lo, e_lo = _measure_w_one(ra_sel[m_lo_l], dec_sel[m_lo_l], w_sys_l5[m_lo_l], rc_lo, rr_lo)
        dw = w_hi - w_lo
        edw = np.sqrt(e_hi ** 2 + e_lo ** 2)
        # Check on science scales theta in [10', 100']
        ms = (theta_meas >= 10.0) & (theta_meas <= 100.0)
        c2 = float(np.sum((dw[ms] / np.maximum(edw[ms], 1e-8)) ** 2))
        dof = int(ms.sum())
        log(f"  [Depth-split {label:12s}] chi2/dof(10-100')={c2/max(dof,1):.2f} (dof={dof}), med|dw|={float(np.median(np.abs(dw[ms]))):.5f}", t0)
        return {
            "w_high": w_hi.round(7).tolist(),
            "w_low": w_lo.round(7).tolist(),
            "dw": dw.round(7).tolist(),
            "dw_shot_err": edw.round(7).tolist(),
            "chi2_shot_10_100": round(c2, 2),
            "dof_10_100": dof,
            "rchi2_shot_10_100": round(c2 / max(dof, 1), 3),
        }

    null_opt_depth = _depth_split_null(dopt_sel, ran_dopt, "opt_depth")
    null_w1_depth = _depth_split_null(dw1_sel, ran_dw1, "wise_w1")

    # 7. Load UNIONS v2.0.0 tomographic sources & measure gamma_t (blinded atomically!), gamma_x, boost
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

    rgs = []
    for j in range(4):
        rg = treecorr.NGCorrelation(**tc_ng)
        rg.process(rc, src_cats[j])
        rgs.append(rg)

    dc_l5 = treecorr.Catalog(ra=ra_sel, dec=dec_sel, w=w_sys_l5, ra_units="deg", dec_units="deg")
    Wd = float(np.sum(w_sys_l5))
    gt_l5_raw = np.zeros((4, nb), dtype=np.float64)
    gx_l5 = np.zeros((4, nb), dtype=np.float64)
    gx_err_l5 = np.zeros((4, nb), dtype=np.float64)
    boost_l5 = np.ones((4, nb), dtype=np.float64)
    for j in range(4):
        dg = treecorr.NGCorrelation(**tc_ng)
        dg.process(dc_l5, src_cats[j])
        gt_l5_raw[j] = dg.xi - rgs[j].xi
        gx_l5[j] = dg.xi_im - rgs[j].xi_im
        gx_err_l5[j] = np.sqrt(np.maximum(dg.varxi + rgs[j].varxi, 1e-18))
        boost_l5[j] = (Wr / max(Wd, 1e-12)) * (dg.weight / np.maximum(rgs[j].weight, 1e-12))

    # B-mode null test gamma_x on science scales (theta >= 7')
    ms_g = theta_meas >= 7.0
    gx_chi2 = float(np.sum((gx_l5[:, ms_g] / gx_err_l5[:, ms_g]) ** 2))
    gx_dof = int(4 * ms_g.sum())
    gx_pte = float(chi2_dist.sf(gx_chi2, gx_dof))
    log(f"L5_unwise gamma_x B-mode null (theta>=7'): chi2/dof={gx_chi2/gx_dof:.3f} (chi2={gx_chi2:.1f}/{gx_dof}, pte={gx_pte:.4f})", t0)

    # 8. Build initial 5-bin (4-bin + L5_unwise) engine & atomically blind L5_unwise gamma_t in memory!
    # Initial L5 n(z): smooth Gaussian centered at z=0.91, sigma=0.075 (will be atomically re-blinded to exact SOM n(z) + alpha_mag in closure!)
    nz_l5_init = np.exp(-0.5 * ((z_l_4 - 0.91) / 0.075) ** 2)
    nz_l5_init /= max(float(np.trapezoid(nz_l5_init, z_l_4)), 1e-12)
    nz_5b_init = np.column_stack([nz_l_4, nz_l5_init])
    nbar_5b = list(nbar_4) + [nbar_l5]
    alpha_5b_init = list(alpha_4) + [2.5]
    dz_sig_5b_init = list(dz_sig_4) + [0.020]
    z_means_5b_init = [float(np.trapezoid(z_l_4 * nz_5b_init[:, k], z_l_4)) for k in range(5)]

    eng_init = ThreeByTwoEngine.create("frostz", cfg)
    eng_init.z_l = z_l_4
    eng_init.nz_l = nz_5b_init
    eng_init.lens_meta = dict(eng_init.lens_meta)
    eng_init.lens_meta["n_bins"] = 5
    eng_init.lens_meta["z_means"] = z_means_5b_init
    eng_init.lens_meta["n_bar_arcmin2"] = nbar_5b
    eng_init.lens_meta["dz_sigma"] = dz_sig_5b_init
    eng_init.lens_meta["b1_fid"] = [1.25 + 0.65 * zm for zm in z_means_5b_init]
    eng_init.lens_meta["alpha_mag"] = alpha_5b_init
    masks_init_eft = build_scale_cut_mask(eng_init.theta_arcmin, eng_init.lens_meta["z_means"], cfg, "eft_1loop")

    zeros_5b = {
        "xi_p": np.zeros_like(blinded_xip),
        "xi_m": np.zeros_like(blinded_xim),
        "gt": np.zeros((5, 4, nb), dtype=np.float64),
        "w": np.zeros((5, nb), dtype=np.float64),
    }
    shift_5b, blind_stamp = apply_blind_atomic(zeros_5b, eng_init, masks_init_eft)
    gt_l5_bl = gt_l5_raw + np.asarray(shift_5b["gt"][4], dtype=np.float64)
    del gt_l5_raw, shift_5b, zeros_5b

    gt_5b_bl = np.concatenate([blinded_gt4, gt_l5_bl[None, :, :]], axis=0)
    w_5b = np.concatenate([w4, w_l5_wsys[None, :]], axis=0)

    out_stem = "unions_3x2pt_frostz_w11_4bin_plus_l5_unwise_init_blinded"
    np.savez_compressed(
        DATA_DIR / f"{out_stem}.npz",
        xi_p=blinded_xip,
        xi_m=blinded_xim,
        gt=gt_5b_bl,
        w=w_5b,
        w_l5_raw=w_l5_raw,
        w_l5_err=w_l5_err,
        gx_l5=gx_l5,
        gx_err_l5=gx_err_l5,
        boost_l5=boost_l5,
        theta_arcmin=theta_meas,
        z_l=z_l_4,
        nz_l_init=nz_5b_init,
        alpha_mag_init=np.asarray(alpha_5b_init, dtype=np.float64),
        dz_sigma_init=np.asarray(dz_sig_5b_init, dtype=np.float64),
        n_bar_arcmin2=np.asarray(nbar_5b, dtype=np.float64),
        blind_id=blind_stamp["BLIND_ID"],
    )
    (DATA_DIR / f"{out_stem}.stamp.json").write_text(json.dumps(blind_stamp, indent=2))

    summary = {
        "blind_id": blind_stamp["BLIND_ID"],
        "blind_sha256": blind_stamp["BLIND_SHA256"],
        "blind_mode": blind_stamp["BLIND_MODE"],
        "z_edges_l5": [L5_Z_MIN, L5_Z_MAX],
        "keep_frac": L5_KEEP_FRAC,
        "area_eff_deg2": round(area_eff, 3),
        "n_total_zbin_wide": n_total_zbin,
        "n_excluded_overlap_4bin": n_overlap_4bin,
        "n_pool_clean5b_tier2": int(len(ra_l)),
        "n_selected_l5_unwise": n_l5,
        "n_bar_l5_arcmin2": round(nbar_l5, 5),
        "n_bar_5bin_total_arcmin2": round(float(sum(nbar_5b)), 5),
        "wsys_opt_plus_w1": {
            "r2_oof": round(float(res_wsys["r2_oof"]), 5),
            "w_std": round(float(res_wsys["w_std"]), 4),
        },
        "depth_selection_coupling": depth_coupling,
        "null_tests": {
            "gamma_x_theta_ge_7": {
                "chi2": round(gx_chi2, 2),
                "dof": gx_dof,
                "rchi2": round(gx_chi2 / max(gx_dof, 1), 3),
                "pte": round(gx_pte, 4),
            },
            "boost_l5_max_theta_ge_7": round(float(np.max(boost_l5[:, ms_g])), 4),
            "boost_l5_med_theta_ge_7": round(float(np.median(boost_l5[:, ms_g])), 4),
            "opt_depth_split_w": null_opt_depth,
            "wise_w1_depth_split_w": null_w1_depth,
        },
        "wall_time_s": round(time.time() - t0, 1),
    }
    (DATA_DIR / "wave11_l5_unwise_measure.json").write_text(json.dumps(summary, indent=2))
    log(f"Saved blinded 5-bin init DV ({out_stem}.npz) & wave11_l5_unwise_measure.json", t0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["prep-parquet", "measure"], required=True)
    ap.add_argument("--tmp-dir", type=Path, required=True)
    args = ap.parse_args()
    if args.mode == "prep-parquet":
        run_prep_parquet(args.tmp_dir)
    else:
        run_build_and_measure(args.tmp_dir)


if __name__ == "__main__":
    main()
