#!/usr/bin/env python3
"""Burst 32 Phase 2: Measure pure-null 20-pair gamma_x + 32-patch jackknife SR covariance
and two NEW blinded 50/50 survey-property splits (exp_depth/n_exp and E(B-V) ebv_dust).

HARD BLINDING WALL:
- Never prints or saves unblinded `gt`, `xi_p`, `xi_m`, or cosmology.
- Applies the exact sealed `unions-r4-3x2pt-v1:b82796449dfc760e` shift (`apply_blind_atomic`)
  in memory to every jackknife `gt` patch before forming shear ratios, and to every split half
  data vector before saving.
- All temporary files live strictly in `$SLURM_TMPDIR`.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import healpy as hp
import numpy as np
import treecorr
from astropy.io import fits

R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
R4_DATA = R4_DIR / "data"
DELTA_DIR = Path("/project/6001537/cmurray/holiday_watershed/delta")
DELTA_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR = Path(os.environ.get("SLURM_TMPDIR", "/tmp/b32_tmp"))
SHAPE_FITS = Path("/project/6001537/cdaley/cosmo-val-v2-tomo-alltiles/catalogue/shape_catalog_tomo.fits")
BURST5B_MASK = Path("/project/6001537/cmurray/holiday_watershed/data/delta_burst5_spike_ghost_mask_nside4096.npz")

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(R4_DIR))

from blinding import apply_blind_atomic  # noqa: E402
from sr_and_split_model import (  # noqa: E402
    EXPECTED_BLIND_ID,
    EXPECTED_BLIND_SHA256,
    compute_scale_averaged_sr_prediction,
    select_sr_theta_mask,
)
from theory_3x2pt import ThreeByTwoEngine, build_scale_cut_mask, load_analysis_config  # noqa: E402

THREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))
FROSTZ_EDGES_4BIN = np.array([0.20, 0.36, 0.52, 0.68, 0.85], dtype=np.float64)
N_PATCHES = 32


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def build_uniform_randoms(pix_ring: np.ndarray, n_ran: int, nside: int = 1024, seed: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Generate uniform random (ra, dec) in degrees inside the given HEALPix RING pixels."""
    rng = np.random.default_rng(seed)
    chosen = rng.choice(pix_ring, size=n_ran, replace=True)
    theta_c, phi_c = hp.pix2ang(nside, chosen, nest=False)
    # Jitter within pixel scale (~3.4 arcmin for NSIDE=1024)
    pix_rad = np.sqrt(4.0 * np.pi / (12 * nside * nside))
    dth = rng.uniform(-0.5 * pix_rad, 0.5 * pix_rad, size=n_ran)
    dphi = rng.uniform(-0.5 * pix_rad, 0.5 * pix_rad, size=n_ran) / np.maximum(np.sin(theta_c), 0.1)
    dec = 90.0 - np.rad2deg(np.clip(theta_c + dth, 1e-4, np.pi - 1e-4))
    ra = np.mod(np.rad2deg(phi_c + dphi), 360.0)
    return ra.astype(np.float32), dec.astype(np.float32)


def lookup_in_sorted(sorted_arr: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.searchsorted(sorted_arr, query)
    idx_safe = np.minimum(idx, len(sorted_arr) - 1)
    found = (idx < len(sorted_arr)) & (sorted_arr[idx_safe] == query)
    return found, idx_safe


def measure_split_3x2pt(
    name: str,
    src_ra: np.ndarray,
    src_dec: np.ndarray,
    src_e1: np.ndarray,
    src_e2: np.ndarray,
    src_w: np.ndarray,
    src_bin: np.ndarray,
    src_mask: np.ndarray,
    lens_list: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    ran_list: list[tuple[np.ndarray, np.ndarray]],
    tc_kw: dict,
    shift_xip: np.ndarray,
    shift_xim: np.ndarray,
    shift_gt: np.ndarray,
    shift_w: np.ndarray,
    t0: float,
) -> dict[str, np.ndarray]:
    """Measure blinded (xi_p, xi_m, gt, w) + pure-null gx on one split half."""
    nb = tc_kw["nbins"]
    # Build source catalogs for this half
    s_cats = []
    s_counts = []
    for s in range(4):
        m = src_mask & (src_bin == (s + 1))
        s_counts.append(int(m.sum()))
        # Subtract mean shear per bin inside the half (standard additive c-term removal)
        e1_m = src_e1[m] - np.average(src_e1[m], weights=src_w[m])
        e2_m = src_e2[m] - np.average(src_e2[m], weights=src_w[m])
        s_cats.append(
            treecorr.Catalog(
                ra=src_ra[m],
                dec=src_dec[m],
                g1=e1_m,
                g2=e2_m,
                w=src_w[m],
                ra_units="deg",
                dec_units="deg",
            )
        )

    # 1. Cosmic shear (10 pairs)
    pairs = [(i, j) for i in range(4) for j in range(i, 4)]
    xi_p = np.zeros((10, nb), dtype=np.float64)
    xi_m = np.zeros((10, nb), dtype=np.float64)
    for p_idx, (i, j) in enumerate(pairs):
        gg = treecorr.GGCorrelation(**tc_kw)
        if i == j:
            gg.process(s_cats[i])
        else:
            gg.process(s_cats[i], s_cats[j])
        xi_p[p_idx] = gg.xip + shift_xip[p_idx]
        xi_m[p_idx] = gg.xim + shift_xim[p_idx]

    # 2. GGL (gt blinded, gx pure null) and Clustering w(theta)
    # Precompute RR and RG once for L1-L4 (shared randoms) and once for L5
    gt = np.zeros((5, 4, nb), dtype=np.float64)
    gx = np.zeros((5, 4, nb), dtype=np.float64)
    w_th = np.zeros((5, nb), dtype=np.float64)
    l_counts = []

    r_cat_14 = treecorr.Catalog(ra=ran_list[0][0], dec=ran_list[0][1], ra_units="deg", dec_units="deg")
    rr_14 = treecorr.NNCorrelation(**tc_kw)
    rr_14.process(r_cat_14)
    rg_14 = []
    for s_idx in range(4):
        rg = treecorr.NGCorrelation(**tc_kw)
        rg.process(r_cat_14, s_cats[s_idx])
        rg_14.append(rg)

    r_cat_5 = treecorr.Catalog(ra=ran_list[4][0], dec=ran_list[4][1], ra_units="deg", dec_units="deg")
    rr_5 = treecorr.NNCorrelation(**tc_kw)
    rr_5.process(r_cat_5)
    rg_5 = []
    for s_idx in range(4):
        rg = treecorr.NGCorrelation(**tc_kw)
        rg.process(r_cat_5, s_cats[s_idx])
        rg_5.append(rg)

    for l_idx in range(5):
        l_ra, l_dec, l_w = lens_list[l_idx]
        r_cat = r_cat_14 if l_idx < 4 else r_cat_5
        rr = rr_14 if l_idx < 4 else rr_5
        rg_use = rg_14 if l_idx < 4 else rg_5
        l_counts.append(int(len(l_ra)))
        l_cat = treecorr.Catalog(ra=l_ra, dec=l_dec, w=l_w, ra_units="deg", dec_units="deg")

        # w(theta) Landy-Szalay
        dd = treecorr.NNCorrelation(**tc_kw)
        dr = treecorr.NNCorrelation(**tc_kw)
        dd.process(l_cat)
        dr.process(l_cat, r_cat)
        w_raw, _ = dd.calculateXi(rr=rr, dr=dr)
        w_th[l_idx] = w_raw + shift_w[l_idx]

        # gt, gx with random subtraction
        for s_idx in range(4):
            ng = treecorr.NGCorrelation(**tc_kw)
            ng.process(l_cat, s_cats[s_idx])
            gt_raw = ng.xi - rg_use[s_idx].xi
            gx_raw = ng.xi_im - rg_use[s_idx].xi_im
            gt[l_idx, s_idx] = gt_raw + shift_gt[l_idx, s_idx]
            gx[l_idx, s_idx] = gx_raw

        del l_cat
        gc.collect()

    del r_cat_14, r_cat_5, rr_14, rr_5, rg_14, rg_5

    del s_cats
    gc.collect()
    log(f"  Finished split '{name}': n_src={s_counts}, n_lens={l_counts}", t0)
    return {
        f"{name}_xi_p": xi_p,
        f"{name}_xi_m": xi_m,
        f"{name}_gt": gt,
        f"{name}_gx": gx,
        f"{name}_w": w_th,
        f"{name}_n_src": np.asarray(s_counts, dtype=np.int64),
        f"{name}_n_lens": np.asarray(l_counts, dtype=np.int64),
    }


def main() -> None:
    t0 = time.time()
    cfg = load_analysis_config()
    tb = cfg["survey"]["theta_binning"]
    tc_kw = {
        "min_sep": float(tb["min_arcmin"]),
        "max_sep": float(tb["max_arcmin"]),
        "nbins": int(tb["nbins"]),
        "sep_units": "arcmin",
        "bin_slop": 0.15,
        "num_threads": THREADS,
    }

    # 1. Load frozen 5-bin hybrid-cov bundle (for theta grid & exact blind shift alignment)
    hyb = np.load(R4_DATA / "unions_3x2pt_frostz_prod_5bin_l5_unwise_bright_hybrid_cov_blinded.npz", allow_pickle=True)
    theta_arcmin = np.asarray(hyb["theta_arcmin"], dtype=np.float64)
    z_l = np.asarray(hyb["z_l"], dtype=np.float64)
    nz_l = np.asarray(hyb["nz_l"], dtype=np.float64)

    # Compute sealed Muir blind shift via apply_blind_atomic on zero arrays (NEVER printed!)
    eng = ThreeByTwoEngine.create("frostz", cfg)
    eng.z_l = z_l
    eng.nz_l = nz_l
    z_means = np.array(
        [float(np.trapezoid(z_l * nz_l[:, i], z_l) / np.trapezoid(nz_l[:, i], z_l)) for i in range(5)],
        dtype=np.float64,
    )
    eng.lens_meta["z_means"] = z_means.tolist()
    eng.lens_meta["alpha_mag"] = np.asarray(hyb["alpha_mag"], dtype=np.float64).tolist()
    masks = build_scale_cut_mask(theta_arcmin, z_means, cfg, "eft_1loop")
    zero_dv = {
        "xi_p": np.zeros((10, tb["nbins"]), dtype=np.float64),
        "xi_m": np.zeros((10, tb["nbins"]), dtype=np.float64),
        "gt": np.zeros((5, 4, tb["nbins"]), dtype=np.float64),
        "w": np.zeros((5, tb["nbins"]), dtype=np.float64),
    }
    shift_dv, stamp = apply_blind_atomic(zero_dv, eng, masks)
    assert stamp["BLIND_ID"] == EXPECTED_BLIND_ID
    assert stamp["BLIND_SHA256"] == EXPECTED_BLIND_SHA256
    shift_xip = np.asarray(shift_dv["xi_p"], dtype=np.float64)
    shift_xim = np.asarray(shift_dv["xi_m"], dtype=np.float64)
    shift_gt = np.asarray(shift_dv["gt"], dtype=np.float64)
    shift_w = np.asarray(shift_dv["w"], dtype=np.float64)
    del shift_dv, zero_dv
    log(f"Loaded sealed blind shift (stamp={stamp['BLIND_ID']}:{stamp['BLIND_SHA256']}).", t0)

    # Comoving distances chi(z_mean) in Mpc/h for SR theta-window selection
    import jax.numpy as jnp
    from theory_3x2pt import make_cosmology
    from narcissus import theory as ntheory

    cosmo_fid = make_cosmology(cfg["fiducial_cosmology"]["omega_m"], cfg["fiducial_cosmology"]["S_8"], cfg)
    h_fid = float(cfg["fiducial_cosmology"]["h"])
    chi_l_mpch = np.asarray(ntheory.comoving_distance(cosmo_fid, jnp.asarray(z_means)), dtype=np.float64) * h_fid

    # 2. Load SP maps and frostz rows from $SLURM_TMPDIR
    sp = np.load(TMP_DIR / "b32_sp_maps.npz")
    fp_pix = np.asarray(sp["pix"], dtype=np.int64)
    exp_depth = np.asarray(sp["exp_depth"], dtype=np.float32)
    ebv_dust = np.asarray(sp["ebv_dust"], dtype=np.float32)
    valid_nexp = np.isfinite(exp_depth) & (exp_depth > 0)
    valid_ebv = np.isfinite(ebv_dust) & (ebv_dust >= 0)
    med_exp_depth = float(np.median(exp_depth[valid_nexp]))
    med_ebv_dust = float(np.median(ebv_dust[valid_ebv]))
    log(f"Loaded SP maps ({len(fp_pix):,} pix): med_exp_depth={med_exp_depth:.4f}, med_ebv_dust={med_ebv_dust:.4f}", t0)

    # 3. Load UNIONS tomographic sources + full RA/Dec for frostz row lookup
    with fits.open(SHAPE_FITS, memmap=True) as hdul:
        d = hdul[1].data
        ra_full = np.asarray(d["RA"], dtype=np.float32)
        dec_full = np.asarray(d["Dec"], dtype=np.float32)
        tbin_full = np.asarray(d["TOM_BIN_ID"], dtype=np.int8)
        sel_s = tbin_full >= 1
        src_ra = ra_full[sel_s].copy()
        src_dec = dec_full[sel_s].copy()
        src_e1 = np.asarray(d["e1"][sel_s], dtype=np.float32)
        src_e2 = np.asarray(d["e2"][sel_s], dtype=np.float32)
        src_w = np.asarray(d["w_des"][sel_s], dtype=np.float32)
        src_bin = tbin_full[sel_s].copy()
    log(f"Loaded {len(src_ra):,} tomographic sources (S1-S4).", t0)

    # Map sources to NSIDE=1024 SP pixels
    src_pix = hp.ang2pix(1024, src_ra, src_dec, lonlat=True, nest=False)
    in_sp_s, idx_sp_s = lookup_in_sorted(fp_pix, src_pix)
    src_nexp_high = in_sp_s & valid_nexp[idx_sp_s] & (exp_depth[idx_sp_s] >= med_exp_depth)
    src_nexp_low = in_sp_s & valid_nexp[idx_sp_s] & (exp_depth[idx_sp_s] < med_exp_depth)
    src_ebv_high = in_sp_s & valid_ebv[idx_sp_s] & (ebv_dust[idx_sp_s] >= med_ebv_dust)
    src_ebv_low = in_sp_s & valid_ebv[idx_sp_s] & (ebv_dust[idx_sp_s] < med_ebv_dust)
    del src_pix, idx_sp_s

    # 4. Reconstruct L1-L4 frostz opt_4bin_strat_q70 + load L5_unwise_bright
    fr = np.load(TMP_DIR / "b32_frostz_rows.npz")
    fr_rows = fr["rows"]
    fr_z50 = fr["z50"]
    fr_sig = fr["sig_rel"]
    fr_ra = ra_full[fr_rows].copy()
    fr_dec = dec_full[fr_rows].copy()
    del ra_full, dec_full, tbin_full, fr
    gc.collect()

    # Keep inside clean footprint + top 70% sharpest photo-z per bin (matching opt_4bin_strat_q70)
    fr_pix = hp.ang2pix(1024, fr_ra, fr_dec, lonlat=True, nest=False)
    in_fp_fr, idx_fp_fr = lookup_in_sorted(fp_pix, fr_pix)
    # Apply Burst 5b bright-star mask if available
    if BURST5B_MASK.exists():
        b5 = np.load(BURST5B_MASK)
        bad_pix_4096 = np.sort(np.asarray(b5["bad_pix_4096"], dtype=np.int64)) if "bad_pix_4096" in b5.files else None
        if bad_pix_4096 is not None:
            fr_pix4096 = hp.ang2pix(4096, fr_ra, fr_dec, lonlat=True, nest=False)
            is_bad, _ = lookup_in_sorted(bad_pix_4096, fr_pix4096)
            in_fp_fr = in_fp_fr & (~is_bad)
            del fr_pix4096, is_bad

    lens_full: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for k in range(4):
        m_k = in_fp_fr & (fr_z50 >= FROSTZ_EDGES_4BIN[k]) & (fr_z50 < FROSTZ_EDGES_4BIN[k + 1])
        sig_cut = float(np.quantile(fr_sig[m_k], 0.70))
        m_k = m_k & (fr_sig <= sig_cut)
        lens_full.append((fr_ra[m_k], fr_dec[m_k], np.ones(int(m_k.sum()), dtype=np.float32)))
    del fr_ra, fr_dec, fr_z50, fr_sig, fr_pix, in_fp_fr, idx_fp_fr

    l5 = np.load(R4_DATA / "l5_unwise_bright_clean_lens_cat.npz")
    lens_full.append(
        (
            np.asarray(l5["ra"], dtype=np.float32),
            np.asarray(l5["dec"], dtype=np.float32),
            np.asarray(l5["w_sys"], dtype=np.float32),
        )
    )
    pix_l5 = np.sort(np.asarray(l5["pix_5b_wise"], dtype=np.int64))
    del l5
    log(f"Built 5-bin lenses: {[len(x[0]) for x in lens_full]}", t0)

    # Uniform randoms for L1-L4 (fp_pix) and L5 (pix_l5)
    ran_14_ra, ran_14_dec = build_uniform_randoms(fp_pix, 2_500_000, nside=1024, seed=321)
    ran_5_ra, ran_5_dec = build_uniform_randoms(pix_l5, 1_500_000, nside=1024, seed=325)

    # 5. Full-footprint 32-patch k-means jackknife for 20-pair gamma_x + blinded Shear-Ratio JK covariance
    log("Running 32-patch k-means jackknife for 20-pair gx and blinded SR covariance...", t0)
    patch_seed_cat = treecorr.Catalog(
        ra=ran_14_ra[::10], dec=ran_14_dec[::10], ra_units="deg", dec_units="deg", npatch=N_PATCHES
    )
    patch_centers = patch_seed_cat.patch_centers
    del patch_seed_cat

    # Build patched source catalogs
    s_cats_jk = []
    for s in range(4):
        m = src_bin == (s + 1)
        e1_m = src_e1[m] - np.average(src_e1[m], weights=src_w[m])
        e2_m = src_e2[m] - np.average(src_e2[m], weights=src_w[m])
        s_cats_jk.append(
            treecorr.Catalog(
                ra=src_ra[m],
                dec=src_dec[m],
                g1=e1_m,
                g2=e2_m,
                w=src_w[m],
                ra_units="deg",
                dec_units="deg",
                patch_centers=patch_centers,
            )
        )

    nb = int(tb["nbins"])
    gx_full = np.zeros((5, 4, nb), dtype=np.float64)
    gx_err_diag = np.zeros((5, 4, nb), dtype=np.float64)
    # Leave-one-out patch arrays: gx_loo (32, 5, 4, 20) and blinded gt_loo (32, 5, 4, 20)
    gx_loo = np.zeros((N_PATCHES, 5, 4, nb), dtype=np.float64)
    gt_blind_loo = np.zeros((N_PATCHES, 5, 4, nb), dtype=np.float64)

    # Precompute RG jackknife once for L1-L4 and once for L5
    r_cat_jk_14 = treecorr.Catalog(
        ra=ran_14_ra, dec=ran_14_dec, ra_units="deg", dec_units="deg", patch_centers=patch_centers
    )
    r_cat_jk_5 = treecorr.Catalog(
        ra=ran_5_ra, dec=ran_5_dec, ra_units="deg", dec_units="deg", patch_centers=patch_centers
    )
    rg_jk_14 = []
    rg_jk_5 = []
    for s_idx in range(4):
        rg14 = treecorr.NGCorrelation(**tc_kw, var_method="jackknife")
        rg14.process(r_cat_jk_14, s_cats_jk[s_idx])
        rg_jk_14.append(rg14)
        rg5 = treecorr.NGCorrelation(**tc_kw, var_method="jackknife")
        rg5.process(r_cat_jk_5, s_cats_jk[s_idx])
        rg_jk_5.append(rg5)
    log("  Precomputed 32-patch JK RG for L1-L4 and L5.", t0)

    for l_idx in range(5):
        l_ra, l_dec, l_w = lens_full[l_idx]
        l_cat = treecorr.Catalog(
            ra=l_ra, dec=l_dec, w=l_w, ra_units="deg", dec_units="deg", patch_centers=patch_centers
        )
        rg_list_jk = rg_jk_14 if l_idx < 4 else rg_jk_5
        for s_idx in range(4):
            ng = treecorr.NGCorrelation(**tc_kw, var_method="jackknife")
            ng.process(l_cat, s_cats_jk[s_idx])
            rg = rg_list_jk[s_idx]

            gx_full[l_idx, s_idx] = ng.xi_im - rg.xi_im
            gx_err_diag[l_idx, s_idx] = np.sqrt(np.maximum(ng.varxi + rg.varxi, 1e-30))

            # Extract leave-one-out jackknife patch vectors directly from TreeCorr results dict
            # For each patch p, leave-one-out excludes all pairs where lens patch == p
            for p in range(N_PATCHES):
                w_ng = np.zeros(nb, dtype=np.float64)
                x_ng = np.zeros(nb, dtype=np.float64)
                y_ng = np.zeros(nb, dtype=np.float64)
                for (p1, _p2), res in ng.results.items():
                    if p1 == p:
                        continue
                    w_ng += res.weight
                    x_ng += res.xi * res.weight
                    y_ng += res.xi_im * res.weight
                w_rg = np.zeros(nb, dtype=np.float64)
                x_rg = np.zeros(nb, dtype=np.float64)
                y_rg = np.zeros(nb, dtype=np.float64)
                for (p1, _p2), res in rg.results.items():
                    if p1 == p:
                        continue
                    w_rg += res.weight
                    x_rg += res.xi * res.weight
                    y_rg += res.xi_im * res.weight
                gt_p_raw = (x_ng / np.maximum(w_ng, 1e-30)) - (x_rg / np.maximum(w_rg, 1e-30))
                gx_p_raw = (y_ng / np.maximum(w_ng, 1e-30)) - (y_rg / np.maximum(w_rg, 1e-30))
                # HARD BLINDING WALL: apply sealed shift_gt in memory immediately!
                gt_blind_loo[p, l_idx, s_idx] = gt_p_raw + shift_gt[l_idx, s_idx]
                gx_loo[p, l_idx, s_idx] = gx_p_raw

        del l_cat
        gc.collect()
        log(f"  Completed 32-patch JK GGL for L{l_idx+1}", t0)

    del s_cats_jk, r_cat_jk_14, r_cat_jk_5, rg_jk_14, rg_jk_5
    gc.collect()

    # Compute 32-patch JK covariance for:
    # (a) Small-scale blinded shear ratios R(2..6 Mpc/h) and R(1.5..6 Mpc/h)
    # (b) Scale-averaged gx_bar (20,) and per-pair gx_theta (5, 4, 20, 20)
    jk_fac = (N_PATCHES - 1.0) / N_PATCHES

    r_loo_2_6 = np.array(
        [
            compute_scale_averaged_sr_prediction(gt_blind_loo[p], theta_arcmin, chi_l_mpch, r_min_mpch=2.0, r_max_mpch=6.0)
            for p in range(N_PATCHES)
        ],
        dtype=np.float64,
    )
    dr_2_6 = r_loo_2_6 - np.mean(r_loo_2_6, axis=0, keepdims=True)
    cov_sr_jk_2_6 = jk_fac * (dr_2_6.T @ dr_2_6)

    r_loo_1p5_6 = np.array(
        [
            compute_scale_averaged_sr_prediction(gt_blind_loo[p], theta_arcmin, chi_l_mpch, r_min_mpch=1.5, r_max_mpch=6.0)
            for p in range(N_PATCHES)
        ],
        dtype=np.float64,
    )
    dr_1p5_6 = r_loo_1p5_6 - np.mean(r_loo_1p5_6, axis=0, keepdims=True)
    cov_sr_jk_1p5_6 = jk_fac * (dr_1p5_6.T @ dr_1p5_6)

    # Immediately discard gt_blind_loo (never written to disk!)
    del gt_blind_loo, r_loo_2_6, r_loo_1p5_6, dr_2_6, dr_1p5_6
    gc.collect()

    # Pure-null gx JK covariances
    cov_gx_jk_per_pair = np.zeros((5, 4, nb, nb), dtype=np.float64)
    for l_idx in range(5):
        for s_idx in range(4):
            dg = gx_loo[:, l_idx, s_idx, :] - np.mean(gx_loo[:, l_idx, s_idx, :], axis=0, keepdims=True)
            cov_gx_jk_per_pair[l_idx, s_idx] = jk_fac * (dg.T @ dg)

    # Scale-averaged gx_bar in R in [2, 6] Mpc/h for Rx null ratios
    sr_mask_2_6 = select_sr_theta_mask(theta_arcmin, chi_l_mpch, r_min_mpch=2.0, r_max_mpch=6.0)
    gx_bar_loo = np.zeros((N_PATCHES, 20), dtype=np.float64)
    for l_idx in range(5):
        w_raw = np.where(sr_mask_2_6[l_idx], theta_arcmin ** (-1.0), 0.0)
        w_norm = w_raw / np.sum(w_raw)
        for s_idx in range(4):
            gx_bar_loo[:, l_idx * 4 + s_idx] = gx_loo[:, l_idx, s_idx, :] @ w_norm
    dgb = gx_bar_loo - np.mean(gx_bar_loo, axis=0, keepdims=True)
    cov_gx_jk_bar = jk_fac * (dgb.T @ dgb)

    # 6. Measure TWO NEW blinded 50/50 survey-property splits: exp_depth (n_exp) and ebv_dust (E(B-V))
    log("Running 2 NEW blinded 50/50 survey-property splits (exp_depth and ebv_dust)...", t0)
    split_results: dict[str, np.ndarray] = {}

    def filter_lens_and_ran(sp_vals: np.ndarray, sp_valid: np.ndarray, med: float, high: bool):
        l_out, r_out = [], []
        for l_idx in range(5):
            l_ra, l_dec, l_w = lens_full[l_idx]
            lpix = hp.ang2pix(1024, l_ra, l_dec, lonlat=True, nest=False)
            ok, idx = lookup_in_sorted(fp_pix, lpix)
            cond = (sp_vals[idx] >= med) if high else (sp_vals[idx] < med)
            m = ok & sp_valid[idx] & cond
            l_out.append((l_ra[m], l_dec[m], l_w[m]))

            r_ra, r_dec = (ran_14_ra, ran_14_dec) if l_idx < 4 else (ran_5_ra, ran_5_dec)
            rpix = hp.ang2pix(1024, r_ra, r_dec, lonlat=True, nest=False)
            rok, ridx = lookup_in_sorted(fp_pix, rpix)
            rcond = (sp_vals[ridx] >= med) if high else (sp_vals[ridx] < med)
            rm = rok & sp_valid[ridx] & rcond
            r_out.append((r_ra[rm], r_dec[rm]))
        return l_out, r_out

    for sp_name, sp_vals, sp_valid, med, s_hi, s_lo in [
        ("nexp", exp_depth, valid_nexp, med_exp_depth, src_nexp_high, src_nexp_low),
        ("ebv", ebv_dust, valid_ebv, med_ebv_dust, src_ebv_high, src_ebv_low),
    ]:
        l_hi, r_hi = filter_lens_and_ran(sp_vals, sp_valid, med, high=True)
        split_results.update(
            measure_split_3x2pt(
                f"{sp_name}_high",
                src_ra, src_dec, src_e1, src_e2, src_w, src_bin, s_hi,
                l_hi, r_hi, tc_kw, shift_xip, shift_xim, shift_gt, shift_w, t0,
            )
        )
        l_lo, r_lo = filter_lens_and_ran(sp_vals, sp_valid, med, high=False)
        split_results.update(
            measure_split_3x2pt(
                f"{sp_name}_low",
                src_ra, src_dec, src_e1, src_e2, src_w, src_bin, s_lo,
                l_lo, r_lo, tc_kw, shift_xip, shift_xim, shift_gt, shift_w, t0,
            )
        )

    out_npz = DELTA_DIR / "burst32_treecorr_nulls_and_splits_blinded.npz"
    np.savez_compressed(
        out_npz,
        blind_id=np.asarray(stamp["BLIND_ID"]),
        blind_sha256=np.asarray(stamp["BLIND_SHA256"]),
        theta_arcmin=theta_arcmin,
        chi_l_mpch=chi_l_mpch,
        n_patches_jk=np.asarray(N_PATCHES, dtype=np.int64),
        med_exp_depth=np.asarray(med_exp_depth, dtype=np.float64),
        med_ebv_dust=np.asarray(med_ebv_dust, dtype=np.float64),
        gx_full=gx_full,
        gx_err_diag=gx_err_diag,
        cov_gx_jk_per_pair=cov_gx_jk_per_pair,
        cov_gx_jk_bar=cov_gx_jk_bar,
        cov_sr_jk_2_6=cov_sr_jk_2_6,
        cov_sr_jk_1p5_6=cov_sr_jk_1p5_6,
        **split_results,
    )
    log(f"Saved {out_npz} cleanly (strictly blinded; zero unblinded gt/xi_pm written).", t0)


if __name__ == "__main__":
    main()
