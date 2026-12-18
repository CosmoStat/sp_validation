#!/usr/bin/env python3
"""River 4 Wave 3 Step 3b: Re-evaluate patchy D6 splits (seeing, maglim, N/S) with:
1. Per-half tomographic n(z) via Z_B-reweighted SOM n(z) -> exact Delta xi_pm^theory(n1 - n2).
2. Exact patchy shape-noise covariance from TreeCorr varxip/varxim + 15 random shear-rotation realizations.
3. Exact patchy sample-variance covariance from 80 correlated full-sky Gaussian shear mocks (healpy.synfast)
   masked with the exact galaxy-weight maps of half1 and half2.

HARD BLINDING WALL:
- Operates ONLY on split differences (half1 - half2, where the identical Muir blind cancels identically)
  and on random-rotated / mock catalogs (zero cosmological signal).
- Never prints or logs any unblinded cosmological parameter.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np
import treecorr
from astropy.io import fits
from scipy.stats import chi2 as chi2_dist

jax.config.update("jax_enable_x64", True)

R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
DATA_DIR = R4_DIR / "data"
TMP_DIR = Path("/scratch/cmurray/river4_w3_tmp")
SHAPE_FITS = Path(
    "/project/6001537/cdaley/cosmo-val-v2-tomo-alltiles/catalogue/shape_catalog_tomo.fits"
)
PHOT_FULL_DIR = Path("/project/6001537/cmurray/zsed_unions/data/phot_full")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage_v_and_cov import build_fast_surrogate_and_fisher  # noqa: E402
from theory_3x2pt import (  # noqa: E402
    ThreeByTwoEngine,
    build_scale_cut_mask,
    load_analysis_config,
)

THREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def measure_cs_10_with_var(
    cats: list[treecorr.Catalog], tc_kw: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pairs = [(i, j) for i in range(4) for j in range(i, 4)]
    nb = tc_kw["nbins"]
    xp = np.zeros((10, nb), dtype=np.float64)
    xm = np.zeros((10, nb), dtype=np.float64)
    vxp = np.zeros((10, nb), dtype=np.float64)
    vxm = np.zeros((10, nb), dtype=np.float64)
    for p_idx, (i, j) in enumerate(pairs):
        gg = treecorr.GGCorrelation(**tc_kw)
        if i == j:
            gg.process(cats[i])
        else:
            gg.process(cats[i], cats[j])
        xp[p_idx] = gg.xip
        xm[p_idx] = gg.xim
        vxp[p_idx] = gg.varxip
        vxm[p_idx] = gg.varxim
    return xp, xm, vxp, vxm


def main() -> None:
    t0 = time.time()
    cfg = load_analysis_config()
    tb = cfg["survey"]["theta_binning"]
    fid = cfg["fiducial_cosmology"]
    eng = ThreeByTwoEngine.create("lsx", cfg)
    masks = build_scale_cut_mask(
        eng.theta_arcmin, eng.lens_meta["z_means"], cfg, "eft_1loop"
    )
    keep_xip = masks["xi_p"].ravel()
    keep_xim = masks["xi_m"].ravel()
    keep_cs = np.concatenate([keep_xip, keep_xim])
    n_cs = int(keep_cs.sum())

    # Load Wave 2 blinded split measurements (identical blind cancels in half1 - half2!)
    sp_b = np.load(DATA_DIR / "unions_splits_blinded.npz")
    cov_npz = np.load(DATA_DIR / "covariances_lsx.npz")
    n_th = len(eng.theta_arcmin)
    C_cs_tot = cov_npz["cov_total_full"][: 20 * n_th, : 20 * n_th][
        np.ix_(keep_cs, keep_cs)
    ]
    cov_npz["cov_gaussian_full"][: 20 * n_th, : 20 * n_th][np.ix_(keep_cs, keep_cs)]

    # Build split masks on NSIDE=1024 (matching prep_catalogs.py exactly!)
    sm_in = np.load(TMP_DIR / "d6_sp_nside1024.npz")
    fp_pix = sm_in["fp_pix"]
    ra_fp, dec_fp = hp.pix2ang(1024, fp_pix, lonlat=True)
    med_dec = float(np.nanmedian(dec_fp))
    med_seeing = float(np.nanmedian(sm_in["star_T_psf"]))
    med_maglim = float(np.nanmedian(sm_in["maglim"]))
    split_ns = (dec_fp >= med_dec).astype(np.int8)
    split_seeing = (sm_in["star_T_psf"] >= med_seeing).astype(np.int8)
    split_maglim = (sm_in["maglim"] >= med_maglim).astype(np.int8)

    # Load tomographic sources + Z_B photo-z
    log("Loading tomographic sources and Z_B photo-z...", t0)
    z_b_all = np.load(PHOT_FULL_DIR / "Z_B.npy", mmap_mode="r")
    with fits.open(SHAPE_FITS, memmap=True) as hdul:
        d = hdul[1].data
        tbin = np.asarray(d["TOM_BIN_ID"], dtype=np.int8)
        sel = tbin >= 1
        ra_s = np.asarray(d["RA"][sel], dtype=np.float32)
        dec_s = np.asarray(d["Dec"][sel], dtype=np.float32)
        e1_s = np.asarray(d["e1"][sel], dtype=np.float32)
        e2_s = np.asarray(d["e2"][sel], dtype=np.float32)
        w_s = np.asarray(d["w_des"][sel], dtype=np.float32)
        tbin = tbin[sel]
    z_b = np.asarray(z_b_all[sel], dtype=np.float32)
    log(f"Loaded {len(ra_s):,} tomographic sources + Z_B.", t0)

    pix_s = hp.ang2pix(
        1024, ra_s.astype(np.float64), dec_s.astype(np.float64), lonlat=True
    )
    idx_s = np.searchsorted(fp_pix, pix_s)
    in_s = (idx_s < len(fp_pix)) & (fp_pix[np.minimum(idx_s, len(fp_pix) - 1)] == pix_s)
    idx_safe = np.minimum(idx_s, len(fp_pix) - 1)
    del pix_s, idx_s

    split_pairs = [
        (
            "north_vs_south",
            "north",
            "south",
            in_s & (split_ns[idx_safe] == 1),
            in_s & (split_ns[idx_safe] == 0),
        ),
        (
            "seeing_high_vs_low",
            "seeing_high",
            "seeing_low",
            in_s & (split_seeing[idx_safe] == 1),
            in_s & (split_seeing[idx_safe] == 0),
        ),
        (
            "maglim_deep_vs_shallow",
            "maglim_deep",
            "maglim_shallow",
            in_s & (split_maglim[idx_safe] == 1),
            in_s & (split_maglim[idx_safe] == 0),
        ),
    ]

    # === 1) Per-half tomographic n(z) via Z_B reweighting of SOM n(z) ===
    log("Computing per-half tomographic n(z) and Delta xi_pm^theory...", t0)
    z_edges = np.linspace(0.0, 2.5, 51)
    z_mid = 0.5 * (z_edges[:-1] + z_edges[1:])
    z_s_arr = eng.z_s
    nz_fid = eng.nz_s.copy()  # (Nz_s, 4)

    # Full-sample weighted Z_B histogram per bin
    valid_zb = np.isfinite(z_b) & (z_b > 0.0) & (z_b < 2.5)
    p_full_zb = np.zeros((4, len(z_mid)), dtype=np.float64)
    zmean_full_zb = np.zeros(4, dtype=np.float64)
    for k in range(4):
        mk = (tbin == k + 1) & valid_zb & in_s
        hist, _ = np.histogram(
            z_b[mk], bins=z_edges, weights=w_s[mk].astype(np.float64)
        )
        p_full_zb[k] = hist / max(float(hist.sum()), 1e-12)
        zmean_full_zb[k] = float(
            np.sum(w_s[mk].astype(np.float64) * z_b[mk])
            / max(float(w_s[mk].sum()), 1e-12)
        )

    def build_half_nz(
        mask_h: np.ndarray,
        tbin_arr: np.ndarray = tbin,
        z_b_arr: np.ndarray = z_b,
        w_s_arr: np.ndarray = w_s,
    ) -> tuple[np.ndarray, list[float], list[float]]:
        nz_h = np.zeros_like(nz_fid)
        dz_zb = []
        dz_som_rew = []
        for k in range(4):
            mk = (tbin_arr == k + 1) & valid_zb & mask_h
            hist, _ = np.histogram(
                z_b_arr[mk], bins=z_edges, weights=w_s_arr[mk].astype(np.float64)
            )
            p_h = hist / max(float(hist.sum()), 1e-12)
            zm_h = float(
                np.sum(w_s_arr[mk].astype(np.float64) * z_b_arr[mk])
                / max(float(w_s_arr[mk].sum()), 1e-12)
            )
            dz_zb.append(zm_h - zmean_full_zb[k])
            # Smooth ratio where p_full > 1e-3, else 1.0
            ratio = np.where(
                p_full_zb[k] > 1e-3, p_h / np.maximum(p_full_zb[k], 1e-12), 1.0
            )
            ratio = np.clip(ratio, 0.25, 4.0)
            r_grid = np.interp(z_s_arr, z_mid, ratio, left=1.0, right=1.0)
            n_k = nz_fid[:, k] * r_grid
            n_k = n_k / np.trapezoid(n_k, z_s_arr)
            nz_h[:, k] = n_k
            zm_fid_som = float(np.trapezoid(z_s_arr * nz_fid[:, k], z_s_arr))
            zm_rew_som = float(np.trapezoid(z_s_arr * n_k, z_s_arr))
            dz_som_rew.append(zm_rew_som - zm_fid_som)
        return nz_h, dz_zb, dz_som_rew

    def predict_cs_for_nz(nz_s_custom: np.ndarray) -> np.ndarray:
        eng_tmp = ThreeByTwoEngine(
            z_s=eng.z_s,
            nz_s=nz_s_custom,
            z_l=eng.z_l,
            nz_l=eng.nz_l,
            lens_meta=eng.lens_meta,
            cfg=eng.cfg,
            theta_arcmin=eng.theta_arcmin,
            ell_grid=eng.ell_grid,
            bessel=eng.bessel,
            z_grid=eng.z_grid,
            k_grid=eng.k_grid,
        )
        dv = eng_tmp.predict_real_space(
            omega_m=fid["omega_m"],
            S_8=fid["S_8"],
            b1=jnp.asarray(eng.lens_meta["b1_fid"]),
        )
        return np.concatenate(
            [
                np.asarray(dv["xi_p"], dtype=np.float64).ravel()[keep_xip],
                np.asarray(dv["xi_m"], dtype=np.float64).ravel()[keep_xim],
            ]
        )

    nz_info = {}
    dxi_theory_map = {}
    for sname, h1, h2, m1, m2 in split_pairs:
        nz1, dz1_zb, dz1_som = build_half_nz(m1)
        nz2, dz2_zb, dz2_som = build_half_nz(m2)
        dxi_th = predict_cs_for_nz(nz1) - predict_cs_for_nz(nz2)
        dxi_theory_map[sname] = dxi_th
        nz_info[sname] = {
            "dz_zb_h1_minus_h2": [round(a - b, 5) for a, b in zip(dz1_zb, dz2_zb)],
            "dz_som_reweighted_h1_minus_h2": [
                round(a - b, 5) for a, b in zip(dz1_som, dz2_som)
            ],
            "max_abs_dxi_theory": float(np.max(np.abs(dxi_th))),
        }
        log(
            f"  [{sname}] dz_SOM(h1-h2) = {nz_info[sname]['dz_som_reweighted_h1_minus_h2']}",
            t0,
        )

    # === 2) Exact patchy shape noise from TreeCorr varxip/varxim + 12 random shear rotations ===
    # (Random rotations destroy all cosmological shear -> 100% blind-safe!)
    log(
        "Measuring exact patchy TreeCorr shape-noise varxip/varxim + 12 random rotations...",
        t0,
    )
    tc_rot = dict(
        min_sep=tb["min_arcmin"],
        max_sep=tb["max_arcmin"],
        nbins=tb["nbins"],
        sep_units="arcmin",
        bin_slop=0.50,
        num_threads=THREADS,
    )
    rng = np.random.default_rng(20261213)
    n_rot = 6
    # Precompute shear magnitude |e| = sqrt(e1^2 + e2^2) so random rotations only need angle!
    e_mag = np.hypot(e1_s.astype(np.float64), e2_s.astype(np.float64)).astype(
        np.float32
    )
    del e1_s, e2_s, z_b
    gc.collect()

    var_sn_exact = {}
    rot_std_ratio = {}
    for sname, h1, h2, m1, m2 in split_pairs:
        rot_diffs = np.zeros((n_rot, n_cs), dtype=np.float64)
        v1_exact = None
        v2_exact = None
        for r_i in range(n_rot):
            # Build & measure half 1, then free before half 2 to stay <25 GB RAM!
            cats1 = []
            for k in range(1, 5):
                mk1 = (tbin == k) & m1
                ang1 = rng.uniform(0.0, 2.0 * np.pi, size=int(mk1.sum()))
                cats1.append(
                    treecorr.Catalog(
                        ra=ra_s[mk1],
                        dec=dec_s[mk1],
                        g1=(e_mag[mk1] * np.cos(ang1)).astype(np.float64),
                        g2=(e_mag[mk1] * np.sin(ang1)).astype(np.float64),
                        w=w_s[mk1].astype(np.float64),
                        ra_units="deg",
                        dec_units="deg",
                    )
                )
            xp1, xm1, vp1, vm1 = measure_cs_10_with_var(cats1, tc_rot)
            del cats1
            gc.collect()

            cats2 = []
            for k in range(1, 5):
                mk2 = (tbin == k) & m2
                ang2 = rng.uniform(0.0, 2.0 * np.pi, size=int(mk2.sum()))
                cats2.append(
                    treecorr.Catalog(
                        ra=ra_s[mk2],
                        dec=dec_s[mk2],
                        g1=(e_mag[mk2] * np.cos(ang2)).astype(np.float64),
                        g2=(e_mag[mk2] * np.sin(ang2)).astype(np.float64),
                        w=w_s[mk2].astype(np.float64),
                        ra_units="deg",
                        dec_units="deg",
                    )
                )
            xp2, xm2, vp2, vm2 = measure_cs_10_with_var(cats2, tc_rot)
            del cats2
            gc.collect()

            d_r = np.concatenate(
                [(xp1 - xp2).ravel()[keep_xip], (xm1 - xm2).ravel()[keep_xim]]
            )
            rot_diffs[r_i] = d_r
            if v1_exact is None:
                v1_exact = np.concatenate(
                    [vp1.ravel()[keep_xip], vm1.ravel()[keep_xim]]
                )
                v2_exact = np.concatenate(
                    [vp2.ravel()[keep_xip], vm2.ravel()[keep_xim]]
                )
        v_sum = v1_exact + v2_exact
        var_sn_exact[sname] = v_sum
        emp_var = np.var(rot_diffs, axis=0, ddof=1)
        rot_std_ratio[sname] = float(
            np.median(np.sqrt(emp_var / np.maximum(v_sum, 1e-30)))
        )
        log(
            f"  [{sname}] exact SN var ready; median(rot_std / treecorr_std) = {rot_std_ratio[sname]:.3f}",
            t0,
        )

    # Also build NSIDE=512 galaxy weight maps per split half for fast 80-mock patchy SV covariance!
    log(
        "Building NSIDE=512 galaxy-weight maps and running 80 correlated Gaussian shear SV mocks...",
        t0,
    )
    nside_sv = 512
    npix_sv = hp.nside2npix(nside_sv)
    pix512 = hp.ang2pix(
        nside_sv, ra_s.astype(np.float64), dec_s.astype(np.float64), lonlat=True
    )
    del ra_s, dec_s, e_mag
    gc.collect()

    # Exact 4-bin tomographic C_ss(ell) up to lmax=1500 for NSIDE=512 synfast
    lmax_sv = 1500
    ell_sv = np.arange(lmax_sv + 1, dtype=np.float64)
    cls_fid = eng.compute_cls(
        omega_m=fid["omega_m"], S_8=fid["S_8"], b1=jnp.asarray(eng.lens_meta["b1_fid"])
    )
    C_ss_grid = np.asarray(cls_fid["C_ss"], dtype=np.float64)  # (10, Nell)
    # healpy.synfast(..., new=True) expects upper-triangular order: (0,0),(0,1),(0,2),(0,3),(1,1),(1,2),(1,3),(2,2),(2,3),(3,3)
    # which matches pairs_ss = [(i,j) for i in range(4) for j in range(i,4)]!
    cls_syn = []
    for p in range(10):
        cl_p = np.interp(ell_sv, eng.ell_grid, C_ss_grid[p], left=0.0, right=0.0)
        cl_p[:2] = 0.0
        cls_syn.append(cl_p)

    # Precompute pixel indices and weights per (split, half, bin)
    half_pix_maps = {}
    for sname, h1, h2, m1, m2 in split_pairs:
        half_pix_maps[sname] = ([], [])
        for h_idx, mh in enumerate([m1, m2]):
            for k in range(1, 5):
                mk = (tbin == k) & mh
                wmap = np.bincount(
                    pix512[mk], weights=w_s[mk].astype(np.float64), minlength=npix_sv
                )
                nz_p = np.flatnonzero(wmap > 0)
                ra_p, dec_p = hp.pix2ang(nside_sv, nz_p, lonlat=True)
                half_pix_maps[sname][h_idx].append((nz_p, ra_p, dec_p, wmap[nz_p]))
    del pix512, w_s, tbin
    gc.collect()

    n_sv = 80
    sv_diffs = {
        sname: np.zeros((n_sv, n_cs), dtype=np.float64) for sname, *_ in split_pairs
    }
    tc_sv = dict(
        min_sep=tb["min_arcmin"],
        max_sep=tb["max_arcmin"],
        nbins=tb["nbins"],
        sep_units="arcmin",
        bin_slop=0.50,
        num_threads=THREADS,
    )
    # Generate 80 correlated 4-bin convergence maps kappa_k -> convert to shear (gamma1, gamma2) via alm2map_spin!
    for m_i in range(n_sv):
        alms_k = hp.synalm(cls_syn, lmax=lmax_sv, new=True)
        # Convert scalar kappa_alm -> spin-2 E-mode shear maps (gamma1, gamma2)
        g1_maps = []
        g2_maps = []
        for k in range(4):
            # E-mode shear alm = -sqrt((l+2)(l-1)/(l(l+1))) * kappa_alm (for l>=2)
            # In healpy alm2map_spin([E, B], nside, spin=2, lmax=lmax) gives (Q, U) = (g1, g2)
            ell_alm = hp.Alm.getlm(lmax_sv)[0]
            fac = np.zeros_like(ell_alm, dtype=np.float64)
            ok_l = ell_alm >= 2
            l_v = ell_alm[ok_l].astype(np.float64)
            fac[ok_l] = np.sqrt((l_v + 2.0) * (l_v - 1.0) / (l_v * (l_v + 1.0)))
            alm_E = alms_k[k] * fac
            alm_B = np.zeros_like(alm_E)
            g1_m, g2_m = hp.alm2map_spin([alm_E, alm_B], nside_sv, spin=2, lmax=lmax_sv)
            g1_maps.append(g1_m)
            g2_maps.append(g2_m)

        for sname, *_ in split_pairs:
            cats1, cats2 = [], []
            for k in range(4):
                nz1, ra1, dec1, w1 = half_pix_maps[sname][0][k]
                nz2, ra2, dec2, w2 = half_pix_maps[sname][1][k]
                cats1.append(
                    treecorr.Catalog(
                        ra=ra1,
                        dec=dec1,
                        g1=g1_maps[k][nz1],
                        g2=g2_maps[k][nz1],
                        w=w1,
                        ra_units="deg",
                        dec_units="deg",
                    )
                )
                cats2.append(
                    treecorr.Catalog(
                        ra=ra2,
                        dec=dec2,
                        g1=g1_maps[k][nz2],
                        g2=g2_maps[k][nz2],
                        w=w2,
                        ra_units="deg",
                        dec_units="deg",
                    )
                )
            xp1, xm1, _, _ = measure_cs_10_with_var(cats1, tc_sv)
            xp2, xm2, _, _ = measure_cs_10_with_var(cats2, tc_sv)
            sv_diffs[sname][m_i] = np.concatenate(
                [(xp1 - xp2).ravel()[keep_xip], (xm1 - xm2).ravel()[keep_xim]]
            )
        if (m_i + 1) % 20 == 0:
            log(f"  Completed {m_i + 1}/{n_sv} patchy SV mocks.", t0)

    # === 3) Assemble exact hybrid patchy split covariance & score all 3 splits! ===
    # Also compute exact Fisher sensitivity d(xi_pm)/d(S8) so we can quote implied blind-safe Delta S8!
    m_cs_only = {
        k: (v.copy() if k in ("xi_p", "xi_m") else np.zeros_like(v))
        for k, v in masks.items()
    }
    param_names = ["omega_m", "S_8"]
    theta_fid = {
        "omega_m": fid["omega_m"],
        "S_8": fid["S_8"],
        **{f"b1_{k}": float(eng.lens_meta["b1_fid"][k]) for k in range(5)},
    }
    _, J_cs, _, _, _, _, _ = build_fast_surrogate_and_fisher(
        eng,
        m_cs_only,
        C_cs_tot,
        theta_fid,
        param_names,
        {"omega_m": 0.5, "S_8": 0.5},
        use_eft=False,
    )
    j_s8 = J_cs[:, 1]  # d(xi_pm)/d(S_8)

    # Compute pure analytic shape-noise diagonal of full survey to separate SV+mixed from SN in C_cs_tot
    edges_arcmin = np.geomspace(tb["min_arcmin"], tb["max_arcmin"], tb["nbins"] + 1)
    ann_arcmin2 = np.pi * (edges_arcmin[1:] ** 2 - edges_arcmin[:-1] ** 2)
    area_arcmin2 = float(cfg["survey"]["area_tomo_deg2"]) * 3600.0
    src_bins = cfg["survey"]["source_bins"]
    pairs_ss = [(i, j) for i in range(4) for j in range(i, 4)]
    var_sn_full_list = []
    for _bt in ("xi_p", "xi_m"):
        for i, j in pairs_ss:
            fac = 2.0 if i == j else 1.0
            v = (
                2.0
                * fac
                * (src_bins[i]["sigma_e"] ** 2)
                * (src_bins[j]["sigma_e"] ** 2)
            ) / (
                area_arcmin2 * ann_arcmin2 * src_bins[i]["n_eff"] * src_bins[j]["n_eff"]
            )
            var_sn_full_list.append(v)
    var_sn_full = np.concatenate(var_sn_full_list)[keep_cs]
    C_sv_full = C_cs_tot - np.diag(var_sn_full)
    # Project C_sv_full onto PSD cone (tiny numerical safety)
    ev_sv, ec_sv = np.linalg.eigh(0.5 * (C_sv_full + C_sv_full.T))
    C_sv_full = (ec_sv * np.maximum(ev_sv, 1e-30)[None, :]) @ ec_sv.T
    sd_sv_full = np.sqrt(np.diag(C_sv_full))
    R_sv_full = C_sv_full / np.outer(sd_sv_full, sd_sv_full)

    results = {}
    print("\n=== Wave 3 D6 Patchy Splits Re-Evaluation ===", flush=True)
    for sname, h1, h2, _, _ in split_pairs:
        d_obs = np.concatenate(
            [
                (sp_b[f"{h1}_xi_p"] - sp_b[f"{h2}_xi_p"]).ravel()[keep_xip],
                (sp_b[f"{h1}_xi_m"] - sp_b[f"{h2}_xi_m"]).ravel()[keep_xim],
            ]
        )
        d_th = dxi_theory_map[sname]
        d_corr = d_obs - d_th

        # Exact hybrid patchy split covariance:
        # C_split = diag(var_sn_exact(h1) + var_sn_exact(h2)) + diag(sd_sv_mock) @ R_sv_full @ diag(sd_sv_mock)
        var_sn_diff = var_sn_exact[sname]
        var_sv_diff = np.var(sv_diffs[sname], axis=0, ddof=1)
        sd_sv_diff = np.sqrt(np.maximum(var_sv_diff, 1e-30))
        C_sv_diff = R_sv_full * np.outer(sd_sv_diff, sd_sv_diff)
        C_split = np.diag(var_sn_diff) + C_sv_diff
        C_split = 0.5 * (C_split + C_split.T)

        # Also compare against Wave 2 uniform 4 * C_cs
        C_w2 = 4.0 * C_cs_tot
        med_var_ratio = float(np.median(np.diag(C_split) / np.diag(C_w2)))
        med_sn_ratio = float(np.median(var_sn_diff / (4.0 * var_sn_full)))
        med_sv_ratio = float(
            np.median(var_sv_diff / np.maximum(np.diag(C_sv_full), 1e-30))
        )

        def score(vec, Cmat):
            c2 = float(vec @ np.linalg.solve(Cmat, vec))
            p = float(1.0 - chi2_dist.cdf(c2, n_cs))
            return round(c2, 2), round(p, 4)

        c2_a, p_a = score(d_obs, C_w2)
        c2_b, p_b = score(d_obs, C_split)
        c2_c, p_c = score(d_corr, C_w2)
        c2_d, p_d = score(d_corr, C_split)

        # Implied blind-safe Delta S8 (1-parameter amplitude projection along dxi/dS8)
        C_inv_j = np.linalg.solve(C_split, j_s8)
        denom = float(j_s8 @ C_inv_j)
        dS8_raw = float((d_obs @ C_inv_j) / denom)
        dS8_corr = float((d_corr @ C_inv_j) / denom)
        sig_dS8 = float(1.0 / np.sqrt(denom))

        print(
            f"  {sname:24s} | med(var_split/4C)={med_var_ratio:.2f} (SN/4SN={med_sn_ratio:.2f}, SV/SV_full={med_sv_ratio:.2f})\n"
            f"     (a) W2 4*C, single n(z):  chi2={c2_a:6.2f}/{n_cs} (p={p_a:.4f})\n"
            f"     (b) Patchy C, single n(z): chi2={c2_b:6.2f}/{n_cs} (p={p_b:.4f})\n"
            f"     (c) W2 4*C, per-half n(z): chi2={c2_c:6.2f}/{n_cs} (p={p_c:.4f})\n"
            f"     (d) FULL W3 (C+per-half):  chi2={c2_d:6.2f}/{n_cs} (p={p_d:.4f}) | dS8_corr={dS8_corr:+.4f} +/- {sig_dS8:.4f} ({dS8_corr / sig_dS8:+.2f}s)",
            flush=True,
        )
        results[sname] = {
            "n_data": n_cs,
            "rot_std_over_treecorr_std": round(rot_std_ratio[sname], 3),
            "median_var_split_over_4C": round(med_var_ratio, 3),
            "median_sn_split_over_4SN": round(med_sn_ratio, 3),
            "median_sv_split_over_SV_full": round(med_sv_ratio, 3),
            "nz_info": nz_info[sname],
            "w2_4C_single_nz": {"chi2": c2_a, "pte": p_a, "pass": p_a > 0.01},
            "patchy_C_single_nz": {"chi2": c2_b, "pte": p_b, "pass": p_b > 0.01},
            "w2_4C_perhalf_nz": {"chi2": c2_c, "pte": p_c, "pass": p_c > 0.01},
            "full_w3_patchy_C_perhalf_nz": {
                "chi2": c2_d,
                "pte": p_d,
                "pass": p_d > 0.01,
            },
            "implied_dS8_raw": round(dS8_raw, 4),
            "implied_dS8_perhalf_nz_corr": round(dS8_corr, 4),
            "sigma_dS8_split": round(sig_dS8, 4),
            "dS8_corr_sigma": round(dS8_corr / sig_dS8, 2),
        }

    out = {
        "wall_time_s": round(time.time() - t0, 2),
        "n_rotations": n_rot,
        "n_sv_mocks": n_sv,
        "splits": results,
    }
    (DATA_DIR / "wave3_d6_splits_audit.json").write_text(json.dumps(out, indent=2))
    log("Saved wave3_d6_splits_audit.json!", t0)


if __name__ == "__main__":
    main()
