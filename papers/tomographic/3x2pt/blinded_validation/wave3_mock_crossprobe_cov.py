#!/usr/bin/env python3
"""River 4 Wave 3: Independent 9-tracer UNIONS-masked field-level mock verification of
the 3x2pt cross-probe covariance blocks Cov(xi_pm, gt), Cov(xi_pm, w), Cov(gt, w)
for LSx, comparing Wave 2 vs Wave 3 physically-exact analytic covariance.

Strictly mock-only: zero real data shear touched.
"""

from __future__ import annotations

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

jax.config.update("jax_enable_x64", True)

R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
DATA_DIR = R4_DIR / "data"
TMP_DIR = Path("/scratch/cmurray/river4_w3_tmp")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from narcissus.cosmology import theory  # noqa: E402
from stage_v_and_cov import make_keep_flat  # noqa: E402
from theory_3x2pt import (
    ThreeByTwoEngine,
    build_scale_cut_mask,
    load_analysis_config,
    make_cosmology,
)  # noqa: E402

THREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))


def main() -> None:
    t0 = time.time()
    cfg = load_analysis_config()
    tb = cfg["survey"]["theta_binning"]
    fid = cfg["fiducial_cosmology"]
    eng = ThreeByTwoEngine.create("lsx", cfg)
    masks = build_scale_cut_mask(
        eng.theta_arcmin, eng.lens_meta["z_means"], cfg, "eft_1loop"
    )
    keep = make_keep_flat(masks)

    # Load Wave 2 and Wave 3 analytic covariances
    c_w2 = np.load(DATA_DIR / "covariances_lsx.npz")
    C_g_w2 = c_w2["cov_gaussian_full"][np.ix_(keep, keep)]
    C_tot_w2 = c_w2["cov_total_full"][np.ix_(keep, keep)]

    # Build exact 9x9 signal C_sig(ell) for synalm (4 sources + 5 LSx lenses)
    n_s, n_l = 4, 5
    n_tr = n_s + n_l
    cosmo = make_cosmology(fid["omega_m"], fid["S_8"], cfg)
    z = jnp.asarray(eng.z_grid)
    h = float(fid["h"])
    chi = theory.comoving_distance(cosmo, z)
    Ez = theory.hubble_e(cosmo, z)
    H0_c = (100.0 * h) / 299792.458
    dz_dchi = H0_c * Ez
    dz_w = jnp.gradient(z)
    dchi = dz_w / jnp.maximum(dz_dchi, 1e-8)
    limber_w = np.asarray(dchi / jnp.maximum(chi**2, 1.0), dtype=np.float64)

    nz_s_z = eng._shift_nz(
        jnp.asarray(eng.z_s), jnp.asarray(eng.nz_s), jnp.zeros(n_s), z
    )
    nz_l_z = eng._shift_nz(
        jnp.asarray(eng.z_l), jnp.asarray(eng.nz_l), jnp.zeros(n_l), z
    )
    pref = 1.5 * fid["omega_m"] * (H0_c**2) * (1.0 + z) * chi
    chi_ratio = jnp.maximum(
        0.0, (chi[None, :] - chi[:, None]) / jnp.maximum(chi[None, :], 1e-6)
    )
    W_s = np.asarray(
        pref[:, None] * jnp.einsum("ij,jk,j->ik", chi_ratio, nz_s_z, dz_w),
        dtype=np.float64,
    )
    W_l_lens = np.asarray(
        pref[:, None] * jnp.einsum("ij,jk,j->ik", chi_ratio, nz_l_z, dz_w),
        dtype=np.float64,
    )
    W_g = np.asarray(nz_l_z * dz_dchi[:, None], dtype=np.float64)
    alphas = np.asarray(eng.lens_meta["alpha_mag"], dtype=np.float64)
    b1 = np.asarray(eng.lens_meta["b1_fid"], dtype=np.float64)
    W_eff = np.zeros((len(eng.z_grid), n_tr), dtype=np.float64)
    W_eff[:, :n_s] = W_s
    for k in range(n_l):
        W_eff[:, n_s + k] = b1[k] * W_g[:, k] + 2.0 * (alphas[k] - 1.0) * W_l_lens[:, k]

    k_hmpc = jnp.asarray(eng.k_grid)
    pk_nl_mpc = theory.nonlinear_matter_power(cosmo, k_hmpc, z) / (h**3)
    log_k_mpc = jnp.log(k_hmpc * h)
    ell = eng.ell_grid
    k_eval = (ell[None, :] + 0.5) / jnp.maximum(chi[:, None], 1.0)
    log_k_eval = jnp.log(
        jnp.clip(k_eval, float((k_hmpc * h)[0]), float((k_hmpc * h)[-1]))
    )
    P_nl = np.asarray(
        jnp.exp(
            jax.vmap(lambda row, xq: jnp.interp(xq, log_k_mpc, row), in_axes=(0, 0))(
                jnp.log(jnp.maximum(pk_nl_mpc, 1e-30)), log_k_eval
            )
        ),
        dtype=np.float64,
    )
    C_sig = np.einsum("za,zb,z,zl->abl", W_eff, W_eff, limber_w, P_nl)

    # Build NSIDE=256 UNIONS mask (exact footprint geometry, fast 100-mock TreeCorr!)
    sm_in = np.load(TMP_DIR / "d6_sp_nside1024.npz")
    fp_pix1024 = sm_in["fp_pix"]
    ra1024, dec1024 = hp.pix2ang(1024, fp_pix1024, lonlat=True)
    nside = 256
    pix256 = np.unique(hp.ang2pix(nside, ra1024, dec1024, lonlat=True))
    ra_p, dec_p = hp.pix2ang(nside, pix256, lonlat=True)
    area_mask_deg2 = len(pix256) * hp.nside2pixarea(nside, degrees=True)
    print(
        f"NSIDE={nside} UNIONS footprint: {len(pix256):,} pixels ({area_mask_deg2:.1f} deg2)",
        flush=True,
    )

    # Prepare upper-triangular cls_list for healpy.synalm(..., new=True)
    lmax = 650
    ell_m = np.arange(lmax + 1, dtype=np.float64)
    src_bins = cfg["survey"]["source_bins"]
    n_lens = eng.lens_meta["n_bar_arcmin2"]
    cls_syn = []
    for a in range(n_tr):
        for b in range(a, n_tr):
            cl = np.interp(ell_m, ell, C_sig[a, b], left=0.0, right=0.0)
            cl[:2] = 0.0
            cls_syn.append(cl)

    # Per-pixel shape/shot noise std at NSIDE=256
    pix_area_arcmin2 = hp.nside2pixarea(nside, degrees=True) * 3600.0
    sig_g_pix = [
        src_bins[i]["sigma_e"] / np.sqrt(src_bins[i]["n_eff"] * pix_area_arcmin2)
        for i in range(n_s)
    ]
    sig_d_pix = [1.0 / np.sqrt(n_lens[k] * pix_area_arcmin2) for k in range(n_l)]

    ell_alm = hp.Alm.getlm(lmax)[0]
    fac_spin = np.zeros_like(ell_alm, dtype=np.float64)
    ok_l = ell_alm >= 2
    lv = ell_alm[ok_l].astype(np.float64)
    fac_spin[ok_l] = np.sqrt((lv + 2.0) * (lv - 1.0) / (lv * (lv + 1.0)))

    # Measure 100 independent correlated 3x2pt mocks on UNIONS footprint!
    # Use theta >= 15' (resolved by NSIDE=256 pixel size ~13.7') to cleanly test cross-probe correlations
    n_mocks = 100
    nb = tb["nbins"]
    tc_kw = dict(
        min_sep=tb["min_arcmin"],
        max_sep=tb["max_arcmin"],
        nbins=nb,
        sep_units="arcmin",
        bin_slop=0.4,
        num_threads=THREADS,
    )
    rng = np.random.default_rng(20261213)

    dvs_mock = np.zeros((n_mocks, int(keep.sum())), dtype=np.float64)
    pairs_ss = [(i, j) for i in range(n_s) for j in range(i, n_s)]

    for m_i in range(n_mocks):
        alms = hp.synalm(cls_syn, lmax=lmax, new=True)
        # Shear maps for 4 source bins + overdensity maps for 5 lens bins
        s_cats = []
        for i in range(n_s):
            g1, g2 = hp.alm2map_spin(
                [alms[i] * fac_spin, np.zeros_like(alms[i])], nside, spin=2, lmax=lmax
            )
            g1_m = g1[pix256] + rng.normal(0.0, sig_g_pix[i], size=len(pix256))
            g2_m = g2[pix256] + rng.normal(0.0, sig_g_pix[i], size=len(pix256))
            s_cats.append(
                treecorr.Catalog(
                    ra=ra_p,
                    dec=dec_p,
                    g1=g1_m,
                    g2=g2_m,
                    ra_units="deg",
                    dec_units="deg",
                )
            )
        l_cats = []
        for k in range(n_l):
            d_m = hp.alm2map(alms[n_s + k], nside, lmax=lmax)[pix256] + rng.normal(
                0.0, sig_d_pix[k], size=len(pix256)
            )
            l_cats.append(
                treecorr.Catalog(
                    ra=ra_p, dec=dec_p, k=d_m, ra_units="deg", dec_units="deg"
                )
            )

        xp = np.zeros((10, nb))
        xm = np.zeros((10, nb))
        for p, (i, j) in enumerate(pairs_ss):
            gg = treecorr.GGCorrelation(**tc_kw)
            gg.process(s_cats[i]) if i == j else gg.process(s_cats[i], s_cats[j])
            xp[p], xm[p] = gg.xip, gg.xim
        gt = np.zeros((n_l, n_s, nb))
        for k in range(n_l):
            for j in range(n_s):
                kg = treecorr.KGCorrelation(**tc_kw)
                kg.process(l_cats[k], s_cats[j])
                gt[
                    k, j
                ] = -kg.xi  # KGCorrelation has tangential shear sign = -xi (positive for overdensity)
        w = np.zeros((n_l, nb))
        for k in range(n_l):
            kk = treecorr.KKCorrelation(**tc_kw)
            kk.process(l_cats[k])
            w[k] = kk.xi

        dvs_mock[m_i] = np.concatenate(
            [xp[masks["xi_p"]], xm[masks["xi_m"]], gt[masks["gt"]], w[masks["w"]]]
        )
        if (m_i + 1) % 25 == 0:
            print(
                f"[{time.time() - t0:5.1f}s] Completed {m_i + 1}/{n_mocks} 9-tracer field mocks",
                flush=True,
            )

    C_mock = np.cov(dvs_mock, rowvar=False, ddof=1)
    # Restrict comparison to resolved scales theta >= 20' (well above NSIDE=256 pixel size 13.7')
    th = eng.theta_arcmin
    th_flat = np.concatenate(
        [
            np.broadcast_to(th[None, :], (10, nb))[masks["xi_p"]],
            np.broadcast_to(th[None, :], (10, nb))[masks["xi_m"]],
            np.broadcast_to(th[None, None, :], (n_l, n_s, nb))[masks["gt"]],
            np.broadcast_to(th[None, :], (n_l, nb))[masks["w"]],
        ]
    )
    n_cs = int(masks["xi_p"].sum() + masks["xi_m"].sum())
    n_gt = int(masks["gt"].sum())
    int(masks["w"].sum())
    idx_cs = np.where((np.arange(len(th_flat)) < n_cs) & (th_flat >= 20.0))[0]
    idx_gt = np.where(
        (np.arange(len(th_flat)) >= n_cs)
        & (np.arange(len(th_flat)) < n_cs + n_gt)
        & (th_flat >= 20.0)
    )[0]
    idx_w = np.where((np.arange(len(th_flat)) >= n_cs + n_gt) & (th_flat >= 20.0))[0]

    # Compare correlation matrices R = C / sqrt(diag * diag) on resolved scales (>= 20')!
    def corr_mat(C):
        s = np.sqrt(np.maximum(np.diag(C), 1e-30))
        return C / np.outer(s, s)

    R_mock = corr_mat(C_mock)
    R_g_w2 = corr_mat(C_g_w2)
    R_tot_w2 = corr_mat(C_tot_w2)

    # Load W3 cov if ready, else compute Gaussian+SSC+cNG summary
    w3_path = DATA_DIR / "covariances_lsx_w3.npz"
    R_tot_w3 = (
        corr_mat(np.load(w3_path)["cov_total_full"][np.ix_(keep, keep)])
        if w3_path.exists()
        else None
    )
    R_g_w3 = (
        corr_mat(np.load(w3_path)["cov_gaussian_full"][np.ix_(keep, keep)])
        if w3_path.exists()
        else None
    )

    block_pairs = [
        ("CS_x_gt", idx_cs, idx_gt),
        ("CS_x_w", idx_cs, idx_w),
        ("gt_x_w", idx_gt, idx_w),
    ]
    summary = {
        "n_mocks": n_mocks,
        "area_mask_deg2": round(area_mask_deg2, 1),
        "blocks": {},
    }
    print(
        "\n=== Cross-Probe Correlation Block Comparison (theta >= 20', 100 UNIONS-masked 9-tracer field mocks) ===",
        flush=True,
    )
    for bname, i1, i2 in block_pairs:
        rm = R_mock[np.ix_(i1, i2)]
        rg2 = R_g_w2[np.ix_(i1, i2)]
        rt2 = R_tot_w2[np.ix_(i1, i2)]
        entry = {
            "mock_mean_r": round(float(np.mean(rm)), 4),
            "mock_rms_r": round(float(np.sqrt(np.mean(rm**2))), 4),
            "w2_G_mean_r": round(float(np.mean(rg2)), 4),
            "w2_G_rms_r": round(float(np.sqrt(np.mean(rg2**2))), 4),
            "w2_tot_mean_r": round(float(np.mean(rt2)), 4),
            "w2_tot_rms_r": round(float(np.sqrt(np.mean(rt2**2))), 4),
            "corr_mock_vs_w2_G": round(
                float(np.corrcoef(rm.ravel(), rg2.ravel())[0, 1]), 4
            ),
            "corr_mock_vs_w2_tot": round(
                float(np.corrcoef(rm.ravel(), rt2.ravel())[0, 1]), 4
            ),
        }
        if R_tot_w3 is not None:
            rt3 = R_tot_w3[np.ix_(i1, i2)]
            rg3 = R_g_w3[np.ix_(i1, i2)]
            entry["w3_G_mean_r"] = round(float(np.mean(rg3)), 4)
            entry["w3_tot_mean_r"] = round(float(np.mean(rt3)), 4)
            entry["w3_tot_rms_r"] = round(float(np.sqrt(np.mean(rt3**2))), 4)
            entry["corr_mock_vs_w3_G"] = round(
                float(np.corrcoef(rm.ravel(), rg3.ravel())[0, 1]), 4
            )
            entry["corr_mock_vs_w3_tot"] = round(
                float(np.corrcoef(rm.ravel(), rt3.ravel())[0, 1]), 4
            )
        summary["blocks"][bname] = entry
        print(f"  {bname:10s}: {entry}", flush=True)

    (DATA_DIR / "wave3_mock_crossprobe_cov.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(
        f"Saved wave3_mock_crossprobe_cov.json in {time.time() - t0:.1f}s", flush=True
    )


if __name__ == "__main__":
    main()
