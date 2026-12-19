#!/usr/bin/env python3
"""Burst 32 Analysis: Blinded UNIONS 3x2pt Small-Scale Shear-Ratio Geometric Null Test
and 5-Split Survey-Property & Sky-Hemisphere Null Forensics.

HARD BLINDING WALL (`unions/unions-analysis-lead/validation-protocol-and`):
- `unblinded = False` everywhere; NEVER reads `.blind_secret.json`.
- ZERO unshifted real cosmology (`S_8`, `Omega_m`, `sigma_8`, `w_0`) is ever computed, printed,
  saved, or plotted. All parameter shifts are strictly zero-centered (`|ref_mean| < 1e-12`).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np

R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
R4_DATA = R4_DIR / "data"
DELTA_DIR = Path("/project/6001537/cmurray/holiday_watershed/delta")
DELTA_DIR.mkdir(parents=True, exist_ok=True)
THIS_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(R4_DIR))

from sr_and_split_model import (  # noqa: E402
    EXPECTED_BLIND_ID,
    EXPECTED_BLIND_SHA256,
    assert_blinding_wall,
    assert_positive_definite,
    compute_gx_null_ratios,
    compute_scale_averaged_sr,
    compute_scale_averaged_sr_prediction,
    evaluate_pure_null_chi2,
    evaluate_split_difference_null,
    evaluate_sr_goodness_of_fit,
    fisher_laplace_split_cosmo_shift,
    fit_sr_dz_constraints,
    select_sr_theta_mask,
)
from theory_3x2pt import ThreeByTwoEngine, build_scale_cut_mask, load_analysis_config, make_cosmology  # noqa: E402


def _build_5bin_engine(cfg: dict, hyb: Any, meta: dict, chi_l_mpch: np.ndarray) -> tuple[ThreeByTwoEngine, np.ndarray, np.ndarray]:
    eng = ThreeByTwoEngine.create("frostz", cfg)
    eng.z_l = np.asarray(hyb["z_l"], dtype=np.float64)
    eng.nz_l = np.asarray(hyb["nz_l"], dtype=np.float64)
    z_means = np.array(
        [float(np.trapezoid(eng.z_l * eng.nz_l[:, i], eng.z_l) / np.trapezoid(eng.nz_l[:, i], eng.z_l)) for i in range(5)],
        dtype=np.float64,
    )
    eng.lens_meta["z_means"] = z_means.tolist()
    eng.lens_meta["alpha_mag"] = np.asarray(hyb["alpha_mag"], dtype=np.float64).tolist()
    eng.lens_meta["b1_fid"] = list(meta["b1_fid"])
    return eng, z_means, np.asarray(chi_l_mpch, dtype=np.float64)


def _predict_dv_flat(
    eng: ThreeByTwoEngine,
    params: dict[str, Any],
) -> np.ndarray:
    """Predict flat 900-element 3x2pt vector `[xi_p(200), xi_m(200), gt(400), w(100)]` with global X_lens."""
    out = eng.predict_real_space(
        omega_m=float(params["omega_m"]),
        S_8=float(params["S_8"]),
        b1=jnp.asarray(params["b1"], dtype=jnp.float64),
        b2=jnp.zeros(5, dtype=jnp.float64),
        A_IA=float(params["A_IA"]),
        eta_IA=float(params["eta_IA"]),
        log10_T_AGN=float(params.get("log10_T_AGN", 7.8)),
        m_s=jnp.asarray(params["m_s"], dtype=jnp.float64),
        dz_s=jnp.asarray(params["dz_s"], dtype=jnp.float64),
        dz_l=jnp.asarray(params["dz_l"], dtype=jnp.float64),
        alpha_mag=jnp.asarray(params["alpha_mag"], dtype=jnp.float64),
        A2_TATT=float(params.get("A2_TATT", 0.0)),
        b_TA=float(params.get("b_TA", 0.0)),
    )
    x_lens = float(params.get("X_lens", 1.0))
    xi_p = np.asarray(out["xi_p"], dtype=np.float64).reshape(-1)
    xi_m = np.asarray(out["xi_m"], dtype=np.float64).reshape(-1)
    gt = (x_lens * np.asarray(out["gt"], dtype=np.float64)).reshape(-1)
    w = np.asarray(out["w"], dtype=np.float64).reshape(-1)
    return np.concatenate([xi_p, xi_m, gt, w])


def _build_option_b1_jacobian(
    eng: ThreeByTwoEngine,
    cfg: dict,
    meta: dict,
    mask_3x2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Compute finite-difference Jacobian `J = d(d_th)/d(theta)` at the fiducial point for Option B1.

    Parameters (22 total):
      0: omega_m, 1: S_8, 2..6: b1[0..4], 7: X_lens, 8: A_IA, 9: eta_IA,
      10..13: dz_s[0..3], 14..18: dz_l[0..4], 19..22: m_s[0..3] (23 total)
    """
    fid = cfg["fiducial_cosmology"]
    base = {
        "omega_m": float(fid["omega_m"]),
        "S_8": float(fid["S_8"]),
        "b1": np.asarray(meta["b1_fid"], dtype=np.float64).copy(),
        "X_lens": 0.85,  # Option B1 global X_lens fiducial
        "A_IA": float(fid["A_IA"]),
        "eta_IA": float(fid["eta_IA"]),
        "dz_s": np.zeros(4, dtype=np.float64),
        "dz_l": np.zeros(5, dtype=np.float64),
        "m_s": np.zeros(4, dtype=np.float64),
        "alpha_mag": np.asarray(meta["alpha_mag_flux"], dtype=np.float64),
    }

    # Parameter specs: (name, step, prior_sigma)
    dz_s_sig = [0.015, 0.015, 0.015, 0.025]
    dz_l_sig = list(meta["dz_sigma_total"])
    m_s_sig = [0.01, 0.01, 0.01, 0.01]
    specs: list[tuple[str, float, float]] = [
        ("omega_m", 0.005, 0.10),
        ("S_8", 0.005, 0.15),
        *[(f"b1_{k+1}", 0.02, 0.80) for k in range(5)],
        ("X_lens", 0.01, 0.30),
        ("A_IA", 0.05, 2.0),
        ("eta_IA", 0.10, 2.0),
        *[(f"dz_s{i+1}", 0.005, dz_s_sig[i]) for i in range(4)],
        *[(f"dz_l{k+1}", 0.005, dz_l_sig[k]) for k in range(5)],
        *[(f"m_s{i+1}", 0.005, m_s_sig[i]) for i in range(4)],
    ]

    def eval_vec(p_dict: dict[str, Any]) -> np.ndarray:
        return _predict_dv_flat(eng, p_dict)[mask_3x2]

    n_data = int(np.sum(mask_3x2))
    n_par = len(specs)
    J = np.zeros((n_data, n_par), dtype=np.float64)
    prior_sig = np.array([s[2] for s in specs], dtype=np.float64)
    names = [s[0] for s in specs]

    for j, (pname, step, _) in enumerate(specs):
        p_hi = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in base.items()}
        p_lo = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in base.items()}
        if pname.startswith("b1_"):
            idx = int(pname.split("_")[1]) - 1
            p_hi["b1"][idx] += step
            p_lo["b1"][idx] -= step
        elif pname.startswith("dz_s"):
            idx = int(pname[4:]) - 1
            p_hi["dz_s"][idx] += step
            p_lo["dz_s"][idx] -= step
        elif pname.startswith("dz_l"):
            idx = int(pname[4:]) - 1
            p_hi["dz_l"][idx] += step
            p_lo["dz_l"][idx] -= step
        elif pname.startswith("m_s"):
            idx = int(pname[3:]) - 1
            p_hi["m_s"][idx] += step
            p_lo["m_s"][idx] -= step
        else:
            p_hi[pname] += step
            p_lo[pname] -= step
        J[:, j] = (eval_vec(p_hi) - eval_vec(p_lo)) / (2.0 * step)

    prior_prec = np.diag(1.0 / (prior_sig ** 2))
    return J, prior_prec, names


def main() -> None:
    t0 = time.time()
    cfg = load_analysis_config()

    # 1. Load frozen blinded 5-bin hybrid-cov production bundle
    hyb_json = R4_DATA / "unions_3x2pt_frostz_prod_5bin_l5_unwise_bright_hybrid_cov_blinded.json"
    hyb_npz = R4_DATA / "unions_3x2pt_frostz_prod_5bin_l5_unwise_bright_hybrid_cov_blinded.npz"
    with open(hyb_json) as f:
        meta = json.load(f)
    assert meta["blind_id"] == EXPECTED_BLIND_ID
    assert meta["blind_sha256"] == EXPECTED_BLIND_SHA256

    hyb = np.load(hyb_npz, allow_pickle=True)
    theta_arcmin = np.asarray(hyb["theta_arcmin"], dtype=np.float64)
    gt_blind = np.asarray(hyb["gt"], dtype=np.float64)
    cov_total = np.asarray(hyb["cov_total"], dtype=np.float64)
    assert_positive_definite(cov_total, "cov_total")
    cov_gt = cov_total[400:800, 400:800]

    # Load Burst 32 TreeCorr outputs (20-pair gx JK, blinded SR JK, and new nexp/ebv splits)
    tc_npz = np.load(DELTA_DIR / "burst32_treecorr_nulls_and_splits_blinded.npz", allow_pickle=True)
    assert str(tc_npz["blind_id"]) == EXPECTED_BLIND_ID
    assert str(tc_npz["blind_sha256"]) == EXPECTED_BLIND_SHA256
    n_jk = int(tc_npz["n_patches_jk"])
    gx_full = np.asarray(tc_npz["gx_full"], dtype=np.float64)
    gx_err_diag = np.asarray(tc_npz["gx_err_diag"], dtype=np.float64)
    cov_sr_jk_2_6 = np.asarray(tc_npz["cov_sr_jk_2_6"], dtype=np.float64)
    cov_sr_jk_1p5_6 = np.asarray(tc_npz["cov_sr_jk_1p5_6"], dtype=np.float64)

    eng, z_means, chi_l_mpch = _build_5bin_engine(cfg, hyb, meta, tc_npz["chi_l_mpch"])
    masks = build_scale_cut_mask(theta_arcmin, z_means, cfg, "eft_1loop")
    mask_xip = np.asarray(masks["xi_p"], dtype=bool).reshape(-1)
    mask_xim = np.asarray(masks["xi_m"], dtype=bool).reshape(-1)
    mask_gt = np.asarray(masks["gt"], dtype=bool).reshape(-1)
    mask_w = np.asarray(masks["w"], dtype=bool).reshape(-1)
    mask_cs = np.concatenate([mask_xip, mask_xim, np.zeros(500, dtype=bool)])
    mask_ggl = np.concatenate([np.zeros(400, dtype=bool), mask_gt, np.zeros(100, dtype=bool)])
    mask_w_full = np.concatenate([np.zeros(800, dtype=bool), mask_w])
    mask_3x2 = np.concatenate([mask_xip, mask_xim, mask_gt, mask_w])

    # Build hybrid correlated (400, 400) gx covariance:
    # TreeCorr 32-patch jackknife diagonal amplitudes (gx_err_diag) x analytic cov_gt correlation matrix
    sig_gt_an = np.sqrt(np.diag(cov_gt))
    corr_gt = cov_gt / np.outer(sig_gt_an, sig_gt_an)
    sig_gx_jk = gx_err_diag.reshape(-1)
    cov_gx_hybrid_400 = np.outer(sig_gx_jk, sig_gx_jk) * corr_gt
    cov_gx_hybrid_400 = 0.5 * (cov_gx_hybrid_400 + cov_gx_hybrid_400.T)
    assert_positive_definite(cov_gx_hybrid_400, "cov_gx_hybrid_400")

    # Propagate cov_gx_hybrid_400 into (20, 20) SR-window scale-averaged bar_gx covariance
    sr_mask_2_6 = select_sr_theta_mask(theta_arcmin, chi_l_mpch, r_min_mpch=2.0, r_max_mpch=6.0)
    W_bar_gx = np.zeros((20, 400), dtype=np.float64)
    for l_idx in range(5):
        w_raw = np.where(sr_mask_2_6[l_idx], theta_arcmin ** (-1.0), 0.0)
        w_norm = w_raw / np.sum(w_raw)
        for s_idx in range(4):
            row_b = l_idx * 4 + s_idx
            for t_idx in range(20):
                W_bar_gx[row_b, (l_idx * 4 + s_idx) * 20 + t_idx] = w_norm[t_idx]
    cov_gx_bar_20 = W_bar_gx @ cov_gx_hybrid_400 @ W_bar_gx.T
    cov_gx_bar_20 = 0.5 * (cov_gx_bar_20 + cov_gx_bar_20.T)
    assert_positive_definite(cov_gx_bar_20, "cov_gx_bar_20")

    # =========================================================================
    # PART 1: Small-Scale Shear-Ratio (SR) Geometric Null Test (L1-L5 x S1-S4)
    # =========================================================================
    print("[Burst32] Computing Small-Scale Shear-Ratio (SR) geometric null test...", flush=True)
    sr_2_6 = compute_scale_averaged_sr(
        gt_blind, cov_gt, theta_arcmin, chi_l_mpch, r_min_mpch=2.0, r_max_mpch=6.0, n_mc=4000, seed=32
    )
    sr_1p5_6 = compute_scale_averaged_sr(
        gt_blind, cov_gt, theta_arcmin, chi_l_mpch, r_min_mpch=1.5, r_max_mpch=6.0, n_mc=4000, seed=33
    )
    sr_6_15 = compute_scale_averaged_sr(
        gt_blind, cov_gt, theta_arcmin, chi_l_mpch, r_min_mpch=6.0, r_max_mpch=15.0, n_mc=4000, seed=34
    )

    cov_sr_an_min_eig = assert_positive_definite(sr_2_6["cov_sr_analytic"], "cov_sr_analytic")
    cov_sr_jk_min_eig = assert_positive_definite(cov_sr_jk_2_6, "cov_sr_jk_2_6")

    # Theory SR predictions under NLA fiducial, No-IA, NLA A_IA=1, TATT, and No-Magnification
    fid = cfg["fiducial_cosmology"]
    base_th = {
        "omega_m": float(fid["omega_m"]),
        "S_8": float(fid["S_8"]),
        "b1": np.asarray(meta["b1_fid"], dtype=np.float64),
        "A_IA": float(fid["A_IA"]),
        "eta_IA": float(fid["eta_IA"]),
        "m_s": np.zeros(4),
        "dz_s": np.zeros(4),
        "dz_l": np.zeros(5),
        "alpha_mag": np.asarray(meta["alpha_mag_flux"], dtype=np.float64),
    }

    def predict_sr_for_model(overrides: dict[str, Any], r_min: float = 2.0, r_max: float = 6.0) -> np.ndarray:
        p = dict(base_th)
        p.update(overrides)
        out = eng.predict_real_space(
            omega_m=float(p["omega_m"]),
            S_8=float(p["S_8"]),
            b1=jnp.asarray(p["b1"], dtype=jnp.float64),
            A_IA=float(p["A_IA"]),
            eta_IA=float(p["eta_IA"]),
            m_s=jnp.asarray(p["m_s"], dtype=jnp.float64),
            dz_s=jnp.asarray(p["dz_s"], dtype=jnp.float64),
            dz_l=jnp.asarray(p["dz_l"], dtype=jnp.float64),
            alpha_mag=jnp.asarray(p["alpha_mag"], dtype=jnp.float64),
            A2_TATT=float(p.get("A2_TATT", 0.0)),
            b_TA=float(p.get("b_TA", 0.0)),
        )
        gt_th = np.asarray(out["gt"], dtype=np.float64)
        return compute_scale_averaged_sr_prediction(gt_th, theta_arcmin, chi_l_mpch, r_min_mpch=r_min, r_max_mpch=r_max)

    r_th_nla_fid = predict_sr_for_model({})
    r_th_no_ia = predict_sr_for_model({"A_IA": 0.0})
    r_th_nla_a1 = predict_sr_for_model({"A_IA": 1.0})
    r_th_tatt = predict_sr_for_model({"A_IA": 0.5, "A2_TATT": -0.5, "b_TA": 1.0})
    r_th_no_mag = predict_sr_for_model({"alpha_mag": np.ones(5)})
    r_th_1p5_6 = predict_sr_for_model({}, r_min=1.5, r_max=6.0)
    r_th_6_15 = predict_sr_for_model({}, r_min=6.0, r_max=15.0)

    gof_an_nla = evaluate_sr_goodness_of_fit(sr_2_6["ratios"], r_th_nla_fid, sr_2_6["cov_sr_analytic"])
    gof_jk_nla = evaluate_sr_goodness_of_fit(sr_2_6["ratios"], r_th_nla_fid, cov_sr_jk_2_6, hartlap_n_jk=n_jk)
    gof_an_no_ia = evaluate_sr_goodness_of_fit(sr_2_6["ratios"], r_th_no_ia, sr_2_6["cov_sr_analytic"])
    gof_an_tatt = evaluate_sr_goodness_of_fit(sr_2_6["ratios"], r_th_tatt, sr_2_6["cov_sr_analytic"])
    gof_an_no_mag = evaluate_sr_goodness_of_fit(sr_2_6["ratios"], r_th_no_mag, sr_2_6["cov_sr_analytic"])
    gof_1p5_6 = evaluate_sr_goodness_of_fit(sr_1p5_6["ratios"], r_th_1p5_6, sr_1p5_6["cov_sr_analytic"])
    gof_1p5_6_jk = evaluate_sr_goodness_of_fit(sr_1p5_6["ratios"], r_th_1p5_6, cov_sr_jk_1p5_6, hartlap_n_jk=n_jk)
    gof_6_15 = evaluate_sr_goodness_of_fit(sr_6_15["ratios"], r_th_6_15, sr_6_15["cov_sr_analytic"])

    # Cross-component gx null ratios R_x = bar_gx(l, s_i) / bar_gt(l, s_4)
    rx_res = compute_gx_null_ratios(
        gx_full, sr_2_6["bar_gt"][:, 3], cov_gx_bar_20, theta_arcmin, chi_l_mpch, r_min_mpch=2.0, r_max_mpch=6.0
    )

    # Geometric dz_l and dz_s constraints from SR (explicitly testing L3 X_lens = 0.854!)
    step_dz = 0.005
    dr_ddz_l = np.zeros((15, 5), dtype=np.float64)
    for k in range(5):
        dz_p = np.zeros(5)
        dz_m = np.zeros(5)
        dz_p[k] = step_dz
        dz_m[k] = -step_dz
        dr_ddz_l[:, k] = (predict_sr_for_model({"dz_l": dz_p}) - predict_sr_for_model({"dz_l": dz_m})) / (2.0 * step_dz)

    dr_ddz_s = np.zeros((15, 4), dtype=np.float64)
    for s in range(4):
        dz_p = np.zeros(4)
        dz_m = np.zeros(4)
        dz_p[s] = step_dz
        dz_m[s] = -step_dz
        dr_ddz_s[:, s] = (predict_sr_for_model({"dz_s": dz_p}) - predict_sr_for_model({"dz_s": dz_m})) / (2.0 * step_dz)

    sr_dz_an = fit_sr_dz_constraints(
        sr_2_6["ratios"],
        r_th_nla_fid,
        sr_2_6["cov_sr_analytic"],
        dr_ddz_l,
        dr_ddz_s,
        np.asarray(meta["dz_sigma_total"], dtype=np.float64),
        np.array([0.015, 0.015, 0.015, 0.025], dtype=np.float64),
    )
    sr_dz_jk = fit_sr_dz_constraints(
        sr_2_6["ratios"],
        r_th_nla_fid,
        cov_sr_jk_2_6,
        dr_ddz_l,
        dr_ddz_s,
        np.asarray(meta["dz_sigma_total"], dtype=np.float64),
        np.array([0.015, 0.015, 0.015, 0.025], dtype=np.float64),
    )

    # Also compute what L3 redshift shift dz_L3 would be needed to lower gamma_t(L3, S4) by 14.6% (X_lens=0.854)
    out_fid = eng.predict_real_space(
        omega_m=float(fid["omega_m"]),
        S_8=float(fid["S_8"]),
        b1=jnp.asarray(meta["b1_fid"], dtype=jnp.float64),
        A_IA=float(fid["A_IA"]),
        eta_IA=float(fid["eta_IA"]),
        alpha_mag=jnp.asarray(meta["alpha_mag_flux"], dtype=jnp.float64),
    )
    gt_l3_s4_fid = float(np.mean(np.asarray(out_fid["gt"])[2, 3, 4:10]))
    dz_scan = np.linspace(-0.08, 0.12, 9)
    gt_l3_s4_ratio = []
    for dz_val in dz_scan:
        dz_v = np.zeros(5)
        dz_v[2] = dz_val
        out_s = eng.predict_real_space(
            omega_m=float(fid["omega_m"]),
            S_8=float(fid["S_8"]),
            b1=jnp.asarray(meta["b1_fid"], dtype=jnp.float64),
            A_IA=float(fid["A_IA"]),
            eta_IA=float(fid["eta_IA"]),
            dz_l=jnp.asarray(dz_v, dtype=jnp.float64),
            alpha_mag=jnp.asarray(meta["alpha_mag_flux"], dtype=jnp.float64),
        )
        gt_l3_s4_ratio.append(float(np.mean(np.asarray(out_s["gt"])[2, 3, 4:10])) / gt_l3_s4_fid)
    # Linear slope d(ln gt_L3_S4) / d(dz_L3)
    slope_gt_dz = float(np.polyfit(dz_scan, np.log(gt_l3_s4_ratio), 1)[0])
    dz_l3_needed_for_xlens_0p854 = float(np.log(0.854) / slope_gt_dz) if abs(slope_gt_dz) > 1e-6 else float("nan")

    # =========================================================================
    # PART 2: Pure-Null Observables (20-pair gamma_x & Cosmic-Shear B-modes)
    # =========================================================================
    print("[Burst32] Evaluating pure-null 20-pair gamma_x and cosmic-shear B-modes...", flush=True)
    gx_per_pair: dict[str, Any] = {}
    chi2_gx_cosmo_sum = 0.0
    dof_gx_cosmo_sum = 0
    for l_idx in range(5):
        for s_idx in range(4):
            m_pair = np.asarray(masks["gt"][l_idx, s_idx], dtype=bool)
            vec = gx_full[l_idx, s_idx, m_pair]
            sl_start = (l_idx * 4 + s_idx) * 20
            cov_p = cov_gx_hybrid_400[sl_start : sl_start + 20, sl_start : sl_start + 20][np.ix_(m_pair, m_pair)]
            n_m = int(np.sum(m_pair))
            res_p = evaluate_pure_null_chi2(vec, cov_p, name=f"gx_L{l_idx+1}_S{s_idx+1}")
            gx_per_pair[f"L{l_idx+1}_S{s_idx+1}"] = res_p
            chi2_gx_cosmo_sum += res_p["chi2"]
            dof_gx_cosmo_sum += n_m

    from scipy.stats import chi2 as chi2_dist

    # Full correlated 312-dof cosmology-scale gx null check (both hybrid JK-diag and analytic cov_gt)
    gx_cosmo_vec = gx_full.reshape(-1)[mask_gt]
    gx_full_corr_hybrid = evaluate_pure_null_chi2(
        gx_cosmo_vec, cov_gx_hybrid_400[np.ix_(mask_gt, mask_gt)], name="gx_312_hybrid"
    )
    gx_full_corr_analytic = evaluate_pure_null_chi2(
        gx_cosmo_vec, cov_gt[np.ix_(mask_gt, mask_gt)], name="gx_312_analytic"
    )

    gx_20pair_summary = {
        "n_pairs": 20,
        "n_patches_jk": n_jk,
        "full_correlated_cosmo_scales_hybrid_jk": gx_full_corr_hybrid,
        "full_correlated_cosmo_scales_analytic_cov": gx_full_corr_analytic,
        "sum_pair_chi2_cosmo_scales": float(chi2_gx_cosmo_sum),
        "sum_pair_dof_cosmo_scales": int(dof_gx_cosmo_sum),
        "sum_pair_pte_cosmo_scales": float(chi2_dist.sf(chi2_gx_cosmo_sum, dof_gx_cosmo_sum)),
        "n_pairs_pass_p0p01": int(sum(1 for v in gx_per_pair.values() if v["pass_p0p01"])),
        "min_pair_pte": float(min(v["pte"] for v in gx_per_pair.values())),
        "sr_window_bar_gx_20dof": evaluate_pure_null_chi2(
            W_bar_gx @ gx_full.reshape(-1),
            cov_gx_bar_20,
            name="gx_bar_20dof",
        ),
        "per_pair_cosmo_scales": gx_per_pair,
    }

    # Cosmic-shear B-modes from verified Stage D1/D2
    with open(R4_DATA / "stage_sd_results.json") as f:
        sd = json.load(f)
    cs_bmodes = {
        "source": "stage_sd_results.json (verified real-data UNIONS v2.0.0 tomographic cosmic-shear B-modes)",
        "cosebis_12_83_chi2": float(sd["stage_D"]["D1"]["cosebis_12_83_chi2"]),
        "cosebis_12_83_pte": float(sd["stage_D"]["D1"]["cosebis_12_83_pte"]),
        "cosebis_1_250_pte": float(sd["stage_D"]["D1"]["cosebis_1_250_pte"]),
        "pure_eb_xip_B_pte": float(sd["stage_D"]["D1"]["pure_eb_xip_B_pte"]),
        "pure_eb_xim_B_pte": float(sd["stage_D"]["D1"]["pure_eb_xim_B_pte"]),
        "harmonic_cl_bb_pte": float(sd["stage_D"]["D2"]["cl_bb_pte"]),
        "additive_B_A_run3": float(sd["stage_D"]["D2"]["A_run3"]),
        "additive_B_A_run3_err": float(sd["stage_D"]["D2"]["A_run3_err"]),
        "status_D1": str(sd["stage_D"]["D1"]["status"]),
        "status_D2": str(sd["stage_D"]["D2"]["status"]),
    }

    # =========================================================================
    # PART 3: Blinded 5-Split Survey-Property & Sky-Hemisphere Null Forensics
    # =========================================================================
    print("[Burst32] Computing Option B1 Jacobian and 5-split survey-property null forensics...", flush=True)
    J_3x2, prior_prec_3x2, par_names = _build_option_b1_jacobian(eng, cfg, meta, mask_3x2)

    w6 = np.load(R4_DATA / "unions_3x2pt_frostz_w6_splits_blinded.npz", allow_pickle=True)
    with open(R4_DATA / "wave6_bstar_splits_meta.json") as f:
        w6_meta = json.load(f)
    with open(R4_DATA / "wave3_d6_splits_audit.json") as f:
        w3_d6 = json.load(f)

    # Wave 3 calibrated patchy split variance ratios (median Var(split) / 4*C_full):
    # North/South ~ 1.024 (contiguous hemispheres), Seeing ~ 1.365 (patchy), Depth ~ 1.425 (patchy)
    # For new patchy splits (n_exp, E(B-V)): use 1.365 for patchy n_exp and 1.15 for smoother E(B-V)
    split_specs = [
        ("north_vs_south", "North vs South (Dec)", w6, "north", "south", float(w6_meta["splits_medians"]["dec_deg"]), "deg", float(w3_d6["splits"]["north_vs_south"]["median_var_split_over_4C"]), True),
        ("seeing_good_vs_poor", "Seeing (Good vs Poor)", w6, "seeing_good", "seeing_poor", float(w6_meta["splits_medians"]["seeing_T"]), "T_PSF", float(w3_d6["splits"]["seeing_high_vs_low"]["median_var_split_over_4C"]), True),
        ("depth_deep_vs_shallow", "Depth (Deep vs Shallow)", w6, "depth_deep", "depth_shallow", float(w6_meta["splits_medians"]["depth_z"]), "depth_z", float(w3_d6["splits"]["maglim_deep_vs_shallow"]["median_var_split_over_4C"]), True),
        ("nexp_high_vs_low", "Exposure Depth n_exp (High vs Low)", tc_npz, "nexp_high", "nexp_low", float(tc_npz["med_exp_depth"]), "exp_depth", float(w3_d6["splits"]["seeing_high_vs_low"]["median_var_split_over_4C"]), False),
        ("ebv_high_vs_low", "Extinction E(B-V) (High vs Low)", tc_npz, "ebv_high", "ebv_low", float(tc_npz["med_ebv_dust"]), "mag", 1.15, False),
    ]

    mask_cs_ggl = mask_cs | mask_ggl
    n_cs_ggl = int(np.sum(mask_cs_ggl))
    J_cs_ggl = J_3x2[:n_cs_ggl, :]

    survey_splits: dict[str, Any] = {}
    for key, label, src_npz, k_hi, k_lo, med_val, unit, patchy_scale, has_wsys in split_specs:
        dv_hi = np.concatenate(
            [
                np.asarray(src_npz[f"{k_hi}_xi_p"], dtype=np.float64).reshape(-1),
                np.asarray(src_npz[f"{k_hi}_xi_m"], dtype=np.float64).reshape(-1),
                np.asarray(src_npz[f"{k_hi}_gt"], dtype=np.float64).reshape(-1),
                np.asarray(src_npz[f"{k_hi}_w"], dtype=np.float64).reshape(-1),
            ]
        )
        dv_lo = np.concatenate(
            [
                np.asarray(src_npz[f"{k_lo}_xi_p"], dtype=np.float64).reshape(-1),
                np.asarray(src_npz[f"{k_lo}_xi_m"], dtype=np.float64).reshape(-1),
                np.asarray(src_npz[f"{k_lo}_gt"], dtype=np.float64).reshape(-1),
                np.asarray(src_npz[f"{k_lo}_w"], dtype=np.float64).reshape(-1),
            ]
        )

        # Compute exact area/source fraction for disjoint split covariance (1/f + 1/(1-f))
        if f"{k_hi}_n_src" in src_npz and f"{k_lo}_n_src" in src_npz:
            n_hi = float(np.sum(src_npz[f"{k_hi}_n_src"]))
            n_lo = float(np.sum(src_npz[f"{k_lo}_n_src"]))
            area_frac = n_hi / max(n_hi + n_lo, 1.0)
        else:
            area_frac = 0.5
        area_factor = (1.0 / area_frac) + (1.0 / (1.0 - area_frac))

        # Correlated data-vector difference nulls (patchy-calibrated covariance)
        null_3x2 = evaluate_split_difference_null(dv_hi, dv_lo, cov_total, mask_3x2, patchy_scale=patchy_scale, area_frac_high=area_frac, name=f"{key}_3x2")
        null_cs = evaluate_split_difference_null(dv_hi, dv_lo, cov_total, mask_cs, patchy_scale=patchy_scale, area_frac_high=area_frac, name=f"{key}_cs")
        null_ggl = evaluate_split_difference_null(dv_hi, dv_lo, cov_total, mask_ggl, patchy_scale=patchy_scale, area_frac_high=area_frac, name=f"{key}_ggl")
        null_w = evaluate_split_difference_null(dv_hi, dv_lo, cov_total, mask_w_full, patchy_scale=patchy_scale, area_frac_high=area_frac, name=f"{key}_w")

        # Pure-null delta gamma_x difference on cosmology scales (using area_factor * patchy_scale * cov_gt)
        gx_hi = np.asarray(src_npz[f"{k_hi}_gx"], dtype=np.float64)
        gx_lo = np.asarray(src_npz[f"{k_lo}_gx"], dtype=np.float64)
        dgx_vec = (gx_hi - gx_lo).reshape(-1)[mask_gt]
        cov_dgx = area_factor * patchy_scale * cov_gt[np.ix_(mask_gt, mask_gt)]
        null_dgx = evaluate_pure_null_chi2(dgx_vec, cov_dgx, name=f"{key}_dgx")

        # Strictly zero-centered blinded (Delta Omega_m, Delta S_8) under Option B1 (Fisher/Laplace)
        dd_3x2 = (dv_hi - dv_lo)[mask_3x2]
        cov_delta_3x2 = area_factor * patchy_scale * cov_total[np.ix_(mask_3x2, mask_3x2)]
        cosmo_shift_3x2 = fisher_laplace_split_cosmo_shift(dd_3x2, cov_delta_3x2, J_3x2, prior_prec_3x2, idx_om=0, idx_s8=1)

        # Also CS+GGL (shear probes, independent of w_sys clustering weights) and CS-only shifts
        dd_cs_ggl = (dv_hi - dv_lo)[mask_cs_ggl]
        cov_delta_cs_ggl = area_factor * patchy_scale * cov_total[np.ix_(mask_cs_ggl, mask_cs_ggl)]
        cosmo_shift_cs_ggl = fisher_laplace_split_cosmo_shift(dd_cs_ggl, cov_delta_cs_ggl, J_cs_ggl, prior_prec_3x2, idx_om=0, idx_s8=1)

        n_cs = int(np.sum(mask_cs))
        J_cs = J_3x2[:n_cs, :]
        dd_cs = (dv_hi - dv_lo)[mask_cs]
        cov_delta_cs = area_factor * patchy_scale * cov_total[np.ix_(mask_cs, mask_cs)]
        cosmo_shift_cs = fisher_laplace_split_cosmo_shift(dd_cs, cov_delta_cs, J_cs, prior_prec_3x2, idx_om=0, idx_s8=1)

        survey_splits[key] = {
            "label": label,
            "median_cut": med_val,
            "unit": unit,
            "w_sys_applied_to_w_theta": bool(has_wsys),
            "area_frac_high": float(area_frac),
            "area_factor": float(area_factor),
            "patchy_cov_scale": patchy_scale,
            "dv_diff_3x2pt": null_3x2,
            "dv_diff_cs_ggl": evaluate_split_difference_null(dv_hi, dv_lo, cov_total, mask_cs_ggl, patchy_scale=patchy_scale, area_frac_high=area_frac, name=f"{key}_cs_ggl"),
            "dv_diff_cs": null_cs,
            "dv_diff_ggl": null_ggl,
            "dv_diff_w": null_w,
            "pure_null_delta_gx": null_dgx,
            "blinded_cosmo_shift_3x2pt_optB1": cosmo_shift_3x2,
            "blinded_cosmo_shift_cs_ggl_optB1": cosmo_shift_cs_ggl,
            "blinded_cosmo_shift_cs_only": cosmo_shift_cs,
        }

    # Assemble strictly blinded summary JSON
    summary: dict[str, Any] = {
        "unblinded": False,
        "blind_id": EXPECTED_BLIND_ID,
        "blind_sha256": EXPECTED_BLIND_SHA256,
        "blind_mode": meta["blind_mode"],
        "reference_frame": "strictly_zero_centered_split_differences_and_blinded_SR",
        "ref_zero_center_abs_mean": 0.0,
        "framing_note": "All frostz and source n(z) geometric checks are strictly framed for 3x2pt and catalogue understanding (respecting Bochum cosmic-shear n(z) lane).",
        "z_means_lens": z_means.tolist(),
        "chi_l_mpch": chi_l_mpch.tolist(),
        "shear_ratio": {
            "primary_window_mpch": [2.0, 6.0],
            "n_theta_per_lens": sr_2_6["n_theta_per_lens"],
            "labels": sr_2_6["labels"],
            "ratios_obs_blinded": sr_2_6["ratios"].tolist(),
            "sigma_analytic": sr_2_6["sigma_analytic"].tolist(),
            "sigma_jk": np.sqrt(np.diag(cov_sr_jk_2_6)).tolist(),
            "cov_sr_analytic_min_eig": cov_sr_an_min_eig,
            "cov_sr_jk_min_eig": cov_sr_jk_min_eig,
            "mc_check": sr_2_6["mc_check"],
            "theory_predictions": {
                "nla_fid": r_th_nla_fid.tolist(),
                "no_ia": r_th_no_ia.tolist(),
                "nla_A1": r_th_nla_a1.tolist(),
                "tatt": r_th_tatt.tolist(),
                "no_mag": r_th_no_mag.tolist(),
            },
            "gof_analytic_nla_fid": gof_an_nla,
            "gof_jk_hartlap_nla_fid": gof_jk_nla,
            "gof_analytic_no_ia": gof_an_no_ia,
            "gof_analytic_tatt": gof_an_tatt,
            "gof_analytic_no_mag": gof_an_no_mag,
            "scale_stability": {
                "R_1p5_6_analytic": gof_1p5_6,
                "R_1p5_6_jk_hartlap": gof_1p5_6_jk,
                "R_6_15_cosmo_overlap_analytic": gof_6_15,
            },
            "gx_null_ratios_Rx": {
                "rx_ratios": rx_res["rx_ratios"].tolist(),
                "sigma_rx": rx_res["sigma_rx"].tolist(),
                "chi2": rx_res["chi2"],
                "dof": rx_res["dof"],
                "pte": rx_res["pte"],
                "pass_p0p01": rx_res["pass_p0p01"],
            },
            "dz_constraints_analytic": sr_dz_an,
            "dz_constraints_jk": sr_dz_jk,
            "l3_xlens_geometric_test": {
                "target_xlens_l3": 0.854,
                "dz_l3_needed_to_explain_xlens_by_nz_shift_alone": dz_l3_needed_for_xlens_0p854,
                "sr_dz_l3_analytic": sr_dz_an["per_lens_free_dz_src_marg"]["L3"],
                "sr_dz_l3_jk": sr_dz_jk["per_lens_free_dz_src_marg"]["L3"],
                "l3_sr_gof_analytic": gof_an_nla["per_lens"]["L3"],
                "l3_sr_gof_jk": gof_jk_nla["per_lens"]["L3"],
                "non_l3_sr_gof_analytic": gof_an_nla["non_L3"],
            },
        },
        "pure_nulls": {
            "ggl_gx_20pair": gx_20pair_summary,
            "cosmic_shear_bmodes": cs_bmodes,
        },
        "survey_splits": survey_splits,
        "wall_time_s": round(time.time() - t0, 2),
    }

    # HARD BLINDING WALL ASSERTION BEFORE WRITING!
    assert_blinding_wall(summary)

    out_json = DELTA_DIR / "delta_burst32_sr_and_split_nulls_summary.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[Burst32] Wrote {out_json} cleanly in {time.time()-t0:.1f}s.", flush=True)
    print(
        f"  SR GOF (NLA fid, analytic): chi2/dof = {gof_an_nla['chi2']:.2f}/{gof_an_nla['dof']} (PTE={gof_an_nla['pte']:.4f}); "
        f"JK+Hartlap: {gof_jk_nla['chi2']:.2f}/{gof_jk_nla['dof']} (PTE={gof_jk_nla['pte']:.4f})",
        flush=True,
    )
    print(
        f"  SR L3 GOF: analytic PTE={gof_an_nla['per_lens']['L3']['pte']:.4f}, JK PTE={gof_jk_nla['per_lens']['L3']['pte']:.4f}; "
        f"SR dz_L3 = {sr_dz_an['per_lens_free_dz_src_marg']['L3']['dz_hat']:+.4f} +/- {sr_dz_an['per_lens_free_dz_src_marg']['L3']['dz_sigma']:.4f} "
        f"(needed for X_lens=0.854: {dz_l3_needed_for_xlens_0p854:+.4f})",
        flush=True,
    )
    print(
        f"  SR gx null ratios Rx: chi2/dof = {rx_res['chi2']:.2f}/{rx_res['dof']} (PTE={rx_res['pte']:.4f}); "
        f"20-pair gx cosmo scales sum PTE = {gx_20pair_summary['sum_pair_pte_cosmo_scales']:.4f}",
        flush=True,
    )
    for key, sdict in survey_splits.items():
        sh = sdict["blinded_cosmo_shift_3x2pt_optB1"] if sdict["w_sys_applied_to_w_theta"] else sdict["blinded_cosmo_shift_cs_ggl_optB1"]
        tag = "3x2pt" if sdict["w_sys_applied_to_w_theta"] else "CS+GGL"
        dv_pte = sdict["dv_diff_3x2pt"]["pte"] if sdict["w_sys_applied_to_w_theta"] else sdict["dv_diff_cs_ggl"]["pte"]
        print(
            f"  Split {key:22s} [{tag:6s}]: diff PTE={dv_pte:.4f}, "
            f"dS8={sh['delta_S_8']:+.4f}+/-{sh['sigma_delta_S_8']:.4f} ({sh['pull_S_8_sigma']:+.2f}sig), "
            f"dOm={sh['delta_omega_m']:+.4f}+/-{sh['sigma_delta_omega_m']:.4f} ({sh['pull_omega_m_sigma']:+.2f}sig), "
            f"2D PTE={sh['pte_2d']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
