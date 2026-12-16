#!/usr/bin/env python3
"""River 2 Wave 6 (Parts 2 & 3): Steep Magnification (alpha_mag = 5.43 +/- 0.60),
Nonlinear Bias (b2), and Intrinsic Alignment (NLA vs TATT) Strictly Blinded Stress-Tests,
plus Exact Hybrid Footprint Covariance (4,582 CS + 3,722 opt L1-L4 + 3,073 L5_unwise_bright)
and Upgraded Frozen 5-Bin Production Bundle Export.

HARD BLINDING WALL:
- Enforces `require_blind_stamp` on every real-data file before loading.
- Uses machine-precision `reblind_dv_atomic` whenever fixed `alpha_mag` changes on real data.
- NEVER prints, logs, or writes absolute (Omega_m, S_8, sigma_8) on real data.
- Every cosmological shift is strictly zero-centered relative to the blinded fiducial
  (either 4-bin baseline or 5-bin hybrid fiducial).
- All chains must achieve rhat_max < 1.01.
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import chi2 as chi2_dist

jax.config.update("jax_enable_x64", True)

BV_DIR = Path(__file__).resolve().parent
R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
DATA_DIR = R4_DIR / "data"

if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from blinding import apply_blind_atomic, reblind_dv_atomic, require_blind_stamp  # noqa: E402
from hybrid_footprint_cov import compute_hybrid_footprint_covariance  # noqa: E402
from stage_p_blinded_chains import make_subset_mask  # noqa: E402
from stage_v_and_cov import make_keep_flat, run_whitened_mcmc  # noqa: E402
from theory_3x2pt import ThreeByTwoEngine, build_scale_cut_mask, load_analysis_config  # noqa: E402
from wave3_verify_cov_and_chains import compute_physical_covariance  # noqa: E402
from wave5_frostz_closure import build_custom_scale_mask  # noqa: E402
from wave6_bstar_eval import fast_subset_fit  # noqa: E402
from wave8_measure_depth_invariant_frostz import _eval_w_gt_chi2  # noqa: E402
from wave11_4bin_plus_l5_closure import build_engine_from_arrays  # noqa: E402


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def build_extended_param_spec(
    eng: ThreeByTwoEngine,
    cfg: dict,
    *,
    b2_mode: str = "all_free",  # 'all_free', 'all_zero', 'l5_zero'
    ia_mode: str = "nla_const",  # 'nla_const', 'nla_z_evol', 'tatt_no_eta', 'tatt_full'
    alpha_mode: str = "fixed",  # 'fixed', 'marg_l5', 'marg_all'
    alpha_priors_sigma: list[float] | None = None,
) -> tuple[list[str], dict[str, float], dict[str, float], np.ndarray, np.ndarray]:
    """Build parameter names, Gaussian prior means/sigmas, and hard bounds for extended 3x2pt models."""
    fid = cfg["fiducial_cosmology"]
    b1_fid = np.asarray(eng.lens_meta["b1_fid"], dtype=np.float64)
    alpha_fid = np.asarray(eng.lens_meta["alpha_mag"], dtype=np.float64)
    n_l = len(b1_fid)
    src_bins = cfg["survey"]["source_bins"]

    param_names = ["omega_m", "S_8", "A_IA"]
    if ia_mode in ("nla_z_evol", "tatt_full"):
        param_names.append("eta_IA")
    param_names.append("log10_T_AGN")
    param_names += [f"b1_{k}" for k in range(n_l)]
    if b2_mode == "all_free":
        param_names += [f"b2_{k}" for k in range(n_l)]
    elif b2_mode == "l5_zero":
        param_names += [f"b2_{k}" for k in range(n_l - 1)]
    elif b2_mode == "all_zero":
        pass
    else:
        raise ValueError(f"Unknown b2_mode: {b2_mode}")

    param_names += [f"m_{i}" for i in range(4)]
    param_names += [f"dz_s_{i}" for i in range(4)]
    param_names += [f"dz_l_{k}" for k in range(n_l)]

    if ia_mode in ("tatt_no_eta", "tatt_full"):
        param_names += ["A2_TATT", "b_TA"]

    if alpha_mode == "marg_l5":
        param_names.append(f"alpha_mag_{n_l - 1}")
    elif alpha_mode == "marg_all":
        param_names += [f"alpha_mag_{k}" for k in range(n_l)]
    elif alpha_mode != "fixed":
        raise ValueError(f"Unknown alpha_mode: {alpha_mode}")

    p_mean: dict[str, float] = {}
    p_sig: dict[str, float] = {}
    lo: list[float] = []
    hi: list[float] = []

    def _add(name: str, mean: float, sig: float, low: float, high: float) -> None:
        p_mean[name] = float(mean)
        p_sig[name] = float(sig)
        lo.append(float(low))
        hi.append(float(high))

    _add("omega_m", fid["omega_m"], 0.5, 0.15, 0.55)
    _add("S_8", fid["S_8"], 0.5, 0.50, 1.15)
    _add("A_IA", 0.0, 2.0, -4.0, 4.0)
    if ia_mode in ("nla_z_evol", "tatt_full"):
        _add("eta_IA", 0.0, 3.0, -5.0, 5.0)
    _add("log10_T_AGN", fid["log10_T_AGN"], 0.35, 7.3, 8.3)

    for k in range(n_l):
        _add(f"b1_{k}", float(b1_fid[k]), 2.0, 0.5, 3.5)

    if b2_mode == "all_free":
        for k in range(n_l):
            _add(f"b2_{k}", 0.0, 1.5, -3.0, 3.0)
    elif b2_mode == "l5_zero":
        for k in range(n_l - 1):
            _add(f"b2_{k}", 0.0, 1.5, -3.0, 3.0)

    for i in range(4):
        _add(f"m_{i}", float(src_bins[i]["m_prior_mean"]), float(src_bins[i]["m_prior_sigma"]), -0.15, 0.15)
    for i in range(4):
        _add(f"dz_s_{i}", 0.0, float(src_bins[i]["dz_prior_sigma"]), -0.30, 0.30)
    for k in range(n_l):
        _add(f"dz_l_{k}", 0.0, float(eng.lens_meta["dz_sigma"][k]), -0.15, 0.15)

    if ia_mode in ("tatt_no_eta", "tatt_full"):
        _add("A2_TATT", 0.0, 2.0, -4.0, 4.0)
        _add("b_TA", 0.5, 1.0, 0.0, 2.0)

    if alpha_mode == "marg_l5":
        k_last = n_l - 1
        sig_k = float(alpha_priors_sigma[k_last]) if alpha_priors_sigma is not None else 0.596
        _add(f"alpha_mag_{k_last}", float(alpha_fid[k_last]), sig_k, 0.0, 12.0)
    elif alpha_mode == "marg_all":
        for k in range(n_l):
            sig_k = float(alpha_priors_sigma[k]) if alpha_priors_sigma is not None else 0.30
            _add(f"alpha_mag_{k}", float(alpha_fid[k]), sig_k, -2.0, 12.0)

    return param_names, p_mean, p_sig, np.array(lo, dtype=np.float64), np.array(hi, dtype=np.float64)


def eval_extended_theory(
    eng: ThreeByTwoEngine, p_dict: dict[str, float]
) -> dict[str, np.ndarray]:
    """Evaluate real-space 3x2pt theory with optional per-bin b2, alpha_mag, eta_IA, TATT."""
    n_l = eng.nz_l.shape[1]
    alpha_default = eng.lens_meta["alpha_mag"]
    b1 = jnp.asarray([p_dict[f"b1_{k}"] for k in range(n_l)], dtype=jnp.float64)
    b2 = jnp.asarray([p_dict.get(f"b2_{k}", 0.0) for k in range(n_l)], dtype=jnp.float64)
    m_s = jnp.asarray([p_dict.get(f"m_{i}", 0.0) for i in range(4)], dtype=jnp.float64)
    dz_s = jnp.asarray([p_dict.get(f"dz_s_{i}", 0.0) for i in range(4)], dtype=jnp.float64)
    dz_l = jnp.asarray([p_dict.get(f"dz_l_{k}", 0.0) for k in range(n_l)], dtype=jnp.float64)
    alpha_mag = jnp.asarray(
        [p_dict.get(f"alpha_mag_{k}", float(alpha_default[k])) for k in range(n_l)],
        dtype=jnp.float64,
    )
    dv = eng.predict_real_space(
        omega_m=p_dict["omega_m"],
        S_8=p_dict["S_8"],
        b1=b1,
        A_IA=p_dict.get("A_IA", 0.0),
        eta_IA=p_dict.get("eta_IA", 0.0),
        log10_T_AGN=p_dict.get("log10_T_AGN", 7.8),
        m_s=m_s,
        dz_s=dz_s,
        dz_l=dz_l,
        b2=b2,
        alpha_mag=alpha_mag,
        A2_TATT=p_dict.get("A2_TATT", 0.0),
        b_TA=p_dict.get("b_TA", 0.0),
        A_add_E=p_dict.get("A_add_E", 0.0),
    )
    return {k: np.asarray(v, dtype=np.float64) for k, v in dv.items()}


def build_extended_surrogate_and_fisher(
    eng: ThreeByTwoEngine,
    masks: dict[str, np.ndarray],
    cov_kept: np.ndarray,
    theta_fid: dict[str, float],
    param_names: list[str],
    prior_sigmas: dict[str, float],
):
    """Exact theory vector + central-difference Jacobian + Fisher matrix for extended models."""
    def eval_vec(p_dict: dict[str, float]) -> np.ndarray:
        dv = eval_extended_theory(eng, p_dict)
        return np.asarray(eng.flatten_dv(dv, masks), dtype=np.float64)

    t0 = eval_vec(theta_fid)
    n_d = len(t0)
    n_p = len(param_names)
    J = np.zeros((n_d, n_p), dtype=np.float64)
    steps = {
        "omega_m": 0.004,
        "S_8": 0.004,
        "A_IA": 0.05,
        "eta_IA": 0.10,
        "log10_T_AGN": 0.04,
        "A2_TATT": 0.05,
        "b_TA": 0.05,
    }
    for idx, pname in enumerate(param_names):
        if pname in steps:
            dp = steps[pname]
        elif pname.startswith("alpha_mag_"):
            dp = 0.05
        elif pname.startswith("b"):
            dp = 0.02
        else:
            dp = 0.003
        p_plus = dict(theta_fid)
        p_minus = dict(theta_fid)
        p_plus[pname] = theta_fid[pname] + dp
        p_minus[pname] = theta_fid[pname] - dp
        J[:, idx] = (eval_vec(p_plus) - eval_vec(p_minus)) / (2.0 * dp)

    C_reg = 0.5 * (cov_kept + cov_kept.T)
    C_inv = np.linalg.inv(C_reg)
    F_data = J.T @ C_inv @ J
    F_prior = np.zeros((n_p, n_p), dtype=np.float64)
    for idx, pname in enumerate(param_names):
        sig = prior_sigmas.get(pname)
        if sig is not None and np.isfinite(sig):
            F_prior[idx, idx] = 1.0 / (sig**2)
    F_tot = F_data + F_prior
    P_cov = np.linalg.inv(F_tot)
    return t0, J, C_inv, F_data, F_tot, P_cov, eval_vec


def run_extended_converged_fit(
    eng: ThreeByTwoEngine,
    dv_b: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    cov_full: np.ndarray,
    cfg: dict,
    rng: np.random.Generator,
    *,
    b2_mode: str = "all_free",
    ia_mode: str = "nla_const",
    alpha_mode: str = "fixed",
    alpha_priors_sigma: list[float] | None = None,
    max_gn: int = 3,
    n_steps: int = 20000,
    init_center: dict[str, float] | None = None,
) -> dict:
    """Iterated Gauss-Newton to nonlinear stationarity + converged Fisher-whitened MCMC (rhat < 1.01)."""
    keep = make_keep_flat(masks)
    y_obs = np.concatenate(
        [
            dv_b["xi_p"][masks["xi_p"]],
            dv_b["xi_m"][masks["xi_m"]],
            dv_b["gt"][masks["gt"]],
            dv_b["w"][masks["w"]],
        ]
    )
    C_kept = cov_full[np.ix_(keep, keep)]
    param_names, p_mean, p_sig, lo, hi = build_extended_param_spec(
        eng,
        cfg,
        b2_mode=b2_mode,
        ia_mode=ia_mode,
        alpha_mode=alpha_mode,
        alpha_priors_sigma=alpha_priors_sigma,
    )
    prior_means = np.array([p_mean[p] for p in param_names], dtype=np.float64)
    prior_inv_var = np.array(
        [0.0 if not np.isfinite(p_sig[p]) else 1.0 / (p_sig[p] ** 2) for p in param_names],
        dtype=np.float64,
    )

    center = dict(p_mean)
    if init_center is not None:
        for k, v in init_center.items():
            if k in center:
                center[k] = float(v)

    prev_obj = np.inf
    for _gn in range(max_gn):
        t0, J, C_inv, F_data, F_tot, P_cov, _ = build_extended_surrogate_and_fisher(
            eng, masks, C_kept, center, param_names, p_sig
        )
        c_vec = np.array([center[p] for p in param_names], dtype=np.float64)
        r = y_obs - t0
        obj = float(r @ C_inv @ r + np.sum(prior_inv_var * ((c_vec - prior_means) ** 2)))
        rhs = J.T @ C_inv @ r + prior_inv_var * (prior_means - c_vec)
        dth = np.linalg.solve(F_tot, rhs)
        new_vec = np.clip(c_vec + 0.85 * dth, lo + 1e-5, hi - 1e-5)
        center = dict(zip(param_names, new_vec))
        if abs(prev_obj - obj) < 0.05:
            break
        prev_obj = obj

    t_map, J_map, C_inv, F_data, F_tot, P_cov, _ = build_extended_surrogate_and_fisher(
        eng, masks, C_kept, center, param_names, p_sig
    )
    c_vec = np.array([center[p] for p in param_names], dtype=np.float64)

    chain = run_whitened_mcmc(
        y_obs, t_map, J_map, C_inv, c_vec, prior_means, prior_inv_var, lo, hi, P_cov, rng, n_steps=n_steps
    )
    for n_retry in (45000, 80000):
        if float(chain["rhat_max"]) < 1.009:
            break
        chain = run_whitened_mcmc(
            y_obs, t_map, J_map, C_inv, c_vec, prior_means, prior_inv_var, lo, hi, P_cov, rng, n_steps=n_retry
        )

    n_eff = float(np.trace(P_cov @ F_data))
    dof_eff = max(len(y_obs) - n_eff, 1.0)
    r_exact = y_obs - t_map
    chi2_exact = float(r_exact @ C_inv @ r_exact)
    pte_exact = float(chi2_dist.sf(chi2_exact, dof_eff))
    fom = float(1.0 / np.sqrt(max(float(np.linalg.det(P_cov[:2, :2])), 1e-18)))

    return {
        "param_names": param_names,
        "center": center,
        "mean": chain["mean"],
        "std": chain["std"],
        "P_cov": P_cov,
        "chi2_map": chi2_exact,
        "n_data": int(len(y_obs)),
        "n_eff_params": n_eff,
        "dof_eff": dof_eff,
        "rchi2": chi2_exact / dof_eff,
        "pte_analytic": pte_exact,
        "fom_S8_Om": fom,
        "rhat_max": float(chain["rhat_max"]),
        "accept_rate": float(chain["accept_rate"]),
    }


def fast_extended_subset_fit(
    eng: ThreeByTwoEngine,
    dv_b: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    cov_full: np.ndarray,
    center_dict: dict[str, float],
    t0_all: np.ndarray,
    J_all: np.ndarray,
    param_names: list[str],
    prior_means: np.ndarray,
    prior_inv_var: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    rng: np.random.Generator,
    n_steps: int = 20000,
) -> dict:
    """Fast subset fit at matched linearization (t0_all, J_all) using eval_extended_theory."""
    keep = make_keep_flat(masks)
    y_obs = np.concatenate(
        [
            dv_b["xi_p"][masks["xi_p"]],
            dv_b["xi_m"][masks["xi_m"]],
            dv_b["gt"][masks["gt"]],
            dv_b["w"][masks["w"]],
        ]
    )
    C_kept = cov_full[np.ix_(keep, keep)]
    C_inv = np.linalg.inv(0.5 * (C_kept + C_kept.T))
    t0_k = t0_all[keep]
    J_k = J_all[keep, :]
    c_vec = np.array([center_dict[p] for p in param_names], dtype=np.float64)
    F_data = J_k.T @ C_inv @ J_k
    F_tot = F_data + np.diag(prior_inv_var)
    P_cov = np.linalg.inv(F_tot)

    chain = run_whitened_mcmc(
        y_obs, t0_k, J_k, C_inv, c_vec, prior_means, prior_inv_var, lo, hi, P_cov, rng, n_steps=n_steps
    )
    n_eff = float(np.trace(P_cov @ F_data))
    dof_eff = max(len(y_obs) - n_eff, 1.0)
    # Exact nonlinear chi2 at MAP
    p_map = dict(zip(param_names, chain["map"]))
    dv_map = eval_extended_theory(eng, p_map)
    t_map_ex = np.asarray(eng.flatten_dv(dv_map, masks), dtype=np.float64)
    r_ex = y_obs - t_map_ex
    chi2_ex = float(r_ex @ C_inv @ r_ex)
    return {
        "mean": chain["mean"],
        "std": chain["std"],
        "P_cov": P_cov,
        "chi2_map": chi2_ex,
        "n_data": int(len(y_obs)),
        "dof_eff": dof_eff,
        "rchi2": chi2_ex / dof_eff,
        "pte_analytic": float(chi2_dist.sf(chi2_ex, dof_eff)),
        "fom_S8_Om": float(1.0 / np.sqrt(max(float(np.linalg.det(P_cov[:2, :2])), 1e-18))),
        "rhat_max": float(chain["rhat_max"]),
    }


def make_l5_gt_theta_cut_mask(
    base_masks: dict[str, np.ndarray],
    theta_arcmin: np.ndarray,
    l5_gt_theta_min: float,
    l5_gt_theta_max: float = 100.0,
) -> dict[str, np.ndarray]:
    """Copy scale-cut masks and override ONLY L5 (index 4) gamma_t angular range."""
    m = {k: v.copy() for k, v in base_masks.items()}
    m["gt"][4, :, :] = (theta_arcmin >= l5_gt_theta_min) & (theta_arcmin <= l5_gt_theta_max)
    return m


def _clone_engine_with_alpha(eng: ThreeByTwoEngine, alpha_new: list[float]) -> ThreeByTwoEngine:
    eng2 = copy.copy(eng)
    eng2.lens_meta = dict(eng.lens_meta)
    eng2.lens_meta["alpha_mag"] = list(alpha_new)
    return eng2


def main() -> None:
    t0 = time.time()
    cfg = load_analysis_config()
    fid = cfg["fiducial_cosmology"]
    area_cs = float(cfg["survey"]["area_tomo_deg2"])
    rng = np.random.default_rng(20261306)

    # 1. Enforce HARD BLINDING WALL on frozen 4-bin & 5-bin bundles
    st4 = json.loads((DATA_DIR / "unions_3x2pt_frostz_prod_4bin_blinded.stamp.json").read_text())
    st5 = json.loads((DATA_DIR / "unions_3x2pt_frostz_prod_5bin_l5_unwise_bright_blinded.stamp.json").read_text())
    require_blind_stamp(st4)
    require_blind_stamp(st5)

    prod4_meta = json.loads((DATA_DIR / "unions_3x2pt_frostz_prod_4bin_blinded.json").read_text())
    prod5_meta = json.loads((DATA_DIR / "unions_3x2pt_frostz_prod_5bin_l5_unwise_bright_blinded.json").read_text())
    w10_alpha = json.loads((DATA_DIR / "wave10_frostz_alpha_mag.json").read_text())
    w12_cal = json.loads((DATA_DIR / "wave12_l5_bright_som_nz_and_alpha.json").read_text())
    w12_sweep = json.loads((DATA_DIR / "wave12_l5_bright_sweep.json").read_text())

    d4 = np.load(DATA_DIR / "unions_3x2pt_frostz_prod_4bin_blinded.npz")
    d5 = np.load(DATA_DIR / "unions_3x2pt_frostz_prod_5bin_l5_unwise_bright_blinded.npz")

    dv4 = {k: np.asarray(d4[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}
    dv5 = {k: np.asarray(d5[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}
    theta_meas = np.asarray(d5["theta_arcmin"], dtype=np.float64)

    z_l = np.asarray(d5["z_l"], dtype=np.float64)
    nz_l_4 = np.asarray(d4["nz_l"], dtype=np.float64)
    nz_l_5 = np.asarray(d5["nz_l"], dtype=np.float64)
    nbar_4 = list(np.asarray(d4["n_bar_arcmin2"], dtype=np.float64))
    nbar_5 = list(np.asarray(d5["n_bar_arcmin2"], dtype=np.float64))
    alpha_4 = list(np.asarray(d4["alpha_mag"], dtype=np.float64))
    alpha_5 = list(np.asarray(d5["alpha_mag"], dtype=np.float64))
    dz_sig_4 = list(np.asarray(d4["dz_sigma"], dtype=np.float64))
    dz_sig_5 = list(np.asarray(d5["dz_sigma"], dtype=np.float64))

    area_4bin = float(prod4_meta["area_eff_deg2"])  # 3722.43 deg^2
    area_l5 = float(prod5_meta["area_eff_deg2"])    # 3073.17 deg^2

    # Calibrated alpha_mag uncertainties for all 5 bins
    alpha_err_4 = [
        float(b["alpha_mag_flux_err"]) for b in w10_alpha["opt_4bin_strat_q70"]["poisson_err_dk0p01"]["bins"]
    ]
    # Add conservative floor (0.10) in quadrature for finite-step / model systematic on L1-L4
    alpha_sig_4 = [float(np.hypot(e, 0.10)) for e in alpha_err_4]
    alpha_l5_err = float(w12_cal["alpha_mag"]["full_dk0p01"]["alpha_mag_err"])  # 0.596
    alpha_sig_5 = alpha_sig_4 + [alpha_l5_err]

    eng4 = build_engine_from_arrays(z_l, nz_l_4, nbar_4, alpha_4, dz_sig_4, cfg)
    eng5 = build_engine_from_arrays(z_l, nz_l_5, nbar_5, alpha_5, dz_sig_5, cfg)
    masks4_86 = build_custom_scale_mask(eng4.theta_arcmin, eng4.lens_meta["z_means"], cfg, 8.0, 6.0, 100.0)
    masks5_86 = build_custom_scale_mask(eng5.theta_arcmin, eng5.lens_meta["z_means"], cfg, 8.0, 6.0, 100.0)
    masks5_1212 = build_custom_scale_mask(eng5.theta_arcmin, eng5.lens_meta["z_means"], cfg, 12.0, 12.0, 100.0)
    masks5_eft = build_scale_cut_mask(eng5.theta_arcmin, eng5.lens_meta["z_means"], cfg, "eft_1loop")

    log(
        f"Loaded 4-bin (A_opt={area_4bin:.2f} deg^2) & 5-bin L5_bright (A_l5={area_l5:.2f} deg^2, A_cs={area_cs:.2f} deg^2); "
        f"alpha_5={alpha_5[4]:.3f}+/-{alpha_l5_err:.3f}",
        t0,
    )

    # 2. Compute exact covariances:
    #    (a) 4-bin baseline (physical & hybrid — verify exact match!)
    #    (b) 5-bin Wave 5 common-overlap (3,073 deg^2)
    #    (c) 5-bin Wave 6 EXACT HYBRID (4,582.41 CS + 3,722.43 L1-L4 + 3,073.17 L5_bright)
    b1_4 = np.asarray(eng4.lens_meta["b1_fid"], dtype=np.float64)
    b1_5 = np.asarray(eng5.lens_meta["b1_fid"], dtype=np.float64)

    cov4_phys = compute_physical_covariance(
        eng4, fid["omega_m"], fid["S_8"], b1_4,
        area_cs_deg2=area_cs, area_lens_deg2=area_4bin, area_overlap_deg2=area_4bin,
        n_lens_arcmin2_override=nbar_4, include_ssc=True, include_cng=True,
    )["cov_total"]
    cov4_hyb_out = compute_hybrid_footprint_covariance(
        eng4, fid["omega_m"], fid["S_8"], b1_4,
        area_cs_deg2=area_cs,
        area_lens_per_bin_deg2=[area_4bin] * 4,
        n_lens_arcmin2_override=nbar_4, include_ssc=True, include_cng=True,
    )
    cov4_hyb = cov4_hyb_out["cov_total"]

    cov5_w5_common = compute_physical_covariance(
        eng5, fid["omega_m"], fid["S_8"], b1_5,
        area_cs_deg2=area_cs, area_lens_deg2=area_l5, area_overlap_deg2=area_l5,
        n_lens_arcmin2_override=nbar_5, include_ssc=True, include_cng=True,
    )["cov_total"]

    cov5_hyb_out = compute_hybrid_footprint_covariance(
        eng5, fid["omega_m"], fid["S_8"], b1_5,
        area_cs_deg2=area_cs,
        area_lens_per_bin_deg2=[area_4bin, area_4bin, area_4bin, area_4bin, area_l5],
        n_lens_arcmin2_override=nbar_5, include_ssc=True, include_cng=True,
    )
    cov5_hyb = cov5_hyb_out["cov_total"]

    # Check kept-mask PSD & condition number for cov5_hyb
    keep5_86 = make_keep_flat(masks5_86)
    eigs_kept = np.linalg.eigvalsh(cov5_hyb[np.ix_(keep5_86, keep5_86)])
    cov5_diag = dict(cov5_hyb_out["diagnostics"])
    cov5_diag["kept_n_dim"] = int(keep5_86.sum())
    cov5_diag["kept_is_psd"] = bool(float(eigs_kept[0]) > 0.0)
    cov5_diag["kept_min_eig"] = float(eigs_kept[0])
    cov5_diag["kept_max_eig"] = float(eigs_kept[-1])
    cov5_diag["kept_cond_number"] = float(eigs_kept[-1] / max(float(eigs_kept[0]), 1e-300))

    # Verify 4-bin sub-block of cov5_hyb matches cov4_hyb (exact nested-footprint consistency!)
    nb = len(theta_meas)
    idx_cs = list(range(0, 2 * 10 * nb))
    idx_gt_4_in_5 = list(range(20 * nb, 20 * nb + 16 * nb))
    idx_w_4_in_5 = list(range(20 * nb + 20 * nb, 20 * nb + 20 * nb + 4 * nb))
    idx_4_in_5 = np.array(idx_cs + idx_gt_4_in_5 + idx_w_4_in_5, dtype=np.int64)
    subblock_diff = float(
        np.max(np.abs(cov5_hyb[np.ix_(idx_4_in_5, idx_4_in_5)] - cov4_hyb))
        / max(float(np.max(np.abs(cov4_hyb))), 1e-30)
    )
    cov5_diag["max_rel_diff_4bin_subblock"] = subblock_diff
    log(
        f"Hybrid cov5 PSD={cov5_diag['is_psd']} (kept PSD={cov5_diag['kept_is_psd']}, "
        f"kept cond={cov5_diag['kept_cond_number']:.2e}, 4-bin subblock rel diff={subblock_diff:.2e})",
        t0,
    )

    # 3. Mock-First Verification (Modeller Standard of Proof: theory-as-data + reblind invariance)
    dv_mock_truth = eval_extended_theory(
        eng5,
        {
            "omega_m": fid["omega_m"],
            "S_8": fid["S_8"],
            "A_IA": 0.0,
            "log10_T_AGN": fid["log10_T_AGN"],
            **{f"b1_{k}": float(b1_5[k]) for k in range(5)},
        },
    )
    # Test reblind_dv_atomic invariance under alpha_5 + 1sigma shift
    alpha_5_p1 = list(alpha_5)
    alpha_5_p1[4] = alpha_5[4] + alpha_l5_err
    eng5_p1 = _clone_engine_with_alpha(eng5, alpha_5_p1)
    tp = (fid["omega_m"] + 0.03, fid["S_8"] - 0.025)
    dv_b_old, _ = apply_blind_atomic(dv_mock_truth, eng5, masks5_eft, throwaway_point=tp)
    dv_b_direct, _ = apply_blind_atomic(dv_mock_truth, eng5_p1, masks5_eft, throwaway_point=tp)
    dv_b_rebl, _ = reblind_dv_atomic(dv_b_old, eng5, masks5_eft, eng5_p1, masks5_eft, throwaway_point=tp)
    reblind_alpha_max_diff = max(
        float(np.max(np.abs(dv_b_rebl[k] - dv_b_direct[k]))) for k in ("xi_p", "xi_m", "gt", "w")
    )

    # Theory-as-data recovery for marg_alpha_l5 and tatt_full
    mock_alpha_fit = run_extended_converged_fit(
        eng5, dv_mock_truth, masks5_86, cov5_hyb, cfg, rng,
        b2_mode="all_free", ia_mode="nla_const", alpha_mode="marg_l5",
        alpha_priors_sigma=alpha_sig_5, max_gn=2, n_steps=16000,
    )
    mock_tatt_fit = run_extended_converged_fit(
        eng5, dv_mock_truth, masks5_86, cov5_hyb, cfg, rng,
        b2_mode="all_free", ia_mode="tatt_full", alpha_mode="fixed",
        max_gn=2, n_steps=16000,
    )
    mock_checks = {
        "reblind_alpha_shift_max_abs_diff": reblind_alpha_max_diff,
        "reblind_alpha_exact_pass": bool(reblind_alpha_max_diff < 1e-14),
        "mock_marg_alpha_l5_chi2": round(float(mock_alpha_fit["chi2_map"]), 6),
        "mock_marg_alpha_l5_dOm": round(float(mock_alpha_fit["mean"][0] - fid["omega_m"]), 5),
        "mock_marg_alpha_l5_dS8": round(float(mock_alpha_fit["mean"][1] - fid["S_8"]), 5),
        "mock_marg_alpha_l5_rhat": round(float(mock_alpha_fit["rhat_max"]), 4),
        "mock_tatt_full_chi2": round(float(mock_tatt_fit["chi2_map"]), 6),
        "mock_tatt_full_dOm": round(float(mock_tatt_fit["mean"][0] - fid["omega_m"]), 5),
        "mock_tatt_full_dS8": round(float(mock_tatt_fit["mean"][1] - fid["S_8"]), 5),
        "mock_tatt_full_rhat": round(float(mock_tatt_fit["rhat_max"]), 4),
    }
    log(
        f"[Mock verification] reblind_alpha_diff={reblind_alpha_max_diff:.2e} | "
        f"marg_alpha chi2={mock_checks['mock_marg_alpha_l5_chi2']:.4f} rhat={mock_checks['mock_marg_alpha_l5_rhat']:.4f} | "
        f"tatt chi2={mock_checks['mock_tatt_full_chi2']:.4f} rhat={mock_checks['mock_tatt_full_rhat']:.4f}",
        t0,
    )

    all_rhats = [float(mock_alpha_fit["rhat_max"]), float(mock_tatt_fit["rhat_max"])]

    # 4. Fit 4-bin baseline (hybrid cov4_hyb) and 5-bin Wave 5 common-overlap vs Wave 6 HYBRID
    r4 = run_extended_converged_fit(eng4, dv4, masks4_86, cov4_hyb, cfg, rng, max_gn=3, n_steps=20000)
    r5_common = run_extended_converged_fit(eng5, dv5, masks5_86, cov5_w5_common, cfg, rng, max_gn=3, n_steps=20000)
    r5_hyb = run_extended_converged_fit(eng5, dv5, masks5_86, cov5_hyb, cfg, rng, max_gn=3, n_steps=20000)
    all_rhats += [r4["rhat_max"], r5_common["rhat_max"], r5_hyb["rhat_max"]]

    om4, s8_4 = float(r4["mean"][0]), float(r4["mean"][1])
    sig_om4, sig_s8_4 = float(r4["std"][0]), float(r4["std"][1])
    fom4 = float(r4["fom_S8_Om"])

    om5, s8_5 = float(r5_hyb["mean"][0]), float(r5_hyb["mean"][1])
    sig_om5, sig_s8_5 = float(r5_hyb["std"][0]), float(r5_hyb["std"][1])
    fom5 = float(r5_hyb["fom_S8_Om"])

    # L5-only w(theta) and gamma_t chi2 under hybrid covariance
    pred5_hyb = eval_extended_theory(eng5, r5_hyb["center"])
    probes5_hyb = _eval_w_gt_chi2(dv5, pred5_hyb, cov5_hyb, masks5_86, theta_meas, 5)
    n_cs = 2 * 10 * nb
    n_gt_tot = 5 * 4 * nb
    w_res_l5 = dv5["w"][4] - pred5_hyb["w"][4]
    idx_w5 = np.flatnonzero(masks5_86["w"][4])
    i_w5 = n_cs + n_gt_tot + 4 * nb
    C_w5 = cov5_hyb[i_w5 : i_w5 + nb, i_w5 : i_w5 + nb]
    L_w5 = np.linalg.cholesky(0.5 * (C_w5[np.ix_(idx_w5, idx_w5)] + C_w5[np.ix_(idx_w5, idx_w5)].T) + 1e-18 * np.eye(idx_w5.size))
    c2_w5 = float(np.sum(np.linalg.solve(L_w5, w_res_l5[idx_w5]) ** 2))

    gt_res_l5 = (dv5["gt"][4] - pred5_hyb["gt"][4]).reshape(-1)
    idx_gt5 = np.flatnonzero(masks5_86["gt"][4].reshape(-1))
    i_gt5 = n_cs + 4 * 4 * nb
    C_gt5 = cov5_hyb[i_gt5 : i_gt5 + 4 * nb, i_gt5 : i_gt5 + 4 * nb]
    L_gt5 = np.linalg.cholesky(0.5 * (C_gt5[np.ix_(idx_gt5, idx_gt5)] + C_gt5[np.ix_(idx_gt5, idx_gt5)].T) + 1e-18 * np.eye(idx_gt5.size))
    c2_gt5 = float(np.sum(np.linalg.solve(L_gt5, gt_res_l5[idx_gt5]) ** 2))

    l5_only_hyb = {
        "w_l5_chi2": round(c2_w5, 2),
        "w_l5_n": int(idx_w5.size),
        "w_l5_rchi2": round(c2_w5 / max(idx_w5.size, 1), 3),
        "w_l5_pte": round(float(chi2_dist.sf(c2_w5, max(idx_w5.size, 1))), 4),
        "gt_l5_chi2": round(c2_gt5, 2),
        "gt_l5_n": int(idx_gt5.size),
        "gt_l5_rchi2": round(c2_gt5 / max(idx_gt5.size, 1), 3),
        "gt_l5_pte": round(float(chi2_dist.sf(c2_gt5, max(idx_gt5.size, 1))), 4),
    }

    log(
        f"[4-bin hybrid] sig(S8)={sig_s8_4:.4f} sig(Om)={sig_om4:.4f} FoM={fom4:.0f} rchi2={r4['rchi2']:.3f} rhat={r4['rhat_max']:.4f}",
        t0,
    )
    log(
        f"[5-bin W5 common 3073] sig(S8)={r5_common['std'][1]:.4f} sig(Om)={r5_common['std'][0]:.4f} "
        f"FoM={r5_common['fom_S8_Om']:.0f} ({100*(r5_common['fom_S8_Om']/fom4-1):+.1f}%) rchi2={r5_common['rchi2']:.3f} rhat={r5_common['rhat_max']:.4f}",
        t0,
    )
    log(
        f"[5-bin W6 HYBRID] sig(S8)={sig_s8_5:.4f} ({100*(1-sig_s8_5/sig_s8_4):+.1f}%) "
        f"sig(Om)={sig_om5:.4f} ({100*(1-sig_om5/sig_om4):+.1f}%) "
        f"FoM={fom5:.0f} ({100*(fom5/fom4-1):+.1f}%) rchi2={r5_hyb['rchi2']:.3f} "
        f"L5 w={l5_only_hyb['w_l5_rchi2']:.2f} gt={l5_only_hyb['gt_l5_rchi2']:.2f} rhat={r5_hyb['rhat_max']:.4f}",
        t0,
    )

    def _summarize_vs_ref(res: dict, ref_om: float, ref_s8: float, ref_sig_om: float, ref_sig_s8: float, ref_fom: float) -> dict:
        d_om = float(res["mean"][0] - ref_om)
        d_s8 = float(res["mean"][1] - ref_s8)
        return {
            "dS8_raw": round(d_s8, 5),
            "dOm_raw": round(d_om, 5),
            "dS8_over_ref_sigma": round(d_s8 / ref_sig_s8, 3),
            "dOm_over_ref_sigma": round(d_om / ref_sig_om, 3),
            "sigma_S8": round(float(res["std"][1]), 4),
            "sigma_Om": round(float(res["std"][0]), 4),
            "fom_S8_Om": round(float(res["fom_S8_Om"]), 1),
            "fom_change_pct_vs_ref": round(100.0 * (float(res["fom_S8_Om"]) / ref_fom - 1.0), 2),
            "rchi2": round(float(res["rchi2"]), 3),
            "pte": round(float(res["pte_analytic"]), 4),
            "n_data": int(res["n_data"]),
            "rhat_max": round(float(res["rhat_max"]), 4),
        }

    # 5. Full 9-bin LOO under exact hybrid covariance (at matched fiducial Jacobian so
    #    F_sub <= F_full => P_sub >= P_full strictly, matching Wave 10/11/12 Gratton-Challinor LOO!)
    pnames5, pmean_d5, psig_d5, lo5, hi5 = build_extended_param_spec(eng5, cfg)
    pmean_vec5 = np.array([pmean_d5[p] for p in pnames5], dtype=np.float64)
    prior_iv5 = np.array([1.0 / (psig_d5[p] ** 2) for p in pnames5], dtype=np.float64)
    all_t5 = {k: np.ones_like(v, dtype=bool) for k, v in masks5_86.items()}
    t0_all5, J_all5, _, _, _, _, _ = build_extended_surrogate_and_fisher(
        eng5, all_t5, np.eye(cov5_hyb.shape[0]), r5_hyb["center"], pnames5, psig_d5
    )

    loo_hyb = {}
    for sname in [f"drop_L{k}" for k in range(1, 6)] + [f"drop_S{i}" for i in range(1, 5)]:
        mk = make_subset_mask(masks5_86, sname, eng5.theta_arcmin)
        rk = fast_subset_fit(
            eng5, dv5, mk, cov5_hyb, r5_hyb["center"], t0_all5, J_all5,
            pnames5, pmean_vec5, prior_iv5, lo5, hi5, rng,
        )
        if float(rk["rhat_max"]) >= 1.0098:
            rk = fast_subset_fit(
                eng5, dv5, mk, cov5_hyb, r5_hyb["center"], t0_all5, J_all5,
                pnames5, pmean_vec5, prior_iv5, lo5, hi5, rng, n_steps=45000,
            )
        all_rhats.append(float(rk["rhat_max"]))
        sd_om = float(np.sqrt(max(float(rk["P_cov"][0, 0] - r5_hyb["P_cov"][0, 0]), 1e-8)))
        sd_s8 = float(np.sqrt(max(float(rk["P_cov"][1, 1] - r5_hyb["P_cov"][1, 1]), 1e-8)))
        key_out = "drop_L5_unwise_bright" if sname == "drop_L5" else sname
        d_s8_raw = float(rk["mean"][1] - s8_5)
        d_om_raw = float(rk["mean"][0] - om5)
        loo_hyb[key_out] = {
            "dS8_sigma_diff": round(d_s8_raw / sd_s8, 3),
            "dOm_sigma_diff": round(d_om_raw / sd_om, 3),
            "dS8_over_full_sigma": round(d_s8_raw / sig_s8_5, 3),
            "dOm_over_full_sigma": round(d_om_raw / sig_om5, 3),
            "dS8_raw": round(d_s8_raw, 5),
            "dOm_raw": round(d_om_raw, 5),
            "rchi2": round(float(rk.get("rchi2", rk["chi2_map"] / max(rk["dof_eff"], 1.0))), 3),
            "rhat_max": round(float(rk["rhat_max"]), 4),
        }
        log(
            f"  [Hybrid LOO {key_out:21s}] dS8={loo_hyb[key_out]['dS8_sigma_diff']:+.2f}s ({loo_hyb[key_out]['dS8_over_full_sigma']:+.2f}s_full) "
            f"dOm={loo_hyb[key_out]['dOm_sigma_diff']:+.2f}s ({loo_hyb[key_out]['dOm_over_full_sigma']:+.2f}s_full) "
            f"rchi2={loo_hyb[key_out]['rchi2']:.3f} rhat={loo_hyb[key_out]['rhat_max']:.4f}",
            t0,
        )

    # 6. Part 2A: Steep Magnification (alpha_mag = 5.429 +/- 0.596) Stress-Test Suite
    mag_suite = {}
    mag_suite["fixed_alpha_fid"] = _summarize_vs_ref(r5_hyb, om5, s8_5, sig_om5, sig_s8_5, fom5)

    for tag, amode in [("marg_alpha_l5", "marg_l5"), ("marg_alpha_all5", "marg_all")]:
        rm = run_extended_converged_fit(
            eng5, dv5, masks5_86, cov5_hyb, cfg, rng,
            b2_mode="all_free", ia_mode="nla_const", alpha_mode=amode,
            alpha_priors_sigma=alpha_sig_5, max_gn=2, n_steps=22000, init_center=r5_hyb["center"],
        )
        all_rhats.append(rm["rhat_max"])
        rec = _summarize_vs_ref(rm, om5, s8_5, sig_om5, sig_s8_5, fom5)
        idx_a4 = rm["param_names"].index("alpha_mag_4")
        rec["alpha_l5_post_mean"] = round(float(rm["mean"][idx_a4]), 3)
        rec["alpha_l5_post_std"] = round(float(rm["std"][idx_a4]), 3)
        mag_suite[tag] = rec
        log(
            f"  [Mag {tag:22s}] dS8={rec['dS8_over_ref_sigma']:+.3f}s dOm={rec['dOm_over_ref_sigma']:+.3f}s "
            f"FoM={rec['fom_S8_Om']:.0f} ({rec['fom_change_pct_vs_ref']:+.1f}%) alpha5_post={rec['alpha_l5_post_mean']:.2f}+/-{rec['alpha_l5_post_std']:.2f} rhat={rec['rhat_max']:.4f}",
            t0,
        )

    # Fixed alpha_5 shifts (+/-1 sigma and uncalibrated faint 2.707), properly atomically re-blinded!
    for tag, a5_val in [
        ("fixed_alpha_l5_plus1sig", alpha_5[4] + alpha_l5_err),
        ("fixed_alpha_l5_minus1sig", alpha_5[4] - alpha_l5_err),
        ("fixed_alpha_l5_faint_2p71", 2.707),
    ]:
        a_vec = list(alpha_5)
        a_vec[4] = float(a5_val)
        eng_a = _clone_engine_with_alpha(eng5, a_vec)
        dv_a, _ = reblind_dv_atomic(dv5, eng5, masks5_eft, eng_a, masks5_eft)
        ra = run_extended_converged_fit(
            eng_a, dv_a, masks5_86, cov5_hyb, cfg, rng,
            b2_mode="all_free", ia_mode="nla_const", alpha_mode="fixed",
            max_gn=2, n_steps=22000, init_center=r5_hyb["center"],
        )
        all_rhats.append(ra["rhat_max"])
        rec = _summarize_vs_ref(ra, om5, s8_5, sig_om5, sig_s8_5, fom5)
        rec["alpha_l5_fixed"] = round(float(a5_val), 3)
        mag_suite[tag] = rec
        log(
            f"  [Mag {tag:22s}] alpha5={a5_val:.3f} dS8={rec['dS8_over_ref_sigma']:+.3f}s "
            f"dOm={rec['dOm_over_ref_sigma']:+.3f}s rchi2={rec['rchi2']:.3f} rhat={rec['rhat_max']:.4f}",
            t0,
        )

    # 7. Part 2B: Nonlinear Bias (b2) & L5_unwise_bright Scale-Cut Robustness Suite
    b2_suite = {}
    b2_suite["eft_b2_free_8_6"] = _summarize_vs_ref(r5_hyb, om5, s8_5, sig_om5, sig_s8_5, fom5)
    b2_suite["eft_b2_free_8_6"]["b2_l5_post_mean"] = round(float(r5_hyb["mean"][r5_hyb["param_names"].index("b2_4")]), 3)
    b2_suite["eft_b2_free_8_6"]["b2_l5_post_std"] = round(float(r5_hyb["std"][r5_hyb["param_names"].index("b2_4")]), 3)

    # Full nonlinear fits for model changes (b2_zero, l5_b2_zero, 12/12)
    b2_full_configs = [
        ("l5_b2_zero_8_6", "l5_zero", masks5_86),
        ("linear_b2_zero_8_6", "all_zero", masks5_86),
        ("eft_b2_free_12_12", "all_free", masks5_1212),
        ("linear_b2_zero_12_12", "all_zero", masks5_1212),
    ]
    for tag, b2m, m_use in b2_full_configs:
        rb = run_extended_converged_fit(
            eng5, dv5, m_use, cov5_hyb, cfg, rng,
            b2_mode=b2m, ia_mode="nla_const", alpha_mode="fixed",
            max_gn=2, n_steps=20000, init_center=r5_hyb["center"],
        )
        all_rhats.append(rb["rhat_max"])
        rec = _summarize_vs_ref(rb, om5, s8_5, sig_om5, sig_s8_5, fom5)
        if "b2_4" in rb["param_names"]:
            i_b2 = rb["param_names"].index("b2_4")
            rec["b2_l5_post_mean"] = round(float(rb["mean"][i_b2]), 3)
            rec["b2_l5_post_std"] = round(float(rb["std"][i_b2]), 3)
        b2_suite[tag] = rec
        log(
            f"  [b2/scale {tag:24s}] dS8={rec['dS8_over_ref_sigma']:+.3f}s dOm={rec['dOm_over_ref_sigma']:+.3f}s "
            f"FoM={rec['fom_S8_Om']:.0f} rchi2={rec['rchi2']:.3f} rhat={rec['rhat_max']:.4f}",
            t0,
        )

    # Precompute full-vector Jacobian for l5_b2_zero so theta_min scan is fast & exact
    pnames_l5z, pmean_l5z, psig_l5z, lo_l5z, hi_l5z = build_extended_param_spec(eng5, cfg, b2_mode="l5_zero")
    pmean_vec_l5z = np.array([pmean_l5z[p] for p in pnames_l5z], dtype=np.float64)
    prior_iv_l5z = np.array([1.0 / (psig_l5z[p] ** 2) for p in pnames_l5z], dtype=np.float64)
    c_l5z = {k: v for k, v in r5_hyb["center"].items() if k in pmean_l5z}
    t0_l5z, J_l5z, _, _, _, _, _ = build_extended_surrogate_and_fisher(
        eng5, all_t5, np.eye(cov5_hyb.shape[0]), c_l5z, pnames_l5z, psig_l5z
    )

    for th_min in (7.0, 10.0, 15.0, 20.0):
        m_th = make_l5_gt_theta_cut_mask(masks5_86, theta_meas, th_min, 100.0)
        for tag, pn, pmv, piv, blo, bhi, cen, t0u, Ju in [
            (f"l5_gt_thmin_{int(th_min)}_eft", pnames5, pmean_vec5, prior_iv5, lo5, hi5, r5_hyb["center"], t0_all5, J_all5),
            (f"l5_gt_thmin_{int(th_min)}_l5lin", pnames_l5z, pmean_vec_l5z, prior_iv_l5z, lo_l5z, hi_l5z, c_l5z, t0_l5z, J_l5z),
        ]:
            rb = fast_extended_subset_fit(eng5, dv5, m_th, cov5_hyb, cen, t0u, Ju, pn, pmv, piv, blo, bhi, rng)
            if float(rb["rhat_max"]) >= 1.0098:
                rb = fast_extended_subset_fit(eng5, dv5, m_th, cov5_hyb, cen, t0u, Ju, pn, pmv, piv, blo, bhi, rng, n_steps=45000)
            all_rhats.append(float(rb["rhat_max"]))
            rec = _summarize_vs_ref(rb, om5, s8_5, sig_om5, sig_s8_5, fom5)
            b2_suite[tag] = rec
            log(
                f"  [b2/scale {tag:24s}] dS8={rec['dS8_over_ref_sigma']:+.3f}s dOm={rec['dOm_over_ref_sigma']:+.3f}s "
                f"FoM={rec['fom_S8_Om']:.0f} rchi2={rec['rchi2']:.3f} rhat={rec['rhat_max']:.4f}",
                t0,
            )

    # 8. Part 2C: Intrinsic Alignments (NLA vs NLA+eta_IA vs TATT) on BOTH 4-bin & 5-bin hybrid
    ia_suite = {"4bin": {}, "5bin_hybrid": {}}
    for ia_mode in ("nla_const", "nla_z_evol", "tatt_no_eta", "tatt_full"):
        r4_ia = run_extended_converged_fit(
            eng4, dv4, masks4_86, cov4_hyb, cfg, rng,
            b2_mode="all_free", ia_mode=ia_mode, alpha_mode="fixed",
            max_gn=2, n_steps=22000, init_center=r4["center"],
        )
        r5_ia = run_extended_converged_fit(
            eng5, dv5, masks5_86, cov5_hyb, cfg, rng,
            b2_mode="all_free", ia_mode=ia_mode, alpha_mode="fixed",
            max_gn=2, n_steps=22000, init_center=r5_hyb["center"],
        )
        all_rhats += [r4_ia["rhat_max"], r5_ia["rhat_max"]]

        rec4 = _summarize_vs_ref(r4_ia, om4, s8_4, sig_om4, sig_s8_4, fom4)
        rec5 = _summarize_vs_ref(r5_ia, om5, s8_5, sig_om5, sig_s8_5, fom5)
        for p_ia in ("A_IA", "eta_IA", "A2_TATT", "b_TA"):
            if p_ia in r4_ia["param_names"]:
                i4 = r4_ia["param_names"].index(p_ia)
                rec4[f"{p_ia}_mean"] = round(float(r4_ia["mean"][i4]), 3)
                rec4[f"{p_ia}_std"] = round(float(r4_ia["std"][i4]), 3)
            if p_ia in r5_ia["param_names"]:
                i5 = r5_ia["param_names"].index(p_ia)
                rec5[f"{p_ia}_mean"] = round(float(r5_ia["mean"][i5]), 3)
                rec5[f"{p_ia}_std"] = round(float(r5_ia["std"][i5]), 3)

        rec5["fom_gain_vs_4bin_same_ia_pct"] = round(
            100.0 * (float(r5_ia["fom_S8_Om"]) / float(r4_ia["fom_S8_Om"]) - 1.0), 2
        )
        rec5["sigma_Om_gain_vs_4bin_same_ia_pct"] = round(
            100.0 * (1.0 - float(r5_ia["std"][0]) / float(r4_ia["std"][0])), 2
        )
        rec5["sigma_S8_gain_vs_4bin_same_ia_pct"] = round(
            100.0 * (1.0 - float(r5_ia["std"][1]) / float(r4_ia["std"][1])), 2
        )
        ia_suite["4bin"][ia_mode] = rec4
        ia_suite["5bin_hybrid"][ia_mode] = rec5
        log(
            f"  [IA {ia_mode:12s}] 5b dS8={rec5['dS8_over_ref_sigma']:+.3f}s dOm={rec5['dOm_over_ref_sigma']:+.3f}s "
            f"FoM_5b={rec5['fom_S8_Om']:.0f} vs 4b={rec4['fom_S8_Om']:.0f} ({rec5['fom_gain_vs_4bin_same_ia_pct']:+.1f}%) "
            f"rhat=({rec4['rhat_max']:.4f},{rec5['rhat_max']:.4f})",
            t0,
        )

    # 9. Production gates & upgraded frozen hybrid-covariance 5-bin bundle export
    max_loo_s8 = max(abs(v["dS8_sigma_diff"]) for v in loo_hyb.values())
    max_loo_om = max(abs(v["dOm_sigma_diff"]) for v in loo_hyb.values())
    max_loo_hyb = max(max_loo_s8, max_loo_om)
    max_rhat_all = float(max(all_rhats))

    gates = {
        "hybrid_cov_psd": bool(cov5_diag["is_psd"] and cov5_diag["kept_is_psd"]),
        "w_l5_rchi2_lt_2p0": bool(l5_only_hyb["w_l5_rchi2"] < 2.0),
        "gt_l5_rchi2_lt_2p0": bool(l5_only_hyb["gt_l5_rchi2"] < 2.0),
        "max_loo_lt_2p6": bool(max_loo_hyb < 2.6),
        "all_chains_rhat_lt_1p01": bool(max_rhat_all < 1.01),
        "mock_reblind_exact": bool(mock_checks["reblind_alpha_exact_pass"]),
    }
    passes_all = bool(all(gates.values()))

    exported_bundle = None
    if passes_all:
        stem = "unions_3x2pt_frostz_prod_5bin_l5_unwise_bright_hybrid_cov_blinded"
        np.savez_compressed(
            DATA_DIR / f"{stem}.npz",
            xi_p=dv5["xi_p"],
            xi_m=dv5["xi_m"],
            gt=dv5["gt"],
            w=dv5["w"],
            theta_arcmin=theta_meas,
            z_l=eng5.z_l,
            nz_l=eng5.nz_l,
            cov_total=cov5_hyb,
            cov_gaussian=cov5_hyb_out["cov_gaussian"],
            cov_ssc=cov5_hyb_out["cov_ssc"],
            cov_cng=cov5_hyb_out["cov_cng"],
            alpha_mag=np.asarray(alpha_5, dtype=np.float64),
            alpha_mag_sigma=np.asarray(alpha_sig_5, dtype=np.float64),
            dz_sigma=np.asarray(dz_sig_5, dtype=np.float64),
            n_bar_arcmin2=np.asarray(nbar_5, dtype=np.float64),
            area_lens_per_bin_deg2=np.array([area_4bin, area_4bin, area_4bin, area_4bin, area_l5], dtype=np.float64),
            area_cs_deg2=np.float64(area_cs),
        )
        (DATA_DIR / f"{stem}.stamp.json").write_text(json.dumps(st5, indent=2))
        meta_out = {
            "scheme": prod5_meta["scheme"],
            "covariance_model": "exact_hybrid_footprint_gaussian_ssc_cng",
            "n_bins": 5,
            "area_cs_deg2": round(area_cs, 3),
            "area_lens_per_bin_deg2": [round(area_4bin, 3)] * 4 + [round(area_l5, 3)],
            "area_gt_per_bin_deg2": [round(min(area_cs, area_4bin), 3)] * 4 + [round(min(area_cs, area_l5), 3)],
            "n_bar_arcmin2": [round(x, 5) for x in nbar_5],
            "z_means_som_deep": [round(float(x), 5) for x in eng5.lens_meta["z_means"]],
            "dz_sigma_total": [round(x, 5) for x in dz_sig_5],
            "alpha_mag_flux": [round(x, 5) for x in alpha_5],
            "alpha_mag_sigma": [round(x, 5) for x in alpha_sig_5],
            "b1_fid": [round(float(x), 4) for x in b1_5],
            "blind_id": st5["BLIND_ID"],
            "blind_sha256": st5["BLIND_SHA256"],
            "blind_mode": st5["BLIND_MODE"],
            "data_npz": str(DATA_DIR / f"{stem}.npz"),
        }
        (DATA_DIR / f"{stem}.json").write_text(json.dumps(meta_out, indent=2))
        exported_bundle = str(DATA_DIR / f"{stem}.npz")
        log(f"EXPORTED upgraded frozen hybrid-cov 5-bin bundle -> {exported_bundle}", t0)

    # 10. Save strictly zero-centered summary JSON (ZERO unshifted cosmology!)
    out = {
        "blinding": {
            "blind_id": st5["BLIND_ID"],
            "blind_sha256": st5["BLIND_SHA256"],
            "blind_mode": st5["BLIND_MODE"],
            "zero_centered_only": True,
            "mock_verification": mock_checks,
        },
        "hybrid_covariance_diagnostics": cov5_diag,
        "baseline_comparison": {
            "4bin_opt_strat_q70": {
                "area_opt_deg2": round(area_4bin, 2),
                "area_cs_deg2": round(area_cs, 2),
                "sigma_S8": round(sig_s8_4, 4),
                "sigma_Om": round(sig_om4, 4),
                "fom_S8_Om": round(fom4, 1),
                "rchi2": round(float(r4["rchi2"]), 3),
                "pte": round(float(r4["pte_analytic"]), 4),
                "rhat_max": round(float(r4["rhat_max"]), 4),
            },
            "5bin_w5_common_3073": {
                **_summarize_vs_ref(r5_common, om4, s8_4, sig_om4, sig_s8_4, fom4),
                "sigma_S8_tightening_pct_vs_4bin": round(100.0 * (1.0 - float(r5_common["std"][1]) / sig_s8_4), 2),
                "sigma_Om_tightening_pct_vs_4bin": round(100.0 * (1.0 - float(r5_common["std"][0]) / sig_om4), 2),
            },
            "5bin_w6_hybrid_exact": {
                **_summarize_vs_ref(r5_hyb, om4, s8_4, sig_om4, sig_s8_4, fom4),
                "sigma_S8_tightening_pct_vs_4bin": round(100.0 * (1.0 - sig_s8_5 / sig_s8_4), 2),
                "sigma_Om_tightening_pct_vs_4bin": round(100.0 * (1.0 - sig_om5 / sig_om4), 2),
                "fom_gain_pct_vs_w5_common": round(100.0 * (fom5 / float(r5_common["fom_S8_Om"]) - 1.0), 2),
                "l5_only_chi2": l5_only_hyb,
                "probes": probes5_hyb,
            },
        },
        "loo_9bin_hybrid": loo_hyb,
        "max_abs_loo_sigma": round(max_loo_hyb, 3),
        "magnification_stress_test": mag_suite,
        "b2_and_scale_cut_stress_test": b2_suite,
        "ia_stress_test": ia_suite,
        "production_gates": gates,
        "passes_all_gates": passes_all,
        "max_rhat_all_chains": round(max_rhat_all, 4),
        "n_chains_total": int(len(all_rhats)),
        "exported_hybrid_bundle": exported_bundle,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = DATA_DIR / "wave13_l5_bright_stress_and_hybrid_closure.json"
    out_path.write_text(json.dumps(out, indent=2))
    log(
        f"DONE! Saved {out_path} | passes_all_gates={passes_all} | "
        f"{len(all_rhats)} chains max_rhat={max_rhat_all:.4f} | max|LOO|={max_loo_hyb:.3f}s",
        t0,
    )


if __name__ == "__main__":
    main()
