#!/usr/bin/env python3
"""River 4 Wave 9 (Part 1): Cheap-First MAP & Profile-Likelihood Forensics of LSx 3D k_max Shift.

Diagnoses Wave 8's open +1.89 sigma LSx 3D k_max=0.15 vs 0.20 h/Mpc Omega_m shift using fast
exact-nonlinear Gauss-Newton MAP, Fisher eigen-decomposition, and 1D profile-likelihood scans
(seconds per configuration, < 5 core-hours total) BEFORE running any MCMC chains:
  1. Fine k_max ladder: k_max in {0.10, 0.12, 0.15, 0.175, 0.20, 0.22} h/Mpc on LSx 3D alone
     and Joint LSx 3D + UNIONS 3x2pt (opt_4bin_strat_q70, window_coupled_rebin3 + nbody_ssc).
  2. Multipole split: P_0 (monopole-only) vs P_0 + P_2 (monopole+quadrupole) across the k_max
     ladder, plus redshift-slice split (z1_mid vs z2_high) at k_max=0.15 vs 0.20.
  3. EFT counterterm / stochastic prior sensitivity (`w8_wide`, `phys_mod`, `phys_tight`,
     `zero_ct_a2`), nuisance Fisher eigen-decomposition (isolating Wave 8's rhat=2.265 ridge),
     exact 1D profile-likelihood scans Delta-chi2(Delta-Omega_m), and blinded residual spectra.

HARD BLINDING WALL:
  - Enforces `require_blind_stamp` and SHA256 parity across 2D and 3D.
  - NEVER prints, logs, returns, or writes absolute real-data (Omega_m, S_8, sigma_8).
  - Every reported cosmology coordinate is strictly zero-centered relative to the fiducial
    Joint k_max=0.20 MAP (|ref_dOm| < 1e-12, |ref_dS8| < 1e-12).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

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

from blinding import apply_blind_3d_consistent, require_blind_stamp  # noqa: E402
from cov_3d_2d_crosscov import (  # noqa: E402
    R3W7_NBODY_NONLINEAR_BOOST,
    UNIONS_LSX_OVERLAP_DEG2,
    Calibrated3DBlock,
    assemble_joint_2d3d_covariance,
    build_2d_3d_crosscov_block,
    build_3d_calibrated_block,
)
from exact_nonlinear_sampler import (  # noqa: E402
    build_jit_3d_exact_and_grad_predictors,
)
from theory_3x2pt import load_analysis_config  # noqa: E402
from wave5_frostz_closure import log  # noqa: E402
from wave7_lsx3d_joint_validation import (  # noqa: E402
    LSx3DForwardModel,
    load_lsx3d_blocks,
)
from wave8_nonlinear_3d_joint_validation import _build_2d_bundle  # noqa: E402

# EFT nuisance prior presets for 3D LSx (per-slice higher-order & per-block radial smearing)
EFT_PRIOR_PRESETS: dict[str, dict[str, tuple[float, float, float]]] = {
    # (sigma, lo, hi)
    "w8_wide": {
        "b2": (4.0, -8.0, 8.0),
        "c0": (50.0, -150.0, 150.0),
        "c2": (50.0, -150.0, 150.0),
        "a0": (2.0, -5.0, 5.0),
        "a2": (50.0, -150.0, 150.0),
        "sr": (30.0, 5.0, 80.0),
    },
    "phys_mod": {
        "b2": (2.0, -6.0, 6.0),
        "c0": (15.0, -60.0, 60.0),
        "c2": (15.0, -60.0, 60.0),
        "a0": (1.0, -3.0, 3.0),
        "a2": (10.0, -40.0, 40.0),
        "sr": (15.0, 5.0, 70.0),
    },
    "phys_tight": {
        "b2": (1.5, -5.0, 5.0),
        "c0": (10.0, -40.0, 40.0),
        "c2": (10.0, -40.0, 40.0),
        "a0": (0.5, -2.0, 2.0),
        "a2": (5.0, -25.0, 25.0),
        "sr": (10.0, 5.0, 65.0),
    },
    "zero_ct_a2": {
        "b2": (2.0, -6.0, 6.0),
        "c0": (1e-3, -0.05, 0.05),
        "c2": (1e-3, -0.05, 0.05),
        "a0": (1.0, -3.0, 3.0),
        "a2": (1e-3, -0.05, 0.05),
        "sr": (15.0, 5.0, 70.0),
    },
}


def apply_eft_prior_preset(
    pnames: list[str],
    pmean: dict[str, float],
    psig: dict[str, float],
    lo: np.ndarray,
    hi: np.ndarray,
    preset_name: str,
    ells_fit: tuple[int, ...] = (0, 2),
) -> tuple[dict[str, float], dict[str, float], np.ndarray, np.ndarray]:
    """Apply an EFT prior preset to 3D nuisance parameters (returning copies).

    When `ells_fit == (0,)` (monopole-only), weakly-coupled quadrupole parameters
    `c2_3d_*` and `a2_3d_*` are tightened to `sigma = 1e-2` around 0 so they do not
    introduce singular directions in the Fisher matrix.
    """
    if preset_name not in EFT_PRIOR_PRESETS:
        raise ValueError(f"Unknown EFT prior preset: {preset_name}")
    preset = EFT_PRIOR_PRESETS[preset_name]
    pm = dict(pmean)
    ps = dict(psig)
    lo_out = lo.copy()
    hi_out = hi.copy()
    has_p2 = 2 in ells_fit

    for i, nm in enumerate(pnames):
        for prefix in ("b2", "c0", "c2", "a0", "a2", "sr"):
            if nm.startswith(f"{prefix}_3d_"):
                sig_v, lo_v, hi_v = preset[prefix]
                if (not has_p2) and prefix in ("c2", "a2"):
                    sig_v, lo_v, hi_v = 1e-2, -0.1, 0.1
                ps[nm] = float(sig_v)
                lo_out[i] = float(lo_v)
                hi_out[i] = float(hi_v)
                if prefix != "sr":
                    pm[nm] = 0.0
                break
    return pm, ps, lo_out, hi_out


def build_3d_bundle_flex(
    cfg: dict,
    *,
    cov_mode: str = "window_coupled_rebin3",
    k_max: float = 0.20,
    ells_fit: tuple[int, ...] = (0, 2),
    slices: tuple[str, ...] = ("z1_mid", "z2_high"),
    prior_preset: str = "w8_wide",
    stratified: bool = True,
    weight_tag: str = "r2",
    photoz_model: str = "lorentzian",
    include_ssc: bool = True,
    throwaway_point: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Build strictly blinded LSx 3D bundle supporting arbitrary (k_max, ells_fit, slices, prior_preset)."""
    fid = cfg["fiducial_cosmology"]
    om_fid, s8_fid = float(fid["omega_m"]), float(fid["S_8"])
    base_blocks = load_lsx3d_blocks(
        stratified=stratified,
        slices=slices,
        weight_tag=weight_tag,
        k_max=k_max,
        ells_fit=ells_fit,
    )
    mod_3d_ref = LSx3DForwardModel(base_blocks, cfg, photoz_model=photoz_model)

    y_raw_unrebin = mod_3d_ref.raw_data_vector()
    y_b_unrebin, stamp_3d = apply_blind_3d_consistent(
        y_raw_unrebin,
        mod_3d_ref.predict_fiducial_nuis,
        om_fid,
        s8_fid,
        throwaway_point=throwaway_point,
    )
    require_blind_stamp(stamp_3d)

    cal_blocks: list[Calibrated3DBlock] = []
    y_3d_parts: list[np.ndarray] = []
    off = 0
    for b in base_blocks:
        m = len(b.y_raw)
        yb_blk = y_b_unrebin[off : off + m]
        off += m
        cb = build_3d_calibrated_block(b, cov_mode=cov_mode, include_ssc=include_ssc)
        cal_blocks.append(cb)
        y_3d_parts.append(cb.rebin_mat @ yb_blk if cb.rebin_mat is not None else yb_blk)

    y_3d = np.concatenate(y_3d_parts)
    n_tot = len(y_3d)
    C_3d = np.zeros((n_tot, n_tot), dtype=np.float64)
    C_inv_3d = np.zeros((n_tot, n_tot), dtype=np.float64)
    off = 0
    for cb in cal_blocks:
        m = len(cb.y_raw)
        C_3d[off : off + m, off : off + m] = cb.cov
        C_inv_3d[off : off + m, off : off + m] = cb.cov_inv
        off += m

    pnames_nuis, pmean_nuis, psig_nuis, lo_nuis, hi_nuis = mod_3d_ref.build_param_spec()
    pmean_nuis, psig_nuis, lo_nuis, hi_nuis = apply_eft_prior_preset(
        pnames_nuis, pmean_nuis, psig_nuis, lo_nuis, hi_nuis,
        preset_name=prior_preset, ells_fit=ells_fit,
    )
    pnames_3d = ["omega_m", "S_8"] + pnames_nuis
    pmean_3d = {"omega_m": om_fid, "S_8": s8_fid, **pmean_nuis}
    psig_3d = {"omega_m": 0.5, "S_8": 0.5, **psig_nuis}
    lo_3d = np.concatenate([[0.15, 0.50], lo_nuis])
    hi_3d = np.concatenate([[0.55, 1.15], hi_nuis])

    pred_3d_jit, make_grad_3d = build_jit_3d_exact_and_grad_predictors(
        cal_blocks, pnames_3d, cfg, photoz_model=photoz_model
    )
    return {
        "cov_mode": cov_mode,
        "k_max": float(k_max),
        "k_eff_max": float(cal_blocks[0].k_eff[-1]),
        "ells_fit": list(ells_fit),
        "slices": list(slices),
        "prior_preset": prior_preset,
        "stamp": stamp_3d,
        "cal_blocks": cal_blocks,
        "y_3d": y_3d,
        "C_3d": C_3d,
        "C_inv_3d": C_inv_3d,
        "pnames_3d": pnames_3d,
        "pmean_3d": pmean_3d,
        "psig_3d": psig_3d,
        "lo_3d": lo_3d,
        "hi_3d": hi_3d,
        "pnames_3d_nuis": pnames_nuis,
        "pmean_3d_nuis": pmean_nuis,
        "psig_3d_nuis": psig_nuis,
        "lo_3d_nuis": lo_nuis,
        "hi_3d_nuis": hi_nuis,
        "pred_3d_jit": pred_3d_jit,
        "make_grad_3d": make_grad_3d,
    }


def solve_exact_map_and_fisher(
    y_obs: np.ndarray,
    C_inv: np.ndarray,
    predict_jax,
    pnames: list[str],
    p_mean: dict[str, float],
    p_sig: dict[str, float],
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    init_center: dict[str, float] | None = None,
    fixed_params: dict[str, float] | None = None,
    n_gn: int = 8,
) -> dict[str, Any]:
    """Fast exact nonlinear Gauss-Newton / Levenberg-Marquardt MAP + Fisher covariance.

    Optionally holds `fixed_params` constant (for exact 1D profile-likelihood scans).
    """
    n_dim = len(pnames)
    pmean_vec = np.array([p_mean[p] for p in pnames], dtype=np.float64)
    prior_iv = np.array([1.0 / (p_sig[p] ** 2) for p in pnames], dtype=np.float64)
    lo_np = np.asarray(lo, dtype=np.float64)
    hi_np = np.asarray(hi, dtype=np.float64)

    fixed_mask = np.zeros(n_dim, dtype=bool)
    th_c = pmean_vec.copy()
    if init_center is not None:
        for i, p in enumerate(pnames):
            if p in init_center:
                th_c[i] = float(np.clip(init_center[p], lo_np[i] + 1e-6, hi_np[i] - 1e-6))
    if fixed_params is not None:
        for i, p in enumerate(pnames):
            if p in fixed_params:
                fixed_mask[i] = True
                th_c[i] = float(np.clip(fixed_params[p], lo_np[i] + 1e-6, hi_np[i] - 1e-6))

    free_idx = np.flatnonzero(~fixed_mask)
    n_free = len(free_idx)

    step_vec = np.array(
        [
            0.002
            if p in ("omega_m", "S_8")
            else (
                0.001
                if (p.startswith("dz_") or p.startswith("m_"))
                else (
                    0.5
                    if (p.startswith("c0_3d_") or p.startswith("c2_3d_") or p.startswith("a2_3d_"))
                    else (0.2 if p.startswith("sr_3d_") else 0.005)
                )
            )
            for p in pnames
        ],
        dtype=np.float64,
    )
    # Cap finite-difference step to 1/4 of prior width for tightly fixed nuisances
    step_vec = np.minimum(step_vec, 0.25 * np.array([p_sig[p] for p in pnames], dtype=np.float64))
    step_vec = np.maximum(step_vec, 1e-5)

    _vmap_predict = jax.jit(jax.vmap(predict_jax))

    def _eval_obj(theta_vec: np.ndarray) -> tuple[float, float, np.ndarray]:
        pred = np.asarray(predict_jax(jnp.asarray(theta_vec)), dtype=np.float64)
        r = y_obs - pred
        c2_d = float(r @ C_inv @ r)
        c2_p = float(np.sum(prior_iv * ((theta_vec - pmean_vec) ** 2)))
        return c2_d + c2_p, c2_d, pred

    def _eval_jac(theta_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t0_v = np.asarray(predict_jax(jnp.asarray(theta_vec)), dtype=np.float64)
        hi_pts = np.repeat(theta_vec[None, :], n_free, axis=0)
        lo_pts = np.repeat(theta_vec[None, :], n_free, axis=0)
        dp = np.zeros(n_free, dtype=np.float64)
        for j, i in enumerate(free_idx):
            hi_pts[j, i] = min(theta_vec[i] + step_vec[i], hi_np[i] - 1e-7)
            lo_pts[j, i] = max(theta_vec[i] - step_vec[i], lo_np[i] + 1e-7)
            dp[j] = max(hi_pts[j, i] - lo_pts[j, i], 1e-10)
        pts_all = np.vstack([hi_pts, lo_pts])
        outs = []
        bs = 16
        for s in range(0, len(pts_all), bs):
            outs.append(np.asarray(_vmap_predict(jnp.asarray(pts_all[s : s + bs])), dtype=np.float64))
        pred_all = np.vstack(outs)
        J_free = ((pred_all[:n_free] - pred_all[n_free:]) / dp[:, None]).T
        return t0_v, J_free

    t0_k, J_free = _eval_jac(th_c)
    obj_cur, chi2_cur, _ = _eval_obj(th_c)
    for it in range(max(n_gn, 1)):
        r0 = y_obs - t0_k
        F_free = J_free.T @ C_inv @ J_free + np.diag(prior_iv[free_idx])
        rhs = J_free.T @ C_inv @ r0 + prior_iv[free_idx] * (pmean_vec[free_idx] - th_c[free_idx])
        s_scale = 1.0 / np.sqrt(np.maximum(np.diag(F_free), 1e-12))
        F_norm = 0.5 * (
            (F_free * s_scale[:, None]) * s_scale[None, :]
            + ((F_free * s_scale[:, None]) * s_scale[None, :]).T
        )
        rhs_norm = s_scale * rhs
        accepted = False
        for damp in (1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0):
            dth_f = s_scale * np.linalg.solve(F_norm + damp * np.eye(n_free), rhs_norm)
            for alpha in (1.0, 0.5, 0.25, 0.1, 0.03):
                cand = th_c.copy()
                cand[free_idx] = np.clip(
                    th_c[free_idx] + alpha * dth_f,
                    lo_np[free_idx] + 1e-6,
                    hi_np[free_idx] - 1e-6,
                )
                obj_c, chi2_c, pred_c = _eval_obj(cand)
                if obj_c <= obj_cur - 1e-6:
                    th_c = cand
                    obj_cur = obj_c
                    chi2_cur = chi2_c
                    accepted = True
                    break
            if accepted:
                break
        prev_obj = obj_cur
        t0_k, J_free = _eval_jac(th_c)
        obj_cur, chi2_cur, _ = _eval_obj(th_c)
        if (not accepted) or (abs(prev_obj - obj_cur) < 1e-4 and it >= 1):
            break

    F_data_free = J_free.T @ C_inv @ J_free
    F_tot_free = 0.5 * ((F_data_free + np.diag(prior_iv[free_idx])) + (F_data_free + np.diag(prior_iv[free_idx])).T)
    P_cov_free = np.linalg.inv(F_tot_free)
    P_cov_free = 0.5 * (P_cov_free + P_cov_free.T)
    n_eff = float(np.trace(P_cov_free @ F_data_free))
    dof_eff = float(len(y_obs) - n_eff)

    # Full-size covariance (0 on fixed rows/cols)
    P_cov = np.zeros((n_dim, n_dim), dtype=np.float64)
    P_cov[np.ix_(free_idx, free_idx)] = P_cov_free
    F_data = np.zeros((n_dim, n_dim), dtype=np.float64)
    F_data[np.ix_(free_idx, free_idx)] = F_data_free

    cov_cosmo = P_cov[:2, :2]
    fom_fisher = (
        float(1.0 / np.sqrt(max(float(np.linalg.det(cov_cosmo)), 1e-24)))
        if (not fixed_mask[0] and not fixed_mask[1])
        else 0.0
    )

    return {
        "pnames": pnames,
        "th_map": th_c,
        "center": dict(zip(pnames, th_c.tolist())),
        "pred_map": t0_k,
        "obj_map": float(obj_cur),
        "chi2_map": float(chi2_cur),
        "chi2_prior": float(obj_cur - chi2_cur),
        "n_pts": int(len(y_obs)),
        "n_eff": n_eff,
        "dof_eff": dof_eff,
        "rchi2": float(chi2_cur / max(dof_eff, 1.0)),
        "pte": float(chi2_dist.sf(chi2_cur, max(dof_eff, 1.0))),
        "P_cov": P_cov,
        "F_data": F_data,
        "sigma_Om": float(np.sqrt(max(P_cov[0, 0], 0.0))),
        "sigma_S8": float(np.sqrt(max(P_cov[1, 1], 0.0))),
        "fom_fisher": fom_fisher,
    }


def analyze_eft_nuisance_eigenmodes(res: dict[str, Any], psig: dict[str, float]) -> dict[str, Any]:
    """Eigen-decompose the 3D EFT nuisance sub-block (in prior-whitened coordinates)."""
    pnames = res["pnames"]
    eft_idx = [i for i, p in enumerate(pnames) if "_3d_" in p]
    eft_names = [pnames[i] for i in eft_idx]
    F_sub = res["F_data"][np.ix_(eft_idx, eft_idx)]
    P_sub = res["P_cov"][np.ix_(eft_idx, eft_idx)]
    sigs = np.array([psig[p] for p in eft_names], dtype=np.float64)

    # Prior-whitened data Fisher: F_tilde = S F_data S (eigenvalue = (sigma_prior / sigma_data)^2)
    F_tilde = (F_sub * sigs[:, None]) * sigs[None, :]
    F_tilde = 0.5 * (F_tilde + F_tilde.T)
    evals, evecs = np.linalg.eigh(F_tilde)

    # Per-parameter constraint fraction: 1 - Var_post / Var_prior
    per_param = {}
    for j, nm in enumerate(eft_names):
        s_post = float(np.sqrt(max(P_sub[j, j], 0.0)))
        s_pr = float(sigs[j])
        frac = max(0.0, 1.0 - (s_post / max(s_pr, 1e-12)) ** 2)
        per_param[nm] = {
            "map_val": round(float(res["center"][nm]), 3),
            "sigma_prior": round(s_pr, 3),
            "sigma_post_fisher": round(s_post, 3),
            "data_constraint_frac": round(frac, 4),
        }

    # Report the 6 weakest (most prior-dominated / degenerate) eigenmodes
    weak_modes = []
    for k in range(min(6, len(evals))):
        v = evecs[:, k]
        top_j = np.argsort(np.abs(v))[::-1][:3]
        comps = {eft_names[j]: round(float(v[j]), 3) for j in top_j if abs(v[j]) >= 0.15}
        weak_modes.append(
            {
                "mode_idx": int(k),
                "data_snr2_eig": round(float(evals[k]), 5),
                "top_loadings": comps,
            }
        )
    return {
        "n_eft_nuis": len(eft_names),
        "n_eff_eft_only": round(float(np.sum(evals / (1.0 + evals))), 2),
        "min_data_snr2_eig": round(float(evals[0]), 6),
        "max_data_snr2_eig": round(float(evals[-1]), 2),
        "weakest_modes": weak_modes,
        "per_param": per_param,
    }


def make_joint_problem(
    b2d: dict[str, Any],
    b3d: dict[str, Any],
    cfg: dict,
    crosscov_mode: str = "nbody_ssc",
) -> dict[str, Any]:
    """Assemble Joint 2D + 3D data vector, inverse covariance, and exact JIT predictor."""
    pnames_j = b2d["pnames_2d"] + b3d["pnames_3d_nuis"]
    pmean_j = {**b2d["pmean_2d"], **b3d["pmean_3d_nuis"]}
    psig_j = {**b2d["psig_2d"], **b3d["psig_3d_nuis"]}
    lo_j = np.concatenate([b2d["lo_2d"], b3d["lo_3d_nuis"]])
    hi_j = np.concatenate([b2d["hi_2d"], b3d["hi_3d_nuis"]])
    y_j = np.concatenate([b2d["y_2d"], b3d["y_3d"]])

    C_23 = None
    if crosscov_mode == "nbody_ssc":
        C_23, _ = build_2d_3d_crosscov_block(
            b2d["eng_lsx"], b2d["eng_fr"], b2d["cov2d_info"], b2d["keep_2d"],
            b3d["cal_blocks"], cfg,
            area_overlap_deg2=UNIONS_LSX_OVERLAP_DEG2,
            nbody_nl_boost=R3W7_NBODY_NONLINEAR_BOOST,
            include_ssc=True,
        )
    _, C_inv_j, cov_diag = assemble_joint_2d3d_covariance(b2d["C_2d"], b3d["C_3d"], C_23, lw_2d_lam=0.02)
    pred_2d_j = b2d["pred_2d_jit"]
    pred_3d_j, _ = build_jit_3d_exact_and_grad_predictors(b3d["cal_blocks"], pnames_j, cfg, photoz_model="lorentzian")

    @jax.jit
    def pred_j_jit(theta: jax.Array) -> jax.Array:
        return jnp.concatenate([pred_2d_j(theta), pred_3d_j(theta)])

    return {
        "y_j": y_j,
        "C_inv_j": C_inv_j,
        "cov_diag": cov_diag,
        "pnames_j": pnames_j,
        "pmean_j": pmean_j,
        "psig_j": psig_j,
        "lo_j": lo_j,
        "hi_j": hi_j,
        "pred_j_jit": pred_j_jit,
    }


def compute_blinded_3d_residuals(b3d: dict[str, Any], pred_3d: np.ndarray) -> dict[str, Any]:
    """Compute tier-averaged whitened P_0(k) and P_2(k) residuals (strictly blinded, no cosmo)."""
    y = b3d["y_3d"]
    off = 0
    by_slice: dict[str, dict[str, list[np.ndarray]]] = {}
    k_by_slice: dict[str, list[float]] = {}
    for cb in b3d["cal_blocks"]:
        m = len(cb.y_raw)
        n_ells = len(cb.base.sel_rows)
        n_k = len(cb.k_eff)
        res_blk = y[off : off + m] - pred_3d[off : off + m]
        sd_blk = np.sqrt(np.maximum(np.diag(cb.cov), 1e-30))
        z_blk = res_blk / sd_blk
        off += m
        sl = cb.base.slice_name
        k_by_slice[sl] = [round(float(x), 5) for x in cb.k_eff]
        by_slice.setdefault(sl, {"z_p0": [], "z_p2": [], "chi2_blk": []})
        by_slice[sl]["z_p0"].append(z_blk[:n_k])
        if n_ells > 1:
            by_slice[sl]["z_p2"].append(z_blk[n_k : 2 * n_k])
        by_slice[sl]["chi2_blk"].append(float(res_blk @ cb.cov_inv @ res_blk))

    out: dict[str, Any] = {}
    for sl, d in by_slice.items():
        # Average whitened residuals across the 3 equal-area tiers (sqrt(3) SNR boost)
        z_p0_mean = np.mean(np.vstack(d["z_p0"]), axis=0) * np.sqrt(len(d["z_p0"]))
        entry: dict[str, Any] = {
            "k_eff": k_by_slice[sl],
            "p0_tier_combined_pull": [round(float(x), 3) for x in z_p0_mean],
            "chi2_by_tier": [round(x, 2) for x in d["chi2_blk"]],
        }
        if d["z_p2"]:
            z_p2_mean = np.mean(np.vstack(d["z_p2"]), axis=0) * np.sqrt(len(d["z_p2"]))
            entry["p2_tier_combined_pull"] = [round(float(x), 3) for x in z_p2_mean]
        out[sl] = entry
    return out


def run_forensics() -> dict[str, Any]:
    t0 = time.time()
    cfg = load_analysis_config()
    log("=== River 4 Wave 9: Cheap-First k_max & Multipole Forensics ===", t0)

    # Load settled 4-bin opt_4bin_strat_q70 2D bundle
    b2d = _build_2d_bundle(cfg, frostz_variant="opt_4bin_strat_q70")
    stamp = b2d["stamp"]

    # 0) Reference MAP: Joint opt_4bin_strat_q70 + LSx 3D (P0+P2, k_max=0.20, w8_wide, nbody_ssc)
    log("  [Ref] Solving fiducial Joint (opt_4bin + LSx 3D P0+P2, k_max=0.20, w8_wide) MAP...", t0)
    b3d_ref = build_3d_bundle_flex(cfg, k_max=0.20, ells_fit=(0, 2), prior_preset="w8_wide")
    if b3d_ref["stamp"]["BLIND_SHA256"] != stamp["BLIND_SHA256"]:
        raise RuntimeError("Blind SHA256 mismatch between 2D and 3D!")
    jp_ref = make_joint_problem(b2d, b3d_ref, cfg, crosscov_mode="nbody_ssc")
    res_ref = solve_exact_map_and_fisher(
        jp_ref["y_j"], jp_ref["C_inv_j"], jp_ref["pred_j_jit"],
        jp_ref["pnames_j"], jp_ref["pmean_j"], jp_ref["psig_j"], jp_ref["lo_j"], jp_ref["hi_j"],
        n_gn=12,
    )
    om_ref = float(res_ref["th_map"][0])
    s8_ref = float(res_ref["th_map"][1])
    sig_om_ref = float(res_ref["sigma_Om"])
    sig_s8_ref = float(res_ref["sigma_S8"])
    log(
        f"    Ref Joint MAP converged: rchi2={res_ref['rchi2']:.3f} (p={res_ref['pte']:.4f}) "
        f"sig_F(Om)={sig_om_ref:.4f} sig_F(S8)={sig_s8_ref:.4f} FoM_F={res_ref['fom_fisher']:.0f}",
        t0,
    )

    def _pack_zero_centered(res: dict[str, Any], extra: dict[str, Any] | None = None) -> dict[str, Any]:
        dOm = float(res["th_map"][0] - om_ref)
        dS8 = float(res["th_map"][1] - s8_ref)
        sig_om = float(res["sigma_Om"])
        sig_s8 = float(res["sigma_S8"])
        sig_diff_nested = float(np.sqrt(max(sig_om**2 - sig_om_ref**2, 0.0)))
        out = {
            "dOm_map": round(dOm, 5),
            "dS8_map": round(dS8, 5),
            "dOm_sigma_ref": round(dOm / max(sig_om_ref, 1e-8), 3),
            "dS8_sigma_ref": round(dS8 / max(sig_s8_ref, 1e-8), 3),
            "dOm_sigma_nested_exp": round(dOm / sig_diff_nested, 3) if sig_diff_nested > 1e-5 else None,
            "sigma_Om_fisher": round(sig_om, 5),
            "sigma_S8_fisher": round(sig_s8, 5),
            "fom_fisher": round(float(res["fom_fisher"]), 1),
            "chi2_map": round(float(res["chi2_map"]), 2),
            "chi2_prior": round(float(res["chi2_prior"]), 2),
            "n_pts": int(res["n_pts"]),
            "n_eff": round(float(res["n_eff"]), 1),
            "dof_eff": round(float(res["dof_eff"]), 1),
            "rchi2": round(float(res["rchi2"]), 3),
            "pte": round(float(res["pte"]), 4),
        }
        if extra:
            out.update(extra)
        return out

    # 1) Fine k_max ladder x Multipole split (P0+P2 vs P0-only) on 3D-alone & Joint
    k_ladder = [0.10, 0.12, 0.15, 0.175, 0.20, 0.22]
    ladder_3d_p02: dict[str, Any] = {}
    ladder_jt_p02: dict[str, Any] = {}
    ladder_3d_p0: dict[str, Any] = {}
    ladder_jt_p0: dict[str, Any] = {}
    residuals_out: dict[str, Any] = {}

    for ells_label, ells_tup, d3d, djt in [
        ("P0+P2", (0, 2), ladder_3d_p02, ladder_jt_p02),
        ("P0_only", (0,), ladder_3d_p0, ladder_jt_p0),
    ]:
        log(f"--- k_max ladder ({ells_label}) ---", t0)
        for km in k_ladder:
            kkey = f"k{km:.3f}".replace(".", "p")
            b3 = build_3d_bundle_flex(cfg, k_max=km, ells_fit=ells_tup, prior_preset="w8_wide")
            r3 = solve_exact_map_and_fisher(
                b3["y_3d"], b3["C_inv_3d"], b3["pred_3d_jit"],
                b3["pnames_3d"], b3["pmean_3d"], b3["psig_3d"], b3["lo_3d"], b3["hi_3d"],
                init_center=(
                    {k: v for k, v in res_ref["center"].items() if k in b3["pnames_3d"]}
                    if ells_tup == (0, 2)
                    else None
                ),
                n_gn=10,
            )
            if ells_tup == (0, 2) and abs(km - 0.20) < 1e-6:
                rj = res_ref
            else:
                jp = make_joint_problem(b2d, b3, cfg, crosscov_mode="nbody_ssc")
                rj = solve_exact_map_and_fisher(
                    jp["y_j"], jp["C_inv_j"], jp["pred_j_jit"],
                    jp["pnames_j"], jp["pmean_j"], jp["psig_j"], jp["lo_j"], jp["hi_j"],
                    init_center=res_ref["center"],
                    n_gn=10,
                )
            extra = {"k_max": km, "k_eff_max": round(b3["k_eff_max"], 4), "ells_fit": list(ells_tup)}
            d3d[kkey] = _pack_zero_centered(r3, extra)
            djt[kkey] = _pack_zero_centered(rj, extra)
            log(
                f"  [{ells_label:7s} k<={km:5.3f} (keff<={b3['k_eff_max']:.3f})] "
                f"3D: dOm={d3d[kkey]['dOm_map']:+.4f} ({d3d[kkey]['dOm_sigma_ref']:+.2f}s_ref) rchi2={d3d[kkey]['rchi2']:.3f} | "
                f"JT: dOm={djt[kkey]['dOm_map']:+.4f} ({djt[kkey]['dOm_sigma_ref']:+.2f}s_ref) dS8={djt[kkey]['dS8_sigma_ref']:+.2f}s rchi2={djt[kkey]['rchi2']:.3f}",
                t0,
            )
            if ells_tup == (0, 2) and km in (0.15, 0.20, 0.22):
                pred_3d_at_jt = rj["pred_map"][len(b2d["y_2d"]) :]
                residuals_out[f"joint_p02_{kkey}"] = compute_blinded_3d_residuals(b3, pred_3d_at_jt)

    # 2) Redshift-slice split (z1_mid vs z2_high) at k_max=0.15 vs 0.20
    log("--- Redshift-slice split (z1_mid vs z2_high) ---", t0)
    slice_split: dict[str, Any] = {}
    for sl in ("z1_mid", "z2_high"):
        slice_split[sl] = {}
        for km in (0.15, 0.20):
            kkey = f"k{km:.3f}".replace(".", "p")
            b3 = build_3d_bundle_flex(cfg, k_max=km, ells_fit=(0, 2), slices=(sl,), prior_preset="w8_wide")
            jp = make_joint_problem(b2d, b3, cfg, crosscov_mode="nbody_ssc")
            rj = solve_exact_map_and_fisher(
                jp["y_j"], jp["C_inv_j"], jp["pred_j_jit"],
                jp["pnames_j"], jp["pmean_j"], jp["psig_j"], jp["lo_j"], jp["hi_j"],
                init_center={k: v for k, v in res_ref["center"].items() if k in jp["pnames_j"]},
                n_gn=8,
            )
            slice_split[sl][kkey] = _pack_zero_centered(rj, {"slice": sl, "k_max": km})
        d_sl = slice_split[sl]["k0p150"]["dOm_map"] - slice_split[sl]["k0p200"]["dOm_map"]
        slice_split[sl]["shift_k015_minus_k020_dOm"] = round(d_sl, 5)
        slice_split[sl]["shift_k015_minus_k020_sigma_ref"] = round(d_sl / sig_om_ref, 3)
        log(
            f"  [slice={sl:7s}] k015-k020 dOm={d_sl:+.5f} ({d_sl / sig_om_ref:+.2f} sigma_ref)",
            t0,
        )

    # 3) EFT prior sensitivity & Fisher eigen-decomposition at k_max=0.15 vs 0.20
    log("--- EFT prior sensitivity & nuisance eigenmode forensics ---", t0)
    eft_prior_scan: dict[str, Any] = {}
    eft_eigenmodes: dict[str, Any] = {}
    for preset in ("w8_wide", "phys_mod", "phys_tight", "zero_ct_a2"):
        eft_prior_scan[preset] = {}
        for km in (0.15, 0.20):
            kkey = f"k{km:.3f}".replace(".", "p")
            b3 = build_3d_bundle_flex(cfg, k_max=km, ells_fit=(0, 2), prior_preset=preset)
            jp = make_joint_problem(b2d, b3, cfg, crosscov_mode="nbody_ssc")
            rj = solve_exact_map_and_fisher(
                jp["y_j"], jp["C_inv_j"], jp["pred_j_jit"],
                jp["pnames_j"], jp["pmean_j"], jp["psig_j"], jp["lo_j"], jp["hi_j"],
                init_center=res_ref["center"],
                n_gn=8,
            )
            eft_prior_scan[preset][kkey] = _pack_zero_centered(rj, {"prior_preset": preset, "k_max": km})
            if preset in ("w8_wide", "phys_mod"):
                eft_eigenmodes[f"{preset}_{kkey}"] = analyze_eft_nuisance_eigenmodes(rj, jp["psig_j"])
        d_pr = eft_prior_scan[preset]["k0p150"]["dOm_map"] - eft_prior_scan[preset]["k0p200"]["dOm_map"]
        eft_prior_scan[preset]["shift_k015_minus_k020_dOm"] = round(d_pr, 5)
        eft_prior_scan[preset]["shift_k015_minus_k020_sigma_ref"] = round(d_pr / sig_om_ref, 3)
        log(
            f"  [prior={preset:10s}] k015 dOm={eft_prior_scan[preset]['k0p150']['dOm_map']:+.4f} "
            f"k020 dOm={eft_prior_scan[preset]['k0p200']['dOm_map']:+.4f} "
            f"diff={d_pr:+.4f} ({d_pr / sig_om_ref:+.2f}s_ref)",
            t0,
        )

    # 4) Exact 1D profile-likelihood scans Delta-chi2(Delta-Omega_m) on Joint at k_max=0.15 vs 0.20
    log("--- 1D Profile-likelihood scans Delta-chi2(Delta-Omega_m) ---", t0)
    dom_grid = np.linspace(-0.024, 0.036, 13)
    profile_scans: dict[str, Any] = {}
    for preset in ("w8_wide", "phys_mod"):
        for km in (0.15, 0.20):
            kkey = f"k{km:.3f}".replace(".", "p")
            tag = f"joint_{preset}_{kkey}"
            b3 = build_3d_bundle_flex(cfg, k_max=km, ells_fit=(0, 2), prior_preset=preset)
            jp = make_joint_problem(b2d, b3, cfg, crosscov_mode="nbody_ssc")
            r_free = solve_exact_map_and_fisher(
                jp["y_j"], jp["C_inv_j"], jp["pred_j_jit"],
                jp["pnames_j"], jp["pmean_j"], jp["psig_j"], jp["lo_j"], jp["hi_j"],
                init_center=res_ref["center"],
                n_gn=8,
            )
            obj_min = float(r_free["obj_map"])
            obj_vals = []
            dS8_prof = []
            cur_init = dict(r_free["center"])
            for dom in dom_grid:
                r_p = solve_exact_map_and_fisher(
                    jp["y_j"], jp["C_inv_j"], jp["pred_j_jit"],
                    jp["pnames_j"], jp["pmean_j"], jp["psig_j"], jp["lo_j"], jp["hi_j"],
                    init_center=cur_init,
                    fixed_params={"omega_m": om_ref + float(dom)},
                    n_gn=6,
                )
                obj_vals.append(float(r_p["obj_map"]))
                dS8_prof.append(round(float(r_p["th_map"][1] - s8_ref), 5))
            obj_floor = min(obj_min, min(obj_vals))
            dchi2_prof = [round(v - obj_floor, 3) for v in obj_vals]
            i_best = int(np.argmin(obj_vals))
            profile_scans[tag] = {
                "dOm_grid": [round(float(x), 5) for x in dom_grid],
                "delta_minus2logP": dchi2_prof,
                "dS8_profile": dS8_prof,
                "best_dOm": round(float(r_free["th_map"][0] - om_ref), 5),
                "grid_min_dOm": round(float(dom_grid[i_best]), 5),
                "sigma_Om_fisher": round(float(r_free["sigma_Om"]), 5),
            }
            log(f"  [profile {tag}] best_dOm={profile_scans[tag]['best_dOm']:+.5f}, dchi2_range=[{min(dchi2_prof):.2f}, {max(dchi2_prof):.2f}]", t0)

    # HARD BLINDING WALL ASSERTION
    assert abs(ladder_jt_p02["k0p200"]["dOm_map"]) < 1e-12
    assert abs(ladder_jt_p02["k0p200"]["dS8_map"]) < 1e-12

    out = {
        "blind_id": stamp["BLIND_ID"],
        "blind_sha256": stamp["BLIND_SHA256"],
        "blind_mode": stamp["BLIND_MODE"],
        "reference_frame": "zero_centered_at_joint_opt4b_p02_k020_w8wide_MAP",
        "wall_time_s": round(time.time() - t0, 2),
        "kmax_ladder_3d_p02": ladder_3d_p02,
        "kmax_ladder_joint_p02": ladder_jt_p02,
        "kmax_ladder_3d_p0_only": ladder_3d_p0,
        "kmax_ladder_joint_p0_only": ladder_jt_p0,
        "redshift_slice_split": slice_split,
        "eft_prior_sensitivity": eft_prior_scan,
        "eft_nuisance_eigenmodes": eft_eigenmodes,
        "profile_likelihood_scans": profile_scans,
        "blinded_3d_residuals": residuals_out,
    }
    out_path = DATA_DIR / "wave9_kmax_forensics.json"
    out_path.write_text(json.dumps(out, indent=2))
    log(f"Saved strictly zero-centered Wave 9 k_max forensics -> {out_path} ({out['wall_time_s']}s)", t0)
    return out


if __name__ == "__main__":
    run_forensics()
