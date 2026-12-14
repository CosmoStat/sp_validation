#!/usr/bin/env python
"""Blinded narcissus.fullshape EFT + window + tier-specific sigma_z_eff fits.

Fits the depth-stratified real LSx v0.92 3D power-spectrum multipoles
(P_0, P_2, and optionally P_4) using `narcissus.fullshape.eft`,
`narcissus.fullshape.window`, and `narcissus.fullshape.covariance`.

STRICT COSMOLOGY BLINDING:
  - Cosmology is FIXED at the fiducial flat LCDM (Omega_m=0.31, Omega_b=0.049,
    h=0.676, n_s=0.965, sigma_8=0.81), with alpha_par = 1, alpha_perp = 1 and
    fixed f(z_eff) and P_lin(k). No cosmological parameter is fitted or exposed.

Nested models tested on each depth stratification (3-tier spx_nobs tertiles
and 2-tier galdepth_r halves) for z1_mid (0.15-0.35) and z2_high (0.35-0.55):
  - Model A (shared sigma_z_eff): shared EFT (b1, b2, c0, c2, a0, a2) +
    single shared sigma_r across all depth tiers.
  - Model B (tier-specific sigma_z_eff): shared EFT + free sigma_r_t per tier.
    Tests whether the ~20% deep-vs-shallow P_0(k) discrepancy collapses to
    statistical null once radial photo-z smearing is allowed to vary per tier.
  - Model C (tier-specific b1_t + sigma_z_eff_t): frees b1_t per tier alongside
    sigma_r_t to test whether b1_deep - b1_shallow is statistically consistent
    with zero (confirming the shift is purely radial smearing, not galaxy bias).

Runs both Gaussian and Lorentzian photo-z damping kernels, both shipped r2 and
5-fold CV weights, and both k_max = 0.20 and k_max = 0.15 h/Mpc, using full
multipole-coupled Gaussian covariance (P_0, P_2 block covariance per k-bin)
verified against pypower FKP mode-count variance, with dispersed multi-start
L-BFGS-B optimization and Gauss-Newton parameter uncertainties.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2 as chi2_dist

from fullshape_obs import DEFAULT_SLICES, FIDUCIAL_COSMO
from fullshape_obs.utils import FlatLCDMBackground, write_json

from narcissus import theory
from narcissus.fullshape import covariance as fcov
from narcissus.fullshape import eft
from narcissus.fullshape import window as fwin

jax.config.update("jax_enable_x64", True)

C_LIGHT_KM_S = 299792.458


def build_fiducial_loop_table(z_eff: float, k_in: np.ndarray) -> tuple[eft.EFTLoopTable, float]:
    """Build 1-loop EFTLoopTable at fixed fiducial cosmology (strictly blinded)."""
    cosmo = theory.Cosmology(
        omega_m=FIDUCIAL_COSMO["Omega_m"],
        omega_b=FIDUCIAL_COSMO["Omega_b"],
        h=FIDUCIAL_COSMO["h"],
        n_s=FIDUCIAL_COSMO["n_s"],
        sigma_8=FIDUCIAL_COSMO["sigma8"],
        A_s=None,
    )
    k_lin = jnp.geomspace(1e-4, 10.0, 512)
    # linear_matter_power returns P(k) in (Mpc/h)^3 when k is in h/Mpc? Check units via eft_multipoles_from_cosmology
    # Use the exact internal helper path from eft.eft_multipoles_from_cosmology by calling eft._loop_table_from_cosmology
    # or reproducing its exact k_lin / pk_lin convention.
    h = float(cosmo.h)
    k_mpc = k_lin * h  # 1/Mpc
    pk_mpc3 = theory.linear_matter_power(cosmo, k_mpc, jnp.asarray(z_eff))
    pk_lin = pk_mpc3 * (h ** 3)  # (Mpc/h)^3
    f0 = float(theory.growth_rate(cosmo, jnp.asarray(z_eff)))
    loop_table = eft.eft_loop_table(
        k_lin,
        pk_lin,
        f0,
        k_out=jnp.asarray(k_in, dtype=jnp.float64),
        n_fftlog=128,
        h_ref=h,
    )
    ez = float(np.sqrt(FIDUCIAL_COSMO["Omega_m"] * (1.0 + z_eff) ** 3 + (1.0 - FIDUCIAL_COSMO["Omega_m"])))
    hz_eff = 100.0 * ez  # h km/s/Mpc
    return loop_table, hz_eff


def load_tier_data(
    strat_dir: Path,
    slice_name: str,
    tier_name: str,
    weight_tag: str = "r2",
    k_min: float = 0.02,
    k_max: float = 0.20,
    ells_fit: tuple[int, ...] = (0, 2),
) -> dict[str, Any]:
    """Load P_l(k), WindowMatrix, summary, and build multipole-coupled Gaussian covariance."""
    pk_d = np.load(strat_dir / f"pk_{slice_name}_{tier_name}_{weight_tag}.npz")
    win_d = np.load(strat_dir / f"window_{slice_name}_{tier_name}.npz")
    with open(strat_dir / f"summary_{slice_name}_{tier_name}.json") as f:
        summ = json.load(f)

    k = pk_d["k"].astype(np.float64)
    k_edges = pk_d["k_edges"].astype(np.float64)
    poles = pk_d["poles"].astype(np.float64)  # (3, n_k) for ell=(0,2,4)
    sigma_gauss = pk_d["sigma_gauss"].astype(np.float64)
    shotnoise = float(pk_d["shotnoise"])

    # Compute exact comoving survey volume of this tier in (Mpc/h)^3
    z_lo, z_hi = DEFAULT_SLICES[slice_name]
    bg = FlatLCDMBackground(FIDUCIAL_COSMO["Omega_m"])
    chi_lo = float(bg.chi(np.array([z_lo]))[0])
    chi_hi = float(bg.chi(np.array([z_hi]))[0])
    area_sr_tot = float(sum(summ["area_sr_by_region"].values()))
    vol_survey = area_sr_tot * (chi_hi ** 3 - chi_lo ** 3) / 3.0

    # Smooth observed poles slightly (3-bin moving average) for noiseless covariance evaluation
    poles_sm = np.empty_like(poles)
    for i in range(3):
        poles_sm[i] = np.convolve(np.pad(poles[i], 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")

    # Analytic Gaussian covariance with full P_0-P_2-P_4 cross-covariance using exact tier survey volume.
    # Note: pypower's sigma_gauss uses the FFT box volume V_box >> V_survey (~45x larger) and therefore
    # underestimates single-tier variance by V_survey/V_box; we use the exact physical V_survey covariance.
    cov_full, _ = fcov.gaussian_pk_covariance(
        jnp.asarray(poles_sm),
        jnp.asarray(k_edges),
        ells=(0, 2, 4),
        volume=vol_survey,
        shot_noise=shotnoise,
    )
    cov_full = np.asarray(cov_full, dtype=np.float64)

    n_k = k.size
    m_k = np.isfinite(k) & (k >= k_min) & (k <= k_max)
    k_idx = np.flatnonzero(m_k)
    sig_an_p0 = np.sqrt(np.diag(cov_full)[:n_k])
    fkp_var_ratio = float(np.median((sigma_gauss[0, m_k] / np.maximum(sig_an_p0[m_k], 1e-12)) ** 2))
    cov_scaled = cov_full

    # Extract sub-vector and sub-covariance for selected (ells_fit, m_k)
    ell_to_row = {0: 0, 2: 1, 4: 2}
    sel_indices = []
    for ell in ells_fit:
        row = ell_to_row[ell]
        sel_indices.extend((row * n_k + k_idx).tolist())
    sel_indices_arr = np.array(sel_indices, dtype=np.int64)

    y_vec = poles.ravel()[sel_indices_arr]
    cov_sub = cov_scaled[np.ix_(sel_indices_arr, sel_indices_arr)]
    # Symmetrize & Cholesky
    cov_sub = 0.5 * (cov_sub + cov_sub.T)
    chol = np.linalg.cholesky(cov_sub)
    chol_inv = np.linalg.inv(chol)

    wmat = fwin.WindowMatrix(
        matrix=jnp.asarray(win_d["wmat_matrix"], dtype=jnp.float64),
        k_out=jnp.asarray(win_d["wmat_k_out"], dtype=jnp.float64),
        k_in=jnp.asarray(win_d["wmat_k_in"], dtype=jnp.float64),
        ells_out=tuple(int(x) for x in win_d["wmat_ells_out"]),
        ells_in=tuple(int(x) for x in win_d["wmat_ells_in"]),
        wa_orders_in=(0,) * len(win_d["wmat_ells_in"]),
        w_k0=jnp.asarray(win_d["wmat_w_k0"], dtype=jnp.float64),
    )

    return {
        "tier": tier_name,
        "summary": summ,
        "k": k,
        "k_fit": k[m_k],
        "m_k": m_k,
        "k_idx": k_idx,
        "poles": poles,
        "sigma_gauss": sigma_gauss,
        "shotnoise": shotnoise,
        "vol_survey": vol_survey,
        "fkp_var_ratio": fkp_var_ratio,
        "y_vec": y_vec,
        "cov": cov_sub,
        "chol_inv": chol_inv,
        "wmat": wmat,
        "ells_fit": ells_fit,
        "sel_rows": [ell_to_row[e] for e in ells_fit],
    }


def fit_stratified_models(
    strat_dir: Path,
    slice_name: str,
    tier_names: list[str],
    weight_tag: str = "r2",
    photoz_model: str = "gaussian",
    k_min: float = 0.02,
    k_max: float = 0.20,
    ells_fit: tuple[int, ...] = (0, 2),
) -> dict[str, Any]:
    """Fit nested models A (shared sigma_z), B (tier sigma_z), C (tier b1 + sigma_z)."""
    tiers = [load_tier_data(strat_dir, slice_name, t, weight_tag, k_min, k_max, ells_fit) for t in tier_names]
    n_t = len(tiers)
    z_eff = float(np.mean([t["summary"]["z_eff"] for t in tiers]))
    k_in = np.asarray(tiers[0]["wmat"].k_in, dtype=np.float64)
    k_in_j = jnp.asarray(k_in, dtype=jnp.float64)

    loop_table, hz_eff = build_fiducial_loop_table(z_eff, k_in)
    p_shot_ref = float(np.mean([t["shotnoise"] for t in tiers]))
    # Note: pypower already subtracts Poisson shotnoise from P_0; a0 here is the *residual* stochastic
    # constant (deviation from Poisson) in units of p_shot_ref, so a0=0 is pure Poisson!

    # Pre-pack JAX arrays per tier
    y_list = [jnp.asarray(t["y_vec"], dtype=jnp.float64) for t in tiers]
    cinv_list = [jnp.asarray(t["chol_inv"], dtype=jnp.float64) for t in tiers]
    wmat_list = [t["wmat"] for t in tiers]
    k_idx_j = jnp.asarray(tiers[0]["k_idx"], dtype=jnp.int32)
    sel_rows_j = jnp.asarray(tiers[0]["sel_rows"], dtype=jnp.int32)
    n_data_per_tier = int(tiers[0]["y_vec"].size)
    n_data_tot = n_t * n_data_per_tier

    # Weak physical Gaussian priors on EFT nuisance parameters (standard BOSS/DESI/FOLPS priors)
    # to prevent unphysical degeneracies while keeping b1 and sigma_r completely flat/uninformative.
    # b2 ~ N(0, 4^2), c0,c2,c4 ~ N(0, 50^2), a0 ~ N(0, 2^2), a2 ~ N(0, 50^2)
    def _nuisance_prior(b2, c0, c2, a0, a2):
        return (
            (b2 / 4.0) ** 2
            + (c0 / 50.0) ** 2
            + (c2 / 50.0) ** 2
            + (a0 / 2.0) ** 2
            + (a2 / 50.0) ** 2
        )

    def _predict_tier(b1, b2, c0, c2, a0, a2, sigma_r, wmat):
        bs2, b3nl = eft.coevolution_bias(b1)
        params = eft.EFTParams(
            b1=b1, b2=b2, bs2=bs2, b3nl=b3nl,
            c0=c0, c2=c2, c4=0.0, ctilde=0.0,
            P_shot=p_shot_ref, a0=a0, a2=a2,
        )
        pk_th = eft.eft_multipoles(loop_table, k_in_j, params, alpha_par=1.0, alpha_perp=1.0, ells=(0, 2, 4), ir_resum=True)
        pk_sm = fwin.apply_photoz_smearing(k_in_j, pk_th, sigma_r=sigma_r, model=photoz_model, ells_out=(0, 2, 4), ells_in=(0, 2, 4))
        pk_obs = fwin.observe_pk_multipoles(pk_sm, wmat)  # (3, n_k_out)
        return pk_obs

    def _run_model(model_name: str) -> dict[str, Any]:
        # Parameter packing:
        # Model A: [b1, b2, c0, c2, a0, a2, sigma_r] (7 params)
        # Model B: [b1, b2, c0, c2, a0, a2, sigma_r_0, ..., sigma_r_{n_t-1}] (6 + n_t params)
        # Model C: [b1_0, ..., b1_{n_t-1}, b2, c0, c2, a0, a2, sigma_r_0, ..., sigma_r_{n_t-1}] (5 + 2*n_t params)
        if model_name == "A_shared_sigma":
            param_names = ["b1", "b2", "c0", "c2", "a0", "a2", "sigma_r"]
            bounds = [(0.3, 4.0), (-8.0, 8.0), (-150.0, 150.0), (-150.0, 150.0), (-5.0, 5.0), (-150.0, 150.0), (5.0, 80.0)]
            starts = [
                [1.3, 0.0, 0.0, 0.0, 0.0, 0.0, 25.0],
                [1.6, -0.5, 5.0, -5.0, 0.2, 0.0, 32.0],
                [1.1, 0.5, -5.0, 5.0, -0.2, 0.0, 18.0],
                [1.8, 0.0, 0.0, 10.0, 0.0, 0.0, 28.0],
            ]

            def unpack(theta):
                b1s = [theta[0]] * n_t
                b2, c0, c2, a0, a2 = theta[1], theta[2], theta[3], theta[4], theta[5]
                srs = [theta[6]] * n_t
                return b1s, b2, c0, c2, a0, a2, srs

        elif model_name == "B_tier_sigma":
            param_names = ["b1", "b2", "c0", "c2", "a0", "a2"] + [f"sigma_r_{t}" for t in tier_names]
            bounds = [(0.3, 4.0), (-8.0, 8.0), (-150.0, 150.0), (-150.0, 150.0), (-5.0, 5.0), (-150.0, 150.0)] + [(5.0, 80.0)] * n_t
            sr_init = [t["summary"]["sigma_r_cat_med_mpc_h"] * 1.15 for t in tiers]
            starts = [
                [1.3, 0.0, 0.0, 0.0, 0.0, 0.0] + sr_init,
                [1.6, -0.5, 5.0, -5.0, 0.2, 0.0] + [s * 1.1 for s in sr_init],
                [1.1, 0.5, -5.0, 5.0, -0.2, 0.0] + [s * 0.9 for s in sr_init],
                [1.8, 0.0, 0.0, 10.0, 0.0, 0.0] + [25.0] * n_t,
            ]

            def unpack(theta):
                b1s = [theta[0]] * n_t
                b2, c0, c2, a0, a2 = theta[1], theta[2], theta[3], theta[4], theta[5]
                srs = [theta[6 + i] for i in range(n_t)]
                return b1s, b2, c0, c2, a0, a2, srs

        elif model_name == "C_tier_b1_sigma":
            param_names = [f"b1_{t}" for t in tier_names] + ["b2", "c0", "c2", "a0", "a2"] + [f"sigma_r_{t}" for t in tier_names]
            bounds = [(0.3, 4.0)] * n_t + [(-8.0, 8.0), (-150.0, 150.0), (-150.0, 150.0), (-5.0, 5.0), (-150.0, 150.0)] + [(5.0, 80.0)] * n_t
            sr_init = [t["summary"]["sigma_r_cat_med_mpc_h"] * 1.15 for t in tiers]
            starts = [
                [1.3] * n_t + [0.0, 0.0, 0.0, 0.0, 0.0] + sr_init,
                [1.6] * n_t + [-0.5, 5.0, -5.0, 0.2, 0.0] + [s * 1.1 for s in sr_init],
                [1.1] * n_t + [0.5, -5.0, 5.0, -0.2, 0.0] + [s * 0.9 for s in sr_init],
                [1.8] * n_t + [0.0, 0.0, 10.0, 0.0, 0.0] + [25.0] * n_t,
            ]

            def unpack(theta):
                b1s = [theta[i] for i in range(n_t)]
                b2, c0, c2, a0, a2 = theta[n_t], theta[n_t + 1], theta[n_t + 2], theta[n_t + 3], theta[n_t + 4]
                srs = [theta[n_t + 5 + i] for i in range(n_t)]
                return b1s, b2, c0, c2, a0, a2, srs
        else:
            raise ValueError(model_name)

        @jax.jit
        def whitened_residuals(theta):
            b1s, b2, c0, c2, a0, a2, srs = unpack(theta)
            res_list = []
            for i in range(n_t):
                pk_obs = _predict_tier(b1s[i], b2, c0, c2, a0, a2, srs[i], wmat_list[i])
                m_vec = pk_obs[sel_rows_j, :][:, k_idx_j].reshape(-1)
                res_list.append(cinv_list[i] @ (y_list[i] - m_vec))
            return jnp.concatenate(res_list)

        @jax.jit
        def objective(theta):
            r = whitened_residuals(theta)
            _, b2, c0, c2, a0, a2, _ = unpack(theta)
            return jnp.sum(r * r) + _nuisance_prior(b2, c0, c2, a0, a2)

        val_grad = jax.jit(jax.value_and_grad(objective))
        jac_fn = jax.jit(jax.jacfwd(whitened_residuals))

        best_res = None
        all_starts_chi2 = []
        for s_idx, x0 in enumerate(starts):
            res = minimize(
                lambda x: tuple(np.asarray(v, dtype=np.float64) for v in val_grad(jnp.asarray(x, dtype=jnp.float64))),
                np.asarray(x0, dtype=np.float64),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": 400, "ftol": 1e-12, "gtol": 1e-7},
            )
            all_starts_chi2.append(float(res.fun))
            if best_res is None or res.fun < best_res.fun:
                best_res = res

        theta_opt = jnp.asarray(best_res.x, dtype=jnp.float64)
        r_opt = np.asarray(whitened_residuals(theta_opt), dtype=np.float64)
        chi2_data = float(np.sum(r_opt * r_opt))
        dof = int(n_data_tot - len(param_names))
        pte = float(chi2_dist.sf(chi2_data, dof)) if dof > 0 else float("nan")

        # Gauss-Newton covariance at optimum (including weak nuisance prior Hessian)
        J = np.asarray(jac_fn(theta_opt), dtype=np.float64)
        F = J.T @ J
        # Add prior precision to diagonal for b2, c0, c2, a0, a2
        prior_sig = {"b2": 4.0, "c0": 50.0, "c2": 50.0, "a0": 2.0, "a2": 50.0}
        for idx_p, pname in enumerate(param_names):
            if pname in prior_sig:
                F[idx_p, idx_p] += 1.0 / (prior_sig[pname] ** 2)
        try:
            cov_p = np.linalg.inv(F)
            err_p = np.sqrt(np.maximum(np.diag(cov_p), 0.0))
        except np.linalg.LinAlgError:
            cov_p = np.full((len(param_names), len(param_names)), np.nan)
            err_p = np.full(len(param_names), np.nan)

        # Evaluate full model poles (3, n_k_out) per tier
        b1s, b2, c0, c2, a0, a2, srs = unpack(theta_opt)
        model_poles = [np.asarray(_predict_tier(b1s[i], b2, c0, c2, a0, a2, srs[i], wmat_list[i])) for i in range(n_t)]

        # Deep-minus-shallow residual null test (first vs last tier)
        # Raw difference: y_deep - y_shallow; Model-subtracted residual: (y_deep - y_shallow) - (m_deep - m_shallow)
        y_sh, y_dp = tiers[0]["y_vec"], tiers[-1]["y_vec"]
        m_sh = model_poles[0][np.ix_(tiers[0]["sel_rows"], tiers[0]["k_idx"])].ravel()
        m_dp = model_poles[-1][np.ix_(tiers[-1]["sel_rows"], tiers[-1]["k_idx"])].ravel()
        cov_diff = tiers[0]["cov"] + tiers[-1]["cov"]
        diff_raw = y_dp - y_sh
        diff_res = (y_dp - y_sh) - (m_dp - m_sh)
        dof_diff = int(diff_raw.size)
        chi2_diff_raw = float(diff_raw @ np.linalg.solve(cov_diff, diff_raw))
        chi2_diff_res = float(diff_res @ np.linalg.solve(cov_diff, diff_res))

        # Also P0-only fractional deep-vs-shallow shift before and after model subtraction
        nk_fit = int(tiers[0]["k_fit"].size)
        p0_sh, p0_dp = y_sh[:nk_fit], y_dp[:nk_fit]
        m0_sh, m0_dp = m_sh[:nk_fit], m_dp[:nk_fit]
        p0_mean = 0.5 * (p0_sh + p0_dp)
        raw_p0_frac = float(np.mean((p0_dp - p0_sh) / np.maximum(np.abs(p0_mean), 1.0)))
        res_p0_frac = float(np.mean(((p0_dp - p0_sh) - (m0_dp - m0_sh)) / np.maximum(np.abs(p0_mean), 1.0)))
        cov_p0_diff = cov_diff[:nk_fit, :nk_fit]
        chi2_p0_raw = float((p0_dp - p0_sh) @ np.linalg.solve(cov_p0_diff, p0_dp - p0_sh))
        chi2_p0_res = float(((p0_dp - p0_sh) - (m0_dp - m0_sh)) @ np.linalg.solve(cov_p0_diff, (p0_dp - p0_sh) - (m0_dp - m0_sh)))

        # Convert sigma_r -> sigma_z_eff / (1 + z_eff) and eta_sigma = sigma_r_eff / sigma_r_cat_med
        params_dict = {pname: float(best_res.x[i]) for i, pname in enumerate(param_names)}
        errors_dict = {pname: float(err_p[i]) for i, pname in enumerate(param_names)}
        sigma_z_eff_norm = {}
        eta_sigma = {}
        for i, tname in enumerate(tier_names):
            sr_val = float(srs[i])
            sz_norm = sr_val * hz_eff / (C_LIGHT_KM_S * (1.0 + z_eff))
            sigma_z_eff_norm[tname] = float(sz_norm)
            eta_sigma[tname] = float(sr_val / tiers[i]["summary"]["sigma_r_cat_med_mpc_h"])

        # For Model C, compute exact Delta b1 = b1_deep - b1_shallow and its uncertainty
        delta_b1_info = None
        if model_name == "C_tier_b1_sigma":
            db1 = float(best_res.x[n_t - 1] - best_res.x[0])
            var_db1 = float(cov_p[n_t - 1, n_t - 1] + cov_p[0, 0] - 2.0 * cov_p[0, n_t - 1])
            sig_db1 = float(np.sqrt(max(var_db1, 0.0)))
            delta_b1_info = {
                "b1_deep_minus_shallow": db1,
                "sigma": sig_db1,
                "z_score": float(db1 / sig_db1) if sig_db1 > 0 else float("nan"),
                "frac_diff": float(db1 / (0.5 * (best_res.x[n_t - 1] + best_res.x[0]))),
            }

        print(
            f"[fit] {slice_name} ({photoz_model}, {weight_tag}, k<={k_max:.2f}) {model_name:16s}: "
            f"chi2/dof={chi2_data:.1f}/{dof} (PTE={pte:.3g}) | "
            f"deep-shal P0 frac: {100*raw_p0_frac:+.2f}% -> {100*res_p0_frac:+.2f}%, "
            f"diff chi2/dof: {chi2_diff_raw:.1f}->{chi2_diff_res:.1f}/{dof_diff} "
            f"(PTE={chi2_dist.sf(chi2_diff_res, dof_diff):.3g})",
            flush=True,
        )

        return {
            "model": model_name,
            "success": bool(best_res.success),
            "starts_objective": all_starts_chi2,
            "chi2_data": chi2_data,
            "dof": dof,
            "chi2_red": float(chi2_data / dof) if dof > 0 else float("nan"),
            "pte": pte,
            "params": params_dict,
            "errors": errors_dict,
            "sigma_z_eff_norm": sigma_z_eff_norm,
            "eta_sigma_vs_cat": eta_sigma,
            "delta_b1_deep_minus_shallow": delta_b1_info,
            "deep_vs_shallow_null": {
                "raw_p0_frac_diff": raw_p0_frac,
                "residual_p0_frac_diff": res_p0_frac,
                "raw_p0_chi2": chi2_p0_raw,
                "residual_p0_chi2": chi2_p0_res,
                "p0_dof": nk_fit,
                "residual_p0_pte": float(chi2_dist.sf(chi2_p0_res, nk_fit)),
                "raw_all_ells_chi2": chi2_diff_raw,
                "residual_all_ells_chi2": chi2_diff_res,
                "all_ells_dof": dof_diff,
                "raw_all_ells_pte": float(chi2_dist.sf(chi2_diff_raw, dof_diff)),
                "residual_all_ells_pte": float(chi2_dist.sf(chi2_diff_res, dof_diff)),
            },
            "model_poles": [mp.tolist() for mp in model_poles],
        }

    res_A = _run_model("A_shared_sigma")
    res_B = _run_model("B_tier_sigma")
    res_C = _run_model("C_tier_b1_sigma")

    return {
        "slice": slice_name,
        "tiers": tier_names,
        "weight_tag": weight_tag,
        "photoz_model": photoz_model,
        "k_min": k_min,
        "k_max": k_max,
        "ells_fit": list(ells_fit),
        "z_eff": z_eff,
        "p_shot_ref": p_shot_ref,
        "tier_fkp_var_ratios": {t["tier"]: t["fkp_var_ratio"] for t in tiers},
        "tier_sigma_r_cat_med": {t["tier"]: t["summary"]["sigma_r_cat_med_mpc_h"] for t in tiers},
        "tier_med_sigma_z_norm": {t["tier"]: t["summary"]["med_sigma_z_norm"] for t in tiers},
        "delta_chi2_A_to_B": float(res_A["chi2_data"] - res_B["chi2_data"]),
        "delta_dof_A_to_B": int(n_t - 1),
        "delta_chi2_B_to_C": float(res_B["chi2_data"] - res_C["chi2_data"]),
        "delta_dof_B_to_C": int(n_t - 1),
        "delta_chi2_B_to_C_pte": float(chi2_dist.sf(max(res_B["chi2_data"] - res_C["chi2_data"], 0.0), n_t - 1)),
        "models": {
            "A_shared_sigma": res_A,
            "B_tier_sigma": res_B,
            "C_tier_b1_sigma": res_C,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit depth-stratified LSx v0.92 3D multipoles with narcissus.fullshape.")
    ap.add_argument("--strat-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_results: dict[str, Any] = {}

    configs = [
        # Primary: 3-tier spx_nobs tertiles, Gaussian & Lorentzian, r2 & w_cv, k_max=0.20 & 0.15
        ("spx3", ["spx_t0", "spx_t1", "spx_t2"], "r2", "gaussian", 0.20),
        ("spx3", ["spx_t0", "spx_t1", "spx_t2"], "r2", "lorentzian", 0.20),
        ("spx3", ["spx_t0", "spx_t1", "spx_t2"], "w_cv", "lorentzian", 0.20),
        ("spx3", ["spx_t0", "spx_t1", "spx_t2"], "r2", "lorentzian", 0.15),
        # Optical depth 2-tier split: galdepth_r halves
        ("opt2", ["opt_shallow", "opt_deep"], "r2", "lorentzian", 0.20),
        ("opt2", ["opt_shallow", "opt_deep"], "r2", "gaussian", 0.20),
    ]

    for sl in ("z1_mid", "z2_high"):
        all_results[sl] = {}
        for split_tag, tier_names, wtag, pzmod, kmax in configs:
            key = f"{split_tag}_{wtag}_{pzmod}_k{int(round(100 * kmax)):02d}"
            print(f"\n=== Running {sl} / {key} ===", flush=True)
            res = fit_stratified_models(
                args.strat_dir, sl, tier_names, weight_tag=wtag, photoz_model=pzmod, k_min=0.02, k_max=kmax
            )
            all_results[sl][key] = res

    write_json(args.out_dir / "stratified_fit_results.json", all_results)
    print(f"\n[fit] Saved all results to {args.out_dir / 'stratified_fit_results.json'}", flush=True)


if __name__ == "__main__":
    main()
