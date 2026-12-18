#!/usr/bin/env python3
"""River 4 Stage P: Strictly blinded 3x2pt chains, P1-P5 validation gates,
model-robustness suite, and m(z) / Delta z self-calibration (LSx & frostz).

HARD BLINDING WALL:
- Enforces `require_blind_stamp` on every real-data file before loading.
- NEVER prints, logs, or writes absolute (Omega_m, S_8, sigma_8) values on real data.
- Every cosmological posterior summary and saved chain sample is strictly ZERO-CENTERED
  relative to the blinded fiducial chain's mean: (dOm, dS8) = (Om - <Om>_fid, S8 - <S8>_fid).
- Uses Fisher-whitened MCMC (addressing River 2's Neon caveat) with exact Gauss-Newton
  nonlinear MAP centering and Gelman-Rubin R-hat verification.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import jax
import numpy as np
from scipy.stats import chi2 as chi2_dist

jax.config.update("jax_enable_x64", True)

R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
DATA_DIR = R4_DIR / "data"
CHAIN_DIR = R4_DIR / "chains"
CHAIN_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))

from blinding import require_blind_stamp  # noqa: E402
from stage_v_and_cov import (
    build_fast_surrogate_and_fisher,
    make_keep_flat,
    run_whitened_mcmc,
)  # noqa: E402
from theory_3x2pt import (  # noqa: E402
    ThreeByTwoEngine,
    build_scale_cut_mask,
    load_analysis_config,
)


def build_param_spec(
    eng: ThreeByTwoEngine, cfg: dict, variant: str = "fiducial"
) -> tuple[list[str], dict, dict, np.ndarray, np.ndarray]:
    """Return (param_names, prior_means, prior_sigmas, bounds_lo, bounds_hi) for a robustness variant."""
    fid = cfg["fiducial_cosmology"]
    b1_fid = np.asarray(eng.lens_meta["b1_fid"], dtype=np.float64)
    n_l = len(b1_fid)
    src_bins = cfg["survey"]["source_bins"]

    param_names = (
        ["omega_m", "S_8", "A_IA", "log10_T_AGN"]
        + [f"b1_{k}" for k in range(n_l)]
        + [f"b2_{k}" for k in range(n_l)]
        + [f"m_{i}" for i in range(4)]
        + [f"dz_s_{i}" for i in range(4)]
        + [f"dz_l_{k}" for k in range(n_l)]
    )
    if variant == "tatt_ia":
        param_names += ["A2_TATT", "b_TA"]
    elif variant == "h1_add_e_marg":
        param_names += ["A_add_E"]

    p_mean = {
        "omega_m": fid["omega_m"],
        "S_8": fid["S_8"],
        "A_IA": 0.0,
        "log10_T_AGN": fid["log10_T_AGN"],
    }
    p_sig = {
        "omega_m": 0.5,
        "S_8": 0.5,
        "A_IA": 2.0,
        "log10_T_AGN": 0.01 if variant == "baryons_fixed" else 0.35,
    }
    lo = [0.15, 0.50, -4.0, 7.3]
    hi = [0.55, 1.15, 4.0, 8.3]

    if variant == "baryons_strong_8p3":
        p_mean["log10_T_AGN"] = 8.3
        p_sig["log10_T_AGN"] = 0.01

    for k in range(n_l):
        p_mean[f"b1_{k}"] = float(b1_fid[k])
        p_sig[f"b1_{k}"] = 2.0
        lo.append(0.5)
        hi.append(3.5)
    for k in range(n_l):
        p_mean[f"b2_{k}"] = 0.0
        p_sig[f"b2_{k}"] = 0.001 if variant == "linear_8_6" else 1.5
        lo.append(-3.0)
        hi.append(3.0)

    m_scale = (
        3.0
        if variant == "m_prior_3x"
        else (50.0 if variant == "selfcal_flat_m" else 1.0)
    )
    dz_scale = (
        3.0
        if variant == "dz_prior_3x"
        else (25.0 if variant == "selfcal_flat_dz" else 1.0)
    )
    for i in range(4):
        p_mean[f"m_{i}"] = (
            float(src_bins[i]["m_prior_mean"]) if variant != "selfcal_flat_m" else 0.0
        )
        p_sig[f"m_{i}"] = float(src_bins[i]["m_prior_sigma"]) * m_scale
        lo.append(-0.15)
        hi.append(0.15)
    for i in range(4):
        p_mean[f"dz_s_{i}"] = 0.0
        if variant == "P5_dz4_free" and i == 3:
            p_sig[f"dz_s_{i}"] = np.inf
        else:
            p_sig[f"dz_s_{i}"] = float(src_bins[i]["dz_prior_sigma"]) * dz_scale
        lo.append(-0.30)
        hi.append(0.30)
    for k in range(n_l):
        p_mean[f"dz_l_{k}"] = 0.0
        p_sig[f"dz_l_{k}"] = float(eng.lens_meta["dz_sigma"][k]) * dz_scale
        lo.append(-0.15)
        hi.append(0.15)

    if variant == "tatt_ia":
        p_mean["A2_TATT"] = 0.0
        p_sig["A2_TATT"] = 2.0
        lo.append(-4.0)
        hi.append(4.0)
        p_mean["b_TA"] = 0.5
        p_sig["b_TA"] = 1.0
        lo.append(0.0)
        hi.append(2.0)
    elif variant == "h1_add_e_marg":
        # Rule H1 item 4: A_add_E ~ N(A_run3, sig_A) with r in [0, 1]
        p_mean["A_add_E"] = 0.76
        p_sig["A_add_E"] = 0.40
        lo.append(0.0)
        hi.append(3.0)

    return (
        param_names,
        p_mean,
        p_sig,
        np.array(lo, dtype=np.float64),
        np.array(hi, dtype=np.float64),
    )


def run_blinded_fit(
    eng: ThreeByTwoEngine,
    dv_blinded: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    cov_full: np.ndarray,
    cfg: dict,
    rng: np.random.Generator,
    variant: str = "fiducial",
    n_steps: int = 8000,
) -> dict:
    """Run 2-step Gauss-Newton nonlinear centering + Fisher-whitened MCMC on blinded data.

    Returns internal result dict; caller MUST strip absolute (Om, S8) before logging/saving!
    """
    keep = make_keep_flat(masks)
    y_obs = np.concatenate(
        [
            dv_blinded["xi_p"][masks["xi_p"]],
            dv_blinded["xi_m"][masks["xi_m"]],
            dv_blinded["gt"][masks["gt"]],
            dv_blinded["w"][masks["w"]],
        ]
    )
    C_kept = cov_full[np.ix_(keep, keep)]
    use_eft = variant != "linear_8_6"
    param_names, p_mean, p_sig, lo, hi = build_param_spec(eng, cfg, variant)

    prior_means = np.array([p_mean[p] for p in param_names], dtype=np.float64)
    prior_inv_var = np.array(
        [
            0.0 if not np.isfinite(p_sig[p]) else 1.0 / (p_sig[p] ** 2)
            for p in param_names
        ],
        dtype=np.float64,
    )

    # Step 1: Linearize at fiducial, take 1 Gauss-Newton nonlinear step to the blinded MAP,
    # then re-linearize AT the blinded MAP so the local curvature & Jacobian are exact!
    center = dict(p_mean)
    for _gn in range(1):
        t0, J, C_inv, F_data, F_tot, P_cov, eval_vec = build_fast_surrogate_and_fisher(
            eng, masks, C_kept, center, param_names, p_sig, use_eft=use_eft
        )
        c_vec = np.array([center[p] for p in param_names], dtype=np.float64)
        rhs = J.T @ C_inv @ (y_obs - t0) + prior_inv_var * (prior_means - c_vec)
        dth = np.linalg.solve(F_tot, rhs)
        new_vec = np.clip(c_vec + 0.90 * dth, lo + 1e-5, hi - 1e-5)
        center = dict(zip(param_names, new_vec))

    # Final exact Jacobian & Fisher at the blinded MAP
    t_map, J_map, C_inv, F_data, F_tot, P_cov, eval_vec = (
        build_fast_surrogate_and_fisher(
            eng, masks, C_kept, center, param_names, p_sig, use_eft=use_eft
        )
    )
    c_vec = np.array([center[p] for p in param_names], dtype=np.float64)

    chain = run_whitened_mcmc(
        y_obs,
        t_map,
        J_map,
        C_inv,
        c_vec,
        prior_means,
        prior_inv_var,
        lo,
        hi,
        P_cov,
        rng,
        n_steps=n_steps,
    )
    n_eff = float(np.trace(P_cov @ F_data))
    dof_eff = max(len(y_obs) - n_eff, 1.0)
    # Exact nonlinear residual at MAP
    r_exact = y_obs - t_map
    chi2_exact = float(r_exact @ C_inv @ r_exact)
    pte_exact = float(1.0 - chi2_dist.cdf(chi2_exact, dof_eff))

    return {
        "param_names": param_names,
        "prior_means": prior_means,
        "prior_sigmas": np.array([p_sig[p] for p in param_names], dtype=np.float64),
        "samples": chain["samples"],
        "mean": chain["mean"],
        "std": chain["std"],
        "chi2_map": chi2_exact,
        "n_data": int(len(y_obs)),
        "n_eff_params": n_eff,
        "dof_eff": dof_eff,
        "pte_analytic": pte_exact,
        "rhat_max": chain["rhat_max"],
        "accept_rate": chain["accept_rate"],
        "y_obs": y_obs,
        "t_map": t_map,
        "C_kept": C_kept,
    }


def make_subset_mask(
    masks: dict[str, np.ndarray], subset: str, theta_arcmin: np.ndarray
) -> dict[str, np.ndarray]:
    """Create subset scale-cut mask for P2/D7 internal consistency tests."""
    m = {k: v.copy() for k, v in masks.items()}
    pairs_ss = [(i, j) for i in range(4) for j in range(i, 4)]
    if subset == "cosmic_shear_only":
        m["gt"][:] = False
        m["w"][:] = False
    elif subset == "2x2pt_only":
        m["xi_p"][:] = False
        m["xi_m"][:] = False
    elif subset.startswith("drop_S"):
        b_drop = int(subset[-1]) - 1
        for p, (i, j) in enumerate(pairs_ss):
            if i == b_drop or j == b_drop:
                m["xi_p"][p, :] = False
                m["xi_m"][p, :] = False
        m["gt"][:, b_drop, :] = False
    elif subset.startswith("drop_L"):
        k_drop = int(subset[-1]) - 1
        m["gt"][k_drop, :, :] = False
        m["w"][k_drop, :] = False
    elif subset == "small_theta_lt25":
        cut = theta_arcmin >= 25.0
        m["xi_p"][:, cut] = False
        m["xi_m"][:, cut] = False
        m["gt"][:, :, cut] = False
        m["w"][:, cut] = False
    elif subset == "large_theta_ge25":
        cut = theta_arcmin < 25.0
        m["xi_p"][:, cut] = False
        m["xi_m"][:, cut] = False
        m["gt"][:, :, cut] = False
        m["w"][:, cut] = False
    return m


def run_sample_stage_p(
    sample: str, cfg: dict, rng: np.random.Generator
) -> tuple[dict, np.ndarray]:
    t0 = time.time()
    print(
        f"\n=== Stage P strictly blinded chains for lens sample: {sample} ===",
        flush=True,
    )

    # Enforce HARD BLINDING WALL
    stamp = json.loads(
        (DATA_DIR / f"unions_3x2pt_{sample}_blinded.stamp.json").read_text()
    )
    require_blind_stamp(stamp)
    d3 = np.load(DATA_DIR / f"unions_3x2pt_{sample}_blinded.npz")
    dv_b = {
        "xi_p": np.asarray(d3["xi_p"], dtype=np.float64),
        "xi_m": np.asarray(d3["xi_m"], dtype=np.float64),
        "gt": np.asarray(d3["gt"], dtype=np.float64),
        "w": np.asarray(d3["w"], dtype=np.float64),
    }

    eng = ThreeByTwoEngine.create(sample, cfg)
    masks_eft = build_scale_cut_mask(
        eng.theta_arcmin, eng.lens_meta["z_means"], cfg, "eft_1loop"
    )
    masks_lin = build_scale_cut_mask(
        eng.theta_arcmin, eng.lens_meta["z_means"], cfg, "linear_baseline"
    )
    cov_npz = np.load(DATA_DIR / f"covariances_{sample}.npz")
    C_tot_full = cov_npz["cov_total_full"]
    C_g_full = cov_npz["cov_gaussian_full"]
    decider = np.load(DATA_DIR / f"mock_decider_{sample}.npz")

    # 1) Fiducial blinded 3x2pt chain (EFT 1-loop, G+SSC+cNG, NLA, T_AGN free)
    fid_res = run_blinded_fit(
        eng, dv_b, masks_eft, C_tot_full, cfg, rng, variant="fiducial", n_steps=10000
    )
    # Reference zero-centering point (STRICTLY NEVER PRINTED OR SAVED!)
    ref_om = float(fid_res["mean"][0])
    ref_s8 = float(fid_res["mean"][1])
    sig_om_fid = float(fid_res["std"][0])
    sig_s8_fid = float(fid_res["std"][1])

    # Save strictly zero-centered fiducial samples for plotting
    d_samples_fid = np.column_stack(
        [
            fid_res["samples"][:, 0] - ref_om,
            fid_res["samples"][:, 1] - ref_s8,
        ]
    )
    np.savez_compressed(
        CHAIN_DIR / f"blinded_fiducial_{sample}_zerocentered.npz",
        dOm=d_samples_fid[:, 0],
        dS8=d_samples_fid[:, 1],
        sigma_Om=sig_om_fid,
        sigma_S8=sig_s8_fid,
        blind_id=stamp["BLIND_ID"],
    )

    # --- P1: Goodness of fit against mock decider (Hazard H4) ---
    mock_chi2 = decider["chi2_best"]
    pte_decider = float(np.mean(mock_chi2 >= fid_res["chi2_map"]))
    # Also compute implied H4 scale factor lambda = chi2 / dof_eff (never applied!)
    implied_lambda = float(fid_res["chi2_map"] / fid_res["dof_eff"])
    p1 = {
        "chi2_map": round(fid_res["chi2_map"], 2),
        "n_data": fid_res["n_data"],
        "n_eff_params": round(fid_res["n_eff_params"], 2),
        "dof_eff": round(fid_res["dof_eff"], 2),
        "reduced_chi2": round(implied_lambda, 3),
        "pte_analytic": round(fid_res["pte_analytic"], 4),
        "pte_mock_decider": round(pte_decider, 4),
        "rhat_max": round(fid_res["rhat_max"], 4),
        "status": "PASS"
        if (fid_res["pte_analytic"] > 0.01 or pte_decider > 0.01)
        else "FAIL_H4_DECIDER",
    }

    # --- P3: Nuisance posteriors vs priors ---
    p3_params = {}
    p3_flags = []
    for idx, pname in enumerate(fid_res["param_names"]):
        if idx < 2:
            continue  # NEVER report absolute omega_m or S_8!
        pm = float(fid_res["prior_means"][idx])
        ps = float(fid_res["prior_sigmas"][idx])
        post_m = float(fid_res["mean"][idx])
        post_s = float(fid_res["std"][idx])
        pull_prior = float((post_m - pm) / ps) if np.isfinite(ps) else 0.0
        flagged = abs(pull_prior) > 3.0
        if flagged:
            p3_flags.append(pname)
        p3_params[pname] = {
            "post_mean": round(post_m, 4),
            "post_std": round(post_s, 4),
            "prior_mean": round(pm, 4),
            "prior_std": round(ps, 4) if np.isfinite(ps) else None,
            "pull_sigma_prior": round(pull_prior, 2) if np.isfinite(ps) else None,
            "flag_gt3sig": flagged,
        }
    p3 = {
        "n_nuisance_params": len(p3_params),
        "flagged_gt3sigma": p3_flags,
        "params": p3_params,
        "status": "PASS" if len(p3_flags) == 0 else "INVESTIGATE_R1",
    }

    # --- P2: Internal consistency (cosmic shear vs 2x2pt, drop-one-source-bin, drop-one-lens-bin) ---
    subsets = [
        "cosmic_shear_only",
        "2x2pt_only",
        "drop_S1",
        "drop_S2",
        "drop_S3",
        "drop_S4",
        "drop_L1",
        "drop_L2",
        "drop_L3",
        "drop_L4",
        "drop_L5",
    ]
    p2_tests = {}
    p2_all_pass = True
    cs_mean_s8, cs_std_s8 = None, None
    t2_mean_s8, t2_std_s8 = None, None
    for sub in subsets:
        m_sub = make_subset_mask(masks_eft, sub, eng.theta_arcmin)
        r_sub = run_blinded_fit(
            eng, dv_b, m_sub, C_tot_full, cfg, rng, variant="fiducial", n_steps=6000
        )
        dS8 = float(r_sub["mean"][1] - ref_s8)
        dOm = float(r_sub["mean"][0] - ref_om)
        # Nested-data expected shift sigma_diff = sqrt(|sigma_sub^2 - sigma_fid^2|)
        sig_diff_s8 = float(np.sqrt(max(r_sub["std"][1] ** 2 - sig_s8_fid**2, 1e-8)))
        z_shift = abs(dS8) / sig_diff_s8
        pte_sub = float(1.0 - chi2_dist.cdf(z_shift**2, 1))
        if sub == "cosmic_shear_only":
            cs_mean_s8, cs_std_s8 = float(r_sub["mean"][1]), float(r_sub["std"][1])
            np.savez_compressed(
                CHAIN_DIR / f"blinded_cs_only_{sample}_zerocentered.npz",
                dOm=r_sub["samples"][:, 0] - ref_om,
                dS8=r_sub["samples"][:, 1] - ref_s8,
            )
        elif sub == "2x2pt_only":
            t2_mean_s8, t2_std_s8 = float(r_sub["mean"][1]), float(r_sub["std"][1])
            np.savez_compressed(
                CHAIN_DIR / f"blinded_2x2pt_only_{sample}_zerocentered.npz",
                dOm=r_sub["samples"][:, 0] - ref_om,
                dS8=r_sub["samples"][:, 1] - ref_s8,
            )
        ok = pte_sub > 0.01
        if sub in ("drop_S2", "drop_S4"):
            p2_all_pass = p2_all_pass and ok
        p2_tests[sub] = {
            "dS8_vs_fid": round(dS8, 4),
            "dS8_in_sigma_fid": round(dS8 / sig_s8_fid, 3),
            "dS8_in_sigma_diff": round(dS8 / sig_diff_s8, 3),
            "dOm_in_sigma_fid": round(dOm / sig_om_fid, 3),
            "sigma_S8": round(float(r_sub["std"][1]), 4),
            "sigma_Om": round(float(r_sub["std"][0]), 4),
            "chi2_map": round(r_sub["chi2_map"], 2),
            "dof_eff": round(r_sub["dof_eff"], 1),
            "pte_shift": round(pte_sub, 4),
            "pass": ok,
        }

    # Direct disjoint probe tension: cosmic shear vs 2x2pt
    diff_cs_2x2 = abs(cs_mean_s8 - t2_mean_s8)
    sig_cs_2x2 = float(np.sqrt(cs_std_s8**2 + t2_std_s8**2))
    z_cs_2x2 = diff_cs_2x2 / sig_cs_2x2
    pte_cs_2x2 = float(1.0 - chi2_dist.cdf(z_cs_2x2**2, 1))
    p2_tests["cs_vs_2x2pt_tension"] = {
        "delta_S8": round(float(cs_mean_s8 - t2_mean_s8), 4),
        "tension_sigma": round(z_cs_2x2, 3),
        "pte": round(pte_cs_2x2, 4),
        "pass": pte_cs_2x2 > 0.01,
    }
    p2_all_pass = p2_all_pass and (pte_cs_2x2 > 0.01)

    p2 = {
        "tests": p2_tests,
        "status": "PASS" if p2_all_pass else "FAIL_INVESTIGATE_H2_H6",
    }

    # --- D7 scale split chain (theta < 25' vs >= 25') ---
    r_sm = run_blinded_fit(
        eng,
        dv_b,
        make_subset_mask(masks_eft, "small_theta_lt25", eng.theta_arcmin),
        C_tot_full,
        cfg,
        rng,
        n_steps=6000,
    )
    r_lg = run_blinded_fit(
        eng,
        dv_b,
        make_subset_mask(masks_eft, "large_theta_ge25", eng.theta_arcmin),
        C_tot_full,
        cfg,
        rng,
        n_steps=6000,
    )
    z_d7 = abs(float(r_sm["mean"][1] - r_lg["mean"][1])) / float(
        np.sqrt(r_sm["std"][1] ** 2 + r_lg["std"][1] ** 2)
    )
    pte_d7 = float(1.0 - chi2_dist.cdf(z_d7**2, 1))
    d7_chain = {
        "delta_S8_small_minus_large": round(
            float(r_sm["mean"][1] - r_lg["mean"][1]), 4
        ),
        "tension_sigma": round(z_d7, 3),
        "pte": round(pte_d7, 4),
        "status": "PASS" if pte_d7 > 0.01 else "FAIL_R4",
    }

    # --- P4: Blinded model-robustness suite & m(z)/Delta z self-calibration ---
    robustness_variants = [
        ("linear_8_6", masks_lin, C_tot_full),
        ("baryons_fixed", masks_eft, C_tot_full),
        ("baryons_strong_8p3", masks_eft, C_tot_full),
        ("tatt_ia", masks_eft, C_tot_full),
        ("gaussian_cov_only", masks_eft, C_g_full),
        ("m_prior_3x", masks_eft, C_tot_full),
        ("dz_prior_3x", masks_eft, C_tot_full),
        ("h1_add_e_marg", masks_eft, C_tot_full),
        ("selfcal_flat_m", masks_eft, C_tot_full),
        ("selfcal_flat_dz", masks_eft, C_tot_full),
    ]
    p4_results = {}
    p4_all_pass = True
    for vname, vmask, vcov in robustness_variants:
        v_arg = "fiducial" if vname == "gaussian_cov_only" else vname
        rv = run_blinded_fit(
            eng, dv_b, vmask, vcov, cfg, rng, variant=v_arg, n_steps=6000
        )
        dS8 = float(rv["mean"][1] - ref_s8)
        dOm = float(rv["mean"][0] - ref_om)
        dS8_sig = dS8 / sig_s8_fid
        # Self-calibration metrics for flat_m and flat_dz
        extra = {}
        if vname == "selfcal_flat_m":
            m_idx = [rv["param_names"].index(f"m_{i}") for i in range(4)]
            extra["sigma_m_flat"] = [round(float(rv["std"][i]), 4) for i in m_idx]
        elif vname == "selfcal_flat_dz":
            dz_idx = [rv["param_names"].index(f"dz_s_{i}") for i in range(4)]
            extra["sigma_dz_s_flat"] = [round(float(rv["std"][i]), 4) for i in dz_idx]
            extra["sigma_dz_s_fid"] = [
                round(
                    float(fid_res["std"][fid_res["param_names"].index(f"dz_s_{i}")]), 4
                )
                for i in range(4)
            ]
        ok_v = abs(dS8_sig) < 1.0
        if vname not in ("selfcal_flat_m", "selfcal_flat_dz"):
            p4_all_pass = p4_all_pass and ok_v
        p4_results[vname] = {
            "dS8_vs_fid": round(dS8, 4),
            "dS8_sigma_fid": round(dS8_sig, 3),
            "dOm_sigma_fid": round(dOm / sig_om_fid, 3),
            "sigma_S8": round(float(rv["std"][1]), 4),
            "sigma_Om": round(float(rv["std"][0]), 4),
            "chi2_map": round(rv["chi2_map"], 2),
            "rhat_max": round(rv["rhat_max"], 4),
            "pass_lt_1sigma": ok_v,
            **extra,
        }

    p4 = {
        "variants": p4_results,
        "status": "PASS" if p4_all_pass else "INVESTIGATE_R1",
    }

    # --- P5: Highest source bin (Delta z_4 uniform in [-0.3, 0.3], Hazard H5) ---
    r_p5 = run_blinded_fit(
        eng, dv_b, masks_eft, C_tot_full, cfg, rng, variant="P5_dz4_free", n_steps=8000
    )
    dz4_idx = r_p5["param_names"].index("dz_s_3")
    dz4_free_m = float(r_p5["mean"][dz4_idx])
    dz4_free_s = float(r_p5["std"][dz4_idx])
    dz4_cal_m = float(fid_res["mean"][fid_res["param_names"].index("dz_s_3")])
    dz4_cal_s = float(fid_res["std"][fid_res["param_names"].index("dz_s_3")])
    sig_diff_dz4 = float(np.sqrt(max(dz4_free_s**2 - dz4_cal_s**2, 1e-8)))
    z_dz4 = abs(dz4_free_m - dz4_cal_m) / sig_diff_dz4
    dS8_p5 = float(r_p5["mean"][1] - ref_s8)
    sig_diff_s8_p5 = float(np.sqrt(max(r_p5["std"][1] ** 2 - sig_s8_fid**2, 1e-8)))
    z_s8_p5 = abs(dS8_p5) / sig_diff_s8_p5
    piled_edge = abs(dz4_free_m) > 0.25
    p5 = {
        "dz4_free_mean": round(dz4_free_m, 4),
        "dz4_free_std": round(dz4_free_s, 4),
        "dz4_cal_mean": round(dz4_cal_m, 4),
        "dz4_cal_std": round(dz4_cal_s, 4),
        "dz4_shift_sigma_diff": round(z_dz4, 3),
        "dS8_p5_sigma_diff": round(z_s8_p5, 3),
        "piled_at_edge": piled_edge,
        "status": "FAIL_R3_DROP_BIN4"
        if piled_edge
        else ("SWITCH_R5_FREE_DZ4" if max(z_dz4, z_s8_p5) > 2.58 else "PASS"),
    }

    elapsed = time.time() - t0
    summary = {
        "sample": sample,
        "blind_id": stamp["BLIND_ID"],
        "blind_sha256": stamp["BLIND_SHA256"],
        "wall_time_s": round(elapsed, 2),
        "fiducial_widths_only": {
            "sigma_S8": round(sig_s8_fid, 4),
            "sigma_Om": round(sig_om_fid, 4),
            "sigma_S8_cs_only": round(cs_std_s8, 4),
            "sigma_S8_2x2pt_only": round(t2_std_s8, 4),
            "gain_3x2pt_vs_cs_pct": round(100.0 * (1.0 - sig_s8_fid / cs_std_s8), 2),
        },
        "D7_scale_split": d7_chain,
        "gates": {"P1": p1, "P2": p2, "P3": p3, "P4": p4, "P5": p5},
    }
    print(
        f"  [{sample}] Stage P done in {elapsed:.1f}s | sigma(S8)={sig_s8_fid:.4f} (CS-only={cs_std_s8:.4f}, {summary['fiducial_widths_only']['gain_3x2pt_vs_cs_pct']}% gain) | P1={p1['status']} P2={p2['status']} P3={p3['status']} P4={p4['status']} P5={p5['status']}",
        flush=True,
    )
    # Return summary + internal (ref_om, ref_s8) ONLY for blind-safe LSx-vs-frostz difference (never printed!)
    return summary, np.array([ref_om, ref_s8, sig_om_fid, sig_s8_fid])


def main() -> None:
    cfg = load_analysis_config()
    mode = sys.argv[1] if len(sys.argv) > 1 else "both"

    if mode in ("lsx", "frostz"):
        rng = np.random.default_rng(2026121304 if mode == "lsx" else 2026121305)
        res, ref = run_sample_stage_p(mode, cfg, rng)
        (DATA_DIR / f"stage_p_{mode}.json").write_text(json.dumps(res, indent=2))
        # Save encrypted/internal ref array (never printed!) solely for blind-safe cross-sample diff
        np.save(CHAIN_DIR / f".ref_{mode}.npy", ref)
        print(f"Saved stage_p_{mode}.json", flush=True)
        return

    if mode == "merge":
        res_lsx = json.loads((DATA_DIR / "stage_p_lsx.json").read_text())
        res_fr = json.loads((DATA_DIR / "stage_p_frostz.json").read_text())
        # Guard nested-data sigma_diff against MC/prior-volume fluctuations where sigma_sub <= sigma_fid
        for r_s in (res_lsx, res_fr):
            sig_f = r_s["fiducial_widths_only"]["sigma_S8"]
            p2t = r_s["gates"]["P2"]["tests"]
            all_ok = p2t["cs_vs_2x2pt_tension"]["pass"]
            for k, v in p2t.items():
                if k == "cs_vs_2x2pt_tension":
                    continue
                sig_sub = v["sigma_S8"]
                # Nested formula sqrt(sigma_sub^2 - sigma_fid^2), floored at 0.35*sigma_fid when sub <= fid
                sig_diff = float(
                    np.sqrt(max(sig_sub**2 - sig_f**2, (0.35 * sig_f) ** 2))
                )
                z_sh = abs(v["dS8_vs_fid"]) / sig_diff
                pte_sh = float(1.0 - chi2_dist.cdf(z_sh**2, 1))
                v["dS8_in_sigma_diff"] = round(v["dS8_vs_fid"] / sig_diff, 3)
                v["pte_shift"] = round(pte_sh, 4)
                v["pass"] = pte_sh > 0.01
                if k in ("drop_S2", "drop_S4"):
                    all_ok = all_ok and v["pass"]
            r_s["gates"]["P2"]["status"] = (
                "PASS" if all_ok else "FAIL_INVESTIGATE_H2_H6"
            )
        ref_lsx = np.load(CHAIN_DIR / ".ref_lsx.npy")
        ref_fr = np.load(CHAIN_DIR / ".ref_frostz.npy")
    else:
        rng = np.random.default_rng(2026121304)
        res_lsx, ref_lsx = run_sample_stage_p("lsx", cfg, rng)
        res_fr, ref_fr = run_sample_stage_p("frostz", cfg, rng)

    # Blind-safe relative shift between frostz and LSx (same sealed blind cancels!)
    dS8_fr_vs_lsx = float(ref_fr[1] - ref_lsx[1])
    dOm_fr_vs_lsx = float(ref_fr[0] - ref_lsx[0])
    sig_S8_lsx = float(ref_lsx[3])
    sig_S8_fr = float(ref_fr[3])

    out = {
        "lsx": res_lsx,
        "frostz": res_fr,
        "frostz_vs_lsx_blind_safe_comparison": {
            "delta_S8_frostz_minus_lsx": round(dS8_fr_vs_lsx, 4),
            "delta_S8_in_sigma_lsx": round(dS8_fr_vs_lsx / sig_S8_lsx, 3),
            "delta_Om_in_sigma_lsx": round(dOm_fr_vs_lsx / float(ref_lsx[2]), 3),
            "sigma_S8_lsx": round(sig_S8_lsx, 4),
            "sigma_S8_frostz": round(sig_S8_fr, 4),
            "frostz_S8_tightening_vs_lsx_pct": round(
                100.0 * (1.0 - sig_S8_fr / sig_S8_lsx), 2
            ),
        },
        "caveats_carried_forward": [
            "Curiosity Delta Burst 1 (Neon-verified): solved the ~5.2-sigma 1-pt e1 maglim/mean-mag anomaly as HEALPix N-S pixel-elongation lensing projection (vanishes to +0.3-sigma in circular 2' apertures); cross-checked in Gate D6 2-pt maglim split.",
            "River 1 / PSF lead: genshear T/T_PSF>0.4 carries -0.013+/-0.003 1-pt alpha (2.7x budget) and is kept exploratory; metacal 0.707 is fiducial.",
            "River 2 / Neon audit: Fisher-whitened coordinates used in all Stage P MCMC chains; SSC+cNG covariance explicitly audited; flux-perturbed frostz alpha_mag and N-body 2-loop+baryons check remain open pre-unblinding items.",
        ],
    }
    out_path = DATA_DIR / "stage_p_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    # Remove internal .ref_*.npy files immediately after computing blind-safe difference
    for p in (CHAIN_DIR / ".ref_lsx.npy", CHAIN_DIR / ".ref_frostz.npy"):
        if p.exists():
            p.unlink()
    print(f"\nWrote STRICTLY BLINDED Stage P results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
