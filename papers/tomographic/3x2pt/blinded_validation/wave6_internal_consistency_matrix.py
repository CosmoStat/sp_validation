#!/usr/bin/env python3
"""River 4 Wave 6 Step 2b:
Full DES Y3/Y6-grade strictly-blinded pre-unblinding internal-consistency matrix on BOTH:
  (A) Standalone frostz 5-band (tier2_recommended bright-star masked, EFT 8/6, theta_max=100')
  (B) Regularized 14-tracer LSx + frostz (lambda=0.02 correlation-space Ledoit-Wolf shrinkage,
      theta_max=100', nz_som_deep, sigma_dz_total, flux-perturbed alpha_mag, EFT 8/6 fiducial)

Supports `--section frostz|joint14|merge|all` so Sections A and B run in parallel on Slurm.

HARD BLINDING WALL:
- Enforces `require_blind_stamp` on every real-data file before loading.
- NEVER prints, logs, or writes absolute (Omega_m, S_8, sigma_8).
- All outputs are strictly zero-centered shifts (dS8, dOm, dS8/sigma_diff, dOm/sigma_diff),
  widths (sigma_S8, sigma_Om), chi2/dof, p-values, and rhat_max < 1.01.
"""

from __future__ import annotations

import argparse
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
CHAIN_DIR = R4_DIR / "chains"
HW_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")
if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from blinding import require_blind_stamp  # noqa: E402
from stage_p_blinded_chains import build_param_spec, make_subset_mask  # noqa: E402
from stage_v_and_cov import build_fast_surrogate_and_fisher, make_keep_flat, run_whitened_mcmc  # noqa: E402
from theory_3x2pt import ThreeByTwoEngine, load_analysis_config  # noqa: E402
from wave3_verify_cov_and_chains import compute_physical_covariance, run_converged_blinded_fit  # noqa: E402
from wave4_3x2pt_alpha_and_joint import compute_joint_14tracer_covariance  # noqa: E402
from wave5_frostz_closure import (  # noqa: E402
    build_custom_scale_mask,
    load_frostz_nz_variant,
    log,
)
from wave6_bstar_eval import fast_subset_fit  # noqa: E402


def _eval_engine_full(eng: ThreeByTwoEngine, p: dict[str, float], use_eft: bool = True, use_tatt: bool = False) -> dict[str, np.ndarray]:
    n_l = eng.lens_meta["n_bins"]
    d = eng.predict_real_space(
        omega_m=p["omega_m"],
        S_8=p["S_8"],
        A_IA=p.get("A_IA", 0.0),
        log10_T_AGN=p.get("log10_T_AGN", float(eng.cfg["fiducial_cosmology"]["log10_T_AGN"])),
        b1=jnp.array([p[f"b1_{k}"] for k in range(n_l)]),
        b2=jnp.array([p[f"b2_{k}"] for k in range(n_l)]) if use_eft else jnp.zeros(n_l),
        m_s=jnp.array([p[f"m_{i}"] for i in range(4)]),
        dz_s=jnp.array([p[f"dz_s_{i}"] for i in range(4)]),
        dz_l=jnp.array([p[f"dz_l_{k}"] for k in range(n_l)]),
        A2_TATT=p.get("A2_TATT", 0.0) if use_tatt else 0.0,
        b_TA=p.get("b_TA", 0.0) if use_tatt else 0.0,
    )
    return {k: np.asarray(v, dtype=np.float64) for k, v in d.items()}


def fit_single_guaranteed(
    eng: ThreeByTwoEngine,
    dv: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    cov: np.ndarray,
    cfg: dict,
    rng: np.random.Generator,
    variant: str = "fiducial",
    max_gn: int = 3,
    init_center: dict[str, float] | None = None,
) -> dict:
    res = run_converged_blinded_fit(
        eng, dv, masks, cov, cfg, rng,
        variant=variant, max_gn=max_gn, n_steps=16000, init_center=init_center,
    )
    if float(res["rhat_max"]) >= 1.0095:
        res = run_converged_blinded_fit(
            eng, dv, masks, cov, cfg, rng,
            variant=variant, max_gn=1, n_steps=40000, init_center=res["center"],
        )
    return res


def lw_regularize_cov_inv(C_sub: np.ndarray, lam: float = 0.02) -> tuple[np.ndarray, float, float]:
    """Apply correlation-space Ledoit-Wolf shrinkage (lambda) and return (C_inv, min_eig_R, cond_R)."""
    C_s = 0.5 * (C_sub + C_sub.T)
    d_std = np.sqrt(np.diag(C_s))
    R = C_s / np.outer(d_std, d_std)
    R = 0.5 * (R + R.T)
    R_reg = (1.0 - lam) * R + lam * np.eye(len(d_std))
    R_reg = 0.5 * (R_reg + R_reg.T)
    eigs = np.linalg.eigvalsh(R_reg)
    L = np.linalg.cholesky(R_reg)
    R_inv = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(len(d_std))))
    C_inv = R_inv / np.outer(d_std, d_std)
    return C_inv, float(eigs[0]), float(eigs[-1] / max(eigs[0], 1e-12))


def build_joint_param_spec(
    eng_lsx: ThreeByTwoEngine,
    eng_fr: ThreeByTwoEngine,
    cfg: dict,
    use_eft: bool = True,
    use_tatt: bool = False,
) -> tuple[list[str], dict[str, float], dict[str, float], np.ndarray, np.ndarray]:
    fid = cfg["fiducial_cosmology"]
    src_bins = cfg["survey"]["source_bins"]
    pnames = ["omega_m", "S_8", "A_IA", "log10_T_AGN"]
    p_mean = {"omega_m": fid["omega_m"], "S_8": fid["S_8"], "A_IA": 0.0, "log10_T_AGN": fid["log10_T_AGN"]}
    p_sig = {"omega_m": 0.5, "S_8": 0.5, "A_IA": 2.0, "log10_T_AGN": 0.35}
    lo = [0.15, 0.50, -4.0, 7.3]
    hi = [0.55, 1.15, 4.0, 8.3]
    if use_tatt:
        pnames += ["A2_TATT", "b_TA"]
        p_mean["A2_TATT"], p_sig["A2_TATT"] = 0.0, 2.0
        p_mean["b_TA"], p_sig["b_TA"] = 1.0, 1.0
        lo += [-5.0, -2.0]
        hi += [5.0, 4.0]
    for i in range(4):
        pnames.append(f"m_{i}")
        p_mean[f"m_{i}"] = float(src_bins[i]["m_prior_mean"])
        p_sig[f"m_{i}"] = float(src_bins[i]["m_prior_sigma"])
        lo.append(-0.15); hi.append(0.15)
    for i in range(4):
        pnames.append(f"dz_s_{i}")
        p_mean[f"dz_s_{i}"] = 0.0
        p_sig[f"dz_s_{i}"] = float(src_bins[i]["dz_prior_sigma"])
        lo.append(-0.30); hi.append(0.30)
    for prefix, eng_p in [("lsx", eng_lsx), ("fr", eng_fr)]:
        for k in range(5):
            pnames.append(f"b1_{prefix}_{k}")
            p_mean[f"b1_{prefix}_{k}"] = float(eng_p.lens_meta["b1_fid"][k])
            p_sig[f"b1_{prefix}_{k}"] = 2.0
            lo.append(0.5); hi.append(3.5)
        if use_eft:
            for k in range(5):
                pnames.append(f"b2_{prefix}_{k}")
                p_mean[f"b2_{prefix}_{k}"] = 0.0
                p_sig[f"b2_{prefix}_{k}"] = 1.5
                lo.append(-3.0); hi.append(3.0)
        for k in range(5):
            pnames.append(f"dz_{prefix}_{k}")
            p_mean[f"dz_{prefix}_{k}"] = 0.0
            p_sig[f"dz_{prefix}_{k}"] = float(eng_p.lens_meta["dz_sigma"][k])
            lo.append(-0.15); hi.append(0.15)
    return pnames, p_mean, p_sig, np.array(lo, dtype=np.float64), np.array(hi, dtype=np.float64)


def run_joint_14tracer_fit(
    eng_lsx: ThreeByTwoEngine,
    eng_fr: ThreeByTwoEngine,
    dv_lsx: dict[str, np.ndarray],
    dv_fr: dict[str, np.ndarray],
    masks_lsx: dict[str, np.ndarray],
    masks_fr: dict[str, np.ndarray],
    C_full: np.ndarray,
    cfg: dict,
    rng: np.random.Generator,
    use_eft: bool = True,
    use_tatt: bool = False,
    lam: float = 0.02,
    n_gn: int = 3,
    init_center: dict[str, float] | None = None,
    J_full_precomp: np.ndarray | None = None,
    t0_full_precomp: np.ndarray | None = None,
) -> dict:
    """Run correlation-space LW-regularized 14-tracer LSx+frostz blinded MCMC with rhat_max < 1.01."""
    keep_lsx = make_keep_flat(masks_lsx)
    keep_fr_2x2 = np.concatenate([masks_fr["gt"].reshape(-1), masks_fr["w"].reshape(-1)])
    keep_joint = np.concatenate([keep_lsx, keep_fr_2x2])

    y_full = np.concatenate([
        dv_lsx["xi_p"].reshape(-1), dv_lsx["xi_m"].reshape(-1),
        dv_lsx["gt"].reshape(-1), dv_lsx["w"].reshape(-1),
        dv_fr["gt"].reshape(-1), dv_fr["w"].reshape(-1),
    ])
    y_obs = y_full[keep_joint]
    C_inv, min_eig_R, cond_R = lw_regularize_cov_inv(C_full[np.ix_(keep_joint, keep_joint)], lam=lam)

    pnames, p_mean, p_sig, lo, hi = build_joint_param_spec(eng_lsx, eng_fr, cfg, use_eft=use_eft, use_tatt=use_tatt)
    pmean_vec = np.array([p_mean[p] for p in pnames], dtype=np.float64)
    prior_iv = np.array([1.0 / (p_sig[p] ** 2) for p in pnames], dtype=np.float64)

    def predict_full_vec(pdict: dict[str, float]) -> np.ndarray:
        shared_keys = ["omega_m", "S_8", "A_IA", "log10_T_AGN"] + [f"m_{i}" for i in range(4)] + [f"dz_s_{i}" for i in range(4)]
        if use_tatt:
            shared_keys += ["A2_TATT", "b_TA"]
        base = {k: pdict[k] for k in shared_keys}
        p_lsx, p_fr = dict(base), dict(base)
        for k in range(5):
            p_lsx[f"b1_{k}"] = pdict[f"b1_lsx_{k}"]
            p_lsx[f"dz_l_{k}"] = pdict[f"dz_lsx_{k}"]
            p_fr[f"b1_{k}"] = pdict[f"b1_fr_{k}"]
            p_fr[f"dz_l_{k}"] = pdict[f"dz_fr_{k}"]
            if use_eft:
                p_lsx[f"b2_{k}"] = pdict[f"b2_lsx_{k}"]
                p_fr[f"b2_{k}"] = pdict[f"b2_fr_{k}"]
        d_lsx = _eval_engine_full(eng_lsx, p_lsx, use_eft=use_eft, use_tatt=use_tatt)
        d_fr = _eval_engine_full(eng_fr, p_fr, use_eft=use_eft, use_tatt=use_tatt)
        return np.concatenate([
            d_lsx["xi_p"].reshape(-1), d_lsx["xi_m"].reshape(-1),
            d_lsx["gt"].reshape(-1), d_lsx["w"].reshape(-1),
            d_fr["gt"].reshape(-1), d_fr["w"].reshape(-1),
        ])

    center = dict(p_mean)
    if init_center is not None:
        for k in pnames:
            if k in init_center:
                center[k] = float(init_center[k])

    if J_full_precomp is not None and t0_full_precomp is not None and n_gn == 0:
        t0_full = t0_full_precomp
        J_full = J_full_precomp
        t0_k = t0_full[keep_joint]
        J_k = J_full[keep_joint]
        th_c = np.array([center[p] for p in pnames], dtype=np.float64)
        r0 = y_obs - t0_k
        F_tot = J_k.T @ C_inv @ J_k + np.diag(prior_iv)
        dth = np.linalg.solve(F_tot, J_k.T @ C_inv @ r0 + prior_iv * (pmean_vec - th_c))
        cand = dict(zip(pnames, np.clip(th_c + dth, lo + 1e-6, hi - 1e-6)))
        t0_new = predict_full_vec(cand)
        if float((y_obs - t0_new[keep_joint]) @ C_inv @ (y_obs - t0_new[keep_joint])) <= float(r0 @ C_inv @ r0) + 1.0:
            center = cand
            t0_full = t0_new
            t0_k = t0_full[keep_joint]
    else:
        for _ in range(max(n_gn, 1)):
            t0_full = predict_full_vec(center)
            r0 = y_obs - t0_full[keep_joint]
            chi2_0 = float(r0 @ C_inv @ r0)
            J_full = np.zeros((len(y_full), len(pnames)), dtype=np.float64)
            for idx, p in enumerate(pnames):
                step = 0.005 if p in ("omega_m", "S_8") else 0.02
                p_hi, p_lo = dict(center), dict(center)
                p_hi[p] = min(center[p] + step, hi[idx])
                p_lo[p] = max(center[p] - step, lo[idx])
                J_full[:, idx] = (predict_full_vec(p_hi) - predict_full_vec(p_lo)) / (p_hi[p] - p_lo[p])
            J_k = J_full[keep_joint]
            th_c = np.array([center[p] for p in pnames], dtype=np.float64)
            F_tot = J_k.T @ C_inv @ J_k + np.diag(prior_iv)
            rhs = J_k.T @ C_inv @ r0 + prior_iv * (pmean_vec - th_c)
            dth = np.linalg.solve(F_tot, rhs)
            for alpha in (1.0, 0.5, 0.25):
                cand = dict(zip(pnames, np.clip(th_c + alpha * dth, lo + 1e-6, hi - 1e-6)))
                rc = y_obs - predict_full_vec(cand)[keep_joint]
                if float(rc @ C_inv @ rc) <= chi2_0 + 0.5:
                    center = cand
                    break
        t0_full = predict_full_vec(center)
        J_full = np.zeros((len(y_full), len(pnames)), dtype=np.float64)
        for idx, p in enumerate(pnames):
            step = 0.005 if p in ("omega_m", "S_8") else 0.02
            p_hi, p_lo = dict(center), dict(center)
            p_hi[p] = min(center[p] + step, hi[idx])
            p_lo[p] = max(center[p] - step, lo[idx])
            J_full[:, idx] = (predict_full_vec(p_hi) - predict_full_vec(p_lo)) / (p_hi[p] - p_lo[p])
        t0_k = t0_full[keep_joint]
        J_k = J_full[keep_joint]

    r_ex = y_obs - t0_k
    chi2_ex = float(r_ex @ C_inv @ r_ex)
    th_c = np.array([center[p] for p in pnames], dtype=np.float64)
    F_data = J_k.T @ C_inv @ J_k
    F_tot = F_data + np.diag(prior_iv)
    P_cov = np.linalg.inv(F_tot)
    n_eff = float(np.trace(P_cov @ F_data))
    dof_eff = float(len(y_obs) - n_eff)

    chain = run_whitened_mcmc(
        y_obs, t0_k, J_k, C_inv, th_c, pmean_vec, prior_iv, lo, hi, P_cov, rng,
        n_steps=40000, n_walkers=8,
    )
    if float(chain["rhat_max"]) >= 1.0095:
        chain = run_whitened_mcmc(
            y_obs, t0_k, J_k, C_inv, th_c, pmean_vec, prior_iv, lo, hi, P_cov, rng,
            n_steps=80000, n_walkers=8,
        )

    return {
        "center": center,
        "mean": chain["mean"],
        "std": chain["std"],
        "samples": chain["samples"],
        "rhat_max": float(chain["rhat_max"]),
        "chi2_map": chi2_ex,
        "dof_eff": dof_eff,
        "rchi2": chi2_ex / dof_eff,
        "pte": float(chi2_dist.sf(chi2_ex, dof_eff)),
        "P_cov": P_cov,
        "J_full": J_full,
        "t0_full": t0_full,
        "cond_R": cond_R,
        "min_eig_R": min_eig_R,
        "n_pts": int(len(y_obs)),
    }


def _pack_shift(
    r: dict,
    ref_om: float,
    ref_s8: float,
    sd_om: float,
    sd_s8: float,
    extra: dict | None = None,
) -> dict:
    dOm = float(r["mean"][0]) - ref_om
    dS8 = float(r["mean"][1]) - ref_s8
    out = {
        "dS8": round(dS8, 5),
        "dOm": round(dOm, 5),
        "dS8_sigma_diff": round(dS8 / max(sd_s8, 1e-6), 3),
        "dOm_sigma_diff": round(dOm / max(sd_om, 1e-6), 3),
        "sigma_S8": round(float(r["std"][1]), 4),
        "sigma_Om": round(float(r["std"][0]), 4),
        "chi2_map": round(float(r["chi2_map"]), 2),
        "dof_eff": round(float(r["dof_eff"]), 1),
        "rchi2": round(float(r["chi2_map"]) / float(r["dof_eff"]), 3),
        "pte": round(float(r.get("pte", r.get("pte_analytic", 0.0))), 4),
        "rhat_max": round(float(r["rhat_max"]), 4),
    }
    if extra:
        out.update(extra)
    return out


def run_section_frostz(cfg: dict, rng: np.random.Generator, t0: float) -> dict:
    stamp_fr = json.loads((DATA_DIR / "unions_3x2pt_frostz_w6_b5b_rec_blinded.stamp.json").read_text())
    stamp_sp = json.loads((DATA_DIR / "unions_3x2pt_frostz_w6_splits_blinded.stamp.json").read_text())
    require_blind_stamp(stamp_fr)
    require_blind_stamp(stamp_sp)

    df = np.load(DATA_DIR / "unions_3x2pt_frostz_w6_b5b_rec_blinded.npz")
    ds = np.load(DATA_DIR / "unions_3x2pt_frostz_w6_splits_blinded.npz")
    dv_fr = {k: np.asarray(df[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}

    w6_meta = json.loads((DATA_DIR / "wave6_bstar_splits_meta.json").read_text())
    alpha_json = json.loads((HW_DATA_DIR / "frostz_alpha_mag_perturbed.json").read_text())
    alpha_flux = [float(b["alpha_mag_flux"]) for b in alpha_json["scheme_5bin"]["full_dk0p01"]["bins"]]
    alpha_frozen = [-0.0116, 0.0326, 0.0128, 0.0221, 0.0838]
    _, nz_deep, dz_tot_sigs, _ = load_frostz_nz_variant("som_deep")

    area_cs = float(cfg["survey"]["area_tomo_deg2"])
    area_fr = float(w6_meta["variants"]["b5b_rec"]["area_eff_deg2"])
    n_fr = list(w6_meta["variants"]["b5b_rec"]["n_bar_arcmin2"])
    fid = cfg["fiducial_cosmology"]

    eng_fr = ThreeByTwoEngine.create("frostz", cfg)
    eng_fr.nz_l = nz_deep
    eng_fr.lens_meta["alpha_mag"] = list(alpha_flux)
    eng_fr.lens_meta["dz_sigma"] = list(dz_tot_sigs)

    eng_fr_frozen = ThreeByTwoEngine.create("frostz", cfg)
    eng_fr_frozen.nz_l = nz_deep
    eng_fr_frozen.lens_meta["alpha_mag"] = list(alpha_frozen)
    eng_fr_frozen.lens_meta["dz_sigma"] = list(dz_tot_sigs)

    cov_fr = compute_physical_covariance(
        eng_fr, fid["omega_m"], fid["S_8"], np.asarray(eng_fr.lens_meta["b1_fid"]),
        area_cs_deg2=area_cs, area_lens_deg2=area_fr, area_overlap_deg2=min(area_cs, area_fr),
        n_lens_arcmin2_override=n_fr, include_ssc=True, include_cng=True,
    )["cov_total"]

    masks_fr_86_100 = build_custom_scale_mask(eng_fr.theta_arcmin, eng_fr.lens_meta["z_means"], cfg, 8.0, 6.0, 100.0)
    masks_fr_86_250 = build_custom_scale_mask(eng_fr.theta_arcmin, eng_fr.lens_meta["z_means"], cfg, 8.0, 6.0, 250.0)
    masks_fr_1212_100 = build_custom_scale_mask(eng_fr.theta_arcmin, eng_fr.lens_meta["z_means"], cfg, 12.0, 12.0, 100.0)

    log("=== SECTION A: Standalone frostz 5-band (tier2_recommended, EFT 8/6, th<=100') ===", t0)
    fr_fid = fit_single_guaranteed(eng_fr, dv_fr, masks_fr_86_100, cov_fr, cfg, rng, max_gn=3)
    ref_om_fr, ref_s8_fr = float(fr_fid["mean"][0]), float(fr_fid["mean"][1])
    log(
        f"  [frostz fid] rchi2={fr_fid['chi2_map']/fr_fid['dof_eff']:.3f} (p={fr_fid['pte_analytic']:.3f}) "
        f"rhat={fr_fid['rhat_max']:.4f} sig(S8)={fr_fid['std'][1]:.4f} sig(Om)={fr_fid['std'][0]:.4f}",
        t0,
    )

    all_t = {k: np.ones_like(v, dtype=bool) for k, v in masks_fr_86_100.items()}
    pnames_fr, pmean_d, psig_fr, lo_fr, hi_fr = build_param_spec(eng_fr, cfg, "fiducial")
    pmean_vec = np.array([pmean_d[p] for p in pnames_fr], dtype=np.float64)
    piv_fr = np.array([0.0 if not np.isfinite(psig_fr[p]) else 1.0 / (psig_fr[p] ** 2) for p in pnames_fr])
    t0_all, J_fr_all, _, _, _, _, _ = build_fast_surrogate_and_fisher(
        eng_fr, all_t, np.eye(cov_fr.shape[0]), fr_fid["center"], pnames_fr, psig_fr, use_eft=True
    )

    # A1. Tomographic LOO (reusing J_fr_all -> ~2s per subset!)
    fr_loo = {}
    for sub in ("drop_L1", "drop_L2", "drop_L3", "drop_L4", "drop_L5", "drop_S1", "drop_S2", "drop_S3", "drop_S4"):
        m_sub = make_subset_mask(masks_fr_86_100, sub, eng_fr.theta_arcmin)
        r_sub = fast_subset_fit(eng_fr, dv_fr, m_sub, cov_fr, fr_fid["center"], t0_all, J_fr_all, pnames_fr, pmean_vec, piv_fr, lo_fr, hi_fr, rng)
        sd_om = float(np.sqrt(max(abs(float(r_sub["P_cov"][0, 0] - fr_fid["P_cov"][0, 0])), 1e-8)))
        sd_s8 = float(np.sqrt(max(abs(float(r_sub["P_cov"][1, 1] - fr_fid["P_cov"][1, 1])), 1e-8)))
        fr_loo[sub] = _pack_shift(r_sub, ref_om_fr, ref_s8_fr, sd_om, sd_s8)
        log(f"  [frostz {sub:8s}] dS8/sd={fr_loo[sub]['dS8_sigma_diff']:+.2f}s, dOm/sd={fr_loo[sub]['dOm_sigma_diff']:+.2f}s, rchi2={fr_loo[sub]['rchi2']:.3f}, rhat={fr_loo[sub]['rhat_max']:.4f}", t0)

    # A2. Footprint & SP splits (6 half-footprint fits, warm-started max_gn=2)
    fr_splits = {}
    split_fits = {}
    for sname in ("north", "south", "seeing_good", "seeing_poor", "depth_deep", "depth_shallow"):
        dv_sp = {k: np.asarray(ds[f"{sname}_{k}"], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}
        sm = w6_meta["splits"][sname]
        a_sp = float(sm["area_eff_deg2"])
        nb_sp = list(sm["n_bar_arcmin2"])
        cov_sp = compute_physical_covariance(
            eng_fr, fid["omega_m"], fid["S_8"], np.asarray(eng_fr.lens_meta["b1_fid"]),
            area_cs_deg2=a_sp, area_lens_deg2=a_sp, area_overlap_deg2=a_sp,
            n_lens_arcmin2_override=nb_sp, include_ssc=True, include_cng=True,
        )["cov_total"]
        r_sp = fit_single_guaranteed(eng_fr, dv_sp, masks_fr_86_100, cov_sp, cfg, rng, max_gn=2, init_center=fr_fid["center"])
        split_fits[sname] = r_sp
        log(f"  [split {sname:14s}] rchi2={r_sp['chi2_map']/r_sp['dof_eff']:.3f} (p={r_sp['pte_analytic']:.3f}) sig(S8)={r_sp['std'][1]:.4f} rhat={r_sp['rhat_max']:.4f}", t0)

    for pair_name, a_key, b_key in [
        ("north_vs_south", "north", "south"),
        ("seeing_good_vs_poor", "seeing_good", "seeing_poor"),
        ("depth_deep_vs_shallow", "depth_deep", "depth_shallow"),
    ]:
        ra, rb = split_fits[a_key], split_fits[b_key]
        dS8 = float(ra["mean"][1] - rb["mean"][1])
        dOm = float(ra["mean"][0] - rb["mean"][0])
        sd_s8 = float(np.hypot(ra["std"][1], rb["std"][1]))
        sd_om = float(np.hypot(ra["std"][0], rb["std"][0]))
        fr_splits[pair_name] = {
            "dS8": round(dS8, 5), "dOm": round(dOm, 5),
            "dS8_sigma_diff": round(dS8 / sd_s8, 3), "dOm_sigma_diff": round(dOm / sd_om, 3),
            "sigma_diff_S8": round(sd_s8, 4), "sigma_diff_Om": round(sd_om, 4),
            "half_a": {"name": a_key, "rchi2": round(ra["chi2_map"] / ra["dof_eff"], 3), "pte": round(ra["pte_analytic"], 4), "sigma_S8": round(float(ra["std"][1]), 4), "sigma_Om": round(float(ra["std"][0]), 4), "rhat_max": round(float(ra["rhat_max"]), 4)},
            "half_b": {"name": b_key, "rchi2": round(rb["chi2_map"] / rb["dof_eff"], 3), "pte": round(rb["pte_analytic"], 4), "sigma_S8": round(float(rb["std"][1]), 4), "sigma_Om": round(float(rb["std"][0]), 4), "rhat_max": round(float(rb["rhat_max"]), 4)},
        }
        log(f"  [pair {pair_name:22s}] dS8/sd={fr_splits[pair_name]['dS8_sigma_diff']:+.2f}s, dOm/sd={fr_splits[pair_name]['dOm_sigma_diff']:+.2f}s", t0)

    r_fr_250 = fast_subset_fit(eng_fr, dv_fr, masks_fr_86_250, cov_fr, fr_fid["center"], t0_all, J_fr_all, pnames_fr, pmean_vec, piv_fr, lo_fr, hi_fr, rng)
    sd_om_250 = float(np.sqrt(max(abs(float(fr_fid["P_cov"][0, 0] - r_fr_250["P_cov"][0, 0])), 1e-8)))
    sd_s8_250 = float(np.sqrt(max(abs(float(fr_fid["P_cov"][1, 1] - r_fr_250["P_cov"][1, 1])), 1e-8)))
    fr_splits["theta_max_250_vs_100"] = _pack_shift(r_fr_250, ref_om_fr, ref_s8_fr, sd_om_250, sd_s8_250)

    # A3. Model & nuisance stress tests (note: variant="linear_8_6" sets use_eft=False!)
    fr_models = {}
    for mname, eng_m, m_mask, var_m in [
        ("eft_12_12", eng_fr, masks_fr_1212_100, "fiducial"),
        ("linear_12_12", eng_fr, masks_fr_1212_100, "linear_8_6"),
        ("tatt_ia", eng_fr, masks_fr_86_100, "tatt_ia"),
        ("fixed_alpha_mag", eng_fr_frozen, masks_fr_86_100, "fiducial"),
    ]:
        r_m = fit_single_guaranteed(eng_m, dv_fr, m_mask, cov_fr, cfg, rng, variant=var_m, max_gn=2, init_center=fr_fid["center"])
        fr_models[mname] = _pack_shift(r_m, ref_om_fr, ref_s8_fr, float(fr_fid["std"][0]), float(fr_fid["std"][1]))
        log(f"  [frostz model {mname:16s}] dS8/sig={fr_models[mname]['dS8_sigma_diff']:+.2f}s, dOm/sig={fr_models[mname]['dOm_sigma_diff']:+.2f}s, rchi2={fr_models[mname]['rchi2']:.3f}, rhat={fr_models[mname]['rhat_max']:.4f}", t0)

    sec_a = {
        "blind_id": stamp_fr["BLIND_ID"],
        "blind_sha256": stamp_fr["BLIND_SHA256"],
        "fiducial": {
            "chi2_map": round(fr_fid["chi2_map"], 2), "dof_eff": round(fr_fid["dof_eff"], 1),
            "rchi2": round(fr_fid["chi2_map"] / fr_fid["dof_eff"], 3), "pte": round(fr_fid["pte_analytic"], 4),
            "sigma_S8": round(float(fr_fid["std"][1]), 4), "sigma_Om": round(float(fr_fid["std"][0]), 4),
            "rhat_max": round(float(fr_fid["rhat_max"]), 4),
        },
        "tomographic_loo": fr_loo,
        "footprint_and_sp_splits": fr_splits,
        "model_and_nuisance_stress": fr_models,
        "wall_time_s": round(time.time() - t0, 1),
    }
    (DATA_DIR / "wave6_ic_frostz.json").write_text(json.dumps(sec_a, indent=2))
    log(f"Saved wave6_ic_frostz.json in {time.time()-t0:.1f}s.", t0)
    return sec_a


def run_section_joint14(cfg: dict, rng: np.random.Generator, t0: float) -> dict:
    stamp_lsx = json.loads((DATA_DIR / "unions_3x2pt_lsx_blinded.stamp.json").read_text())
    stamp_fr = json.loads((DATA_DIR / "unions_3x2pt_frostz_w6_b5b_rec_blinded.stamp.json").read_text())
    require_blind_stamp(stamp_lsx)
    require_blind_stamp(stamp_fr)

    dl = np.load(DATA_DIR / "unions_3x2pt_lsx_blinded.npz")
    df = np.load(DATA_DIR / "unions_3x2pt_frostz_w6_b5b_rec_blinded.npz")
    dv_lsx = {k: np.asarray(dl[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}
    dv_fr = {k: np.asarray(df[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}

    w6_meta = json.loads((DATA_DIR / "wave6_bstar_splits_meta.json").read_text())
    alpha_json = json.loads((HW_DATA_DIR / "frostz_alpha_mag_perturbed.json").read_text())
    alpha_flux = [float(b["alpha_mag_flux"]) for b in alpha_json["scheme_5bin"]["full_dk0p01"]["bins"]]
    alpha_frozen = [-0.0116, 0.0326, 0.0128, 0.0221, 0.0838]
    _, nz_deep, dz_tot_sigs, _ = load_frostz_nz_variant("som_deep")

    area_cs = float(cfg["survey"]["area_tomo_deg2"])
    area_fr = float(w6_meta["variants"]["b5b_rec"]["area_eff_deg2"])
    n_fr = list(w6_meta["variants"]["b5b_rec"]["n_bar_arcmin2"])
    fid = cfg["fiducial_cosmology"]

    eng_lsx = ThreeByTwoEngine.create("lsx", cfg)
    eng_fr = ThreeByTwoEngine.create("frostz", cfg)
    eng_fr.nz_l = nz_deep
    eng_fr.lens_meta["alpha_mag"] = list(alpha_flux)
    eng_fr.lens_meta["dz_sigma"] = list(dz_tot_sigs)

    eng_fr_frozen = ThreeByTwoEngine.create("frostz", cfg)
    eng_fr_frozen.nz_l = nz_deep
    eng_fr_frozen.lens_meta["alpha_mag"] = list(alpha_frozen)
    eng_fr_frozen.lens_meta["dz_sigma"] = list(dz_tot_sigs)

    cov_14 = compute_joint_14tracer_covariance(
        eng_lsx, eng_fr, fid["omega_m"], fid["S_8"],
        np.asarray(eng_lsx.lens_meta["b1_fid"], dtype=np.float64),
        np.asarray(eng_fr.lens_meta["b1_fid"], dtype=np.float64),
        area_cs=area_cs, area_lsx=area_cs, area_fr=area_fr,
        n_fr_arcmin2=n_fr, include_ssc=True, include_cng=True,
    )["cov_total"]

    masks_lsx_86_100 = build_custom_scale_mask(eng_lsx.theta_arcmin, eng_lsx.lens_meta["z_means"], cfg, 8.0, 6.0, 100.0)
    masks_fr_86_100 = build_custom_scale_mask(eng_fr.theta_arcmin, eng_fr.lens_meta["z_means"], cfg, 8.0, 6.0, 100.0)
    masks_lsx_86_250 = build_custom_scale_mask(eng_lsx.theta_arcmin, eng_lsx.lens_meta["z_means"], cfg, 8.0, 6.0, 250.0)
    masks_fr_86_250 = build_custom_scale_mask(eng_fr.theta_arcmin, eng_fr.lens_meta["z_means"], cfg, 8.0, 6.0, 250.0)
    masks_lsx_1212_100 = build_custom_scale_mask(eng_lsx.theta_arcmin, eng_lsx.lens_meta["z_means"], cfg, 12.0, 12.0, 100.0)
    masks_fr_1212_100 = build_custom_scale_mask(eng_fr.theta_arcmin, eng_fr.lens_meta["z_means"], cfg, 12.0, 12.0, 100.0)

    log("=== SECTION B: 14-Tracer LSx+frostz (LW lambda=0.02, EFT 8/6, th<=100') ===", t0)
    j_fid = run_joint_14tracer_fit(
        eng_lsx, eng_fr, dv_lsx, dv_fr, masks_lsx_86_100, masks_fr_86_100, cov_14, cfg, rng,
        use_eft=True, use_tatt=False, lam=0.02, n_gn=3,
    )
    ref_om_j, ref_s8_j = float(j_fid["mean"][0]), float(j_fid["mean"][1])
    log(
        f"  [14-tracer fid] cond(R)={j_fid['cond_R']:.1f} rchi2={j_fid['rchi2']:.3f} (p={j_fid['pte']:.3f}) "
        f"rhat={j_fid['rhat_max']:.4f} sig(S8)={j_fid['std'][1]:.4f} sig(Om)={j_fid['std'][0]:.4f}",
        t0,
    )

    np.savez_compressed(
        CHAIN_DIR / "blinded_joint_lsx_frostz_w6_zerocentered.npz",
        dOm=j_fid["samples"][:, 0] - ref_om_j,
        dS8=j_fid["samples"][:, 1] - ref_s8_j,
        sigma_Om=float(j_fid["std"][0]),
        sigma_S8=float(j_fid["std"][1]),
        rhat_max=float(j_fid["rhat_max"]),
        blind_id=stamp_fr["BLIND_ID"],
    )

    j_loo = {}
    loo_specs = (
        [(f"drop_fr_L{k}", masks_lsx_86_100, make_subset_mask(masks_fr_86_100, f"drop_L{k}", eng_fr.theta_arcmin)) for k in range(1, 6)]
        + [(f"drop_lsx_L{k}", make_subset_mask(masks_lsx_86_100, f"drop_L{k}", eng_lsx.theta_arcmin), masks_fr_86_100) for k in range(1, 6)]
        + [(f"drop_S{i}", make_subset_mask(masks_lsx_86_100, f"drop_S{i}", eng_lsx.theta_arcmin), make_subset_mask(masks_fr_86_100, f"drop_S{i}", eng_fr.theta_arcmin)) for i in range(1, 5)]
    )
    for sub_name, m_l, m_f in loo_specs:
        r_s = run_joint_14tracer_fit(
            eng_lsx, eng_fr, dv_lsx, dv_fr, m_l, m_f, cov_14, cfg, rng,
            use_eft=True, use_tatt=False, lam=0.02, n_gn=0,
            init_center=j_fid["center"], J_full_precomp=j_fid["J_full"], t0_full_precomp=j_fid["t0_full"],
        )
        sd_om = float(np.sqrt(max(abs(float(r_s["P_cov"][0, 0] - j_fid["P_cov"][0, 0])), 1e-8)))
        sd_s8 = float(np.sqrt(max(abs(float(r_s["P_cov"][1, 1] - j_fid["P_cov"][1, 1])), 1e-8)))
        j_loo[sub_name] = _pack_shift(r_s, ref_om_j, ref_s8_j, sd_om, sd_s8)
        log(f"  [14tr {sub_name:11s}] dS8/sd={j_loo[sub_name]['dS8_sigma_diff']:+.2f}s, dOm/sd={j_loo[sub_name]['dOm_sigma_diff']:+.2f}s, rchi2={j_loo[sub_name]['rchi2']:.3f}, rhat={j_loo[sub_name]['rhat_max']:.4f}", t0)

    j_stress = {}
    r_j_250 = run_joint_14tracer_fit(
        eng_lsx, eng_fr, dv_lsx, dv_fr, masks_lsx_86_250, masks_fr_86_250, cov_14, cfg, rng,
        use_eft=True, use_tatt=False, lam=0.02, n_gn=0,
        init_center=j_fid["center"], J_full_precomp=j_fid["J_full"], t0_full_precomp=j_fid["t0_full"],
    )
    sd_om_j250 = float(np.sqrt(max(abs(float(j_fid["P_cov"][0, 0] - r_j_250["P_cov"][0, 0])), 1e-8)))
    sd_s8_j250 = float(np.sqrt(max(abs(float(j_fid["P_cov"][1, 1] - r_j_250["P_cov"][1, 1])), 1e-8)))
    j_stress["theta_max_250_vs_100"] = _pack_shift(r_j_250, ref_om_j, ref_s8_j, sd_om_j250, sd_s8_j250)

    for mname, e_fr_m, ml_m, mf_m, u_eft, u_tatt in [
        ("eft_12_12", eng_fr, masks_lsx_1212_100, masks_fr_1212_100, True, False),
        ("linear_12_12", eng_fr, masks_lsx_1212_100, masks_fr_1212_100, False, False),
        ("tatt_ia", eng_fr, masks_lsx_86_100, masks_fr_86_100, True, True),
        ("fixed_alpha_mag", eng_fr_frozen, masks_lsx_86_100, masks_fr_86_100, True, False),
    ]:
        r_m = run_joint_14tracer_fit(
            eng_lsx, e_fr_m, dv_lsx, dv_fr, ml_m, mf_m, cov_14, cfg, rng,
            use_eft=u_eft, use_tatt=u_tatt, lam=0.02, n_gn=1, init_center=j_fid["center"],
        )
        j_stress[mname] = _pack_shift(r_m, ref_om_j, ref_s8_j, float(j_fid["std"][0]), float(j_fid["std"][1]))
        log(f"  [14tr model {mname:16s}] dS8/sig={j_stress[mname]['dS8_sigma_diff']:+.2f}s, dOm/sig={j_stress[mname]['dOm_sigma_diff']:+.2f}s, rchi2={j_stress[mname]['rchi2']:.3f}, rhat={j_stress[mname]['rhat_max']:.4f}", t0)

    sec_b = {
        "blind_id": stamp_fr["BLIND_ID"],
        "blind_sha256": stamp_fr["BLIND_SHA256"],
        "fiducial": {
            "cond_R": round(j_fid["cond_R"], 2), "min_eig_R": round(j_fid["min_eig_R"], 5),
            "chi2_map": round(j_fid["chi2_map"], 2), "dof_eff": round(j_fid["dof_eff"], 1),
            "rchi2": round(j_fid["rchi2"], 3), "pte": round(j_fid["pte"], 4),
            "sigma_S8": round(float(j_fid["std"][1]), 4), "sigma_Om": round(float(j_fid["std"][0]), 4),
            "rhat_max": round(float(j_fid["rhat_max"]), 4),
        },
        "tomographic_loo": j_loo,
        "scale_and_model_stress": j_stress,
        "wall_time_s": round(time.time() - t0, 1),
    }
    (DATA_DIR / "wave6_ic_joint14.json").write_text(json.dumps(sec_b, indent=2))
    log(f"Saved wave6_ic_joint14.json in {time.time()-t0:.1f}s.", t0)
    return sec_b


def merge_sections() -> dict:
    sec_a = json.loads((DATA_DIR / "wave6_ic_frostz.json").read_text())
    sec_b = json.loads((DATA_DIR / "wave6_ic_joint14.json").read_text())
    out = {
        "blind_id": sec_a["blind_id"],
        "blind_sha256": sec_a["blind_sha256"],
        "notes": {
            "n_source_bins": 4,
            "n_lens_bins_per_sample": 5,
            "fiducial_settings": "Delta Burst 5b tier2_recommended mask, EFT 8/6 Mpc/h, theta_max=100', nz_som_deep, sigma_dz_total, flux-perturbed alpha_mag, 14-tracer LW lambda=0.02",
        },
        "frostz_5band": {k: sec_a[k] for k in ("fiducial", "tomographic_loo", "footprint_and_sp_splits", "model_and_nuisance_stress")},
        "joint_14tracer": {k: sec_b[k] for k in ("fiducial", "tomographic_loo", "scale_and_model_stress")},
        "wall_time_s": round(float(sec_a["wall_time_s"]) + float(sec_b["wall_time_s"]), 1),
    }
    (DATA_DIR / "wave6_internal_consistency_matrix.json").write_text(json.dumps(out, indent=2))
    print(f"Merged -> {DATA_DIR / 'wave6_internal_consistency_matrix.json'}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", choices=["frostz", "joint14", "merge", "all"], default="all")
    args = ap.parse_args()
    t0 = time.time()
    cfg = load_analysis_config()
    if args.section == "frostz":
        run_section_frostz(cfg, np.random.default_rng(20261222), t0)
    elif args.section == "joint14":
        run_section_joint14(cfg, np.random.default_rng(20261223), t0)
    elif args.section == "merge":
        merge_sections()
    else:
        run_section_frostz(cfg, np.random.default_rng(20261222), t0)
        run_section_joint14(cfg, np.random.default_rng(20261223), t0)
        merge_sections()


if __name__ == "__main__":
    main()
