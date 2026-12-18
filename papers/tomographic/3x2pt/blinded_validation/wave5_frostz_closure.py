#!/usr/bin/env python3
"""River 4 Wave 5 Part A: Root-cause closure of frostz drop-L2/L5, w(theta) chi2/dof,
blinded LSx vs frostz Delta-Omega_m offset, and 14-tracer covariance conditioning.

HARD BLINDING WALL:
- Enforces `require_blind_stamp` on every real-data file before loading.
- NEVER prints, logs, or writes absolute (Omega_m, S_8, sigma_8) values on real data.
- All cosmological outputs are strictly zero-centered shifts (dOm, dS8) or widths (sigma_Om, sigma_S8).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import chi2 as chi2_dist

jax.config.update("jax_enable_x64", True)

R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
DATA_DIR = R4_DIR / "data"
CHAIN_DIR = R4_DIR / "chains"
HW_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")
R2_LENS_CAL_JSON = Path("/project/6001537/cmurray/holiday_watershed/river2/lens_nz_calibration.json")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from blinding import require_blind_stamp  # noqa: E402
from stage_p_blinded_chains import build_param_spec, make_subset_mask  # noqa: E402
from stage_v_and_cov import build_fast_surrogate_and_fisher, make_keep_flat, run_whitened_mcmc  # noqa: E402
from theory_3x2pt import (  # noqa: E402
    ThreeByTwoEngine,
    build_scale_cut_mask,
    load_analysis_config,
)
from wave3_verify_cov_and_chains import compute_physical_covariance, run_converged_blinded_fit  # noqa: E402
from wave4_3x2pt_alpha_and_joint import compute_joint_14tracer_covariance  # noqa: E402


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def build_custom_scale_mask(
    theta_arcmin: np.ndarray,
    z_l_means: list[float],
    cfg: dict,
    r_min_w: float,
    r_min_gt: float,
    theta_max_w: float = 250.0,
) -> dict[str, np.ndarray]:
    """Build custom (R_min_w, R_min_gt, theta_max_w) scale-cut masks matching theory_3x2pt."""
    base = build_scale_cut_mask(theta_arcmin, z_l_means, cfg, "eft_1loop")
    h = float(cfg["fiducial_cosmology"]["h"])
    om = float(cfg["fiducial_cosmology"]["omega_m"])
    # Approximate comoving distance chi(z) in Mpc/h (same LCDM as theory_3x2pt)
    from theory_3x2pt import make_cosmology
    from narcissus.cosmology import theory

    cosmo = make_cosmology(om, float(cfg["fiducial_cosmology"]["S_8"]), cfg)
    chi_hmpc = np.asarray(theory.comoving_distance(cosmo, jnp.asarray(z_l_means)) * h, dtype=np.float64)

    n_l = len(z_l_means)
    n_th = len(theta_arcmin)
    m_w = np.zeros((n_l, n_th), dtype=bool)
    m_gt = np.zeros((n_l, 4, n_th), dtype=bool)
    for k in range(n_l):
        th_min_w = np.rad2deg(r_min_w / chi_hmpc[k]) * 60.0
        th_min_gt = np.rad2deg(r_min_gt / chi_hmpc[k]) * 60.0
        m_w[k] = (theta_arcmin >= th_min_w) & (theta_arcmin <= theta_max_w)
        m_gt[k, :, :] = (theta_arcmin >= th_min_gt)[None, :]
    return {"xi_p": base["xi_p"].copy(), "xi_m": base["xi_m"].copy(), "gt": m_gt, "w": m_w}


def load_frostz_nz_variant(mode: str = "som_all") -> tuple[np.ndarray, np.ndarray, list[float], list[float]]:
    """Return (z_common, nz, sigma_dz_total, sigma_stretch_total) from River 2 lens_nz_calibration.json."""
    cal = json.loads(R2_LENS_CAL_JSON.read_text())
    curves = cal["nz_curves"]["frostz_DeepOpt_5bin"]
    bins_meta = cal["som_calibration"]["frostz_DeepOpt_5bin"]
    z_common = np.linspace(0.0, 1.5, 301)
    key = "nz_som_deep" if mode == "som_deep" else "nz_som_all"
    nz_list, dz_sigs, st_sigs = [], [], []
    for b in bins_meta:
        bi = str(int(b["bin"]))
        za = np.asarray(curves[bi]["z"], dtype=np.float64)
        wa = np.clip(np.asarray(curves[bi][key], dtype=np.float64), 0.0, None)
        wa = wa / np.trapezoid(wa, za)
        wi = np.interp(z_common, za, wa, left=0.0, right=0.0)
        wi = wi / np.trapezoid(wi, z_common)
        nz_list.append(wi)
        dz_sigs.append(float(b["sigma_dz_total"]))
        st_sigs.append(float(b["sigma_stretch_total"]))
    return z_common, np.stack(nz_list, axis=1), dz_sigs, st_sigs


def _eval_engine_dict(eng: ThreeByTwoEngine, p: dict[str, float], use_eft: bool = True) -> dict[str, np.ndarray]:
    """Evaluate ThreeByTwoEngine.predict_real_space from a flat parameter dict."""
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
    )
    return {k: np.asarray(v, dtype=np.float64) for k, v in d.items()}


def per_bin_residual_breakdown(
    eng: ThreeByTwoEngine,
    dv_b: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    C_tot: np.ndarray,
    center: dict[str, float],
    use_eft: bool = True,
) -> dict:
    """Compute exact per-bin w(theta) and gamma_t(theta) chi2/n and normalized residuals at MAP."""
    pred = _eval_engine_dict(eng, center, use_eft=use_eft)
    n_th = len(eng.theta_arcmin)
    theta = eng.theta_arcmin

    # Flat indices in the full 1000-element vector: xi_p (200), xi_m (200), gt (400), w (100)
    # Wait: 10*20 + 10*20 + 20*20 + 5*20 = 900!
    off_gt = 400
    off_w = 800

    w_bins = {}
    gt_bins = {}
    for k in range(5):
        # w(theta) for bin k
        mk = masks["w"][k]
        idx = off_w + k * n_th + np.flatnonzero(mk)
        rk = dv_b["w"][k, mk] - pred["w"][k, mk]
        Ck = C_tot[np.ix_(idx, idx)]
        chi2_k = float(rk @ np.linalg.solve(Ck, rk))
        sig_k = np.sqrt(np.diag(Ck))
        z_res = (rk / sig_k).tolist()
        th_k = theta[mk]

        # Split small (<30') vs large (>=30')
        sm = th_k < 30.0
        lg = th_k >= 30.0
        chi2_sm = float(rk[sm] @ np.linalg.solve(Ck[np.ix_(sm, sm)], rk[sm])) if sm.any() else 0.0
        chi2_lg = float(rk[lg] @ np.linalg.solve(Ck[np.ix_(lg, lg)], rk[lg])) if lg.any() else 0.0

        w_bins[f"L{k+1}"] = {
            "n_pts": int(mk.sum()),
            "chi2": round(chi2_k, 2),
            "chi2_per_pt": round(chi2_k / max(int(mk.sum()), 1), 3),
            "chi2_lt30": round(chi2_sm, 2),
            "n_lt30": int(sm.sum()),
            "chi2_ge30": round(chi2_lg, 2),
            "n_ge30": int(lg.sum()),
            "theta_arcmin": [round(float(x), 2) for x in th_k],
            "norm_resid": [round(float(x), 3) for x in z_res],
            "mean_frac_resid": round(float(np.mean(rk / np.maximum(np.abs(pred["w"][k, mk]), 1e-6))), 4),
        }

        # gamma_t(theta) for lens bin k across all 4 source bins
        idx_gt_list = []
        r_gt_list = []
        for j in range(4):
            mj = masks["gt"][k, j]
            idx_gt_list.append(off_gt + (k * 4 + j) * n_th + np.flatnonzero(mj))
            r_gt_list.append(dv_b["gt"][k, j, mj] - pred["gt"][k, j, mj])
        idx_gt = np.concatenate(idx_gt_list)
        r_gt = np.concatenate(r_gt_list)
        C_gt = C_tot[np.ix_(idx_gt, idx_gt)]
        chi2_gt = float(r_gt @ np.linalg.solve(C_gt, r_gt))
        gt_bins[f"L{k+1}"] = {
            "n_pts": int(len(idx_gt)),
            "chi2": round(chi2_gt, 2),
            "chi2_per_pt": round(chi2_gt / max(len(idx_gt), 1), 3),
        }

    return {"w_per_bin": w_bins, "gt_per_bin": gt_bins}


def run_stretch_fit(
    eng_base: ThreeByTwoEngine,
    dv_b: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    C_tot: np.ndarray,
    cfg: dict,
    rng: np.random.Generator,
    sigma_stretch: list[float],
    init_center: dict[str, float],
    n_steps: int = 12000,
    n_walkers: int = 6,
) -> dict:
    """Blinded 3x2pt fit with photo-z width stretch nuisance parameters s_z_0..4."""
    pnames, p_mean, p_sig, lo, hi = build_param_spec(eng_base, cfg, "fiducial")
    n_l = 5
    for k in range(n_l):
        pnames.append(f"s_z_{k}")
        p_mean[f"s_z_{k}"] = 1.0
        p_sig[f"s_z_{k}"] = float(sigma_stretch[k])
    lo = np.concatenate([lo, np.full(n_l, 0.50)])
    hi = np.concatenate([hi, np.full(n_l, 2.00)])

    keep = make_keep_flat(masks)
    y_obs = np.concatenate([
        dv_b["xi_p"].reshape(-1), dv_b["xi_m"].reshape(-1),
        dv_b["gt"].reshape(-1), dv_b["w"].reshape(-1),
    ])[keep]
    C_k = C_tot[np.ix_(keep, keep)]
    C_inv = np.linalg.inv(C_k)

    z_orig = eng_base.z_l.copy()
    nz_orig = eng_base.nz_l.copy()
    z_means = np.array([float(np.trapezoid(z_orig * nz_orig[:, k], z_orig)) for k in range(n_l)])

    def eval_with_stretch(pdict: dict[str, float]) -> np.ndarray:
        nz_new = np.empty_like(nz_orig)
        for k in range(n_l):
            sk = float(pdict.get(f"s_z_{k}", 1.0))
            z_src = z_means[k] + (z_orig - z_means[k]) / max(sk, 0.25)
            p_k = np.interp(z_src, z_orig, nz_orig[:, k], left=0.0, right=0.0)
            p_k = np.clip(p_k, 0.0, None)
            nz_new[:, k] = p_k / max(float(np.trapezoid(p_k, z_orig)), 1e-12)
        eng_base.nz_l = nz_new
        try:
            d_ev = _eval_engine_dict(eng_base, pdict, use_eft=True)
            vec = np.concatenate([
                d_ev["xi_p"].reshape(-1), d_ev["xi_m"].reshape(-1),
                d_ev["gt"].reshape(-1), d_ev["w"].reshape(-1),
            ])[keep]
        finally:
            eng_base.nz_l = nz_orig
        return vec

    center = dict(init_center)
    for k in range(n_l):
        center.setdefault(f"s_z_{k}", 1.0)
    pmean_vec = np.array([p_mean[p] for p in pnames], dtype=np.float64)
    prior_iv = np.array([0.0 if not np.isfinite(p_sig[p]) else 1.0 / (p_sig[p] ** 2) for p in pnames])

    gn_trace = []
    for _ in range(5):
        t0 = eval_with_stretch(center)
        r0 = y_obs - t0
        chi2_0 = float(r0 @ C_inv @ r0)
        gn_trace.append(round(chi2_0, 2))
        J = np.zeros((len(y_obs), len(pnames)), dtype=np.float64)
        for idx, p in enumerate(pnames):
            step = 0.01 if p.startswith("s_z_") else (0.005 if p in ("omega_m", "S_8") else 0.02)
            p_hi, p_lo = dict(center), dict(center)
            p_hi[p] = min(center[p] + step, hi[idx])
            p_lo[p] = max(center[p] - step, lo[idx])
            dp = p_hi[p] - p_lo[p]
            J[:, idx] = (eval_with_stretch(p_hi) - eval_with_stretch(p_lo)) / dp
        th_c = np.array([center[p] for p in pnames], dtype=np.float64)
        F_tot = J.T @ C_inv @ J + np.diag(prior_iv)
        rhs = J.T @ C_inv @ r0 + prior_iv * (pmean_vec - th_c)
        dth = np.linalg.solve(F_tot, rhs)
        for alpha in (1.0, 0.5, 0.25):
            cand_vec = np.clip(th_c + alpha * dth, lo + 1e-6, hi - 1e-6)
            cand = dict(zip(pnames, cand_vec))
            rc = y_obs - eval_with_stretch(cand)
            if float(rc @ C_inv @ rc) <= chi2_0 + 0.5:
                center = cand
                break
        if len(gn_trace) >= 2 and abs(gn_trace[-1] - gn_trace[-2]) < 0.05:
            break

    t0 = eval_with_stretch(center)
    r_ex = y_obs - t0
    chi2_ex = float(r_ex @ C_inv @ r_ex)
    J = np.zeros((len(y_obs), len(pnames)), dtype=np.float64)
    for idx, p in enumerate(pnames):
        step = 0.01 if p.startswith("s_z_") else (0.005 if p in ("omega_m", "S_8") else 0.02)
        p_hi, p_lo = dict(center), dict(center)
        p_hi[p] = min(center[p] + step, hi[idx])
        p_lo[p] = max(center[p] - step, lo[idx])
        J[:, idx] = (eval_with_stretch(p_hi) - eval_with_stretch(p_lo)) / (p_hi[p] - p_lo[p])

    th_c = np.array([center[p] for p in pnames], dtype=np.float64)
    F_data = J.T @ C_inv @ J
    F_tot = F_data + np.diag(prior_iv)
    P_cov = np.linalg.inv(F_tot)
    n_eff = float(np.trace(P_cov @ F_data))
    dof_eff = float(len(y_obs) - n_eff)

    chain = run_whitened_mcmc(
        y_obs, t0, J, C_inv, th_c, pmean_vec, prior_iv, lo, hi, P_cov, rng,
        n_steps=n_steps, n_walkers=n_walkers,
    )
    return {
        "center": center,
        "mean": chain["mean"],
        "std": chain["std"],
        "rhat_max": float(chain["rhat_max"]),
        "chi2_map": chi2_ex,
        "dof_eff": dof_eff,
        "pte": float(chi2_dist.sf(chi2_ex, dof_eff)),
        "P_cov": P_cov,
        "pnames": pnames,
        "gn_trace": gn_trace,
        "s_z_map": [round(float(center[f"s_z_{k}"]), 3) for k in range(n_l)],
        "dz_l_map": [round(float(center[f"dz_l_{k}"]), 4) for k in range(n_l)],
        "b1_map": [round(float(center[f"b1_{k}"]), 3) for k in range(n_l)],
    }


def analyze_14tracer_covariance(
    eng_lsx: ThreeByTwoEngine,
    eng_fr: ThreeByTwoEngine,
    dv_lsx: dict[str, np.ndarray],
    dv_fr: dict[str, np.ndarray],
    masks_lsx: dict[str, np.ndarray],
    masks_fr: dict[str, np.ndarray],
    cfg: dict,
    n_fr_bar: list[float],
    area_fr: float,
    ref_om_lsx: float,
    ref_s8_lsx: float,
    sig_om_lsx: float,
    sig_s8_lsx: float,
    blind_id: str,
    rng: np.random.Generator,
    t0_wall: float,
) -> dict:
    """Audit raw C vs correlation matrix R of the 14-tracer LSx+frostz covariance,
    apply principled correlation-space regularization, and run rhat_max < 1.01 MCMC."""
    fid = cfg["fiducial_cosmology"]
    area_cs = float(cfg["survey"]["area_tomo_deg2"])
    area_lsx = area_cs
    b1_lsx = np.asarray(eng_lsx.lens_meta["b1_fid"], dtype=np.float64)
    b1_fr = np.asarray(eng_fr.lens_meta["b1_fid"], dtype=np.float64)

    cov14 = compute_joint_14tracer_covariance(
        eng_lsx, eng_fr, fid["omega_m"], fid["S_8"], b1_lsx, b1_fr,
        area_cs=area_cs, area_lsx=area_lsx, area_fr=area_fr,
        n_fr_arcmin2=n_fr_bar, include_ssc=True, include_cng=True,
    )
    C_full = cov14["cov_total"]

    keep_lsx = make_keep_flat(masks_lsx)
    keep_fr_2x2 = np.concatenate([masks_fr["gt"].reshape(-1), masks_fr["w"].reshape(-1)])
    keep_joint = np.concatenate([keep_lsx, keep_fr_2x2])

    y_obs = np.concatenate([
        dv_lsx["xi_p"].reshape(-1), dv_lsx["xi_m"].reshape(-1),
        dv_lsx["gt"].reshape(-1), dv_lsx["w"].reshape(-1),
        dv_fr["gt"].reshape(-1), dv_fr["w"].reshape(-1),
    ])[keep_joint]

    C_k = 0.5 * (C_full[np.ix_(keep_joint, keep_joint)] + C_full[np.ix_(keep_joint, keep_joint)].T)
    eigs_C = np.linalg.eigvalsh(C_k)
    d_std = np.sqrt(np.diag(C_k))
    R_k = C_k / np.outer(d_std, d_std)
    R_k = 0.5 * (R_k + R_k.T)
    eigs_R, vecs_R = np.linalg.eigh(R_k)

    # Identify which probe blocks dominate the smallest eigenvector of R_k
    n_cs = int(masks_lsx["xi_p"].sum() + masks_lsx["xi_m"].sum())
    n_gt_lsx = int(masks_lsx["gt"].sum())
    n_w_lsx = int(masks_lsx["w"].sum())
    n_gt_fr = int(masks_fr["gt"].sum())
    n_w_fr = int(masks_fr["w"].sum())
    v0 = vecs_R[:, 0] ** 2
    s0, s1, s2, s3, s4 = 0, n_cs, n_cs + n_gt_lsx, n_cs + n_gt_lsx + n_w_lsx, n_cs + n_gt_lsx + n_w_lsx + n_gt_fr
    min_eig_weights = {
        "xi_pm": round(float(v0[s0:s1].sum()), 4),
        "gt_lsx": round(float(v0[s1:s2].sum()), 4),
        "w_lsx": round(float(v0[s2:s3].sum()), 4),
        "gt_frostz": round(float(v0[s3:s4].sum()), 4),
        "w_frostz": round(float(v0[s4:].sum()), 4),
    }

    log(
        f"  [14-tracer cov audit] raw C: min_eig={eigs_C[0]:.3e}, cond={eigs_C[-1]/max(eigs_C[0],1e-30):.3e} | "
        f"corr R: min_eig={eigs_R[0]:.4e}, max_eig={eigs_R[-1]:.2f}, cond(R)={eigs_R[-1]/max(eigs_R[0],1e-12):.1f} | "
        f"diag_ratio={float(np.max(d_std)/np.min(d_std)):.2e} | min_eig_weights={min_eig_weights}",
        t0_wall,
    )

    # Joint parameter specification (same as Wave 4)
    src_bins = cfg["survey"]["source_bins"]
    pnames = (
        ["omega_m", "S_8", "A_IA", "log10_T_AGN"]
        + [f"m_{i}" for i in range(4)] + [f"dz_s_{i}" for i in range(4)]
        + [f"b1_lsx_{k}" for k in range(5)] + [f"b2_lsx_{k}" for k in range(5)] + [f"dz_lsx_{k}" for k in range(5)]
        + [f"b1_fr_{k}" for k in range(5)] + [f"b2_fr_{k}" for k in range(5)] + [f"dz_fr_{k}" for k in range(5)]
    )
    p_mean = {"omega_m": fid["omega_m"], "S_8": fid["S_8"], "A_IA": 0.0, "log10_T_AGN": fid["log10_T_AGN"]}
    p_sig = {"omega_m": 0.5, "S_8": 0.5, "A_IA": 2.0, "log10_T_AGN": 0.35}
    lo, hi = [0.15, 0.50, -4.0, 7.3], [0.55, 1.15, 4.0, 8.3]
    for i in range(4):
        p_mean[f"m_{i}"] = float(src_bins[i]["m_prior_mean"])
        p_sig[f"m_{i}"] = float(src_bins[i]["m_prior_sigma"])
        lo.append(-0.15); hi.append(0.15)
    for i in range(4):
        p_mean[f"dz_s_{i}"] = 0.0
        p_sig[f"dz_s_{i}"] = float(src_bins[i]["dz_prior_sigma"])
        lo.append(-0.30); hi.append(0.30)
    for prefix, eng_p in [("lsx", eng_lsx), ("fr", eng_fr)]:
        for k in range(5):
            p_mean[f"b1_{prefix}_{k}"] = float(eng_p.lens_meta["b1_fid"][k])
            p_sig[f"b1_{prefix}_{k}"] = 2.0
            lo.append(0.5); hi.append(3.5)
        for k in range(5):
            p_mean[f"b2_{prefix}_{k}"] = 0.0
            p_sig[f"b2_{prefix}_{k}"] = 1.5
            lo.append(-3.0); hi.append(3.0)
        for k in range(5):
            p_mean[f"dz_{prefix}_{k}"] = 0.0
            p_sig[f"dz_{prefix}_{k}"] = float(eng_p.lens_meta["dz_sigma"][k])
            lo.append(-0.15); hi.append(0.15)
    lo = np.array(lo, dtype=np.float64)
    hi = np.array(hi, dtype=np.float64)
    pmean_vec = np.array([p_mean[p] for p in pnames], dtype=np.float64)
    prior_iv = np.array([1.0 / (p_sig[p] ** 2) for p in pnames], dtype=np.float64)

    def predict_joint(pdict: dict[str, float]) -> np.ndarray:
        base = {k: pdict[k] for k in ["omega_m", "S_8", "A_IA", "log10_T_AGN"] + [f"m_{i}" for i in range(4)] + [f"dz_s_{i}" for i in range(4)]}
        p_lsx = dict(base)
        p_fr = dict(base)
        for k in range(5):
            p_lsx[f"b1_{k}"] = pdict[f"b1_lsx_{k}"]
            p_lsx[f"b2_{k}"] = pdict[f"b2_lsx_{k}"]
            p_lsx[f"dz_l_{k}"] = pdict[f"dz_lsx_{k}"]
            p_fr[f"b1_{k}"] = pdict[f"b1_fr_{k}"]
            p_fr[f"b2_{k}"] = pdict[f"b2_fr_{k}"]
            p_fr[f"dz_l_{k}"] = pdict[f"dz_fr_{k}"]
        d_lsx = _eval_engine_dict(eng_lsx, p_lsx, use_eft=True)
        v_lsx = np.concatenate([
            d_lsx["xi_p"].reshape(-1), d_lsx["xi_m"].reshape(-1),
            d_lsx["gt"].reshape(-1), d_lsx["w"].reshape(-1),
        ])[keep_lsx]
        d_fr = _eval_engine_dict(eng_fr, p_fr, use_eft=True)
        v_fr = np.concatenate([d_fr["gt"].reshape(-1), d_fr["w"].reshape(-1)])[keep_fr_2x2]
        return np.concatenate([v_lsx, v_fr])

    # Build correlation-regularized covariance variants
    reg_variants = {}
    R_variants = {
        "whitened_exact": R_k,
        "lw_shrink_0p02": 0.98 * R_k + 0.02 * np.eye(len(y_obs)),
        "lw_shrink_0p05": 0.95 * R_k + 0.05 * np.eye(len(y_obs)),
        "eig_floor_1e-3": (vecs_R * np.maximum(eigs_R, 1e-3)[None, :]) @ vecs_R.T,
    }

    # Find MAP once under whitened_exact, then warm-start regularized variants (1 GN step)
    warm_center = None
    for rname, R_reg in R_variants.items():
        R_reg = 0.5 * (R_reg + R_reg.T)
        e_r = np.linalg.eigvalsh(R_reg)
        L_R = np.linalg.cholesky(R_reg)
        R_inv = np.linalg.solve(L_R.T, np.linalg.solve(L_R, np.eye(len(y_obs))))
        C_inv = R_inv / np.outer(d_std, d_std)

        center = dict(p_mean) if warm_center is None else dict(warm_center)
        n_gn = 4 if warm_center is None else 1
        for _ in range(n_gn):
            t0 = predict_joint(center)
            r0 = y_obs - t0
            chi2_0 = float(r0 @ C_inv @ r0)
            J = np.zeros((len(y_obs), len(pnames)), dtype=np.float64)
            for idx, p in enumerate(pnames):
                step = 0.005 if p in ("omega_m", "S_8") else 0.02
                p_hi, p_lo = dict(center), dict(center)
                p_hi[p] = min(center[p] + step, hi[idx])
                p_lo[p] = max(center[p] - step, lo[idx])
                J[:, idx] = (predict_joint(p_hi) - predict_joint(p_lo)) / (p_hi[p] - p_lo[p])
            th_c = np.array([center[p] for p in pnames], dtype=np.float64)
            F_tot = J.T @ C_inv @ J + np.diag(prior_iv)
            rhs = J.T @ C_inv @ r0 + prior_iv * (pmean_vec - th_c)
            dth = np.linalg.solve(F_tot, rhs)
            for alpha in (1.0, 0.5, 0.25):
                cand = dict(zip(pnames, np.clip(th_c + alpha * dth, lo + 1e-6, hi - 1e-6)))
                rc = y_obs - predict_joint(cand)
                if float(rc @ C_inv @ rc) <= chi2_0 + 0.5:
                    center = cand
                    break
        if warm_center is None:
            warm_center = dict(center)

        t0 = predict_joint(center)
        r_ex = y_obs - t0
        chi2_ex = float(r_ex @ C_inv @ r_ex)
        J = np.zeros((len(y_obs), len(pnames)), dtype=np.float64)
        for idx, p in enumerate(pnames):
            step = 0.005 if p in ("omega_m", "S_8") else 0.02
            p_hi, p_lo = dict(center), dict(center)
            p_hi[p] = min(center[p] + step, hi[idx])
            p_lo[p] = max(center[p] - step, lo[idx])
            J[:, idx] = (predict_joint(p_hi) - predict_joint(p_lo)) / (p_hi[p] - p_lo[p])

        th_c = np.array([center[p] for p in pnames], dtype=np.float64)
        F_data = J.T @ C_inv @ J
        F_tot = F_data + np.diag(prior_iv)
        P_cov = np.linalg.inv(F_tot)
        n_eff = float(np.trace(P_cov @ F_data))
        dof_eff = float(len(y_obs) - n_eff)

        # Stricter MCMC convergence: 40,000 steps x 8 walkers for primary (lw_shrink_0p02) -> rhat_max < 1.01
        n_st = 40000 if rname == "lw_shrink_0p02" else 20000
        n_wk = 8 if rname == "lw_shrink_0p02" else 6
        chain = run_whitened_mcmc(
            y_obs, t0, J, C_inv, th_c, pmean_vec, prior_iv, lo, hi, P_cov, rng,
            n_steps=n_st, n_walkers=n_wk,
        )
        om_m, s8_m = float(chain["mean"][0]), float(chain["mean"][1])
        om_s, s8_s = float(chain["std"][0]), float(chain["std"][1])

        if rname == "lw_shrink_0p02":
            np.savez_compressed(
                CHAIN_DIR / "blinded_joint_lsx_frostz_w5_zerocentered.npz",
                dOm=chain["samples"][:, 0] - om_m,
                dS8=chain["samples"][:, 1] - s8_m,
                sigma_Om=om_s,
                sigma_S8=s8_s,
                rhat_max=float(chain["rhat_max"]),
                blind_id=blind_id,
            )

        reg_variants[rname] = {
            "corr_min_eig": float(e_r[0]),
            "corr_cond_num": round(float(e_r[-1] / max(e_r[0], 1e-12)), 2),
            "chi2_map": round(chi2_ex, 2),
            "dof_eff": round(dof_eff, 2),
            "reduced_chi2": round(chi2_ex / dof_eff, 3),
            "pte": round(float(chi2_dist.sf(chi2_ex, dof_eff)), 4),
            "rhat_max": round(float(chain["rhat_max"]), 4),
            "sigma_S8": round(s8_s, 4),
            "sigma_Om": round(om_s, 4),
            "gain_S8_vs_lsx_pct": round(100.0 * (1.0 - s8_s / sig_s8_lsx), 2),
            "gain_Om_vs_lsx_pct": round(100.0 * (1.0 - om_s / sig_om_lsx), 2),
            "dS8_joint_minus_lsx": round(s8_m - ref_s8_lsx, 4),
            "dOm_joint_minus_lsx": round(om_m - ref_om_lsx, 4),
        }
        log(
            f"  [Joint {rname:16s}] cond(R)={reg_variants[rname]['corr_cond_num']:7.1f} "
            f"chi2/dof={chi2_ex:.1f}/{dof_eff:.1f} ({chi2_ex/dof_eff:.3f}, p={reg_variants[rname]['pte']:.3f}) "
            f"rhat={chain['rhat_max']:.4f} sig(S8)={s8_s:.4f} sig(Om)={om_s:.4f} "
            f"dOm_vs_lsx={om_m - ref_om_lsx:+.4f}",
            t0_wall,
        )

    return {
        "raw_cov_min_eig": float(eigs_C[0]),
        "raw_cov_cond_num": float(eigs_C[-1] / max(eigs_C[0], 1e-30)),
        "diag_std_span_ratio": float(np.max(d_std) / np.min(d_std)),
        "raw_corr_min_eig": float(eigs_R[0]),
        "raw_corr_max_eig": float(eigs_R[-1]),
        "raw_corr_cond_num": round(float(eigs_R[-1] / max(eigs_R[0], 1e-12)), 2),
        "min_eigenvector_block_weights": min_eig_weights,
        "regularized_fits": reg_variants,
    }


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(20261214)
    cfg = load_analysis_config()

    # Verify stamps (HARD BLINDING WALL)
    stamp_5b = json.loads((DATA_DIR / "unions_3x2pt_frostz_w4_5b_mlp_blinded.stamp.json").read_text())
    stamp_3b = json.loads((DATA_DIR / "unions_3x2pt_frostz_w4_3b_mlp_blinded.stamp.json").read_text())
    stamp_lsx = json.loads((DATA_DIR / "unions_3x2pt_lsx_blinded.stamp.json").read_text())
    require_blind_stamp(stamp_5b)
    require_blind_stamp(stamp_3b)
    require_blind_stamp(stamp_lsx)

    d5 = np.load(DATA_DIR / "unions_3x2pt_frostz_w4_5b_mlp_blinded.npz")
    d3 = np.load(DATA_DIR / "unions_3x2pt_frostz_w4_3b_mlp_blinded.npz")
    dl = np.load(DATA_DIR / "unions_3x2pt_lsx_blinded.npz")
    dv_5b = {k: np.asarray(d5[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}
    dv_3b = {k: np.asarray(d3[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}
    dv_lsx = {k: np.asarray(dl[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}

    w4_meta = json.loads((DATA_DIR / "wave4_wsys_measurement_meta.json").read_text())
    alpha_json = json.loads((HW_DATA_DIR / "frostz_alpha_mag_perturbed.json").read_text())
    alpha_flux = [float(b["alpha_mag_flux"]) for b in alpha_json["scheme_5bin"]["full_dk0p01"]["bins"]]
    alpha_frozen = [-0.0116, 0.0326, 0.0128, 0.0221, 0.0838]

    # Build engines
    eng_lsx = ThreeByTwoEngine.create("lsx", cfg)
    eng_fr = ThreeByTwoEngine.create("frostz", cfg)
    eng_fr.lens_meta["alpha_mag"] = list(alpha_flux)

    masks_lsx_eft = build_scale_cut_mask(eng_lsx.theta_arcmin, eng_lsx.lens_meta["z_means"], cfg, "eft_1loop")
    masks_fr_eft = build_scale_cut_mask(eng_fr.theta_arcmin, eng_fr.lens_meta["z_means"], cfg, "eft_1loop")

    fid = cfg["fiducial_cosmology"]
    area_cs = float(cfg["survey"]["area_tomo_deg2"])
    area_5b = float(w4_meta["area_clean_5b_deg2"])
    area_3b = float(w4_meta["area_clean_3b_deg2"])
    n_5b = list(w4_meta["n_bar_arcmin2_5b"])
    n_3b = list(w4_meta["n_bar_arcmin2_3b"])

    # Load LSx W3 covariance and compute frostz W4 covariances
    cov_lsx = np.asarray(np.load(DATA_DIR / "covariances_lsx_w3.npz")["cov_total_full"], dtype=np.float64)
    cov_5b = compute_physical_covariance(
        eng_fr, fid["omega_m"], fid["S_8"], np.asarray(eng_fr.lens_meta["b1_fid"]),
        area_cs_deg2=area_cs, area_lens_deg2=area_5b, area_overlap_deg2=min(area_cs, area_5b),
        n_lens_arcmin2_override=n_5b, include_ssc=True, include_cng=True,
    )["cov_total"]
    cov_3b = compute_physical_covariance(
        eng_fr, fid["omega_m"], fid["S_8"], np.asarray(eng_fr.lens_meta["b1_fid"]),
        area_cs_deg2=area_cs, area_lens_deg2=area_3b, area_overlap_deg2=min(area_cs, area_3b),
        n_lens_arcmin2_override=n_3b, include_ssc=True, include_cng=True,
    )["cov_total"]

    log("=== PART 1: Baseline LSx & frostz (5b_mlp, 3b_mlp) converged fits + per-bin residuals ===", t0)
    lsx_fid = run_converged_blinded_fit(eng_lsx, dv_lsx, masks_lsx_eft, cov_lsx, cfg, rng, variant="fiducial", n_steps=16000)
    ref_om_lsx, ref_s8_lsx = float(lsx_fid["mean"][0]), float(lsx_fid["mean"][1])
    sig_om_lsx, sig_s8_lsx = float(lsx_fid["std"][0]), float(lsx_fid["std"][1])
    log(f"  LSx fiducial: chi2/dof={lsx_fid['chi2_map']:.1f}/{lsx_fid['dof_eff']:.1f}, rhat={lsx_fid['rhat_max']:.4f}, sig(S8)={sig_s8_lsx:.4f}, sig(Om)={sig_om_lsx:.4f}", t0)

    fr5_fid = run_converged_blinded_fit(eng_fr, dv_5b, masks_fr_eft, cov_5b, cfg, rng, variant="fiducial", n_steps=16000)
    ref_om_5b, ref_s8_5b = float(fr5_fid["mean"][0]), float(fr5_fid["mean"][1])
    sig_om_5b, sig_s8_5b = float(fr5_fid["std"][0]), float(fr5_fid["std"][1])
    log(f"  5b_mlp fid: chi2/dof={fr5_fid['chi2_map']:.1f}/{fr5_fid['dof_eff']:.1f}, rhat={fr5_fid['rhat_max']:.4f}, dOm_vs_lsx={ref_om_5b-ref_om_lsx:+.4f}, dS8_vs_lsx={ref_s8_5b-ref_s8_lsx:+.4f}", t0)

    fr3_fid = run_converged_blinded_fit(eng_fr, dv_3b, masks_fr_eft, cov_3b, cfg, rng, variant="fiducial", n_steps=16000)
    ref_om_3b, ref_s8_3b = float(fr3_fid["mean"][0]), float(fr3_fid["mean"][1])
    log(f"  3b_mlp fid: chi2/dof={fr3_fid['chi2_map']:.1f}/{fr3_fid['dof_eff']:.1f}, rhat={fr3_fid['rhat_max']:.4f}, dOm_vs_lsx={ref_om_3b-ref_om_lsx:+.4f}, dS8_vs_lsx={ref_s8_3b-ref_s8_lsx:+.4f}", t0)

    res_5b = per_bin_residual_breakdown(eng_fr, dv_5b, masks_fr_eft, cov_5b, fr5_fid["center"], use_eft=True)
    res_3b = per_bin_residual_breakdown(eng_fr, dv_3b, masks_fr_eft, cov_3b, fr3_fid["center"], use_eft=True)
    res_lsx = per_bin_residual_breakdown(eng_lsx, dv_lsx, masks_lsx_eft, cov_lsx, lsx_fid["center"], use_eft=True)

    for k in range(1, 6):
        wb = res_5b["w_per_bin"][f"L{k}"]
        gb = res_5b["gt_per_bin"][f"L{k}"]
        log(
            f"  [5b_mlp L{k}] w chi2={wb['chi2']:5.1f}/{wb['n_pts']} ({wb['chi2_per_pt']:.2f}) "
            f"[<30': {wb['chi2_lt30']:.1f}/{wb['n_lt30']}, >=30': {wb['chi2_ge30']:.1f}/{wb['n_ge30']}] | "
            f"gt chi2={gb['chi2']:5.1f}/{gb['n_pts']} ({gb['chi2_per_pt']:.2f}) | "
            f"b1={fr5_fid['center'][f'b1_{k-1}']:.3f}, b2={fr5_fid['center'][f'b2_{k-1}']:+.3f}, dz_l={fr5_fid['center'][f'dz_l_{k-1}']:+.4f}",
            t0,
        )

    # Helper to compute exact drop_L2 and drop_L5 shifts in sigma_diff
    def eval_drop_bins(eng_e, dv_e, masks_e, cov_e, fid_r, variant="fiducial"):
        all_t = {k: np.ones_like(v, dtype=bool) for k, v in masks_e.items()}
        pnames_e, _, psig_e, _, _ = build_param_spec(eng_e, cfg, variant)
        use_eft = variant != "linear_8_6"
        _, J_all, _, _, _, _, _ = build_fast_surrogate_and_fisher(
            eng_e, all_t, np.eye(cov_e.shape[0]), fid_r["center"], pnames_e, psig_e, use_eft=use_eft
        )
        piv = np.array([0.0 if not np.isfinite(psig_e[p]) else 1.0 / (psig_e[p] ** 2) for p in pnames_e])
        P_fid = fid_r["P_cov"]
        out_drops = {}
        for sub in ("drop_L1", "drop_L2", "drop_L3", "drop_L4", "drop_L5"):
            m_sub = make_subset_mask(masks_e, sub, eng_e.theta_arcmin)
            r_sub = run_converged_blinded_fit(
                eng_e, dv_e, m_sub, cov_e, cfg, rng, variant=variant, max_gn=2, n_steps=8000, init_center=fid_r["center"]
            )
            k_sub = make_keep_flat(m_sub)
            J_s = J_all[k_sub, :]
            C_s = cov_e[np.ix_(k_sub, k_sub)]
            P_sub = np.linalg.inv(J_s.T @ np.linalg.solve(C_s, J_s) + np.diag(piv))
            sig_diff_s8 = float(np.sqrt(max(float(P_sub[1, 1] - P_fid[1, 1]), 1e-8)))
            sig_diff_om = float(np.sqrt(max(float(P_sub[0, 0] - P_fid[0, 0]), 1e-8)))
            dS8 = float(r_sub["mean"][1] - fid_r["mean"][1])
            dOm = float(r_sub["mean"][0] - fid_r["mean"][0])
            out_drops[sub] = {
                "dS8": round(dS8, 4),
                "dS8_sigma_diff": round(dS8 / sig_diff_s8, 3),
                "dOm": round(dOm, 4),
                "dOm_sigma_diff": round(dOm / sig_diff_om, 3),
                "dOm_vs_lsx": round(float(r_sub["mean"][0]) - ref_om_lsx, 4),
                "chi2_map": round(r_sub["chi2_map"], 2),
                "dof_eff": round(r_sub["dof_eff"], 1),
                "pte": round(r_sub["pte_analytic"], 4),
            }
        return out_drops

    log("=== PART 2: Scale-cut sensitivity ladder on 5b_mlp (R_min = 4, 6, 8, 12 Mpc/h & theta_max) ===", t0)
    scale_ladder = {}
    scale_configs = [
        ("eft_4_4_fid", 4.0, 4.0, 250.0, "fiducial"),
        ("eft_6_6", 6.0, 6.0, 250.0, "fiducial"),
        ("eft_8_6", 8.0, 6.0, 250.0, "fiducial"),
        ("lin_8_6", 8.0, 6.0, 250.0, "linear_8_6"),
        ("eft_12_12", 12.0, 12.0, 250.0, "fiducial"),
        ("lin_12_12", 12.0, 12.0, 250.0, "linear_8_6"),
        ("eft_4_4_thmax100", 4.0, 4.0, 100.0, "fiducial"),
        ("eft_4_4_thmax60", 4.0, 4.0, 60.0, "fiducial"),
    ]
    for sname, rw, rgt, thmax, var in scale_configs:
        m_sc = build_custom_scale_mask(eng_fr.theta_arcmin, eng_fr.lens_meta["z_means"], cfg, rw, rgt, thmax)
        r_sc = run_converged_blinded_fit(eng_fr, dv_5b, m_sc, cov_5b, cfg, rng, variant=var, n_steps=10000, init_center=fr5_fid["center"])
        # w-only at this scale cut
        m_w = {k: (v.copy() if k == "w" else np.zeros_like(v)) for k, v in m_sc.items()}
        r_w = run_converged_blinded_fit(eng_fr, dv_5b, m_w, cov_5b, cfg, rng, variant=var, max_gn=3, n_steps=4000, init_center=r_sc["center"])
        # drop_L2 and drop_L5
        all_t = {k: np.ones_like(v, dtype=bool) for k, v in m_sc.items()}
        pnames_s, _, psig_s, _, _ = build_param_spec(eng_fr, cfg, var)
        _, J_all, _, _, _, _, _ = build_fast_surrogate_and_fisher(
            eng_fr, all_t, np.eye(cov_5b.shape[0]), r_sc["center"], pnames_s, psig_s, use_eft=(var != "linear_8_6")
        )
        piv = np.array([0.0 if not np.isfinite(psig_s[p]) else 1.0 / (psig_s[p] ** 2) for p in pnames_s])
        drops_sc = {}
        for sub in ("drop_L2", "drop_L5"):
            m_sub = make_subset_mask(m_sc, sub, eng_fr.theta_arcmin)
            r_sub = run_converged_blinded_fit(eng_fr, dv_5b, m_sub, cov_5b, cfg, rng, variant=var, max_gn=2, n_steps=6000, init_center=r_sc["center"])
            k_sub = make_keep_flat(m_sub)
            P_sub = np.linalg.inv(J_all[k_sub].T @ np.linalg.solve(cov_5b[np.ix_(k_sub, k_sub)], J_all[k_sub]) + np.diag(piv))
            sd = float(np.sqrt(max(float(P_sub[1, 1] - r_sc["P_cov"][1, 1]), 1e-8)))
            drops_sc[sub] = round(float(r_sub["mean"][1] - r_sc["mean"][1]) / sd, 3)

        scale_ladder[sname] = {
            "R_min_w": rw, "R_min_gt": rgt, "theta_max_w": thmax, "model": var,
            "chi2_3x2": round(r_sc["chi2_map"], 2), "dof_3x2": round(r_sc["dof_eff"], 1),
            "rchi2_3x2": round(r_sc["chi2_map"] / r_sc["dof_eff"], 3), "pte_3x2": round(r_sc["pte_analytic"], 4),
            "chi2_w": round(r_w["chi2_map"], 2), "dof_w": round(r_w["dof_eff"], 1),
            "rchi2_w": round(r_w["chi2_map"] / r_w["dof_eff"], 3), "pte_w": round(r_w["pte_analytic"], 4),
            "drop_L2_sigma": drops_sc["drop_L2"], "drop_L5_sigma": drops_sc["drop_L5"],
            "sigma_S8": round(float(r_sc["std"][1]), 4), "sigma_Om": round(float(r_sc["std"][0]), 4),
            "dS8_vs_lsx": round(float(r_sc["mean"][1]) - ref_s8_lsx, 4),
            "dOm_vs_lsx": round(float(r_sc["mean"][0]) - ref_om_lsx, 4),
        }
        log(
            f"  [Scale {sname:16s}] w rchi2={scale_ladder[sname]['rchi2_w']:.2f} (p={scale_ladder[sname]['pte_w']:.3f}) | "
            f"3x2 rchi2={scale_ladder[sname]['rchi2_3x2']:.3f} | drop_L2={drops_sc['drop_L2']:+.2f}s, drop_L5={drops_sc['drop_L5']:+.2f}s | "
            f"dOm_vs_lsx={scale_ladder[sname]['dOm_vs_lsx']:+.4f}",
            t0,
        )

    log("=== PART 3: n(z) calibration tests (fix sigma_dz_total bug, photo-z stretch s_z, nz_som_deep) ===", t0)
    z_c, nz_all, dz_tot_sigs, st_tot_sigs = load_frostz_nz_variant("som_all")
    _, nz_deep, _, _ = load_frostz_nz_variant("som_deep")

    nz_tests = {}
    # 3a: Fix sigma_dz_total bug (was hardcoded 0.010 because theory_3x2pt looked for missing key 'sigma_dz_som')
    eng_dz = ThreeByTwoEngine.create("frostz", cfg)
    eng_dz.lens_meta["alpha_mag"] = list(alpha_flux)
    eng_dz.lens_meta["dz_sigma"] = list(dz_tot_sigs)
    r_dz = run_converged_blinded_fit(eng_dz, dv_5b, masks_fr_eft, cov_5b, cfg, rng, variant="fiducial", n_steps=12000, init_center=fr5_fid["center"])
    drops_dz = eval_drop_bins(eng_dz, dv_5b, masks_fr_eft, cov_5b, r_dz)
    nz_tests["fix_sigma_dz_total"] = {
        "dz_sigma_used": dz_tot_sigs,
        "chi2_map": round(r_dz["chi2_map"], 2), "dof_eff": round(r_dz["dof_eff"], 1),
        "rchi2": round(r_dz["chi2_map"] / r_dz["dof_eff"], 3), "pte": round(r_dz["pte_analytic"], 4),
        "sigma_S8": round(float(r_dz["std"][1]), 4), "sigma_Om": round(float(r_dz["std"][0]), 4),
        "dS8_vs_lsx": round(float(r_dz["mean"][1]) - ref_s8_lsx, 4),
        "dOm_vs_lsx": round(float(r_dz["mean"][0]) - ref_om_lsx, 4),
        "dz_l_map": [round(float(r_dz["center"][f"dz_l_{k}"]), 4) for k in range(5)],
        "drops": drops_dz,
    }
    log(
        f"  [fix_sigma_dz_total] chi2={r_dz['chi2_map']:.1f}/{r_dz['dof_eff']:.1f} | "
        f"drop_L2={drops_dz['drop_L2']['dS8_sigma_diff']:+.2f}s, drop_L5={drops_dz['drop_L5']['dS8_sigma_diff']:+.2f}s | "
        f"dOm_vs_lsx={nz_tests['fix_sigma_dz_total']['dOm_vs_lsx']:+.4f} | dz_l={nz_tests['fix_sigma_dz_total']['dz_l_map']}",
        t0,
    )

    # 3b: Fix sigma_dz_total + photo-z stretch s_z_0..4
    r_st = run_stretch_fit(eng_dz, dv_5b, masks_fr_eft, cov_5b, cfg, rng, st_tot_sigs, r_dz["center"], n_steps=14000, n_walkers=6)
    nz_tests["fix_dz_and_stretch"] = {
        "sigma_stretch_used": st_tot_sigs,
        "chi2_map": round(r_st["chi2_map"], 2), "dof_eff": round(r_st["dof_eff"], 1),
        "rchi2": round(r_st["chi2_map"] / r_st["dof_eff"], 3), "pte": round(r_st["pte"], 4),
        "rhat_max": round(r_st["rhat_max"], 4),
        "sigma_S8": round(float(r_st["std"][1]), 4), "sigma_Om": round(float(r_st["std"][0]), 4),
        "dS8_vs_lsx": round(float(r_st["mean"][1]) - ref_s8_lsx, 4),
        "dOm_vs_lsx": round(float(r_st["mean"][0]) - ref_om_lsx, 4),
        "s_z_map": r_st["s_z_map"],
        "dz_l_map": r_st["dz_l_map"],
        "b1_map": r_st["b1_map"],
    }
    log(
        f"  [fix_dz_and_stretch] chi2={r_st['chi2_map']:.1f}/{r_st['dof_eff']:.1f} (p={r_st['pte']:.3f}) | "
        f"s_z={r_st['s_z_map']} | dOm_vs_lsx={nz_tests['fix_dz_and_stretch']['dOm_vs_lsx']:+.4f}, "
        f"dS8_vs_lsx={nz_tests['fix_dz_and_stretch']['dS8_vs_lsx']:+.4f}",
        t0,
    )

    # 3c: Swap nz_som_all -> nz_som_deep (with sigma_dz_total)
    eng_deep = ThreeByTwoEngine.create("frostz", cfg)
    eng_deep.nz_l = nz_deep
    eng_deep.lens_meta["alpha_mag"] = list(alpha_flux)
    eng_deep.lens_meta["dz_sigma"] = list(dz_tot_sigs)
    r_deep = run_converged_blinded_fit(eng_deep, dv_5b, masks_fr_eft, cov_5b, cfg, rng, variant="fiducial", n_steps=12000, init_center=fr5_fid["center"])
    drops_deep = eval_drop_bins(eng_deep, dv_5b, masks_fr_eft, cov_5b, r_deep)
    nz_tests["nz_som_deep"] = {
        "chi2_map": round(r_deep["chi2_map"], 2), "dof_eff": round(r_deep["dof_eff"], 1),
        "rchi2": round(r_deep["chi2_map"] / r_deep["dof_eff"], 3), "pte": round(r_deep["pte_analytic"], 4),
        "sigma_S8": round(float(r_deep["std"][1]), 4), "sigma_Om": round(float(r_deep["std"][0]), 4),
        "dS8_vs_lsx": round(float(r_deep["mean"][1]) - ref_s8_lsx, 4),
        "dOm_vs_lsx": round(float(r_deep["mean"][0]) - ref_om_lsx, 4),
        "drops": drops_deep,
    }
    log(
        f"  [nz_som_deep] chi2={r_deep['chi2_map']:.1f}/{r_deep['dof_eff']:.1f} | "
        f"drop_L2={drops_deep['drop_L2']['dS8_sigma_diff']:+.2f}s, drop_L5={drops_deep['drop_L5']['dS8_sigma_diff']:+.2f}s | "
        f"dOm_vs_lsx={nz_tests['nz_som_deep']['dOm_vs_lsx']:+.4f}",
        t0,
    )

    # 3d: Matched linear_8_6 on LSx as well for apples-to-apples Delta-Omega_m comparison
    masks_lsx_lin = build_scale_cut_mask(eng_lsx.theta_arcmin, eng_lsx.lens_meta["z_means"], cfg, "linear_baseline")
    lsx_lin = run_converged_blinded_fit(eng_lsx, dv_lsx, masks_lsx_lin, cov_lsx, cfg, rng, variant="linear_8_6", n_steps=10000, init_center=lsx_fid["center"])
    eng_fr_froz = ThreeByTwoEngine.create("frostz", cfg)
    eng_fr_froz.lens_meta["alpha_mag"] = list(alpha_frozen)
    fr5_froz = run_converged_blinded_fit(eng_fr_froz, dv_5b, masks_fr_eft, cov_5b, cfg, rng, variant="fiducial", n_steps=10000, init_center=fr5_fid["center"])

    delta_om_decomposition = {
        "baseline_5b_mlp_eft_vs_lsx_eft": round(ref_om_5b - ref_om_lsx, 4),
        "matched_area_3b_mlp_eft_vs_lsx_eft": round(ref_om_3b - ref_om_lsx, 4),
        "matched_linear_8_6_5b_vs_lsx_lin": round((scale_ladder["lin_8_6"]["dOm_vs_lsx"] + ref_om_lsx) - float(lsx_lin["mean"][0]), 4),
        "5b_mlp_lin_12_12_vs_lsx_eft": scale_ladder["lin_12_12"]["dOm_vs_lsx"],
        "5b_mlp_alpha_frozen_vs_lsx_eft": round(float(fr5_froz["mean"][0]) - ref_om_lsx, 4),
        "5b_mlp_fix_sigma_dz_vs_lsx_eft": nz_tests["fix_sigma_dz_total"]["dOm_vs_lsx"],
        "5b_mlp_fix_dz_and_stretch_vs_lsx_eft": nz_tests["fix_dz_and_stretch"]["dOm_vs_lsx"],
        "5b_mlp_nz_som_deep_vs_lsx_eft": nz_tests["nz_som_deep"]["dOm_vs_lsx"],
        "5b_mlp_drop_L2_vs_lsx_eft": drops_dz["drop_L2"]["dOm_vs_lsx"],
        "5b_mlp_drop_L5_vs_lsx_eft": drops_dz["drop_L5"]["dOm_vs_lsx"],
    }
    log(f"  [Delta-Omega_m decomposition] {delta_om_decomposition}", t0)

    log("=== PART 4: 14-tracer LSx + frostz covariance conditioning fix & rhat_max < 1.01 MCMC ===", t0)
    joint_audit = analyze_14tracer_covariance(
        eng_lsx, eng_dz, dv_lsx, dv_5b, masks_lsx_eft, masks_fr_eft, cfg,
        n_fr_bar=n_5b, area_fr=area_5b,
        ref_om_lsx=ref_om_lsx, ref_s8_lsx=ref_s8_lsx,
        sig_om_lsx=sig_om_lsx, sig_s8_lsx=sig_s8_lsx,
        blind_id=stamp_5b["BLIND_ID"], rng=rng, t0_wall=t0,
    )

    out = {
        "blind_id": stamp_5b["BLIND_ID"],
        "blind_sha256": stamp_5b["BLIND_SHA256"],
        "smoking_gun_bugs_found": {
            "theory_3x2pt_sigma_dz_key_bug": "theory_3x2pt.py:129 queried missing key 'sigma_dz_som' (default 0.010) instead of 'sigma_dz_total' ([0.00615, 0.02298, 0.01656, 0.00888, 0.00691]); L2 was 2.3x too tight and stretch sigma_stretch_total=0.364 was omitted.",
            "wave3_wave4_selection_mismatch": "Wave 3/4 selected all fail==0, 17.5<=mref<=22.5 (n_bar=1.67/arcmin^2; L2=0.546/arcmin^2) without the DeepOpt quality cut (sigma_z/(1+z)<=0.035, odds>=0.7, n_bar=0.83/arcmin^2; L2=0.194/arcmin^2) used in lens_nz_calibration.json.",
        },
        "residuals_5b_mlp": res_5b,
        "residuals_3b_mlp": res_3b,
        "residuals_lsx": res_lsx,
        "scale_cut_ladder_5b": scale_ladder,
        "nz_calibration_tests_5b": nz_tests,
        "delta_om_decomposition": delta_om_decomposition,
        "joint_14tracer_cov_audit": joint_audit,
        "wall_time_s": round(time.time() - t0, 1),
    }
    (DATA_DIR / "wave5_frostz_closure.json").write_text(json.dumps(out, indent=2))
    log(f"Saved {DATA_DIR / 'wave5_frostz_closure.json'} in {time.time()-t0:.1f}s.", t0)


if __name__ == "__main__":
    main()
