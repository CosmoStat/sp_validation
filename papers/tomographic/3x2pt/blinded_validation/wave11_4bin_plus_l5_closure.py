#!/usr/bin/env python3
"""River 2 Wave 4 (Part 3): Strictly Blinded 3x2pt Closure Comparing
Production 4-Bin `opt_4bin_strat_q70` vs 4-Bin + High-z `L5_unwise` (`z in [0.80, 1.05]`).

HARD BLINDING WALL:
- Enforces `require_blind_stamp` on every real-data file before loading.
- Uses machine-precision `reblind_dv_atomic` when updating L5_unwise from init n(z)/alpha
  to calibrated SOM nz_som_deep + exact flux-perturbed alpha_mag.
- NEVER prints, logs, or writes absolute (Omega_m, S_8, sigma_8) on real data.
- All cosmology shifts are strictly zero-centered relative to 4-bin `opt_4bin_strat_q70`
  or each variant's own fiducial 3x2pt fit.
- Exports a frozen re-blinded bundle for River 4 if 4-bin + L5_unwise passes closure.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

BV_DIR = Path(__file__).resolve().parent
R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
DATA_DIR = R4_DIR / "data"

if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from blinding import apply_blind_atomic, reblind_dv_atomic, require_blind_stamp  # noqa: E402
from stage_p_blinded_chains import build_param_spec, make_subset_mask  # noqa: E402
from stage_v_and_cov import build_fast_surrogate_and_fisher  # noqa: E402
from theory_3x2pt import ThreeByTwoEngine, build_scale_cut_mask, load_analysis_config  # noqa: E402
from wave3_verify_cov_and_chains import compute_physical_covariance, run_converged_blinded_fit  # noqa: E402
from wave5_frostz_closure import build_custom_scale_mask  # noqa: E402
from wave6_bstar_eval import fast_subset_fit  # noqa: E402
from wave8_measure_depth_invariant_frostz import _eval_w_gt_chi2  # noqa: E402
from wave10_4bin_vs_5bin_closure import eval_pred_center  # noqa: E402
from wave10_clustering_z_desi import fit_clustering_z_template  # noqa: E402
from wave11_5bin_l3_desi_rescue import shift_and_stretch_nz  # noqa: E402


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def build_engine_from_arrays(
    z_l: np.ndarray,
    nz_l: np.ndarray,
    n_bar: list[float],
    alpha_mag: list[float],
    dz_sigma: list[float],
    cfg: dict,
) -> ThreeByTwoEngine:
    eng = ThreeByTwoEngine.create("frostz", cfg)
    n_bins = nz_l.shape[1]
    z_means = [float(np.trapezoid(z_l * nz_l[:, k], z_l)) for k in range(n_bins)]
    eng.z_l = np.asarray(z_l, dtype=np.float64)
    eng.nz_l = np.asarray(nz_l, dtype=np.float64)
    eng.lens_meta = dict(eng.lens_meta)
    eng.lens_meta["n_bins"] = n_bins
    eng.lens_meta["z_means"] = z_means
    eng.lens_meta["n_bar_arcmin2"] = [float(x) for x in n_bar]
    eng.lens_meta["dz_sigma"] = [float(x) for x in dz_sigma]
    eng.lens_meta["b1_fid"] = [1.25 + 0.65 * zm for zm in z_means]
    eng.lens_meta["alpha_mag"] = [float(x) for x in alpha_mag]
    return eng


def run_mock_reblind_check(
    eng_old: ThreeByTwoEngine,
    eng_new: ThreeByTwoEngine,
    masks_old: dict[str, np.ndarray],
    masks_new: dict[str, np.ndarray],
    cfg: dict,
) -> dict:
    fid = cfg["fiducial_cosmology"]
    b1_true = np.asarray(eng_new.lens_meta["b1_fid"], dtype=np.float64)
    dv_truth = eng_new.predict_real_space(omega_m=fid["omega_m"], S_8=fid["S_8"], b1=b1_true)
    dv_truth = {k: np.asarray(v, dtype=np.float64) for k, v in dv_truth.items()}
    throwaway = (0.33, 0.78)
    dv_b_old, _ = apply_blind_atomic(dv_truth, eng_old, masks_old, throwaway_point=throwaway)
    dv_b_rebl, _ = reblind_dv_atomic(dv_b_old, eng_old, masks_old, eng_new, masks_new, throwaway_point=throwaway)
    dv_b_new, _ = apply_blind_atomic(dv_truth, eng_new, masks_new, throwaway_point=throwaway)
    max_diff = float(max(np.max(np.abs(dv_b_rebl[k] - dv_b_new[k])) for k in ("xi_p", "xi_m", "gt", "w")))
    return {
        "throwaway_point": list(throwaway),
        "reblind_max_abs_diff": max_diff,
        "reblind_exact_pass": bool(max_diff < 1e-12),
    }


def main() -> None:
    t0 = time.time()
    cfg = load_analysis_config()
    fid = cfg["fiducial_cosmology"]
    area_cs = float(cfg["survey"]["area_tomo_deg2"])
    rng = np.random.default_rng(20261260)

    # 1. Enforce HARD BLINDING WALL on 4-bin prod and 4-bin+L5_unwise init blinded bundles
    st4 = json.loads((DATA_DIR / "unions_3x2pt_frostz_prod_4bin_blinded.stamp.json").read_text())
    st5 = json.loads((DATA_DIR / "unions_3x2pt_frostz_w11_4bin_plus_l5_unwise_init_blinded.stamp.json").read_text())
    require_blind_stamp(st4)
    require_blind_stamp(st5)

    prod4_meta = json.loads((DATA_DIR / "unions_3x2pt_frostz_prod_4bin_blinded.json").read_text())
    d4 = np.load(DATA_DIR / "unions_3x2pt_frostz_prod_4bin_blinded.npz")
    d5 = np.load(DATA_DIR / "unions_3x2pt_frostz_w11_4bin_plus_l5_unwise_init_blinded.npz")

    dv4 = {k: np.asarray(d4[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}
    dv5_init = {k: np.asarray(d5[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}
    theta_meas = np.asarray(d4["theta_arcmin"], dtype=np.float64)
    z_l = np.asarray(d4["z_l"], dtype=np.float64)
    nz_l_4 = np.asarray(d4["nz_l"], dtype=np.float64)
    nbar_4 = list(np.asarray(d4["n_bar_arcmin2"], dtype=np.float64))
    alpha_4 = list(np.asarray(d4["alpha_mag"], dtype=np.float64))
    dz_sig_4 = list(np.asarray(d4["dz_sigma"], dtype=np.float64))
    area_eff = float(prod4_meta["area_eff_deg2"])

    # 2. Load L5_unwise SOM n(z), exact flux-perturbed alpha_mag, DESI w_ur, and measurement summary
    l5_cal = json.loads((DATA_DIR / "wave11_l5_unwise_som_nz_and_alpha.json").read_text())
    l5_wz = json.loads((DATA_DIR / "wave11_l5_unwise_desi_wz.json").read_text())
    l5_meas = json.loads((DATA_DIR / "wave11_l5_unwise_measure.json").read_text())

    som_l5 = l5_cal["som_nz"]
    alpha_l5 = float(l5_cal["alpha_mag"]["full_dk0p01"]["alpha_mag_flux"])
    alpha_l5_err = float(l5_cal["alpha_mag"]["full_dk0p01"]["alpha_mag_err"])
    nbar_l5 = float(l5_meas["n_bar_l5_arcmin2"])

    # Refit DESI DR1 LRG+ELG w_ur against L5_unwise nz_som_deep, nz_som_all, nz_raw_deep
    z_mids_wz = np.asarray(l5_wz["z_mids"], dtype=np.float64)
    y15_wz = np.array([np.nan if x is None else float(x) for x in l5_wz["y_wz_1_5"]], dtype=np.float64)
    e15_wz = np.array([np.nan if x is None else float(x) for x in l5_wz["y_err_1_5"]], dtype=np.float64)
    y05_wz = np.array([np.nan if x is None else float(x) for x in l5_wz["y_wz_0p5_3"]], dtype=np.float64)
    e05_wz = np.array([np.nan if x is None else float(x) for x in l5_wz["y_err_0p5_3"]], dtype=np.float64)

    zg_som = np.asarray(som_l5["nz_curves"]["z"], dtype=np.float64)
    nz_l5_som_deep = np.clip(np.interp(z_l, zg_som, np.asarray(som_l5["nz_curves"]["nz_som_deep"], dtype=np.float64)), 0.0, None)
    nz_l5_som_deep /= max(float(np.trapezoid(nz_l5_som_deep, z_l)), 1e-12)
    nz_l5_som_all = np.clip(np.interp(z_l, zg_som, np.asarray(som_l5["nz_curves"]["nz_som_all"], dtype=np.float64)), 0.0, None)
    nz_l5_som_all /= max(float(np.trapezoid(nz_l5_som_all, z_l)), 1e-12)
    nz_l5_raw_deep = np.clip(np.interp(z_l, zg_som, np.asarray(som_l5["nz_curves"]["nz_raw_deep"], dtype=np.float64)), 0.0, None)
    nz_l5_raw_deep /= max(float(np.trapezoid(nz_l5_raw_deep, z_l)), 1e-12)

    desi_l5_refit = {}
    for kname, nzk in [("nz_som_deep", nz_l5_som_deep), ("nz_som_all", nz_l5_som_all), ("nz_raw_deep", nz_l5_raw_deep)]:
        desi_l5_refit[kname] = {
            "1_5": fit_clustering_z_template(z_mids_wz, y15_wz, e15_wz, z_l, nzk, z_window=(0.65, 1.25)),
            "0p5_3": fit_clustering_z_template(z_mids_wz, y05_wz, e05_wz, z_l, nzk, z_window=(0.65, 1.25)),
        }
        f15 = desi_l5_refit[kname]["1_5"]
        log(
            f"[DESI L5_unwise w_ur vs {kname:11s}] z_tpl={f15['z_mean_template']:.4f} vs z_dir={f15['z_mean_wz_direct']:.4f} | "
            f"dz={f15['dz_wz']:+.4f}+/-{f15['dz_wz_err']:.4f} st={f15['stretch_wz']:.3f}",
            t0,
        )

    # 3. Build engines:
    #    - eng_4bin: Wave 10 production 4-bin opt_4bin_strat_q70
    #    - eng_5b_init: exact engine used when dv5_init was blinded in Job 2A
    #    - eng_5b_prod: 4-bin + L5_unwise with calibrated nz_som_deep + exact flux-perturbed alpha_mag
    #    - eng_5b_som_all: sensitivity check with nz_som_all (high SOM coverage)
    #    - eng_5b_desi_anch: sensitivity check with DESI w_ur anchored L5_unwise
    eng_4bin = build_engine_from_arrays(z_l, nz_l_4, nbar_4, alpha_4, dz_sig_4, cfg)
    eng_5b_init = build_engine_from_arrays(
        z_l,
        np.asarray(d5["nz_l_init"], dtype=np.float64),
        list(np.asarray(d5["n_bar_arcmin2"], dtype=np.float64)),
        list(np.asarray(d5["alpha_mag_init"], dtype=np.float64)),
        list(np.asarray(d5["dz_sigma_init"], dtype=np.float64)),
        cfg,
    )
    masks_5b_init_eft = build_scale_cut_mask(eng_5b_init.theta_arcmin, eng_5b_init.lens_meta["z_means"], cfg, "eft_1loop")

    nbar_5b = nbar_4 + [nbar_l5]
    alpha_5b = alpha_4 + [alpha_l5]
    dz_sig_5b_deep = dz_sig_4 + [float(som_l5["sigma_dz_total_deep"])]
    dz_sig_5b_all = dz_sig_4 + [float(som_l5["sigma_dz_total_all"])]

    eng_5b_prod = build_engine_from_arrays(
        z_l, np.column_stack([nz_l_4, nz_l5_som_deep]), nbar_5b, alpha_5b, dz_sig_5b_deep, cfg
    )
    eng_5b_som_all = build_engine_from_arrays(
        z_l, np.column_stack([nz_l_4, nz_l5_som_all]), nbar_5b, alpha_5b, dz_sig_5b_all, cfg
    )
    f_desi_l5 = desi_l5_refit["nz_som_deep"]["1_5"]
    nz_l5_desi = shift_and_stretch_nz(z_l, nz_l5_som_deep, dz=float(f_desi_l5["dz_wz"]), stretch=float(f_desi_l5["stretch_wz"]))
    dz_sig_5b_desi = dz_sig_4 + [float(np.hypot(float(f_desi_l5["dz_wz_err"]), 0.008))]
    eng_5b_desi = build_engine_from_arrays(
        z_l, np.column_stack([nz_l_4, nz_l5_desi]), nbar_5b, alpha_5b, dz_sig_5b_desi, cfg
    )

    masks_5b_prod_eft = build_scale_cut_mask(eng_5b_prod.theta_arcmin, eng_5b_prod.lens_meta["z_means"], cfg, "eft_1loop")
    mock_reblind = run_mock_reblind_check(eng_5b_init, eng_5b_prod, masks_5b_init_eft, masks_5b_prod_eft, cfg)
    log(f"Mock reblind_dv_atomic check (4bin+L5_unwise): max_diff={mock_reblind['reblind_max_abs_diff']:.2e} (pass={mock_reblind['reblind_exact_pass']})", t0)

    # Atomically re-blind dv5_init -> dv5_prod (machine precision!)
    dv5_prod, st5_prod = reblind_dv_atomic(dv5_init, eng_5b_init, masks_5b_init_eft, eng_5b_prod, masks_5b_prod_eft)

    def _fit_converged(eng: ThreeByTwoEngine, dv_use: dict, masks: dict, cov: np.ndarray, init_c: dict | None = None, max_gn: int = 2) -> dict:
        r = run_converged_blinded_fit(eng, dv_use, masks, cov, cfg, rng, variant="fiducial", max_gn=max_gn, n_steps=18000, init_center=init_c)
        for n_retry in (45000, 80000):
            if float(r["rhat_max"]) < 1.009:
                break
            r = run_converged_blinded_fit(eng, dv_use, masks, cov, cfg, rng, variant="fiducial", max_gn=1, n_steps=n_retry, init_center=r["center"])
        return r

    # 4. Fit 4-bin baseline (`opt_4bin_strat_q70`, EFT 8/6, theta <= 100')
    cov4 = compute_physical_covariance(
        eng_4bin, fid["omega_m"], fid["S_8"],
        np.asarray(eng_4bin.lens_meta["b1_fid"], dtype=np.float64),
        area_cs_deg2=area_cs, area_lens_deg2=area_eff, area_overlap_deg2=area_eff,
        n_lens_arcmin2_override=nbar_4, include_ssc=True, include_cng=True,
    )["cov_total"]
    masks4_86 = build_custom_scale_mask(eng_4bin.theta_arcmin, eng_4bin.lens_meta["z_means"], cfg, 8.0, 6.0, 100.0)
    r4 = _fit_converged(eng_4bin, dv4, masks4_86, cov4)
    om4, s8_4 = float(r4["mean"][0]), float(r4["mean"][1])
    sig_om4, sig_s8_4 = float(r4["std"][0]), float(r4["std"][1])
    fom4 = float(1.0 / np.sqrt(max(float(np.linalg.det(r4["P_cov"][:2, :2])), 1e-18)))
    probes4 = _eval_w_gt_chi2(dv4, eval_pred_center(eng_4bin, r4["center"], cfg), cov4, masks4_86, theta_meas, 4)
    log(
        f"[4-bin opt_4bin_strat_q70] rchi2={r4['chi2_map']/max(r4['dof_eff'],1):.3f} pte={r4['pte_analytic']:.3f} | "
        f"sig(S8)={sig_s8_4:.4f} sig(Om)={sig_om4:.4f} FoM={fom4:.0f} | rhat={r4['rhat_max']:.4f}",
        t0,
    )

    # 5. Fit 4-bin + L5_unwise (5-bin high-z, EFT 8/6, theta <= 100') + full LOO + scale cuts
    cov5 = compute_physical_covariance(
        eng_5b_prod, fid["omega_m"], fid["S_8"],
        np.asarray(eng_5b_prod.lens_meta["b1_fid"], dtype=np.float64),
        area_cs_deg2=area_cs, area_lens_deg2=area_eff, area_overlap_deg2=area_eff,
        n_lens_arcmin2_override=nbar_5b, include_ssc=True, include_cng=True,
    )["cov_total"]
    masks5_86 = build_custom_scale_mask(eng_5b_prod.theta_arcmin, eng_5b_prod.lens_meta["z_means"], cfg, 8.0, 6.0, 100.0)
    masks5_1212 = build_custom_scale_mask(eng_5b_prod.theta_arcmin, eng_5b_prod.lens_meta["z_means"], cfg, 12.0, 12.0, 100.0)

    r5 = _fit_converged(eng_5b_prod, dv5_prod, masks5_86, cov5)
    om5, s8_5 = float(r5["mean"][0]), float(r5["mean"][1])
    sig_om5, sig_s8_5 = float(r5["std"][0]), float(r5["std"][1])
    fom5 = float(1.0 / np.sqrt(max(float(np.linalg.det(r5["P_cov"][:2, :2])), 1e-18)))
    pred5 = eval_pred_center(eng_5b_prod, r5["center"], cfg)
    probes5 = _eval_w_gt_chi2(dv5_prod, pred5, cov5, masks5_86, theta_meas, 5)

    # Per-bin w(theta) and gamma_t chi2 for L5_unwise alone
    n_cs = 2 * 10 * len(theta_meas)
    n_gt_tot = 5 * 4 * len(theta_meas)
    w_res_l5 = dv5_prod["w"][4] - pred5["w"][4]
    mw_l5 = masks5_86["w"][4]
    i_w5_start = n_cs + n_gt_tot + 4 * len(theta_meas)
    C_w5 = cov5[i_w5_start : i_w5_start + len(theta_meas), i_w5_start : i_w5_start + len(theta_meas)]
    idx_w5 = np.flatnonzero(mw_l5)
    L_w5 = np.linalg.cholesky(0.5 * (C_w5[np.ix_(idx_w5, idx_w5)] + C_w5[np.ix_(idx_w5, idx_w5)].T) + 1e-18 * np.eye(idx_w5.size))
    c2_w5 = float(np.sum(np.linalg.solve(L_w5, w_res_l5[idx_w5]) ** 2))

    gt_res_l5 = (dv5_prod["gt"][4] - pred5["gt"][4]).reshape(-1)
    mgt_l5 = masks5_86["gt"][4].reshape(-1)
    i_gt5_start = n_cs + 4 * 4 * len(theta_meas)
    C_gt5 = cov5[i_gt5_start : i_gt5_start + 4 * len(theta_meas), i_gt5_start : i_gt5_start + 4 * len(theta_meas)]
    idx_gt5 = np.flatnonzero(mgt_l5)
    L_gt5 = np.linalg.cholesky(0.5 * (C_gt5[np.ix_(idx_gt5, idx_gt5)] + C_gt5[np.ix_(idx_gt5, idx_gt5)].T) + 1e-18 * np.eye(idx_gt5.size))
    c2_gt5 = float(np.sum(np.linalg.solve(L_gt5, gt_res_l5[idx_gt5]) ** 2))

    from scipy.stats import chi2 as chi2_dist
    l5_only_chi2 = {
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
        f"[4-bin + L5_unwise] rchi2={r5['chi2_map']/max(r5['dof_eff'],1):.3f} pte={r5['pte_analytic']:.3f} | "
        f"sig(S8)={sig_s8_5:.4f} ({100*(1-sig_s8_5/sig_s8_4):+.1f}%) sig(Om)={sig_om5:.4f} ({100*(1-sig_om5/sig_om4):+.1f}%) "
        f"FoM={fom5:.0f} ({100*(fom5/fom4-1):+.1f}%) | L5 w rchi2={l5_only_chi2['w_l5_rchi2']:.2f} gt rchi2={l5_only_chi2['gt_l5_rchi2']:.2f} | rhat={r5['rhat_max']:.4f}",
        t0,
    )

    # Full LOO: drop_L1..L5 (L5 = L5_unwise) & drop_S1..S4
    pnames5, pmean_d5, psig_d5, lo5, hi5 = build_param_spec(eng_5b_prod, cfg, "fiducial")
    pmean_vec5 = np.array([pmean_d5[p] for p in pnames5], dtype=np.float64)
    prior_iv5 = np.array([1.0 / (psig_d5[p] ** 2) for p in pnames5], dtype=np.float64)
    all_t5 = {k: np.ones_like(v, dtype=bool) for k, v in masks5_86.items()}
    t0_all5, J_all5, _, _, _, _, _ = build_fast_surrogate_and_fisher(
        eng_5b_prod, all_t5, np.eye(cov5.shape[0]), r5["center"], pnames5, psig_d5, use_eft=True
    )

    loo5 = {}
    for sname in [f"drop_L{k}" for k in range(1, 6)] + [f"drop_S{i}" for i in range(1, 5)]:
        mk = make_subset_mask(masks5_86, sname, eng_5b_prod.theta_arcmin)
        rk = fast_subset_fit(eng_5b_prod, dv5_prod, mk, cov5, r5["center"], t0_all5, J_all5, pnames5, pmean_vec5, prior_iv5, lo5, hi5, rng)
        if float(rk["rhat_max"]) >= 1.0098:
            rk = run_converged_blinded_fit(eng_5b_prod, dv5_prod, mk, cov5, cfg, rng, variant="fiducial", max_gn=1, n_steps=40000, init_center=r5["center"])
        sd_om = float(np.sqrt(max(abs(float(rk["P_cov"][0, 0] - r5["P_cov"][0, 0])), 1e-8)))
        sd_s8 = float(np.sqrt(max(abs(float(rk["P_cov"][1, 1] - r5["P_cov"][1, 1])), 1e-8)))
        key_out = "drop_L5_unwise" if sname == "drop_L5" else sname
        loo5[key_out] = {
            "dS8_sigma_diff": round(float((rk["mean"][1] - s8_5) / sd_s8), 3),
            "dOm_sigma_diff": round(float((rk["mean"][0] - om5) / sd_om), 3),
            "dS8_raw": round(float(rk["mean"][1] - s8_5), 5),
            "dOm_raw": round(float(rk["mean"][0] - om5), 5),
            "rchi2": round(float(rk.get("rchi2", rk["chi2_map"] / max(rk["dof_eff"], 1.0))), 3),
            "rhat_max": round(float(rk["rhat_max"]), 4),
        }
        log(f"  [LOO {key_out:15s}] dS8={loo5[key_out]['dS8_sigma_diff']:+.2f}s, dOm={loo5[key_out]['dOm_sigma_diff']:+.2f}s, rchi2={loo5[key_out]['rchi2']:.3f}, rhat={loo5[key_out]['rhat_max']:.4f}", t0)

    # Scale-cut & probe-split robustness on 4-bin + L5_unwise (fast_subset_fit on shared Jacobian, exact fallback if rhat >= 1.0098)
    variants_extra = {}
    for vtag, vmask in [
        ("3x2pt_12_12", masks5_1212),
        ("2x2pt_eft_8_6", make_subset_mask(masks5_86, "2x2pt_only", eng_5b_prod.theta_arcmin)),
        ("2x2pt_12_12", make_subset_mask(masks5_1212, "2x2pt_only", eng_5b_prod.theta_arcmin)),
        ("cosmic_shear_only", make_subset_mask(masks5_86, "cosmic_shear_only", eng_5b_prod.theta_arcmin)),
    ]:
        rv = fast_subset_fit(eng_5b_prod, dv5_prod, vmask, cov5, r5["center"], t0_all5, J_all5, pnames5, pmean_vec5, prior_iv5, lo5, hi5, rng)
        if float(rv["rhat_max"]) >= 1.0098:
            rv = _fit_converged(eng_5b_prod, dv5_prod, vmask, cov5, r5["center"], max_gn=1)
        v_om, v_s8 = float(rv["mean"][0]), float(rv["mean"][1])
        sd_om = float(np.sqrt(max(abs(float(rv["P_cov"][0, 0] - r5["P_cov"][0, 0])), 1e-8)))
        sd_s8 = float(np.sqrt(max(abs(float(rv["P_cov"][1, 1] - r5["P_cov"][1, 1])), 1e-8)))
        variants_extra[vtag] = {
            "rchi2": round(float(rv.get("rchi2", rv["chi2_map"] / max(rv["dof_eff"], 1.0))), 3),
            "pte": round(float(rv.get("pte_analytic", 0.5)), 4),
            "sigma_S8": round(float(rv["std"][1]), 4),
            "sigma_Om": round(float(rv["std"][0]), 4),
            "dS8_vs_5b_unwise": round(v_s8 - s8_5, 5),
            "dOm_vs_5b_unwise": round(v_om - om5, 5),
            "dS8_sigma_diff": round((v_s8 - s8_5) / sd_s8, 3),
            "dOm_sigma_diff": round((v_om - om5) / sd_om, 3),
            "rhat_max": round(float(rv["rhat_max"]), 4),
        }
        log(f"  [Variant {vtag:18s}] rchi2={variants_extra[vtag]['rchi2']:.3f} sig(S8)={rv['std'][1]:.4f} sig(Om)={rv['std'][0]:.4f} rhat={rv['rhat_max']:.4f}", t0)

    # Sensitivity checks: nz_som_all & DESI w_ur-anchored L5_unwise
    nz_sensitivity = {}
    for stag, eng_s in [("l5_nz_som_all", eng_5b_som_all), ("l5_desi_wz_anchored", eng_5b_desi)]:
        cov_s = compute_physical_covariance(
            eng_s, fid["omega_m"], fid["S_8"],
            np.asarray(eng_s.lens_meta["b1_fid"], dtype=np.float64),
            area_cs_deg2=area_cs, area_lens_deg2=area_eff, area_overlap_deg2=area_eff,
            n_lens_arcmin2_override=nbar_5b, include_ssc=True, include_cng=True,
        )["cov_total"]
        ms_86 = build_custom_scale_mask(eng_s.theta_arcmin, eng_s.lens_meta["z_means"], cfg, 8.0, 6.0, 100.0)
        ms_eft = build_scale_cut_mask(eng_s.theta_arcmin, eng_s.lens_meta["z_means"], cfg, "eft_1loop")
        dv_s, _ = reblind_dv_atomic(dv5_init, eng_5b_init, masks_5b_init_eft, eng_s, ms_eft)
        rs = _fit_converged(eng_s, dv_s, ms_86, cov_s, r5["center"], max_gn=1)
        fom_s = float(1.0 / np.sqrt(max(float(np.linalg.det(rs["P_cov"][:2, :2])), 1e-18)))
        nz_sensitivity[stag] = {
            "z_mean_l5": round(float(eng_s.lens_meta["z_means"][4]), 5),
            "rchi2": round(float(rs["chi2_map"] / max(rs["dof_eff"], 1.0)), 3),
            "pte": round(float(rs["pte_analytic"]), 4),
            "sigma_S8": round(float(rs["std"][1]), 4),
            "sigma_Om": round(float(rs["std"][0]), 4),
            "fom_S8_Om": round(fom_s, 1),
            "dS8_over_prod_sigma": round(float((rs["mean"][1] - s8_5) / sig_s8_5), 3),
            "dOm_over_prod_sigma": round(float((rs["mean"][0] - om5) / sig_om5), 3),
            "rhat_max": round(float(rs["rhat_max"]), 4),
        }
        log(f"  [Sensitivity {stag:20s}] rchi2={nz_sensitivity[stag]['rchi2']:.3f} dS8={nz_sensitivity[stag]['dS8_over_prod_sigma']:+.2f}s dOm={nz_sensitivity[stag]['dOm_over_prod_sigma']:+.2f}s FoM={fom_s:.0f}", t0)

    # 6. Closure verdict & conditional export of frozen re-blinded bundle for River 4
    max_loo_5_s8 = max(abs(v["dS8_sigma_diff"]) for v in loo5.values())
    max_loo_5_om = max(abs(v["dOm_sigma_diff"]) for v in loo5.values())
    max_loo_5 = max(max_loo_5_s8, max_loo_5_om)
    drop_l5_s8 = loo5["drop_L5_unwise"]["dS8_sigma_diff"]
    drop_l5_om = loo5["drop_L5_unwise"]["dOm_sigma_diff"]
    passes_closure = bool(max_loo_5 < 2.8 and abs(drop_l5_s8) < 2.5 and abs(drop_l5_om) < 2.5 and l5_only_chi2["w_l5_rchi2"] < 2.5)

    exported_bundle = None
    if passes_closure:
        prod_stem = "unions_3x2pt_frostz_prod_4bin_plus_l5_unwise_blinded"
        np.savez_compressed(
            DATA_DIR / f"{prod_stem}.npz",
            xi_p=dv5_prod["xi_p"],
            xi_m=dv5_prod["xi_m"],
            gt=dv5_prod["gt"],
            w=dv5_prod["w"],
            theta_arcmin=theta_meas,
            z_l=eng_5b_prod.z_l,
            nz_l=eng_5b_prod.nz_l,
            cov_total=cov5,
            alpha_mag=np.asarray(alpha_5b, dtype=np.float64),
            dz_sigma=np.asarray(dz_sig_5b_deep, dtype=np.float64),
            n_bar_arcmin2=np.asarray(nbar_5b, dtype=np.float64),
        )
        (DATA_DIR / f"{prod_stem}.stamp.json").write_text(json.dumps(st5_prod, indent=2))
        prod_json = {
            "scheme": "opt_4bin_strat_q70_plus_l5_unwise",
            "n_bins": 5,
            "z_edges_4bin": prod4_meta["z_edges"],
            "z_edges_l5_unwise": [0.80, 1.05],
            "area_eff_deg2": round(area_eff, 3),
            "n_bar_arcmin2": [round(x, 5) for x in nbar_5b],
            "z_means_som_deep": [round(float(x), 5) for x in eng_5b_prod.lens_meta["z_means"]],
            "dz_sigma_total": [round(float(x), 5) for x in dz_sig_5b_deep],
            "alpha_mag_flux": [round(float(x), 5) for x in alpha_5b],
            "b1_fid": [round(float(x), 4) for x in eng_5b_prod.lens_meta["b1_fid"]],
            "blind_id": st5_prod["BLIND_ID"],
            "blind_sha256": st5_prod["BLIND_SHA256"],
            "blind_mode": st5_prod["BLIND_MODE"],
            "data_npz": str(DATA_DIR / f"{prod_stem}.npz"),
        }
        (DATA_DIR / f"{prod_stem}.json").write_text(json.dumps(prod_json, indent=2))
        exported_bundle = str(DATA_DIR / f"{prod_stem}.npz")
        log(f"PASSED CLOSURE! Exported frozen re-blinded bundle for River 4: {exported_bundle}", t0)
    else:
        log(f"Did NOT pass strict closure threshold (max|LOO|={max_loo_5:.2f}s, drop_L5={drop_l5_s8:+.2f}/{drop_l5_om:+.2f}s); bundle not promoted.", t0)

    out = {
        "blind_id": st5_prod["BLIND_ID"],
        "blind_sha256": st5_prod["BLIND_SHA256"],
        "blind_mode": st5_prod["BLIND_MODE"],
        "area_eff_deg2": round(area_eff, 3),
        "mock_reblind_check": mock_reblind,
        "desi_l5_unwise_refit": desi_l5_refit,
        "four_bin_baseline": {
            "scheme": "opt_4bin_strat_q70",
            "n_bins": 4,
            "rchi2": round(float(r4["chi2_map"] / max(r4["dof_eff"], 1.0)), 3),
            "chi2_map": round(float(r4["chi2_map"]), 2),
            "dof_eff": round(float(r4["dof_eff"]), 2),
            "pte": round(float(r4["pte_analytic"]), 4),
            "sigma_S8": round(sig_s8_4, 4),
            "sigma_Om": round(sig_om4, 4),
            "fom_S8_Om": round(fom4, 1),
            "b1_fit": [round(float(r4["center"][f"b1_{k}"]), 3) for k in range(4)],
            "dz_l_fit": [round(float(r4["center"][f"dz_l_{k}"]), 5) for k in range(4)],
            "rhat_max": round(float(r4["rhat_max"]), 4),
            **probes4,
        },
        "five_bin_with_l5_unwise": {
            "scheme": "opt_4bin_strat_q70_plus_l5_unwise",
            "n_bins": 5,
            "z_means": [round(float(x), 5) for x in eng_5b_prod.lens_meta["z_means"]],
            "n_bar_arcmin2": [round(x, 5) for x in nbar_5b],
            "alpha_mag_flux": [round(x, 5) for x in alpha_5b],
            "alpha_l5_err": round(alpha_l5_err, 4),
            "dz_sigma_total": [round(x, 5) for x in dz_sig_5b_deep],
            "rchi2": round(float(r5["chi2_map"] / max(r5["dof_eff"], 1.0)), 3),
            "chi2_map": round(float(r5["chi2_map"]), 2),
            "dof_eff": round(float(r5["dof_eff"]), 2),
            "pte": round(float(r5["pte_analytic"]), 4),
            "sigma_S8": round(sig_s8_5, 4),
            "sigma_Om": round(sig_om5, 4),
            "fom_S8_Om": round(fom5, 1),
            "sigma_S8_gain_pct": round(100.0 * (1.0 - sig_s8_5 / sig_s8_4), 2),
            "sigma_Om_gain_pct": round(100.0 * (1.0 - sig_om5 / sig_om4), 2),
            "fom_gain_pct": round(100.0 * (fom5 / fom4 - 1.0), 2),
            "dS8_vs_4bin": round(s8_5 - s8_4, 5),
            "dOm_vs_4bin": round(om5 - om4, 5),
            "dS8_over_4bin_sigma": round((s8_5 - s8_4) / max(sig_s8_4, 1e-6), 3),
            "dOm_over_4bin_sigma": round((om5 - om4) / max(sig_om4, 1e-6), 3),
            "b1_fit": [round(float(r5["center"][f"b1_{k}"]), 3) for k in range(5)],
            "dz_l_fit": [round(float(r5["center"][f"dz_l_{k}"]), 5) for k in range(5)],
            "rhat_max": round(float(r5["rhat_max"]), 4),
            **probes5,
            "l5_only_chi2": l5_only_chi2,
            "loo": loo5,
            "variants_extra": variants_extra,
            "nz_sensitivity": nz_sensitivity,
        },
        "closure_verdict": {
            "passes_closure": passes_closure,
            "max_loo_sigma": round(max_loo_5, 3),
            "drop_l5_unwise_dS8_sigma": drop_l5_s8,
            "drop_l5_unwise_dOm_sigma": drop_l5_om,
            "fom_4bin": round(fom4, 1),
            "fom_5bin_unwise": round(fom5, 1),
            "fom_gain_pct": round(100.0 * (fom5 / fom4 - 1.0), 2),
            "sigma_S8_gain_pct": round(100.0 * (1.0 - sig_s8_5 / sig_s8_4), 2),
            "sigma_Om_gain_pct": round(100.0 * (1.0 - sig_om5 / sig_om4), 2),
            "exported_bundle": exported_bundle,
        },
        "wall_time_s": round(time.time() - t0, 1),
    }
    out_path = DATA_DIR / "wave11_4bin_plus_l5_closure.json"
    out_path.write_text(json.dumps(out, indent=2))
    log(f"Saved {out_path}", t0)


if __name__ == "__main__":
    main()
