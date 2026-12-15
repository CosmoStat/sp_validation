#!/usr/bin/env python3
"""River 2 Wave 5 (Part 3): Strictly Blinded 3x2pt Production Closure Comparing
4-Bin `opt_4bin_strat_q70` vs 5-Bin `opt_4bin_strat_q70 + L5_unwise_bright` (`z in [0.80, 1.05]`).

HARD BLINDING WALL:
- Enforces `require_blind_stamp` on every real-data file before loading.
- Uses machine-precision `reblind_dv_atomic` when updating `L5_unwise_bright` from init
  n(z)/alpha to calibrated 8-band SOM `nz_som_deep` + exact flux-perturbed `alpha_mag`.
- NEVER prints, logs, or writes absolute (Omega_m, S_8, sigma_8) on real data.
- All cosmology shifts are strictly zero-centered relative to 4-bin `opt_4bin_strat_q70`
  or each variant's own fiducial 3x2pt fit.
- Exports a frozen re-blinded 5-bin production bundle
  `unions_3x2pt_frostz_prod_5bin_l5_unwise_bright_blinded.{npz,json,stamp.json}`
  for River 4 if all production gates pass:
    * w_l5_rchi2 < 2.0
    * gt_l5_rchi2 < 2.0
    * max|LOO| < 2.6 sigma
    * all chains rhat_max < 1.01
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
from wave11_4bin_plus_l5_closure import build_engine_from_arrays, run_mock_reblind_check  # noqa: E402
from wave11_5bin_l3_desi_rescue import shift_and_stretch_nz  # noqa: E402


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def main() -> None:
    t0 = time.time()
    cfg = load_analysis_config()
    fid = cfg["fiducial_cosmology"]
    area_cs = float(cfg["survey"]["area_tomo_deg2"])
    rng = np.random.default_rng(20261290)

    # 1. Enforce HARD BLINDING WALL on 4-bin prod and 5-bin L5_unwise_bright init blinded bundles
    st4 = json.loads((DATA_DIR / "unions_3x2pt_frostz_prod_4bin_blinded.stamp.json").read_text())
    st5 = json.loads((DATA_DIR / "unions_3x2pt_frostz_w12_4bin_plus_l5_unwise_bright_init_blinded.stamp.json").read_text())
    require_blind_stamp(st4)
    require_blind_stamp(st5)

    prod4_meta = json.loads((DATA_DIR / "unions_3x2pt_frostz_prod_4bin_blinded.json").read_text())
    d4 = np.load(DATA_DIR / "unions_3x2pt_frostz_prod_4bin_blinded.npz")
    d5 = np.load(DATA_DIR / "unions_3x2pt_frostz_w12_4bin_plus_l5_unwise_bright_init_blinded.npz")

    dv4 = {k: np.asarray(d4[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}
    dv5_init = {k: np.asarray(d5[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}
    theta_meas = np.asarray(d4["theta_arcmin"], dtype=np.float64)
    z_l = np.asarray(d4["z_l"], dtype=np.float64)
    nz_l_4 = np.asarray(d4["nz_l"], dtype=np.float64)
    nbar_4 = list(np.asarray(d4["n_bar_arcmin2"], dtype=np.float64))
    alpha_4 = list(np.asarray(d4["alpha_mag"], dtype=np.float64))
    dz_sig_4 = list(np.asarray(d4["dz_sigma"], dtype=np.float64))
    area_4bin = float(prod4_meta["area_eff_deg2"])

    # 2. Load L5_unwise_bright sweep summary, SOM n(z) + alpha_mag, and DESI DR1 w_ur
    sweep = json.loads((DATA_DIR / "wave12_l5_bright_sweep.json").read_text())
    l5_cal = json.loads((DATA_DIR / "wave12_l5_bright_som_nz_and_alpha.json").read_text())
    l5_wz = json.loads((DATA_DIR / "wave12_l5_bright_desi_wz.json").read_text())

    winner = sweep["winner"]
    winner_name = str(sweep["winner_name"])
    som_l5 = l5_cal["som_nz"]
    alpha_l5 = float(l5_cal["alpha_mag"]["full_dk0p01"]["alpha_mag_flux"])
    alpha_l5_err = float(l5_cal["alpha_mag"]["full_dk0p01"]["alpha_mag_err"])
    nbar_l5 = float(winner["n_bar_arcmin2"])
    area_l5 = float(winner["area_eff_deg2"])

    log(
        f"Running Wave 12 production closure for winner '{winner_name}' "
        f"(N={winner['n_selected']:,}, nbar={nbar_l5:.5f}, area={area_l5:.1f} deg^2, "
        f"alpha_mag={alpha_l5:.3f}+/-{alpha_l5_err:.3f})",
        t0,
    )

    # Refit DESI DR1 LRG+ELG w_ur against L5_unwise_bright nz_som_deep, nz_som_all, nz_raw_deep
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
            f"[DESI L5_bright w_ur vs {kname:11s}] z_tpl={f15['z_mean_template']:.4f} vs z_dir={f15['z_mean_wz_direct']:.4f} | "
            f"dz={f15['dz_wz']:+.4f}+/-{f15['dz_wz_err']:.4f} st={f15['stretch_wz']:.3f}",
            t0,
        )

    # 3. Build engines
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
    log(f"Mock reblind_dv_atomic check: max_diff={mock_reblind['reblind_max_abs_diff']:.2e} (pass={mock_reblind['reblind_exact_pass']})", t0)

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
        area_cs_deg2=area_cs, area_lens_deg2=area_4bin, area_overlap_deg2=area_4bin,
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

    # 5. Fit 5-bin (`opt_4bin_strat_q70 + L5_unwise_bright`, EFT 8/6, theta <= 100') + full LOO + scale cuts
    area_5bin = min(area_4bin, area_l5)
    cov5 = compute_physical_covariance(
        eng_5b_prod, fid["omega_m"], fid["S_8"],
        np.asarray(eng_5b_prod.lens_meta["b1_fid"], dtype=np.float64),
        area_cs_deg2=area_cs, area_lens_deg2=area_5bin, area_overlap_deg2=area_5bin,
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

    # Per-bin w(theta) and gamma_t chi2 for L5_unwise_bright alone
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
        f"[5-bin 4bin+L5_bright] rchi2={r5['chi2_map']/max(r5['dof_eff'],1):.3f} pte={r5['pte_analytic']:.3f} | "
        f"sig(S8)={sig_s8_5:.4f} ({100*(1-sig_s8_5/sig_s8_4):+.1f}%) sig(Om)={sig_om5:.4f} ({100*(1-sig_om5/sig_om4):+.1f}%) "
        f"FoM={fom5:.0f} ({100*(fom5/fom4-1):+.1f}%) | L5 w rchi2={l5_only_chi2['w_l5_rchi2']:.2f} gt rchi2={l5_only_chi2['gt_l5_rchi2']:.2f} | rhat={r5['rhat_max']:.4f}",
        t0,
    )

    # Full LOO: drop_L1..L5_unwise_bright & drop_S1..S4
    pnames5, pmean_d5, psig_d5, lo5, hi5 = build_param_spec(eng_5b_prod, cfg, "fiducial")
    pmean_vec5 = np.array([pmean_d5[p] for p in pnames5], dtype=np.float64)
    prior_iv5 = np.array([1.0 / (psig_d5[p] ** 2) for p in pnames5], dtype=np.float64)
    all_t5 = {k: np.ones_like(v, dtype=bool) for k, v in masks5_86.items()}
    t0_all5, J_all5, _, _, _, _, _ = build_fast_surrogate_and_fisher(
        eng_5b_prod, all_t5, np.eye(cov5.shape[0]), r5["center"], pnames5, psig_d5, use_eft=True
    )

    loo5 = {}
    all_rhats = [float(r4["rhat_max"]), float(r5["rhat_max"])]
    for sname in [f"drop_L{k}" for k in range(1, 6)] + [f"drop_S{i}" for i in range(1, 5)]:
        mk = make_subset_mask(masks5_86, sname, eng_5b_prod.theta_arcmin)
        rk = fast_subset_fit(eng_5b_prod, dv5_prod, mk, cov5, r5["center"], t0_all5, J_all5, pnames5, pmean_vec5, prior_iv5, lo5, hi5, rng)
        if float(rk["rhat_max"]) >= 1.0098:
            rk = run_converged_blinded_fit(eng_5b_prod, dv5_prod, mk, cov5, cfg, rng, variant="fiducial", max_gn=1, n_steps=45000, init_center=r5["center"])
        sd_om = float(np.sqrt(max(abs(float(rk["P_cov"][0, 0] - r5["P_cov"][0, 0])), 1e-8)))
        sd_s8 = float(np.sqrt(max(abs(float(rk["P_cov"][1, 1] - r5["P_cov"][1, 1])), 1e-8)))
        key_out = "drop_L5_unwise_bright" if sname == "drop_L5" else sname
        all_rhats.append(float(rk["rhat_max"]))
        loo5[key_out] = {
            "dS8_sigma_diff": round(float((rk["mean"][1] - s8_5) / sd_s8), 3),
            "dOm_sigma_diff": round(float((rk["mean"][0] - om5) / sd_om), 3),
            "dS8_raw": round(float(rk["mean"][1] - s8_5), 5),
            "dOm_raw": round(float(rk["mean"][0] - om5), 5),
            "rchi2": round(float(rk.get("rchi2", rk["chi2_map"] / max(rk["dof_eff"], 1.0))), 3),
            "rhat_max": round(float(rk["rhat_max"]), 4),
        }
        log(f"  [LOO {key_out:21s}] dS8={loo5[key_out]['dS8_sigma_diff']:+.2f}s, dOm={loo5[key_out]['dOm_sigma_diff']:+.2f}s, rchi2={loo5[key_out]['rchi2']:.3f}, rhat={loo5[key_out]['rhat_max']:.4f}", t0)

    # Scale-cut & probe-split robustness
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
        all_rhats.append(float(rv["rhat_max"]))
        variants_extra[vtag] = {
            "rchi2": round(float(rv.get("rchi2", rv["chi2_map"] / max(rv["dof_eff"], 1.0))), 3),
            "pte": round(float(rv.get("pte_analytic", 0.5)), 4),
            "sigma_S8": round(float(rv["std"][1]), 4),
            "sigma_Om": round(float(rv["std"][0]), 4),
            "dS8_vs_5b_bright": round(v_s8 - s8_5, 5),
            "dOm_vs_5b_bright": round(v_om - om5, 5),
            "dS8_sigma_diff": round((v_s8 - s8_5) / sd_s8, 3),
            "dOm_sigma_diff": round((v_om - om5) / sd_om, 3),
            "rhat_max": round(float(rv["rhat_max"]), 4),
        }
        log(f"  [Variant {vtag:18s}] rchi2={variants_extra[vtag]['rchi2']:.3f} sig(S8)={rv['std'][1]:.4f} sig(Om)={rv['std'][0]:.4f} rhat={rv['rhat_max']:.4f}", t0)

    # Sensitivity checks: nz_som_all & DESI w_ur-anchored L5_unwise_bright
    nz_sensitivity = {}
    for stag, eng_s in [("l5_nz_som_all", eng_5b_som_all), ("l5_desi_wz_anchored", eng_5b_desi)]:
        cov_s = compute_physical_covariance(
            eng_s, fid["omega_m"], fid["S_8"],
            np.asarray(eng_s.lens_meta["b1_fid"], dtype=np.float64),
            area_cs_deg2=area_cs, area_lens_deg2=area_5bin, area_overlap_deg2=area_5bin,
            n_lens_arcmin2_override=nbar_5b, include_ssc=True, include_cng=True,
        )["cov_total"]
        ms_86 = build_custom_scale_mask(eng_s.theta_arcmin, eng_s.lens_meta["z_means"], cfg, 8.0, 6.0, 100.0)
        ms_eft = build_scale_cut_mask(eng_s.theta_arcmin, eng_s.lens_meta["z_means"], cfg, "eft_1loop")
        dv_s, _ = reblind_dv_atomic(dv5_init, eng_5b_init, masks_5b_init_eft, eng_s, ms_eft)
        rs = _fit_converged(eng_s, dv_s, ms_86, cov_s, r5["center"], max_gn=1)
        fom_s = float(1.0 / np.sqrt(max(float(np.linalg.det(rs["P_cov"][:2, :2])), 1e-18)))
        all_rhats.append(float(rs["rhat_max"]))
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

    # 6. Strict production gate evaluation & conditional export of frozen re-blinded 5-bin bundle
    max_loo_5_s8 = max(abs(v["dS8_sigma_diff"]) for v in loo5.values())
    max_loo_5_om = max(abs(v["dOm_sigma_diff"]) for v in loo5.values())
    max_loo_5 = max(max_loo_5_s8, max_loo_5_om)
    drop_l5_s8 = loo5["drop_L5_unwise_bright"]["dS8_sigma_diff"]
    drop_l5_om = loo5["drop_L5_unwise_bright"]["dOm_sigma_diff"]
    max_rhat_all = float(max(all_rhats))

    gates = {
        "w_l5_rchi2_lt_2p0": bool(l5_only_chi2["w_l5_rchi2"] < 2.0),
        "gt_l5_rchi2_lt_2p0": bool(l5_only_chi2["gt_l5_rchi2"] < 2.0),
        "opt_depth_dw_lt_0p005": bool(winner["passes_opt_dw"]),
        "wise_w1_dw_lt_0p005": bool(winner["passes_wise_dw"]),
        "gx_null_pass": bool(winner["passes_gx_null"]),
        "max_loo_lt_2p6": bool(max_loo_5 < 2.6),
        "all_chains_rhat_lt_1p01": bool(max_rhat_all < 1.01),
    }
    passes_production = bool(all(gates.values()))

    exported_bundle = None
    if passes_production:
        prod_stem = "unions_3x2pt_frostz_prod_5bin_l5_unwise_bright_blinded"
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
            "scheme": f"opt_4bin_strat_q70_plus_{winner_name}",
            "winner_name": winner_name,
            "l5_selection": {
                "z_edges": [0.80, 1.05],
                "mref_max": winner["mref_max"],
                "w1_snr_min": winner["w1_snr_min"],
                "keep_frac": winner["keep_frac"],
                "opt_depth_q_min": winner["opt_depth_q_min"],
                "n_selected": winner["n_selected"],
            },
            "n_bins": 5,
            "z_edges_4bin": prod4_meta["z_edges"],
            "z_edges_l5_unwise": [0.80, 1.05],
            "area_eff_deg2": round(area_5bin, 3),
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
        log(f"PASSED ALL PRODUCTION GATES! Exported frozen re-blinded 5-bin bundle for River 4: {exported_bundle}", t0)
    else:
        failed = [k for k, v in gates.items() if not v]
        log(f"Did NOT pass all production gates (failed={failed}); bundle not promoted.", t0)

    out = {
        "blind_id": st5_prod["BLIND_ID"],
        "blind_sha256": st5_prod["BLIND_SHA256"],
        "blind_mode": st5_prod["BLIND_MODE"],
        "winner_name": winner_name,
        "area_eff_4bin_deg2": round(area_4bin, 3),
        "area_eff_5bin_deg2": round(area_5bin, 3),
        "mock_reblind_check": mock_reblind,
        "desi_l5_bright_refit": desi_l5_refit,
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
        "five_bin_with_l5_bright": {
            "scheme": f"opt_4bin_strat_q70_plus_{winner_name}",
            "n_bins": 5,
            "z_means": [round(float(x), 5) for x in eng_5b_prod.lens_meta["z_means"]],
            "n_bar_arcmin2": [round(x, 5) for x in nbar_5b],
            "alpha_mag_flux": [round(float(x), 5) for x in alpha_5b],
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
            "passes_production": passes_production,
            "gates": gates,
            "max_loo_sigma": round(max_loo_5, 3),
            "max_rhat_all_chains": round(max_rhat_all, 4),
            "n_chains_total": int(len(all_rhats)),
            "drop_l5_bright_dS8_sigma": drop_l5_s8,
            "drop_l5_bright_dOm_sigma": drop_l5_om,
            "fom_4bin": round(fom4, 1),
            "fom_5bin_bright": round(fom5, 1),
            "fom_gain_pct": round(100.0 * (fom5 / fom4 - 1.0), 2),
            "sigma_S8_gain_pct": round(100.0 * (1.0 - sig_s8_5 / sig_s8_4), 2),
            "sigma_Om_gain_pct": round(100.0 * (1.0 - sig_om5 / sig_om4), 2),
            "exported_bundle": exported_bundle,
        },
        "wall_time_s": round(time.time() - t0, 1),
    }
    out_path = DATA_DIR / "wave12_4bin_plus_l5_bright_closure.json"
    out_path.write_text(json.dumps(out, indent=2))
    log(f"Saved {out_path}", t0)


if __name__ == "__main__":
    main()
