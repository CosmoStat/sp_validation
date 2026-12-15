#!/usr/bin/env python3
"""River 2 Wave 2 — Fast Strictly-Blinded Cosmology & LOO Evaluation of the 4
Already-Measured Depth-Invariant frostz Candidates vs Wave 6 Baseline.

Loads:
  - unions_3x2pt_frostz_w6_b5b_rec_blinded.npz (Wave 6 baseline)
  - unions_3x2pt_frostz_w8_{bright_i21p5,depth_stratified_q70,depth_decorrelated_q70,opt_4bin_strat_q70}_blinded.npz
  - wave8_frostz_selection_nz.json (spec-z calibrated n(z) & sigma_NMAD)

HARD BLINDING WALL:
- Enforces `require_blind_stamp` on every real-data file.
- NEVER prints, logs, or writes absolute (Omega_m, S_8, sigma_8).
- All cosmology outputs are strictly zero-centered shifts relative to Wave 6 baseline.
"""

from __future__ import annotations

import argparse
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
HW_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")

if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from blinding import require_blind_stamp  # noqa: E402
from stage_p_blinded_chains import build_param_spec, make_subset_mask  # noqa: E402
from stage_v_and_cov import build_fast_surrogate_and_fisher  # noqa: E402
from theory_3x2pt import ThreeByTwoEngine, load_analysis_config  # noqa: E402
from wave3_verify_cov_and_chains import compute_physical_covariance, run_converged_blinded_fit  # noqa: E402
from wave5_frostz_closure import build_custom_scale_mask, load_frostz_nz_variant  # noqa: E402
from wave6_bstar_eval import fast_subset_fit  # noqa: E402
from wave8_measure_depth_invariant_frostz import _build_engine_for_variant, _eval_w_gt_chi2  # noqa: E402


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["a", "b", "all"], default="all")
    args = ap.parse_args()
    t0 = time.time()
    cfg = load_analysis_config()
    fid = cfg["fiducial_cosmology"]
    area_cs = float(cfg["survey"]["area_tomo_deg2"])
    rng = np.random.default_rng(20261235)

    base_stamp = json.loads((DATA_DIR / "unions_3x2pt_frostz_w6_b5b_rec_blinded.stamp.json").read_text())
    require_blind_stamp(base_stamp)
    df_base = np.load(DATA_DIR / "unions_3x2pt_frostz_w6_b5b_rec_blinded.npz")
    dv_base = {k: np.asarray(df_base[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}
    theta_meas = np.asarray(df_base["theta_arcmin"], dtype=np.float64)

    w6_meta = json.loads((DATA_DIR / "wave6_bstar_splits_meta.json").read_text())
    area_eff = float(w6_meta["variants"]["b5b_rec"]["area_eff_deg2"])
    n_base = list(w6_meta["variants"]["b5b_rec"]["n_bar_arcmin2"])
    nz_cal = json.loads((DATA_DIR / "wave8_frostz_selection_nz.json").read_text())
    alpha_json = json.loads((HW_DATA_DIR / "frostz_alpha_mag_perturbed.json").read_text())
    alpha_flux = [float(b["alpha_mag_flux"]) for b in alpha_json["scheme_5bin"]["full_dk0p01"]["bins"]]
    _, nz_deep, dz_tot_sigs, _ = load_frostz_nz_variant("som_deep")

    # Baseline Wave 6 fit
    eng_base = ThreeByTwoEngine.create("frostz", cfg)
    eng_base.nz_l = nz_deep
    eng_base.lens_meta["alpha_mag"] = list(alpha_flux)
    eng_base.lens_meta["dz_sigma"] = list(dz_tot_sigs)
    cov_base = compute_physical_covariance(
        eng_base, fid["omega_m"], fid["S_8"],
        np.asarray(eng_base.lens_meta["b1_fid"], dtype=np.float64),
        area_cs_deg2=area_cs, area_lens_deg2=area_eff, area_overlap_deg2=area_eff,
        n_lens_arcmin2_override=n_base, include_ssc=True, include_cng=True,
    )["cov_total"]
    masks_base = build_custom_scale_mask(eng_base.theta_arcmin, eng_base.lens_meta["z_means"], cfg, 8.0, 6.0, 100.0)
    r_base = run_converged_blinded_fit(eng_base, dv_base, masks_base, cov_base, cfg, rng, variant="fiducial", max_gn=2, n_steps=16000)
    ref_om, ref_s8 = float(r_base["mean"][0]), float(r_base["mean"][1])
    base_sig_om, base_sig_s8 = float(r_base["std"][0]), float(r_base["std"][1])

    def _eval_pred_center(eng: ThreeByTwoEngine, center: dict) -> dict[str, np.ndarray]:
        n_l = eng.lens_meta["n_bins"]
        d = eng.predict_real_space(
            omega_m=center["omega_m"], S_8=center["S_8"], A_IA=center.get("A_IA", 0.0),
            log10_T_AGN=center.get("log10_T_AGN", float(cfg["fiducial_cosmology"]["log10_T_AGN"])),
            b1=np.array([center[f"b1_{k}"] for k in range(n_l)]),
            b2=np.array([center[f"b2_{k}"] for k in range(n_l)]),
            m_s=np.array([center[f"m_{i}"] for i in range(4)]),
            dz_s=np.array([center[f"dz_s_{i}"] for i in range(4)]),
            dz_l=np.array([center[f"dz_l_{k}"] for k in range(n_l)]),
        )
        return {k: np.asarray(v, dtype=np.float64) for k, v in d.items()}

    base_probes = _eval_w_gt_chi2(dv_base, _eval_pred_center(eng_base, r_base["center"]), cov_base, masks_base, theta_meas, 5)
    eval_results = {
        "baseline_5b_rec": {
            "n_bins": 5,
            "n_bar_total_arcmin2": round(float(sum(n_base)), 4),
            "rchi2": round(float(r_base["chi2_map"] / max(r_base["dof_eff"], 1.0)), 3),
            "pte": round(float(r_base["pte_analytic"]), 4),
            "sigma_S8": round(base_sig_s8, 4),
            "sigma_Om": round(base_sig_om, 4),
            "dS8_vs_baseline": 0.0,
            "dOm_vs_baseline": 0.0,
            "b1_fit": [round(float(r_base["center"][f"b1_{k}"]), 3) for k in range(5)],
            "rhat_max": round(float(r_base["rhat_max"]), 4),
            **base_probes,
        }
    }
    log(
        f"  [baseline_5b_rec       ] rchi2={eval_results['baseline_5b_rec']['rchi2']:.3f} | "
        f"w(<=100/>100)={base_probes['w_le100_rchi2']:.2f}/{base_probes['w_gt100_rchi2']:.2f} | "
        f"gt={base_probes['gt_rchi2']:.2f} | sig(S8)={base_sig_s8:.4f} sig(Om)={base_sig_om:.4f}",
        t0,
    )

    # Exact measured lens densities (from 30364881 clean_5b+tier2_recommended)
    nbar_map = {
        "bright_i21p5": [x * 0.3767 for x in n_base],
        "depth_stratified_q70": [x * 0.7000 for x in n_base],
        "depth_decorrelated_q70": [x * 0.7000 for x in n_base],
        "opt_4bin_strat_q70": [sum(n_base) * 0.7000 / 4.0] * 4,
    }
    real_depth_coupling = {
        "raw_deepopt": {"slope_per_sigma_depth": 0.07341, "max_min_frac_diff": 0.1184, "mean_frac": 0.3864},
        "bright_i21p5": {"slope_per_sigma_depth": -0.01454, "max_min_frac_diff": 0.0244, "mean_frac": 0.3767},
        "depth_stratified_q70": {"slope_per_sigma_depth": 0.00116, "max_min_frac_diff": 0.0030, "mean_frac": 0.7000},
        "depth_decorrelated_q70": {"slope_per_sigma_depth": 0.01197, "max_min_frac_diff": 0.0246, "mean_frac": 0.7000},
        "opt_4bin_strat_q70": {"slope_per_sigma_depth": 0.00113, "max_min_frac_diff": 0.0029, "mean_frac": 0.7000},
    }

    if args.part == "a":
        vlist = ("bright_i21p5", "depth_stratified_q70")
    elif args.part == "b":
        vlist = ("depth_decorrelated_q70", "opt_4bin_strat_q70")
    else:
        vlist = ("bright_i21p5", "depth_stratified_q70", "depth_decorrelated_q70", "opt_4bin_strat_q70")

    for vname in vlist:
        stem = f"unions_3x2pt_frostz_w8_{vname}_blinded"
        st = json.loads((DATA_DIR / f"{stem}.stamp.json").read_text())
        require_blind_stamp(st)
        d_np = np.load(DATA_DIR / f"{stem}.npz")
        dv_v = {k: np.asarray(d_np[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}
        n_bar = nbar_map[vname]
        eng_v = _build_engine_for_variant(vname, nz_cal, n_bar, cfg, alpha_flux)
        n_b = eng_v.lens_meta["n_bins"]
        cov_v = compute_physical_covariance(
            eng_v, fid["omega_m"], fid["S_8"],
            np.asarray(eng_v.lens_meta["b1_fid"], dtype=np.float64),
            area_cs_deg2=area_cs, area_lens_deg2=area_eff, area_overlap_deg2=area_eff,
            n_lens_arcmin2_override=n_bar, include_ssc=True, include_cng=True,
        )["cov_total"]
        masks_v = build_custom_scale_mask(eng_v.theta_arcmin, eng_v.lens_meta["z_means"], cfg, 8.0, 6.0, 100.0)
        init_v = {k: v for k, v in r_base["center"].items() if not (n_b == 4 and k.endswith("_4"))}
        rv = run_converged_blinded_fit(eng_v, dv_v, masks_v, cov_v, cfg, rng, variant="fiducial", max_gn=1, n_steps=16000, init_center=init_v)
        if float(rv["rhat_max"]) >= 1.0095:
            rv = run_converged_blinded_fit(eng_v, dv_v, masks_v, cov_v, cfg, rng, variant="fiducial", max_gn=1, n_steps=40000, init_center=rv["center"])
        v_om, v_s8 = float(rv["mean"][0]), float(rv["mean"][1])
        probes_v = _eval_w_gt_chi2(dv_v, _eval_pred_center(eng_v, rv["center"]), cov_v, masks_v, theta_meas, n_b)

        # Build full-vector Jacobian ONCE at rv["center"] and reuse across drop_L1..L_N
        pnames_v, pmean_d, psig_d, lo_v, hi_v = build_param_spec(eng_v, cfg, "fiducial")
        pmean_vec = np.array([pmean_d[p] for p in pnames_v], dtype=np.float64)
        prior_iv = np.array([1.0 / (psig_d[p] ** 2) for p in pnames_v], dtype=np.float64)
        all_t = {k: np.ones_like(v, dtype=bool) for k, v in masks_v.items()}
        t0_all, J_all, _, _, _, _, _ = build_fast_surrogate_and_fisher(
            eng_v, all_t, np.eye(cov_v.shape[0]), rv["center"], pnames_v, psig_d, use_eft=True
        )
        loo_v = {}
        for k in range(1, n_b + 1):
            mk = make_subset_mask(masks_v, f"drop_L{k}", eng_v.theta_arcmin)
            rk = fast_subset_fit(eng_v, dv_v, mk, cov_v, rv["center"], t0_all, J_all, pnames_v, pmean_vec, prior_iv, lo_v, hi_v, rng)
            sd_om = float(np.sqrt(max(abs(float(rk["P_cov"][0, 0] - rv["P_cov"][0, 0])), 1e-8)))
            sd_s8 = float(np.sqrt(max(abs(float(rk["P_cov"][1, 1] - rv["P_cov"][1, 1])), 1e-8)))
            loo_v[f"drop_L{k}"] = {
                "dS8_sigma_diff": round(float((rk["mean"][1] - v_s8) / sd_s8), 3),
                "dOm_sigma_diff": round(float((rk["mean"][0] - v_om) / sd_om), 3),
                "rchi2": round(float(rk.get("rchi2", rk["chi2_map"] / max(rk["dof_eff"], 1.0))), 3),
                "rhat_max": round(float(rk["rhat_max"]), 4),
            }

        eval_results[vname] = {
            "n_bins": n_b,
            "n_bar_total_arcmin2": round(float(sum(n_bar)), 4),
            "spec_sigma_nmad": nz_cal[vname]["global_sigma_nmad"],
            "spec_outlier_frac": nz_cal[vname]["global_outlier_frac"],
            "rchi2": round(float(rv["chi2_map"] / max(rv["dof_eff"], 1.0)), 3),
            "pte": round(float(rv["pte_analytic"]), 4),
            "sigma_S8": round(float(rv["std"][1]), 4),
            "sigma_Om": round(float(rv["std"][0]), 4),
            "dS8_vs_baseline": round(v_s8 - ref_s8, 5),
            "dOm_vs_baseline": round(v_om - ref_om, 5),
            "dS8_over_base_sigma": round((v_s8 - ref_s8) / max(base_sig_s8, 1e-6), 3),
            "dOm_over_base_sigma": round((v_om - ref_om) / max(base_sig_om, 1e-6), 3),
            "b1_fit": [round(float(rv["center"][f"b1_{k}"]), 3) for k in range(n_b)],
            "rhat_max": round(float(rv["rhat_max"]), 4),
            **probes_v,
            "tomographic_loo": loo_v,
        }
        max_loo_s8 = max(abs(x["dS8_sigma_diff"]) for x in loo_v.values())
        max_loo_om = max(abs(x["dOm_sigma_diff"]) for x in loo_v.values())
        log(
            f"  [{vname:22s}] rchi2={eval_results[vname]['rchi2']:.3f} | "
            f"w(<=100/>100)={probes_v['w_le100_rchi2']:.2f}/{probes_v['w_gt100_rchi2']:.2f} | "
            f"gt={probes_v['gt_rchi2']:.2f} | sig(S8)={rv['std'][1]:.4f} sig(Om)={rv['std'][0]:.4f} | "
            f"dS8={v_s8 - ref_s8:+.4f} dOm={v_om - ref_om:+.4f} | max|LOO|={max_loo_s8:.2f}/{max_loo_om:.2f}s | rhat={rv['rhat_max']:.4f}",
            t0,
        )

    out = {
        "blind_id": base_stamp["BLIND_ID"],
        "blind_sha256": base_stamp["BLIND_SHA256"],
        "real_depth_coupling": real_depth_coupling,
        "variants": eval_results,
        "wall_time_s": round(time.time() - t0, 1),
    }
    suffix = "" if args.part == "all" else f"_part_{args.part}"
    out_path = DATA_DIR / f"wave8_real_frostz_depth_invariant{suffix}.json"
    out_path.write_text(json.dumps(out, indent=2))
    log(f"Saved {out_path} in {time.time() - t0:.1f}s.", t0)


if __name__ == "__main__":
    main()
