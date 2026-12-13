"""Run the full UNIONS 3x2pt + Cluster (N + WL + w_cg + w_cc) Fisher forecast & validation suite.

Saves all structured results to results/cluster_3x2pt_forecast_results.json and prints
summary tables to stdout.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np

from .config import default_cluster_surveys, load_lens_bins, load_unions_source_bins
from .fisher_and_validation import (
    compute_jacobian,
    evaluate_fisher,
    run_validation_gates,
)
from .model_3x2pt_and_clusters import JointCluster3x2ptModel


def run_suite(out_dir: Path | None = None) -> dict:
    t_start = time.time()
    if out_dir is None:
        out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    source_bins, dz_cov = load_unions_source_bins()
    surveys = default_cluster_surveys()

    # =========================================================================
    # 1. Primary Baseline: LSx + frostz DeepOpt (6-bin) x AMICO (lambda >= 20)
    # =========================================================================
    print("=== [1/4] Building primary model: UNIONS v2 + LSx/frostz 6-bin + AMICO (lambda>=20) ===")
    lens_6 = load_lens_bins("lsx_frostz_6bin")
    model = JointCluster3x2ptModel(source_bins, lens_6, surveys["amico_unions"], dz_cov, include_wcc=True)
    fid = model.default_params()
    all_params = list(fid.keys())

    dv0, det0 = model.compute_data_vector(fid, return_details=True)
    cov0 = model.compute_covariance(fid)
    t_jac0 = time.time()
    J0 = compute_jacobian(model, fid, all_params, step_scale=1.0)
    print(f"    Jacobian ({len(all_params)} params, {model.n_data} data points) computed in {time.time() - t_jac0:.1f}s")

    # Probe S/N summary
    probe_snr = {}
    for name, blk in model.blocks.items():
        sl = slice(blk.start, blk.stop)
        d = dv0[sl]
        c = cov0[sl, sl]
        probe_snr[name] = {
            "n_points": int(blk.stop - blk.start),
            "snr": float(np.sqrt(d @ np.linalg.solve(c, d))),
        }

    cl_q = det0["cluster_quantities"]
    survey_stats = {
        "total_clusters": float(cl_q["N"].sum()),
        "N_matrix": cl_q["N"].tolist(),
        "b_halo_matrix": cl_q["b_halo"].tolist(),
        "log10_M_mean_matrix": np.log10(cl_q["M_mean"]).tolist(),
        "probe_snr": probe_snr,
    }

    # --- Probe ladder across 3 selection-bias regimes ---
    probe_sets = {
        "3x2pt": ["gg", "g_gamma", "gamma_gamma"],
        "N+WL": ["N", "wl"],
        "N+WL+wcg": ["N", "wl", "wcg"],
        "3x2pt+N+WL": ["gg", "g_gamma", "gamma_gamma", "N", "wl"],
        "3x2pt+N+WL+wcg": ["gg", "g_gamma", "gamma_gamma", "N", "wl", "wcg"],
        "3x2pt+N+WL+wcc": ["gg", "g_gamma", "gamma_gamma", "N", "wl", "wcc"],
        "3x2pt+N+WL+wcg+wcc": ["gg", "g_gamma", "gamma_gamma", "N", "wl", "wcg", "wcc"],
    }

    selection_regimes = {
        "ideal_fixed_bsel": ({"w0", "b_sel0", "alpha_sel", "beta_sel"}, {}),
        "prior_bsel_0.05": ({"w0", "alpha_sel", "beta_sel"}, {"b_sel0": 0.05}),
        "free_bsel0": ({"w0", "alpha_sel", "beta_sel"}, {"b_sel0": None}),
        "free_bsel0_alpha_sel": ({"w0", "beta_sel"}, {"b_sel0": None, "alpha_sel": None}),
        "free_bsel0_alpha_beta_sel": ({"w0"}, {"b_sel0": None, "alpha_sel": None, "beta_sel": None}),
    }

    ladder_results: dict[str, dict] = {}
    for reg_name, (fix_s, pr_ov) in selection_regimes.items():
        ladder_results[reg_name] = {}
        for pname, plist in probe_sets.items():
            res = evaluate_fisher(model, J0, cov0, all_params, plist, f"{reg_name}:{pname}", fix_s, pr_ov)
            ladder_results[reg_name][pname] = res.to_dict()

    # Cross-covariance ablation (exact vs block-diagonal)
    res_blockdiag = evaluate_fisher(
        model,
        J0,
        cov0,
        all_params,
        probe_sets["3x2pt+N+WL+wcg"],
        "blockdiag_no_crosscov",
        fixed_params={"w0", "alpha_sel", "beta_sel"},
        prior_overrides={"b_sel0": 0.05},
        use_cross_cov=False,
    )

    # --- Self-calibration sweep: free A_WL vs 3% A_WL prior, and b_sel0 prior sweep ---
    self_cal_grid: dict[str, dict] = {}
    for bsel_label, bsel_sig in [
        ("fixed_0", 0.0),
        ("prior_0.02", 0.02),
        ("prior_0.05", 0.05),
        ("prior_0.10", 0.10),
        ("prior_0.20", 0.20),
        ("free", None),
    ]:
        fix_s = {"w0", "alpha_sel", "beta_sel"} if bsel_sig != 0.0 else {"w0", "b_sel0", "alpha_sel", "beta_sel"}
        pr_ov = {} if bsel_sig == 0.0 else {"b_sel0": bsel_sig}
        r = evaluate_fisher(
            model, J0, cov0, all_params, probe_sets["3x2pt+N+WL+wcg"], f"bsel_{bsel_label}", fix_s, pr_ov
        )
        self_cal_grid[bsel_label] = r.to_dict()

    # Free A_WL test (testing WL mass-calibration self-calibration by counts + w_cg + 3x2pt!)
    awl_self_cal: dict[str, dict] = {}
    for awl_label, awl_sig in [("A_WL_prior_0.03", 0.03), ("A_WL_prior_0.10", 0.10), ("A_WL_free", None)]:
        awl_self_cal[awl_label] = {}
        for pname in ["N+WL", "3x2pt+N+WL", "3x2pt+N+WL+wcg"]:
            r = evaluate_fisher(
                model,
                J0,
                cov0,
                all_params,
                probe_sets[pname],
                f"{awl_label}:{pname}",
                fixed_params={"w0", "alpha_sel", "beta_sel"},
                prior_overrides={"b_sel0": 0.05, "A_WL": awl_sig},
            )
            awl_self_cal[awl_label][pname] = r.to_dict()

    # --- wCDM (w0) extension ---
    wcdm_results: dict[str, dict] = {}
    for pname in ["3x2pt", "N+WL", "3x2pt+N+WL", "3x2pt+N+WL+wcg"]:
        r = evaluate_fisher(
            model,
            J0,
            cov0,
            all_params,
            probe_sets[pname],
            f"wCDM:{pname}",
            fixed_params={"alpha_sel", "beta_sel"},
            prior_overrides={"b_sel0": 0.05, "w0": None},
        )
        wcdm_results[pname] = r.to_dict()

    # =========================================================================
    # 2. Validation Gates (Modeller Gate — genuine nonlinear MAP/LRT)
    # =========================================================================
    print("=== [2/4] Running Modeller validation gates (theory-as-data, 100% SSC, PSD, FD, nonlinear MAP/LRT, nonlinear projection bias) ===")
    validation = run_validation_gates(model, fid, J0, cov0, all_params, n_nl_mocks=10)

    # =========================================================================
    # 3. Survey / Sample Architecture Comparisons
    # =========================================================================
    print("=== [3/4] Running survey comparisons (LSx-only 5-bin, AMICO lambda>=10, redMaPPer z<=0.65) ===")
    comparisons: dict[str, dict] = {}

    variant_specs = [
        ("lsx5_amico20", "lsx_5bin", "amico_unions"),
        ("lsx_frostz6_amico10", "lsx_frostz_6bin", "amico_lowlam"),
        ("lsx_frostz6_redmapper20", "lsx_frostz_6bin", "redmapper_unions"),
    ]
    for vname, lens_cfg, cl_cfg in variant_specs:
        t_v = time.time()
        lb_v = load_lens_bins(lens_cfg)
        m_v = JointCluster3x2ptModel(source_bins, lb_v, surveys[cl_cfg], dz_cov, include_wcc=False)
        fid_v = m_v.default_params()
        pnames_v = list(fid_v.keys())
        dv_v, det_v = m_v.compute_data_vector(fid_v, return_details=True)
        cov_v = m_v.compute_covariance(fid_v)
        J_v = compute_jacobian(m_v, fid_v, pnames_v, step_scale=1.0)
        comparisons[vname] = {
            "total_clusters": float(det_v["cluster_quantities"]["N"].sum()),
            "results": {},
        }
        for pname in ["3x2pt", "N+WL", "3x2pt+N+WL", "3x2pt+N+WL+wcg"]:
            r_v = evaluate_fisher(
                m_v,
                J_v,
                cov_v,
                pnames_v,
                probe_sets[pname],
                f"{vname}:{pname}",
                fixed_params={"w0", "alpha_sel", "beta_sel"},
                prior_overrides={"b_sel0": 0.05},
            )
            comparisons[vname]["results"][pname] = r_v.to_dict()
        # Also evaluate free b_sel0 for 3x2pt+N+WL+wcg
        r_v_free = evaluate_fisher(
            m_v,
            J_v,
            cov_v,
            pnames_v,
            probe_sets["3x2pt+N+WL+wcg"],
            f"{vname}:free_bsel0",
            fixed_params={"w0", "alpha_sel", "beta_sel"},
            prior_overrides={"b_sel0": None},
        )
        comparisons[vname]["results"]["3x2pt+N+WL+wcg (free b_sel0)"] = r_v_free.to_dict()
        print(f"    Variant {vname} ({comparisons[vname]['total_clusters']:.0f} clusters) done in {time.time() - t_v:.1f}s")

    # =========================================================================
    # 4. Save & Print Summary
    # =========================================================================
    payload = {
        "survey_stats": survey_stats,
        "ladder_results": ladder_results,
        "blockdiag_no_crosscov": res_blockdiag.to_dict(),
        "self_cal_bsel_grid": self_cal_grid,
        "awl_self_cal": awl_self_cal,
        "wcdm_results": wcdm_results,
        "validation": validation,
        "comparisons": comparisons,
        "runtime_sec": float(time.time() - t_start),
    }

    out_path = out_dir / "cluster_3x2pt_forecast_results.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\n=== [4/4] Saved results to {out_path} (total runtime {payload['runtime_sec']:.1f}s) ===\n")

    _print_summary_tables(payload)
    return payload


def _print_summary_tables(payload: dict) -> None:
    print("PRIMARY LADDER (LSx+frostz 6-bin + AMICO lambda>=20, prior sigma(b_sel0)=0.05):")
    print(f"{'Probe':22s} {'sig(Om)':>9s} {'sig(S8)':>9s} {'FoM':>8s} {'sig(lnL0)':>10s} {'sig(aM)':>9s} {'sig(s_int)':>10s} {'sig(bsel)':>10s}")
    for pname, r in payload["ladder_results"]["prior_bsel_0.05"].items():
        s = r["sigmas"]
        print(
            f"{pname:22s} {s['omega_m']:9.5f} {s['S_8']:9.5f} {r['fom_om_s8']:8.0f} "
            f"{s.get('ln_lambda0', float('nan')):10.4f} {s.get('alpha_M', float('nan')):9.4f} "
            f"{s.get('sigma_int', float('nan')):10.4f} {s.get('b_sel0', float('nan')):10.4f}"
        )

    print("\nPRIMARY LADDER (FREE b_sel0, no selection prior):")
    for pname, r in payload["ladder_results"]["free_bsel0"].items():
        s = r["sigmas"]
        print(
            f"{pname:22s} {s['omega_m']:9.5f} {s['S_8']:9.5f} {r['fom_om_s8']:8.0f} "
            f"{s.get('ln_lambda0', float('nan')):10.4f} {s.get('alpha_M', float('nan')):9.4f} "
            f"{s.get('sigma_int', float('nan')):10.4f} {s.get('b_sel0', float('nan')):10.4f}"
        )

    print("\nSELF-CALIBRATION vs b_sel0 PRIOR (3x2pt + N + WL + w_cg):")
    for k, r in payload["self_cal_bsel_grid"].items():
        s = r["sigmas"]
        print(
            f"  {k:12s}: sig(Om)={s['omega_m']:.5f}, sig(S8)={s['S_8']:.5f}, FoM={r['fom_om_s8']:.0f}, "
            f"sig(s_int)={s['sigma_int']:.4f}, sig(bsel0)={s.get('b_sel0', 0.0):.4f}"
        )

    print("\nVALIDATION GATES:")
    v = payload["validation"]
    print(f"  Gate 1 theory-as-data chi2 = {v['gate1_theory_as_data_chi2']:.2e}")
    print(f"  Gate 2 cov asym = {v['gate2_cov_asymmetry']:.2e}, corr min_eig = {v['gate2_corr_min_eig']:.4e}, cond = {v['gate2_corr_cond']:.1f}")
    for pk, sv in v["gate2_ssc_coverage"].items():
        print(f"         SSC {pk:12s}: nonzero={100*sv['frac_nonzero_ssc']:5.1f}%, mean_var_share={100*sv['mean_ssc_var_share']:5.2f}%")
    print(f"  Gate 3 FD half-step max rel diff = {100*v['gate3_max_rel_diff']:.3f}% ({v['gate3_fd_half_step_rel_diff']})")
    print(
        f"  Gate 4 Nonlinear MAP/LRT ({v['gate4_nl_lrt_n_mocks']} mocks, {v['gate4_nl_lrt_total_evals']} NL evals): "
        f"mean dchi2_NL = {v['gate4_nl_lrt_mean_dchi2_nl']:.3f} vs lin = {v['gate4_nl_lrt_mean_dchi2_lin']:.3f} "
        f"(ratio={v['gate4_nl_lrt_mean_ratio_nl_over_lin']:.4f}, max|diff|={v['gate4_nl_lrt_max_abs_dchi2_diff']:.3f}), "
        f"max MAP diff: Om={v['gate4_nl_map_max_om_diff_sigma']:.3f} sig, S8={v['gate4_nl_map_max_s8_diff_sigma']:.3f} sig"
    )
    print("  Gate 5 Nonlinear Projection-bias injection (true b_sel0=1.15, alpha_sel=-0.10, beta_sel=+0.15):")
    for k, res in v["gate5_projection_bias_injection"].items():
        print(
            f"    {k:30s}: NL dS8={res['d_S8_nl']:+.5f} ({res['d_S8_nl_sigma']:+.2f} sig; lin {res['d_S8_lin_sigma']:+.2f}), "
            f"NL dOm={res['d_omega_m_nl']:+.5f} ({res['d_omega_m_nl_sigma']:+.2f} sig; lin {res['d_omega_m_lin_sigma']:+.2f}), "
            f"chi2_NL={res['chi2_map_nl']:.2f}, FoM={res['fom_om_s8']:.0f}"
        )


if __name__ == "__main__":
    run_suite()
