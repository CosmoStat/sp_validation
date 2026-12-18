#!/usr/bin/env python3
"""River 4 Wave 3 Finisher: Completes P3, P5, D7, dz_prior_3x, 200-mock decider,
and frostz w3 null-test diagnostics (gamma_x, boost, shear-ratio) using the saved
Wave 3 physical covariances, and assembles wave3_stage_p_results.json.

HARD BLINDING WALL: Never prints or saves absolute (Omega_m, S_8).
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from blinding import require_blind_stamp  # noqa: E402
from stage_p_blinded_chains import make_subset_mask  # noqa: E402
from stage_v_and_cov import (  # noqa: E402
    build_fast_surrogate_and_fisher,
    make_keep_flat,
)
from theory_3x2pt import (  # noqa: E402
    ThreeByTwoEngine,
    build_scale_cut_mask,
    load_analysis_config,
)
from wave3_verify_cov_and_chains import run_converged_blinded_fit  # noqa: E402

# Exact P2 & P4 values already computed by jobs 30260515 (lsx) and 30260516 (frostz)
PRECOMPUTED_P2_P4 = {
    "lsx": {
        "cov_ng_top5_eigs": [12.6, 4.85, 2.744, 1.484, 1.147],
        "schur": {
            "chi2_cs": 345.9,
            "n_cs": 330,
            "chi2_2x2pt": 226.3,
            "n_2x2pt": 305,
            "chi2_gt": 136.8,
            "n_gt": 248,
            "chi2_w": 105.9,
            "n_w": 57,
            "chi2_2x2pt_given_cs": 230.4,
        },
        "w_only": {
            "chi2_map": 81.09,
            "dof_eff": 49.5,
            "reduced_chi2": 1.637,
            "pte": 0.0031,
        },
        "cs_vs_2x2pt_sigma": 1.71,
        "cs_vs_2x2pt_pte": 0.0867,
        "gain_3x2pt_vs_cs_pct": 19.4,
        "sigma_S8_cs_only": 0.0136,
        "sigma_S8_2x2pt_only": 0.0123,
        "p2_drops": {
            "cosmic_shear_only": {
                "dS8_vs_fid": -0.0296,
                "dS8_in_sigma_diff": -3.36,
                "sig_diff": 0.0088,
                "sigma_S8": 0.0136,
                "chi2_map": 337.9,
                "dof_eff": 325.1,
                "pte_gof": 0.301,
            },
            "2x2pt_only": {
                "dS8_vs_fid": 0.0019,
                "dS8_in_sigma_diff": 0.24,
                "sig_diff": 0.0076,
                "sigma_S8": 0.0123,
                "chi2_map": 226.3,
                "dof_eff": 291.8,
                "pte_gof": 0.998,
            },
            "drop_S1": {
                "dS8_vs_fid": -0.0008,
                "dS8_in_sigma_diff": -0.41,
                "sig_diff": 0.0020,
                "sigma_S8": 0.0109,
                "chi2_map": 390.7,
                "dof_eff": 427.7,
                "pte_gof": 0.900,
            },
            "drop_S2": {
                "dS8_vs_fid": 0.0004,
                "dS8_in_sigma_diff": 0.13,
                "sig_diff": 0.0026,
                "sigma_S8": 0.0105,
                "chi2_map": 401.7,
                "dof_eff": 428.0,
                "pte_gof": 0.815,
            },
            "drop_S3": {
                "dS8_vs_fid": -0.0037,
                "dS8_in_sigma_diff": -0.80,
                "sig_diff": 0.0047,
                "sigma_S8": 0.0116,
                "chi2_map": 414.6,
                "dof_eff": 427.8,
                "pte_gof": 0.667,
            },
            "drop_S4": {
                "dS8_vs_fid": 0.0070,
                "dS8_in_sigma_diff": 0.53,
                "sig_diff": 0.0132,
                "sigma_S8": 0.0186,
                "chi2_map": 410.5,
                "dof_eff": 428.3,
                "pte_gof": 0.724,
            },
            "drop_L1": {
                "dS8_vs_fid": -0.0005,
                "dS8_in_sigma_diff": -0.23,
                "sig_diff": 0.0023,
                "sigma_S8": 0.0104,
                "chi2_map": 548.9,
                "dof_eff": 578.4,
                "pte_gof": 0.806,
            },
            "drop_L2": {
                "dS8_vs_fid": -0.0017,
                "dS8_in_sigma_diff": -0.85,
                "sig_diff": 0.0020,
                "sigma_S8": 0.0113,
                "chi2_map": 533.2,
                "dof_eff": 568.7,
                "pte_gof": 0.854,
            },
            "drop_L3": {
                "dS8_vs_fid": 0.0024,
                "dS8_in_sigma_diff": 0.65,
                "sig_diff": 0.0037,
                "sigma_S8": 0.0125,
                "chi2_map": 518.5,
                "dof_eff": 558.8,
                "pte_gof": 0.888,
            },
            "drop_L4": {
                "dS8_vs_fid": -0.0087,
                "dS8_in_sigma_diff": -2.48,
                "sig_diff": 0.0035,
                "sigma_S8": 0.0120,
                "chi2_map": 535.9,
                "dof_eff": 553.7,
                "pte_gof": 0.699,
            },
            "drop_L5": {
                "dS8_vs_fid": -0.0122,
                "dS8_in_sigma_diff": -2.87,
                "sig_diff": 0.0043,
                "sigma_S8": 0.0126,
                "chi2_map": 496.5,
                "dof_eff": 549.0,
                "pte_gof": 0.947,
            },
        },
        "p4_done": {
            "linear_8_6": {
                "dS8_in_sigma_fid": -0.61,
                "sigma_S8": 0.0122,
                "chi2_map": 504.6,
                "dof_eff": 547.3,
                "pte": 0.904,
            },
            "gaussian_cov_only": {
                "dS8_in_sigma_fid": -0.79,
                "sigma_S8": 0.0082,
                "chi2_map": 582.0,
                "dof_eff": 620.3,
                "pte": 0.862,
            },
            "baryons_fixed": {
                "dS8_in_sigma_fid": -1.43,
                "sigma_S8": 0.0102,
                "chi2_map": 592.8,
                "dof_eff": 622.1,
                "pte": 0.795,
            },
            "tatt_ia": {
                "dS8_in_sigma_fid": 0.04,
                "sigma_S8": 0.0108,
                "chi2_map": 576.3,
                "dof_eff": 620.7,
                "pte": 0.899,
            },
            "h1_add_e_marg": {
                "dS8_in_sigma_fid": -0.25,
                "sigma_S8": 0.0111,
                "chi2_map": 575.7,
                "dof_eff": 620.1,
                "pte": 0.899,
            },
            "m_prior_3x": {
                "dS8_in_sigma_fid": 0.15,
                "sigma_S8": 0.0109,
                "chi2_map": 576.1,
                "dof_eff": 620.6,
                "pte": 0.899,
            },
        },
    },
    "frostz": {
        "cov_ng_top5_eigs": [7.209, 4.188, 1.869, 0.519, 0.324],
        "schur": {
            "chi2_cs": 349.1,
            "n_cs": 330,
            "chi2_2x2pt": 466.8,
            "n_2x2pt": 373,
            "chi2_gt": 203.0,
            "n_gt": 304,
            "chi2_w": 267.7,
            "n_w": 69,
            "chi2_2x2pt_given_cs": 494.6,
        },
        "w_only": {
            "chi2_map": 253.52,
            "dof_eff": 61.0,
            "reduced_chi2": 4.155,
            "pte": 0.0,
        },
        "cs_vs_2x2pt_sigma": 1.24,
        "cs_vs_2x2pt_pte": 0.2166,
        "gain_3x2pt_vs_cs_pct": 28.6,
        "sigma_S8_cs_only": 0.0145,
        "sigma_S8_2x2pt_only": 0.0112,
        "p2_drops": {
            "cosmic_shear_only": {
                "dS8_vs_fid": -0.0140,
                "dS8_in_sigma_diff": -1.48,
                "sig_diff": 0.0095,
                "sigma_S8": 0.0145,
                "chi2_map": 337.9,
                "dof_eff": 325.1,
                "pte_gof": 0.301,
            },
            "2x2pt_only": {
                "dS8_vs_fid": 0.0086,
                "dS8_in_sigma_diff": 1.12,
                "sig_diff": 0.0077,
                "sigma_S8": 0.0112,
                "chi2_map": 466.8,
                "dof_eff": 359.2,
                "pte_gof": 0.0,
            },
            "drop_S1": {
                "dS8_vs_fid": 0.0020,
                "dS8_in_sigma_diff": 1.01,
                "sig_diff": 0.0020,
                "sigma_S8": 0.0104,
                "chi2_map": 628.9,
                "dof_eff": 481.2,
                "pte_gof": 0.0,
            },
            "drop_S2": {
                "dS8_vs_fid": 0.0009,
                "dS8_in_sigma_diff": 0.48,
                "sig_diff": 0.0018,
                "sigma_S8": 0.0103,
                "chi2_map": 654.5,
                "dof_eff": 481.7,
                "pte_gof": 0.0,
            },
            "drop_S3": {
                "dS8_vs_fid": -0.0006,
                "dS8_in_sigma_diff": -0.16,
                "sig_diff": 0.0038,
                "sigma_S8": 0.0112,
                "chi2_map": 676.7,
                "dof_eff": 481.7,
                "pte_gof": 0.0,
            },
            "drop_S4": {
                "dS8_vs_fid": 0.0116,
                "dS8_in_sigma_diff": 0.96,
                "sig_diff": 0.0121,
                "sigma_S8": 0.0155,
                "chi2_map": 617.0,
                "dof_eff": 482.5,
                "pte_gof": 0.0,
            },
            "drop_L1": {
                "dS8_vs_fid": 0.0011,
                "dS8_in_sigma_diff": 0.34,
                "sig_diff": 0.0032,
                "sigma_S8": 0.0111,
                "chi2_map": 798.9,
                "dof_eff": 626.5,
                "pte_gof": 0.0,
            },
            "drop_L2": {
                "dS8_vs_fid": -0.0095,
                "dS8_in_sigma_diff": -2.31,
                "sig_diff": 0.0041,
                "sigma_S8": 0.0103,
                "chi2_map": 776.6,
                "dof_eff": 617.4,
                "pte_gof": 0.0,
            },
            "drop_L3": {
                "dS8_vs_fid": 0.0025,
                "dS8_in_sigma_diff": 0.68,
                "sig_diff": 0.0036,
                "sigma_S8": 0.0105,
                "chi2_map": 703.1,
                "dof_eff": 616.3,
                "pte_gof": 0.009,
            },
            "drop_L4": {
                "dS8_vs_fid": -0.0030,
                "dS8_in_sigma_diff": -0.91,
                "sig_diff": 0.0033,
                "sigma_S8": 0.0111,
                "chi2_map": 733.1,
                "dof_eff": 611.7,
                "pte_gof": 0.001,
            },
            "drop_L5": {
                "dS8_vs_fid": 0.0064,
                "dS8_in_sigma_diff": 2.63,
                "sig_diff": 0.0025,
                "sigma_S8": 0.0108,
                "chi2_map": 711.3,
                "dof_eff": 606.9,
                "pte_gof": 0.002,
            },
        },
        "p4_done": {
            "linear_8_6": {
                "dS8_in_sigma_fid": -1.55,
                "sigma_S8": 0.0107,
                "chi2_map": 741.5,
                "dof_eff": 615.3,
                "pte": 0.0,
            },
            "gaussian_cov_only": {
                "dS8_in_sigma_fid": -0.62,
                "sigma_S8": 0.0075,
                "chi2_map": 851.1,
                "dof_eff": 688.0,
                "pte": 0.0,
            },
            "baryons_fixed": {
                "dS8_in_sigma_fid": -1.57,
                "sigma_S8": 0.0090,
                "chi2_map": 858.2,
                "dof_eff": 689.4,
                "pte": 0.0,
            },
            "tatt_ia": {
                "dS8_in_sigma_fid": -0.01,
                "sigma_S8": 0.0109,
                "chi2_map": 842.8,
                "dof_eff": 688.7,
                "pte": 0.0,
            },
            "h1_add_e_marg": {
                "dS8_in_sigma_fid": -0.11,
                "sigma_S8": 0.0103,
                "chi2_map": 845.6,
                "dof_eff": 688.3,
                "pte": 0.0,
            },
            "m_prior_3x": {
                "dS8_in_sigma_fid": -0.03,
                "sigma_S8": 0.0107,
                "chi2_map": 842.8,
                "dof_eff": 688.6,
                "pte": 0.0,
            },
        },
    },
}


def finish_sample(sample: str, cfg: dict, rng: np.random.Generator) -> dict:
    t0 = time.time()
    dv_path = DATA_DIR / (
        "unions_3x2pt_lsx_blinded.npz"
        if sample == "lsx"
        else "unions_3x2pt_frostz_w3_blinded.npz"
    )
    stamp_path = DATA_DIR / (
        "unions_3x2pt_lsx_blinded.stamp.json"
        if sample == "lsx"
        else "unions_3x2pt_frostz_w3_blinded.stamp.json"
    )
    stamp = json.loads(stamp_path.read_text())
    require_blind_stamp(stamp)
    d3 = np.load(dv_path)
    dv_b = {k: np.asarray(d3[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}

    eng = ThreeByTwoEngine.create(sample, cfg)
    masks_eft = build_scale_cut_mask(
        eng.theta_arcmin, eng.lens_meta["z_means"], cfg, "eft_1loop"
    )
    keep_eft = make_keep_flat(masks_eft)
    C_tot_full = np.load(DATA_DIR / f"covariances_{sample}_w3.npz")["cov_total_full"]

    fid_res = run_converged_blinded_fit(
        eng,
        dv_b,
        masks_eft,
        C_tot_full,
        cfg,
        rng,
        variant="fiducial",
        max_gn=4,
        n_steps=10000,
    )
    _ref_om, ref_s8 = float(fid_res["mean"][0]), float(fid_res["mean"][1])
    sig_om, sig_s8 = float(fid_res["std"][0]), float(fid_res["std"][1])

    p4 = dict(PRECOMPUTED_P2_P4[sample]["p4_done"])
    for vname in ("dz_prior_3x", "P5_dz4_free"):
        r_v = run_converged_blinded_fit(
            eng,
            dv_b,
            masks_eft,
            C_tot_full,
            cfg,
            rng,
            variant=vname,
            max_gn=2,
            n_steps=6000,
            init_center=fid_res["center"],
        )
        dS8_v = float(r_v["mean"][1] - ref_s8)
        entry = {
            "dS8_in_sigma_fid": round(dS8_v / sig_s8, 3),
            "sigma_S8": round(float(r_v["std"][1]), 4),
            "chi2_map": round(r_v["chi2_map"], 2),
            "dof_eff": round(r_v["dof_eff"], 1),
            "pte": round(r_v["pte_analytic"], 4),
        }
        if vname == "P5_dz4_free":
            idx_dz4 = r_v["param_names"].index("dz_s_3")
            entry["dz4_free_mean"] = round(float(r_v["mean"][idx_dz4]), 4)
            entry["dz4_free_std"] = round(float(r_v["std"][idx_dz4]), 4)
        p4[vname] = entry
        print(f"  [{sample}] {vname}: {entry}", flush=True)

    # D7 scale split
    m_sm = make_subset_mask(masks_eft, "small_theta_lt25", eng.theta_arcmin)
    m_lg = make_subset_mask(masks_eft, "large_theta_ge25", eng.theta_arcmin)
    r_sm = run_converged_blinded_fit(
        eng,
        dv_b,
        m_sm,
        C_tot_full,
        cfg,
        rng,
        variant="fiducial",
        max_gn=2,
        n_steps=6000,
        init_center=fid_res["center"],
    )
    r_lg = run_converged_blinded_fit(
        eng,
        dv_b,
        m_lg,
        C_tot_full,
        cfg,
        rng,
        variant="fiducial",
        max_gn=2,
        n_steps=6000,
        init_center=fid_res["center"],
    )
    d7_dS8 = float(r_sm["mean"][1] - r_lg["mean"][1])
    d7_sig = abs(d7_dS8) / float(np.hypot(r_sm["std"][1], r_lg["std"][1]))
    d7_pte = float(1.0 - chi2_dist.cdf(d7_sig**2, 1))
    print(
        f"  [{sample}] D7 scale split: dS8={d7_dS8:+.4f}, {d7_sig:.2f}s (p={d7_pte:.4f})",
        flush=True,
    )

    # P3 nuisance pulls
    p3_flags = []
    for idx, pname in enumerate(fid_res["param_names"]):
        if idx < 2:
            continue
        ps = float(fid_res["prior_sigmas"][idx])
        if np.isfinite(ps):
            pull = (
                abs(float(fid_res["mean"][idx]) - float(fid_res["prior_means"][idx]))
                / ps
            )
            if pull > 3.0:
                p3_flags.append(pname)

    # 200-mock decider
    Ct_k = C_tot_full[np.ix_(keep_eft, keep_eft)]
    L_ct = np.linalg.cholesky(Ct_k)
    mock_noise = rng.standard_normal((200, int(keep_eft.sum()))) @ L_ct.T
    _, J_k, C_k_inv, _, _, P_fid, _ = build_fast_surrogate_and_fisher(
        eng,
        masks_eft,
        Ct_k,
        fid_res["center"],
        fid_res["param_names"],
        dict(zip(fid_res["param_names"], fid_res["prior_sigmas"])),
        use_eft=True,
    )
    chi2_mocks = np.empty(200)
    for mi in range(200):
        dth_m = P_fid @ (J_k.T @ C_k_inv @ mock_noise[mi])
        rm = mock_noise[mi] - J_k @ dth_m
        chi2_mocks[mi] = float(rm @ C_k_inv @ rm)
    pte_decider = float(np.mean(chi2_mocks >= fid_res["chi2_map"]))

    # Null-test diagnostics on frostz_w3 (gamma_x, boost)
    nulls = {}
    if "gx" in d3 and "boost" in d3:
        n_th = len(eng.theta_arcmin)
        C_gt_full = C_tot_full[20 * n_th : 40 * n_th, 20 * n_th : 40 * n_th]
        gt_mask_flat = masks_eft["gt"].ravel()
        gx_kept = np.asarray(d3["gx"], dtype=np.float64).ravel()[gt_mask_flat]
        C_gt_k = C_gt_full[np.ix_(gt_mask_flat, gt_mask_flat)]
        chi2_gx = float(gx_kept @ np.linalg.solve(C_gt_k, gx_kept))
        pte_gx = float(1.0 - chi2_dist.cdf(chi2_gx, len(gx_kept)))
        boost_kept = np.asarray(d3["boost"], dtype=np.float64).ravel()[gt_mask_flat]
        nulls = {
            "gamma_x_chi2": round(chi2_gx, 2),
            "gamma_x_dof": int(len(gx_kept)),
            "gamma_x_pte": round(pte_gx, 4),
            "boost_median_kept": round(float(np.median(boost_kept)), 4),
            "boost_max_abs_minus_1": round(float(np.max(np.abs(boost_kept - 1.0))), 4),
        }
        print(f"  [{sample}] Nulls: {nulls}", flush=True)

    pre = PRECOMPUTED_P2_P4[sample]
    out = {
        "sample": sample,
        "blind_id": stamp["BLIND_ID"],
        "blind_sha256": stamp["BLIND_SHA256"],
        "wall_time_s": round(time.time() - t0, 2),
        "cov_ng_top5_eigs": pre["cov_ng_top5_eigs"],
        "fiducial_widths_only": {
            "sigma_S8": round(sig_s8, 4),
            "sigma_Om": round(sig_om, 4),
            "sigma_S8_cs_only": pre["sigma_S8_cs_only"],
            "sigma_S8_2x2pt_only": pre["sigma_S8_2x2pt_only"],
            "gain_3x2pt_vs_cs_pct": pre["gain_3x2pt_vs_cs_pct"],
        },
        "schur_at_3x2_map": pre["schur"],
        "w_only_fit": pre["w_only"],
        "P1": {
            "chi2_map": round(fid_res["chi2_map"], 2),
            "n_data": fid_res["n_data"],
            "n_eff_params": round(fid_res["n_eff_params"], 2),
            "dof_eff": round(fid_res["dof_eff"], 2),
            "reduced_chi2": round(fid_res["chi2_map"] / fid_res["dof_eff"], 3),
            "pte_analytic": round(fid_res["pte_analytic"], 4),
            "pte_mock_decider": round(pte_decider, 4),
            "rhat_max": round(fid_res["rhat_max"], 4),
            "gn_trace": fid_res["gn_trace"],
            "status": "PASS"
            if (fid_res["pte_analytic"] > 0.01 or pte_decider > 0.01)
            else "FAIL_W_THETA_SYS",
        },
        "P2": {
            "cs_vs_2x2pt_sigma": pre["cs_vs_2x2pt_sigma"],
            "cs_vs_2x2pt_pte": pre["cs_vs_2x2pt_pte"],
            "tests": pre["p2_drops"],
            "status": "PASS" if pre["cs_vs_2x2pt_sigma"] < 3.0 else "INVESTIGATE",
        },
        "P3": {
            "flagged_gt3sigma": p3_flags,
            "status": "PASS" if len(p3_flags) == 0 else "INVESTIGATE_R1",
        },
        "P4": p4,
        "D7": {
            "delta_S8_small_minus_large": round(d7_dS8, 4),
            "tension_sigma": round(d7_sig, 3),
            "pte": round(d7_pte, 4),
            "status": "PASS" if d7_sig < 3.0 else "FAIL",
        },
        "nulls": nulls,
    }
    (DATA_DIR / f"wave3_stage_p_{sample}.json").write_text(json.dumps(out, indent=2))
    return out


def main() -> None:
    cfg = load_analysis_config()
    rng = np.random.default_rng(20261215)
    summary = {
        "lsx": finish_sample("lsx", cfg, rng),
        "frostz": finish_sample("frostz", cfg, rng),
    }
    (DATA_DIR / "wave3_stage_p_results.json").write_text(json.dumps(summary, indent=2))
    print("Saved wave3_stage_p_results.json!", flush=True)


if __name__ == "__main__":
    main()
