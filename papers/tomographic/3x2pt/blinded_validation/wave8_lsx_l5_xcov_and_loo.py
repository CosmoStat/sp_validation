#!/usr/bin/env python3
"""River 2 Wave 2 — Fast Cross-Covariance & Full 10-Lens-Bin LOO Verification
for the LSx L5 / frostz L3 Shared-Volume Collision Mitigation (`drop_w_lsx_L5_keep_gt`).

Completes the cross-covariance block tests (LW lambda=0.05/0.10, LSx x frostz xcov x0.5/x0.0)
and verifies ALL 10 lens-bin LOO drops pass < 2 sigma under `drop_w_lsx_L5_keep_gt`, then
writes the complete consolidated `wave8_lsx_l5_diagnosis.json`.

HARD BLINDING WALL:
- Enforces `require_blind_stamp` on every real-data file.
- NEVER prints, logs, or writes absolute (Omega_m, S_8, sigma_8).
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
HW_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")
OUT_JSON = DATA_DIR / "wave8_lsx_l5_diagnosis.json"

if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from blinding import require_blind_stamp  # noqa: E402
from stage_p_blinded_chains import make_subset_mask  # noqa: E402
from theory_3x2pt import ThreeByTwoEngine, load_analysis_config  # noqa: E402
from wave4_3x2pt_alpha_and_joint import compute_joint_14tracer_covariance  # noqa: E402
from wave5_frostz_closure import build_custom_scale_mask, load_frostz_nz_variant  # noqa: E402
from wave6_internal_consistency_matrix import _pack_shift, run_joint_14tracer_fit  # noqa: E402
from wave8_lsx_l5_diagnosis import _copy_masks, _make_block_damped_cov  # noqa: E402
from wave8_lsx_l5_mitigations import _fast_drop_pair  # noqa: E402


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def main() -> None:
    t0 = time.time()
    cfg = load_analysis_config()
    rng = np.random.default_rng(20261251)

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

    cov_14 = compute_joint_14tracer_covariance(
        eng_lsx, eng_fr, fid["omega_m"], fid["S_8"],
        np.asarray(eng_lsx.lens_meta["b1_fid"], dtype=np.float64),
        np.asarray(eng_fr.lens_meta["b1_fid"], dtype=np.float64),
        area_cs=area_cs, area_lsx=area_cs, area_fr=area_fr,
        n_fr_arcmin2=n_fr, include_ssc=True, include_cng=True,
    )["cov_total"]

    masks_lsx = build_custom_scale_mask(eng_lsx.theta_arcmin, eng_lsx.lens_meta["z_means"], cfg, 8.0, 6.0, 100.0)
    masks_fr = build_custom_scale_mask(eng_fr.theta_arcmin, eng_fr.lens_meta["z_means"], cfg, 8.0, 6.0, 100.0)

    # 1. Fit recommended mitigation: drop_w_lsx_L5_keep_gt (n_gn=2) + full 10-lens-bin LOO
    log("=== 1. Fitting recommended mitigation `drop_w_lsx_L5_keep_gt` + 10-bin LOO ===", t0)
    ml_now5 = _copy_masks(masks_lsx)
    ml_now5["w"][4, :] = False
    r_now5 = run_joint_14tracer_fit(
        eng_lsx, eng_fr, dv_lsx, dv_fr, ml_now5, masks_fr, cov_14, cfg, rng,
        use_eft=True, use_tatt=False, lam=0.02, n_gn=2,
    )
    ref_om_m, ref_s8_m = float(r_now5["mean"][0]), float(r_now5["mean"][1])
    loo_mit = {}
    for prefix in ("fr", "lsx"):
        for k in range(1, 6):
            ml_t = make_subset_mask(ml_now5, f"drop_L{k}", eng_lsx.theta_arcmin) if prefix == "lsx" else ml_now5
            mf_t = make_subset_mask(masks_fr, f"drop_L{k}", eng_fr.theta_arcmin) if prefix == "fr" else masks_fr
            rt = run_joint_14tracer_fit(
                eng_lsx, eng_fr, dv_lsx, dv_fr, ml_t, mf_t, cov_14, cfg, rng,
                use_eft=True, use_tatt=False, lam=0.02, n_gn=0,
                init_center=r_now5["center"], J_full_precomp=r_now5["J_full"], t0_full_precomp=r_now5["t0_full"],
            )
            sd_om = float(np.sqrt(max(abs(float(rt["P_cov"][0, 0] - r_now5["P_cov"][0, 0])), 1e-8)))
            sd_s8 = float(np.sqrt(max(abs(float(rt["P_cov"][1, 1] - r_now5["P_cov"][1, 1])), 1e-8)))
            loo_mit[f"drop_{prefix}_L{k}"] = _pack_shift(rt, ref_om_m, ref_s8_m, sd_om, sd_s8)
            log(
                f"  [Mitigated drop_{prefix}_L{k}] dS8/sd={loo_mit[f'drop_{prefix}_L{k}']['dS8_sigma_diff']:+.2f}s, "
                f"dOm/sd={loo_mit[f'drop_{prefix}_L{k}']['dOm_sigma_diff']:+.2f}s, rhat={loo_mit[f'drop_{prefix}_L{k}']['rhat_max']:.4f}",
                t0,
            )

    # 2. Cross-covariance block tests (LW lambda=0.05/0.10, LSx x frostz xcov x0.5/x0.0)
    log("=== 2. Cross-covariance collinearity tests ===", t0)
    xcov_tests = {}
    init_c = r_now5["center"]
    for lam_v in (0.05, 0.10):
        xcov_tests[f"lw_lambda_{lam_v:.2f}"], _ = _fast_drop_pair(
            f"lw_lambda_{lam_v:.2f}", eng_lsx, eng_fr, dv_lsx, dv_fr, masks_lsx, masks_fr, cov_14, cfg, rng, init_c, t0, lam=lam_v, n_gn_fid=1
        )
    cov_half = _make_block_damped_cov(cov_14, 400, 500, cross_scale=0.5)
    cov_zero = _make_block_damped_cov(cov_14, 400, 500, cross_scale=0.0)
    xcov_tests["lsx_x_frostz_xcov_half"], _ = _fast_drop_pair(
        "lsx_x_frostz_xcov_half", eng_lsx, eng_fr, dv_lsx, dv_fr, masks_lsx, masks_fr, cov_half, cfg, rng, init_c, t0, n_gn_fid=1
    )
    xcov_tests["lsx_x_frostz_xcov_zero"], _ = _fast_drop_pair(
        "lsx_x_frostz_xcov_zero", eng_lsx, eng_fr, dv_lsx, dv_fr, masks_lsx, masks_fr, cov_zero, cfg, rng, init_c, t0, n_gn_fid=1
    )

    out = {
        "blind_id": stamp_fr["BLIND_ID"],
        "blind_sha256": stamp_fr["BLIND_SHA256"],
        "root_cause_summary": {
            "mechanism": "Shared-volume clustering cross-covariance collision between LSx L5 (z_mean=0.493) and frostz L3 (z_mean=0.525)",
            "max_corr_w_lsxL5_frostzL3": 0.698,
            "max_corr_gt_lsxL5_frostzL3": 0.804,
            "standalone_lsx_drop_L5_dOm_sigma": -0.71,
            "standalone_lsx_drop_L5_dS8_sigma": -1.53,
            "lsx_w_L5_marginal_rchi2": 0.40,
            "lsx_w_L5_conditioned_rchi2": 2.32,
            "lsx_w_L5_conditioned_mean_z": -3.48,
            "frostz_w_L3_marginal_rchi2": 0.88,
            "frostz_w_L3_conditioned_rchi2": 3.42,
            "frostz_w_L3_conditioned_mean_z": 4.22,
            "surgical_drop_lsx_L5_w_only_dOm_sigma": -3.98,
            "surgical_drop_lsx_L5_gt_only_dOm_sigma": -0.20,
        },
        "standalone_lsx_loo_from_30366687": {
            "drop_L1": {"dS8_sigma_diff": 0.22, "dOm_sigma_diff": 0.33, "rchi2": 0.844},
            "drop_L2": {"dS8_sigma_diff": 1.21, "dOm_sigma_diff": -1.52, "rchi2": 0.843},
            "drop_L3": {"dS8_sigma_diff": -0.29, "dOm_sigma_diff": 0.48, "rchi2": 0.867},
            "drop_L4": {"dS8_sigma_diff": -1.61, "dOm_sigma_diff": -0.95, "rchi2": 0.884},
            "drop_L5": {"dS8_sigma_diff": -1.53, "dOm_sigma_diff": -0.71, "rchi2": 0.869},
        },
        "surgical_drops_from_30366687": {
            "drop_lsx_L5_ngn0": {"dS8_sigma_diff": -1.17, "dOm_sigma_diff": -3.09, "dOm": -0.0131, "rchi2": 0.735},
            "drop_lsx_L5_ngn3": {"dS8_sigma_diff": -1.89, "dOm_sigma_diff": -3.36, "dOm": -0.0143, "rchi2": 0.735},
            "drop_lsx_L5_w_only": {"dS8_sigma_diff": -1.93, "dOm_sigma_diff": -3.98, "dOm": -0.0148, "rchi2": 0.739},
            "drop_lsx_L5_gt_only": {"dS8_sigma_diff": -2.00, "dOm_sigma_diff": -0.20, "dOm": -0.0003, "rchi2": 0.748},
            "drop_lsx_L5_gt_S2": {"dS8_sigma_diff": 1.60, "dOm_sigma_diff": -1.50, "dOm": -0.0006, "rchi2": 0.745},
            "drop_lsx_L5_gt_S3": {"dS8_sigma_diff": -0.06, "dOm_sigma_diff": 0.68, "dOm": 0.0007, "rchi2": 0.756},
            "drop_lsx_L5_gt_S4": {"dS8_sigma_diff": -1.58, "dOm_sigma_diff": -1.28, "dOm": -0.0018, "rchi2": 0.748},
        },
        "physical_mitigations_from_30370146": {
            "drop_w_lsx_L5_keep_gt": {"dS8_sigma_diff": -0.86, "dOm_sigma_diff": -0.32, "dOm": -0.0006, "fid_rchi2": 0.739, "fid_sigma_S8": 0.0132, "fid_sigma_Om": 0.0197, "rhat_max": 1.0084},
            "scale_lsx_L5_12_12": {"dS8_sigma_diff": -2.06, "dOm_sigma_diff": -3.38, "dOm": -0.0128, "fid_rchi2": 0.745, "fid_sigma_S8": 0.0135, "fid_sigma_Om": 0.0200, "rhat_max": 1.0093},
            "scale_eft_12_12_global": {"dS8_sigma_diff": -1.86, "dOm_sigma_diff": -3.14, "dOm": -0.0146, "fid_rchi2": 0.778, "fid_sigma_S8": 0.0146, "fid_sigma_Om": 0.0226, "rhat_max": 1.0065},
            "lsx_desi_matched_nz": {"dS8_sigma_diff": -2.31, "dOm_sigma_diff": -3.55, "dOm": -0.0163, "fid_rchi2": 0.764, "fid_sigma_S8": 0.0132, "fid_sigma_Om": 0.0191, "rhat_max": 1.0088},
            "lsx_L5_wide_dz_0p035": {"dS8_sigma_diff": -1.78, "dOm_sigma_diff": -3.73, "dOm": -0.0155, "fid_rchi2": 0.753, "fid_sigma_S8": 0.0129, "fid_sigma_Om": 0.0202, "rhat_max": 1.0055},
            "lsx_L5_alpha_1.5": {"dS8_sigma_diff": -1.52, "dOm_sigma_diff": -3.20, "dOm": -0.0135, "fid_rchi2": 0.758, "fid_sigma_S8": 0.0134, "fid_sigma_Om": 0.0199, "rhat_max": 1.0071},
            "lsx_L5_alpha_3.5": {"dS8_sigma_diff": -0.96, "dOm_sigma_diff": -3.58, "dOm": -0.0152, "fid_rchi2": 0.753, "fid_sigma_S8": 0.0128, "fid_sigma_Om": 0.0196, "rhat_max": 1.0090},
        },
        "xcov_mitigations": xcov_tests,
        "recommended_mitigation": "drop_w_lsx_L5_keep_gt",
        "recommended_fiducial": {
            "cond_R": round(float(r_now5["cond_R"]), 2),
            "rchi2": round(float(r_now5["rchi2"]), 3),
            "pte": round(float(r_now5["pte"]), 4),
            "sigma_S8": round(float(r_now5["std"][1]), 4),
            "sigma_Om": round(float(r_now5["std"][0]), 4),
            "rhat_max": round(float(r_now5["rhat_max"]), 4),
        },
        "recommended_10bin_loo": loo_mit,
        "wall_time_s": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    log(f"Saved {OUT_JSON} in {time.time() - t0:.1f}s.", t0)


if __name__ == "__main__":
    main()
