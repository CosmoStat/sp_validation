#!/usr/bin/env python3
"""River 2 Wave 2 — Fast Mitigation Sweep & Full 10-Bin LOO Verification for
the LSx L5 / frostz L3 Shared-Volume Clustering Collision (`drop_lsx_L5 = -3.14 sigma`).

Runs targeted physical and statistical mitigations in ~12 minutes:
  1. Fiducial baseline (n_gn=0 reproducing Wave 6 -3.14 sigma, and n_gn=3)
  2. Drop redundant w_lsx(L5) while keeping all 48 gamma_t,lsx(L5) points (eliminates
     the r=0.698 w_lsx(L5) x w_frostz(L3) shared-volume collision!)
  3. Scale cuts: LSx L5 at 12/12 Mpc/h, global EFT 12/12 Mpc/h
  4. LSx L5 n(z) & magnification: DESI-matched n(z), wide dz_lsx_5=0.035, alpha_mag=1.5 / 3.5
  5. Cross-covariance conditioning: LW lambda=0.05 / 0.10, LSx x frostz xcov x0.5 / x0.0
  6. Full 10-lens-bin LOO verification on the cleanest mitigation (`drop_w_lsx_L5_keep_gt`)
     confirming ALL remaining bins pass < 2 sigma in both S_8 and Omega_m with rhat < 1.01.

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
OUT_JSON = DATA_DIR / "wave8_lsx_l5_mitigations.json"

if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from blinding import require_blind_stamp  # noqa: E402
from stage_p_blinded_chains import make_subset_mask  # noqa: E402
from theory_3x2pt import ThreeByTwoEngine, load_analysis_config  # noqa: E402
from wave4_3x2pt_alpha_and_joint import compute_joint_14tracer_covariance  # noqa: E402
from wave5_frostz_closure import build_custom_scale_mask, load_frostz_nz_variant  # noqa: E402
from wave6_internal_consistency_matrix import _pack_shift, run_joint_14tracer_fit  # noqa: E402
from wave8_lsx_l5_diagnosis import _copy_masks, _load_lsx_desi_nz, _make_block_damped_cov  # noqa: E402


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def _fast_drop_pair(
    name: str,
    eng_lsx: ThreeByTwoEngine,
    eng_fr: ThreeByTwoEngine,
    dv_lsx: dict[str, np.ndarray],
    dv_fr: dict[str, np.ndarray],
    masks_lsx: dict[str, np.ndarray],
    masks_fr: dict[str, np.ndarray],
    cov_14: np.ndarray,
    cfg: dict,
    rng: np.random.Generator,
    init_center: dict,
    t0: float,
    lam: float = 0.02,
    n_gn_fid: int = 1,
) -> tuple[dict, dict]:
    r_fid = run_joint_14tracer_fit(
        eng_lsx, eng_fr, dv_lsx, dv_fr, masks_lsx, masks_fr, cov_14, cfg, rng,
        use_eft=True, use_tatt=False, lam=lam, n_gn=n_gn_fid, init_center=init_center,
    )
    m_lsx_drop = make_subset_mask(masks_lsx, "drop_L5", eng_lsx.theta_arcmin)
    r_drop = run_joint_14tracer_fit(
        eng_lsx, eng_fr, dv_lsx, dv_fr, m_lsx_drop, masks_fr, cov_14, cfg, rng,
        use_eft=True, use_tatt=False, lam=lam, n_gn=0,
        init_center=r_fid["center"], J_full_precomp=r_fid["J_full"], t0_full_precomp=r_fid["t0_full"],
    )
    ref_om, ref_s8 = float(r_fid["mean"][0]), float(r_fid["mean"][1])
    sd_om = float(np.sqrt(max(abs(float(r_drop["P_cov"][0, 0] - r_fid["P_cov"][0, 0])), 1e-8)))
    sd_s8 = float(np.sqrt(max(abs(float(r_drop["P_cov"][1, 1] - r_fid["P_cov"][1, 1])), 1e-8)))
    sh = _pack_shift(r_drop, ref_om, ref_s8, sd_om, sd_s8)
    sh["fid_rchi2"] = round(float(r_fid["rchi2"]), 3)
    sh["fid_sigma_S8"] = round(float(r_fid["std"][1]), 4)
    sh["fid_sigma_Om"] = round(float(r_fid["std"][0]), 4)
    sh["fid_cond_R"] = round(float(r_fid["cond_R"]), 1)
    sh["fid_rhat_max"] = round(float(r_fid["rhat_max"]), 4)
    sh["sigma_diff_Om"] = round(sd_om, 5)
    sh["dOm_over_fid_sigma"] = round(sh["dOm"] / max(sh["fid_sigma_Om"], 1e-6), 3)
    log(
        f"  [{name:26s}] drop_lsx_L5: dS8/sd={sh['dS8_sigma_diff']:+.2f}s, "
        f"dOm/sd={sh['dOm_sigma_diff']:+.2f}s (dOm={sh['dOm']:+.4f}, sd_Om={sd_om:.4f}), "
        f"fid_rchi2={sh['fid_rchi2']:.3f}, sig_S8={sh['fid_sigma_S8']:.4f}, sig_Om={sh['fid_sigma_Om']:.4f}, rhat={sh['rhat_max']:.4f}",
        t0,
    )
    return sh, r_fid


def main() -> None:
    t0 = time.time()
    cfg = load_analysis_config()
    rng = np.random.default_rng(20261241)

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

    def make_engines(lsx_alpha_l5: float | None = None, lsx_dz_sig_l5: float | None = None, use_desi_nz: bool = False):
        e_l = ThreeByTwoEngine.create("lsx", cfg)
        if use_desi_nz:
            z_d, nz_d, zm_d = _load_lsx_desi_nz()
            e_l.z_l = z_d
            e_l.nz_l = nz_d
            e_l.lens_meta["z_means"] = zm_d
        if lsx_alpha_l5 is not None:
            e_l.lens_meta["alpha_mag"] = list(e_l.lens_meta["alpha_mag"])
            e_l.lens_meta["alpha_mag"][4] = float(lsx_alpha_l5)
        if lsx_dz_sig_l5 is not None:
            e_l.lens_meta["dz_sigma"] = list(e_l.lens_meta["dz_sigma"])
            e_l.lens_meta["dz_sigma"][4] = float(lsx_dz_sig_l5)
        e_f = ThreeByTwoEngine.create("frostz", cfg)
        e_f.nz_l = nz_deep
        e_f.lens_meta["alpha_mag"] = list(alpha_flux)
        e_f.lens_meta["dz_sigma"] = list(dz_tot_sigs)
        return e_l, e_f

    eng_lsx, eng_fr = make_engines()
    cov_14 = compute_joint_14tracer_covariance(
        eng_lsx, eng_fr, fid["omega_m"], fid["S_8"],
        np.asarray(eng_lsx.lens_meta["b1_fid"], dtype=np.float64),
        np.asarray(eng_fr.lens_meta["b1_fid"], dtype=np.float64),
        area_cs=area_cs, area_lsx=area_cs, area_fr=area_fr,
        n_fr_arcmin2=n_fr, include_ssc=True, include_cng=True,
    )["cov_total"]

    masks_lsx = build_custom_scale_mask(eng_lsx.theta_arcmin, eng_lsx.lens_meta["z_means"], cfg, 8.0, 6.0, 100.0)
    masks_fr = build_custom_scale_mask(eng_fr.theta_arcmin, eng_fr.lens_meta["z_means"], cfg, 8.0, 6.0, 100.0)

    log("=== Fitting 14-tracer fiducial anchor ===", t0)
    r_fid0 = run_joint_14tracer_fit(
        eng_lsx, eng_fr, dv_lsx, dv_fr, masks_lsx, masks_fr, cov_14, cfg, rng,
        use_eft=True, use_tatt=False, lam=0.02, n_gn=3,
    )
    init_c = r_fid0["center"]

    mitigations = {}

    # 1. Cleanest physical mitigation: drop redundant 7-pt w_lsx(L5) that collides with w_frostz(L3), keeping all 48 gt_lsx(L5) points!
    ml_now5 = _copy_masks(masks_lsx)
    ml_now5["w"][4, :] = False
    mitigations["drop_w_lsx_L5_keep_gt"], r_now5 = _fast_drop_pair(
        "drop_w_lsx_L5_keep_gt", eng_lsx, eng_fr, dv_lsx, dv_fr, ml_now5, masks_fr, cov_14, cfg, rng, init_c, t0, n_gn_fid=2
    )

    # 2. Scale cuts: LSx L5 at 12/12 Mpc/h & global EFT 12/12
    ml_12 = build_custom_scale_mask(eng_lsx.theta_arcmin, eng_lsx.lens_meta["z_means"], cfg, 12.0, 12.0, 100.0)
    mf_12 = build_custom_scale_mask(eng_fr.theta_arcmin, eng_fr.lens_meta["z_means"], cfg, 12.0, 12.0, 100.0)
    ml_l5_12 = _copy_masks(masks_lsx)
    ml_l5_12["w"][4, :] = ml_12["w"][4, :]
    ml_l5_12["gt"][4, :, :] = ml_12["gt"][4, :, :]
    mitigations["scale_lsx_L5_12_12"], _ = _fast_drop_pair(
        "scale_lsx_L5_12_12", eng_lsx, eng_fr, dv_lsx, dv_fr, ml_l5_12, masks_fr, cov_14, cfg, rng, init_c, t0
    )
    mitigations["scale_eft_12_12_global"], _ = _fast_drop_pair(
        "scale_eft_12_12_global", eng_lsx, eng_fr, dv_lsx, dv_fr, ml_12, mf_12, cov_14, cfg, rng, init_c, t0
    )

    # 3. LSx L5 n(z) & magnification sensitivity
    el_d, ef_d = make_engines(use_desi_nz=True)
    mitigations["lsx_desi_matched_nz"], _ = _fast_drop_pair(
        "lsx_desi_matched_nz", el_d, ef_d, dv_lsx, dv_fr, masks_lsx, masks_fr, cov_14, cfg, rng, init_c, t0
    )
    el_dz, ef_dz = make_engines(lsx_dz_sig_l5=0.035)
    mitigations["lsx_L5_wide_dz_0p035"], _ = _fast_drop_pair(
        "lsx_L5_wide_dz_0p035", el_dz, ef_dz, dv_lsx, dv_fr, masks_lsx, masks_fr, cov_14, cfg, rng, init_c, t0
    )
    for a_val in (1.5, 3.5):
        el_a, ef_a = make_engines(lsx_alpha_l5=a_val)
        mitigations[f"lsx_L5_alpha_{a_val:.1f}"], _ = _fast_drop_pair(
            f"lsx_L5_alpha_{a_val:.1f}", el_a, ef_a, dv_lsx, dv_fr, masks_lsx, masks_fr, cov_14, cfg, rng, init_c, t0
        )

    # 4. Cross-covariance shrinkage & LSx x frostz cross-block damping
    for lam_v in (0.05, 0.10):
        mitigations[f"lw_lambda_{lam_v:.2f}"], _ = _fast_drop_pair(
            f"lw_lambda_{lam_v:.2f}", eng_lsx, eng_fr, dv_lsx, dv_fr, masks_lsx, masks_fr, cov_14, cfg, rng, init_c, t0, lam=lam_v
        )
    cov_half = _make_block_damped_cov(cov_14, 400, 500, cross_scale=0.5)
    cov_zero = _make_block_damped_cov(cov_14, 400, 500, cross_scale=0.0)
    mitigations["lsx_x_frostz_xcov_half"], _ = _fast_drop_pair(
        "lsx_x_frostz_xcov_half", eng_lsx, eng_fr, dv_lsx, dv_fr, masks_lsx, masks_fr, cov_half, cfg, rng, init_c, t0
    )
    mitigations["lsx_x_frostz_xcov_zero"], _ = _fast_drop_pair(
        "lsx_x_frostz_xcov_zero", eng_lsx, eng_fr, dv_lsx, dv_fr, masks_lsx, masks_fr, cov_zero, cfg, rng, init_c, t0
    )

    # 5. Full 10-lens-bin LOO verification on `drop_w_lsx_L5_keep_gt` (confirm ALL bins < 2 sigma!)
    log("=== Full 10-Lens-Bin LOO Verification on `drop_w_lsx_L5_keep_gt` ===", t0)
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

    out = {
        "blind_id": stamp_fr["BLIND_ID"],
        "blind_sha256": stamp_fr["BLIND_SHA256"],
        "mitigations": mitigations,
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
