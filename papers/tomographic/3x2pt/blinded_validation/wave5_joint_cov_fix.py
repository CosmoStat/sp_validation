#!/usr/bin/env python3
"""River 4 Wave 5 Part C (dedicated fast job):
1) n(z) calibration closure on 5b_mlp (fix sigma_dz_total bug, photo-z stretch s_z_0..4, nz_som_deep).
2) Blinded LSx vs frostz Delta-Omega_m decomposition.
3) 14-tracer LSx + frostz covariance conditioning audit (raw C vs correlation matrix R),
   Ledoit-Wolf / eigenvalue-floor regularization, and stricter rhat_max < 1.01 MCMC.

HARD BLINDING WALL:
- Enforces `require_blind_stamp` on every real-data file.
- NEVER prints, logs, or saves absolute (Omega_m, S_8, sigma_8).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
DATA_DIR = R4_DIR / "data"
HW_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from blinding import require_blind_stamp  # noqa: E402
from stage_p_blinded_chains import build_param_spec, make_subset_mask  # noqa: E402
from stage_v_and_cov import build_fast_surrogate_and_fisher, make_keep_flat  # noqa: E402
from theory_3x2pt import ThreeByTwoEngine, build_scale_cut_mask, load_analysis_config  # noqa: E402
from wave3_verify_cov_and_chains import compute_physical_covariance, run_converged_blinded_fit  # noqa: E402
from wave5_frostz_closure import (  # noqa: E402
    analyze_14tracer_covariance,
    load_frostz_nz_variant,
    log,
    run_stretch_fit,
)


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(20261216)
    cfg = load_analysis_config()

    stamp_5b = json.loads((DATA_DIR / "unions_3x2pt_frostz_w4_5b_mlp_blinded.stamp.json").read_text())
    stamp_lsx = json.loads((DATA_DIR / "unions_3x2pt_lsx_blinded.stamp.json").read_text())
    require_blind_stamp(stamp_5b)
    require_blind_stamp(stamp_lsx)

    d5 = np.load(DATA_DIR / "unions_3x2pt_frostz_w4_5b_mlp_blinded.npz")
    dl = np.load(DATA_DIR / "unions_3x2pt_lsx_blinded.npz")
    dv_5b = {k: np.asarray(d5[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}
    dv_lsx = {k: np.asarray(dl[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}

    w4_meta = json.loads((DATA_DIR / "wave4_wsys_measurement_meta.json").read_text())
    alpha_json = json.loads((HW_DATA_DIR / "frostz_alpha_mag_perturbed.json").read_text())
    alpha_flux = [float(b["alpha_mag_flux"]) for b in alpha_json["scheme_5bin"]["full_dk0p01"]["bins"]]

    eng_lsx = ThreeByTwoEngine.create("lsx", cfg)
    eng_fr = ThreeByTwoEngine.create("frostz", cfg)
    eng_fr.lens_meta["alpha_mag"] = list(alpha_flux)

    masks_lsx = build_scale_cut_mask(eng_lsx.theta_arcmin, eng_lsx.lens_meta["z_means"], cfg, "eft_1loop")
    masks_fr = build_scale_cut_mask(eng_fr.theta_arcmin, eng_fr.lens_meta["z_means"], cfg, "eft_1loop")

    fid = cfg["fiducial_cosmology"]
    area_cs = float(cfg["survey"]["area_tomo_deg2"])
    area_5b = float(w4_meta["area_clean_5b_deg2"])
    n_5b = list(w4_meta["n_bar_arcmin2_5b"])

    cov_lsx = np.asarray(np.load(DATA_DIR / "covariances_lsx_w3.npz")["cov_total_full"], dtype=np.float64)
    cov_5b = compute_physical_covariance(
        eng_fr, fid["omega_m"], fid["S_8"], np.asarray(eng_fr.lens_meta["b1_fid"]),
        area_cs_deg2=area_cs, area_lens_deg2=area_5b, area_overlap_deg2=min(area_cs, area_5b),
        n_lens_arcmin2_override=n_5b, include_ssc=True, include_cng=True,
    )["cov_total"]

    log("=== 1. LSx & 5b_mlp baseline fits ===", t0)
    lsx_fid = run_converged_blinded_fit(eng_lsx, dv_lsx, masks_lsx, cov_lsx, cfg, rng, variant="fiducial", n_steps=16000)
    ref_om_lsx, ref_s8_lsx = float(lsx_fid["mean"][0]), float(lsx_fid["mean"][1])
    sig_om_lsx, sig_s8_lsx = float(lsx_fid["std"][0]), float(lsx_fid["std"][1])

    fr5_fid = run_converged_blinded_fit(eng_fr, dv_5b, masks_fr, cov_5b, cfg, rng, variant="fiducial", n_steps=12000)

    log("=== 2. n(z) calibration tests (sigma_dz_total fix, s_z stretch, nz_som_deep) ===", t0)
    _, _, dz_tot_sigs, st_tot_sigs = load_frostz_nz_variant("som_all")
    _, nz_deep, _, _ = load_frostz_nz_variant("som_deep")

    def eval_drop_l2_l5(eng_e, fid_r):
        all_t = {k: np.ones_like(v, dtype=bool) for k, v in masks_fr.items()}
        pnames_e, _, psig_e, _, _ = build_param_spec(eng_e, cfg, "fiducial")
        _, J_all, _, _, _, _, _ = build_fast_surrogate_and_fisher(
            eng_e, all_t, np.eye(cov_5b.shape[0]), fid_r["center"], pnames_e, psig_e, use_eft=True
        )
        piv = np.array([0.0 if not np.isfinite(psig_e[p]) else 1.0 / (psig_e[p] ** 2) for p in pnames_e])
        out_d = {}
        for sub in ("drop_L2", "drop_L5"):
            m_sub = make_subset_mask(masks_fr, sub, eng_e.theta_arcmin)
            r_sub = run_converged_blinded_fit(eng_e, dv_5b, m_sub, cov_5b, cfg, rng, variant="fiducial", max_gn=2, n_steps=8000, init_center=fid_r["center"])
            k_sub = make_keep_flat(m_sub)
            P_sub = np.linalg.inv(J_all[k_sub].T @ np.linalg.solve(cov_5b[np.ix_(k_sub, k_sub)], J_all[k_sub]) + np.diag(piv))
            sd = float(np.sqrt(max(float(P_sub[1, 1] - fid_r["P_cov"][1, 1]), 1e-8)))
            out_d[sub] = {
                "dS8_sigma_diff": round(float(r_sub["mean"][1] - fid_r["mean"][1]) / sd, 3),
                "dOm_vs_lsx": round(float(r_sub["mean"][0]) - ref_om_lsx, 4),
                "chi2_map": round(r_sub["chi2_map"], 2),
                "pte": round(r_sub["pte_analytic"], 4),
            }
        return out_d

    eng_dz = ThreeByTwoEngine.create("frostz", cfg)
    eng_dz.lens_meta["alpha_mag"] = list(alpha_flux)
    eng_dz.lens_meta["dz_sigma"] = list(dz_tot_sigs)
    r_dz = run_converged_blinded_fit(eng_dz, dv_5b, masks_fr, cov_5b, cfg, rng, variant="fiducial", n_steps=12000, init_center=fr5_fid["center"])
    drops_dz = eval_drop_l2_l5(eng_dz, r_dz)
    log(
        f"  [fix_sigma_dz_total] chi2={r_dz['chi2_map']:.1f}/{r_dz['dof_eff']:.1f} | "
        f"drop_L2={drops_dz['drop_L2']['dS8_sigma_diff']:+.2f}s, drop_L5={drops_dz['drop_L5']['dS8_sigma_diff']:+.2f}s | "
        f"dOm_vs_lsx={float(r_dz['mean'][0])-ref_om_lsx:+.4f}",
        t0,
    )

    r_st = run_stretch_fit(eng_dz, dv_5b, masks_fr, cov_5b, cfg, rng, st_tot_sigs, r_dz["center"], n_steps=14000, n_walkers=6)
    log(
        f"  [fix_dz_and_stretch] chi2={r_st['chi2_map']:.1f}/{r_st['dof_eff']:.1f} (p={r_st['pte']:.3f}) | "
        f"s_z={r_st['s_z_map']} | dOm_vs_lsx={float(r_st['mean'][0])-ref_om_lsx:+.4f}, "
        f"dS8_vs_lsx={float(r_st['mean'][1])-ref_s8_lsx:+.4f}",
        t0,
    )

    eng_deep = ThreeByTwoEngine.create("frostz", cfg)
    eng_deep.nz_l = nz_deep
    eng_deep.lens_meta["alpha_mag"] = list(alpha_flux)
    eng_deep.lens_meta["dz_sigma"] = list(dz_tot_sigs)
    r_deep = run_converged_blinded_fit(eng_deep, dv_5b, masks_fr, cov_5b, cfg, rng, variant="fiducial", n_steps=12000, init_center=fr5_fid["center"])
    drops_deep = eval_drop_l2_l5(eng_deep, r_deep)
    log(
        f"  [nz_som_deep] chi2={r_deep['chi2_map']:.1f}/{r_deep['dof_eff']:.1f} | "
        f"drop_L2={drops_deep['drop_L2']['dS8_sigma_diff']:+.2f}s, drop_L5={drops_deep['drop_L5']['dS8_sigma_diff']:+.2f}s | "
        f"dOm_vs_lsx={float(r_deep['mean'][0])-ref_om_lsx:+.4f}",
        t0,
    )

    log("=== 3. 14-tracer covariance conditioning audit & rhat_max < 1.01 MCMC ===", t0)
    joint_audit = analyze_14tracer_covariance(
        eng_lsx, eng_dz, dv_lsx, dv_5b, masks_lsx, masks_fr, cfg,
        n_fr_bar=n_5b, area_fr=area_5b,
        ref_om_lsx=ref_om_lsx, ref_s8_lsx=ref_s8_lsx,
        sig_om_lsx=sig_om_lsx, sig_s8_lsx=sig_s8_lsx,
        blind_id=stamp_5b["BLIND_ID"], rng=rng, t0_wall=t0,
    )

    out = {
        "blind_id": stamp_5b["BLIND_ID"],
        "blind_sha256": stamp_5b["BLIND_SHA256"],
        "nz_calibration_tests_5b": {
            "fix_sigma_dz_total": {
                "dz_sigma_used": dz_tot_sigs,
                "chi2_map": round(r_dz["chi2_map"], 2), "dof_eff": round(r_dz["dof_eff"], 1),
                "rchi2": round(r_dz["chi2_map"] / r_dz["dof_eff"], 3), "pte": round(r_dz["pte_analytic"], 4),
                "sigma_S8": round(float(r_dz["std"][1]), 4), "sigma_Om": round(float(r_dz["std"][0]), 4),
                "dS8_vs_lsx": round(float(r_dz["mean"][1]) - ref_s8_lsx, 4),
                "dOm_vs_lsx": round(float(r_dz["mean"][0]) - ref_om_lsx, 4),
                "dz_l_map": [round(float(r_dz["center"][f"dz_l_{k}"]), 4) for k in range(5)],
                "drops": drops_dz,
            },
            "fix_dz_and_stretch": {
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
            },
            "nz_som_deep": {
                "chi2_map": round(r_deep["chi2_map"], 2), "dof_eff": round(r_deep["dof_eff"], 1),
                "rchi2": round(r_deep["chi2_map"] / r_deep["dof_eff"], 3), "pte": round(r_deep["pte_analytic"], 4),
                "sigma_S8": round(float(r_deep["std"][1]), 4), "sigma_Om": round(float(r_deep["std"][0]), 4),
                "dS8_vs_lsx": round(float(r_deep["mean"][1]) - ref_s8_lsx, 4),
                "dOm_vs_lsx": round(float(r_deep["mean"][0]) - ref_om_lsx, 4),
                "drops": drops_deep,
            },
        },
        "joint_14tracer_cov_audit": joint_audit,
        "wall_time_s": round(time.time() - t0, 1),
    }
    (DATA_DIR / "wave5_joint_and_nz.json").write_text(json.dumps(out, indent=2))
    log(f"Saved {DATA_DIR / 'wave5_joint_and_nz.json'} in {time.time()-t0:.1f}s.", t0)


if __name__ == "__main__":
    main()
