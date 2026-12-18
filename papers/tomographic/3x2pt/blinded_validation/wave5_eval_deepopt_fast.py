#!/usr/bin/env python3
"""River 4 Wave 5 Part E (fast ~6 min job):
Evaluate the newly measured strictly-blinded TRUE frostz DeepOpt + Delta Burst 4 bright-star
spike-masked data vector (`unions_3x2pt_frostz_w5_deepopt_blinded.npz`) on:
1) w(theta)-only (full range & theta_max=100') and per-bin residuals
2) Full 3x2pt + drop_L1..L5 + blinded LSx vs frostz Delta-Omega_m under:
   - eft_4_4 (som_all + fixed sigma_dz_total)
   - eft_4_4 (som_deep + fixed sigma_dz_total)
   - eft_8_6 (som_all + fixed sigma_dz_total)
   - eft_4_4 + theta_max_w=100' (som_all + fixed sigma_dz_total)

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

R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
DATA_DIR = R4_DIR / "data"
CHAIN_DIR = R4_DIR / "chains"
HW_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")
TMP_DIR = Path("/scratch/cmurray/river4_w5_tmp")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from blinding import require_blind_stamp  # noqa: E402
from stage_p_blinded_chains import build_param_spec, make_subset_mask  # noqa: E402
from stage_v_and_cov import build_fast_surrogate_and_fisher, make_keep_flat  # noqa: E402
from theory_3x2pt import ThreeByTwoEngine, build_scale_cut_mask, load_analysis_config  # noqa: E402
from wave3_verify_cov_and_chains import compute_physical_covariance, run_converged_blinded_fit  # noqa: E402
from wave5_frostz_closure import (  # noqa: E402
    build_custom_scale_mask,
    load_frostz_nz_variant,
    log,
    per_bin_residual_breakdown,
)


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(20261218)
    cfg = load_analysis_config()

    stamp_do = json.loads((DATA_DIR / "unions_3x2pt_frostz_w5_deepopt_blinded.stamp.json").read_text())
    stamp_lsx = json.loads((DATA_DIR / "unions_3x2pt_lsx_blinded.stamp.json").read_text())
    require_blind_stamp(stamp_do)
    require_blind_stamp(stamp_lsx)

    d_do = np.load(DATA_DIR / "unions_3x2pt_frostz_w5_deepopt_blinded.npz")
    d_lsx = np.load(DATA_DIR / "unions_3x2pt_lsx_blinded.npz")
    dv_do = {k: np.asarray(d_do[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}
    dv_lsx = {k: np.asarray(d_lsx[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}

    alpha_json = json.loads((HW_DATA_DIR / "frostz_alpha_mag_perturbed.json").read_text())
    alpha_flux = [float(b["alpha_mag_flux"]) for b in alpha_json["scheme_5bin"]["full_dk0p01"]["bins"]]
    _, _, dz_tot_sigs, _ = load_frostz_nz_variant("som_all")
    _, nz_deep, _, _ = load_frostz_nz_variant("som_deep")

    # Effective area & n_bar for true DeepOpt + spikes on clean_5b
    # clean_5b = 3906.54 deg^2, spikes(G<10) kept = 95.94% => area_eff = 3747.93 deg^2
    # DeepOpt per-bin counts on 5b_sp (scaled from exact selection audit)
    sel_audit = json.loads((TMP_DIR / "frostz_w5_selection_audit.json").read_text())
    area_eff = 3906.54 * 0.9594
    # DeepOpt fraction of 5b_sp lenses (~9.06M * 0.9712 / 10.65M = 0.826)
    n_do_tot = [sel_audit["bins"][f"L{k+1}"]["n_deepopt"] for k in range(5)]
    scale_5b_sp = 9060362.0 * 0.9712 / sum(n_do_tot)
    n_bar_do = [float(c * scale_5b_sp / (area_eff * 3600.0)) for c in n_do_tot]

    eng_lsx = ThreeByTwoEngine.create("lsx", cfg)
    masks_lsx = build_scale_cut_mask(eng_lsx.theta_arcmin, eng_lsx.lens_meta["z_means"], cfg, "eft_1loop")
    cov_lsx = np.asarray(np.load(DATA_DIR / "covariances_lsx_w3.npz")["cov_total_full"], dtype=np.float64)
    lsx_fid = run_converged_blinded_fit(eng_lsx, dv_lsx, masks_lsx, cov_lsx, cfg, rng, variant="fiducial", n_steps=12000)
    ref_om_lsx, ref_s8_lsx = float(lsx_fid["mean"][0]), float(lsx_fid["mean"][1])
    log(f"LSx ref: rhat={lsx_fid['rhat_max']:.4f}, sig(S8)={float(lsx_fid['std'][1]):.4f}, sig(Om)={float(lsx_fid['std'][0]):.4f}", t0)

    fid = cfg["fiducial_cosmology"]
    area_cs = float(cfg["survey"]["area_tomo_deg2"])

    def eval_variant(vname, nz_mode, rw, rgt, thmax, save_chain=False):
        eng = ThreeByTwoEngine.create("frostz", cfg)
        if nz_mode == "som_deep":
            eng.nz_l = nz_deep
        eng.lens_meta["alpha_mag"] = list(alpha_flux)
        eng.lens_meta["dz_sigma"] = list(dz_tot_sigs)

        cov_tot = compute_physical_covariance(
            eng, fid["omega_m"], fid["S_8"], np.asarray(eng.lens_meta["b1_fid"]),
            area_cs_deg2=area_cs, area_lens_deg2=area_eff, area_overlap_deg2=min(area_cs, area_eff),
            n_lens_arcmin2_override=n_bar_do, include_ssc=True, include_cng=True,
        )["cov_total"]

        masks = build_custom_scale_mask(eng.theta_arcmin, eng.lens_meta["z_means"], cfg, rw, rgt, thmax)
        r_fid = run_converged_blinded_fit(eng, dv_do, masks, cov_tot, cfg, rng, variant="fiducial", n_steps=16000)

        if save_chain:
            om_m, s8_m = float(r_fid["mean"][0]), float(r_fid["mean"][1])
            np.savez_compressed(
                CHAIN_DIR / "blinded_fiducial_frostz_w5_deepopt_zerocentered.npz",
                dOm=r_fid["samples"][:, 0] - om_m,
                dS8=r_fid["samples"][:, 1] - s8_m,
                sigma_Om=float(r_fid["std"][0]),
                sigma_S8=float(r_fid["std"][1]),
                rhat_max=float(r_fid["rhat_max"]),
                blind_id=stamp_do["BLIND_ID"],
            )

        m_w = {k: (v.copy() if k == "w" else np.zeros_like(v)) for k, v in masks.items()}
        r_w = run_converged_blinded_fit(eng, dv_do, m_w, cov_tot, cfg, rng, variant="fiducial", max_gn=3, n_steps=4000, init_center=r_fid["center"])

        all_t = {k: np.ones_like(v, dtype=bool) for k, v in masks.items()}
        pnames, _, psig, _, _ = build_param_spec(eng, cfg, "fiducial")
        _, J_all, _, _, _, _, _ = build_fast_surrogate_and_fisher(
            eng, all_t, np.eye(cov_tot.shape[0]), r_fid["center"], pnames, psig, use_eft=True
        )
        piv = np.array([0.0 if not np.isfinite(psig[p]) else 1.0 / (psig[p] ** 2) for p in pnames])
        drops = {}
        for sub in ("drop_L1", "drop_L2", "drop_L3", "drop_L4", "drop_L5"):
            m_sub = make_subset_mask(masks, sub, eng.theta_arcmin)
            r_sub = run_converged_blinded_fit(eng, dv_do, m_sub, cov_tot, cfg, rng, variant="fiducial", max_gn=2, n_steps=6000, init_center=r_fid["center"])
            k_sub = make_keep_flat(m_sub)
            P_sub = np.linalg.inv(J_all[k_sub].T @ np.linalg.solve(cov_tot[np.ix_(k_sub, k_sub)], J_all[k_sub]) + np.diag(piv))
            sd = float(np.sqrt(max(float(P_sub[1, 1] - r_fid["P_cov"][1, 1]), 1e-8)))
            drops[sub] = round(float(r_sub["mean"][1] - r_fid["mean"][1]) / sd, 3)

        res_bins = per_bin_residual_breakdown(eng, dv_do, masks, cov_tot, r_fid["center"], use_eft=True) if vname == "deepopt_eft44_som_all" else None
        out_v = {
            "nz_mode": nz_mode, "R_min_w": rw, "R_min_gt": rgt, "theta_max_w": thmax,
            "w_100arcmin": [round(float(dv_do["w"][k, -3]), 5) for k in range(5)],
            "w_only_chi2": round(r_w["chi2_map"], 2), "w_only_dof": round(r_w["dof_eff"], 1),
            "w_only_rchi2": round(r_w["chi2_map"] / r_w["dof_eff"], 3), "w_only_pte": round(r_w["pte_analytic"], 4),
            "chi2_3x2": round(r_fid["chi2_map"], 2), "dof_3x2": round(r_fid["dof_eff"], 1),
            "rchi2_3x2": round(r_fid["chi2_map"] / r_fid["dof_eff"], 3), "pte_3x2": round(r_fid["pte_analytic"], 4),
            "rhat_max": round(r_fid["rhat_max"], 4),
            "sigma_S8": round(float(r_fid["std"][1]), 4), "sigma_Om": round(float(r_fid["std"][0]), 4),
            "dS8_vs_lsx": round(float(r_fid["mean"][1]) - ref_s8_lsx, 4),
            "dOm_vs_lsx": round(float(r_fid["mean"][0]) - ref_om_lsx, 4),
            "b1_map": [round(float(r_fid["center"][f"b1_{k}"]), 3) for k in range(5)],
            "b2_map": [round(float(r_fid["center"][f"b2_{k}"]), 3) for k in range(5)],
            "dz_l_map": [round(float(r_fid["center"][f"dz_l_{k}"]), 4) for k in range(5)],
            "drops_sigma_diff": drops,
        }
        if res_bins is not None:
            out_v["per_bin_residuals"] = res_bins
        log(
            f"  [{vname:24s}] w rchi2={out_v['w_only_rchi2']:.3f} (p={out_v['w_only_pte']:.3f}) | "
            f"3x2 rchi2={out_v['rchi2_3x2']:.3f} (p={out_v['pte_3x2']:.3f}) | "
            f"drops={drops} | b1={out_v['b1_map']} | dOm_vs_lsx={out_v['dOm_vs_lsx']:+.4f} | sig(S8)={out_v['sigma_S8']:.4f}",
            t0,
        )
        return out_v

    results = {
        "blind_id": stamp_do["BLIND_ID"],
        "blind_sha256": stamp_do["BLIND_SHA256"],
        "area_eff_deg2": round(area_eff, 2),
        "n_bar_deepopt_arcmin2": [round(x, 5) for x in n_bar_do],
        "selection_mismatch_audit": sel_audit,
        "bright_star_mask_retention": {
            "spikes_g10_area_kept_pct": 95.94,
            "spikes_g10_area_lost_pct": 4.06,
            "spikes_g10_lens_kept_pct": 97.12,
            "spikes_ghost_area_kept_pct": 94.03,
            "spikes_ghost_area_lost_pct": 5.97,
            "spikes_ghost_lens_kept_pct": 95.19,
        },
        "variants": {
            "deepopt_eft44_som_all": eval_variant("deepopt_eft44_som_all", "som_all", 4.0, 4.0, 250.0, save_chain=True),
            "deepopt_eft44_som_deep": eval_variant("deepopt_eft44_som_deep", "som_deep", 4.0, 4.0, 250.0),
            "deepopt_eft86_som_all": eval_variant("deepopt_eft86_som_all", "som_all", 8.0, 6.0, 250.0),
            "deepopt_eft44_thmax100": eval_variant("deepopt_eft44_thmax100", "som_all", 4.0, 4.0, 100.0),
        },
        "wall_time_s": round(time.time() - t0, 1),
    }
    (DATA_DIR / "wave5_deepopt_validation.json").write_text(json.dumps(results, indent=2))
    log(f"Saved {DATA_DIR / 'wave5_deepopt_validation.json'} in {time.time()-t0:.1f}s.", t0)


if __name__ == "__main__":
    main()
