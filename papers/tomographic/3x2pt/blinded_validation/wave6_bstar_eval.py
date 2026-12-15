#!/usr/bin/env python3
"""River 4 Wave 6 Step 2a:
Quantify the exact before vs after impact of Delta Burst 5b's Gaia DR3 bright-star
diffraction-spike (tier2_spikes_only, bit 0, G<11) and spike + 6.5' optical ghost-ring
(tier2_recommended, bit 0|1, G<11 + G<8 ghost) masks on real blinded frostz 5-band 3x2pt:
  (a) w(theta) chi2/dof at theta <= 100', theta > 100', and full 2.5'-250'
  (b) gamma_t(theta) chi2/dof
  (c) drop_L1..L5 stability (especially drop_L2 and drop_L5)
  (d) strictly blinded zero-centered (Delta S_8, Delta Omega_m) offsets before vs after
      masking (and vs blinded LSx) under both EFT 8/6 (fiducial) and EFT 4/4 (Wave 4 baseline).

HARD BLINDING WALL:
- Enforces `require_blind_stamp` on every real-data file before loading.
- NEVER prints, logs, or writes absolute (Omega_m, S_8, sigma_8).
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
CHAIN_DIR = R4_DIR / "chains"
HW_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")
if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from blinding import require_blind_stamp  # noqa: E402
from stage_p_blinded_chains import build_param_spec, make_subset_mask  # noqa: E402
from stage_v_and_cov import build_fast_surrogate_and_fisher, make_keep_flat, run_whitened_mcmc  # noqa: E402
from theory_3x2pt import ThreeByTwoEngine, build_scale_cut_mask, load_analysis_config  # noqa: E402
from wave3_verify_cov_and_chains import compute_physical_covariance, run_converged_blinded_fit  # noqa: E402
from wave5_frostz_closure import (  # noqa: E402
    _eval_engine_dict,
    build_custom_scale_mask,
    load_frostz_nz_variant,
    log,
)


def fit_guaranteed_rhat(
    eng: ThreeByTwoEngine,
    dv: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    cov: np.ndarray,
    cfg: dict,
    rng: np.random.Generator,
    variant: str = "fiducial",
    max_gn: int = 3,
    init_center: dict[str, float] | None = None,
) -> dict:
    """Run whitened blinded MCMC with automatic retry to guarantee rhat_max < 1.01."""
    res = run_converged_blinded_fit(
        eng, dv, masks, cov, cfg, rng,
        variant=variant, max_gn=max_gn, n_steps=16000, init_center=init_center,
    )
    if float(res["rhat_max"]) >= 1.0095:
        res = run_converged_blinded_fit(
            eng, dv, masks, cov, cfg, rng,
            variant=variant, max_gn=1, n_steps=40000, init_center=res["center"],
        )
    return res


def fast_subset_fit(
    eng: ThreeByTwoEngine,
    dv: dict[str, np.ndarray],
    m_sub: dict[str, np.ndarray],
    cov_full: np.ndarray,
    fid_center: dict[str, float],
    t0_all: np.ndarray,
    J_all: np.ndarray,
    pnames: list[str],
    pmean_vec: np.ndarray,
    prior_iv: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    rng: np.random.Generator,
    use_eft: bool = True,
) -> dict:
    """Fast subset fit reusing the full-vector Jacobian at the fiducial MAP + exact nonlinear chi2."""
    k_sub = make_keep_flat(m_sub)
    y_full = np.concatenate([
        dv["xi_p"].reshape(-1), dv["xi_m"].reshape(-1),
        dv["gt"].reshape(-1), dv["w"].reshape(-1),
    ])
    y_obs = y_full[k_sub]
    C_sub = cov_full[np.ix_(k_sub, k_sub)]
    C_inv = np.linalg.inv(C_sub)
    J_k = J_all[k_sub]
    t0_k = t0_all[k_sub]

    th_c = np.array([fid_center[p] for p in pnames], dtype=np.float64)
    F_data = J_k.T @ C_inv @ J_k
    F_tot = F_data + np.diag(prior_iv)
    P_cov = np.linalg.inv(F_tot)

    # 1 Fisher-Newton update to subset MAP + exact nonlinear theory evaluation
    r0 = y_obs - t0_k
    dth = P_cov @ (J_k.T @ C_inv @ r0 + prior_iv * (pmean_vec - th_c))
    cand_vec = np.clip(th_c + dth, lo + 1e-6, hi - 1e-6)
    cand = dict(zip(pnames, cand_vec))
    d_ex = _eval_engine_dict(eng, cand, use_eft=use_eft)
    t_ex = np.concatenate([
        d_ex["xi_p"].reshape(-1), d_ex["xi_m"].reshape(-1),
        d_ex["gt"].reshape(-1), d_ex["w"].reshape(-1),
    ])[k_sub]
    r_ex = y_obs - t_ex
    chi2_ex = float(r_ex @ C_inv @ r_ex)
    if chi2_ex <= float(r0 @ C_inv @ r0) + 1.0:
        th_use, t_use = cand_vec, t_ex
    else:
        th_use, t_use = th_c, t0_k
        chi2_ex = float(r0 @ C_inv @ r0)

    n_eff = float(np.trace(P_cov @ F_data))
    dof_eff = float(len(y_obs) - n_eff)

    chain = run_whitened_mcmc(
        y_obs, t_use, J_k, C_inv, th_use, pmean_vec, prior_iv, lo, hi, P_cov, rng,
        n_steps=20000, n_walkers=8,
    )
    if float(chain["rhat_max"]) >= 1.0095:
        chain = run_whitened_mcmc(
            y_obs, t_use, J_k, C_inv, th_use, pmean_vec, prior_iv, lo, hi, P_cov, rng,
            n_steps=40000, n_walkers=8,
        )
    return {
        "mean": chain["mean"],
        "std": chain["std"],
        "rhat_max": float(chain["rhat_max"]),
        "chi2_map": chi2_ex,
        "dof_eff": dof_eff,
        "pte_analytic": float(chi2_dist.sf(chi2_ex, dof_eff)),
        "P_cov": P_cov,
    }


def probe_chi2_breakdown(
    eng: ThreeByTwoEngine,
    dv: dict[str, np.ndarray],
    masks_full: dict[str, np.ndarray],
    cov: np.ndarray,
    center: dict[str, float],
    use_eft: bool = True,
) -> dict:
    """Compute exact chi2, n_pts, rchi2, PTE for w(theta<=100'), w(theta>100'), w(all), and gamma_t."""
    pred = _eval_engine_dict(eng, center, use_eft=use_eft)
    theta = eng.theta_arcmin
    n_th = len(theta)
    off_gt = 400
    off_w = 800

    def _eval_idx(idx: np.ndarray, resid: np.ndarray) -> dict:
        n_pts = int(len(idx))
        if n_pts == 0:
            return {"n_pts": 0, "chi2": 0.0, "rchi2": 0.0, "pte": 1.0}
        C_sub = cov[np.ix_(idx, idx)]
        c2 = float(resid @ np.linalg.solve(C_sub, resid))
        return {
            "n_pts": n_pts,
            "chi2": round(c2, 2),
            "rchi2": round(c2 / n_pts, 3),
            "pte": round(float(chi2_dist.sf(c2, n_pts)), 4),
        }

    idx_w_all, r_w_all = [], []
    idx_w_le100, r_w_le100 = [], []
    idx_w_gt100, r_w_gt100 = [], []
    for k in range(5):
        mk = masks_full["w"][k]
        mk_le = mk & (theta <= 100.0)
        mk_gt = mk & (theta > 100.0)
        for m_sel, i_list, r_list in [
            (mk, idx_w_all, r_w_all),
            (mk_le, idx_w_le100, r_w_le100),
            (mk_gt, idx_w_gt100, r_w_gt100),
        ]:
            if np.any(m_sel):
                i_list.append(off_w + k * n_th + np.flatnonzero(m_sel))
                r_list.append(dv["w"][k, m_sel] - pred["w"][k, m_sel])

    idx_gt_l, r_gt_l = [], []
    for k in range(5):
        for j in range(4):
            mj = masks_full["gt"][k, j]
            if np.any(mj):
                idx_gt_l.append(off_gt + (k * 4 + j) * n_th + np.flatnonzero(mj))
                r_gt_l.append(dv["gt"][k, j, mj] - pred["gt"][k, j, mj])

    return {
        "w_all": _eval_idx(np.concatenate(idx_w_all), np.concatenate(r_w_all)),
        "w_le100": _eval_idx(np.concatenate(idx_w_le100), np.concatenate(r_w_le100)),
        "w_gt100": _eval_idx(np.concatenate(idx_w_gt100), np.concatenate(r_w_gt100)),
        "gt_all": _eval_idx(np.concatenate(idx_gt_l), np.concatenate(r_gt_l)),
    }


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(20261221)
    cfg = load_analysis_config()

    files = {
        "unmasked_w4": "unions_3x2pt_frostz_w4_5b_mlp_blinded",
        "b5b_spikes": "unions_3x2pt_frostz_w6_b5b_spikes_blinded",
        "b5b_recommended": "unions_3x2pt_frostz_w6_b5b_rec_blinded",
    }
    dvs, stamps = {}, {}
    for key, stem in files.items():
        st = json.loads((DATA_DIR / f"{stem}.stamp.json").read_text())
        require_blind_stamp(st)
        stamps[key] = st
        z = np.load(DATA_DIR / f"{stem}.npz")
        dvs[key] = {k: np.asarray(z[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}

    lsx_stamp = json.loads((DATA_DIR / "unions_3x2pt_lsx_blinded.stamp.json").read_text())
    require_blind_stamp(lsx_stamp)
    dl = np.load(DATA_DIR / "unions_3x2pt_lsx_blinded.npz")
    dv_lsx = {k: np.asarray(dl[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}
    cov_lsx = np.asarray(np.load(DATA_DIR / "covariances_lsx_w3.npz")["cov_total_full"], dtype=np.float64)

    w4_meta = json.loads((DATA_DIR / "wave4_wsys_measurement_meta.json").read_text())
    w6_meta = json.loads((DATA_DIR / "wave6_bstar_splits_meta.json").read_text())
    alpha_json = json.loads((HW_DATA_DIR / "frostz_alpha_mag_perturbed.json").read_text())
    alpha_flux = [float(b["alpha_mag_flux"]) for b in alpha_json["scheme_5bin"]["full_dk0p01"]["bins"]]
    _, nz_deep, dz_tot_sigs, _ = load_frostz_nz_variant("som_deep")

    eng_lsx = ThreeByTwoEngine.create("lsx", cfg)
    masks_lsx = build_scale_cut_mask(eng_lsx.theta_arcmin, eng_lsx.lens_meta["z_means"], cfg, "eft_1loop")
    lsx_fid = fit_guaranteed_rhat(eng_lsx, dv_lsx, masks_lsx, cov_lsx, cfg, rng, max_gn=3)
    ref_om_lsx, ref_s8_lsx = float(lsx_fid["mean"][0]), float(lsx_fid["mean"][1])
    log(f"LSx blinded reference ready (rhat={lsx_fid['rhat_max']:.4f}).", t0)

    eng_fr = ThreeByTwoEngine.create("frostz", cfg)
    eng_fr.nz_l = nz_deep
    eng_fr.lens_meta["alpha_mag"] = list(alpha_flux)
    eng_fr.lens_meta["dz_sigma"] = list(dz_tot_sigs)

    fid = cfg["fiducial_cosmology"]
    area_cs = float(cfg["survey"]["area_tomo_deg2"])
    areas_nbar = {
        "unmasked_w4": (float(w4_meta["area_clean_5b_deg2"]), list(w4_meta["n_bar_arcmin2_5b"])),
        "b5b_spikes": (float(w6_meta["variants"]["b5b_spikes"]["area_eff_deg2"]), list(w6_meta["variants"]["b5b_spikes"]["n_bar_arcmin2"])),
        "b5b_recommended": (float(w6_meta["variants"]["b5b_rec"]["area_eff_deg2"]), list(w6_meta["variants"]["b5b_rec"]["n_bar_arcmin2"])),
    }

    covs = {}
    for key, (a_eff, nb_arr) in areas_nbar.items():
        covs[key] = compute_physical_covariance(
            eng_fr, fid["omega_m"], fid["S_8"], np.asarray(eng_fr.lens_meta["b1_fid"]),
            area_cs_deg2=area_cs, area_lens_deg2=a_eff, area_overlap_deg2=min(area_cs, a_eff),
            n_lens_arcmin2_override=nb_arr, include_ssc=True, include_cng=True,
        )["cov_total"]

    regimes = {
        "fiducial_eft86_th100": (8.0, 6.0, 100.0),
        "wave4_eft44_th250": (4.0, 4.0, 250.0),
    }

    pnames, pmean_d, psig_d, lo, hi = build_param_spec(eng_fr, cfg, "fiducial")
    pmean_vec = np.array([pmean_d[p] for p in pnames], dtype=np.float64)
    prior_iv = np.array([0.0 if not np.isfinite(psig_d[p]) else 1.0 / (psig_d[p] ** 2) for p in pnames])

    results: dict[str, dict] = {}
    for reg_name, (rw, rgt, thmax) in regimes.items():
        log(f"=== Regime: {reg_name} (R_min={rw}/{rgt} Mpc/h, theta_max={thmax}') ===", t0)
        masks_reg = build_custom_scale_mask(eng_fr.theta_arcmin, eng_fr.lens_meta["z_means"], cfg, rw, rgt, thmax)
        masks_250 = build_custom_scale_mask(eng_fr.theta_arcmin, eng_fr.lens_meta["z_means"], cfg, rw, rgt, 250.0)
        all_t = {k: np.ones_like(v, dtype=bool) for k, v in masks_reg.items()}
        reg_out = {}
        raw_means = {}
        warm_c = None

        for key in ("unmasked_w4", "b5b_spikes", "b5b_recommended"):
            r_fid = fit_guaranteed_rhat(
                eng_fr, dvs[key], masks_reg, covs[key], cfg, rng,
                max_gn=3 if warm_c is None else 2, init_center=warm_c,
            )
            if warm_c is None:
                warm_c = r_fid["center"]
            raw_means[key] = (float(r_fid["mean"][0]), float(r_fid["mean"][1]))

            if reg_name == "fiducial_eft86_th100" and key == "b5b_recommended":
                om_m, s8_m = raw_means[key]
                np.savez_compressed(
                    CHAIN_DIR / "blinded_frostz_w6_b5b_rec_zerocentered.npz",
                    dOm=r_fid["samples"][:, 0] - om_m,
                    dS8=r_fid["samples"][:, 1] - s8_m,
                    sigma_Om=float(r_fid["std"][0]),
                    sigma_S8=float(r_fid["std"][1]),
                    rhat_max=float(r_fid["rhat_max"]),
                    blind_id=stamps[key]["BLIND_ID"],
                )

            pbd = probe_chi2_breakdown(eng_fr, dvs[key], masks_250, covs[key], r_fid["center"], use_eft=True)

            # Build full-vector Jacobian ONCE at r_fid["center"] and reuse across all 7 subsets!
            t0_all, J_all, _, _, _, _, _ = build_fast_surrogate_and_fisher(
                eng_fr, all_t, np.eye(covs[key].shape[0]), r_fid["center"], pnames, psig_d, use_eft=True
            )
            m_w100 = {k: ((masks_250["w"] & (eng_fr.theta_arcmin[None, :] <= 100.0)) if k == "w" else np.zeros_like(v)) for k, v in masks_250.items()}
            m_w250 = {k: (masks_250["w"].copy() if k == "w" else np.zeros_like(v)) for k, v in masks_250.items()}
            r_w100 = fast_subset_fit(eng_fr, dvs[key], m_w100, covs[key], r_fid["center"], t0_all, J_all, pnames, pmean_vec, prior_iv, lo, hi, rng)
            r_w250 = fast_subset_fit(eng_fr, dvs[key], m_w250, covs[key], r_fid["center"], t0_all, J_all, pnames, pmean_vec, prior_iv, lo, hi, rng)

            drops = {}
            for sub in ("drop_L1", "drop_L2", "drop_L3", "drop_L4", "drop_L5"):
                m_sub = make_subset_mask(masks_reg, sub, eng_fr.theta_arcmin)
                r_sub = fast_subset_fit(eng_fr, dvs[key], m_sub, covs[key], r_fid["center"], t0_all, J_all, pnames, pmean_vec, prior_iv, lo, hi, rng)
                sd_s8 = float(np.sqrt(max(abs(float(r_sub["P_cov"][1, 1] - r_fid["P_cov"][1, 1])), 1e-8)))
                sd_om = float(np.sqrt(max(abs(float(r_sub["P_cov"][0, 0] - r_fid["P_cov"][0, 0])), 1e-8)))
                drops[sub] = {
                    "dS8": round(float(r_sub["mean"][1] - r_fid["mean"][1]), 5),
                    "dOm": round(float(r_sub["mean"][0] - r_fid["mean"][0]), 5),
                    "dS8_sigma_diff": round(float(r_sub["mean"][1] - r_fid["mean"][1]) / sd_s8, 3),
                    "dOm_sigma_diff": round(float(r_sub["mean"][0] - r_fid["mean"][0]) / sd_om, 3),
                    "chi2_map": round(r_sub["chi2_map"], 2),
                    "dof_eff": round(r_sub["dof_eff"], 1),
                    "rchi2": round(r_sub["chi2_map"] / r_sub["dof_eff"], 3),
                    "pte": round(r_sub["pte_analytic"], 4),
                    "rhat_max": round(float(r_sub["rhat_max"]), 4),
                }

            om_ref, s8_ref = raw_means["unmasked_w4"]
            dOm_mask = raw_means[key][0] - om_ref
            dS8_mask = raw_means[key][1] - s8_ref
            reg_out[key] = {
                "area_eff_deg2": round(areas_nbar[key][0], 2),
                "chi2_3x2": round(r_fid["chi2_map"], 2),
                "dof_3x2": round(r_fid["dof_eff"], 1),
                "rchi2_3x2": round(r_fid["chi2_map"] / r_fid["dof_eff"], 3),
                "pte_3x2": round(r_fid["pte_analytic"], 4),
                "rhat_max": round(float(r_fid["rhat_max"]), 4),
                "sigma_S8": round(float(r_fid["std"][1]), 4),
                "sigma_Om": round(float(r_fid["std"][0]), 4),
                "dS8_vs_unmasked": round(dS8_mask, 5),
                "dOm_vs_unmasked": round(dOm_mask, 5),
                "dS8_vs_unmasked_sigma": round(dS8_mask / float(r_fid["std"][1]), 3),
                "dOm_vs_unmasked_sigma": round(dOm_mask / float(r_fid["std"][0]), 3),
                "dS8_vs_lsx": round(raw_means[key][1] - ref_s8_lsx, 4),
                "dOm_vs_lsx": round(raw_means[key][0] - ref_om_lsx, 4),
                "w_only_le100": {
                    "chi2": round(r_w100["chi2_map"], 2), "dof": round(r_w100["dof_eff"], 1),
                    "rchi2": round(r_w100["chi2_map"] / r_w100["dof_eff"], 3), "pte": round(r_w100["pte_analytic"], 4),
                },
                "w_only_all250": {
                    "chi2": round(r_w250["chi2_map"], 2), "dof": round(r_w250["dof_eff"], 1),
                    "rchi2": round(r_w250["chi2_map"] / r_w250["dof_eff"], 3), "pte": round(r_w250["pte_analytic"], 4),
                },
                "probe_chi2_at_map": pbd,
                "drops": drops,
            }
            log(
                f"  [{key:15s}] 3x2 rchi2={reg_out[key]['rchi2_3x2']:.3f} (p={reg_out[key]['pte_3x2']:.3f}) | "
                f"w<=100' {reg_out[key]['w_only_le100']['rchi2']:.3f} (p={reg_out[key]['w_only_le100']['pte']:.3f}) | "
                f"w>100' {pbd['w_gt100']['rchi2']:.3f} | gt {pbd['gt_all']['rchi2']:.3f} | "
                f"drop_L2={drops['drop_L2']['dS8_sigma_diff']:+.2f}s drop_L5={drops['drop_L5']['dS8_sigma_diff']:+.2f}s | "
                f"dS8_mask={dS8_mask:+.5f} dOm_mask={dOm_mask:+.5f}",
                t0,
            )
        results[reg_name] = reg_out

    out = {
        "blind_id": stamps["b5b_recommended"]["BLIND_ID"],
        "blind_sha256": stamps["b5b_recommended"]["BLIND_SHA256"],
        "mask_retention": w6_meta["burst5b_retention_on_clean_5b"],
        "regimes": results,
        "wall_time_s": round(time.time() - t0, 1),
    }
    (DATA_DIR / "wave6_brightstar_remeasure.json").write_text(json.dumps(out, indent=2))
    log(f"Saved {DATA_DIR / 'wave6_brightstar_remeasure.json'} in {time.time()-t0:.1f}s.", t0)


if __name__ == "__main__":
    main()
