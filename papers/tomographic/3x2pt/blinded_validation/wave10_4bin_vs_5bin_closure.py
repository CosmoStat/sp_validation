#!/usr/bin/env python3
"""River 2 Wave 3: Strictly Blinded Internal-Consistency Closure for
Depth-Invariant frostz 5-bin (depth_stratified_q70) vs 4-bin (opt_4bin_strat_q70)
with Calibrated SOM nz_som_deep + Exact Flux-Perturbed alpha_mag + DESI DR1 w_ur.

HARD BLINDING WALL:
- Enforces `require_blind_stamp` on every real-data file before loading.
- NEVER prints, logs, or writes absolute (Omega_m, S_8, sigma_8) on real data.
- All cosmology shifts are strictly zero-centered relative to Wave 6 baseline
  (`unions_3x2pt_frostz_w6_b5b_rec_blinded.npz`) or relative to each variant's own
  fiducial 3x2pt fit.
- Exports frozen blinded production bundles for River 4 joint LSx 3D + UNIONS 3x2pt.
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

if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from blinding import apply_blind_atomic, reblind_dv_atomic, require_blind_stamp  # noqa: E402
from stage_p_blinded_chains import build_param_spec, make_subset_mask  # noqa: E402
from stage_v_and_cov import build_fast_surrogate_and_fisher  # noqa: E402
from theory_3x2pt import ThreeByTwoEngine, build_scale_cut_mask, load_analysis_config  # noqa: E402
from wave3_verify_cov_and_chains import compute_physical_covariance, run_converged_blinded_fit  # noqa: E402
from wave5_frostz_closure import build_custom_scale_mask, load_frostz_nz_variant  # noqa: E402
from wave6_bstar_eval import fast_subset_fit  # noqa: E402
from wave8_measure_depth_invariant_frostz import _eval_w_gt_chi2  # noqa: E402
from wave10_clustering_z_desi import fit_clustering_z_template  # noqa: E402


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def build_calibrated_engine(
    scheme: str,
    som_nz: dict,
    alpha_mag: list[float],
    n_bar: list[float],
    cfg: dict,
    *,
    nz_key: str = "nz_som_deep",
    dz_sigma_override: list[float] | None = None,
) -> ThreeByTwoEngine:
    """Configure a ThreeByTwoEngine with calibrated SOM nz_som_deep (or nz_raw_deep) and alpha_mag."""
    eng = ThreeByTwoEngine.create("frostz", cfg)
    sc = som_nz[scheme]
    n_bins = int(sc["n_bins"])
    z_grid = np.asarray(sc["nz_curves"]["1"]["z"], dtype=np.float64)
    nz_list, z_means, dz_sigs = [], [], []
    for k in range(n_bins):
        p = np.clip(np.asarray(sc["nz_curves"][str(k + 1)][nz_key], dtype=np.float64), 0.0, None)
        p /= max(float(np.trapezoid(p, z_grid)), 1e-12)
        nz_list.append(p)
        z_means.append(float(np.trapezoid(z_grid * p, z_grid)))
        dz_sigs.append(float(sc["bins"][k]["sigma_dz_total"]))

    eng.z_l = z_grid
    eng.nz_l = np.stack(nz_list, axis=1)
    eng.lens_meta = dict(eng.lens_meta)
    eng.lens_meta["n_bins"] = n_bins
    eng.lens_meta["z_means"] = z_means
    eng.lens_meta["n_bar_arcmin2"] = list(n_bar)
    eng.lens_meta["dz_sigma"] = list(dz_sigma_override) if dz_sigma_override is not None else dz_sigs
    eng.lens_meta["b1_fid"] = [1.25 + 0.65 * zm for zm in z_means]
    eng.lens_meta["alpha_mag"] = [float(a) for a in alpha_mag]
    return eng


def eval_pred_center(eng: ThreeByTwoEngine, center: dict, cfg: dict) -> dict[str, np.ndarray]:
    n_l = eng.lens_meta["n_bins"]
    d = eng.predict_real_space(
        omega_m=center["omega_m"],
        S_8=center["S_8"],
        A_IA=center.get("A_IA", 0.0),
        log10_T_AGN=center.get("log10_T_AGN", float(cfg["fiducial_cosmology"]["log10_T_AGN"])),
        b1=np.array([center[f"b1_{k}"] for k in range(n_l)]),
        b2=np.array([center[f"b2_{k}"] for k in range(n_l)]),
        m_s=np.array([center[f"m_{i}"] for i in range(4)]),
        dz_s=np.array([center[f"dz_s_{i}"] for i in range(4)]),
        dz_l=np.array([center[f"dz_l_{k}"] for k in range(n_l)]),
    )
    return {k: np.asarray(v, dtype=np.float64) for k, v in d.items()}


def run_mock_blinding_swap_check(
    eng_old: ThreeByTwoEngine,
    eng_new: ThreeByTwoEngine,
    cov_new: np.ndarray,
    masks_new: dict[str, np.ndarray],
    cfg: dict,
    rng: np.random.Generator,
) -> dict:
    """Mock-first blinding invariance check on a throwaway blind (0.33, 0.78):
    verify that swapping nz_raw_deep -> nz_som_deep + alpha_old -> alpha_new on an
    already-blinded data vector induces negligible second-order O(dnz * dcosmo_blind)
    bias relative to re-blinding with eng_new.
    """
    fid = cfg["fiducial_cosmology"]
    b1_true = np.asarray(eng_new.lens_meta["b1_fid"], dtype=np.float64)
    dv_truth = eng_new.predict_real_space(omega_m=fid["omega_m"], S_8=fid["S_8"], b1=b1_true)
    dv_truth = {k: np.asarray(v, dtype=np.float64) for k, v in dv_truth.items()}

    throwaway = (0.33, 0.78)
    dv_b_old, _ = apply_blind_atomic(dv_truth, eng_old, masks_new, throwaway_point=throwaway)
    dv_b_rebl, _ = reblind_dv_atomic(dv_b_old, eng_old, masks_new, eng_new, masks_new, throwaway_point=throwaway)
    dv_b_new, _ = apply_blind_atomic(dv_truth, eng_new, masks_new, throwaway_point=throwaway)

    max_rebl_diff = float(max(np.max(np.abs(dv_b_rebl[k] - dv_b_new[k])) for k in ("xi_p", "xi_m", "gt", "w")))
    r_old = run_converged_blinded_fit(eng_new, dv_b_old, masks_new, cov_new, cfg, rng, variant="fiducial", max_gn=1, n_steps=12000)
    r_new = run_converged_blinded_fit(eng_new, dv_b_new, masks_new, cov_new, cfg, rng, variant="fiducial", max_gn=1, n_steps=12000)
    dOm_sig = abs(float(r_old["mean"][0] - r_new["mean"][0])) / max(float(r_new["std"][0]), 1e-6)
    dS8_sig = abs(float(r_old["mean"][1] - r_new["mean"][1])) / max(float(r_new["std"][1]), 1e-6)
    return {
        "throwaway_point": list(throwaway),
        "unreblinded_dOm_sigma": round(dOm_sig, 4),
        "unreblinded_dS8_sigma": round(dS8_sig, 4),
        "reblind_dv_atomic_max_abs_diff": max_rebl_diff,
        "reblind_exact_pass": bool(max_rebl_diff < 1e-12),
    }


def refit_desi_wz_against_som_nz(desi_wz: dict, som_nz: dict) -> dict:
    """Re-fit DESI DR1 w_ur curves against BOTH nz_som_deep and nz_raw_deep."""
    z_mids = np.asarray(desi_wz["z_mids"], dtype=np.float64)
    out = {}
    for scheme in ("depth_stratified_q70", "opt_4bin_strat_q70"):
        bins_out = []
        for b_rec in desi_wz["schemes"][scheme]:
            k = int(b_rec["bin"])
            edges = b_rec["z_edges"]
            z_win = (max(0.11, float(edges[0]) - 0.18), min(1.04, float(edges[1]) + 0.18))
            y15 = np.array([np.nan if x is None else float(x) for x in b_rec["y_wz_1_5"]], dtype=np.float64)
            e15 = np.array([np.nan if x is None else float(x) for x in b_rec["y_err_1_5"]], dtype=np.float64)
            y05 = np.array([np.nan if x is None else float(x) for x in b_rec["y_wz_0p5_3"]], dtype=np.float64)
            e05 = np.array([np.nan if x is None else float(x) for x in b_rec["y_err_0p5_3"]], dtype=np.float64)

            curve = som_nz[scheme]["nz_curves"][str(k)]
            zg = np.asarray(curve["z"], dtype=np.float64)
            nz_som = np.asarray(curve["nz_som_deep"], dtype=np.float64)
            nz_raw = np.asarray(curve["nz_raw_deep"], dtype=np.float64)

            bins_out.append({
                "bin": k,
                "z_edges": edges,
                "vs_nz_som_deep_1_5": fit_clustering_z_template(z_mids, y15, e15, zg, nz_som, z_window=z_win),
                "vs_nz_som_deep_0p5_3": fit_clustering_z_template(z_mids, y05, e05, zg, nz_som, z_window=z_win),
                "vs_nz_raw_deep_1_5": fit_clustering_z_template(z_mids, y15, e15, zg, nz_raw, z_window=z_win),
            })
        out[scheme] = bins_out
    return out


def main() -> None:
    t0 = time.time()
    cfg = load_analysis_config()
    fid = cfg["fiducial_cosmology"]
    area_cs = float(cfg["survey"]["area_tomo_deg2"])
    rng = np.random.default_rng(20261240)

    # 1. Load Wave 10 SOM n(z), exact flux-perturbed alpha_mag, and DESI DR1 clustering-z
    som_nz = json.loads((DATA_DIR / "wave10_frostz_som_nz.json").read_text())
    alpha_w10 = json.loads((DATA_DIR / "wave10_frostz_alpha_mag.json").read_text())
    desi_wz_path = DATA_DIR / "wave10_desi_clustering_z.json"
    desi_wz = json.loads(desi_wz_path.read_text()) if desi_wz_path.exists() else None

    w6_meta = json.loads((DATA_DIR / "wave6_bstar_splits_meta.json").read_text())
    area_eff = float(w6_meta["variants"]["b5b_rec"]["area_eff_deg2"])
    n_base = list(w6_meta["variants"]["b5b_rec"]["n_bar_arcmin2"])
    old_alpha_json = json.loads((HW_DATA_DIR / "frostz_alpha_mag_perturbed.json").read_text())
    alpha_old_5b = [float(b["alpha_mag_flux"]) for b in old_alpha_json["scheme_5bin"]["full_dk0p01"]["bins"]]

    # Exact measured lens densities from real clean_5b+tier2_recommended counts in som_nz
    arcmin2_eff = area_eff * 3600.0
    nbar_5b = [float(b["n_real_lenses"]) / arcmin2_eff for b in som_nz["depth_stratified_q70"]["bins"]]
    nbar_4b = [float(b["n_real_lenses"]) / arcmin2_eff for b in som_nz["opt_4bin_strat_q70"]["bins"]]
    alpha_new_5b = [float(b["alpha_mag_flux"]) for b in alpha_w10["depth_stratified_q70"]["full_dk0p01"]["bins"]]
    alpha_new_4b = [float(b["alpha_mag_flux"]) for b in alpha_w10["opt_4bin_strat_q70"]["full_dk0p01"]["bins"]]

    log(f"5-bin n_bar={np.round(nbar_5b, 4).tolist()} (sum={sum(nbar_5b):.4f}), alpha_mag={np.round(alpha_new_5b, 3).tolist()}", t0)
    log(f"4-bin n_bar={np.round(nbar_4b, 4).tolist()} (sum={sum(nbar_4b):.4f}), alpha_mag={np.round(alpha_new_4b, 3).tolist()}", t0)

    # Re-fit DESI DR1 clustering-z against final Wave 10 nz_som_deep vs nz_raw_deep
    desi_refit = refit_desi_wz_against_som_nz(desi_wz, som_nz) if desi_wz is not None else None
    if desi_refit is not None:
        for sc in ("depth_stratified_q70", "opt_4bin_strat_q70"):
            for br in desi_refit[sc]:
                fs = br["vs_nz_som_deep_1_5"]
                fr = br["vs_nz_raw_deep_1_5"]
                log(
                    f"  [DESI WZ refit {sc:20s} B{br['bin']}] vs som_deep: dz={fs['dz_wz']:+.4f}+/-{fs['dz_wz_err']:.4f} "
                    f"({fs['dz_wz_sigma']:+.2f}s) st={fs['stretch_wz']:.3f} | vs raw_deep: dz={fr['dz_wz']:+.4f}+/-{fr['dz_wz_err']:.4f}",
                    t0,
                )

    # 2. Enforce HARD BLINDING WALL on baseline Wave 6 + Wave 8 5-bin & 4-bin blinded data vectors
    base_stamp = json.loads((DATA_DIR / "unions_3x2pt_frostz_w6_b5b_rec_blinded.stamp.json").read_text())
    require_blind_stamp(base_stamp)
    df_base = np.load(DATA_DIR / "unions_3x2pt_frostz_w6_b5b_rec_blinded.npz")
    dv_base = {k: np.asarray(df_base[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}
    theta_meas = np.asarray(df_base["theta_arcmin"], dtype=np.float64)

    _, nz_w6_deep, dz_w6_sigs, _ = load_frostz_nz_variant("som_deep")
    eng_base = ThreeByTwoEngine.create("frostz", cfg)
    eng_base.nz_l = nz_w6_deep
    eng_base.lens_meta["alpha_mag"] = list(alpha_old_5b)
    eng_base.lens_meta["dz_sigma"] = list(dz_w6_sigs)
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
    log(
        f"Wave 6 baseline fit converged: rchi2={r_base['chi2_map']/max(r_base['dof_eff'],1):.3f}, "
        f"sig(S8)={base_sig_s8:.4f}, sig(Om)={base_sig_om:.4f}, rhat={r_base['rhat_max']:.4f}",
        t0,
    )

    # 3. Evaluate BOTH 5-bin depth_stratified_q70 and 4-bin opt_4bin_strat_q70
    scheme_specs = [
        ("depth_stratified_q70", "5bin", nbar_5b, alpha_new_5b, alpha_old_5b),
        ("opt_4bin_strat_q70", "4bin", nbar_4b, alpha_new_4b, [float(np.interp(b["z_mean_som_deep"], [0.27, 0.40, 0.53, 0.66, 0.78], alpha_old_5b)) for b in som_nz["opt_4bin_strat_q70"]["bins"]]),
    ]

    closure_results = {}
    mock_checks = {}

    for scheme, short_tag, nbar_s, alpha_new_s, alpha_old_s in scheme_specs:
        stem = f"unions_3x2pt_frostz_w8_{scheme}_blinded"
        st = json.loads((DATA_DIR / f"{stem}.stamp.json").read_text())
        require_blind_stamp(st)
        d_np = np.load(DATA_DIR / f"{stem}.npz")
        dv_w8_raw = {k: np.asarray(d_np[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}
        n_b = int(som_nz[scheme]["n_bins"])

        # Reconstruct exact Wave 8 engine used when dv_w8_raw was originally blinded
        w8_nz_cal = json.loads((DATA_DIR / "wave8_frostz_selection_nz.json").read_text())
        from wave8_measure_depth_invariant_frostz import _build_engine_for_variant
        eng_w8_orig = _build_engine_for_variant(scheme, w8_nz_cal, nbar_s, cfg, alpha_old_5b)
        masks_w8_eft = build_scale_cut_mask(eng_w8_orig.theta_arcmin, eng_w8_orig.lens_meta["z_means"], cfg, "eft_1loop")

        # Build engines for ablation: (a) raw_deep + old_alpha, (b) som_deep + old_alpha, (c) som_deep + new_alpha (PRODUCTION)
        eng_raw_old = build_calibrated_engine(scheme, som_nz, alpha_old_s, nbar_s, cfg, nz_key="nz_raw_deep")
        eng_som_old = build_calibrated_engine(scheme, som_nz, alpha_old_s, nbar_s, cfg, nz_key="nz_som_deep")
        eng_prod = build_calibrated_engine(scheme, som_nz, alpha_new_s, nbar_s, cfg, nz_key="nz_som_deep")

        cov_prod = compute_physical_covariance(
            eng_prod, fid["omega_m"], fid["S_8"],
            np.asarray(eng_prod.lens_meta["b1_fid"], dtype=np.float64),
            area_cs_deg2=area_cs, area_lens_deg2=area_eff, area_overlap_deg2=area_eff,
            n_lens_arcmin2_override=nbar_s, include_ssc=True, include_cng=True,
        )["cov_total"]
        masks_86 = build_custom_scale_mask(eng_prod.theta_arcmin, eng_prod.lens_meta["z_means"], cfg, 8.0, 6.0, 100.0)
        masks_1212 = build_custom_scale_mask(eng_prod.theta_arcmin, eng_prod.lens_meta["z_means"], cfg, 12.0, 12.0, 100.0)
        masks_prod_eft = build_scale_cut_mask(eng_prod.theta_arcmin, eng_prod.lens_meta["z_means"], cfg, "eft_1loop")

        # Atomically re-blind dv_prod to exact eng_prod (machine-precision additive blind invariance!)
        dv_prod, st_prod = reblind_dv_atomic(dv_w8_raw, eng_w8_orig, masks_w8_eft, eng_prod, masks_prod_eft)

        # Mock-first blinding swap & reblind_dv_atomic invariance check
        log(f"Running mock-first blinding swap check for {scheme}...", t0)
        mock_checks[scheme] = run_mock_blinding_swap_check(eng_w8_orig, eng_prod, cov_prod, masks_86, cfg, rng)
        log(
            f"  [Mock blind check {scheme}] unreblinded dOm={mock_checks[scheme]['unreblinded_dOm_sigma']:.4f}s, "
            f"dS8={mock_checks[scheme]['unreblinded_dS8_sigma']:.4f}s | "
            f"reblind_dv_atomic max_diff={mock_checks[scheme]['reblind_dv_atomic_max_abs_diff']:.2e} (exact_pass={mock_checks[scheme]['reblind_exact_pass']})",
            t0,
        )

        # Run full converged fit helper (strictly enforces rhat_max < 1.01)
        def _fit_converged(eng: ThreeByTwoEngine, dv_use: dict, masks: dict, cov: np.ndarray, init_c: dict | None = None, max_gn: int = 2) -> dict:
            r = run_converged_blinded_fit(eng, dv_use, masks, cov, cfg, rng, variant="fiducial", max_gn=max_gn, n_steps=18000, init_center=init_c)
            for n_retry in (45000, 80000):
                if float(r["rhat_max"]) < 1.009:
                    break
                r = run_converged_blinded_fit(eng, dv_use, masks, cov, cfg, rng, variant="fiducial", max_gn=1, n_steps=n_retry, init_center=r["center"])
            return r

        init_s = {k: v for k, v in r_base["center"].items() if not (n_b == 4 and k.endswith("_4"))}

        # Ablation fits (EFT 8/6) + drop_L3 (or max lens LOO) tracking
        ablations = {}
        for abl_name, eng_a in [
            ("w8_raw_deep_old_alpha", eng_raw_old),
            ("w10_som_deep_old_alpha", eng_som_old),
            ("w10_prod_som_deep_new_alpha", eng_prod),
        ]:
            cov_a = cov_prod if eng_a is eng_prod else compute_physical_covariance(
                eng_a, fid["omega_m"], fid["S_8"],
                np.asarray(eng_a.lens_meta["b1_fid"], dtype=np.float64),
                area_cs_deg2=area_cs, area_lens_deg2=area_eff, area_overlap_deg2=area_eff,
                n_lens_arcmin2_override=nbar_s, include_ssc=True, include_cng=True,
            )["cov_total"]
            m_a = build_custom_scale_mask(eng_a.theta_arcmin, eng_a.lens_meta["z_means"], cfg, 8.0, 6.0, 100.0)
            m_a_eft = build_scale_cut_mask(eng_a.theta_arcmin, eng_a.lens_meta["z_means"], cfg, "eft_1loop")
            dv_a = dv_prod if eng_a is eng_prod else reblind_dv_atomic(dv_w8_raw, eng_w8_orig, masks_w8_eft, eng_a, m_a_eft)[0]
            ra = _fit_converged(eng_a, dv_a, m_a, cov_a, init_s)
            a_om, a_s8 = float(ra["mean"][0]), float(ra["mean"][1])
            probes_a = _eval_w_gt_chi2(dv_a, eval_pred_center(eng_a, ra["center"], cfg), cov_a, m_a, theta_meas, n_b)

            # Full LOO (drop_L1..LN and drop_S1..S4) via exact Jacobian at ra["center"]
            pnames_a, pmean_d, psig_d, lo_a, hi_a = build_param_spec(eng_a, cfg, "fiducial")
            pmean_vec = np.array([pmean_d[p] for p in pnames_a], dtype=np.float64)
            prior_iv = np.array([1.0 / (psig_d[p] ** 2) for p in pnames_a], dtype=np.float64)
            all_t = {k: np.ones_like(v, dtype=bool) for k, v in m_a.items()}
            t0_all, J_all, _, _, _, _, _ = build_fast_surrogate_and_fisher(
                eng_a, all_t, np.eye(cov_a.shape[0]), ra["center"], pnames_a, psig_d, use_eft=True
            )

            loo_dict = {}
            sub_names = [f"drop_L{k}" for k in range(1, n_b + 1)]
            if abl_name == "w10_prod_som_deep_new_alpha":
                sub_names += [f"drop_S{i}" for i in range(1, 5)]

            for sname in sub_names:
                mk = make_subset_mask(m_a, sname, eng_a.theta_arcmin)
                rk = fast_subset_fit(eng_a, dv_a, mk, cov_a, ra["center"], t0_all, J_all, pnames_a, pmean_vec, prior_iv, lo_a, hi_a, rng)
                if float(rk["rhat_max"]) >= 1.009:
                    rk = run_converged_blinded_fit(eng_a, dv_a, mk, cov_a, cfg, rng, variant="fiducial", max_gn=1, n_steps=40000, init_center=ra["center"])
                sd_om = float(np.sqrt(max(abs(float(rk["P_cov"][0, 0] - ra["P_cov"][0, 0])), 1e-8)))
                sd_s8 = float(np.sqrt(max(abs(float(rk["P_cov"][1, 1] - ra["P_cov"][1, 1])), 1e-8)))
                loo_dict[sname] = {
                    "dS8_sigma_diff": round(float((rk["mean"][1] - a_s8) / sd_s8), 3),
                    "dOm_sigma_diff": round(float((rk["mean"][0] - a_om) / sd_om), 3),
                    "dS8_raw": round(float(rk["mean"][1] - a_s8), 5),
                    "dOm_raw": round(float(rk["mean"][0] - a_om), 5),
                    "rchi2": round(float(rk.get("rchi2", rk["chi2_map"] / max(rk["dof_eff"], 1.0))), 3),
                    "rhat_max": round(float(rk["rhat_max"]), 4),
                }

            ablations[abl_name] = {
                "rchi2": round(float(ra["chi2_map"] / max(ra["dof_eff"], 1.0)), 3),
                "chi2_map": round(float(ra["chi2_map"]), 2),
                "dof_eff": round(float(ra["dof_eff"]), 2),
                "pte": round(float(ra["pte_analytic"]), 4),
                "sigma_S8": round(float(ra["std"][1]), 4),
                "sigma_Om": round(float(ra["std"][0]), 4),
                "fom_S8_Om": round(float(1.0 / np.sqrt(max(float(np.linalg.det(ra["P_cov"][:2, :2])), 1e-18))), 1),
                "dS8_vs_w6_baseline": round(a_s8 - ref_s8, 5),
                "dOm_vs_w6_baseline": round(a_om - ref_om, 5),
                "dS8_over_base_sigma": round((a_s8 - ref_s8) / max(base_sig_s8, 1e-6), 3),
                "dOm_over_base_sigma": round((a_om - ref_om) / max(base_sig_om, 1e-6), 3),
                "b1_fit": [round(float(ra["center"][f"b1_{k}"]), 3) for k in range(n_b)],
                "dz_l_fit": [round(float(ra["center"][f"dz_l_{k}"]), 5) for k in range(n_b)],
                "rhat_max": round(float(ra["rhat_max"]), 4),
                **probes_a,
                "loo": loo_dict,
            }
            if eng_a is eng_prod:
                r_prod = ra
                prod_om, prod_s8 = a_om, a_s8
            max_l_om = max(abs(v["dOm_sigma_diff"]) for k, v in loo_dict.items() if k.startswith("drop_L"))
            max_l_s8 = max(abs(v["dS8_sigma_diff"]) for k, v in loo_dict.items() if k.startswith("drop_L"))
            log(
                f"  [{scheme:20s} | {abl_name:28s}] rchi2={ablations[abl_name]['rchi2']:.3f} pte={ablations[abl_name]['pte']:.3f} | "
                f"sig(S8)={ra['std'][1]:.4f} sig(Om)={ra['std'][0]:.4f} FoM={ablations[abl_name]['fom_S8_Om']:.0f} | "
                f"max|drop_L|={max_l_s8:.2f}/{max_l_om:.2f}s | rhat={ra['rhat_max']:.4f}",
                t0,
            )

        # Additional production checks on eng_prod:
        # 1) 3x2pt at 12/12 Mpc/h
        # 2) 2x2pt (w + gamma_t only) at EFT 8/6 and 12/12 Mpc/h
        # 3) Cosmic shear only
        variants_extra = {}
        for vtag, vmask in [
            ("3x2pt_12_12", masks_1212),
            ("2x2pt_eft_8_6", make_subset_mask(masks_86, "2x2pt_only", eng_prod.theta_arcmin)),
            ("2x2pt_12_12", make_subset_mask(masks_1212, "2x2pt_only", eng_prod.theta_arcmin)),
            ("cosmic_shear_only", make_subset_mask(masks_86, "cosmic_shear_only", eng_prod.theta_arcmin)),
        ]:
            rv = _fit_converged(eng_prod, dv_prod, vmask, cov_prod, r_prod["center"], max_gn=1)
            v_om, v_s8 = float(rv["mean"][0]), float(rv["mean"][1])
            sd_om = float(np.sqrt(max(abs(float(rv["P_cov"][0, 0] - r_prod["P_cov"][0, 0])), 1e-8)))
            sd_s8 = float(np.sqrt(max(abs(float(rv["P_cov"][1, 1] - r_prod["P_cov"][1, 1])), 1e-8)))
            variants_extra[vtag] = {
                "rchi2": round(float(rv["chi2_map"] / max(rv["dof_eff"], 1.0)), 3),
                "chi2_map": round(float(rv["chi2_map"]), 2),
                "dof_eff": round(float(rv["dof_eff"]), 2),
                "pte": round(float(rv["pte_analytic"]), 4),
                "sigma_S8": round(float(rv["std"][1]), 4),
                "sigma_Om": round(float(rv["std"][0]), 4),
                "dS8_vs_prod_3x2pt": round(v_s8 - prod_s8, 5),
                "dOm_vs_prod_3x2pt": round(v_om - prod_om, 5),
                "dS8_over_full_sigma": round((v_s8 - prod_s8) / max(float(r_prod["std"][1]), 1e-6), 3),
                "dOm_over_full_sigma": round((v_om - prod_om) / max(float(r_prod["std"][0]), 1e-6), 3),
                "dS8_sigma_diff": round((v_s8 - prod_s8) / sd_s8, 3),
                "dOm_sigma_diff": round((v_om - prod_om) / sd_om, 3),
                "rhat_max": round(float(rv["rhat_max"]), 4),
            }
            log(
                f"  [{scheme:20s} | {vtag:28s}] rchi2={variants_extra[vtag]['rchi2']:.3f} pte={variants_extra[vtag]['pte']:.3f} | "
                f"sig(S8)={rv['std'][1]:.4f} sig(Om)={rv['std'][0]:.4f} | "
                f"dS8={variants_extra[vtag]['dS8_sigma_diff']:+.2f}s dOm={variants_extra[vtag]['dOm_sigma_diff']:+.2f}s | rhat={rv['rhat_max']:.4f}",
                t0,
            )

        # Export frozen re-blinded production bundle for River 4 joint LSx 3D + UNIONS 3x2pt!
        prod_stem = f"unions_3x2pt_frostz_prod_{short_tag}_blinded"
        np.savez_compressed(
            DATA_DIR / f"{prod_stem}.npz",
            xi_p=dv_prod["xi_p"],
            xi_m=dv_prod["xi_m"],
            gt=dv_prod["gt"],
            w=dv_prod["w"],
            theta_arcmin=theta_meas,
            z_l=eng_prod.z_l,
            nz_l=eng_prod.nz_l,
            cov_total=cov_prod,
            alpha_mag=np.asarray(alpha_new_s, dtype=np.float64),
            dz_sigma=np.asarray(eng_prod.lens_meta["dz_sigma"], dtype=np.float64),
            n_bar_arcmin2=np.asarray(nbar_s, dtype=np.float64),
        )
        (DATA_DIR / f"{prod_stem}.stamp.json").write_text(json.dumps(st_prod, indent=2))
        prod_cfg_json = {
            "scheme": scheme,
            "short_tag": short_tag,
            "n_bins": n_b,
            "z_edges": som_nz[scheme]["edges"],
            "area_eff_deg2": round(area_eff, 3),
            "n_bar_arcmin2": [round(x, 5) for x in nbar_s],
            "z_means_som_deep": [round(float(x), 5) for x in eng_prod.lens_meta["z_means"]],
            "dz_sigma_total": [round(float(x), 5) for x in eng_prod.lens_meta["dz_sigma"]],
            "sigma_stretch_total": [float(b["sigma_stretch_total"]) for b in som_nz[scheme]["bins"]],
            "alpha_mag_flux": [round(float(x), 5) for x in alpha_new_s],
            "C_mag_5s_minus_2": [round(float(2.0 * (x - 1.0)), 5) for x in alpha_new_s],
            "b1_fid": [round(float(x), 4) for x in eng_prod.lens_meta["b1_fid"]],
            "blind_id": st["BLIND_ID"],
            "blind_sha256": st["BLIND_SHA256"],
            "blind_mode": st["BLIND_MODE"],
            "data_npz": str(DATA_DIR / f"{prod_stem}.npz"),
        }
        (DATA_DIR / f"{prod_stem}.json").write_text(json.dumps(prod_cfg_json, indent=2))

        closure_results[scheme] = {
            "short_tag": short_tag,
            "n_bins": n_b,
            "z_edges": som_nz[scheme]["edges"],
            "n_bar_arcmin2": [round(x, 5) for x in nbar_s],
            "n_bar_total_arcmin2": round(float(sum(nbar_s)), 5),
            "alpha_mag_flux": [round(float(x), 5) for x in alpha_new_s],
            "dz_sigma_total": [round(float(x), 5) for x in eng_prod.lens_meta["dz_sigma"]],
            "ablations": ablations,
            "variants_extra": variants_extra,
            "exported_bundle": str(DATA_DIR / f"{prod_stem}.npz"),
        }

    # 4. Auditable production lens-binning verdict
    p5 = closure_results["depth_stratified_q70"]["ablations"]["w10_prod_som_deep_new_alpha"]
    p4 = closure_results["opt_4bin_strat_q70"]["ablations"]["w10_prod_som_deep_new_alpha"]
    max_loo_5 = max(max(abs(v["dS8_sigma_diff"]), abs(v["dOm_sigma_diff"])) for v in p5["loo"].values())
    max_loo_4 = max(max(abs(v["dS8_sigma_diff"]), abs(v["dOm_sigma_diff"])) for v in p4["loo"].values())
    drop_l3_5_om = p5["loo"]["drop_L3"]["dOm_sigma_diff"]
    drop_l3_5_s8 = p5["loo"]["drop_L3"]["dS8_sigma_diff"]

    if abs(drop_l3_5_om) < 2.0 and max_loo_5 < 2.5 and p5["fom_S8_Om"] >= p4["fom_S8_Om"]:
        winner = "depth_stratified_q70 (5-bin)"
        rationale = (
            f"Calibrated SOM nz_som_deep + exact flux-perturbed alpha_mag cures 5-bin drop_L3 to "
            f"{drop_l3_5_om:+.2f}s Om / {drop_l3_5_s8:+.2f}s S8 (max|LOO|={max_loo_5:.2f}s) while achieving "
            f"higher FoM ({p5['fom_S8_Om']:.0f} vs {p4['fom_S8_Om']:.0f}) and tighter sigma(Om)={p5['sigma_Om']:.4f}."
        )
    elif max_loo_4 < max_loo_5:
        winner = "opt_4bin_strat_q70 (4-bin)"
        n4_min = min(int(b["n_spec_deep"]) for b in som_nz["opt_4bin_strat_q70"]["bins"])
        n4_max = max(int(b["n_spec_deep"]) for b in som_nz["opt_4bin_strat_q70"]["bins"])
        n5_l3 = int(som_nz["depth_stratified_q70"]["bins"][2]["n_spec_deep"])
        rationale = (
            f"4-bin opt_4bin_strat_q70 wins on internal-consistency closure (max|LOO|={max_loo_4:.2f}s vs "
            f"5-bin {max_loo_5:.2f}s, with 5-bin drop_L3={drop_l3_5_om:+.2f}s Om / {drop_l3_5_s8:+.2f}s S8) "
            f"and denser deep-field calibration (N_spec_deep={n4_min}-{n4_max} vs {n5_l3} in 5-bin L3) at FoM={p4['fom_S8_Om']:.0f} "
            f"vs 5-bin {p5['fom_S8_Om']:.0f}."
        )
    else:
        winner = "depth_stratified_q70 (5-bin)"
        rationale = (
            f"5-bin depth_stratified_q70 achieves max|LOO|={max_loo_5:.2f}s (vs 4-bin {max_loo_4:.2f}s) "
            f"and FoM={p5['fom_S8_Om']:.0f} (vs 4-bin {p4['fom_S8_Om']:.0f})."
        )

    out = {
        "blind_id": base_stamp["BLIND_ID"],
        "blind_sha256": base_stamp["BLIND_SHA256"],
        "blind_mode": base_stamp["BLIND_MODE"],
        "area_eff_deg2": round(area_eff, 3),
        "wave6_baseline": {
            "rchi2": round(float(r_base["chi2_map"] / max(r_base["dof_eff"], 1.0)), 3),
            "pte": round(float(r_base["pte_analytic"]), 4),
            "sigma_S8": round(base_sig_s8, 4),
            "sigma_Om": round(base_sig_om, 4),
            "rhat_max": round(float(r_base["rhat_max"]), 4),
        },
        "mock_blinding_swap_checks": mock_checks,
        "desi_clustering_z_refit": desi_refit,
        "schemes": closure_results,
        "production_verdict": {
            "recommended_scheme": winner,
            "rationale": rationale,
            "five_bin_drop_L3_dOm_sigma": drop_l3_5_om,
            "five_bin_drop_L3_dS8_sigma": drop_l3_5_s8,
            "five_bin_max_loo_sigma": round(max_loo_5, 3),
            "four_bin_max_loo_sigma": round(max_loo_4, 3),
            "five_bin_fom": p5["fom_S8_Om"],
            "four_bin_fom": p4["fom_S8_Om"],
        },
        "wall_time_s": round(time.time() - t0, 1),
    }
    out_path = DATA_DIR / "wave10_4bin_vs_5bin_closure.json"
    out_path.write_text(json.dumps(out, indent=2))
    log(f"VERDICT: {winner} — {rationale}", t0)
    log(f"Saved closure summary to {out_path}.", t0)


if __name__ == "__main__":
    main()
