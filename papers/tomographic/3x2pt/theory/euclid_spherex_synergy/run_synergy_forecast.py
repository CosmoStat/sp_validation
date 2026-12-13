"""Run the full UNIONS x Euclid DR1 x SPHEREx LSx synergy & cross-calibration forecast.

Writes structured JSON results to `results/euclid_spherex_synergy_summary.json`
and prints formatted tables to stdout.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from .survey_specs import (
    FID_COSMO,
    FootprintGeometry,
    SkyPatch,
    build_euclid_dr1_lenses,
    build_euclid_dr1_sources,
    compute_shared_shear_noise_matrix,
    load_lsx_lenses,
    load_unions_sources,
)
from .synergy_engine import (
    MultiSurveyForecast,
    PatchModel,
    build_default_params_and_priors,
    compute_planck_primary_fisher,
    make_log_ell_bins,
    object_level_ellipticity_consistency,
)


def _build_samples() -> dict[str, Any]:
    unions_src = load_unions_sources()
    lsx_lens = load_lsx_lenses()
    euclid_src = build_euclid_dr1_sources(unions_src.z)
    euclid_lens = build_euclid_dr1_lenses(unions_src.z)
    return {
        "unions_src": unions_src,
        "lsx_lens": lsx_lens,
        "euclid_src": euclid_src,
        "euclid_lens": euclid_lens,
    }


def _make_survey_configs(
    samples: dict[str, Any],
    ell: np.ndarray,
    dell: np.ndarray,
    geom: FootprintGeometry,
    rho_int: float = 0.85,
    f_match: float = 0.85,
) -> dict[str, list[PatchModel]]:
    """Construct exact disjoint PatchModel lists for every survey combination."""
    patches = geom.build_patches()

    def pm(patch: SkyPatch) -> PatchModel:
        return PatchModel(
            patch=patch,
            samples=samples,
            ell=ell,
            dell=dell,
            rho_int=rho_int,
            f_match=f_match,
            include_ssc=True,
            include_cross_survey_gg=True,
        )

    return {
        "UNIONS_shear": [
            pm(SkyPatch("unions_shear_all", geom.unions_shear_deg2, has_unions_shear=True)),
        ],
        "UNIONS_LSx_3x2pt": [
            pm(
                SkyPatch(
                    "unions_lsx_all",
                    geom.unions_lsx_deg2,
                    has_unions_shear=True,
                    has_lsx_lens=True,
                )
            ),
            pm(patches["unions_shear_only"]),
        ],
        "Euclid_DR1_North": [
            pm(
                SkyPatch(
                    "euclid_n_only",
                    geom.euclid_north_deg2,
                    has_euclid_shear=True,
                    has_euclid_lens=True,
                )
            ),
        ],
        "Euclid_DR1_Full": [
            pm(
                SkyPatch(
                    "euclid_full_only",
                    geom.euclid_north_deg2 + geom.euclid_south_deg2,
                    has_euclid_shear=True,
                    has_euclid_lens=True,
                )
            ),
        ],
        "Euclid_DR1_Full_plus_LSx": [
            pm(
                SkyPatch(
                    "euclid_lsx_overlap",
                    geom.euclid_north_deg2 + patches["euclid_south_lsx"].area_deg2,
                    has_euclid_shear=True,
                    has_euclid_lens=True,
                    has_lsx_lens=True,
                )
            ),
            pm(patches["euclid_south_only"]),
        ],
        "UNIONS_EuclidN_LSx_indep": [
            pm(
                SkyPatch(
                    "unions_lsx_indep",
                    geom.unions_lsx_deg2,
                    has_unions_shear=True,
                    has_lsx_lens=True,
                )
            ),
            pm(patches["unions_shear_only"]),
            pm(
                SkyPatch(
                    "euclid_n_indep",
                    geom.euclid_north_deg2,
                    has_euclid_shear=True,
                    has_euclid_lens=True,
                )
            ),
        ],
        "UNIONS_EuclidN_LSx": [
            pm(patches["triple_north"]),
            pm(patches["unions_lsx_only"]),
            pm(patches["unions_shear_only"]),
        ],
        "UNIONS_EuclidFull_LSx": [
            pm(patches["triple_north"]),
            pm(patches["unions_lsx_only"]),
            pm(patches["unions_shear_only"]),
            pm(patches["euclid_south_lsx"]),
            pm(patches["euclid_south_only"]),
        ],
    }


def run_all(save_json: bool = True) -> dict[str, Any]:
    t0 = time.time()
    samples = _build_samples()
    ell, dell, _ = make_log_ell_bins(ell_min=30.0, ell_max=2000.0, n_bins=18)
    geom = FootprintGeometry()
    patches = geom.build_patches()

    _, n_shared = compute_shared_shear_noise_matrix(
        samples["unions_src"], samples["euclid_src"], rho_int=0.85, f_match=0.85
    )

    print("=== Survey & Footprint Summary ===")
    for name, p in patches.items():
        print(
            f"  {name:20s}: {p.area_deg2:7.1f} deg^2 "
            f"(U={p.has_unions_shear}, E_s={p.has_euclid_shear}, "
            f"LSx={p.has_lsx_lens}, E_l={p.has_euclid_lens})"
        )
    print(f"  UNIONS source <z>: {np.round(samples['unions_src'].mean_z, 3).tolist()}")
    print(f"  Euclid source <z>: {np.round(samples['euclid_src'].mean_z, 3).tolist()}")
    print(f"  LSx lens <z>:      {np.round(samples['lsx_lens'].mean_z, 3).tolist()}")
    print(f"  Euclid lens <z>:   {np.round(samples['euclid_lens'].mean_z, 3).tolist()}")

    results: dict[str, Any] = {
        "footprint_patches_deg2": {k: float(p.area_deg2) for k, p in patches.items()},
        "sample_mean_z": {k: [round(float(x), 4) for x in s.mean_z] for k, s in samples.items()},
        "matched_density_arcmin2_per_unions_bin": [
            round(float(x), 4) for x in np.sum(n_shared, axis=1)
        ],
    }

    # ------------------------------------------------------------------
    # Build survey forecasts (baseline rho_int = 0.85)
    # ------------------------------------------------------------------
    configs = _make_survey_configs(samples, ell, dell, geom, rho_int=0.85, f_match=0.85)
    forecasts = {k: MultiSurveyForecast(v, separate_ia=False) for k, v in configs.items()}

    # ------------------------------------------------------------------
    # Suite B1: LCDM Cosmology Ladder (baseline priors)
    # ------------------------------------------------------------------
    print("\n=== Suite B1: LCDM (S_8, Omega_m) Ladder (Baseline Priors) ===")
    lcdm_ladder: dict[str, Any] = {}
    for label, fc in forecasts.items():
        names, fid, steps, priors = build_default_params_and_priors(
            samples, fc.active_samples, w0wa=False, separate_ia=False
        )
        res = fc.summarize_fisher(label, names, fid, steps, priors)
        lcdm_ladder[label] = {
            "sigma_S8": round(res.sigma_s8, 5),
            "sigma_Omega_m": round(res.sigma_omega_m, 5),
            "sigma_sigma8": round(res.sigma_sigma8, 5),
            "FoM_Om_S8": round(res.fom_om_s8, 1),
            "sigma_A_IA": round(res.sigmas.get("A_IA", float("nan")), 4),
            "sigma_eta_IA": round(res.sigmas.get("eta_IA", float("nan")), 4),
            "sigma_logT_AGN": round(res.sigmas["HMCode_logT_AGN"], 4),
        }
        print(
            f"  {label:26s}: sig(S8)={res.sigma_s8:.4f}, sig(Om)={res.sigma_omega_m:.4f}, "
            f"FoM={res.fom_om_s8:7.1f}, sig(A_IA)={res.sigmas.get('A_IA', 0):.3f}"
        )
    results["lcdm_ladder"] = lcdm_ladder

    # ------------------------------------------------------------------
    # Suite B2: w0-waCDM Ladder (Standalone & + Planck 2018 Primary CMB)
    # ------------------------------------------------------------------
    print("\n=== Suite B2: w0-waCDM (S_8, Omega_m, w0, wa) + Planck 2018 CMB ===")
    w0wa_standalone: dict[str, Any] = {}
    w0wa_planck: dict[str, Any] = {}
    for label, fc in forecasts.items():
        names, fid, steps, priors = build_default_params_and_priors(
            samples, fc.active_samples, w0wa=True, separate_ia=False
        )
        res_sa = fc.summarize_fisher(label, names, fid, steps, priors)
        w0wa_standalone[label] = {
            "sigma_S8": round(res_sa.sigma_s8, 5),
            "sigma_Omega_m": round(res_sa.sigma_omega_m, 5),
            "sigma_w0": round(res_sa.sigma_w0 or 0.0, 4),
            "sigma_wa": round(res_sa.sigma_wa or 0.0, 4),
            "FoM_w0_wa": round(res_sa.fom_w0_wa or 0.0, 2),
        }

        F_planck = compute_planck_primary_fisher(names, fid, steps)
        res_pl = fc.summarize_fisher(
            label + "+Planck", names, fid, steps, priors, extra_fisher=F_planck
        )
        w0wa_planck[label] = {
            "sigma_S8": round(res_pl.sigma_s8, 5),
            "sigma_Omega_m": round(res_pl.sigma_omega_m, 5),
            "sigma_w0": round(res_pl.sigma_w0 or 0.0, 4),
            "sigma_wa": round(res_pl.sigma_wa or 0.0, 4),
            "FoM_w0_wa": round(res_pl.fom_w0_wa or 0.0, 2),
        }
        print(
            f"  {label:26s}: SA sig(w0)={res_sa.sigma_w0:.3f}, FoM={res_sa.fom_w0_wa:5.1f} | "
            f"+Planck sig(w0)={res_pl.sigma_w0:.3f}, sig(wa)={res_pl.sigma_wa:.3f}, "
            f"FoM(w0,wa)={res_pl.fom_w0_wa:6.1f}, sig(S8)={res_pl.sigma_s8:.4f}"
        )
    results["w0wa_standalone"] = w0wa_standalone
    results["w0wa_plus_planck"] = w0wa_planck

    # ------------------------------------------------------------------
    # Suite A1: Direct Cross-Survey Systematics Calibration (UNIONS m_i, dz_s_i, IA)
    # ------------------------------------------------------------------
    print("\n=== Suite A1: UNIONS Systematics Calibration via Euclid DR1 Overlap ===")
    cal_scenarios: dict[str, Any] = {}
    for scen_name, u_m_pr, u_dz_pr in [
        ("relaxed_unions_sys", 0.10, 0.05),
        ("baseline_unions_sys", 0.010, 0.024),
    ]:
        scen_out: dict[str, Any] = {}
        for label in ["UNIONS_LSx_3x2pt", "UNIONS_EuclidN_LSx", "UNIONS_EuclidFull_LSx"]:
            fc = forecasts[label]
            names, fid, steps, priors = build_default_params_and_priors(
                samples,
                fc.active_samples,
                w0wa=False,
                separate_ia=False,
                unions_m_prior=u_m_pr,
                unions_dz_prior=u_dz_pr,
            )
            res = fc.summarize_fisher(label, names, fid, steps, priors)
            scen_out[label] = {
                "sigma_S8": round(res.sigma_s8, 5),
                "sigma_Omega_m": round(res.sigma_omega_m, 5),
                "FoM_Om_S8": round(res.fom_om_s8, 1),
                "sigma_m_U": [round(res.sigmas[f"m_U_{i}"], 4) for i in range(1, 5)],
                "sigma_dz_s_U": [round(res.sigmas[f"dz_s_U_{i}"], 4) for i in range(1, 5)],
                "sigma_A_IA": round(res.sigmas["A_IA"], 4),
                "sigma_eta_IA": round(res.sigmas["eta_IA"], 4),
            }
            print(
                f"  [{scen_name}] {label:22s}: sig(S8)={res.sigma_s8:.4f}, "
                f"m_U={scen_out[label]['sigma_m_U']}, dz_U={scen_out[label]['sigma_dz_s_U']}"
            )
        cal_scenarios[scen_name] = scen_out

    # Test sensitivity to matched-galaxy shape-noise correlation (rho_int = 0.0 vs 0.85)
    configs_uncorr = _make_survey_configs(samples, ell, dell, geom, rho_int=0.0, f_match=0.0)
    fc_uncorr = MultiSurveyForecast(configs_uncorr["UNIONS_EuclidN_LSx"], separate_ia=False)
    names_u, fid_u, steps_u, priors_u = build_default_params_and_priors(
        samples,
        fc_uncorr.active_samples,
        w0wa=False,
        separate_ia=False,
        unions_m_prior=0.10,
        unions_dz_prior=0.05,
    )
    res_uncorr = fc_uncorr.summarize_fisher(
        "UNIONS_EuclidN_LSx_rho0", names_u, fid_u, steps_u, priors_u
    )
    cal_scenarios["relaxed_unions_sys_rho0"] = {
        "sigma_S8": round(res_uncorr.sigma_s8, 5),
        "sigma_m_U": [round(res_uncorr.sigmas[f"m_U_{i}"], 4) for i in range(1, 5)],
        "sigma_dz_s_U": [round(res_uncorr.sigmas[f"dz_s_U_{i}"], 4) for i in range(1, 5)],
        "sigma_A_IA": round(res_uncorr.sigmas["A_IA"], 4),
    }
    print(
        f"  [relaxed rho_int=0.0] UNIONS_EuclidN_LSx: sig(S8)={res_uncorr.sigma_s8:.4f}, "
        f"m_U={cal_scenarios['relaxed_unions_sys_rho0']['sigma_m_U']}"
    )
    results["systematics_calibration"] = cal_scenarios

    # ------------------------------------------------------------------
    # Suite A2: Survey-specific IA separation (A_IA_U vs A_IA_E)
    # ------------------------------------------------------------------
    print("\n=== Suite A2: Separate UNIONS vs Euclid IA Calibration ===")
    ia_sep_out: dict[str, Any] = {}
    for label in ["UNIONS_LSx_3x2pt", "UNIONS_EuclidN_LSx", "UNIONS_EuclidFull_LSx"]:
        fc_sep = MultiSurveyForecast(configs[label], separate_ia=True)
        names, fid, steps, priors = build_default_params_and_priors(
            samples, fc_sep.active_samples, w0wa=False, separate_ia=True
        )
        res = fc_sep.summarize_fisher(label + "_sepIA", names, fid, steps, priors)
        ia_sep_out[label] = {
            "sigma_S8": round(res.sigma_s8, 5),
            "sigma_A_IA_U": round(res.sigmas["A_IA_U"], 4),
            "sigma_eta_IA_U": round(res.sigmas["eta_IA_U"], 4),
            "sigma_A_IA_E": round(res.sigmas["A_IA_E"], 4) if "A_IA_E" in res.sigmas else None,
            "sigma_eta_IA_E": round(res.sigmas["eta_IA_E"], 4) if "eta_IA_E" in res.sigmas else None,
        }
        print(
            f"  {label:22s}: sig(S8)={res.sigma_s8:.4f}, "
            f"sig(A_IA_U)={res.sigmas['A_IA_U']:.3f}, sig(eta_IA_U)={res.sigmas['eta_IA_U']:.3f}"
        )
    results["separate_ia_calibration"] = ia_sep_out

    # ------------------------------------------------------------------
    # Suite A3: Northern Overlap Area Scan (DR1 North 356 -> DR2 1500 deg^2)
    # ------------------------------------------------------------------
    print("\n=== Suite A3: Northern Overlap Area Scan (DR1 -> DR2) ===")
    overlap_scan: list[dict[str, Any]] = []
    for a_ov in [150.0, 356.0, 600.0, 1000.0, 1500.0]:
        g_scan = FootprintGeometry(euclid_north_deg2=a_ov)
        c_scan = _make_survey_configs(samples, ell, dell, g_scan, rho_int=0.85, f_match=0.85)
        fc_scan = MultiSurveyForecast(c_scan["UNIONS_EuclidN_LSx"], separate_ia=False)
        names, fid, steps, priors = build_default_params_and_priors(
            samples,
            fc_scan.active_samples,
            w0wa=False,
            separate_ia=False,
            unions_m_prior=0.10,
            unions_dz_prior=0.05,
        )
        res = fc_scan.summarize_fisher(f"ov_{int(a_ov)}", names, fid, steps, priors)
        # Also baseline priors
        _, _, _, priors_base = build_default_params_and_priors(
            samples, fc_scan.active_samples, w0wa=False, separate_ia=False
        )
        res_base = fc_scan.summarize_fisher(f"ov_{int(a_ov)}_base", names, fid, steps, priors_base)
        row = {
            "area_overlap_deg2": a_ov,
            "relaxed_sigma_S8": round(res.sigma_s8, 5),
            "relaxed_sigma_m_U": [round(res.sigmas[f"m_U_{i}"], 4) for i in range(1, 5)],
            "relaxed_sigma_dz_s_U": [round(res.sigmas[f"dz_s_U_{i}"], 4) for i in range(1, 5)],
            "baseline_sigma_S8": round(res_base.sigma_s8, 5),
            "baseline_FoM_Om_S8": round(res_base.fom_om_s8, 1),
        }
        overlap_scan.append(row)
        print(
            f"  A_ov={a_ov:6.0f} deg^2: relaxed m_U={row['relaxed_sigma_m_U']}, "
            f"base sig(S8)={row['baseline_sigma_S8']:.4f}, FoM={row['baseline_FoM_Om_S8']:6.1f}"
        )
    results["overlap_area_scan"] = overlap_scan

    # ------------------------------------------------------------------
    # Suite A4: SPHEREx LSx clustering-z calibration of Euclid DR1 lenses
    # ------------------------------------------------------------------
    print("\n=== Suite A4: SPHEREx LSx Calibration of Euclid DR1 Photometric Lenses ===")
    euclid_lens_cal: dict[str, Any] = {}
    for label in ["Euclid_DR1_Full", "Euclid_DR1_Full_plus_LSx"]:
        fc = forecasts[label]
        names, fid, steps, priors = build_default_params_and_priors(
            samples, fc.active_samples, w0wa=False, separate_ia=False
        )
        res = fc.summarize_fisher(label, names, fid, steps, priors)
        euclid_lens_cal[label] = {
            "sigma_S8": round(res.sigma_s8, 5),
            "sigma_Omega_m": round(res.sigma_omega_m, 5),
            "FoM_Om_S8": round(res.fom_om_s8, 1),
            "sigma_dz_l_E": [round(res.sigmas[f"dz_l_E_{i}"], 4) for i in range(1, 7)],
            "sigma_b_E": [round(res.sigmas[f"b_E_{i}"], 4) for i in range(1, 7)],
        }
        print(
            f"  {label:26s}: sig(dz_l_E)={euclid_lens_cal[label]['sigma_dz_l_E']}, "
            f"FoM={res.fom_om_s8:.1f}"
        )
    results["euclid_lens_calibration_by_lsx"] = euclid_lens_cal

    # ------------------------------------------------------------------
    # Direct object-level matched-catalog ellipticity/PSF consistency benchmark
    # ------------------------------------------------------------------
    obj_dr1 = object_level_ellipticity_consistency(samples["unions_src"], area_overlap_deg2=356.0)
    obj_dr2 = object_level_ellipticity_consistency(samples["unions_src"], area_overlap_deg2=1000.0)
    results["object_level_ellipticity_consistency"] = {
        "dr1_north_356deg2": obj_dr1,
        "dr2_north_1000deg2": obj_dr2,
    }
    print("\n=== Direct Object-Level Matched-Catalog Ellipticity/PSF Consistency ===")
    for tag, obj in [("DR1 North (356 deg^2)", obj_dr1), ("DR2 North (1000 deg^2)", obj_dr2)]:
        stat_list = [round(b["sigma_ellipticity_slope_stat"], 5) for b in obj["bins"]]
        print(f"  {tag:24s}: stat sig(R_e)={stat_list} (ellipticity/PSF slope only; blind to shear selection)")

    # ------------------------------------------------------------------
    # Suite C: Nonlinear Synthetic-Likelihood MAP Verification
    # ------------------------------------------------------------------
    print("\n=== Suite C: Nonlinear Synthetic-Likelihood MAP Verification ===")
    map_results: dict[str, Any] = {}

    # Fit subset: cosmology (logA, omch2) + IA (A_IA) + target UNIONS nuisances + lens biases
    # Keeping fast & exact on Midna while letting cosmology + biases + target systematics adjust!
    for test_name, inject_dict, relax_keys in [
        ("theory_as_data", {}, []),
        ("inject_m_U_4_plus_0.05", {"m_U_4": 0.05}, ["m_U_4"]),
        (
            "inject_m_U_all_plus_0.03",
            {"m_U_1": 0.03, "m_U_2": 0.03, "m_U_3": 0.03, "m_U_4": 0.03},
            ["m_U_1", "m_U_2", "m_U_3", "m_U_4"],
        ),
        ("inject_dz_s_U_4_plus_0.05", {"dz_s_U_4": 0.05}, ["dz_s_U_4"]),
    ]:
        test_out: dict[str, Any] = {}
        for label in ["UNIONS_LSx_3x2pt", "UNIONS_EuclidN_LSx"]:
            fc = forecasts[label]
            names, fid, steps, priors = build_default_params_and_priors(
                samples, fc.active_samples, w0wa=False, separate_ia=False
            )
            for rk in relax_keys:
                priors[rk] = 0.10
            true_p = dict(fid)
            true_p.update(inject_dict)
            # Fit key free parameters: cosmology + baryons + IA + injected UNIONS nuisances + lens biases
            fit_names = ["logA", "omch2", "HMCode_logT_AGN", "A_IA"]
            for rk in relax_keys:
                if rk in names and rk not in fit_names:
                    fit_names.append(rk)
            for p in names:
                if p.startswith("b_LSx_") or p.startswith("b_E_"):
                    fit_names.append(p)
            # Also allow Euclid m_E_4 / dz_s_E_4 to float under DR1 prior when present
            if "euclid_src" in fc.active_samples:
                for p in ["m_E_3", "m_E_4", "dz_s_E_3", "dz_s_E_4"]:
                    if p in names and p not in fit_names:
                        fit_names.append(p)

            out = fc.run_map_recovery(fit_names, fid, true_p, priors)
            # Compare against Fisher sigma(S_8) for this exact setup
            f_res = fc.summarize_fisher(label, names, fid, steps, priors)
            sig_s8 = f_res.sigma_s8
            out["sigma_S8_fisher"] = round(sig_s8, 5)
            out["bias_S8_sigma"] = round(out["delta_S8"] / sig_s8, 3)
            out["delta_S8"] = round(out["delta_S8"], 5)
            out["chi2_data"] = round(out["chi2_data"], 5)
            test_out[label] = {
                "success": out["success"],
                "chi2_data": out["chi2_data"],
                "delta_S8": out["delta_S8"],
                "bias_S8_sigma": out["bias_S8_sigma"],
                "recovered_injected": {
                    rk: round(out["best_params"][rk], 4) for rk in relax_keys if rk in out["best_params"]
                },
            }
            print(
                f"  [{test_name:26s}] {label:19s}: chi2={out['chi2_data']:.4f}, "
                f"dS8={out['delta_S8']:+.5f} ({out['bias_S8_sigma']:+.2f} sigma), "
                f"rec={test_out[label]['recovered_injected']}"
            )
        map_results[test_name] = test_out

    results["map_verification"] = map_results
    results["runtime_seconds"] = round(time.time() - t0, 1)

    if save_json:
        out_dir = Path(__file__).resolve().parents[1] / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "euclid_spherex_synergy_summary.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved summary to {out_path} in {results['runtime_seconds']:.1f} s")

    return results


if __name__ == "__main__":
    run_all(save_json=True)
