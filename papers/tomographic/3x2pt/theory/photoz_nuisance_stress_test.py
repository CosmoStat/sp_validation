"""UNIONS 3x2pt photo-z nuisance parameterization stress test.

Stress-tests candidate lens photo-z nuisance models:
  - shift:             dz_i only (N_l params)
  - shift_stretch:     dz_i + width stretch s_i (2 N_l params)
  - shift_stretch_out: dz_i + s_i + outlier-wing fraction f_out_i (3 N_l params)
  - pca1 / pca2 / pca3: K = 1, 2, 3 orthonormal n(z) PCA eigenmodes per bin

Against realistic non-Gaussian, skewed, heavy-tailed, and outlier-contaminated
lens n(z) perturbations on:
  1. Real LSx v0.92 5-bin lenses (including real raw photo-z vs smooth fit)
  2. Recommended Hybrid LSx + frostz DeepOpt 6-bin lenses

Finds the minimal parameterization keeping |Delta S_8| / sigma(S_8) < 0.2
without unnecessary error-bar inflation, and verifies worst-case Fisher biases
with exact nonlinear MAP optimization.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import photoz_tomo_core as core


def build_stress_scenarios(
    z_grid: np.ndarray,
    design: core.LensDesign,
    real_raw_nz: list[np.ndarray] | None = None,
) -> dict[str, list[np.ndarray]]:
    """Construct realistic non-Gaussian / skewed / heavy-tailed truth n(z) scenarios."""
    base = design.nz_list
    scenarios: dict[str, list[np.ndarray]] = {}

    if real_raw_nz is not None:
        scenarios["real_raw_vs_fit"] = real_raw_nz

    # 1. Pure asymmetric skewness (alternating or coherent positive high-z tail)
    scenarios["skew_coherent"] = [
        core.perturb_nz_skew(z_grid, n, alpha_skew=0.6) for n in base
    ]

    # 2. Heavy kurtosis wings (Student-t df=3.5 matching real LSx L3/L5 excess kurtosis ~ +1.0)
    scenarios["heavy_kurtosis"] = [
        core.perturb_nz_heavy_tail(z_grid, n, df=3.5) for n in base
    ]

    # 3. Width mis-estimation (+12% broader true n(z), matching LSx L3 / DES MagLim)
    scenarios["width_plus12pct"] = [
        core.transform_nz(z_grid, n, dz=0.0, stretch=1.12) for n in base
    ]

    # 4. Catastrophic photo-z outliers (2% matching frostz DeepOpt, and 5% degraded)
    scenarios["outliers_2pct"] = [
        core.perturb_nz_outliers(z_grid, n, f_out=0.02, dz_out=0.30, sig_out=0.12)
        for n in base
    ]
    scenarios["outliers_5pct"] = [
        core.perturb_nz_outliers(z_grid, n, f_out=0.05, dz_out=0.30, sig_out=0.12)
        for n in base
    ]

    # 5. Combined realistic worst-case cocktail: dz=+0.004, +10% width, skew=0.5, 2% outliers
    cocktail = []
    for n in base:
        n1 = core.transform_nz(z_grid, n, dz=0.004, stretch=1.10)
        n2 = core.perturb_nz_skew(z_grid, n1, alpha_skew=0.5)
        n3 = core.perturb_nz_outliers(z_grid, n2, f_out=0.02, dz_out=0.30, sig_out=0.12)
        cocktail.append(n3)
    scenarios["combined_cocktail"] = cocktail

    return scenarios


def run_stress_suite(out_path: Path) -> dict:
    t0 = time.time()
    z_grid, src_nz, src_cov = core.load_unions_sources()
    _, lsx_raw_nz, _, _ = core.load_real_lsx_lenses()

    benchmarks = [
        ("LSx-5bin-real", core.build_lsx_design(5, use_real_5bin=True), lsx_raw_nz),
        ("LSx+DeepOpt-6bin", core.build_hybrid_lsx_deepopt_design(6), None),
    ]
    models = ["shift", "shift_stretch", "shift_stretch_out", "pca1", "pca2", "pca3"]

    all_results: dict = {"benchmarks": {}}

    for bname, design, raw_nz in benchmarks:
        print(
            f"\n{'=' * 105}\nBENCHMARK: {bname} ({design.n_bins} lens bins)\n{'=' * 105}"
        )
        scenarios = build_stress_scenarios(z_grid, design, real_raw_nz=raw_nz)
        bench_out: dict = {
            "cross_gg_true": {},
            "cross_gg_false": {},
            "nonlinear_map_checks": {},
        }

        for include_cross in (True, False):
            tag = "cross_gg_true" if include_cross else "cross_gg_false"
            print(
                f"\n--- Clustering mode: {'Auto + Cross-bin gg' if include_cross else 'Auto-only gg'} ---"
            )
            ref_s8 = None
            ref_fom = None

            # Precompute true perturbed data vectors once (same pairs/masks for all photoz_models)
            cfg_ref = core.ThreeXTwoConfig(
                lens_design=design,
                z_grid=z_grid,
                source_nz=src_nz,
                source_dz_cov=src_cov,
                include_cross_gg=include_cross,
                photoz_model="shift",
            )
            m_ref = core.ThreeXTwoModel(cfg_ref)
            d_trues = {
                sname: m_ref.data_vector(m_ref.fid_params, override_lens_nz=nz_true)
                for sname, nz_true in scenarios.items()
            }

            hdr = f"{'Model':<18} {'sig(S8)':>8} {'inf%':>6} {'FoM':>7} | " + " ".join(
                f"{s[:10]:>10}" for s in scenarios
            )
            print(hdr)
            print("-" * len(hdr))

            for pm in models:
                cfg = core.ThreeXTwoConfig(
                    lens_design=design,
                    z_grid=z_grid,
                    source_nz=src_nz,
                    source_dz_cov=src_cov,
                    include_cross_gg=include_cross,
                    photoz_model=pm,
                )
                m = core.ThreeXTwoModel(cfg)
                fres = m.fisher_summary()
                sig_s8 = fres["sigma"]["S_8"]
                sig_om = fres["sigma"]["Omega_m"]
                fom = fres["fom_om_s8"]
                if ref_s8 is None:
                    ref_s8 = sig_s8
                    ref_fom = fom

                inf_pct = 100.0 * (sig_s8 / ref_s8 - 1.0)
                fom_ratio = fom / ref_fom

                scen_res = {}
                bias_strs = []
                for sname, d_true in d_trues.items():
                    bres = m.fisher_bias(d_true, fres)
                    scen_res[sname] = {
                        "delta_S8_sigma": bres["delta_S8_sigma"],
                        "delta_Om_sigma": bres["delta_Om_sigma"],
                        "chi2_raw": bres["chi2_raw"],
                        "chi2_min": bres["chi2_min"],
                    }
                    bias_strs.append(f"{bres['delta_S8_sigma']:+10.3f}")

                bench_out[tag][pm] = {
                    "n_lens_pz_params": sum(
                        1
                        for k in m.param_names
                        if k.startswith(("dz_l_", "s_l_", "fout_l_", "pca_l_"))
                    ),
                    "sigma_S8": sig_s8,
                    "sigma_Om": sig_om,
                    "fom_om_s8": fom,
                    "s8_inflation_pct": inf_pct,
                    "fom_retention": fom_ratio,
                    "max_abs_S8_bias_sigma": max(
                        abs(v["delta_S8_sigma"]) for v in scen_res.values()
                    ),
                    "scenarios": scen_res,
                }
                print(
                    f"{pm:<18} {sig_s8:>8.5f} {inf_pct:>+5.1f}% {fom:>7.1f} | "
                    + " ".join(bias_strs)
                )

                # Run exact nonlinear MAP verification on key worst-case scenarios
                if include_cross and pm in (
                    "shift",
                    "shift_stretch",
                    "shift_stretch_out",
                    "pca2",
                ):
                    for chk_s in (
                        "heavy_kurtosis",
                        "width_plus12pct",
                        "outliers_2pct",
                        "combined_cocktail",
                    ):
                        map_res = m.nonlinear_map_check(d_trues[chk_s], fres)
                        bench_out["nonlinear_map_checks"][f"{pm}__{chk_s}"] = {
                            "fisher_S8_sigma": scen_res[chk_s]["delta_S8_sigma"],
                            "map_S8_sigma": map_res["delta_S8_sigma_map"],
                            "fisher_chi2_min": scen_res[chk_s]["chi2_min"],
                            "map_chi2_min": map_res["chi2_min_map"],
                            "success": map_res["success"],
                        }

        all_results["benchmarks"][bname] = bench_out

    all_results["runtime_sec"] = round(time.time() - t0, 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(
        f"\nSaved photo-z nuisance stress test to {out_path} ({all_results['runtime_sec']:.1f}s)"
    )
    return all_results


if __name__ == "__main__":
    out = (
        Path(__file__).resolve().parent / "results" / "photoz_nuisance_stress_test.json"
    )
    run_stress_suite(out)
