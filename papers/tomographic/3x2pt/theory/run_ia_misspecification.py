"""UNIONS 3x2pt Intrinsic Alignment misspecification matrix & model selection.

Injects 9 physically motivated IA truths — 5 TATT configurations (including DES Y3
best-fit, strong A2, strong b_TA) and 4 red/blue mixture models informed by the
LSx blue-disc alignments and UNIONS v2.0.0 size-crossing measurements — and fits
each with NLA, NLA-z, NLA-perbin, and TATT.

Reports Delta S8 / sigma_S8, Delta Omega_m / sigma_Om, residual chi^2 detectability,
and cross-checks Fisher linear biases against direct nonlinear MAP optimization.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from ia_3x2pt_engine import (
    FIDUCIAL_COSMO,
    IAParams,
    Theory3x2ptTATT,
    build_default_survey,
    build_fit_model,
    build_layout,
    compute_fisher,
    fisher_bias_and_chi2,
    nonlinear_map_fit,
)

# UNIONS v2.0.0 blue shear-weight fractions from Pando
# (intrinsic_alignments/size-alignment-paper/unions-blue-sources-straddle-the-crossing)
F_BLUE = np.array([0.85, 0.79, 0.88, 0.90])
F_RED = 1.0 - F_BLUE


def build_injections() -> dict[str, dict]:
    """Return dictionary of injected IA truth models with provenance notes."""
    # Red/blue mixture profiles
    a1_blue_pooled = np.array([1.06, 0.59, 0.14, -0.27])
    a1_blue_z0 = np.array([0.93, 0.24, -0.33, -0.82])
    a1_blue_tang = np.array([-1.50, -1.50, -1.50, -1.50])
    a1_red_4 = np.full(4, 4.0)
    a1_red_45 = np.full(4, 4.5)

    mix_pooled = (F_RED * a1_red_4 + F_BLUE * a1_blue_pooled).tolist()
    mix_strong = (F_RED * a1_red_4 + F_BLUE * a1_blue_z0).tolist()
    mix_tang = (F_RED * a1_red_45 + F_BLUE * a1_blue_tang).tolist()
    mix_redtatt_a1 = (F_RED * a1_red_45 + F_BLUE * a1_blue_pooled).tolist()
    mix_redtatt_a1d = (F_RED * a1_red_45 * 1.0).tolist()  # b_TA=1 on red spheroids
    mix_redtatt_a2 = (F_RED * (-1.0)).tolist()

    return {
        "TATT-DESY3": {
            "category": "TATT",
            "desc": "DES Y3 best-fit-like TATT (A1=0.70, eta1=-1.7, A2=-1.36, eta2=-2.5, b_TA=1.0)",
            "ia": IAParams(A1=0.70, eta1=-1.7, A2=-1.36, eta2=-2.5, b_TA=1.0),
        },
        "TATT-Moderate": {
            "category": "TATT",
            "desc": "Moderate constant TATT (A1=0.83, A2=-1.0, b_TA=1.0, eta1=eta2=0)",
            "ia": IAParams(A1=0.83, eta1=0.0, A2=-1.0, eta2=0.0, b_TA=1.0),
        },
        "TATT-StrongA2": {
            "category": "TATT",
            "desc": "Strong tidal torquing (A1=0.50, eta1=-1.0, A2=-2.5, eta2=-2.0, b_TA=1.0)",
            "ia": IAParams(A1=0.50, eta1=-1.0, A2=-2.5, eta2=-2.0, b_TA=1.0),
        },
        "TATT-StrongBTA": {
            "category": "TATT",
            "desc": "Strong density weighting (A1=1.0, b_TA=2.0, A2=0, eta1=eta2=0)",
            "ia": IAParams(A1=1.0, eta1=0.0, A2=0.0, eta2=0.0, b_TA=2.0),
        },
        "TATT-PosA2": {
            "category": "TATT",
            "desc": "Positive A2 TATT (A1=0.50, eta1=1.0, A2=+2.0, eta2=0.0, b_TA=1.0)",
            "ia": IAParams(A1=0.50, eta1=1.0, A2=2.0, eta2=0.0, b_TA=1.0),
        },
        "Mix-SizeCross": {
            "category": "RedBlueMix",
            "desc": f"UNIONS v2 pooled LSx size-crossing blue + red A1=4.0 -> A1_mix={[round(x, 2) for x in mix_pooled]}",
            "ia": IAParams(A1_bins=mix_pooled, A2=0.0, b_TA=0.0, eta1=0.0, eta2=0.0),
        },
        "Mix-StrongCross": {
            "category": "RedBlueMix",
            "desc": f"UNIONS v2 z0 LSx size-crossing blue (sign flip!) + red A1=4.0 -> A1_mix={[round(x, 2) for x in mix_strong]}",
            "ia": IAParams(A1_bins=mix_strong, A2=0.0, b_TA=0.0, eta1=0.0, eta2=0.0),
        },
        "Mix-TangentialBlue": {
            "category": "RedBlueMix",
            "desc": f"LSx large-disc tangential blue (A1=-1.5) + red (A1=+4.5), non-monotonic -> A1_mix={[round(x, 2) for x in mix_tang]}",
            "ia": IAParams(A1_bins=mix_tang, A2=0.0, b_TA=0.0, eta1=0.0, eta2=0.0),
        },
        "Mix-RedTATT-BlueLin": {
            "category": "RedBlueMix",
            "desc": f"Red TATT (A1=4.5, b_TA=1, A2=-1) + Blue linear size-crossing -> A1_mix={[round(x, 2) for x in mix_redtatt_a1]}",
            "ia": IAParams(
                A1_bins=mix_redtatt_a1,
                A1delta_bins=mix_redtatt_a1d,
                A2_bins=mix_redtatt_a2,
                eta1=0.0,
                eta2=0.0,
            ),
        },
    }


def run_suite(out_path: Path) -> dict:
    t_start = time.time()
    injections = build_injections()
    fit_models = ["nla", "nla_z", "nla_perbin", "tatt"]

    # Fiducial IA for Fisher expansion: DES-Y3-like TATT for TATT model (so eta2/b_TA
    # derivatives are non-degenerate), and NLA A1=0.83 for NLA/NLA-z/NLA-perbin
    ia_fid_nla = IAParams(A1=0.83, eta1=0.0, A2=0.0, eta2=0.0, b_TA=0.0)
    ia_fid_tatt = IAParams(A1=0.70, eta1=-1.7, A2=-1.0, eta2=-2.0, b_TA=1.0)

    results = {"meta": {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}, "surveys": {}}

    # Run on (1) UNIONS v2 x LSx 3x2pt (fiducial), (2) UNIONS v2 x (LSx + frostz_hi) 3x2pt,
    # and (3) UNIONS v2 Cosmic Shear only
    configs = [
        ("unions_lsx_3x2pt", "lsx", ("gg", "gl", "ll")),
        ("unions_lsx_frostz_3x2pt", "lsx_frostz", ("gg", "gl", "ll")),
        ("unions_shear_only", "lsx", ("ll",)),
    ]

    for cfg_name, lens_kind, families in configs:
        print(f"\n=== Running misspecification matrix for {cfg_name} ===")
        survey = build_default_survey(lens_kind, shear_ell_range=(300.0, 1600.0))
        engine = Theory3x2ptTATT(survey)
        layout = build_layout(survey, engine.cosmo_fid, families=families)

        cls_fid = engine.compute_all_cls(FIDUCIAL_COSMO, ia_fid_nla)
        cov = engine.compute_covariance(cls_fid, layout)

        # Precompute injected data vectors
        d_inj = {}
        for inj_name, spec in injections.items():
            cls_inj = engine.compute_all_cls(FIDUCIAL_COSMO, spec["ia"])
            d_inj[inj_name] = engine.pack_vector(cls_inj, layout)

        # Precompute Fisher matrices for each fit model
        fishers = {}
        models = {}
        for fm in fit_models:
            ia_f = ia_fid_tatt if fm == "tatt" else ia_fid_nla
            m = build_fit_model(survey, fm, families=families, ia_fid=ia_f)
            t1 = time.time()
            f = compute_fisher(engine, layout, m, cov)
            print(
                f"  Fisher {fm:10s} ({time.time() - t1:5.1f}s): "
                f"sigma(S8)={f['sigmas']['S8']:.4f}, sigma(Om)={f['sigmas']['Omega_m']:.4f}"
            )
            models[fm] = m
            fishers[fm] = f

        matrix = {}
        for inj_name, spec in injections.items():
            matrix[inj_name] = {
                "desc": spec["desc"],
                "category": spec["category"],
                "fits": {},
            }
            for fm in fit_models:
                res = fisher_bias_and_chi2(d_inj[inj_name], fishers[fm], models[fm])
                matrix[inj_name]["fits"][fm] = {
                    "dS8": res["dS8"],
                    "sigma_S8": res["sigma_S8"],
                    "dS8_over_sigma": res["dS8_over_sigma"],
                    "dOm": res["dOm"],
                    "sigma_Om": res["sigma_Om"],
                    "dOm_over_sigma": res["dOm_over_sigma"],
                    "chi2_raw": res["chi2_raw"],
                    "chi2_resid": res["chi2_resid"],
                    "chi2_tot": res["chi2_tot"],
                }
            row_str = " | ".join(
                f"{fm}: dS8/s={matrix[inj_name]['fits'][fm]['dS8_over_sigma']:+.2f}, "
                f"chi2={matrix[inj_name]['fits'][fm]['chi2_resid']:.1f}"
                for fm in fit_models
            )
            print(f"  {inj_name:20s} -> {row_str}")

        # Nonlinear MAP cross-check on key injections for unions_lsx_3x2pt
        map_checks = {}
        if cfg_name == "unions_lsx_3x2pt":
            print("\n  --- Nonlinear MAP cross-check (unions_lsx_3x2pt) ---")
            key_injs = [
                "TATT-DESY3",
                "TATT-StrongA2",
                "Mix-StrongCross",
                "Mix-TangentialBlue",
            ]
            for inj_name in key_injs:
                map_checks[inj_name] = {}
                for fm in ["nla", "nla_z", "nla_perbin", "tatt"]:
                    # Run from both fiducial and Fisher linear start, keeping the lower chi2_tot
                    f_res = fisher_bias_and_chi2(
                        d_inj[inj_name], fishers[fm], models[fm]
                    )
                    t_init = models[fm].fiducial + np.array(
                        [f_res["biases"][k] for k in models[fm].param_names]
                    )
                    t1 = time.time()
                    mres_fid = nonlinear_map_fit(
                        engine,
                        layout,
                        models[fm],
                        cov,
                        d_inj[inj_name],
                        theta_init=models[fm].fiducial,
                        max_nfev=15,
                        fisher_res=fishers[fm],
                    )
                    mres_fsh = nonlinear_map_fit(
                        engine,
                        layout,
                        models[fm],
                        cov,
                        d_inj[inj_name],
                        theta_init=t_init,
                        max_nfev=15,
                        fisher_res=fishers[fm],
                    )
                    mres = (
                        mres_fid
                        if mres_fid["chi2_tot"] <= mres_fsh["chi2_tot"]
                        else mres_fsh
                    )
                    sig_s8 = fishers[fm]["sigmas"]["S8"]
                    sig_om = fishers[fm]["sigmas"]["Omega_m"]
                    map_checks[inj_name][fm] = {
                        "success": mres["success"],
                        "nfev": mres["nfev"],
                        "dS8": mres["dS8"],
                        "dS8_over_sigma": mres["dS8"] / sig_s8,
                        "dOm": mres["dOm"],
                        "dOm_over_sigma": mres["dOm"] / sig_om,
                        "chi2_resid": mres["chi2_resid"],
                        "chi2_tot": mres["chi2_tot"],
                        "fisher_dS8_over_sigma": f_res["dS8_over_sigma"],
                        "fisher_chi2_resid": f_res["chi2_resid"],
                    }
                    print(
                        f"    MAP {inj_name:18s} / {fm:10s} ({time.time() - t1:4.1f}s, nfev={mres['nfev']:2d}): "
                        f"dS8/s={mres['dS8'] / sig_s8:+.2f} (Fisher {f_res['dS8_over_sigma']:+.2f}), "
                        f"chi2={mres['chi2_resid']:.2f} (Fisher {f_res['chi2_resid']:.2f})"
                    )

        results["surveys"][cfg_name] = {
            "n_data": layout.n_data,
            "n_pairs": len(layout.pairs),
            "sigmas": {fm: fishers[fm]["sigmas"] for fm in fit_models},
            "matrix": matrix,
            "nonlinear_map_checks": map_checks,
        }

    results["meta"]["wall_seconds"] = round(time.time() - t_start, 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(
        f"\nSaved misspecification matrix to {out_path} ({results['meta']['wall_seconds']}s)"
    )
    return results


if __name__ == "__main__":
    out = Path(__file__).parent / "results" / "ia_misspecification_matrix.json"
    run_suite(out)
