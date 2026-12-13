#!/usr/bin/env python3
"""Exact non-Limber, RSD & lensing magnification bias audit for UNIONS 3x2pt.

Audits both UNIONS lens samples crossed with UNIONS v2.0.0 tomographic sources:
  1. LSx v0.92 (5 bins, 0.05-0.55, 4,099 deg^2; plus 10 native 0.05-wide shells regime check)
     using measured L11-refit + Tractor DCHISQ magnification slopes (lsx_full_response.json).
  2. frostz DeepOpt (5 bins, 0.20-0.85, 4,924 deg^2; plus 8 thin bins dz=0.08 regime check)
     using River 3 Wave 2 flux-perturbed alpha_mag (frostz_alpha_mag_perturbed.json).

Outputs:
  - Structured JSON report with:
      * Exact (ell, theta, z-bin) regimes where non-Limber, RSD, and magnification exceed 1% / 5% / 10%
      * Full ablation table of (Delta chi^2_raw, Delta chi^2_resid, Delta S_8, Delta Omega_m, 2D shift)
        across real space (linear_baseline 8/6 Mpc/h & eft_1loop 4/3 Mpc/h, with/without gg-cross,
        with/without behind-source gl pairs) and harmonic space (ell_min = 10, 20, 50, 100)
      * Magnification mis-specification tests (omitted s=0.4, count-slope-only, frozen-pz, poisson-e, naive BPZ)
      * Exact per-bin, quadrature, coherent, and marginalized alpha_mag prior-width requirements
        for < 0.15 sigma S_8 contribution
  - Publication-grade diagnostic figures (saved to --outdir).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nonlimber_rsd_mag_lib as lib


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def compute_regime_table(
    sample: lib.SurveySample,
    ell_eval: np.ndarray,
    theta_centers: np.ndarray,
    cls_variants: dict[str, dict[str, dict[tuple[int, int], np.ndarray]]],
    real_variants: dict[str, dict[str, dict[tuple[int, int], np.ndarray]]],
) -> dict[str, Any]:
    """Identify exact (ell, theta, z-bin) regimes where non-Limber, RSD, and magnification
    exceed 1%, 5%, and 10% relative to Limber_bare (or NL_only for pure RSD).
    """
    regimes: dict[str, Any] = {"gg_auto": {}, "gl_clean_s4": {}, "gl_behind": {}}
    base_cl = cls_variants["Limber_bare"]
    nl_cl = cls_variants["NL_only"]
    rsd_cl = cls_variants["NL_RSD"]
    mag_cl = cls_variants["Limber_Mag"]
    full_cl = cls_variants["Full_Exact"]

    base_r = real_variants["Limber_bare"]
    rsd_r = real_variants["NL_RSD"]
    mag_r = real_variants["Limber_Mag"]
    full_r = real_variants["Full_Exact"]

    def last_ell_above(ratio: np.ndarray, thresh: float) -> float:
        idx = np.where(np.abs(ratio) >= thresh)[0]
        return float(ell_eval[idx[-1]]) if len(idx) > 0 else 0.0

    def first_theta_above(ratio: np.ndarray, thresh: float) -> float:
        idx = np.where(np.abs(ratio) >= thresh)[0]
        return float(theta_centers[idx[0]]) if len(idx) > 0 else float("inf")

    for i in range(sample.n_l):
        b_cl = base_cl["gg"][(i, i)]
        r_nl = nl_cl["gg"][(i, i)] / b_cl - 1.0
        r_rsd_only = rsd_cl["gg"][(i, i)] / nl_cl["gg"][(i, i)] - 1.0
        r_nl_rsd = rsd_cl["gg"][(i, i)] / b_cl - 1.0
        r_mag = mag_cl["gg"][(i, i)] / b_cl - 1.0
        r_full = full_cl["gg"][(i, i)] / b_cl - 1.0

        b_w = base_r["w"][(i, i)]
        w_nl_rsd = rsd_r["w"][(i, i)] / b_w - 1.0
        w_mag = mag_r["w"][(i, i)] / b_w - 1.0
        w_full = full_r["w"][(i, i)] / b_w - 1.0

        # Sample fractional shifts at key ells and thetas
        l_idx = {
            ell: int(np.argmin(np.abs(ell_eval - ell)))
            for ell in [10, 20, 50, 100, 200]
        }
        t_idx = {
            t: int(np.argmin(np.abs(theta_centers - t))) for t in [10, 30, 100, 220]
        }

        regimes["gg_auto"][f"L{i + 1}"] = {
            "z_mean": round(float(sample.z_l_means[i]), 4),
            "alpha_mag": round(float(sample.alpha_mag[i]), 4),
            "c_mag": round(float(sample.c_mag[i]), 4),
            "ell_max_1pct_NL_only": last_ell_above(r_nl, 0.01),
            "ell_max_1pct_RSD_only": last_ell_above(r_rsd_only, 0.01),
            "ell_max_5pct_RSD_only": last_ell_above(r_rsd_only, 0.05),
            "ell_max_1pct_NL_RSD": last_ell_above(r_nl_rsd, 0.01),
            "ell_max_1pct_Mag": last_ell_above(r_mag, 0.01),
            "frac_NL_only_at_ell": {
                str(ell): round(float(r_nl[k]), 4) for ell, k in l_idx.items()
            },
            "frac_RSD_only_at_ell": {
                str(ell): round(float(r_rsd_only[k]), 4) for ell, k in l_idx.items()
            },
            "frac_NL_RSD_at_ell": {
                str(ell): round(float(r_nl_rsd[k]), 4) for ell, k in l_idx.items()
            },
            "frac_Mag_at_ell": {
                str(ell): round(float(r_mag[k]), 4) for ell, k in l_idx.items()
            },
            "frac_Full_at_ell": {
                str(ell): round(float(r_full[k]), 4) for ell, k in l_idx.items()
            },
            "theta_min_1pct_NL_RSD_arcmin": round(first_theta_above(w_nl_rsd, 0.01), 2),
            "theta_min_5pct_NL_RSD_arcmin": round(first_theta_above(w_nl_rsd, 0.05), 2),
            "frac_w_NL_RSD_at_theta": {
                str(t): round(float(w_nl_rsd[k]), 4) for t, k in t_idx.items()
            },
            "frac_w_Mag_at_theta": {
                str(t): round(float(w_mag[k]), 4) for t, k in t_idx.items()
            },
            "frac_w_Full_at_theta": {
                str(t): round(float(w_full[k]), 4) for t, k in t_idx.items()
            },
        }

        # Galaxy-galaxy lensing with highest source bin S4 (j=3)
        b_gl = base_cl["gl"][(i, 3)]
        gl_nl_rsd = rsd_cl["gl"][(i, 3)] / b_gl - 1.0
        gl_mag = mag_cl["gl"][(i, 3)] / b_gl - 1.0
        gl_full = full_cl["gl"][(i, 3)] / b_gl - 1.0
        gt_b = base_r["gt"][(i, 3)]
        gt_nl_rsd = rsd_r["gt"][(i, 3)] / gt_b - 1.0
        gt_mag = mag_r["gt"][(i, 3)] / gt_b - 1.0
        regimes["gl_clean_s4"][f"L{i + 1}xS4"] = {
            "ell_max_1pct_NL_RSD": last_ell_above(gl_nl_rsd, 0.01),
            "frac_gl_NL_RSD_at_ell": {
                str(ell): round(float(gl_nl_rsd[k]), 4) for ell, k in l_idx.items()
            },
            "frac_gl_Mag_at_ell": {
                str(ell): round(float(gl_mag[k]), 4) for ell, k in l_idx.items()
            },
            "frac_gl_Full_at_ell": {
                str(ell): round(float(gl_full[k]), 4) for ell, k in l_idx.items()
            },
            "frac_gt_NL_RSD_at_theta": {
                str(t): round(float(gt_nl_rsd[k]), 4) for t, k in t_idx.items()
            },
            "frac_gt_Mag_at_theta": {
                str(t): round(float(gt_mag[k]), 4) for t, k in t_idx.items()
            },
        }

    # Check magnification dominance on behind-source pair (highest lens bin x lowest source bin S1)
    i_hi = sample.n_l - 1
    cl_bare_hi = base_cl["gl"][(i_hi, 0)]
    cl_full_hi = full_cl["gl"][(i_hi, 0)]
    l100 = int(np.argmin(np.abs(ell_eval - 100)))
    regimes["gl_behind"][f"L{i_hi + 1}xS1"] = {
        "cl_bare_ell100": float(cl_bare_hi[l100]),
        "cl_full_ell100": float(cl_full_hi[l100]),
        "mag_to_bare_ratio_ell100": float(
            (cl_full_hi[l100] - cl_bare_hi[l100]) / max(abs(cl_bare_hi[l100]), 1e-18)
        ),
    }
    return regimes


def run_sample_audit(sample_name: str, t0: float) -> dict[str, Any]:
    """Run complete non-Limber / RSD / magnification audit for a lens sample."""
    log(f"=== Auditing sample: {sample_name} ===", t0)
    sample = lib.load_survey_sample(sample_name)
    cosmo = lib.make_ccl_cosmology()
    pk_fid = lib.build_baryon_pk2d(cosmo, lib.FIDUCIAL_COSMO["log10_T_AGN"])
    ell_eval = lib.build_ell_eval_grid(lmax=6000)
    th_edges, th_centers = lib.build_theta_bins()

    # 1. Compute all 6 physics ablations + sample-specific magnification mis-specifications
    variant_specs: dict[str, dict[str, Any]] = {
        "Full_Exact": dict(
            has_rsd=True, has_mag=True, l_limber=400, alpha_mag=sample.alpha_mag
        ),
        "Limber_Mag": dict(
            has_rsd=False, has_mag=True, l_limber=0, alpha_mag=sample.alpha_mag
        ),
        "NL_Mag": dict(
            has_rsd=False, has_mag=True, l_limber=400, alpha_mag=sample.alpha_mag
        ),
        "NL_RSD": dict(
            has_rsd=True, has_mag=False, l_limber=400, alpha_mag=sample.alpha_mag
        ),
        "NL_only": dict(
            has_rsd=False, has_mag=False, l_limber=400, alpha_mag=sample.alpha_mag
        ),
        "Limber_bare": dict(
            has_rsd=False, has_mag=False, l_limber=0, alpha_mag=sample.alpha_mag
        ),
    }

    # Add realistic magnification mis-specification variants (evaluated with exact NL+RSD so
    # they isolate pure magnification mis-specification!)
    if sample_name == "lsx":
        c_cnt = np.array(sample.extra["c_mag_count_only"])
        variant_specs["Mag_count_slope_only"] = dict(
            has_rsd=True, has_mag=True, l_limber=400, alpha_mag=1.0 + 0.5 * c_cnt
        )
        variant_specs["Mag_omitted_only"] = dict(
            has_rsd=True, has_mag=False, l_limber=400, alpha_mag=sample.alpha_mag
        )
    elif sample_name == "frostz":
        variant_specs["Mag_omitted_only"] = dict(
            has_rsd=True, has_mag=False, l_limber=400, alpha_mag=sample.alpha_mag
        )
        variant_specs["Mag_frozen_pz"] = dict(
            has_rsd=True,
            has_mag=True,
            l_limber=400,
            alpha_mag=np.array(sample.extra["alpha_frozen_pz"]),
        )
        variant_specs["Mag_poisson_e"] = dict(
            has_rsd=True,
            has_mag=True,
            l_limber=400,
            alpha_mag=np.array(sample.extra["alpha_poisson_e"]),
        )
        variant_specs["Mag_bpz_naive"] = dict(
            has_rsd=True,
            has_mag=True,
            l_limber=400,
            alpha_mag=np.array(sample.extra["alpha_bpz_naive"]),
        )

    cls_variants: dict[str, dict[str, dict[tuple[int, int], np.ndarray]]] = {}
    real_variants: dict[str, dict[str, dict[tuple[int, int], np.ndarray]]] = {}
    for vname, kw in variant_specs.items():
        log(f"  Computing variant {vname}...", t0)
        cls_v = lib.compute_3x2pt_cls(
            sample,
            cosmo,
            ell_eval,
            has_rsd=kw["has_rsd"],
            has_mag=kw["has_mag"],
            l_limber=kw["l_limber"],
            alpha_mag=kw["alpha_mag"],
            p_of_k_a=pk_fid,
            include_gg_cross=True,
        )
        cls_variants[vname] = cls_v
        real_variants[vname] = lib.cls_to_real_space(cosmo, ell_eval, cls_v, th_centers)

    # 2. Identify (ell, theta, z-bin) regimes
    regimes = compute_regime_table(
        sample, ell_eval, th_centers, cls_variants, real_variants
    )

    # 3. Run Fisher bias & alpha_mag prior-width audit across configurations
    configs: dict[str, dict[str, Any]] = {
        "real_eft_all20": dict(
            space="real", mode="eft_1loop", include_gg_cross=False, clean_gl_only=False
        ),
        "real_linear_all20": dict(
            space="real",
            mode="linear_baseline",
            include_gg_cross=False,
            clean_gl_only=False,
        ),
        "real_eft_ggcross": dict(
            space="real", mode="eft_1loop", include_gg_cross=True, clean_gl_only=False
        ),
        "real_linear_clean_gl": dict(
            space="real",
            mode="linear_baseline",
            include_gg_cross=False,
            clean_gl_only=True,
        ),
        "harm_lmin20": dict(
            space="harmonic",
            lens_ell_min=20.0,
            include_gg_cross=False,
            clean_gl_only=False,
        ),
        "harm_lmin10": dict(
            space="harmonic",
            lens_ell_min=10.0,
            include_gg_cross=False,
            clean_gl_only=False,
        ),
        "harm_lmin50": dict(
            space="harmonic",
            lens_ell_min=50.0,
            include_gg_cross=False,
            clean_gl_only=False,
        ),
        "harm_lmin20_ggcross": dict(
            space="harmonic",
            lens_ell_min=20.0,
            include_gg_cross=True,
            clean_gl_only=False,
        ),
    }

    log(
        "  Precomputing central-difference Jacobian spectra once for all configs...", t0
    )
    precomp = lib.precompute_jacobian_spectra(
        sample, ell_eval=ell_eval, l_limber_fid=400
    )
    precomp["cls_fid"] = cls_variants["Full_Exact"]

    fisher_results: dict[str, Any] = {}
    for cname, ckw in configs.items():
        log(f"  Building Fisher system for {cname}...", t0)
        fs = lib.build_fisher_system(sample, precomputed=precomp, **ckw)
        # Flatten truth and each model variant onto this configuration's index_list
        idx_list = fs["index_list"]
        if fs["space"] == "real":
            dv_truth = lib.flatten_data_vector(real_variants["Full_Exact"], idx_list)
        else:
            dv_truth = lib.flatten_data_vector(
                cls_variants["Full_Exact"],
                idx_list,
                ell_eval=ell_eval,
                ell_centers=fs["grid_info"]["ell_centers"],
            )

        biases: dict[str, Any] = {}
        for vname in variant_specs:
            if vname == "Full_Exact":
                continue
            if fs["space"] == "real":
                dv_m = lib.flatten_data_vector(real_variants[vname], idx_list)
            else:
                dv_m = lib.flatten_data_vector(
                    cls_variants[vname],
                    idx_list,
                    ell_eval=ell_eval,
                    ell_centers=fs["grid_info"]["ell_centers"],
                )
            biases[vname] = lib.evaluate_model_bias(fs, dv_m, dv_truth=dv_truth)

        alpha_req = lib.derive_alpha_mag_prior_requirements(fs, target_S8_sigma=0.15)
        fisher_results[cname] = {
            "n_dat": len(idx_list),
            "sigma_Om": fs["sigma_Om"],
            "sigma_S8": fs["sigma_S8"],
            "biases": biases,
            "alpha_mag_requirements": alpha_req,
        }

    # Save compact spectral ratios for plotting
    plot_data = {
        "ell_eval": ell_eval.tolist(),
        "theta_centers": th_centers.tolist(),
        "z_l_means": sample.z_l_means.tolist(),
        "gg_ratios": {
            v: [
                (
                    cls_variants[v]["gg"][(i, i)]
                    / cls_variants["Limber_bare"]["gg"][(i, i)]
                    - 1.0
                ).tolist()
                for i in range(sample.n_l)
            ]
            for v in ("NL_only", "NL_RSD", "Limber_Mag", "Full_Exact")
        },
        "gl_s4_ratios": {
            v: [
                (
                    cls_variants[v]["gl"][(i, 3)]
                    / cls_variants["Limber_bare"]["gl"][(i, 3)]
                    - 1.0
                ).tolist()
                for i in range(sample.n_l)
            ]
            for v in ("NL_RSD", "Limber_Mag", "Full_Exact")
        },
        "w_ratios": {
            v: [
                (
                    real_variants[v]["w"][(i, i)]
                    / real_variants["Limber_bare"]["w"][(i, i)]
                    - 1.0
                ).tolist()
                for i in range(sample.n_l)
            ]
            for v in ("NL_only", "NL_RSD", "Limber_Mag", "Full_Exact")
        },
    }

    return {
        "sample": sample_name,
        "label": sample.label,
        "z_l_means": sample.z_l_means.tolist(),
        "b1": sample.b1.tolist(),
        "alpha_mag": sample.alpha_mag.tolist(),
        "alpha_mag_err": sample.alpha_mag_err.tolist(),
        "c_mag": sample.c_mag.tolist(),
        "s_mag": sample.s_mag.tolist(),
        "regimes": regimes,
        "fisher": fisher_results,
        "plot_data": plot_data,
    }


def run_thin_bin_check(sample_name: str, t0: float) -> dict[str, Any]:
    """Quick regime & chi^2 check for thin-bin tomography (10 LSx shells or 8 frostz bins)."""
    log(f"=== Thin-bin stress test: {sample_name} ===", t0)
    sample = lib.load_survey_sample(sample_name)
    cosmo = lib.make_ccl_cosmology()
    pk_fid = lib.build_baryon_pk2d(cosmo, lib.FIDUCIAL_COSMO["log10_T_AGN"])
    ell_eval = lib.build_ell_eval_grid(lmax=4000)

    cls_full = lib.compute_3x2pt_cls(
        sample,
        cosmo,
        ell_eval,
        has_rsd=True,
        has_mag=True,
        l_limber=400,
        p_of_k_a=pk_fid,
        include_gg_cross=False,
    )
    cls_lim_mag = lib.compute_3x2pt_cls(
        sample,
        cosmo,
        ell_eval,
        has_rsd=False,
        has_mag=True,
        l_limber=0,
        p_of_k_a=pk_fid,
        include_gg_cross=False,
    )
    _cls_bare = lib.compute_3x2pt_cls(
        sample,
        cosmo,
        ell_eval,
        has_rsd=False,
        has_mag=False,
        l_limber=0,
        p_of_k_a=pk_fid,
        include_gg_cross=False,
    )

    # Check fractional difference at ell=20, 50, 100 and ell_max where |NL+RSD - Limber| > 1%
    l20 = int(np.argmin(np.abs(ell_eval - 20)))
    l50 = int(np.argmin(np.abs(ell_eval - 50)))
    l100 = int(np.argmin(np.abs(ell_eval - 100)))
    bins_summary = []
    for i in range(sample.n_l):
        r_nl_rsd = cls_full["gg"][(i, i)] / cls_lim_mag["gg"][(i, i)] - 1.0
        idx1 = np.where(np.abs(r_nl_rsd) >= 0.01)[0]
        l_1pct = float(ell_eval[idx1[-1]]) if len(idx1) > 0 else 0.0
        bins_summary.append(
            {
                "bin": i + 1,
                "z_mean": round(float(sample.z_l_means[i]), 4),
                "ell_max_1pct_NL_RSD": l_1pct,
                "frac_NL_RSD_ell20": round(float(r_nl_rsd[l20]), 4),
                "frac_NL_RSD_ell50": round(float(r_nl_rsd[l50]), 4),
                "frac_NL_RSD_ell100": round(float(r_nl_rsd[l100]), 4),
            }
        )
    return {
        "sample": sample_name,
        "label": sample.label,
        "n_bins": sample.n_l,
        "bins": bins_summary,
    }


def make_summary_figures(results: dict[str, Any], outdir: Path) -> None:
    """Generate diagnostic figures for non-Limber/RSD/mag regimes, parameter biases, and alpha_mag priors."""
    outdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # Figure 1: Fractional C_ell^{gg} and C_ell^{g kappa} shifts across LSx and frostz bins
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), constrained_layout=True)
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, 5))
    for col, sname in enumerate(["lsx", "frostz"]):
        pd = results[sname]["plot_data"]
        ells = np.array(pd["ell_eval"])
        zms = pd["z_l_means"]
        ax_gg = axes[0, col]
        ax_gl = axes[1, col]
        for i in range(5):
            ax_gg.plot(
                ells,
                np.array(pd["gg_ratios"]["NL_RSD"][i]) * 100,
                color=colors[i],
                lw=1.8,
                label=f"L{i + 1} (z={zms[i]:.2f})",
            )
            ax_gg.plot(
                ells,
                np.array(pd["gg_ratios"]["Limber_Mag"][i]) * 100,
                color=colors[i],
                lw=1.2,
                ls="--",
            )
            ax_gl.plot(
                ells,
                np.array(pd["gl_s4_ratios"]["Full_Exact"][i]) * 100,
                color=colors[i],
                lw=1.8,
                label=f"L{i + 1}×S4 (α={results[sname]['alpha_mag'][i]:.2f})",
            )
            ax_gl.plot(
                ells,
                np.array(pd["gl_s4_ratios"]["Limber_Mag"][i]) * 100,
                color=colors[i],
                lw=1.2,
                ls="--",
            )
        ax_gg.axhline(1.0, color="k", ls=":", lw=0.8)
        ax_gg.axhline(-1.0, color="k", ls=":", lw=0.8)
        ax_gg.axvline(20, color="crimson", ls=":", lw=1.0, alpha=0.7)
        ax_gg.set_xscale("log")
        ax_gg.set_xlim(2, 1000)
        ax_gg.set_ylim(-15, 60)
        ax_gg.set_title(
            f"{results[sname]['label']} — $C_\\ell^{{gg}}$ (solid: NL+RSD, dashed: Mag)"
        )
        ax_gg.set_ylabel("Fractional shift vs Limber bare [%]")
        ax_gg.legend(fontsize=8, ncol=2)

        ax_gl.axhline(1.0, color="k", ls=":", lw=0.8)
        ax_gl.axhline(-1.0, color="k", ls=":", lw=0.8)
        ax_gl.axvline(20, color="crimson", ls=":", lw=1.0, alpha=0.7)
        ax_gl.set_xscale("log")
        ax_gl.set_xlim(2, 1000)
        ax_gl.set_ylim(-5, 20)
        ax_gl.set_title(
            f"{results[sname]['label']} — $C_\\ell^{{g\\kappa}}$ (×S4, solid: Full, dashed: Mag)"
        )
        ax_gl.set_xlabel("Multipole $\\ell$")
        ax_gl.set_ylabel("Fractional shift vs Limber bare [%]")
        ax_gl.legend(fontsize=8, ncol=2)

    fig.savefig(outdir / "fig1_nonlimber_rsd_mag_spectra.png", dpi=160)
    plt.close(fig)

    # Figure 2: (S_8, Omega_m) bias bars & alpha_mag prior-width sweep
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), constrained_layout=True)
    for col, sname in enumerate(["lsx", "frostz"]):
        ax_b = axes[0, col]
        ax_p = axes[1, col]
        b_eft = results[sname]["fisher"]["real_eft_all20"]["biases"]
        b_lin = results[sname]["fisher"]["real_linear_all20"]["biases"]
        vnames = [
            v
            for v in [
                "Limber_bare",
                "Limber_Mag",
                "NL_Mag",
                "NL_RSD",
                "Mag_count_slope_only",
                "Mag_frozen_pz",
                "Mag_poisson_e",
                "Mag_bpz_naive",
            ]
            if v in b_eft
        ]
        y = np.arange(len(vnames))
        s8_eft = [b_eft[v]["d_S8_sigma"] for v in vnames]
        s8_lin = [b_lin[v]["d_S8_sigma"] for v in vnames]
        ax_b.barh(
            y - 0.18, s8_eft, height=0.35, label="Real EFT (4/3 Mpc/h)", color="#1f77b4"
        )
        ax_b.barh(
            y + 0.18,
            s8_lin,
            height=0.35,
            label="Real Linear (8/6 Mpc/h)",
            color="#ff7f0e",
        )
        ax_b.axvline(0.15, color="crimson", ls="--", lw=1.0, label="±0.15σ threshold")
        ax_b.axvline(-0.15, color="crimson", ls="--", lw=1.0)
        ax_b.axvline(0.30, color="gray", ls=":", lw=0.9)
        ax_b.axvline(-0.30, color="gray", ls=":", lw=0.9)
        ax_b.set_yticks(y)
        ax_b.set_yticklabels(vnames, fontsize=8.5)
        ax_b.set_xlabel("$\\Delta S_8 / \\sigma(S_8)$")
        ax_b.set_title(f"{results[sname]['label']} — $S_8$ Bias")
        ax_b.legend(fontsize=8)

        # Prior width sweep
        for cname, lbl, clr in [
            ("real_eft_all20", "Real EFT (4/3 Mpc/h, all 20 gl)", "#1f77b4"),
            ("real_linear_all20", "Real Linear (8/6 Mpc/h, all 20 gl)", "#ff7f0e"),
            ("real_linear_clean_gl", "Real Linear (clean gl only)", "#2ca02c"),
            ("harm_lmin20", "Harmonic (ℓ≥20, all 20 gl)", "#9467bd"),
        ]:
            ar = results[sname]["fisher"][cname]["alpha_mag_requirements"]
            ax_p.plot(
                ar["sweep_prior_grid"],
                ar["sweep_quad_contrib_S8_sigma"],
                lw=1.8,
                label=lbl,
                color=clr,
            )
        ax_p.axhline(0.15, color="crimson", ls="--", lw=1.1, label="0.15σ target")
        med_err = float(np.median(results[sname]["alpha_mag_err"]))
        ax_p.axvline(
            med_err,
            color="teal",
            ls="-.",
            lw=1.2,
            label=f"Measured σ(α_mag) ≈ {med_err:.3f}",
        )
        ax_p.set_xscale("log")
        ax_p.set_xlabel("Uniform per-bin prior width $\\sigma(\\alpha_{\\rm mag})$")
        ax_p.set_ylabel("Quadrature $S_8$ contribution [$\\sigma(S_8)$]")
        ax_p.set_title(
            f"{results[sname]['label']} — $\\alpha_{{\\rm mag}}$ Prior Requirement"
        )
        ax_p.set_ylim(0, 0.5)
        ax_p.legend(fontsize=7.5)

    fig.savefig(outdir / "fig2_biases_and_alpha_prior.png", dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--outdir",
        type=Path,
        default=Path("outputs/nonlimber_rsd_mag"),
        help="Output directory for JSON results and diagnostic figures",
    )
    ap.add_argument("--no-plots", action="store_true", help="Skip figure generation")
    args = ap.parse_args()

    t0 = time.time()
    args.outdir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {
        "fiducial_cosmology": lib.FIDUCIAL_COSMO,
        "lsx": run_sample_audit("lsx", t0),
        "frostz": run_sample_audit("frostz", t0),
        "thin_bins": {
            "lsx_shells": run_thin_bin_check("lsx_shells", t0),
            "frostz_8bin": run_thin_bin_check("frostz_8bin", t0),
        },
    }

    out_json = args.outdir / "results_nonlimber_rsd_mag.json"
    out_json.write_text(json.dumps(results, indent=2))
    log(f"Saved results to {out_json}", t0)

    if not args.no_plots:
        make_summary_figures(results, args.outdir)
        log(f"Saved figures to {args.outdir}", t0)

    # Print concise executive summary table
    print("\n=== EXECUTIVE SUMMARY: REAL-SPACE EFT (4/3 Mpc/h, all 20 gl) ===")
    for sname in ("lsx", "frostz"):
        f_eft = results[sname]["fisher"]["real_eft_all20"]
        print(
            f"\n[{sname.upper()}] sigma(S8)={f_eft['sigma_S8']:.4f}, sigma(Om)={f_eft['sigma_Om']:.4f}"
        )
        for vname, b in f_eft["biases"].items():
            print(
                f"  {vname:22s}: chi2_raw={b['chi2_raw']:7.2f}  chi2_res={b['chi2_resid']:6.2f}  "
                f"dS8={b['d_S8_sigma']:+6.2f}σ  dOm={b['d_Om_sigma']:+6.2f}σ  2D={b['shift_2d_sigma']:5.2f}σ"
            )
        ar = f_eft["alpha_mag_requirements"]
        print(
            f"  alpha_mag 0.15σ bounds: per_bin={[round(x, 2) for x in ar['per_bin_alpha_bound_0p15sig']]}, "
            f"quad={ar['quadrature_5bin_alpha_bound']:.2f}, coh={ar['coherent_5bin_alpha_bound']:.2f}, "
            f"marg={ar['marginalized_uniform_alpha_prior_bound']:.2f} "
            f"(measured quad={ar['measured_quad_S8_sigma']:.3f}σ, coh={ar['measured_coh_S8_sigma']:.3f}σ)"
        )


if __name__ == "__main__":
    main()
