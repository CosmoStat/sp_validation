#!/usr/bin/env python
"""Generate diagnostic figures for depth-stratified narcissus.fullshape validation
and low-z geometric volume prior testing on real LSx v0.92 (strictly blinded).

Produces three figures saved group-readable under products/figures/:
  - fig6_depth_stratified_multipoles.png
  - fig7_sigma_z_eff_and_b1_validation.png
  - fig8_lowz_geom_prior_validation.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def make_fig6_stratified_multipoles(strat_dir: Path, fits: dict, fig_dir: Path, pz_model: str = "lorentzian") -> None:
    """2x2: Top = k*P_0 & k*P_2 across 3 spx_nobs tiers + Model B; Bottom = deep-shallow before vs after."""
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), dpi=180, sharex=True)
    tier_names = ["spx_t0", "spx_t1", "spx_t2"]
    tier_labels = ["Shallow (t0)", "Medium (t1)", "Deep (t2)"]
    colors = ["#c0392b", "#d68910", "#1f618d"]
    slices = [("z1_mid", "0.15 < z < 0.35"), ("z2_high", "0.35 < z < 0.55")]

    for col, (sl, sl_lbl) in enumerate(slices):
        key = f"spx3_r2_{pz_model}_k20"
        fres = fits[sl][key]
        modB = fres["models"]["B_tier_sigma"]
        ax_top = axes[0, col]
        ax_bot = axes[1, col]

        pks = [np.load(strat_dir / f"pk_{sl}_{t}_r2.npz") for t in tier_names]
        k = pks[0]["k"]
        m_k = np.isfinite(k) & (k >= 0.015) & (k <= 0.22)
        m_sci = np.isfinite(k) & (k >= 0.02) & (k <= 0.20)

        for i, (pk, tname, lbl, c) in enumerate(zip(pks, tier_names, tier_labels, colors)):
            mp = np.asarray(modB["model_poles"][i])
            scale_sig = 1.0 / np.sqrt(fres["tier_fkp_var_ratios"][tname])
            # P_0 (solid) and P_2 (dashed) with physical V_survey Gaussian error bars
            ax_top.errorbar(
                k[m_k], k[m_k] * pk["poles"][0, m_k], yerr=k[m_k] * pk["sigma_gauss"][0, m_k] * scale_sig,
                fmt="o", ms=3.0, color=c, alpha=0.85, label=f"{lbl} $P_0$"
            )
            ax_top.plot(k[m_k], k[m_k] * mp[0, m_k], "-", color=c, lw=1.4)
            ax_top.errorbar(
                k[m_k], k[m_k] * pk["poles"][1, m_k], yerr=k[m_k] * pk["sigma_gauss"][1, m_k] * scale_sig,
                fmt="s", ms=2.5, color=c, alpha=0.45
            )
            ax_top.plot(k[m_k], k[m_k] * mp[1, m_k], "--", color=c, lw=1.1, alpha=0.8)

        ax_top.axhline(0.0, color="0.5", lw=0.7)
        ax_top.axvspan(0.02, 0.20, color="0.93", zorder=0)
        ax_top.set_title(f"LSx v0.92 {sl_lbl} ({pz_model}, blinded fiducial cosmo)", fontsize=10.5)
        if col == 0:
            ax_top.set_ylabel(r"$k\,P_\ell(k)\;[h^{-2}\,\mathrm{Mpc}^2]$")
        ax_top.legend(loc="upper right", fontsize=8, frameon=True)
        ax_top.text(
            0.03, 0.06,
            f"Model B (shared EFT, free $\\sigma_{{z,t}}$):\n"
            f"$\\chi^2/\\mathrm{{dof}} = {modB['chi2_data']:.1f}/{modB['dof']}$ (PTE={modB['pte']:.3g})\n"
            f"$\\Delta\\chi^2_{{A\\to B}} = {fres['delta_chi2_A_to_B']:.1f}$ (2 dof)",
            transform=ax_top.transAxes, fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.92),
        )

        # Bottom: deep - shallow fractional P_0 difference BEFORE vs AFTER Model B
        p0_sh, p0_dp = pks[0]["poles"][0], pks[2]["poles"][0]
        s0_sh = pks[0]["sigma_gauss"][0] / np.sqrt(fres["tier_fkp_var_ratios"][tier_names[0]])
        s0_dp = pks[2]["sigma_gauss"][0] / np.sqrt(fres["tier_fkp_var_ratios"][tier_names[2]])
        m0_sh, m0_dp = np.asarray(modB["model_poles"][0])[0], np.asarray(modB["model_poles"][2])[0]
        p0_bar = 0.5 * (p0_sh + p0_dp)
        sig_frac = np.sqrt(s0_sh ** 2 + s0_dp ** 2) / np.maximum(np.abs(p0_bar), 1.0)
        raw_frac = (p0_dp - p0_sh) / np.maximum(np.abs(p0_bar), 1.0)
        res_frac = ((p0_dp - p0_sh) - (m0_dp - m0_sh)) / np.maximum(np.abs(p0_bar), 1.0)

        nd = modB["deep_vs_shallow_null"]
        ax_bot.axhline(0.0, color="k", lw=0.9, ls="--")
        ax_bot.axvspan(0.02, 0.20, color="0.93", zorder=0)
        ax_bot.errorbar(
            k[m_sci], 100 * raw_frac[m_sci], yerr=100 * sig_frac[m_sci],
            fmt="o-", ms=3.2, lw=1.0, color="#c0392b", alpha=0.75,
            label=f"Raw deep$-$shallow ({100*nd['raw_p0_frac_diff']:+.1f}%, $\\chi^2={nd['raw_p0_chi2']:.0f}/{nd['p0_dof']}$)",
        )
        ax_bot.errorbar(
            k[m_sci], 100 * res_frac[m_sci], yerr=100 * sig_frac[m_sci],
            fmt="s-", ms=3.2, lw=1.2, color="#1e8449", alpha=0.92,
            label=f"After Model B ({100*nd['residual_p0_frac_diff']:+.2f}%, $\\chi^2={nd['residual_p0_chi2']:.1f}/{nd['p0_dof']}$, PTE={nd['residual_p0_pte']:.2f})",
        )
        ax_bot.set_xlabel(r"$k\;[h\,\mathrm{Mpc}^{-1}]$")
        if col == 0:
            ax_bot.set_ylabel(r"$(P_0^{\mathrm{deep}} - P_0^{\mathrm{shallow}}) / \bar{P}_0\;[\%]$")
        ax_bot.set_ylim(-12, 42)
        ax_bot.legend(loc="upper left", fontsize=7.8, frameon=True)

    fig.suptitle("Depth-Stratified 3D Multipoles & Radial-Smearing Closure on Real LSx v0.92 (narcissus.fullshape)", fontsize=12, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = fig_dir / "fig6_depth_stratified_multipoles.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[fig] Wrote {out}", flush=True)


def make_fig7_sigma_z_and_b1(fits: dict, fig_dir: Path, pz_model: str = "lorentzian") -> None:
    """1x2: Left = inferred sigma_z_eff/(1+z) vs catalog median sigma_z_norm; Right = Model C b1_t per tier."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.8), dpi=180)
    slices = [("z1_mid", "0.15-0.35", "#1f618d", "o"), ("z2_high", "0.35-0.55", "#c0392b", "s")]

    for sl, lbl, c, mk in slices:
        f_spx = fits[sl][f"spx3_r2_{pz_model}_k20"]
        f_opt = fits[sl][f"opt2_r2_{pz_model}_k20"]
        modB_spx = f_spx["models"]["B_tier_sigma"]
        modC_spx = f_spx["models"]["C_tier_b1_sigma"]
        modB_opt = f_opt["models"]["B_tier_sigma"]

        # Left: sigma_z_eff_norm vs catalog med(sigma_z_norm)
        x_spx = [f_spx["tier_med_sigma_z_norm"][t] for t in f_spx["tiers"]]
        y_spx = [modB_spx["sigma_z_eff_norm"][t] for t in f_spx["tiers"]]
        e_spx = [
            modB_spx["errors"][f"sigma_r_{t}"] * (modB_spx["sigma_z_eff_norm"][t] / modB_spx["params"][f"sigma_r_{t}"])
            for t in f_spx["tiers"]
        ]
        ax1.errorbar(x_spx, y_spx, yerr=e_spx, fmt=f"{mk}-", color=c, lw=1.4, ms=6, label=f"{lbl} spx_nobs 3-tier")

        x_opt = [f_opt["tier_med_sigma_z_norm"][t] for t in f_opt["tiers"]]
        y_opt = [modB_opt["sigma_z_eff_norm"][t] for t in f_opt["tiers"]]
        e_opt = [
            modB_opt["errors"][f"sigma_r_{t}"] * (modB_opt["sigma_z_eff_norm"][t] / modB_opt["params"][f"sigma_r_{t}"])
            for t in f_opt["tiers"]
        ]
        ax1.errorbar(x_opt, y_opt, yerr=e_opt, fmt=f"{mk}--", mfc="white", color=c, lw=1.0, ms=6, label=f"{lbl} galdepth_r 2-tier")

        # Right: Model C tier-specific b1_t
        xs = np.arange(3) + (-0.08 if sl == "z1_mid" else 0.08)
        b1_vals = [modC_spx["params"][f"b1_{t}"] for t in f_spx["tiers"]]
        b1_errs = [modC_spx["errors"][f"b1_{t}"] for t in f_spx["tiers"]]
        db1 = modC_spx["delta_b1_deep_minus_shallow"]
        ax2.errorbar(
            xs, b1_vals, yerr=b1_errs, fmt=f"{mk}-", color=c, lw=1.4, ms=6,
            label=f"{lbl}: $\\Delta b_1 = {db1['b1_deep_minus_shallow']:+.3f} \\pm {db1['sigma']:.3f}$ ({db1['z_score']:+.1f}$\\sigma$)",
        )
        ax2.axhline(modB_spx["params"]["b1"], color=c, ls=":", lw=1.0, alpha=0.7)

    # Diagonal y=x and y=1.2x reference lines on ax1
    xg = np.linspace(0.009, 0.017, 50)
    ax1.plot(xg, xg, "k:", lw=0.9, label=r"$\sigma_{z,\mathrm{eff}} = \mathrm{med}(\sigma_z)$")
    ax1.plot(xg, 1.2 * xg, "0.5", ls="--", lw=0.9, label=r"$1.2\times \mathrm{med}(\sigma_z)$")
    ax1.set_xlabel(r"Catalog median $\sigma_z / (1+z)$")
    ax1.set_ylabel(r"Fitted $\sigma_{z,\mathrm{eff}} / (1+z)$ (Model B)")
    ax1.set_title(f"Inferred Effective Radial Smearing ({pz_model} kernel)")
    ax1.legend(loc="upper left", fontsize=7.8)

    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(["Shallow (spx_t0)", "Medium (spx_t1)", "Deep (spx_t2)"])
    ax2.set_ylabel(r"Blinded $b_{1,t}$ (fixed fiducial cosmo, Model C)")
    ax2.set_title(r"Intrinsic Bias Consistency Across Depth Tiers (Model C)")
    ax2.legend(loc="best", fontsize=8.0)

    fig.tight_layout()
    out = fig_dir / "fig7_sigma_z_eff_and_b1_validation.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[fig] Wrote {out}", flush=True)


def make_fig8_lowz_prior(lowz_dir: Path, fig_dir: Path) -> None:
    """1x3: Left = truth bright vs faint sigma_NMAD(chi); Mid = N-S P0(k) diff; Right = N-S xi0(s) diff."""
    with open(lowz_dir / "lowz_prior_catalog_summary.json") as f:
        cat_sum = json.load(f)
    with open(lowz_dir / "lowz_prior_null_summary.json") as f:
        null_sum = json.load(f)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.6), dpi=180)
    variants = [("flat", "Shipped flat prior", "#c0392b"), ("geom010", r"Geom $\min(z/0.10,1)^2$", "#1f618d"), ("geom012", r"Geom $\min(z/0.12,1)^2$", "#1e8449")]

    # Panel 1: Truth scatter bright vs faint
    x = np.arange(3)
    w = 0.28
    br = [cat_sum["truth"][v]["sigma_nmad_chi_bright_r195"] for v, _, _ in variants]
    fa = [cat_sum["truth"][v]["sigma_nmad_chi_faint_r195"] for v, _, _ in variants]
    al = [cat_sum["truth"][v]["sigma_nmad_chi_all"] for v, _, _ in variants]
    ax1.bar(x - w, br, width=w, color="#2e86c1", label="Bright ($r < 19.5$)")
    ax1.bar(x, al, width=w, color="#7f8c8d", label="All spec-z truth")
    ax1.bar(x + w, fa, width=w, color="#c0392b", label="Faint ($r \\geq 19.5$)")
    for i, (v, _, _) in enumerate(variants):
        tr = cat_sum["truth"][v]
        ax1.text(x[i] + w, fa[i] + 1.0, f"{tr['faint_to_bright_ratio']:.2f}x\nplume {100*tr['lowz_plume_frac_d25']:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Flat\n(v0.92)", "Geom\nz_cap=0.10", "Geom\nz_cap=0.12"])
    ax1.set_ylabel(r"$\sigma_{\mathrm{NMAD}}(\Delta\chi)\;[h^{-1}\mathrm{Mpc}]$")
    ax1.set_title("Spec-z Truth Scatter (0.05 < z < 0.15)")
    ax1.set_ylim(0, max(fa) * 1.25)
    ax1.legend(loc="upper right", fontsize=7.8)

    # Panel 2: North - South P_0(k) fractional difference (w_cv)
    ax2.axhline(0.0, color="k", lw=0.9, ls="--")
    for v, lbl, c in variants:
        d = np.load(lowz_dir / f"null_z0_lowz_{v}_north_vs_south_cv.npz")
        k = d["k"]
        m = np.isfinite(k) & (k >= 0.02) & (k <= 0.20)
        pbar = 0.5 * (d["pk_A"][0] + d["pk_B"][0])
        frac = (d["pk_A"][0] - d["pk_B"][0]) / np.maximum(np.abs(pbar), 1.0)
        err = np.sqrt(d["sigma_pk_A"][0] ** 2 + d["sigma_pk_B"][0] ** 2) / np.maximum(np.abs(pbar), 1.0)
        st = null_sum["variants"][v]["splits"]["north_vs_south_cv"]["pk_null"]
        ax2.errorbar(
            k[m], 100 * frac[m], yerr=100 * err[m], fmt="o-", ms=2.8, lw=1.1, color=c, alpha=0.85,
            label=f"{lbl} ({100*st['P0_mean_frac_diff']:+.1f}%, PTE={st['P0_sci']['pte']:.2g})",
        )
    ax2.set_xlabel(r"$k\;[h\,\mathrm{Mpc}^{-1}]$")
    ax2.set_ylabel(r"$(P_0^{\mathrm{N}} - P_0^{\mathrm{S}}) / \bar{P}_0\;[\%]$")
    ax2.set_title("North vs South $P_0(k)$ (0.05-0.15, CV weights)")
    ax2.legend(loc="best", fontsize=7.5)

    # Panel 3: North - South s^2 * xi_0(s) difference (w_cv)
    ax3.axhline(0.0, color="k", lw=0.9, ls="--")
    for v, lbl, c in variants:
        d = np.load(lowz_dir / f"null_z0_lowz_{v}_north_vs_south_cv.npz")
        s = d["s"]
        m = np.isfinite(s) & (s >= 20.0) & (s <= 140.0)
        dxi = d["xi_A"][0] - d["xi_B"][0]
        exi = np.sqrt(d["err_xi_A"][0] ** 2 + d["err_xi_B"][0] ** 2)
        st = null_sum["variants"][v]["splits"]["north_vs_south_cv"]["xi_null"]["xi0_fullcov"]
        ax3.errorbar(
            s[m], (s[m] ** 2) * dxi[m], yerr=(s[m] ** 2) * exi[m], fmt="s-", ms=2.8, lw=1.1, color=c, alpha=0.85,
            label=f"{lbl} (PTE={st['pte']:.2g})",
        )
    ax3.set_xlabel(r"$s\;[h^{-1}\mathrm{Mpc}]$")
    ax3.set_ylabel(r"$s^2 [\xi_0^{\mathrm{N}}(s) - \xi_0^{\mathrm{S}}(s)]$ [$h^{-2}\mathrm{Mpc}^2$]")
    ax3.set_title(r"North vs South $\xi_0(s)$ (0.05-0.15, CV weights)")
    ax3.legend(loc="best", fontsize=7.5)

    fig.suptitle("Pure Geometric Volume Prior Test on Real LSx v0.92 Low-z Slice (0.05 < z < 0.15)", fontsize=12, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = fig_dir / "fig8_lowz_geom_prior_validation.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[fig] Wrote {out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--products-dir", type=Path, required=True)
    args = ap.parse_args()

    strat_dir = args.products_dir / "stratified"
    fits_path = args.products_dir / "stratified_fits" / "stratified_fit_results.json"
    lowz_dir = args.products_dir / "lowz_prior"
    fig_dir = args.products_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    if fits_path.exists():
        with open(fits_path) as f:
            fits = json.load(f)
        make_fig6_stratified_multipoles(strat_dir, fits, fig_dir, pz_model="lorentzian")
        make_fig7_sigma_z_and_b1(fits, fig_dir, pz_model="lorentzian")
    if (lowz_dir / "lowz_prior_null_summary.json").exists():
        make_fig8_lowz_prior(lowz_dir, fig_dir)


if __name__ == "__main__":
    main()
