#!/usr/bin/env python3
"""Generate 3 publication-grade, strictly blinded River 4 Wave 3 figures for the Watershed Map.

HARD BLINDING WALL:
- All cosmological contours are strictly zero-centered (Delta Omega_m, Delta S_8).
- Zero absolute cosmological parameters are read, computed, or plotted.
- Saves to /project/6001537/cmurray/holiday_watershed/figures/r4_w3_*.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse

R4_DATA = Path("/project/6001537/cmurray/holiday_watershed/river4/data")
R4_CHAINS = Path("/project/6001537/cmurray/holiday_watershed/river4/chains")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "figure.dpi": 170,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def plot_2d_contour(ax, x, y, color, label, lw=2.0, ls="-", alpha_fill=0.14):
    cov = np.cov(x, y)
    mx, my = float(np.mean(x)), float(np.mean(y))
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    for chi2_val, ls_cur, af in [
        (2.296, ls, alpha_fill),
        (6.180, "--" if ls == "-" else ":", alpha_fill * 0.4),
    ]:
        w, h = 2.0 * np.sqrt(np.maximum(vals, 1e-12) * chi2_val)
        ell = Ellipse(
            (mx, my),
            w,
            h,
            angle=angle,
            facecolor=color,
            edgecolor=color,
            lw=lw,
            ls=ls_cur,
            alpha=af,
        )
        ax.add_patch(ell)
        ell_edge = Ellipse(
            (mx, my),
            w,
            h,
            angle=angle,
            facecolor="none",
            edgecolor=color,
            lw=lw if chi2_val < 3 else lw * 0.75,
            ls=ls_cur,
        )
        ax.add_patch(ell_edge)
    ax.plot(mx, my, "o", color=color, ms=4.5, label=label)


def fig1_lsx_cov_and_p1(sp: dict, mock_xcov: dict) -> None:
    lsx = sp["lsx"]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    fig.suptitle(
        "River 4 Wave 3 · Blocker 1 Resolved: LSx Cross-Probe Covariance & P1 Closure (Strictly Blinded)",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )

    # Panel A: GN convergence trace & Schur decomposition
    ax = axes[0]
    gn = lsx["P1"]["gn_trace"]
    steps = np.arange(len(gn))
    ax.plot(
        steps, gn, "-o", color="#1d4ed8", lw=2.2, ms=6, label="Wave 3 exact GN trace"
    )
    ax.axhline(
        lsx["P1"]["dof_eff"],
        color="#15803d",
        ls="--",
        lw=1.5,
        label=f"dof_eff = {lsx['P1']['dof_eff']:.1f}",
    )
    ax.scatter(
        [1],
        [725.51],
        color="#dc2626",
        s=85,
        zorder=5,
        marker="X",
        label="Wave 2 (1-step GN, 725.5)",
    )
    ax.annotate(
        "Wave 2 stopped\nat step 1 (725.5)",
        xy=(1, 725.5),
        xytext=(1.6, 1500),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2),
        fontsize=8.5,
        color="#b91c1c",
        fontweight="bold",
    )
    ax.annotate(
        f"Converged: {lsx['P1']['chi2_map']:.1f}\n(p={lsx['P1']['pte_analytic']:.3f}, PASS)",
        xy=(len(gn) - 1, gn[-1]),
        xytext=(2.4, 240),
        arrowprops=dict(arrowstyle="->", color="#15803d", lw=1.2),
        fontsize=8.5,
        color="#15803d",
        fontweight="bold",
    )
    ax.set_yscale("log")
    ax.set_ylim(180, 7000)
    ax.set_xlabel("Gauss-Newton Iteration")
    ax.set_ylabel("Exact Nonlinear χ² (635 data pts)")
    ax.set_title("A · Optimizer Convergence (Root Cause #1)")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel B: Top-5 eigenvalues of C_G^-1 (C_SSC + C_cNG) Wave 2 vs Wave 3
    ax = axes[1]
    w2_eigs = [140.568, 108.789, 86.925, 52.588, 47.595]
    w3_eigs = lsx["cov_ng_top5_eigs"]
    x = np.arange(1, 6)
    ax.bar(
        x - 0.18,
        w2_eigs,
        width=0.35,
        color="#ef4444",
        alpha=0.85,
        label="Wave 2 ad-hoc rank-1 SSC+cNG",
    )
    ax.bar(
        x + 0.18,
        w3_eigs,
        width=0.35,
        color="#2563eb",
        alpha=0.90,
        label="Wave 3 z-resolved Limber SSC+1h cNG",
    )
    for xi, v2, v3 in zip(x, w2_eigs, w3_eigs):
        ax.text(
            xi - 0.18,
            v2 + 3,
            f"{v2:.0f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#b91c1c",
        )
        ax.text(
            xi + 0.18,
            v3 + 2,
            f"{v3:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#1d4ed8",
        )
    ax.set_xticks(x)
    ax.set_xticklabels([f"λ{i}" for i in x])
    ax.set_ylabel("Eigenvalue of $C_G^{-1}(C_{\\rm SSC} + C_{\\rm cNG})$")
    ax.set_title("B · Non-Gaussian Covariance Modes (Root Cause #2)")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.text(
        0.40,
        0.48,
        f"100 UNIONS-masked 9-tracer mocks:\n"
        f"• CS×γt mean r: {mock_xcov['blocks']['CS_x_gt']['w3_G_mean_r']:.4f} (mock {mock_xcov['blocks']['CS_x_gt']['mock_mean_r']:.4f})\n"
        f"• γt×w corr w/ mocks: {mock_xcov['blocks']['gt_x_w']['corr_mock_vs_w2_tot']:+.3f} → {mock_xcov['blocks']['gt_x_w']['corr_mock_vs_w3_tot']:+.3f}\n"
        f"• Schur 2×2|CS: {lsx['schur_at_3x2_map']['chi2_2x2pt_given_cs']:.1f} vs {lsx['schur_at_3x2_map']['chi2_2x2pt']:.1f} (+4.1)",
        transform=ax.transAxes,
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Zero-centered blinded LSx contours (CS, 2x2pt, 3x2pt)
    ax = axes[2]
    c_fid = np.load(R4_CHAINS / "blinded_fiducial_lsx_w3_zerocentered.npz")
    c_cs = np.load(R4_CHAINS / "blinded_cs_lsx_w3_zerocentered.npz")
    c_2x2 = np.load(R4_CHAINS / "blinded_2x2pt_lsx_w3_zerocentered.npz")
    plot_2d_contour(
        ax,
        c_cs["dOm"],
        c_cs["dS8"],
        "#f59e0b",
        f"Cosmic Shear (σ_S8={lsx['fiducial_widths_only']['sigma_S8_cs_only']:.4f})",
    )
    plot_2d_contour(
        ax,
        c_2x2["dOm"],
        c_2x2["dS8"],
        "#10b981",
        f"LSx 2×2pt (σ_S8={lsx['fiducial_widths_only']['sigma_S8_2x2pt_only']:.4f})",
    )
    plot_2d_contour(
        ax,
        c_fid["dOm"],
        c_fid["dS8"],
        "#1d4ed8",
        f"LSx 3×2pt (σ_S8={lsx['fiducial_widths_only']['sigma_S8']:.4f}, +{lsx['fiducial_widths_only']['gain_3x2pt_vs_cs_pct']:.1f}%)",
    )
    ax.axhline(0, color="0.6", ls=":", lw=0.8)
    ax.axvline(0, color="0.6", ls=":", lw=0.8)
    ax.set_xlabel("ΔΩ_m (Zero-Centered Blinded)")
    ax.set_ylabel("ΔS_8 (Zero-Centered Blinded)")
    ax.set_title(
        f"C · Blinded LSx Internal Consistency ({lsx['P2']['cs_vs_2x2pt_sigma']:.2f}σ, p={lsx['P2']['cs_vs_2x2pt_pte']:.2f})"
    )
    ax.legend(frameon=False, fontsize=7.8, loc="upper left")
    ax.set_xlim(-0.09, 0.09)
    ax.set_ylim(-0.065, 0.045)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "r4_w3_lsx_cov_and_p1_closure.png")
    plt.close(fig)


def fig2_frostz_ugriz_unlock(sp: dict, fr_meta: dict) -> None:
    d_w2 = np.load(R4_DATA / "unions_3x2pt_frostz_blinded.npz")
    d_w3 = np.load(R4_DATA / "unions_3x2pt_frostz_w3_blinded.npz")
    th = d_w3["theta_arcmin"]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0))
    fig.suptitle(
        "River 4 Wave 3 · Blocker 2: frostz DeepOpt Multi-Band phot_full Mask (4,923.7 deg²) & Blinded 3×2pt Precision",
        fontsize=11.8,
        fontweight="bold",
        y=1.02,
    )

    # Panel A: w(theta) collapse from Wave 2 +0.07 plateau to Wave 3 clean mask + w_sys
    ax = axes[0]
    colors = ["#1d4ed8", "#0891b2", "#15803d", "#d97706", "#b91c1c"]
    for k in range(5):
        lbl_w2 = "Wave 2 (r-band randoms, χ²/ν=53.5)" if k == 0 else None
        lbl_w3 = f"Wave 3 clean mask + w_sys (Bin {k + 1})"
        ax.plot(
            th, d_w2["w"][k], "--", color=colors[k], alpha=0.40, lw=1.3, label=lbl_w2
        )
        ax.plot(th, d_w3["w"][k], "-o", color=colors[k], ms=3.5, lw=1.8, label=lbl_w3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 0.4)
    ax.set_xlabel("Angular Separation θ [arcmin]")
    ax.set_ylabel("Galaxy Clustering w(θ)")
    ax.set_title(
        f"A · w(θ) Plateau Collapse (Full 3×2pt χ²/ν: 53.5 → {sp['frostz']['P1']['reduced_chi2']:.2f}; w-only: {sp['frostz']['w_only_fit']['reduced_chi2']:.2f})"
    )
    ax.legend(frameon=False, fontsize=7.6, loc="lower left", ncol=1)
    ax.text(
        0.48,
        0.74,
        f"Clean phot_full (3+ band, f≥0.90):\n"
        f"• Area: {fr_meta['area_phot_full_3band_deg2']:.1f} vs {fr_meta['area_r_band_deg2']:.1f} deg²\n"
        f"• Lenses: {fr_meta['frostz_total_clean'] / 1e6:.2f}M (99.7% retained)\n"
        f"• w(100'): 0.070 → 0.0037–0.0078\n"
        f"• Remaining χ²/ν=4.16 from ugriz depth",
        transform=ax.transAxes,
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )
    ax.grid(alpha=0.25, which="both")

    # Panel B: Blinded zero-centered (dOm, dS8) precision comparison: LSx vs frostz DeepOpt!
    ax = axes[1]
    c_lsx = np.load(R4_CHAINS / "blinded_fiducial_lsx_w3_zerocentered.npz")
    c_fr = np.load(R4_CHAINS / "blinded_fiducial_frostz_w3_zerocentered.npz")
    c_fr_cs = np.load(R4_CHAINS / "blinded_cs_frostz_w3_zerocentered.npz")
    lsx_w = sp["lsx"]["fiducial_widths_only"]
    fr_w = sp["frostz"]["fiducial_widths_only"]

    plot_2d_contour(
        ax,
        c_fr_cs["dOm"],
        c_fr_cs["dS8"],
        "#94a3b8",
        f"UNIONS Cosmic Shear (σ_S8={fr_w['sigma_S8_cs_only']:.4f})",
        lw=1.5,
        ls=":",
    )
    plot_2d_contour(
        ax,
        c_lsx["dOm"],
        c_lsx["dS8"],
        "#2563eb",
        f"LSx 3×2pt (σ_S8={lsx_w['sigma_S8']:.4f}, σ_Ωm={lsx_w['sigma_Om']:.4f})",
        lw=2.0,
    )
    plot_2d_contour(
        ax,
        c_fr["dOm"],
        c_fr["dS8"],
        "#059669",
        f"frostz DeepOpt 3×2pt (σ_S8={fr_w['sigma_S8']:.4f}, σ_Ωm={fr_w['sigma_Om']:.4f})",
        lw=2.2,
    )
    ax.axhline(0, color="0.6", ls=":", lw=0.8)
    ax.axvline(0, color="0.6", ls=":", lw=0.8)
    ax.set_xlabel("ΔΩ_m (Zero-Centered Blinded)")
    ax.set_ylabel("ΔS_8 (Zero-Centered Blinded)")
    ax.set_title("B · Blinded 3×2pt Precision: frostz DeepOpt vs LSx")
    ax.legend(frameon=False, fontsize=8.0, loc="upper left")
    ax.text(
        0.04,
        0.05,
        f"frostz vs LSx blinded precision:\n"
        f"• σ(S8): {lsx_w['sigma_S8']:.4f} → {fr_w['sigma_S8']:.4f} ({100 * (fr_w['sigma_S8'] / lsx_w['sigma_S8'] - 1):+.1f}%)\n"
        f"• σ(Ωm): {lsx_w['sigma_Om']:.4f} → {fr_w['sigma_Om']:.4f} ({100 * (fr_w['sigma_Om'] / lsx_w['sigma_Om'] - 1):+.1f}%)\n"
        f"• CS vs 2×2pt: {sp['frostz']['P2']['cs_vs_2x2pt_sigma']:.2f}σ (p={sp['frostz']['P2']['cs_vs_2x2pt_pte']:.2f}), gain +{fr_w['gain_3x2pt_vs_cs_pct']:.1f}%",
        transform=ax.transAxes,
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ecfdf5", edgecolor="#6ee7b7"),
    )
    ax.set_xlim(-0.075, 0.075)
    ax.set_ylim(-0.050, 0.045)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "r4_w3_frostz_ugriz_unlock.png")
    plt.close(fig)


def fig3_d6_patchy_splits(d6: dict) -> None:
    splits = d6["splits"]
    names = ["north_vs_south", "seeing_high_vs_low", "maglim_deep_vs_shallow"]
    labels = [
        "North vs South\n(Control)",
        "Seeing\n(High vs Low)",
        "Depth maglim\n(Deep vs Shallow)",
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.8))
    fig.suptitle(
        "River 4 Wave 3 · Blocker 3 Resolved: Gate D6 Patchy Splits Clear Under Exact Pair-Count + SV Covariance & Per-Half n(z)",
        fontsize=11.6,
        fontweight="bold",
        y=1.02,
    )

    # Panel A: chi2 / 330 Wave 2 vs Wave 3
    ax = axes[0]
    x = np.arange(3)
    c_w2 = [splits[k]["w2_4C_single_nz"]["chi2"] for k in names]
    c_w3 = [splits[k]["full_w3_patchy_C_perhalf_nz"]["chi2"] for k in names]
    p_w3 = [splits[k]["full_w3_patchy_C_perhalf_nz"]["pte"] for k in names]
    ax.bar(
        x - 0.18,
        c_w2,
        width=0.34,
        color="#ef4444",
        alpha=0.82,
        label="Wave 2 (uniform 4×C, single n(z))",
    )
    ax.bar(
        x + 0.18,
        c_w3,
        width=0.34,
        color="#16a34a",
        alpha=0.90,
        label="Wave 3 (patchy C + per-half n(z))",
    )
    ax.axhline(330, color="0.3", ls="--", lw=1.2, label="dof = 330")
    ax.axhline(
        392.4, color="#b91c1c", ls=":", lw=1.1, label="p = 0.01 threshold (392.4)"
    )
    for xi, v2, v3, pv in zip(x, c_w2, c_w3, p_w3):
        ax.text(
            xi - 0.18,
            v2 + 7,
            f"{v2:.0f}",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#b91c1c",
        )
        ax.text(
            xi + 0.18,
            v3 + 7,
            f"{v3:.0f}\n(p={pv:.2f})",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color="#15803d",
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 620)
    ax.set_ylabel("Split Difference χ² (dof = 330)")
    ax.set_title("A · Gate D6 χ² Closure Across All Splits")
    ax.legend(frameon=False, fontsize=7.6, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Variance breakdown (SN_patchy/4SN vs SV_patchy/SV_full)
    ax = axes[1]
    sn_r = [splits[k]["median_sn_split_over_4SN"] for k in names]
    var_r = [splits[k]["median_var_split_over_4C"] for k in names]
    sv_r = [splits[k]["median_sv_split_over_SV_full"] / 4.0 for k in names]
    ax.bar(
        x - 0.24, sn_r, width=0.23, color="#2563eb", label="Shape noise / (4×SN_full)"
    )
    ax.bar(x, sv_r, width=0.23, color="#f59e0b", label="Mock SV / (4×SV_full)")
    ax.bar(x + 0.24, var_r, width=0.23, color="#0f766e", label="Total var / (4×C_full)")
    ax.axhline(1.0, color="0.4", ls="--", lw=1.1)
    for xi, a, b, c in zip(x, sn_r, sv_r, var_r):
        ax.text(
            xi - 0.24, a + 0.03, f"{a:.2f}×", ha="center", fontsize=7.5, color="#1d4ed8"
        )
        ax.text(xi, b + 0.03, f"{b:.2f}×", ha="center", fontsize=7.5, color="#b45309")
        ax.text(
            xi + 0.24, c + 0.03, f"{c:.2f}×", ha="center", fontsize=7.5, color="#0f766e"
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.95)
    ax.set_ylabel("Median Variance Ratio vs Uniform 4×C")
    ax.set_title("B · Patchy Pair-Count Loss & SV Cancellation")
    ax.legend(frameon=False, fontsize=7.8, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Implied blind-safe Delta S8 & per-half n(z) shifts
    ax = axes[2]
    ds8 = [splits[k]["implied_dS8_perhalf_nz_corr"] for k in names]
    es8 = [splits[k]["sigma_dS8_split"] for k in names]
    zs8 = [splits[k]["dS8_corr_sigma"] for k in names]
    ax.errorbar(
        x,
        ds8,
        yerr=es8,
        fmt="o",
        color="#15803d",
        ecolor="#15803d",
        capsize=5,
        lw=2.0,
        ms=7,
    )
    ax.axhline(0.0, color="0.4", ls="--", lw=1.1)
    ax.axhspan(
        -0.0109,
        0.0109,
        color="#dbeafe",
        alpha=0.45,
        label="±1σ_fid (LSx 3×2pt = ±0.0109)",
    )
    for xi, val, err, zval in zip(x, ds8, es8, zs8):
        ax.text(
            xi,
            val + err + 0.0018,
            f"{val:+.4f} ({zval:+.2f}σ)",
            ha="center",
            fontsize=8.2,
            color="#15803d",
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.48, 2.48)
    ax.set_ylim(-0.022, 0.028)
    ax.set_ylabel("Implied Blind-Safe ΔS_8 (Half 1 − Half 2)")
    ax.set_title("C · Zero Residual Cosmology Shift in D6 Splits")
    ax.legend(frameon=False, fontsize=8.0, loc="lower right")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "r4_w3_d6_patchy_splits_resolution.png")
    plt.close(fig)


def main() -> None:
    sp = json.loads((R4_DATA / "wave3_stage_p_results.json").read_text())
    mock_xcov = json.loads((R4_DATA / "wave3_mock_crossprobe_cov.json").read_text())
    fr_meta = json.loads((R4_DATA / "frostz_ugriz_mask_meta.json").read_text())
    d6 = json.loads((R4_DATA / "wave3_d6_splits_audit.json").read_text())

    fig1_lsx_cov_and_p1(sp, mock_xcov)
    fig2_frostz_ugriz_unlock(sp, fr_meta)
    fig3_d6_patchy_splits(d6)
    print(
        "Generated all 3 Wave 3 figures in /project/6001537/cmurray/holiday_watershed/figures/r4_w3_*.png",
        flush=True,
    )


if __name__ == "__main__":
    main()
