#!/usr/bin/env python3
"""Generate 3 publication-grade, strictly blinded River 4 Wave 4 figures for the Watershed Map.

HARD BLINDING WALL:
- All cosmological contours are strictly zero-centered (Delta Omega_m, Delta S_8).
- Zero absolute cosmological parameters are read, computed, or plotted.
- Saves to /project/6001537/cmurray/holiday_watershed/figures/r4_w4_*.png.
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


def plot_2d_contour(ax, x, y, color, label, lw=2.0, ls="-", alpha_fill=0.13):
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


def fig1_multiband_wsys_closure(diag: dict, mock_audit: dict, w4: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.1))
    fig.suptitle(
        "River 4 Wave 4 · Multi-Band u/g/r/i/z Survey Properties, Nonlinear w_sys & Mock Over-Subtraction Audit",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )

    # Panel A: Top multi-band drivers (bin 3 median z + R^2 gain across 5 bins)
    ax = axes[0]
    b3 = diag["clean_3b_diagnosis"]["bin3"]
    top = b3["top8_drivers"][:8]
    names = [r["feature"] for r in top][::-1]
    r2s = [100.0 * r["r2_single"] for r in top][::-1]
    colors = [
        "#2563eb"
        if any(k in n for k in ("depth_", "f_ok_", "f_5b", "nband"))
        else "#64748b"
        for n in names
    ]
    y_pos = np.arange(len(names))
    ax.barh(y_pos, r2s, color=colors, alpha=0.88, height=0.65)
    for yi, val in zip(y_pos, r2s):
        ax.text(val + 0.03, yi, f"{val:.2f}%", va="center", fontsize=8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=8.5)
    ax.set_xlabel("Single-Feature Density Variance Explained $R^2$ (%)")
    ax.set_title("A · Top Multi-Band Drivers (frostz Bin 3, 4,924 deg²)")
    gains = [
        diag["clean_3b_diagnosis"][f"bin{k}"]["variance_gain_ratio"]
        for k in range(1, 6)
    ]
    ax.text(
        0.38,
        0.14,
        f"Multi-band vs r-only $R^2$ gain:\n"
        f"• Bins 1–5: {min(gains):.1f}× – {max(gains):.1f}×\n"
        f"• Blue = multi-band u/g/i/z maps\n"
        f"• Grey = r-band / dust / stars",
        transform=ax.transAxes,
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )
    ax.grid(axis="x", alpha=0.25)

    # Panel B: Mock-injection over-subtraction audit (null sys + injected nonlinear sys)
    ax = axes[1]
    edges = np.array(mock_audit["mb_mlp_cv"]["null_sys"]["ell_edges"], dtype=float)
    ell_mid = np.sqrt(edges[:-1] * edges[1:])
    ax.axhspan(-2.0, 2.0, color="#dcfce7", alpha=0.55, label="±2% zero-bias band")
    ax.axhline(0.0, color="0.35", lw=1.0, ls="--")
    styles = [
        ("mb_ridge", "#64748b", "s", "Multi-band Ridge (null mock)"),
        ("mb_poly2_cv", "#d97706", "^", "Poly2 Spatial-CV (null mock)"),
        ("mb_mlp_cv", "#1d4ed8", "o", "MLP SysNet Spatial-CV (null mock)"),
    ]
    for mname, col, mk, lab in styles:
        null_b = np.array(mock_audit[mname]["null_sys"]["mean_frac_bias_corrected"])
        null_e = np.array(mock_audit[mname]["null_sys"]["err_frac_bias_corrected"])
        ax.errorbar(
            ell_mid,
            100.0 * null_b,
            yerr=100.0 * null_e,
            fmt=f"-{mk}",
            color=col,
            lw=1.8,
            ms=5.5,
            capsize=3,
            label=lab,
        )
    # Also show injected nonlinear-sys recovery for MLP
    inj_b = np.array(
        mock_audit["mb_mlp_cv"]["injected_nonlinear_sys"]["mean_frac_bias_corrected"]
    )
    inj_e = np.array(
        mock_audit["mb_mlp_cv"]["injected_nonlinear_sys"]["err_frac_bias_corrected"]
    )
    ax.errorbar(
        ell_mid * 1.04,
        100.0 * inj_b,
        yerr=100.0 * inj_e,
        fmt="--D",
        color="#15803d",
        lw=1.8,
        ms=5.0,
        capsize=3,
        label="MLP Spatial-CV (injected NL sys)",
    )
    ax.set_xscale("log")
    ax.set_xlabel("Multipole $\\ell$")
    ax.set_ylabel(
        "Fractional Pseudo-$C_\\ell$ Bias $\\Delta C_\\ell / C_\\ell^{\\rm true}$ (%)"
    )
    ax.set_title("B · Lognormal Mock Over-Subtraction Audit (NSIDE=8 Folds)")
    ax.legend(frameon=False, fontsize=7.5, loc="best")
    ax.grid(alpha=0.25)

    # Panel C: w(theta)-only reduced chi2 ladder across all 6 variants
    ax = axes[2]
    wc = w4["w_theta_closure_comparison"]
    order = [
        ("3b_r_ridge_w3", "3+b r-only\nRidge (W3)", "#dc2626"),
        ("3b_mb_ridge", "3+b Multi-\nband Ridge", "#f59e0b"),
        ("3b_mb_poly2_cv", "3+b Poly2\nSpatial-CV", "#0ea5e9"),
        ("3b_mb_mlp_cv", "3+b MLP\nSysNet-CV", "#1d4ed8"),
        ("5b_mb_ridge", "5-band\nMB Ridge", "#8b5cf6"),
        ("5b_mb_mlp_cv", "5-band\nMLP-CV", "#15803d"),
    ]
    x = np.arange(len(order))
    reds = [wc[k]["reduced_chi2"] for k, _, _ in order]
    cols = [c for _, _, c in order]
    ax.bar(x, reds, color=cols, alpha=0.88, width=0.62)
    ax.axhline(1.0, color="#15803d", ls="--", lw=1.4, label="$\\chi^2/\\nu = 1.0$")
    for xi, r_val, (k, _, _) in zip(x, reds, order):
        p_val = wc[k]["pte"]
        ax.text(
            xi,
            r_val + 0.08,
            f"{r_val:.2f}\n(p={p_val:.2f})",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab, _ in order], fontsize=7.8)
    ax.set_ylabel("$w(\\theta)$-only Reduced $\\chi^2 / \\nu_{\\rm eff}$")
    ax.set_ylim(0, max(reds) * 1.25)
    ax.set_title("C · frostz $w(\\theta)$-Only Closure Across Methods & Footprints")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "r4_w4_multiband_wsys_closure.png")
    plt.close(fig)


def fig2_alpha_mag_and_gates(w4: dict) -> None:
    pri_key = f"frostz_{w4['primary_frostz_variant']}"
    fr = w4[pri_key]
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.1))
    fig.suptitle(
        f"River 4 Wave 4 · Blinded frostz DeepOpt ({w4['primary_frostz_variant']}) with Flux-Perturbed α_mag & 24-Gate Validation",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )

    # Panel A: Magnification slope & EFT vs Linear bias sensitivity
    ax = axes[0]
    mag = fr["magnification_sensitivity"]
    p4 = fr["P4"]
    rows = [
        ("α_flux (R3 W2 fid)", 0.0, 0.0, fr["P1"]["reduced_chi2"]),
        (
            "α_poisson_e (lower)",
            mag["alpha_poisson_e"]["dS8_in_sigma_fid"],
            mag["alpha_poisson_e"]["dOm_in_sigma_fid"],
            mag["alpha_poisson_e"]["chi2_map"] / mag["alpha_poisson_e"]["dof_eff"],
        ),
        (
            "α_frozen_pz (R2)",
            mag["alpha_frozen_pz"]["dS8_in_sigma_fid"],
            mag["alpha_frozen_pz"]["dOm_in_sigma_fid"],
            mag["alpha_frozen_pz"]["chi2_map"] / mag["alpha_frozen_pz"]["dof_eff"],
        ),
        (
            "α_bpz (Wave 3)",
            mag["alpha_bpz_wave3"]["dS8_in_sigma_fid"],
            mag["alpha_bpz_wave3"]["dOm_in_sigma_fid"],
            mag["alpha_bpz_wave3"]["chi2_map"] / mag["alpha_bpz_wave3"]["dof_eff"],
        ),
        (
            "Linear 8/6 Mpc/h",
            p4["linear_8_6"]["dS8_in_sigma_fid"],
            p4["linear_8_6"]["dOm_in_sigma_fid"],
            p4["linear_8_6"]["chi2_map"] / p4["linear_8_6"]["dof_eff"],
        ),
    ]
    y = np.arange(len(rows))[::-1]
    ax.axvspan(-1.0, 1.0, color="#dcfce7", alpha=0.55, label="±1σ_fid")
    ax.axvline(0.0, color="0.4", ls="--", lw=1.0)
    ds8 = [r[1] for r in rows]
    dom = [r[2] for r in rows]
    ax.plot(ds8, y + 0.12, "o", color="#1d4ed8", ms=7, label="ΔS_8 / σ_fid")
    ax.plot(dom, y - 0.12, "s", color="#ea580c", ms=6.5, label="ΔΩ_m / σ_fid")
    for yi, (nm, s8v, omv, rchi) in zip(y, rows):
        ax.text(
            max(s8v, omv, 0.2) + 0.15,
            yi,
            f"χ²/ν={rchi:.2f}",
            va="center",
            fontsize=7.6,
            color="0.3",
        )
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.3)
    ax.set_xlim(-2.05, 1.15)
    ax.set_xlabel("Blinded Parameter Shift vs α_flux Fiducial (σ_fid)")
    ax.set_title("A · Magnification (α_flux vs Frozen-z) & EFT Bias Impact")
    ax.legend(frameon=False, fontsize=7.6, loc="upper left")
    ax.grid(axis="x", alpha=0.25)

    # Panel B: Full P2 / P4 / P5 / D7 shift ladder (signed!)
    ax = axes[1]
    s_shifts = [
        fr["P2"]["tests"][f"drop_S{i}"]["dS8_in_sigma_diff"] for i in range(1, 5)
    ]
    l_shifts = [
        fr["P2"]["tests"][f"drop_L{i}"]["dS8_in_sigma_diff"] for i in range(1, 6)
    ]
    max_s = max(s_shifts, key=abs)
    max_l = max(l_shifts, key=abs)
    gate_rows = [
        ("P2: CS vs 2×2pt", fr["P2"]["cs_vs_2x2pt_sigma"], "#1d4ed8"),
        ("P2: max drop-S", max_s, "#1d4ed8"),
        ("P2: max drop-L (L2)", max_l, "#dc2626"),
        ("P4: TATT IA", p4["tatt_ia"]["dS8_in_sigma_fid"], "#059669"),
        ("P4: H1 add-E", p4["h1_add_e_marg"]["dS8_in_sigma_fid"], "#059669"),
        ("P4: m prior 3×", p4["m_prior_3x"]["dS8_in_sigma_fid"], "#059669"),
        ("P4: Δz prior 3×", p4["dz_prior_3x"]["dS8_in_sigma_fid"], "#059669"),
        ("P4: Baryons fixed", p4["baryons_fixed"]["dS8_in_sigma_fid"], "#059669"),
        ("P5: Δz_4 free", p4["P5_dz4_free"]["dS8_in_sigma_fid"], "#7c3aed"),
        ("D7: Small vs Large", fr["D7"]["tension_sigma"], "#d97706"),
    ]
    yg = np.arange(len(gate_rows))[::-1]
    ax.axvspan(-1.0, 1.0, color="#dcfce7", alpha=0.55)
    ax.axvspan(-3.0, 3.0, color="#fef9c3", alpha=0.35)
    ax.axvline(0.0, color="0.4", ls="--", lw=1.0)
    for yi, (nm, val, col) in zip(yg, gate_rows):
        ax.barh(yi, val, color=col, alpha=0.85, height=0.58)
        ax.text(
            val + (0.08 if val >= 0 else -0.08),
            yi,
            f"{val:+.2f}σ",
            va="center",
            ha="left" if val >= 0 else "right",
            fontsize=7.8,
            fontweight="bold",
        )
    ax.set_yticks(yg)
    ax.set_yticklabels([r[0] for r in gate_rows], fontsize=8.0)
    ax.set_xlim(-4.35, 3.4)
    ax.set_xlabel("Blinded Consistency / Robustness Shift (σ)")
    ax.set_title("B · Blinded Validation Gate Ladder (±1σ / ±3σ)")
    ax.grid(axis="x", alpha=0.25)

    # Panel C: w(theta) large-scale suppression across 5 lens bins (Wave 3 r-ridge vs Wave 4 MLP-CV)
    ax = axes[2]
    d3b = np.load(R4_DATA / "unions_3x2pt_frostz_w4_3b_mlp_blinded.npz")
    th = d3b["theta_arcmin"]
    w_r = d3b["w_r_ridge"]
    w_mlp = d3b["w_mb_mlp_cv"]
    bin_cols = ["#1d4ed8", "#0891b2", "#15803d", "#d97706", "#dc2626"]
    for k in range(5):
        ax.plot(th, th * w_r[k], "--", color=bin_cols[k], lw=1.1, alpha=0.55)
        ax.plot(
            th,
            th * w_mlp[k],
            "-o",
            color=bin_cols[k],
            lw=1.8,
            ms=3.5,
            label=f"Bin {k + 1} MLP-CV",
        )
    ax.plot([], [], "--", color="0.4", lw=1.2, label="Wave 3 r-only Ridge")
    ax.set_xscale("log")
    ax.axhline(0.0, color="0.5", ls=":", lw=0.9)
    ax.set_xlabel("Angular Separation $\\theta$ (arcmin)")
    ax.set_ylabel("$\\theta \\cdot w(\\theta)$ (arcmin)")
    ax.set_title("C · Large-Scale $w(\\theta)$: Multi-Band MLP vs r-Only Ridge")
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper left")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "r4_w4_frostz_alpha_mag_and_gates.png")
    plt.close(fig)


def fig3_joint_lsx_frostz(w4: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.1))
    fig.suptitle(
        "River 4 Wave 4 · Strictly Blinded Multi-Tracer LSx + frostz DeepOpt 3×2pt Precision & Scorecard",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )

    # Panel A: Zero-centered 2D contours
    ax = axes[0]
    c_cs = np.load(R4_CHAINS / "blinded_cs_lsx_w3_zerocentered.npz")
    c_lsx = np.load(R4_CHAINS / "blinded_fiducial_lsx_w3_zerocentered.npz")
    c_fr3 = np.load(R4_CHAINS / "blinded_fiducial_frostz_w4_3b_mlp_zerocentered.npz")
    c_fr5 = np.load(R4_CHAINS / "blinded_fiducial_frostz_w4_5b_mlp_zerocentered.npz")
    c_jnt = np.load(R4_CHAINS / "blinded_joint_lsx_frostz_w4_zerocentered.npz")

    # Center all contours at (0, 0) to compare blinded precision cleanly
    lsx_r = w4["lsx_reference_widths"]
    plot_2d_contour(
        ax,
        c_cs["dOm"] - np.mean(c_cs["dOm"]),
        c_cs["dS8"] - np.mean(c_cs["dS8"]),
        "#94a3b8",
        f"Cosmic Shear (σ_S8={float(c_cs['sigma_S8']):.4f})",
        lw=1.5,
        ls=":",
    )
    plot_2d_contour(
        ax,
        c_lsx["dOm"],
        c_lsx["dS8"],
        "#f59e0b",
        f"LSx 3×2pt (σ_S8={lsx_r['sigma_S8']:.4f}, σ_Ωm={lsx_r['sigma_Om']:.4f})",
        lw=1.9,
    )
    plot_2d_contour(
        ax,
        c_fr3["dOm"],
        c_fr3["dS8"],
        "#0ea5e9",
        f"frostz 3+b MLP (σ_S8={float(c_fr3['sigma_S8']):.4f}, σ_Ωm={float(c_fr3['sigma_Om']):.4f})",
        lw=1.9,
    )
    plot_2d_contour(
        ax,
        c_fr5["dOm"],
        c_fr5["dS8"],
        "#10b981",
        f"frostz 5-b MLP (σ_S8={float(c_fr5['sigma_S8']):.4f}, σ_Ωm={float(c_fr5['sigma_Om']):.4f})",
        lw=1.7,
        ls="--",
    )
    plot_2d_contour(
        ax,
        c_jnt["dOm"],
        c_jnt["dS8"],
        "#1d4ed8",
        f"Joint LSx+frostz (σ_S8={float(c_jnt['sigma_S8']):.4f}, σ_Ωm={float(c_jnt['sigma_Om']):.4f})",
        lw=2.3,
    )
    ax.axhline(0, color="0.6", ls=":", lw=0.8)
    ax.axvline(0, color="0.6", ls=":", lw=0.8)
    ax.set_ylim(-0.036, 0.048)
    ax.set_xlabel("ΔΩ_m (Zero-Centered Blinded)")
    ax.set_ylabel("ΔS_8 (Zero-Centered Blinded)")
    ax.set_title("A · Zero-Centered Blinded Precision Contours")
    ax.legend(
        frameon=True,
        facecolor="white",
        framealpha=0.85,
        edgecolor="none",
        fontsize=7.1,
        loc="upper right",
    )
    ax.grid(alpha=0.22)

    # Panel B: Precision bar chart
    ax = axes[1]
    lsx_r = w4["lsx_reference_widths"]
    fr3_r = w4["frostz_3b_mlp"]["fiducial_widths_only"]
    fr5_r = w4["frostz_5b_mlp"]["fiducial_widths_only"]
    jnt_r = w4["joint_lsx_frostz"]
    labels = [
        "Cosmic\nShear",
        "LSx\n3×2pt",
        "frostz 3+b\nMLP-CV",
        "frostz 5-b\nMLP-CV",
        "Joint\nLSx+frostz",
    ]
    sig_s8 = [
        float(c_cs["sigma_S8"]),
        lsx_r["sigma_S8"],
        fr3_r["sigma_S8"],
        fr5_r["sigma_S8"],
        jnt_r["sigma_S8_joint"],
    ]
    sig_om = [
        float(c_cs["sigma_Om"]),
        lsx_r["sigma_Om"],
        fr3_r["sigma_Om"],
        fr5_r["sigma_Om"],
        jnt_r["sigma_Om_joint"],
    ]
    x = np.arange(len(labels))
    ax.bar(x - 0.18, sig_s8, width=0.34, color="#1d4ed8", alpha=0.88, label="σ(S_8)")
    ax.bar(x + 0.18, sig_om, width=0.34, color="#ea580c", alpha=0.85, label="σ(Ω_m)")
    for xi, s8v, omv in zip(x, sig_s8, sig_om):
        ax.text(
            xi - 0.18,
            s8v + 0.0006,
            f"{s8v:.4f}",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color="#1e3a8a",
            rotation=90,
        )
        ax.text(
            xi + 0.18,
            omv + 0.0006,
            f"{omv:.4f}",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color="#9a3412",
            rotation=90,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("Blinded Marginal 1σ Uncertainty")
    ax.set_ylim(0, max(max(sig_s8), max(sig_om)) * 1.32)
    ax.set_title("B · Blinded Precision Gain Across Lens Samples")
    ax.legend(frameon=False, fontsize=8.2, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Summary Scorecard Table
    ax = axes[2]
    ax.axis("off")
    fr3 = w4["frostz_3b_mlp"]
    fr5 = w4["frostz_5b_mlp"]
    rows = [
        ["Metric", "LSx W3", "frostz 3+b", "frostz 5-b", "Joint"],
        [
            "Area (deg²)",
            "4,582",
            f"{fr3['area_lens_deg2']:.0f}",
            f"{fr5['area_lens_deg2']:.0f}",
            "3,907–4,582",
        ],
        [
            "3×2pt χ²/ν",
            f"{lsx_r['chi2_map'] / lsx_r['dof_eff']:.2f}",
            f"{fr3['P1']['reduced_chi2']:.2f}",
            f"{fr5['P1']['reduced_chi2']:.2f}",
            f"{jnt_r['reduced_chi2']:.2f}",
        ],
        [
            "3×2pt PTE",
            f"{lsx_r['pte']:.3f}",
            f"{fr3['P1']['pte_analytic']:.3f}",
            f"{fr5['P1']['pte_analytic']:.3f}",
            f"{jnt_r['pte_analytic']:.3f}",
        ],
        [
            "w-only χ²/ν",
            "1.64",
            f"{fr3['w_only_fit']['reduced_chi2']:.2f}",
            f"{fr5['w_only_fit']['reduced_chi2']:.2f}",
            "—",
        ],
        [
            "P2 CS vs 2×2",
            "1.71σ",
            f"{fr3['P2']['cs_vs_2x2pt_sigma']:.2f}σ",
            f"{fr5['P2']['cs_vs_2x2pt_sigma']:.2f}σ",
            "—",
        ],
        [
            "P3 Flags",
            "0",
            f"{len(fr3['P3']['flagged_gt3sigma'])}",
            f"{len(fr5['P3']['flagged_gt3sigma'])}",
            "—",
        ],
        [
            "D7 Scale",
            "0.42σ",
            f"{fr3['D7']['tension_sigma']:.2f}σ",
            f"{fr5['D7']['tension_sigma']:.2f}σ",
            "—",
        ],
        [
            "γ_× PTE",
            "1.00",
            f"{fr3['nulls']['gamma_x_pte']:.2f}",
            f"{fr5['nulls']['gamma_x_pte']:.2f}",
            "—",
        ],
        [
            "σ(S_8)",
            f"{lsx_r['sigma_S8']:.4f}",
            f"{fr3_r['sigma_S8']:.4f}",
            f"{fr5_r['sigma_S8']:.4f}",
            f"{jnt_r['sigma_S8_joint']:.4f}",
        ],
        [
            "σ(Ω_m)",
            f"{lsx_r['sigma_Om']:.4f}",
            f"{fr3_r['sigma_Om']:.4f}",
            f"{fr5_r['sigma_Om']:.4f}",
            f"{jnt_r['sigma_Om_joint']:.4f}",
        ],
    ]
    tbl = ax.table(cellText=rows[1:], colLabels=rows[0], loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.0)
    tbl.scale(1.02, 1.38)
    for (r_i, c_i), cell in tbl.get_celld().items():
        if r_i == 0:
            cell.set_facecolor("#1e293b")
            cell.set_text_props(color="white", fontweight="bold")
        elif r_i % 2 == 0:
            cell.set_facecolor("#f8fafc")
        cell.set_edgecolor("#cbd5e1")
    ax.set_title("C · Strictly Blinded Validation Scorecard", pad=10)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "r4_w4_joint_lsx_frostz_comparison.png")
    plt.close(fig)


def main() -> None:
    diag = json.loads((R4_DATA / "wave4_sp_diagnosis.json").read_text())
    mock_audit = json.loads((R4_DATA / "wave4_wsys_mock_audit.json").read_text())
    w4 = json.loads((R4_DATA / "wave4_stage_p_results.json").read_text())

    fig1_multiband_wsys_closure(diag, mock_audit, w4)
    fig2_alpha_mag_and_gates(w4)
    fig3_joint_lsx_frostz(w4)
    print("Generated all 3 River 4 Wave 4 figures successfully!")


if __name__ == "__main__":
    main()
