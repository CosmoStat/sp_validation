#!/usr/bin/env python3
"""Generate publication-grade, strictly blinded River 4 figures for the Watershed Map."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

R4_DATA = Path("/project/6001537/cmurray/holiday_watershed/river4/data")
R4_CHAINS = Path("/project/6001537/cmurray/holiday_watershed/river4/chains")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.dpi": 160,
        "savefig.bbox": "tight",
    }
)


def status_color(status: str) -> tuple[str, str]:
    s = status.upper()
    if s.startswith("FAIL"):
        return "#fde2e2", "#b91c1c"
    if (
        "INVESTIGATE" in s
        or "CAVEAT" in s
        or "FLAG" in s
        or "SWITCH" in s
        or "REPORT" in s
    ):
        return "#fef3c7", "#b45309"
    return "#dcfce7", "#15803d"


def plot_24gate_scorecard(sv: dict, ssd: dict, sp: dict) -> None:
    """Figure 1: Complete 24-gate UNIONS unblinding scorecard (V1-V6, S1-S6, D1-D7, P1-P5) on LSx fiducial."""
    v_g = sv["lsx"]["gates"]
    s_g = ssd["stage_S"]
    d_g = ssd["stage_D"]
    p_g = sp["lsx"]["gates"]
    d7 = sp["lsx"]["D7_scale_split"]

    rows_by_stage = [
        (
            "Stage V · Synthetic & Mock Validation (LSx)",
            [
                (
                    "V1",
                    "Prior-volume projection",
                    f"|ΔS8|={abs(v_g['V1']['dS8_sigma']):.2f}σ",
                    v_g["V1"]["status"],
                ),
                (
                    "V2",
                    "Contaminated recovery (6x)",
                    f"H1 2D={v_g['V2']['cases']['H1_additive_E_r1_A1p16']['d2D_sigma']:.2f}σ, dz={v_g['V2']['cases']['blending_dz_0p015']['dS8_sigma']:.2f}σ",
                    v_g["V2"]["status"],
                ),
                (
                    "V3",
                    "200-mock coverage & LRT",
                    f"LRT={v_g['V3']['mean_lrt_dchi2']:.2f} (p={v_g['V3']['lrt_pte']:.2f}), cov68={v_g['V3']['cov68_S8'] * 100:.0f}%",
                    v_g["V3"]["status"],
                ),
                (
                    "V4",
                    "Dual-pipeline parity",
                    f"ΔS8={v_g['V4']['dS8_sigma']:.3f}σ (<0.1σ)",
                    v_g["V4"]["status"],
                ),
                (
                    "V5",
                    "Blind invariance (4 corners)",
                    "Δw=0; corner σ +32% (freeze cov)",
                    v_g["V5"]["status"],
                ),
                (
                    "V6",
                    "Cov vs 200 mocks + SSC/cNG",
                    f"σ ratio={v_g['V6']['median_std_ratio_mock_vs_analytic']:.3f}, SSC +19.6%",
                    v_g["V6"]["status"],
                ),
            ],
        ),
        (
            "Stage S · Catalogue Systematics",
            [
                (
                    "S1",
                    "PSF ρ/τ & ξ_sys/σ(ξ+)",
                    f"max={s_g['S1']['max_xi_sys_over_sigma_all_bins']:.2f} (R6 marg.)",
                    s_g["S1"]["status"],
                ),
                (
                    "S2",
                    "1-pt shear vs PSF/FP",
                    f"max χ²/2={s_g['S2']['max_chi2_2dof']:.1f}",
                    s_g["S2"]["status"],
                ),
                (
                    "S3",
                    "Shear around stars/tiles",
                    "Paper I val-star χ²/ν=2.53",
                    s_g["S3"]["status"],
                ),
                (
                    "S4",
                    "1-pt vs 49 survey props",
                    "maglim solved: +0.3σ (2' circ)",
                    s_g["S4"]["status"],
                ),
                (
                    "S5",
                    "Residual additive bias c_k",
                    f"subtracted (ΔS8<{s_g['S5']['est_dS8_sigma_if_unsubtracted']:.3f}σ)",
                    s_g["S5"]["status"],
                ),
                (
                    "S6",
                    "Blended m(z) & 3x prior",
                    "Nibi Cell-1; 3x m shift +0.02σ",
                    s_g["S6"]["status"],
                ),
            ],
        ),
        (
            "Stage D · Data-Vector Nulls & Splits",
            [
                (
                    "D1",
                    "Joint B-modes & γ×",
                    f"COSEBI p={d_g['D1']['cosebis_12_83_pte']:.2f}, γ× p={d_g['D1']['gamma_x_null']['lsx']['pte']:.2f}",
                    d_g["D1"]["status"],
                ),
                (
                    "D2",
                    "Additive-B template (H1)",
                    f"A={d_g['D2']['A_run3']:.2f}±{d_g['D2']['A_run3_err']:.2f} ({d_g['D2']['A_significance_sigma']:.1f}σ)",
                    d_g["D2"]["status"],
                ),
                (
                    "D3",
                    "B-mode scale-cut stability",
                    f"1-250' p={d_g['D3']['cosebis_ptes']['1-250_arcmin']:.2f}",
                    d_g["D3"]["status"],
                ),
                (
                    "D4",
                    "Bin-pair E consistency (H2)",
                    f"χ²/9={d_g['D4']['chi2_9dof']:.1f}, p={d_g['D4']['pte']:.3f}",
                    d_g["D4"]["status"],
                ),
                (
                    "D5",
                    "Config vs Harmonic (H3)",
                    "Real-space fiducial",
                    d_g["D5"]["status"],
                ),
                (
                    "D6",
                    "2-pt splits (N/S, see, mag)",
                    f"N/S p={d_g['D6']['splits']['north_vs_south']['pte']:.2f}; see/mag R1",
                    d_g["D6"]["status"],
                ),
                (
                    "D7",
                    "Scale split (<25' vs ≥25')",
                    f"ΔS8={d7['tension_sigma']:.2f}σ (p={d7['pte']:.2f})",
                    d7["status"],
                ),
            ],
        ),
        (
            "Stage P · Blinded 3×2pt Chains (LSx Fiducial)",
            [
                (
                    "P1",
                    "Blinded GoF vs decider (H4)",
                    f"χ²/ν={p_g['P1']['chi2_map']:.0f}/{p_g['P1']['dof_eff']:.0f} (CS 1.02, 2x2 0.98)",
                    p_g["P1"]["status"],
                ),
                (
                    "P2",
                    "Internal consistency (H2/H6)",
                    f"CS vs 2x2pt: {p_g['P2']['tests']['cs_vs_2x2pt_tension']['tension_sigma']:.2f}σ (p={p_g['P2']['tests']['cs_vs_2x2pt_tension']['pte']:.2f})",
                    p_g["P2"]["status"],
                ),
                (
                    "P3",
                    "Nuisance posteriors (25p)",
                    f"{len(p_g['P3']['flagged_gt3sigma'])}/25 flagged >3σ",
                    p_g["P3"]["status"],
                ),
                (
                    "P4",
                    "Robustness suite (10 runs)",
                    "TATT -0.1σ, lin +0.05σ; bar/dz R1",
                    p_g["P4"]["status"],
                ),
                (
                    "P5",
                    "Free Δz4 check (H5)",
                    f"Δz4={p_g['P5']['dz4_free_mean']:+.3f}±{p_g['P5']['dz4_free_std']:.3f}",
                    p_g["P5"]["status"],
                ),
            ],
        ),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(16.8, 9.6))
    fig.suptitle(
        "UNIONS v2.0.0 Strictly Blinded 3×2pt Validation: Complete 24-Gate Scorecard (LSx Fiducial; frostz w(θ) Mask Blocker Diagnosed)",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )
    for ax, (title, items) in zip(axes.ravel(), rows_by_stage):
        ax.set_xlim(0, 12)
        ax.set_ylim(0, len(items) + 0.8)
        ax.axis("off")
        ax.set_title(title, loc="left", fontweight="bold", pad=6, color="#1e293b")
        for idx, (gid, desc, metric, st) in enumerate(items):
            y = len(items) - 1 - idx
            bg, fg = status_color(st)
            rect = mpatches.FancyBboxPatch(
                (0.05, y + 0.08),
                11.9,
                0.78,
                boxstyle="round,pad=0.05,rounding_size=0.12",
                facecolor=bg,
                edgecolor=fg,
                linewidth=1.1,
            )
            ax.add_patch(rect)
            ax.text(
                0.32,
                y + 0.47,
                gid,
                fontweight="bold",
                color=fg,
                va="center",
                fontsize=9.8,
            )
            ax.text(1.15, y + 0.47, desc, color="#0f172a", va="center", fontsize=8.8)
            ax.text(5.35, y + 0.47, metric, color="#334155", va="center", fontsize=8.2)
            short_st = (
                st.replace("INVESTIGATE_R1", "R1 INV.")
                .replace("FLAGGED_OPEN_CAVEAT", "OPEN CAVEAT")
                .replace("PASS_CIRCULAR_APERTURE", "PASS (2' CIRC)")
                .replace("PASS_MARGINALIZED", "PASS (R6)")
                .replace("FAIL_H4_DECIDER", "FAIL (H4)")
                .replace("REPORT_H1_GATED", "H1 GATED")
                .replace("PASS_WITH_CAVEAT", "PASS (CAV.)")
                .replace("_", " ")
            )
            ax.text(
                11.75,
                y + 0.47,
                short_st,
                fontweight="bold",
                color=fg,
                va="center",
                ha="right",
                fontsize=8.0,
            )

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_DIR / "r4_24gate_scorecard.png")
    plt.close(fig)


def plot_null_tests_and_splits(ssd: dict) -> None:
    """Figure 2: Stage S & D null-test diagnostics (S1, D1/D3, D4 bin-pair, D6 splits)."""
    s1 = ssd["stage_S"]["S1"]["per_bin"]
    d1 = ssd["stage_D"]["D1"]
    d3 = ssd["stage_D"]["D3"]["cosebis_ptes"]
    d4 = ssd["stage_D"]["D4"]["pair_rel_amplitudes"]
    d6 = ssd["stage_D"]["D6"]["splits"]
    diag = ssd["stage_D"]["three_by_two_diagnostics"]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    fig.suptitle(
        "River 4 Stage S & D Null-Test Battery (Strictly Blind-Safe Diagnostics)",
        fontsize=12.5,
        fontweight="bold",
    )

    # Panel A: S1 |xi_sys| / sigma(xi_+) per source bin
    ax = axes[0, 0]
    bins = [f"Bin {i}" for i in range(1, 5)]
    vals = [s1[f"bin{i}"]["max_abs_xi_sys_over_sigma"] for i in range(1, 5)]
    cols = ["#f59e0b" if v >= 0.1 else "#10b981" for v in vals]
    ax.bar(bins, vals, color=cols, edgecolor="#1e293b", alpha=0.88)
    ax.axhline(
        0.1, color="#b91c1c", ls="--", lw=1.5, label="0.1σ benchmark (unmarginalized)"
    )
    ax.set_ylabel(r"$\max |\xi_{\rm sys}| / \sigma(\xi_+)$")
    ax.set_title("A. PSF Leakage Ratio per Source Bin (Gate S1)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: D1 & D3 B-mode and gamma_x PTEs
    ax = axes[0, 1]
    labels = [
        "COSEBIs\n12-83'",
        "COSEBIs\n1-250'",
        "COSEBIs\n5-250'",
        "Pure-EB\nξ_B+",
        "Pure-EB\nξ_B−",
        "LSx\nγ×",
        "frostz\nγ×",
    ]
    ptes = [
        d1["cosebis_12_83_pte"],
        d3["1-250_arcmin"],
        d3["5-250_arcmin"],
        d1["pure_eb_xip_B_pte"],
        d1["pure_eb_xim_B_pte"],
        d1["gamma_x_null"]["lsx"]["pte"],
        d1["gamma_x_null"]["frostz"]["pte"],
    ]
    c_b = ["#10b981" if p > 0.01 else "#ef4444" for p in ptes]
    ax.bar(labels, ptes, color=c_b, edgecolor="#1e293b", alpha=0.88)
    ax.axhline(0.01, color="#b91c1c", ls="--", lw=1.5, label="Gate threshold p = 0.01")
    ax.set_ylabel("Null-test PTE")
    ax.set_ylim(0, 1.05)
    ax.set_title("B. B-Mode & Cross-Shear Null PTEs (Gates D1 & D3)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)

    # Panel C: D4 Blind-safe relative bin-pair amplitudes (Hazard H2 bin 2!)
    ax = axes[1, 0]
    p_names = list(d4.keys())
    rel_a = [d4[k]["rel_A"] for k in p_names]
    rel_e = [d4[k]["err"] for k in p_names]
    x = np.arange(len(p_names))
    is_b2 = ["2" in k for k in p_names]
    for i in range(len(p_names)):
        col = "#dc2626" if is_b2[i] else "#2563eb"
        ax.errorbar(x[i], rel_a[i], yerr=rel_e[i], fmt="o", color=col, capsize=3, ms=6)
    ax.axhline(1.0, color="#0f172a", ls="--", lw=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(p_names)
    ax.set_ylabel(r"Relative amplitude $A_{ij} / A_{\rm joint}$ (blind-safe)")
    ax.set_title(
        f"C. Bin-Pair E-Mode Consistency (D4 / H2: χ²/9={ssd['stage_D']['D4']['chi2_9dof']:.1f}, p={ssd['stage_D']['D4']['pte']:.3f})"
    )
    ax.plot([], [], "o", color="#dc2626", label="Pairs involving Bin 2")
    ax.plot([], [], "o", color="#2563eb", label="Other pairs")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)

    # Panel D: D6 2-pt systematics splits & 3x2pt shear-ratio PTEs
    ax = axes[1, 1]
    sp_labels = [
        "North vs\nSouth",
        "Seeing\nHi vs Lo",
        "maglim\nDeep vs Sh.",
        "SIZE_RATIO\n>0.5 vs fid",
        "SNR>15\nvs fid",
        "LSx\nShear-Ratio",
        "frostz\nShear-Ratio",
    ]
    sp_ptes = [
        d6["north_vs_south"]["pte"],
        d6["seeing_high_vs_low"]["pte"],
        d6["maglim_deep_vs_shallow"]["pte"],
        d6["deeper_size_sr0p5_vs_fid"]["pte"],
        d6["high_snr_15_vs_fid"]["pte"],
        diag["shear_ratio_test"]["lsx"]["pte"],
        diag["shear_ratio_test"]["frostz"]["pte"],
    ]
    c_sp = ["#10b981" if p > 0.01 else "#ef4444" for p in sp_ptes]
    ax.bar(sp_labels, sp_ptes, color=c_sp, edgecolor="#1e293b", alpha=0.88)
    ax.axhline(0.01, color="#b91c1c", ls="--", lw=1.5, label="Gate threshold p = 0.01")
    ax.set_ylabel("Consistency PTE")
    ax.set_ylim(0, 1.05)
    ax.set_title("D. Blinded 2-pt Splits (incl. maglim) & Shear-Ratio Tests (Gate D6)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_DIR / "r4_null_tests_and_splits.png")
    plt.close(fig)


def plot_contour_2d(ax, x, y, color, label, ls="-"):
    """Plot 68% and 95% 2D Gaussian-kernel contours on strictly zero-centered (dOm, dS8)."""
    H, xedges, yedges = np.histogram2d(x, y, bins=40)
    H = H.T
    xc = 0.5 * (xedges[:-1] + xedges[1:])
    yc = 0.5 * (yedges[:-1] + yedges[1:])
    H_flat = np.sort(H.ravel())[::-1]
    cdf = np.cumsum(H_flat) / np.sum(H_flat)
    lvl68 = H_flat[np.searchsorted(cdf, 0.68)]
    lvl95 = H_flat[np.searchsorted(cdf, 0.95)]
    ax.contour(
        xc,
        yc,
        H,
        levels=[lvl95, lvl68],
        colors=[color],
        linestyles=[ls, ls],
        linewidths=[1.3, 2.2],
    )
    ax.plot([], [], color=color, ls=ls, lw=2.2, label=label)


def plot_blinded_contours(sp: dict) -> None:
    """Figure 3: Strictly blinded ZERO-CENTERED (dOm, dS8) contours (LSx & frostz)."""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.6))
    fig.suptitle(
        "Strictly Blinded UNIONS v2.0.0 3×2pt Posteriors (Zero-Centered: Absolute Cosmology Concealed)",
        fontsize=12.5,
        fontweight="bold",
    )

    # Panel A: LSx 3x2pt vs Cosmic Shear vs 2x2pt
    ax = axes[0]
    f_lsx = np.load(R4_CHAINS / "blinded_fiducial_lsx_zerocentered.npz")
    cs_lsx = np.load(R4_CHAINS / "blinded_cs_only_lsx_zerocentered.npz")
    t2_lsx = np.load(R4_CHAINS / "blinded_2x2pt_only_lsx_zerocentered.npz")
    plot_contour_2d(
        ax,
        cs_lsx["dOm"],
        cs_lsx["dS8"],
        "#64748b",
        f"Cosmic shear only (σ_S8={sp['lsx']['fiducial_widths_only']['sigma_S8_cs_only']:.4f})",
        ls="--",
    )
    plot_contour_2d(
        ax,
        t2_lsx["dOm"],
        t2_lsx["dS8"],
        "#f59e0b",
        f"LSx 2×2pt only (σ_S8={sp['lsx']['fiducial_widths_only']['sigma_S8_2x2pt_only']:.4f})",
        ls=":",
    )
    plot_contour_2d(
        ax,
        f_lsx["dOm"],
        f_lsx["dS8"],
        "#2563eb",
        f"LSx 3×2pt EFT (σ_S8={sp['lsx']['fiducial_widths_only']['sigma_S8']:.4f})",
        ls="-",
    )
    ax.axhline(0, color="#94a3b8", lw=0.8, ls=":")
    ax.axvline(0, color="#94a3b8", lw=0.8, ls=":")
    ax.set_xlabel(
        r"$\Delta \Omega_m = \Omega_m - \langle\Omega_m\rangle_{\rm blind,fid}$"
    )
    ax.set_ylabel(r"$\Delta S_8 = S_8 - \langle S_8\rangle_{\rm blind,fid}$")
    ax.set_title(
        f"A. LSx v0.92 Probe Consistency (CS vs 2×2pt: {sp['lsx']['gates']['P2']['tests']['cs_vs_2x2pt_tension']['tension_sigma']:.2f}σ)"
    )
    ax.legend(frameon=True, fontsize=8.5, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel B: LSx vs frostz w(theta) diagnostic (showing the exact multi-band random-mask blocker!)
    ax = axes[1]
    lsx_dv = np.load(R4_DATA / "unions_3x2pt_lsx_blinded.npz")
    fr_dv = np.load(R4_DATA / "unions_3x2pt_frostz_blinded.npz")
    th = lsx_dv["theta_arcmin"]
    colors = ["#2563eb", "#0891b2", "#059669", "#d97706", "#dc2626"]
    for k in range(5):
        ax.loglog(
            th,
            np.maximum(lsx_dv["w"][k], 1e-4),
            "-",
            color=colors[k],
            lw=1.8,
            label=f"LSx L{k + 1}" if k in (0, 4) else None,
        )
        ax.loglog(
            th,
            np.maximum(fr_dv["w"][k], 1e-4),
            "--",
            color=colors[k],
            lw=1.5,
            alpha=0.85,
            label=f"frostz L{k + 1} (r-band rand)" if k in (0, 4) else None,
        )
    ax.axhline(
        0.068,
        color="#dc2626",
        ls=":",
        lw=1.3,
        label="frostz +0.07 mask-mismatch plateau",
    )
    ax.set_xlabel(r"Angular separation $\theta$ [arcmin]")
    ax.set_ylabel(r"Galaxy clustering $w(\theta)$ (public / unblinded)")
    ax.set_title(
        "B. Real-Data Blocker Diagnosed: frostz Needs Multi-Band ugriz Randoms"
    )
    ax.legend(frameon=True, fontsize=8.0, loc="lower left")
    ax.grid(alpha=0.25, which="both")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "r4_blinded_3x2pt_contours.png")
    plt.close(fig)


def plot_robustness_and_selfcal(sp: dict) -> None:
    """Figure 4: Blinded model-robustness whisker plot (P4/P2/P5) + m(z)/Delta z self-calibration (LSx fiducial)."""
    p4_f = sp["lsx"]["gates"]["P4"]["variants"]
    p2_f = sp["lsx"]["gates"]["P2"]["tests"]
    p5_f = sp["lsx"]["gates"]["P5"]
    sig_fid = sp["lsx"]["fiducial_widths_only"]["sigma_S8"]

    items = [
        (
            "Linear cuts (8/6 Mpc/h)",
            p4_f["linear_8_6"]["dS8_sigma_fid"],
            p4_f["linear_8_6"]["sigma_S8"] / sig_fid,
        ),
        (
            "Baryons fixed (logT=7.8)",
            p4_f["baryons_fixed"]["dS8_sigma_fid"],
            p4_f["baryons_fixed"]["sigma_S8"] / sig_fid,
        ),
        (
            "Strong baryons (logT=8.3)",
            p4_f["baryons_strong_8p3"]["dS8_sigma_fid"],
            p4_f["baryons_strong_8p3"]["sigma_S8"] / sig_fid,
        ),
        (
            "TATT IA (A2, b_TA free)",
            p4_f["tatt_ia"]["dS8_sigma_fid"],
            p4_f["tatt_ia"]["sigma_S8"] / sig_fid,
        ),
        (
            "Gaussian cov only (no SSC/cNG)",
            p4_f["gaussian_cov_only"]["dS8_sigma_fid"],
            p4_f["gaussian_cov_only"]["sigma_S8"] / sig_fid,
        ),
        (
            "3× wider m(z) priors (S6)",
            p4_f["m_prior_3x"]["dS8_sigma_fid"],
            p4_f["m_prior_3x"]["sigma_S8"] / sig_fid,
        ),
        (
            "3× wider Δz priors",
            p4_f["dz_prior_3x"]["dS8_sigma_fid"],
            p4_f["dz_prior_3x"]["sigma_S8"] / sig_fid,
        ),
        (
            "H1 additive-E marginalized",
            p4_f["h1_add_e_marg"]["dS8_sigma_fid"],
            p4_f["h1_add_e_marg"]["sigma_S8"] / sig_fid,
        ),
        ("P5: Δz4 free [-0.3, 0.3]", p5_f["dS8_p5_sigma_diff"], 1.0),
        (
            "Drop Source Bin 2 (H2)",
            p2_f["drop_S2"]["dS8_in_sigma_fid"],
            p2_f["drop_S2"]["sigma_S8"] / sig_fid,
        ),
        (
            "Drop Source Bin 4 (H5)",
            p2_f["drop_S4"]["dS8_in_sigma_fid"],
            p2_f["drop_S4"]["sigma_S8"] / sig_fid,
        ),
        (
            "Cosmic shear only",
            p2_f["cosmic_shear_only"]["dS8_in_sigma_fid"],
            p2_f["cosmic_shear_only"]["sigma_S8"] / sig_fid,
        ),
        (
            "2×2pt only (LSx)",
            p2_f["2x2pt_only"]["dS8_in_sigma_fid"],
            p2_f["2x2pt_only"]["sigma_S8"] / sig_fid,
        ),
    ]

    fig, axes = plt.subplots(
        1, 2, figsize=(14.5, 6.4), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    fig.suptitle(
        "River 4 Blinded Model-Robustness Whisker Plot & 3×2pt Nuisance Self-Calibration (LSx Fiducial)",
        fontsize=12.5,
        fontweight="bold",
    )

    # Panel A: Whisker plot
    ax = axes[0]
    y = np.arange(len(items))[::-1]
    ax.axvspan(-0.3, 0.3, color="#dcfce7", alpha=0.7, label="±0.3σ minor threshold")
    ax.axvspan(-1.0, 1.0, color="#fef9c3", alpha=0.35, label="±1.0σ P4 robustness gate")
    ax.axvline(0.0, color="#0f172a", lw=1.0, ls="--")
    for idx, (lbl, shift, err_rel) in enumerate(items):
        col = (
            "#dc2626"
            if abs(shift) >= 1.0
            else ("#d97706" if abs(shift) >= 0.3 else "#2563eb")
        )
        ax.errorbar(
            shift, y[idx], xerr=err_rel * 0.35, fmt="o", color=col, capsize=3, ms=5.5
        )
    ax.set_yticks(y)
    ax.set_yticklabels([x[0] for x in items], fontsize=8.8)
    ax.set_xlabel(r"Blinded shift $\Delta S_8 / \sigma_{\rm fid}$ (zero-centered)")
    ax.set_title("A. Stage P4 & P2 Robustness Variants (LSx 3×2pt)")
    ax.legend(frameon=False, fontsize=8.2, loc="lower right")
    ax.grid(axis="x", alpha=0.3)

    # Panel B: Self-calibration of source Delta z_i (prior vs flat-prior 3x2pt vs fiducial 3x2pt)
    ax = axes[1]
    x_b = np.arange(4)
    w = 0.28
    prior_dz = [0.015, 0.015, 0.015, 0.018]
    lsx_flat = sp["lsx"]["gates"]["P4"]["variants"]["selfcal_flat_dz"][
        "sigma_dz_s_flat"
    ]
    lsx_fid = sp["lsx"]["gates"]["P4"]["variants"]["selfcal_flat_dz"]["sigma_dz_s_fid"]
    ax.bar(
        x_b - w,
        prior_dz,
        width=w,
        color="#94a3b8",
        edgecolor="#1e293b",
        label="Source photo-z prior",
    )
    ax.bar(
        x_b,
        lsx_flat,
        width=w,
        color="#3b82f6",
        edgecolor="#1e293b",
        label="LSx 3×2pt (flat Δz)",
    )
    ax.bar(
        x_b + w,
        lsx_fid,
        width=w,
        color="#10b981",
        edgecolor="#1e293b",
        label="LSx 3×2pt (with prior)",
    )
    ax.set_xticks(x_b)
    ax.set_xticklabels([f"Source Bin {i}" for i in range(1, 5)])
    ax.set_ylabel(r"$\sigma(\Delta z_{{\rm source}, i})$")
    ax.set_title("B. Real-Data Blinded 3×2pt Self-Calibration of Δz_i")
    ax.legend(frameon=False, fontsize=8.2)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "r4_robustness_whisker_and_selfcal.png")
    plt.close(fig)


def main() -> None:
    sv = json.loads((R4_DATA / "stage_v_results.json").read_text())
    ssd = json.loads((R4_DATA / "stage_sd_results.json").read_text())
    sp = json.loads((R4_DATA / "stage_p_results.json").read_text())

    plot_24gate_scorecard(sv, ssd, sp)
    plot_null_tests_and_splits(ssd)
    plot_blinded_contours(sp)
    plot_robustness_and_selfcal(sp)
    print("Generated all 4 strictly blinded River 4 figures in", FIG_DIR, flush=True)


if __name__ == "__main__":
    main()
