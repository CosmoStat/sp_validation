#!/usr/bin/env python3
"""River 4 Wave 9: Publication Figures for k_max/Multipole Forensics & 5-Bin L5_unwise_bright Joint.

Strictly zero-centered (HARD BLINDING WALL):
  - Asserts |mean(ref)| < 1e-12 on loaded NPZ chains and JSON summaries.
  - Carries blind stamp `unions-r4-3x2pt-v1:b82796449dfc760e` in figure titles/footers.
  - Never plots unshifted real-data (Omega_m, S_8, sigma_8).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse

R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
DATA_DIR = R4_DIR / "data"
CHAIN_DIR = R4_DIR / "chains"
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")


def _draw_cov_ellipse(
    ax: plt.Axes,
    samples_xy: np.ndarray,
    color: str,
    label: str | None = None,
    ls: str = "-",
    lw: float = 2.0,
    alpha_fill: float = 0.14,
    zorder: int = 3,
) -> None:
    """Draw 68% and 95% Gaussianized posterior contours from strictly zero-centered samples."""
    mu = np.mean(samples_xy, axis=0)
    cov = np.cov(samples_xy.T)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    for chi2_fac, a_f, lbl in [(2.2957, alpha_fill, label), (6.1801, alpha_fill * 0.45, None)]:
        w, h = 2.0 * np.sqrt(np.maximum(vals, 1e-18) * chi2_fac)
        ell_f = Ellipse(
            xy=(mu[0], mu[1]), width=w, height=h, angle=angle,
            facecolor=color, edgecolor="none", alpha=a_f, zorder=zorder,
        )
        ell_e = Ellipse(
            xy=(mu[0], mu[1]), width=w, height=h, angle=angle,
            facecolor="none", edgecolor=color, linestyle=ls, linewidth=lw,
            label=lbl, zorder=zorder + 1,
        )
        ax.add_patch(ell_f)
        ax.add_patch(ell_e)
    ax.plot(mu[0], mu[1], "o", color=color, ms=4.5, zorder=zorder + 2)


def make_figure_1_kmax_forensics(foren: dict, w9: dict) -> Path:
    """Figure 1: 2x2 k_max ladder, 1D profile likelihood + slice split, EFT priors, and blinded residuals."""
    plt.rcParams.update({"font.size": 10.5, "axes.labelsize": 11, "axes.titlesize": 11.5})
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.2), dpi=180)
    stamp_txt = f"{foren['blind_id']}:{foren['blind_sha256']}"

    # --- Panel A: Fine k_max ladder (P0+P2 vs P0-only) ---
    ax = axes[0, 0]
    k_keys = ["k0p100", "k0p120", "k0p150", "k0p175", "k0p200", "k0p220"]
    ks = np.array([foren["kmax_ladder_joint_p02"][k]["k_max"] for k in k_keys])
    y_jt_02 = np.array([foren["kmax_ladder_joint_p02"][k]["dOm_map"] for k in k_keys])
    e_jt_02 = np.array([foren["kmax_ladder_joint_p02"][k]["sigma_Om_fisher"] for k in k_keys])
    y_3d_02 = np.array([foren["kmax_ladder_3d_p02"][k]["dOm_map"] for k in k_keys])
    y_jt_0 = np.array([foren["kmax_ladder_joint_p0_only"][k]["dOm_map"] for k in k_keys])
    e_jt_0 = np.array([foren["kmax_ladder_joint_p0_only"][k]["sigma_Om_fisher"] for k in k_keys])

    ax.axhline(0.0, color="0.45", ls="--", lw=1.0)
    ax.axvspan(0.195, 0.225, color="#e8f5e9", alpha=0.65, label="Plateau ($k_{\\max} \\geq 0.20$)")
    ax.errorbar(ks, y_jt_02, yerr=e_jt_02, fmt="o-", color="#1b4f72", lw=2.2, ms=6.5, capsize=3,
                label="Joint $P_0+P_2$ MAP ($\\pm 1\\sigma_{\\rm Fisher}$)")
    ax.plot(ks, y_3d_02, "s--", color="#5dade2", lw=1.6, ms=5.5, label="LSx 3D alone $P_0+P_2$ MAP")
    ax.errorbar(ks + 0.002, y_jt_0, yerr=e_jt_0, fmt="^-", color="#b03a2e", lw=2.0, ms=6.0, capsize=3,
                label="Joint $P_0$-only MAP")

    # Overlay converged exact-NL posterior shifts at k=0.15 and 0.20 (phys_mod)
    f_20 = w9["fits"]["joint_opt4b_q70_k020_phys"]
    f_15 = w9["fits"]["joint_opt4b_q70_k015_phys"]
    ax.errorbar(
        [0.15 - 0.0025, 0.20 - 0.0025],
        [f_15["dOm"], f_20["dOm"]],
        yerr=[f_15["sigma_Om"], f_20["sigma_Om"]],
        fmt="D", color="#117864", ms=7.0, capsize=3.5, lw=1.8, zorder=6,
        label="Exact-NL MCMC (phys_mod)",
    )
    ax.set_xlabel("$k_{\\max}\\ [h\\,{\\rm Mpc}^{-1}]$")
    ax.set_ylabel("$\\Delta\\Omega_m$ (zero-centered at fiducial Joint $k_{\\max}=0.20$)")
    ax.set_title("A. $k_{\\max}$ Ladder & Multipole Split ($P_0$ vs $P_0+P_2$)")
    ax.legend(fontsize=8.5, loc="upper right", frameon=True)
    ax.grid(alpha=0.25)

    # --- Panel B: 1D Profile-Likelihood Scans + Redshift Slice Split ---
    ax = axes[0, 1]
    styles = [
        ("joint_w8_wide_k0p200", "#1b4f72", "-", "Joint $k\\leq 0.20$ (w8_wide)"),
        ("joint_w8_wide_k0p150", "#1b4f72", "--", "Joint $k\\leq 0.15$ (w8_wide)"),
        ("joint_phys_mod_k0p200", "#117864", "-", "Joint $k\\leq 0.20$ (phys_mod)"),
        ("joint_phys_mod_k0p150", "#117864", "--", "Joint $k\\leq 0.15$ (phys_mod)"),
    ]
    for key, col, ls, lbl in styles:
        p = foren["profile_likelihood_scans"][key]
        ax.plot(p["dOm_grid"], p["delta_minus2logP"], color=col, ls=ls, lw=2.2, marker="o", ms=3.5, label=lbl)
    ax.axhline(1.0, color="0.5", ls=":", lw=1.0)
    ax.axhline(4.0, color="0.5", ls=":", lw=1.0)
    ax.text(-0.023, 1.3, "$1\\sigma$", color="0.4", fontsize=8.5)
    ax.text(-0.023, 4.3, "$2\\sigma$", color="0.4", fontsize=8.5)
    ax.set_ylim(-0.2, 16.0)
    ax.set_xlabel("$\\Delta\\Omega_m$ (strictly zero-centered)")
    ax.set_ylabel("$\\Delta(-2\\ln\\mathcal{P})_{\\rm profile}$")
    ax.set_title("B. Exact 1D Profile Likelihood & Redshift-Slice Split")
    ax.legend(fontsize=8.5, loc="upper right", frameon=True)
    ax.grid(alpha=0.25)

    # Inset text box for redshift slice split
    z1_s = foren["redshift_slice_split"]["z1_mid"]["shift_k015_minus_k020_sigma_ref"]
    z2_s = foren["redshift_slice_split"]["z2_high"]["shift_k015_minus_k020_sigma_ref"]
    z1_d = foren["redshift_slice_split"]["z1_mid"]["shift_k015_minus_k020_dOm"]
    z2_d = foren["redshift_slice_split"]["z2_high"]["shift_k015_minus_k020_dOm"]
    ax.text(
        0.03, 0.94,
        "Redshift-slice split ($k_{0.15} - k_{0.20}$):\n"
        f"  $z_1$ [0.15, 0.35]: $\\Delta\\Omega_m = {z1_d:+.4f}$ ({z1_s:+.2f}$\\sigma_{{\\rm ref}}$)\n"
        f"  $z_2$ [0.35, 0.55]: $\\Delta\\Omega_m = {z2_d:+.4f}$ ({z2_s:+.2f}$\\sigma_{{\\rm ref}}$)",
        transform=ax.transAxes, va="top", ha="left", fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fef9e7", edgecolor="#b7950b", alpha=0.95),
    )

    # --- Panel C: EFT Prior Sensitivity & Exact-NL Convergence Closure ---
    ax = axes[1, 0]
    presets = ["w8_wide", "phys_mod", "phys_tight", "zero_ct_a2"]
    plabels = ["w8_wide\n($\\sigma_{c,a2}=50$)", "phys_mod\n($\\sigma_c=15, a_2=10$)", "phys_tight\n($\\sigma_c=10, a_2=5$)", "zero_ct_a2\n($c_0=c_2=a_2=0$)"]
    x_pos = np.arange(len(presets))
    shifts_map = [foren["eft_prior_sensitivity"][p]["shift_k015_minus_k020_sigma_ref"] for p in presets]
    bars = ax.bar(x_pos - 0.16, shifts_map, width=0.32, color="#2e86c1", alpha=0.88, label="Exact MAP shift ($k_{0.15}-k_{0.20}$)")

    # Exact-NL MCMC bars for w8_wide and phys_mod
    mc_w8 = w9["comparisons"]["opt4b_k015_vs_k020_w8"]["dOm_sigma_ref"]
    mc_ph = w9["comparisons"]["opt4b_k015_vs_k020_phys"]["dOm_sigma_ref"]
    rh_w8 = w9["fits"]["joint_opt4b_q70_k015_w8"]["rhat_max"]
    rh_ph = w9["fits"]["joint_opt4b_q70_k015_phys"]["rhat_max"]
    ax.bar([0 + 0.18, 1 + 0.18], [mc_w8, mc_ph], width=0.32, color="#117864", alpha=0.88, label="Exact-NL MCMC shift")
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05, f"{b.get_height():+.2f}$\\sigma$", ha="center", va="bottom", fontsize=8.5)
    ax.text(0 + 0.18, mc_w8 + 0.05, f"{mc_w8:+.2f}$\\sigma$\n($\\hat{{R}}$={rh_w8:.3f})", ha="center", va="bottom", fontsize=8.0, color="#0e6251")
    ax.text(1 + 0.18, mc_ph + 0.05, f"{mc_ph:+.2f}$\\sigma$\n($\\hat{{R}}$={rh_ph:.3f})", ha="center", va="bottom", fontsize=8.0, color="#0e6251")

    ax.axhline(0.0, color="0.4", lw=0.9)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(plabels, fontsize=9)
    ax.set_ylabel("$\\Delta\\Omega_m(k_{0.15} - k_{0.20})\\ /\\ \\sigma_{\\rm ref}$")
    ax.set_ylim(0.0, max(max(shifts_map), mc_w8, mc_ph) + 0.65)
    ax.set_title("C. EFT Prior Sensitivity: Data-Driven Shift vs Prior Volume")
    ax.legend(fontsize=8.5, loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # --- Panel D: Blinded Whitened 3D Residuals (z1_mid vs z2_high) ---
    ax = axes[1, 1]
    res22 = foren["blinded_3d_residuals"]["joint_p02_k0p220"]
    for sl, col, mkr, lbl_sl in [
        ("z1_mid", "#2e86c1", "o", "$z_1$ [0.15, 0.35]"),
        ("z2_high", "#c0392b", "s", "$z_2$ [0.35, 0.55]"),
    ]:
        ke = np.array(res22[sl]["k_eff"])
        p0_z = np.array(res22[sl]["p0_tier_combined_pull"])
        p2_z = np.array(res22[sl]["p2_tier_combined_pull"])
        ax.plot(ke, p0_z, f"{mkr}-", color=col, lw=1.8, ms=5.0, label=f"{lbl_sl} $P_0(k)$")
        ax.plot(ke, p2_z, f"{mkr}:", color=col, lw=1.4, ms=4.0, alpha=0.72, label=f"{lbl_sl} $P_2(k)$")
    ax.axhline(0.0, color="0.3", lw=1.0)
    ax.axhspan(-2.0, 2.0, color="0.92", zorder=0)
    ax.axvline(0.15, color="#8e44ad", ls="--", lw=1.4, label="$k_{\\max}=0.15$")
    ax.axvline(0.20, color="#117864", ls="--", lw=1.4, label="$k_{\\max}=0.20$")
    ax.set_xlabel("$k_{\\rm eff}\\ [h\\,{\\rm Mpc}^{-1}]$")
    ax.set_ylabel("Tier-combined pull $(P_{\\rm obs} - P_{\\rm fit}) / \\sigma$")
    ax.set_title("D. Strictly Blinded 3D $P_0, P_2$ Residual Spectrum ($k \\leq 0.22$)")
    ax.legend(fontsize=7.8, ncol=2, loc="lower left", frameon=True)
    ax.grid(alpha=0.25)

    fig.suptitle(
        f"River 4 Wave 9 — LSx 3D $k_{{\\max}} = 0.15$ vs $0.20\\ h/\\mathrm{{Mpc}}$ Forensics  [BLINDED: {stamp_txt}]",
        fontsize=12.5, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = FIG_DIR / "r4_w9_kmax_multipole_forensics.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def make_figure_2_l5_bright_joint(w9: dict, chains: dict) -> Path:
    """Figure 2: 1x3 Strictly Zero-Centered 4-Bin vs 5-Bin L5_unwise_bright Joint Contours, FoM & Stability."""
    plt.rcParams.update({"font.size": 10.5, "axes.labelsize": 11, "axes.titlesize": 11.5})
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4), dpi=180)
    stamp_txt = f"{w9['blind_id']}:{w9['blind_sha256']}"

    # --- Panel A: Strictly zero-centered 2D contours ---
    ax = axes[0]
    contour_specs = [
        ("unions_3x2pt_opt4b_q70", "#7f8c8d", "--", 1.7, 0.08, "4-bin opt_4bin 2D"),
        ("unions_3x2pt_l5_bright_hybrid", "#2980b9", "--", 1.8, 0.10, "5-bin L5_bright hyb 2D"),
        ("joint_opt4b_q70_k020_w8", "#2c3e50", "-", 2.3, 0.14, "4-bin Joint (Ref)"),
        ("joint_l5_bright_hybrid_k020_w8", "#117864", "-", 2.4, 0.18, "5-bin L5_bright Joint"),
        ("joint_l5_bright_hybrid_k020_marg_alpha5", "#d35400", ":", 2.1, 0.05, "5-bin Joint + marg $\\alpha_5$"),
    ]
    for key, col, ls, lw, af, lbl in contour_specs:
        s = chains[f"{key}_dOm_dS8"]
        _draw_cov_ellipse(ax, s, color=col, ls=ls, lw=lw, alpha_fill=af, label=lbl)
    ax.axvline(0.0, color="0.4", ls=":", lw=0.9)
    ax.axhline(0.0, color="0.4", ls=":", lw=0.9)
    ax.set_xlabel("$\\Delta\\Omega_m$ (zero-centered at 4-bin Joint Ref)")
    ax.set_ylabel("$\\Delta S_8$ (zero-centered at 4-bin Joint Ref)")
    ax.set_title("A. Blinded 68%/95% Contours: 4-Bin vs 5-Bin L5_bright")
    ax.legend(fontsize=8.2, loc="upper right", frameon=True)
    ax.grid(alpha=0.25)

    # --- Panel B: FoM(S8, Om) Precision Ladder ---
    ax = axes[1]
    fom_items = [
        ("4-bin 2D\n(opt_4bin)", "unions_3x2pt_opt4b_q70", "#95a5a6"),
        ("5-bin 2D\n(L5_bright)", "unions_3x2pt_l5_bright_hybrid", "#5dade2"),
        ("4-bin Joint\n(k<=0.20)", "joint_opt4b_q70_k020_w8", "#34495e"),
        ("5-bin Joint\n(L5_bright)", "joint_l5_bright_hybrid_k020_w8", "#117864"),
        ("5-bin Joint\n(+marg α5)", "joint_l5_bright_hybrid_k020_marg_alpha5", "#d35400"),
        ("5-bin Joint\n(k<=0.15)", "joint_l5_bright_hybrid_k015_phys", "#7d3c98"),
    ]
    x_pos = np.arange(len(fom_items))
    foms = [w9["fits"][k]["fom_S8_Om"] for _, k, _ in fom_items]
    cols = [c for _, _, c in fom_items]
    bars = ax.bar(x_pos, foms, color=cols, alpha=0.9, width=0.62)
    fom_ref = w9["fits"]["joint_opt4b_q70_k020_w8"]["fom_S8_Om"]
    for b, (_, k, _) in zip(bars, fom_items):
        v = b.get_height()
        rh = w9["fits"][k]["rhat_max"]
        pct = 100.0 * (v / fom_ref - 1.0)
        tag = f"{v:,.0f}\n({pct:+.1f}%)" if k != "joint_opt4b_q70_k020_w8" else f"{v:,.0f}\n(Ref)"
        ax.text(b.get_x() + b.get_width() / 2, v + 180, tag, ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        ax.text(b.get_x() + b.get_width() / 2, 320, f"{rh:.3f}", ha="center", va="bottom", fontsize=7.3, color="white", fontweight="bold")
    ax.text(0.03, 0.96, "White labels = $\\hat{R}_{\\max}$", transform=ax.transAxes, fontsize=8.0, color="0.25", ha="left", va="top")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([lbl for lbl, _, _ in fom_items], fontsize=7.5)
    ax.set_ylabel("${\\rm FoM}(S_8, \\Omega_m)$")
    ax.set_ylim(0, max(foms) * 1.22)
    ax.set_title("B. Exact-NL Figure-of-Merit Gain & Convergence")
    ax.grid(axis="y", alpha=0.25)

    # --- Panel C: Blinded Stability Whiskers ---
    ax = axes[2]
    stab_rows = [
        ("5-bin vs 4-bin (2D)", w9["comparisons"]["l5_bright_vs_opt4b_2d"]),
        ("5-bin vs 4-bin (Joint)", w9["comparisons"]["l5_bright_vs_opt4b_joint_w8"]),
        ("5-bin Joint + marg $\\alpha_5$", w9["comparisons"]["l5_bright_marg_alpha5_vs_fixed"]),
        ("4-bin phys vs w8_wide", w9["comparisons"]["opt4b_k020_phys_vs_w8"]),
        ("5-bin $k_{0.15}$ vs $k_{0.20}$", w9["comparisons"]["l5_bright_k015_vs_k020_phys"]),
        ("4-bin $k_{0.15}$ vs $k_{0.20}$ (phys)", w9["comparisons"]["opt4b_k015_vs_k020_phys"]),
        ("4-bin $P_0$ $k_{0.15}$ vs $k_{0.20}$", w9["comparisons"]["opt4b_p0only_k015_vs_k020_phys"]),
    ]
    y_pos = np.arange(len(stab_rows))[::-1]
    ax.axvspan(-0.5, 0.5, color="#e8f8f5", alpha=0.85, label="$|\\Delta| < 0.5\\sigma$")
    ax.axvline(0.0, color="0.4", ls="--", lw=1.0)
    for y, (lbl, comp) in zip(y_pos, stab_rows):
        ax.plot(comp["dS8_sigma_ref"], y + 0.14, "o", color="#1b4f72", ms=6.5, label="$\\Delta S_8 / \\sigma_{\\rm ref}$" if y == y_pos[0] else None)
        ax.plot(comp["dOm_sigma_ref"], y - 0.14, "s", color="#c0392b", ms=6.5, label="$\\Delta\\Omega_m / \\sigma_{\\rm ref}$" if y == y_pos[0] else None)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in stab_rows], fontsize=8.5)
    ax.set_xlabel("Blinded shift ($\\sigma_{\\rm ref}$)")
    ax.set_xlim(-2.2, 2.5)
    ax.set_title("C. Blinded Cosmology Stability Matrix")
    ax.legend(fontsize=8.2, loc="lower left", frameon=True)
    ax.grid(axis="x", alpha=0.25)

    t4 = w9["comparisons"]["tension_3d_vs_2d"]["lsx3d_phys_vs_opt4b_2d"]
    t5 = w9["comparisons"]["tension_3d_vs_2d"]["lsx3d_phys_vs_l5_bright_2d"]
    fig.suptitle(
        f"River 4 Wave 9 — 5-Bin L5_unwise_bright Hybrid-Cov Joint LSx 3D + UNIONS 3×2pt\n"
        f"(3D vs 2D PTE: 4-bin={t4['pte_2d']:.3f}, 5-bin={t5['pte_2d']:.3f}  |  BLINDED: {stamp_txt})",
        fontsize=11.5, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    out = FIG_DIR / "r4_w9_l5_bright_joint_contours_and_fom.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    foren = json.loads((DATA_DIR / "wave9_kmax_forensics.json").read_text())
    w9 = json.loads((DATA_DIR / "wave9_l5_bright_joint_and_kmax.json").read_text())
    chains = np.load(CHAIN_DIR / "wave9_l5_bright_joint_chains_zero_centered.npz")

    # HARD BLINDING WALL ASSERTION
    ref_s = chains["joint_opt4b_q70_k020_w8_dOm_dS8"]
    assert abs(float(np.mean(ref_s[:, 0]))) < 1e-12
    assert abs(float(np.mean(ref_s[:, 1]))) < 1e-12

    f1 = make_figure_1_kmax_forensics(foren, w9)
    f2 = make_figure_2_l5_bright_joint(w9, chains)
    print(f"Saved figures:\n  {f1}\n  {f2}")


if __name__ == "__main__":
    main()
