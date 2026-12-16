#!/usr/bin/env python3
"""Generate publication-grade strictly-blinded figures for River 4 Wave 8.

HARD BLINDING WALL:
- Reads ONLY strictly zero-centered (dOm, dS8) chains and summary JSON.
- Verifies blind stamp and strict zero-centering (< 1e-12 on fiducial) before plotting.
- NEVER plots absolute (Omega_m, S_8, sigma_8).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np

BV_DIR = Path(__file__).resolve().parent
R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
DATA_DIR = R4_DIR / "data"
CHAIN_DIR = R4_DIR / "chains"
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")

if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from blinding import require_blind_stamp  # noqa: E402


def _add_contour_kde_or_ell(
    ax,
    samples: np.ndarray,
    color: str,
    label: str,
    fill: bool = False,
    ls: str = "-",
    lw: float = 2.0,
    alpha_fill: float = 0.22,
):
    """Plot 68% and 95% credibility ellipses from exact nonlinear (dOm, dS8) MCMC samples."""
    mean = np.mean(samples, axis=0)
    cov = np.cov(samples.T)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))

    for idx, (scale, alph) in enumerate([(np.sqrt(6.1801), alpha_fill * 0.50), (np.sqrt(2.2957), alpha_fill)]):
        w, h = 2.0 * scale * np.sqrt(np.maximum(vals, 1e-16))
        if fill:
            ax.add_patch(Ellipse(xy=mean, width=w, height=h, angle=theta, facecolor=color, edgecolor="none", alpha=alph, zorder=3))
        ax.add_patch(
            Ellipse(
                xy=mean, width=w, height=h, angle=theta,
                facecolor="none", edgecolor=color, linestyle=ls if idx == 1 else ":",
                linewidth=lw if idx == 1 else lw * 0.7,
                label=label if idx == 1 else None, zorder=4,
            )
        )
    ax.plot(mean[0], mean[1], marker="o", color=color, ms=4.5, zorder=5)


def make_figures() -> list[Path]:
    summ = json.loads((DATA_DIR / "wave8_nonlinear_3d_joint_validation.json").read_text())
    require_blind_stamp({
        "BLIND_ID": summ["blind_id"],
        "BLIND_SHA256": summ["blind_sha256"],
        "BLIND_MODE": summ["blind_mode"],
    })

    ch = np.load(CHAIN_DIR / "wave8_nonlinear_3d_joint_chains_zero_centered.npz")
    ref_key = "joint_clean5b_crosscov_nbody_ssc"
    s_fid = ch[f"{ref_key}_dOm_dS8"]
    if abs(float(np.mean(s_fid[:, 0]))) > 1e-10 or abs(float(np.mean(s_fid[:, 1]))) > 1e-10:
        raise RuntimeError("HARD BLINDING WALL VIOLATION: fiducial chain is not zero-centered!")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 9.8,
        "axes.titlesize": 10.8,
        "axes.labelsize": 10.2,
        "legend.fontsize": 8.4,
        "figure.dpi": 160,
    })

    stamp_txt = f"STRICTLY BLINDED · EXACT NONLINEAR MCMC · {summ['blind_id']}:{summ['blind_sha256']}"
    fits = summ["fits"]
    comps = summ["comparisons"]

    # =========================================================================
    # Figure 1: Exact Nonlinear Contours, 3D Cov Calibration & 2D x 3D Cross-Cov
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.4), gridspec_kw={"width_ratios": [1.18, 1.0]})

    s_2d = ch["unions_3x2pt_clean5b_dOm_dS8"]
    s_3d = ch["lsx3d_win_rebin3_k020_dOm_dS8"]
    s_bd = ch["joint_clean5b_win_rebin3_k020_dOm_dS8"]
    s_wk = ch["joint_clean5b_crosscov_wick_ssc_dOm_dS8"]
    s_k15 = ch["joint_clean5b_win_rebin3_k015_dOm_dS8"]

    _add_contour_kde_or_ell(ax1, s_2d, "#0f766e", f"UNIONS 3×2pt (clean_5b) · $\\chi^2/\\nu={fits['unions_3x2pt_clean5b']['rchi2']:.2f}$", fill=True, ls="--", lw=1.9, alpha_fill=0.12)
    _add_contour_kde_or_ell(ax1, s_3d, "#d95f02", f"LSx 3D (win-rebin3) · $\\chi^2/\\nu={fits['lsx3d_win_rebin3_k020']['rchi2']:.2f}$", fill=True, ls="-.", lw=1.9, alpha_fill=0.12)
    _add_contour_kde_or_ell(ax1, s_bd, "#6b4e71", f"Joint (block-diag) · FoM={fits['joint_clean5b_win_rebin3_k020']['fom_S8_Om']:,.0f}", fill=False, ls="--", lw=1.8)
    _add_contour_kde_or_ell(ax1, s_fid, "#1d3557", f"Joint + 2D×3D Cross-Cov · FoM={fits[ref_key]['fom_S8_Om']:,.0f}", fill=True, ls="-", lw=2.3, alpha_fill=0.28)
    _add_contour_kde_or_ell(ax1, s_k15, "#b86b28", f"Joint ($k_{{\\max}}=0.15$) · $\\sigma(\\Omega_m)={fits['joint_clean5b_win_rebin3_k015']['sigma_Om']:.4f}$", fill=False, ls=":", lw=1.9)

    ax1.axhline(0.0, color="0.55", lw=0.8, ls=":")
    ax1.axvline(0.0, color="0.55", lw=0.8, ls=":")
    all_x = np.concatenate([s_2d[:, 0], s_3d[:, 0], s_fid[:, 0]])
    all_y = np.concatenate([s_2d[:, 1], s_3d[:, 1], s_fid[:, 1]])
    ax1.set_xlim(-max(0.045, 3.0 * float(np.std(all_x))), max(0.045, 3.0 * float(np.std(all_x))))
    ax1.set_ylim(-max(0.035, 3.0 * float(np.std(all_y))), max(0.035, 3.0 * float(np.std(all_y))))
    ax1.set_xlabel(r"$\Delta \Omega_m = \Omega_m - \Omega_m^{\rm fid,blind}$")
    ax1.set_ylabel(r"$\Delta S_8 = S_8 - S_8^{\rm fid,blind}$")
    ax1.set_title("A. Exact Nonlinear Blinded Joint Contours & 2D×3D Cross-Cov")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax1.grid(True, alpha=0.22)

    tens = comps["compatibility_3d_vs_3x2pt"]["clean5b_win_rebin3_k020"]
    xc_imp = comps["crosscov_2d3d_impact"]["nbody_ssc_vs_block_diag"]
    k15_imp = comps["kmax_015_vs_020_shift"]["calibrated_win_rebin3_exact_nl"]
    box1 = (
        f"Exact NL verified: max $|\\Delta\\chi^2_{{\\rm nl}}| = {fits[ref_key]['nl_check_max_dchi2']:.1e}$\n"
        f"3D vs 3×2pt: $\\Delta S_8={tens['dS8_sigma']:+.2f}\\sigma$, $\\Delta\\Omega_m={tens['dOm_sigma']:+.2f}\\sigma$ (PTE={tens['pte_2d']:.3f})\n"
        f"2D×3D cross-cov: $\\Delta\\Omega_m={xc_imp['dOm_sigma_ref']:+.2f}\\sigma$, FoM {xc_imp['fom_shift_pct']:+.1f}%\n"
        f"$k_{{\\max}}=0.15$ vs $0.20$: $\\Delta\\Omega_m={k15_imp['dOm_sigma_ref']:+.2f}\\sigma$, $\\Delta S_8={k15_imp['dS8_sigma_ref']:+.2f}\\sigma$"
    )
    ax1.text(0.03, 0.03, box1, transform=ax1.transAxes, fontsize=8.0, va="bottom",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#1d3557", alpha=0.94))

    # Panel B: 3D Covariance Calibration rchi2 & Shifts Summary
    c_labels = [
        "W7 Unwin $C_G$\n($\\Delta k=0.005$)",
        "Unwin $C_G$+SSC\n($\\Delta k=0.015$)",
        "Win $WC_{\\rm in}W^T$+SSC\n($\\Delta k=0.015$)",
        "Win $WC_{\\rm in}W^T$+LW\n($\\Delta k=0.005$)",
    ]
    c_keys = ["lsx3d_unwin_k020", "lsx3d_unwin_rebin3_k020", "lsx3d_win_rebin3_k020", "lsx3d_win_lw_k020"]
    rchi2_vals = [fits[k]["rchi2"] for k in c_keys]
    sig_om_vals = [fits[k]["sigma_Om"] for k in c_keys]
    colors_b = ["#8d99ae", "#457b9d", "#1d3557", "#6b4e71"]
    x_pos = np.arange(len(c_labels))
    bars = ax2.bar(x_pos, rchi2_vals, color=colors_b, width=0.58, edgecolor="#222", lw=0.8, alpha=0.9)
    ax2.axhline(1.0, color="#2a9d8f", lw=1.4, ls="--", label=r"Calibrated $\chi^2/\nu = 1.0$")
    ax2.axhspan(0.8, 1.2, color="#2a9d8f", alpha=0.08)
    for bar, rv, som in zip(bars, rchi2_vals, sig_om_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, rv + 0.04, f"{rv:.2f}\n($\\sigma_{{\\Omega_m}}={som:.4f}$)",
                 ha="center", va="bottom", fontsize=8.1, fontweight="bold")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(c_labels, fontsize=8.6)
    ax2.set_ylabel(r"LSx 3D Alone Reduced $\chi^2 / \nu_{\rm eff}$")
    ax2.set_ylim(0.0, max(1.45, max(rchi2_vals) * 1.25))
    ax2.set_title("B. Diagnosis & Calibration of LSx 3D Covariance ($\\chi^2/\\nu$)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax2.grid(True, axis="y", alpha=0.22)

    fig.suptitle(f"River 4 Wave 8 · Exact Nonlinear Joint LSx 3D + UNIONS 3×2pt & Cross-Covariance Closure\n{stamp_txt}", fontsize=10.2, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p1 = FIG_DIR / "r4_w8_nonlinear_cov3d_crosscov.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)

    # =========================================================================
    # Figure 2: River 2 Wave 2 depth_stratified_q70 & opt_4bin_strat_q70 Joint Benchmark
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

    s_q5_2d = ch["unions_3x2pt_strat_q70_5b_dOm_dS8"]
    s_q5_jt = ch["joint_strat_q70_5b_crosscov_dOm_dS8"]
    s_q4_2d = ch["unions_3x2pt_opt4b_q70_dOm_dS8"]
    s_q4_jt = ch["joint_opt4b_q70_crosscov_dOm_dS8"]

    _add_contour_kde_or_ell(ax1, s_2d, "#6c757d", f"2D clean_5b · FoM={fits['unions_3x2pt_clean5b']['fom_S8_Om']:,.0f}", fill=False, ls=":", lw=1.6)
    _add_contour_kde_or_ell(ax1, s_q5_2d, "#2e7d5b", f"2D strat_q70 (5b) · FoM={fits['unions_3x2pt_strat_q70_5b']['fom_S8_Om']:,.0f}", fill=False, ls="--", lw=1.7)
    _add_contour_kde_or_ell(ax1, s_fid, "#1d3557", f"Joint clean_5b · FoM={fits[ref_key]['fom_S8_Om']:,.0f}", fill=True, ls="-", lw=2.1, alpha_fill=0.22)
    _add_contour_kde_or_ell(ax1, s_q5_jt, "#2e7d5b", f"Joint strat_q70 (5b) · FoM={fits['joint_strat_q70_5b_crosscov']['fom_S8_Om']:,.0f}", fill=True, ls="-", lw=2.2, alpha_fill=0.22)
    _add_contour_kde_or_ell(ax1, s_q4_jt, "#b86b28", f"Joint opt4b_q70 (4b) · FoM={fits['joint_opt4b_q70_crosscov']['fom_S8_Om']:,.0f}", fill=True, ls="-.", lw=2.1, alpha_fill=0.18)

    ax1.axhline(0.0, color="0.55", lw=0.8, ls=":")
    ax1.axvline(0.0, color="0.55", lw=0.8, ls=":")
    all_x2 = np.concatenate([s_2d[:, 0], s_q5_2d[:, 0], s_fid[:, 0], s_q5_jt[:, 0], s_q4_jt[:, 0]])
    all_y2 = np.concatenate([s_2d[:, 1], s_q5_2d[:, 1], s_fid[:, 1], s_q5_jt[:, 1], s_q4_jt[:, 1]])
    ax1.set_xlim(-max(0.045, 2.8 * float(np.std(all_x2))), max(0.045, 2.8 * float(np.std(all_x2))))
    ax1.set_ylim(-max(0.035, 2.8 * float(np.std(all_y2))), max(0.035, 2.8 * float(np.std(all_y2))))
    ax1.set_xlabel(r"$\Delta \Omega_m = \Omega_m - \Omega_m^{\rm fid,blind}$")
    ax1.set_ylabel(r"$\Delta S_8 = S_8 - S_8^{\rm fid,blind}$")
    ax1.set_title("A. Blinded Exact-NL Joint Contours: clean_5b vs frostz q70")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax1.grid(True, alpha=0.22)

    q5_cmp = comps["frostz_q70_joint_benchmark"]["strat_q70_5b_joint_vs_clean5b_joint"]
    q4_cmp = comps["frostz_q70_joint_benchmark"]["opt4b_q70_joint_vs_clean5b_joint"]
    box2 = (
        f"Joint shifts vs clean_5b fiducial:\n"
        f"  strat_q70 (5b): $\\Delta S_8={q5_cmp['dS8_sigma_ref']:+.2f}\\sigma$, $\\Delta\\Omega_m={q5_cmp['dOm_sigma_ref']:+.2f}\\sigma$, FoM {q5_cmp['fom_shift_pct']:+.1f}%\n"
        f"  opt4b_q70 (4b): $\\Delta S_8={q4_cmp['dS8_sigma_ref']:+.2f}\\sigma$, $\\Delta\\Omega_m={q4_cmp['dOm_sigma_ref']:+.2f}\\sigma$, FoM {q4_cmp['fom_shift_pct']:+.1f}%"
    )
    ax1.text(0.03, 0.03, box2, transform=ax1.transAxes, fontsize=8.1, va="bottom",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#2e7d5b", alpha=0.94))

    # Panel B: FoM(S8, Om) comparison bars across 2D-alone vs Joint 3D+3x2pt+crosscov
    groups = ["clean_5b\n(Wave 6 base)", "depth_stratified_q70\n(R2W3/4 5-bin)", "opt_4bin_strat_q70\n(R2W3/4 4-bin)"]
    fom_2d = [
        fits["unions_3x2pt_clean5b"]["fom_S8_Om"],
        fits["unions_3x2pt_strat_q70_5b"]["fom_S8_Om"],
        fits["unions_3x2pt_opt4b_q70"]["fom_S8_Om"],
    ]
    fom_jt = [
        fits[ref_key]["fom_S8_Om"],
        fits["joint_strat_q70_5b_crosscov"]["fom_S8_Om"],
        fits["joint_opt4b_q70_crosscov"]["fom_S8_Om"],
    ]
    x_g = np.arange(len(groups))
    w_b = 0.34
    b_2d = ax2.bar(x_g - w_b / 2, fom_2d, width=w_b, color="#8ecae6", edgecolor="#1d3557", lw=0.9, label="UNIONS 3×2pt alone (no $w_{\\rm lsx}$)")
    b_jt = ax2.bar(x_g + w_b / 2, fom_jt, width=w_b, color="#1d3557", edgecolor="#111", lw=0.9, label="Joint LSx 3D + 3×2pt + 2D×3D Cross-Cov")
    for b1, b2, v1, v2 in zip(b_2d, b_jt, fom_2d, fom_jt):
        ax2.text(b1.get_x() + b1.get_width() / 2, v1 + 220, f"{v1:,.0f}", ha="center", va="bottom", fontsize=8.2)
        ax2.text(b2.get_x() + b2.get_width() / 2, v2 + 220, f"{v2:,.0f}\n({v2/v1:.2f}×)", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#1d3557")

    ax2.set_xticks(x_g)
    ax2.set_xticklabels(groups, fontsize=8.8)
    ax2.set_ylabel(r"$\mathrm{FoM}(S_8, \Omega_m) = [\det \mathrm{Cov}(S_8, \Omega_m)]^{-1/2}$")
    ax2.set_ylim(0, max(fom_jt) * 1.44)
    ax2.set_title("B. Combined Exact-NL Precision Gain Across frostz Selections")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax2.grid(True, axis="y", alpha=0.22)

    fig.suptitle(f"River 4 Wave 8 · Depth-Invariant frostz (q70) Benchmark Inside Exact-NL Joint 3D + 3×2pt\n{stamp_txt}", fontsize=10.2, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p2 = FIG_DIR / "r4_w8_frostz_q70_joint_benchmark.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)

    print(f"Saved Wave 8 figures: {p1}, {p2}")
    return [p1, p2]


if __name__ == "__main__":
    make_figures()
