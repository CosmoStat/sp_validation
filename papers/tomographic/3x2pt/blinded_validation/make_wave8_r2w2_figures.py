#!/usr/bin/env python3
"""Generate publication-grade strictly-blinded figures for River 2 Wave 2:
  1. /project/6001537/cmurray/holiday_watershed/figures/r2_w2_depth_invariant_frostz.png
  2. /project/6001537/cmurray/holiday_watershed/figures/r2_w2_lsx_l5_diagnosis.png

HARD BLINDING WALL:
- Reads ONLY strictly-blinded zero-centered JSONs (verifying blind_id stamp).
- NEVER plots or annotates absolute (Omega_m, S_8, sigma_8).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R4_DATA = Path("/project/6001537/cmurray/holiday_watershed/river4/data")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 8.8,
    "figure.dpi": 180,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def make_figure_1_depth_invariant_frostz() -> None:
    mocks = json.loads((R4_DATA / "wave8_depth_invariant_mocks.json").read_text())
    real = json.loads((R4_DATA / "wave8_real_frostz_depth_invariant.json").read_text())
    nz_cal = json.loads((R4_DATA / "wave8_frostz_selection_nz.json").read_text())
    assert real.get("blind_id") == "unions-r4-3x2pt-v1"

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), constrained_layout=True)

    # --- Panel A: Mock narcissus.population spatial-depth w(theta) chi2/dof ---
    ax = axes[0, 0]
    m_keys = [
        ("baseline_i22p5", "Baseline\n(i<22.5)"),
        ("raw_deepopt", "Raw DeepOpt\n(σz≤0.035)"),
        ("bright_i21p5", "Bright\n(i<21.5)"),
        ("joint_riz_complete", "Joint r/i/z\nComplete"),
        ("depth_stratified_q70", "Depth-Strat\nq70 (5-bin)"),
        ("depth_decorrelated_q70", "Depth-Decorr\nq70 (5-bin)"),
        ("opt_4bin_strat_q70", "Depth-Strat\nq70 (4-bin)"),
    ]
    x = np.arange(len(m_keys))
    w_raw = [mocks["strategies"][k]["rchi2_raw_all"] for k, _ in m_keys]
    w_nn = [mocks["strategies"][k]["rchi2_nn_all"] for k, _ in m_keys]
    w_bar = 0.36
    b1 = ax.bar(x - w_bar / 2, w_raw, width=w_bar, color="#c0392b", alpha=0.82, label="Raw (UNIONS depth injected)")
    b2 = ax.bar(x + w_bar / 2, w_nn, width=w_bar, color="#2980b9", alpha=0.90, label="After spatial-CV neural $w_{\\rm sys}$")
    ax.axhline(1.0, color="#2c3e50", ls="--", lw=1.2, label="Ideal $\\chi^2/\\nu = 1$")
    ax.set_yscale("log")
    ax.set_ylim(0.25, 320.0)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in m_keys], fontsize=8.5)
    ax.set_ylabel("Mock $w(\\theta)$ $\\chi^2/\\nu$ vs uniform-depth truth")
    ax.set_title("A. narcissus.population Spatial-Depth Mocks (6 Realizations)")
    for rect, val in zip(b1, w_raw):
        ax.text(rect.get_x() + rect.get_width() / 2, val * 1.12, f"{val:.1f}", ha="center", va="bottom", fontsize=7.5, color="#922b21", fontweight="bold")
    for rect, val in zip(b2, w_nn):
        ax.text(rect.get_x() + rect.get_width() / 2, val * 1.12, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5, color="#1b4f72", fontweight="bold")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # --- Panel B: Real UNIONS depth-coupling collapse & spec-z n(z) tightening ---
    ax = axes[0, 1]
    r_keys = [
        ("raw_deepopt", "Raw DeepOpt"),
        ("bright_i21p5", "Bright i<21.5"),
        ("depth_decorrelated_q70", "Depth-Decorr q70"),
        ("depth_stratified_q70", "Depth-Strat q70 (5b)"),
        ("opt_4bin_strat_q70", "Depth-Strat q70 (4b)"),
    ]
    y_pos = np.arange(len(r_keys))
    slopes = [abs(real["real_depth_coupling"][k]["slope_per_sigma_depth"]) * 100.0 for k, _ in r_keys]
    cols_b = ["#c0392b", "#d35400", "#2980b9", "#1e8449", "#148f77"]
    bars = ax.barh(y_pos, slopes, color=cols_b, alpha=0.88, height=0.58)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl in r_keys])
    ax.invert_yaxis()
    ax.set_xlabel("|Depth-selection slope| (% fraction shift per $\\sigma_{\\rm depth}$)")
    ax.set_title("B. Real UNIONS Depth-Coupling Collapse (22.5M Lenses)")
    ax.set_xlim(0, 9.6)
    for bar, (k, _) in zip(bars, r_keys):
        val = abs(real["real_depth_coupling"][k]["slope_per_sigma_depth"]) * 100.0
        nmad = nz_cal[k]["global_sigma_nmad"]
        fout = nz_cal[k]["global_outlier_frac"] * 100.0
        ax.text(val + 0.18, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%  ($\\sigma_{{\\rm NMAD}}={nmad:.4f}$, $f_{{\\rm out}}={fout:.2f}\\%$)", va="center", fontsize=8.3)
    ax.text(
        0.97, 0.08,
        "Baseline (i<22.5): $\\sigma_{\\rm NMAD}=0.0234$, $f_{\\rm out}=6.59\\%$\nDepth-Strat q70: 63× lower depth slope,\n5.1× fewer outliers, 70% retention!",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.4", fc="#eafaf1", ec="#1e8449", lw=1.0),
    )

    # --- Panel C: Real UNIONS Blinded 3x2pt Precision & Goodness-of-Fit ---
    ax = axes[1, 0]
    v_keys = [
        ("baseline_5b_rec", "Baseline 5b\n(clean_5b)"),
        ("depth_stratified_q70", "Depth-Strat\nq70 (5b)"),
        ("depth_decorrelated_q70", "Depth-Decorr\nq70 (5b)"),
        ("opt_4bin_strat_q70", "Depth-Strat\nq70 (4b)"),
    ]
    xv = np.arange(len(v_keys))
    sig_s8 = [real["variants"][k]["sigma_S8"] for k, _ in v_keys]
    sig_om = [real["variants"][k]["sigma_Om"] for k, _ in v_keys]
    w_le = [real["variants"][k]["w_le100_rchi2"] for k, _ in v_keys]
    b_s8 = ax.bar(xv - 0.19, sig_s8, width=0.36, color="#2e86c1", alpha=0.90, label="$\\sigma(S_8)$ (blinded)")
    b_om = ax.bar(xv + 0.19, sig_om, width=0.36, color="#8e44ad", alpha=0.88, label="$\\sigma(\\Omega_m)$ (blinded)")
    ax.set_xticks(xv)
    ax.set_xticklabels([lbl for _, lbl in v_keys])
    ax.set_ylabel("Blinded 3×2pt Posterior Width ($\\sigma$)")
    ax.set_ylim(0.0, 0.0245)
    ax.set_title("C. Real UNIONS Blinded 3×2pt Precision (EFT 8/6, $\\theta\\leq 100'$)")
    for rect, v in zip(b_s8, sig_s8):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.0004, f"{v:.4f}", ha="center", va="bottom", fontsize=8.0, color="#1b4f72", fontweight="bold")
    for rect, v in zip(b_om, sig_om):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.0004, f"{v:.4f}", ha="center", va="bottom", fontsize=8.0, color="#5b2c6f", fontweight="bold")
    for i, (k, _) in enumerate(v_keys):
        ax.text(i, 0.0222, f"$w(\\leq100')$: {w_le[i]:.2f}\n$b_1$: {real['variants'][k]['b1_fit'][0]:.2f}–{real['variants'][k]['b1_fit'][-1]:.2f}", ha="center", va="top", fontsize=7.8, bbox=dict(boxstyle="round,pad=0.25", fc="#f8f9f9", ec="#bdc3c7"))
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    # --- Panel D: Spec-z n(z) Width Shrinkage per Bin & Blinded Shifts ---
    ax = axes[1, 1]
    bins_5 = np.arange(1, 6)
    std_base = [b["z_std_deep"] for b in nz_cal["baseline_5b_i22p5"]["bins"]]
    std_strat = [b["z_std_deep"] for b in nz_cal["depth_stratified_q70"]["bins"]]
    std_bright = [b["z_std_deep"] for b in nz_cal["bright_i21p5"]["bins"]]
    ax.plot(bins_5, std_base, "o-", color="#7f8c8d", lw=2.2, ms=7, label="Baseline 5b (i<22.5)")
    ax.plot(bins_5, std_bright, "s--", color="#d35400", lw=1.8, ms=6.5, label="Bright i<21.5 (L5 BCGs: $b_1\\to 3.5$, $N_{\\rm spec}=32$)")
    ax.plot(bins_5, std_strat, "D-", color="#1e8449", lw=2.5, ms=7.5, label="Depth-Strat q70 (5b): $-21\\%$ to $-47\\%$ narrower!")
    bins_4_x = np.array([1.2, 2.4, 3.6, 4.8])
    std_4b = [b["z_std_deep"] for b in nz_cal["opt_4bin_strat_q70"]["bins"]]
    ax.plot(bins_4_x, std_4b, "^:", color="#148f77", lw=2.0, ms=7, label="Depth-Strat q70 (4b): max|LOO|=2.21/2.53$\\sigma$")
    ax.set_xticks(bins_5)
    ax.set_xticklabels([f"L{k}" for k in bins_5])
    ax.set_ylabel("Spectroscopic $n(z)$ Width $\\sigma_z$ (deep-val)")
    ax.set_ylim(0.04, 0.215)
    ax.set_title("D. Per-Bin $n(z)$ Tail Tightening & Bright-Cut L5 Failure")
    ax.legend(loc="upper center", frameon=True, framealpha=0.92, fontsize=8.1)

    fig.suptitle(
        "UNIONS 3×2pt River 2 Wave 2: Depth-Invariant frostz Lens Selection (Strictly Blinded: unions-r4-3x2pt-v1)",
        fontsize=13.0, fontweight="bold",
    )
    out = FIG_DIR / "r2_w2_depth_invariant_frostz.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_figure_2_lsx_l5_diagnosis() -> None:
    d = json.loads((R4_DATA / "wave8_lsx_l5_diagnosis.json").read_text())
    assert d.get("blind_id") == "unions-r4-3x2pt-v1"

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.4), constrained_layout=True)

    # --- Panel A: Marginal vs Conditioned Residuals (LSx w L1-L5 & frostz w L1-L5) ---
    ax = axes[0]
    rc = d["root_cause_summary"]
    items = [
        ("LSx w L1", 0.21, 0.00),
        ("LSx w L2", 0.20, 0.06),
        ("LSx w L3", 0.37, 0.43),
        ("LSx w L4", 0.48, 0.45),
        ("LSx w L5\n(z≈0.49)", rc["lsx_w_L5_marginal_rchi2"], rc["lsx_w_L5_conditioned_rchi2"]),
        ("frostz w L2", 0.50, 0.53),
        ("frostz w L3\n(z≈0.52)", rc["frostz_w_L3_marginal_rchi2"], rc["frostz_w_L3_conditioned_rchi2"]),
        ("frostz w L4", 0.37, 0.32),
        ("frostz w L5", 0.38, 0.45),
    ]
    y = np.arange(len(items))
    marg = [it[1] for it in items]
    cond = [it[2] for it in items]
    ax.barh(y - 0.18, marg, height=0.34, color="#5dade2", label="Marginal $\\chi^2/n$")
    ax.barh(y + 0.18, cond, height=0.34, color="#c0392b", alpha=0.88, label="Conditioned $\\chi^2/n$ (given rest)")
    ax.axvline(1.0, color="#2c3e50", ls="--", lw=1.1)
    ax.set_yticks(y)
    ax.set_yticklabels([it[0] for it in items], fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlabel("$\\chi^2 / n_{\\rm pts}$ at Blinded 14-Tracer MAP")
    ax.set_xlim(0, 4.35)
    ax.set_title("A. Shared-Volume Collision ($r_{\\max}=0.698$)")
    ax.text(2.40, 4.15, "$\\langle z\\rangle_{\\rm cond}=-3.48$", fontsize=8.2, color="#922b21", fontweight="bold", va="center")
    ax.text(3.48, 6.15, "$\\langle z\\rangle_{\\rm cond}=+4.22$", fontsize=8.2, color="#922b21", fontweight="bold", va="center")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    # --- Panel B: Elimination & Mitigation Matrix for drop_lsx_L5 ---
    ax = axes[1]
    pm = d["physical_mitigations_from_30370146"]
    xc = d["xcov_mitigations"]
    sd = d["surgical_drops_from_30366687"]
    rows = [
        ("Standalone LSx (no frostz)", d["standalone_lsx_loo_from_30366687"]["drop_L5"]["dOm_sigma_diff"], "#1e8449"),
        ("14-tr Fiducial (Wave 6)", sd["drop_lsx_L5_ngn0"]["dOm_sigma_diff"], "#c0392b"),
        ("Surgical: drop w_lsx(L5) only", sd["drop_lsx_L5_w_only"]["dOm_sigma_diff"], "#922b21"),
        ("Surgical: drop γ_t,lsx(L5) only", sd["drop_lsx_L5_gt_only"]["dOm_sigma_diff"], "#1e8449"),
        ("Scale cut: LSx L5 12/12", pm["scale_lsx_L5_12_12"]["dOm_sigma_diff"], "#7f8c8d"),
        ("LSx DESI-matched n(z)", pm["lsx_desi_matched_nz"]["dOm_sigma_diff"], "#7f8c8d"),
        ("Wide dz_lsx_5 = 0.035", pm["lsx_L5_wide_dz_0p035"]["dOm_sigma_diff"], "#7f8c8d"),
        ("LSx L5 α_mag = 1.5 / 3.5", pm["lsx_L5_alpha_1.5"]["dOm_sigma_diff"], "#7f8c8d"),
        ("LW shrinkage λ = 0.05", xc["lw_lambda_0.05"]["dOm_sigma_diff"], "#7f8c8d"),
        ("LSx×frostz xcov × 0.5", xc["lsx_x_frostz_xcov_half"]["dOm_sigma_diff"], "#2980b9"),
        ("LSx×frostz xcov × 0.0", xc["lsx_x_frostz_xcov_zero"]["dOm_sigma_diff"], "#2980b9"),
        ("Mitigated: drop w_lsx(L5)", pm["drop_w_lsx_L5_keep_gt"]["dOm_sigma_diff"], "#1e8449"),
    ]
    ym = np.arange(len(rows))
    vals = [r[1] for r in rows]
    cols = [r[2] for r in rows]
    ax.axvspan(-2.0, 2.0, color="#eafaf1", alpha=0.8, zorder=0)
    ax.axvline(0.0, color="#2c3e50", lw=1.0)
    ax.axvline(-2.0, color="#1e8449", ls="--", lw=1.0)
    ax.axvline(2.0, color="#1e8449", ls="--", lw=1.0)
    ax.barh(ym, vals, color=cols, alpha=0.90, height=0.62)
    ax.set_yticks(ym)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.4)
    ax.invert_yaxis()
    ax.set_xlim(-5.15, 2.2)
    ax.set_xlabel("Blinded `drop_lsx_L5` $\\Delta\\Omega_m / \\sigma_{\\rm diff}$")
    ax.set_title("B. Root-Cause Elimination & Mitigation")
    for i, v in enumerate(vals):
        off = -0.10 if v < 0 else 0.10
        ha = "right" if v < 0 else "left"
        ax.text(v + off, i, f"{v:+.2f}σ", va="center", ha=ha, fontsize=7.8, fontweight="bold")

    # --- Panel C: Full 10-Lens-Bin LOO Verification under Recommended Mitigation ---
    ax = axes[2]
    loo = d["recommended_10bin_loo"]
    lkeys = [f"drop_fr_L{k}" for k in range(1, 6)] + [f"drop_lsx_L{k}" for k in range(1, 6)]
    llbls = [f"frostz L{k}" for k in range(1, 6)] + [f"LSx L{k}" for k in range(1, 6)]
    yl = np.arange(len(lkeys))
    s8_v = [loo[k]["dS8_sigma_diff"] for k in lkeys]
    om_v = [loo[k]["dOm_sigma_diff"] for k in lkeys]
    ax.axvspan(-2.0, 2.0, color="#eafaf1", alpha=0.8, zorder=0)
    ax.axvline(0.0, color="#2c3e50", lw=1.0)
    ax.axvline(-2.0, color="#1e8449", ls="--", lw=1.0)
    ax.axvline(2.0, color="#1e8449", ls="--", lw=1.0)
    ax.plot(s8_v, yl - 0.14, "o", color="#2980b9", ms=6.5, label="$\\Delta S_8 / \\sigma_{\\rm diff}$")
    ax.plot(om_v, yl + 0.14, "s", color="#8e44ad", ms=6.5, label="$\\Delta\\Omega_m / \\sigma_{\\rm diff}$")
    for i in range(len(lkeys)):
        ax.plot([0, s8_v[i]], [yl[i] - 0.14, yl[i] - 0.14], color="#2980b9", lw=1.6, alpha=0.7)
        ax.plot([0, om_v[i]], [yl[i] + 0.14, yl[i] + 0.14], color="#8e44ad", lw=1.6, alpha=0.7)
    ax.set_yticks(yl)
    ax.set_yticklabels(llbls, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_ylim(10.8, -0.7)
    ax.set_xlim(-3.2, 3.2)
    ax.set_xlabel("Blinded LOO Shift ($\\sigma_{\\rm diff}$)")
    ax.set_title("C. Mitigated 10-Bin LOO (`drop_w_lsx_L5_keep_gt`)")
    rf = d["recommended_fiducial"]
    ax.text(
        0.97, 0.03,
        f"Fiducial: $\\chi^2/\\nu={rf['rchi2']:.3f}$, $\\hat{{R}}\\leq 1.0092$\n$\\sigma(S_8)={rf['sigma_S8']:.4f}$, $\\sigma(\\Omega_m)={rf['sigma_Om']:.4f}$\n`drop_lsx_L5`: $+0.55\\sigma$ ($\\Omega_m$), $-0.34\\sigma$ ($S_8$)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", fc="#f8f9f9", ec="#7f8c8d", alpha=0.95),
    )
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    fig.suptitle(
        "UNIONS 3×2pt River 2 Wave 2: Root-Cause Diagnosis & Mitigation of 14-Tracer `drop_lsx_L5 = -3.14σ` (Strictly Blinded)",
        fontsize=12.8, fontweight="bold",
    )
    out = FIG_DIR / "r2_w2_lsx_l5_diagnosis.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    make_figure_1_depth_invariant_frostz()
    make_figure_2_lsx_l5_diagnosis()
