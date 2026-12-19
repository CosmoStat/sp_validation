#!/usr/bin/env python3
"""River 4 Wave 15: Publication-Grade Figures for Pre-Unblinding Readiness & Full Budget Closure.

Generates 2 strictly blinded PNG figures at `/project/6001537/cmurray/holiday_watershed/figures/`:
  1. `r4_w15_full_systematics_error_budget_v21_vs_v22.png`
     Waterfall/bar error budget of all verified Rivers 1-4 + Delta systematics comparing
     UNIONS v2.1 (`metacal` + PSFEx) vs UNIONS v2.2+ (`genshear` + `static_res_gp8_eb_cal` + Fix A)
     in both 5-bin `frostz` 3x2pt and Joint `LSx 3D + UNIONS 3x2pt`, with quadrature & coherent
     totals against UNIONS's `0.25 sigma` (strict) and `0.30 sigma` (production) gates.
  2. `r4_w15_blinded_option_b1_readiness_scorecard.png`
     Zero-centered `Delta S_8`, `Delta Omega_m` whiskered stability across all Option B1
     internal-consistency splits (N/S, S1-S4 LOO, free `b_{s^2}`, TATT, Opt C) alongside a
     green/amber pre-unblinding readiness gate table.

HARD BLINDING WALL:
  - Reads ONLY strictly zero-centered JSONs (`unions-r4-3x2pt-v1:b82796449dfc760e`).
  - Zero unshifted real-data cosmology anywhere in data, axes, or annotations.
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


def make_figure1_systematics_budget(ledger: dict) -> Path:
    """Figure 1: Full correlated systematics error budget (v2.1 metacal vs v2.2+ genshear)."""
    items = [r for r in ledger["items"] if r["id"] != "psf_4th_moment_m40_kurtosis_single_exp"]
    # Sort by max absolute impact in v2.2+ 3x2pt for crisp visual waterfall ordering
    items_sorted = sorted(
        items,
        key=lambda r: max(abs(r["v22_3x2pt_dS8_sigma"]), abs(r["v21_3x2pt_dS8_sigma"])),
        reverse=False,
    )

    labels = [r["label"] for r in items_sorted]
    y = np.arange(len(items_sorted))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.5, 8.2), gridspec_kw={"width_ratios": [1.35, 1.0]}, dpi=220
    )

    # Panel A: Per-systematic |Delta S_8|/sigma comparison (v2.1 metacal vs v2.2+ genshear in 3x2pt)
    v21_s8 = np.array([abs(r["v21_3x2pt_dS8_sigma"]) for r in items_sorted])
    v22_s8 = np.array([abs(r["v22_3x2pt_dS8_sigma"]) for r in items_sorted])
    # Cap bar visual length at 0.55σ with crisp annotation for the 2.32σ uncal mcal edge-on outlier
    cap = 0.52
    h = 0.36
    ax1.barh(y + h / 2, np.minimum(v21_s8, cap), height=h, color="#D95F02", alpha=0.85, label="v2.1 metacal + PSFEx (3×2pt)")
    ax1.barh(y - h / 2, np.minimum(v22_s8, cap), height=h, color="#1B9E77", alpha=0.90, label="v2.2+ genshear + Fix A (3×2pt)")

    for i, (a21, a22, r) in enumerate(zip(v21_s8, v22_s8, items_sorted)):
        if a21 > cap:
            ax1.text(cap - 0.01, i + h / 2, f" {a21:.2f}σ (uncal) →", va="center", ha="right", fontsize=7.5, color="white", fontweight="bold")
        elif a21 >= 0.08:
            ax1.text(a21 + 0.008, i + h / 2, f"{r['v21_3x2pt_dS8_sigma']:+.2f}σ", va="center", ha="left", fontsize=7.2, color="#8C3B00")
        if a22 >= 0.08:
            ax1.text(a22 + 0.008, i - h / 2, f"{r['v22_3x2pt_dS8_sigma']:+.2f}σ", va="center", ha="left", fontsize=7.2, color="#0D5C43")

    ax1.axvline(0.25, color="#B2182B", ls="--", lw=1.4, label="UNIONS strict gate (0.25σ)")
    ax1.axvline(0.30, color="#67001F", ls=":", lw=1.4, label="UNIONS prod. gate (0.30σ)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.set_xlim(0.0, 0.58)
    ax1.set_xlabel(r"$|\Delta S_8| / \sigma(S_8)$  (5-bin frostz 3×2pt, Option B1)", fontsize=10)
    ax1.set_title("A. Individual Verified Systematics (Rivers 1–4 & Delta Bursts 1–28)", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="x", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.0, framealpha=0.92)

    # Panel B: Quadrature vs Coherent Worst-Case Totals (3x2pt vs Joint 3D+3x2pt)
    t = ledger["totals"]
    regimes = [
        ("v2.1 cal.\n3×2pt", t["v21_3x2pt_balrog_edgeon_calibrated"], "#E68A3E"),
        ("v2.1 cal.\nJoint", t["v21_joint_balrog_edgeon_calibrated"], "#D95F02"),
        ("v2.2+ coadd\n3×2pt", t["v22_3x2pt_coadd_psfex"], "#7570B3"),
        ("v2.2+ coadd\nJoint", t["v22_joint_coadd_psfex"], "#542788"),
        ("v2.2+ GP8\n3×2pt", t["v22_3x2pt_mitigated_single_exp_psf"], "#66C2A5"),
        ("v2.2+ full\n3×2pt", t["v22_3x2pt_full_mitigated"], "#1B9E77"),
        ("v2.2+ full\nJoint", t["v22_joint_full_mitigated"], "#006D2C"),
    ]
    x = np.arange(len(regimes))
    quad_s8 = [r[1]["quadrature_abs_dS8_sigma"] for r in regimes]
    quad_om = [r[1]["quadrature_abs_dOm_sigma"] for r in regimes]
    coh_s8 = [r[1]["coherent_worst_case_dS8_sigma"] for r in regimes]
    cols = [r[2] for r in regimes]

    w = 0.28
    ax2.bar(x - w, quad_s8, width=w, color=cols, edgecolor="black", lw=0.6, label=r"Quadrature $|\Delta S_8|/\sigma$")
    ax2.bar(x, quad_om, width=w, color=cols, alpha=0.45, edgecolor="black", lw=0.6, hatch="//", label=r"Quadrature $|\Delta \Omega_m|/\sigma$")
    ax2.bar(x + w, coh_s8, width=w, color="none", edgecolor="#444444", lw=1.0, ls="--", label=r"Coherent worst-case $\sum |\Delta S_8|/\sigma$")

    for i, (qs, qo, cs) in enumerate(zip(quad_s8, quad_om, coh_s8)):
        ax2.text(i - w, qs + 0.015, f"{qs:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax2.text(i + w, cs + 0.015, f"{cs:.2f}", ha="center", va="bottom", fontsize=7.0, color="#444444")

    ax2.axhline(0.25, color="#B2182B", ls="--", lw=1.4, label="Strict gate (0.25σ)")
    ax2.axhline(0.30, color="#67001F", ls=":", lw=1.4, label="Prod. gate (0.30σ)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([r[0] for r in regimes], fontsize=7.3)
    ax2.set_ylim(0.0, 1.18)
    ax2.set_ylabel(r"Total Systematics Budget ($\sigma$)", fontsize=10)
    ax2.set_title("B. Quadrature & Coherent Budget Closure (3×2pt vs Joint)", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    fig.suptitle(
        "UNIONS 5-bin frostz 3×2pt + Joint LSx 3D: Pre-Unblinding Systematics Error Budget (v2.1 vs v2.2+, Option B1)\n"
        f"Strictly Blinded Stamp: {ledger['blind_id']}:{ledger['blind_sha256']}  |  Zero Unshifted Real Cosmology",
        fontsize=11.5, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_p = FIG_DIR / "r4_w15_full_systematics_error_budget_v21_vs_v22.png"
    fig.savefig(out_p, dpi=220)
    plt.close(fig)
    return out_p


def make_figure2_readiness_scorecard(stress: dict, scorecard: dict) -> Path:
    """Figure 2: Zero-centered Option B1 internal-consistency whiskers + green/amber readiness table."""
    chains = stress["chains"]
    ref_s8_sig = float(chains["joint_optB1"]["sigma_s8"])
    ref_om_sig = float(chains["joint_optB1"]["sigma_om"])

    rows_plot = [
        ("joint_optB1", "Joint Option B1 (Fiducial Ref.)"),
        ("joint_optC", "Joint Option C (L1+L4+L5 clean)"),
        ("joint_optB1_north", "North Half (Dec ≥ 43.80°)"),
        ("joint_optB1_south", "South Half (Dec < 43.80°)"),
        ("joint_optB1_drop_S1", "Drop Source Bin S1"),
        ("joint_optB1_drop_S2", "Drop Source Bin S2"),
        ("joint_optB1_drop_S3", "Drop Source Bin S3"),
        ("joint_optB1_drop_S4", "Drop Source Bin S4"),
        ("joint_optB1_free_bs2", r"1-Loop Free $b_{s^2}$ (vs co-ev)"),
        ("joint_optB1_tatt", "TATT IA (vs NLA)"),
    ]

    fig = plt.figure(figsize=(16.5, 8.6), dpi=220)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.55], wspace=0.14, left=0.16, right=0.985, top=0.88, bottom=0.09)
    ax_s8 = fig.add_subplot(gs[0, 0])
    ax_om = fig.add_subplot(gs[0, 1], sharey=ax_s8)
    ax_tbl = fig.add_subplot(gs[0, 2])

    y = np.arange(len(rows_plot))[::-1]

    for ax, param_key, sig_key, ref_sig, xlabel, xlims in [
        (ax_s8, "delta_s8_vs_joint_optB1", "sigma_s8", ref_s8_sig, r"Zero-Centered $\Delta S_8$ (vs Joint Option B1)", (-0.044, 0.046)),
        (ax_om, "delta_om_vs_joint_optB1", "sigma_om", ref_om_sig, r"Zero-Centered $\Delta \Omega_m$ (vs Joint Option B1)", (-0.011, 0.0135)),
    ]:
        ax.axvspan(-ref_sig, ref_sig, color="#1B9E77", alpha=0.10, label=r"$\pm 1\sigma_{\rm ref}$")
        ax.axvspan(-0.3 * ref_sig, 0.3 * ref_sig, color="#1B9E77", alpha=0.18, label=r"$\pm 0.3\sigma_{\rm ref}$")
        ax.axvline(0.0, color="black", ls="--", lw=1.0)
        for yi, (ck, lbl) in zip(y, rows_plot):
            m = chains[ck]
            val = float(m[param_key])
            err = float(m[sig_key])
            col = "#006D2C" if ck == "joint_optB1" else ("#D95F02" if ck == "joint_optC" else "#1F78B4")
            mk = "D" if ck == "joint_optB1" else "o"
            ax.errorbar(val, yi, xerr=err, fmt=mk, color=col, ecolor=col, capsize=3, ms=5.5, lw=1.5)
            z = val / ref_sig
            ax.text(val + err + 0.08 * ref_sig, yi, f"{z:+.2f}σ", va="center", ha="left", fontsize=7.5, color="#222222")
        ax.set_xlim(*xlims)
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.grid(axis="x", alpha=0.25)

    ax_s8.set_yticks(y)
    ax_s8.set_yticklabels([r[1] for r in rows_plot], fontsize=8.8)
    ax_s8.set_title(r"A. Blinded $\Delta S_8$ Stability (Option B1)", fontsize=10.2, fontweight="bold")
    ax_om.set_title(r"B. Blinded $\Delta \Omega_m$ Stability (Option B1)", fontsize=10.2, fontweight="bold")
    plt.setp(ax_om.get_yticklabels(), visible=False)
    ax_s8.legend(loc="lower left", fontsize=7.8, framealpha=0.9)

    # Panel C: Green/Amber Pre-Unblinding Gate Table
    ax_tbl.axis("off")
    ax_tbl.set_title("C. Pre-Unblinding Readiness Gate Scorecard", fontsize=10.2, fontweight="bold", pad=10)
    gates = scorecard["gates"]
    n_g = len(gates)
    y_top = 0.97
    dy = 0.94 / max(n_g, 1)

    for idx_g, g in enumerate(gates):
        yc = y_top - (idx_g + 0.5) * dy
        st = g["status"]
        if st == "PASS":
            bg, fg, tag = "#E5F5E0", "#006D2C", "PASS"
        elif st.startswith("CONDITIONAL"):
            bg, fg, tag = "#FFF3CD", "#9A6700", "COND."
        else:
            bg, fg, tag = "#FDE0DD", "#B2182B", "BLOCK"

        ax_tbl.add_patch(plt.Rectangle((0.0, yc - dy * 0.44), 1.0, dy * 0.88, facecolor=bg, edgecolor="#CCCCCC", lw=0.6, transform=ax_tbl.transAxes))
        ax_tbl.text(0.02, yc, tag, transform=ax_tbl.transAxes, va="center", ha="left", fontsize=7.6, fontweight="bold", color=fg)
        ax_tbl.text(0.14, yc + dy * 0.14, g["title"], transform=ax_tbl.transAxes, va="center", ha="left", fontsize=7.6, fontweight="bold", color="#111111")
        metric_short = g["metric"] if len(g["metric"]) <= 74 else g["metric"][:71] + "..."
        ax_tbl.text(0.14, yc - dy * 0.18, metric_short, transform=ax_tbl.transAxes, va="center", ha="left", fontsize=6.7, color="#333333")

    gc = scorecard["gate_counts"]
    fig.suptitle(
        f"Blinded Option B1 Internal-Consistency Stress Battery & Pre-Unblinding Readiness Scorecard\n"
        f"Stamp: {scorecard['blind_id']}:{scorecard['blind_sha256']}  |  "
        f"100% Exact-NL HMC (max Rhat={stress['max_rhat_cosmo']:.4f}, max |dχ²|={stress['max_nl_check_dchi2']:.1e})  |  "
        f"Gates: {gc['PASS']} PASS, {gc['CONDITIONAL_mitigation_ready']} CONDITIONAL, {gc['BLOCKER']} BLOCKER",
        fontsize=11.0, fontweight="bold", y=0.985,
    )
    out_p = FIG_DIR / "r4_w15_blinded_option_b1_readiness_scorecard.png"
    fig.savefig(out_p, dpi=220)
    plt.close(fig)
    return out_p


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ledger = json.loads((R4_DATA / "wave15_systematics_error_budget_ledger.json").read_text())
    stress = json.loads((R4_DATA / "wave15_option_b1_stress_suite.json").read_text())
    scorecard = json.loads((R4_DATA / "wave15_pre_unblinding_readiness_scorecard.json").read_text())

    p1 = make_figure1_systematics_budget(ledger)
    p2 = make_figure2_readiness_scorecard(stress, scorecard)
    print(f"Wrote:\n  {p1}\n  {p2}")


if __name__ == "__main__":
    main()
