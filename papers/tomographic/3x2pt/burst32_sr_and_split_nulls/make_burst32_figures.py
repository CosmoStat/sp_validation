#!/usr/bin/env python3
"""Burst 32 Figures: Generate 2 strictly blinded, publication-grade PNG figures.

1. `/project/6001537/cmurray/holiday_watershed/figures/delta_b32_blinded_shear_ratio_null_test.png`
2. `/project/6001537/cmurray/holiday_watershed/figures/delta_b32_blinded_survey_split_null_forensics.png`

HARD BLINDING WALL: Reads ONLY the verified, strictly blinded `delta_burst32_sr_and_split_nulls_summary.json`
and asserts `assert_blinding_wall(data)` before plotting.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from sr_and_split_model import assert_blinding_wall  # noqa: E402

SUMMARY_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/delta_burst32_sr_and_split_nulls_summary.json")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def make_figure_1_shear_ratio(data: dict) -> Path:
    sr = data["shear_ratio"]
    ratios_obs = np.asarray(sr["ratios_obs_blinded"], dtype=float)
    sig_an = np.asarray(sr["sigma_analytic"], dtype=float)
    sig_jk = np.asarray(sr["sigma_jk"], dtype=float)
    r_nla = np.asarray(sr["theory_predictions"]["nla_fid"], dtype=float)
    r_tatt = np.asarray(sr["theory_predictions"]["tatt"], dtype=float)
    r_noia = np.asarray(sr["theory_predictions"]["no_ia"], dtype=float)
    rx = np.asarray(sr["gx_null_ratios_Rx"]["rx_ratios"], dtype=float)
    sig_rx = np.asarray(sr["gx_null_ratios_Rx"]["sigma_rx"], dtype=float)

    fig = plt.figure(figsize=(14.5, 8.2), dpi=180)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], width_ratios=[1.45, 1.0], hspace=0.34, wspace=0.25)

    # Panel A: 15 Small-Scale Shear Ratios (L1-L5 x S1-S3 / S4) vs NLA / TATT / No-IA
    ax0 = fig.add_subplot(gs[0, :])
    x = np.arange(15)
    # Shade lens bin bands
    for l_idx in range(5):
        if l_idx == 2:
            ax0.axvspan(l_idx * 3 - 0.45, l_idx * 3 + 2.45, color="#fff3cd", alpha=0.65, zorder=0)
        elif l_idx % 2 == 1:
            ax0.axvspan(l_idx * 3 - 0.45, l_idx * 3 + 2.45, color="#f2f4f7", alpha=0.8, zorder=0)
        ax0.text(
            l_idx * 3 + 1.0,
            1.12,
            f"L{l_idx+1} (z={data['z_means_lens'][l_idx]:.2f})\nPTE={sr['gof_analytic_nla_fid']['per_lens'][f'L{l_idx+1}']['pte']:.2f}",
            ha="center",
            va="top",
            fontsize=8.5,
            fontweight="bold" if l_idx == 2 else "normal",
            color="#8a4b00" if l_idx == 2 else "#222222",
        )

    ax0.plot(x, r_nla, "s-", color="#1f5aa6", lw=1.6, ms=5.5, label="Fiducial frostz + S1–S4 $n(z)$ + NLA", zorder=3)
    ax0.plot(x, r_tatt, "--", color="#2a9d8f", lw=1.3, label=r"TATT ($A_2=-0.5,\; b_{\rm TA}=1.0$)", zorder=2)
    ax0.plot(x, r_noia, ":", color="#6c757d", lw=1.3, label=r"No IA ($A_{\rm IA}=0$)", zorder=2)
    ax0.errorbar(x - 0.08, ratios_obs, yerr=sig_an, fmt="o", color="#111111", ms=5.0, capsize=3, lw=1.3, label="UNIONS Blinded SR (analytic cov)", zorder=4)
    ax0.errorbar(x + 0.08, ratios_obs, yerr=sig_jk, fmt="^", color="#c1121f", ms=4.5, capsize=2.5, lw=1.1, alpha=0.85, label="UNIONS Blinded SR (32-patch JK cov)", zorder=4)
    ax0.axhline(0.0, color="#888888", lw=0.8, ls="--")
    ax0.set_xticks(x)
    ax0.set_xticklabels([lbl.replace("_", "\n") for lbl in sr["labels"]], fontsize=8.0)
    ax0.set_ylabel(r"Small-Scale Shear Ratio  $R^{(l, s_i)} = \bar{\gamma}_t^{(l,s_i)} / \bar{\gamma}_t^{(l,s_4)}$", fontsize=10)
    gof_a = sr["gof_analytic_nla_fid"]
    gof_j = sr["gof_jk_hartlap_nla_fid"]
    ax0.set_title(
        f"UNIONS 5-bin frostz × S1–S4 Blinded Small-Scale Shear-Ratio Null Test ($R \\in [2, 6]$ Mpc/$h$) — "
        f"Analytic $\\chi^2$/dof = {gof_a['chi2']:.1f}/{gof_a['dof']} (PTE={gof_a['pte']:.3f}), "
        f"JK+Hartlap = {gof_j['chi2']:.1f}/{gof_j['dof']} (PTE={gof_j['pte']:.3f})",
        fontsize=10.3,
        fontweight="bold",
    )
    ax0.set_ylim(-0.68, 1.22)
    ax0.legend(loc="lower left", ncol=3, fontsize=8.2, frameon=True, framealpha=0.92)
    ax0.grid(axis="y", alpha=0.25)

    # Panel B: Cross-component null ratios R_x = bar_gx / bar_gt(S4)
    ax1 = fig.add_subplot(gs[1, 0])
    ax1.axhline(0.0, color="#333333", lw=1.0, ls="--")
    ax1.errorbar(x, rx, yerr=sig_rx, fmt="o", color="#6a040f", ms=4.8, capsize=3, lw=1.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl.replace("_", "\n") for lbl in sr["labels"]], fontsize=7.5)
    ax1.set_ylabel(r"Cross-Shear Null Ratio  $R_\times = \bar{\gamma}_\times^{(l,s_i)} / \bar{\gamma}_t^{(l,s_4)}$", fontsize=9.5)
    rx_info = sr["gx_null_ratios_Rx"]
    ax1.set_title(
        f"Pure-Null Cross-Shear Ratios $R_\\times$ (32-patch JK): $\\chi^2$/dof = {rx_info['chi2']:.1f}/{rx_info['dof']} (PTE={rx_info['pte']:.3f})",
        fontsize=9.8,
        fontweight="bold",
    )
    ax1.grid(axis="y", alpha=0.25)

    # Panel C: L3 X_lens = 0.854 geometric dz_L test across L1-L5
    ax2 = fig.add_subplot(gs[1, 1])
    y_pos = np.arange(5)
    dz_hat_an = [sr["dz_constraints_analytic"]["per_lens_free_dz_src_marg"][f"L{k+1}"]["dz_hat"] for k in range(5)]
    dz_sig_an = [sr["dz_constraints_analytic"]["per_lens_free_dz_src_marg"][f"L{k+1}"]["dz_sigma"] for k in range(5)]
    dz_hat_jk = [sr["dz_constraints_jk"]["per_lens_free_dz_src_marg"][f"L{k+1}"]["dz_hat"] for k in range(5)]
    dz_sig_jk = [sr["dz_constraints_jk"]["per_lens_free_dz_src_marg"][f"L{k+1}"]["dz_sigma"] for k in range(5)]
    dz_need = sr["l3_xlens_geometric_test"]["dz_l3_needed_to_explain_xlens_by_nz_shift_alone"]

    ax2.axvline(0.0, color="#333333", lw=1.0, ls="--")
    ax2.axvline(dz_need, color="#d62828", lw=1.6, ls="-.", label=rf"$\Delta z_{{L3}}$ needed for $X_{{\rm lens}}=0.854$ ({dz_need:+.3f})")
    ax2.errorbar(dz_hat_an, y_pos - 0.12, xerr=dz_sig_an, fmt="o", color="#1f5aa6", capsize=3, label=r"SR $\Delta z_L$ (analytic cov, src-marg)")
    ax2.errorbar(dz_hat_jk, y_pos + 0.12, xerr=dz_sig_jk, fmt="^", color="#c1121f", capsize=3, alpha=0.85, label=r"SR $\Delta z_L$ (32-patch JK cov)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([f"L{k+1}" for k in range(5)], fontsize=9.5)
    ax2.invert_yaxis()
    ax2.set_xlabel(r"Geometric Shear-Ratio Lens Shift  $\Delta z_{L}$", fontsize=9.5)
    ax2.set_title(r"Geometric Test of L3 $X_{\rm lens} = 0.854$ via SR $\Delta z_L$", fontsize=9.8, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=7.8, frameon=True, framealpha=0.95)
    ax2.grid(axis="x", alpha=0.25)

    fig.suptitle(
        f"Curiosity Delta Burst 32 — Strictly Blinded UNIONS 3×2pt Shear-Ratio Geometric Nulls "
        f"(unblinded=False | {data['blind_id']}:{data['blind_sha256']})",
        fontsize=11.0,
        y=0.985,
        color="#333333",
    )
    out = FIG_DIR / "delta_b32_blinded_shear_ratio_null_test.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_figure_2_survey_splits(data: dict) -> Path:
    splits = data["survey_splits"]
    keys = list(splits.keys())
    labels = [splits[k]["label"].replace("n_exp", r"$n_{\rm exp}$") for k in keys]
    y = np.arange(len(keys))

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 6.2), dpi=180, gridspec_kw={"width_ratios": [1.15, 1.15, 1.1]})

    # Panel A: Correlated Data-Vector Difference & Pure-Null PTEs
    ax = axes[0]
    pte_comb = [
        splits[k]["dv_diff_3x2pt"]["pte"] if splits[k]["w_sys_applied_to_w_theta"] else splits[k]["dv_diff_cs_ggl"]["pte"]
        for k in keys
    ]
    pte_cs = [splits[k]["dv_diff_cs"]["pte"] for k in keys]
    pte_ggl = [splits[k]["dv_diff_ggl"]["pte"] for k in keys]
    pte_dgx = [splits[k]["pure_null_delta_gx"]["pte"] for k in keys]

    ax.axvline(0.01, color="#d62828", lw=1.4, ls="--", label="Protocol gate (PTE = 0.01)")
    ax.scatter(pte_comb, y - 0.18, s=55, color="#1f5aa6", marker="o", label=r"$3\times 2$pt ($w_{\rm sys}$) / CS+GGL $\Delta d$", zorder=4)
    ax.scatter(pte_cs, y - 0.06, s=45, color="#2a9d8f", marker="s", label=r"Cosmic Shear $\Delta\xi_\pm$", zorder=3)
    ax.scatter(pte_ggl, y + 0.06, s=45, color="#e76f51", marker="^", label=r"GGL $\Delta\gamma_t$", zorder=3)
    ax.scatter(pte_dgx, y + 0.18, s=45, color="#6a040f", marker="D", label=r"Pure-null $\Delta\gamma_\times$", zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 1.3)
    ax.set_ylim(4.65, -0.55)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.0)
    ax.set_xlabel("Correlated Null PTE (log scale)", fontsize=9.5)
    ax.set_title(r"5-Split Data-Vector & $\Delta\gamma_\times$ Null PTEs", fontsize=10.0, fontweight="bold")
    ax.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.95)
    ax.grid(axis="x", alpha=0.25)

    # Panel B: Strictly Zero-Centered Blinded Delta S_8 and Delta Omega_m (Option B1)
    ax = axes[1]
    sh_list = [
        splits[k]["blinded_cosmo_shift_3x2pt_optB1"] if splits[k]["w_sys_applied_to_w_theta"] else splits[k]["blinded_cosmo_shift_cs_ggl_optB1"]
        for k in keys
    ]
    ds8 = [s["delta_S_8"] for s in sh_list]
    ss8 = [s["sigma_delta_S_8"] for s in sh_list]
    dom = [s["delta_omega_m"] for s in sh_list]
    som = [s["sigma_delta_omega_m"] for s in sh_list]
    pte2d = [s["pte_2d"] for s in sh_list]

    ax.axvline(0.0, color="#333333", lw=1.0, ls="--")
    ax.errorbar(ds8, y - 0.12, xerr=ss8, fmt="o", color="#1f5aa6", capsize=3.5, lw=1.4, label=r"Blinded $\Delta S_8$ (High $-$ Low)")
    ax.errorbar(dom, y + 0.12, xerr=som, fmt="s", color="#e76f51", capsize=3.5, lw=1.4, label=r"Blinded $\Delta \Omega_m$ (High $-$ Low)")
    for i, (k, p2) in enumerate(zip(keys, pte2d)):
        tag = r"$3\times 2$" if splits[k]["w_sys_applied_to_w_theta"] else "CS+GGL"
        ax.text(0.98, i - 0.28, f"{tag} 2D PTE={p2:.2f}", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7.8, color="#222222")
    ax.set_yticks(y)
    ax.set_yticklabels([""] * len(keys))
    ax.set_ylim(5.15, -0.65)
    ax.set_xlabel("Strictly Zero-Centered Blinded Shift (Option B1)", fontsize=9.5)
    ax.set_title(r"Zero-Centered Blinded $\Delta S_8$ & $\Delta \Omega_m$ Splits", fontsize=10.0, fontweight="bold")
    ax.legend(loc="lower center", ncol=1, fontsize=8.0, frameon=True, framealpha=0.96)
    ax.grid(axis="x", alpha=0.25)

    # Panel C: Full-Footprint Pure-Null Summary (20-pair gamma_x + Cosmic-Shear B-modes)
    ax = axes[2]
    gx_sum = data["pure_nulls"]["ggl_gx_20pair"]
    csb = data["pure_nulls"]["cosmic_shear_bmodes"]
    null_names = [
        "GGL $\\gamma_\\times$ (20 pairs,\ncosmo scales)",
        "GGL $\\gamma_\\times$ SR-bar\n(20 dof, JK)",
        "SR Cross-Ratios $R_\\times$\n(15 dof, JK)",
        "CS COSEBIs $B_n$\n(12'–83')",
        r"CS Pure E/B $\xi_+^B$",
        r"CS Pure E/B $\xi_-^B$",
        r"CS Harmonic $C_\ell^{BB}$",
    ]
    null_ptes = [
        gx_sum["sum_pair_pte_cosmo_scales"],
        gx_sum["sr_window_bar_gx_20dof"]["pte"],
        data["shear_ratio"]["gx_null_ratios_Rx"]["pte"],
        csb["cosebis_12_83_pte"],
        csb["pure_eb_xip_B_pte"],
        csb["pure_eb_xim_B_pte"],
        csb["harmonic_cl_bb_pte"],
    ]
    yn = np.arange(len(null_names))
    colors = ["#2a9d8f" if p > 0.01 else "#d62828" for p in null_ptes]
    ax.barh(yn, null_ptes, color=colors, alpha=0.85, height=0.6)
    ax.axvline(0.01, color="#d62828", lw=1.4, ls="--")
    for i, p in enumerate(null_ptes):
        ax.text(min(p + 0.02, 0.96), i, f"{p:.3f}", va="center", ha="left", fontsize=8.3, fontweight="bold")
    ax.set_yticks(yn)
    ax.set_yticklabels(null_names, fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.12)
    ax.set_xlabel("Pure-Null PTE", fontsize=9.5)
    ax.set_title("Full-Footprint Pure-Null Scorecard", fontsize=10.0, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle(
        f"Curiosity Delta Burst 32 — Blinded UNIONS Survey-Property & Sky-Split Null Forensics "
        f"(unblinded=False | |ref_mean|={data['ref_zero_center_abs_mean']:.1e} < 1e-12)",
        fontsize=11.0,
        y=1.01,
        color="#333333",
    )
    plt.tight_layout()
    out = FIG_DIR / "delta_b32_blinded_survey_split_null_forensics.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    with open(SUMMARY_JSON) as f:
        data = json.load(f)
    assert_blinding_wall(data)
    p1 = make_figure_1_shear_ratio(data)
    p2 = make_figure_2_survey_splits(data)
    print(f"[Burst32] Saved figures:\n  {p1}\n  {p2}", flush=True)


if __name__ == "__main__":
    main()
