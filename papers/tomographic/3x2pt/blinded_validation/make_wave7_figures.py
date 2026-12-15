#!/usr/bin/env python3
"""Generate publication-grade strictly-blinded figures for River 4 Wave 7.

HARD BLINDING WALL:
- Reads ONLY strictly zero-centered (dOm, dS8) chains and summary JSON.
- Verifies blind stamp and zero-centering (< 1e-12 on joint fiducial) before plotting.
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


def _add_cov_ellipse(ax, samples: np.ndarray, color: str, label: str, fill: bool = False, ls: str = "-", lw: float = 2.0, alpha_fill: float = 0.22):
    """Plot 68% and 95% Gaussianized credibility ellipses from (dOm, dS8) samples."""
    mean = np.mean(samples, axis=0)
    cov = np.cov(samples.T)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))

    # 68.3% (dchi2=2.2957) and 95.4% (dchi2=6.1801)
    for idx, (scale, alph) in enumerate([(np.sqrt(6.1801), alpha_fill * 0.55), (np.sqrt(2.2957), alpha_fill)]):
        w, h = 2.0 * scale * np.sqrt(np.maximum(vals, 1e-16))
        if fill:
            ell_f = Ellipse(xy=mean, width=w, height=h, angle=theta, facecolor=color, edgecolor="none", alpha=alph, zorder=3)
            ax.add_patch(ell_f)
        ell_e = Ellipse(
            xy=mean, width=w, height=h, angle=theta,
            facecolor="none", edgecolor=color, linestyle=ls if idx == 1 else ":",
            linewidth=lw if idx == 1 else lw * 0.7,
            label=label if idx == 1 else None, zorder=4,
        )
        ax.add_patch(ell_e)
    ax.plot(mean[0], mean[1], marker="o", color=color, ms=4.5, zorder=5)


def make_figures() -> list[Path]:
    summ = json.loads((DATA_DIR / "wave7_lsx3d_joint_validation.json").read_text())
    require_blind_stamp({
        "BLIND_ID": summ["blind_id"],
        "BLIND_SHA256": summ["blind_sha256"],
        "BLIND_MODE": summ["blind_mode"],
    })

    ch = np.load(CHAIN_DIR / "wave7_lsx3d_joint_chains_zero_centered.npz")
    s_jt = ch["joint_fid_dOm_dS8"]
    s_2d = ch["3x2pt_no_wlsx_dOm_dS8"]
    s_3d = ch["lsx3d_spx3_k020_dOm_dS8"]

    # Hard Blinding Wall check: joint_fid must be strictly zero-centered
    if abs(float(np.mean(s_jt[:, 0]))) > 1e-10 or abs(float(np.mean(s_jt[:, 1]))) > 1e-10:
        raise RuntimeError("HARD BLINDING WALL VIOLATION: joint_fid chain is not zero-centered!")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10.5,
        "legend.fontsize": 8.8,
        "figure.dpi": 160,
    })

    stamp_txt = f"STRICTLY BLINDED · {summ['blind_id']}:{summ['blind_sha256']}"
    fits = summ["fits"]
    tens = summ["compatibility_3d_vs_3x2pt"]["spx3_kmax020_lorentzian"]
    pg = summ["precision_gains"]
    w5 = pg["wave5_mock_forecast_ref"]

    # =========================================================================
    # Figure 1: Zero-Centered (dOm, dS8) Contours + Precision Gain vs Wave 5
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2), gridspec_kw={"width_ratios": [1.22, 1.0]})

    _add_cov_ellipse(ax1, s_2d, color="#0f766e", label=f"UNIONS 3×2pt (no $w_{{\\rm lsx}}$) · $\\chi^2/\\nu={fits['unions_3x2pt_no_wlsx']['rchi2']:.2f}$", fill=True, ls="--", lw=2.0, alpha_fill=0.14)
    _add_cov_ellipse(ax1, s_3d, color="#d95f02", label=f"LSx 3D $P_\\ell(k)$ (spx3, $k\\leq 0.20$) · $\\chi^2/\\nu={fits['lsx3d_spx3_kmax020']['rchi2']:.2f}$", fill=True, ls="-.", lw=2.0, alpha_fill=0.14)
    _add_cov_ellipse(ax1, s_jt, color="#1d3557", label=f"Joint 3D + 3×2pt · $\\chi^2/\\nu={fits['joint_spx3_kmax020']['rchi2']:.2f}$", fill=True, ls="-", lw=2.3, alpha_fill=0.28)

    ax1.axhline(0.0, color="0.55", lw=0.8, ls=":")
    ax1.axvline(0.0, color="0.55", lw=0.8, ls=":")
    all_x = np.concatenate([s_2d[:, 0], s_3d[:, 0], s_jt[:, 0]])
    all_y = np.concatenate([s_2d[:, 1], s_3d[:, 1], s_jt[:, 1]])
    pad_x = max(0.045, 3.2 * float(np.std(all_x)))
    pad_y = max(0.035, 3.2 * float(np.std(all_y)))
    ax1.set_xlim(-pad_x, pad_x)
    ax1.set_ylim(-pad_y, pad_y)
    ax1.set_xlabel(r"$\Delta \Omega_m = \Omega_m - \Omega_m^{\rm joint,blind}$")
    ax1.set_ylabel(r"$\Delta S_8 = S_8 - S_8^{\rm joint,blind}$")
    ax1.set_title("A. Strictly Blinded 3D $P_\\ell(k)$ vs UNIONS 3×2pt Consistency")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax1.grid(True, alpha=0.22)

    box_txt = (
        f"3D vs 3×2pt consistency:\n"
        f"  $\\Delta S_8/\\sigma_{{\\rm diff}} = {tens['dS8_sigma']:+.2f}\\sigma$\n"
        f"  $\\Delta \\Omega_m/\\sigma_{{\\rm diff}} = {tens['dOm_sigma']:+.2f}\\sigma$\n"
        f"  2D $\\chi^2 = {tens['chi2_2d']:.2f}$ (PTE = {tens['pte_2d']:.3f}, {tens['n_sigma_2d']:.2f}$\\sigma$)\n"
        f"Joint $r_{{\\rm hat,max}} = {fits['joint_spx3_kmax020']['rhat_max']:.4f}$"
    )
    ax1.text(
        0.97, 0.04, box_txt, transform=ax1.transAxes, ha="right", va="bottom",
        fontsize=8.5, bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#94a3b8", alpha=0.95),
    )

    # Right panel: Real Blinded Precision Gain vs Wave 5 Mock Forecast
    metrics = [
        r"$\sigma(S_8)$ Gain" + "\n" + r"($\sigma_{\rm 3x2pt}/\sigma_{\rm joint}$)",
        r"$\sigma(\Omega_m)$ Gain" + "\n" + r"($\sigma_{\rm 3x2pt}/\sigma_{\rm joint}$)",
        r"FoM$(S_8,\Omega_m)$" + "\n" + r"Ratio ($\times$)",
    ]
    real_vals = [pg["gain_sigma_S8_vs_3x2pt"], pg["gain_sigma_Om_vs_3x2pt"], pg["fom_ratio_vs_3x2pt"]]
    mock_vals = [w5["gain_sigma_S8"], w5["gain_sigma_Om"], w5["fom_ratio_vs_3x2pt"]]

    x = np.arange(len(metrics))
    w = 0.34
    b1 = ax2.bar(x - w / 2, real_vals, width=w, color="#1d3557", label="Real Blinded Data (Wave 7)")
    b2 = ax2.bar(x + w / 2, mock_vals, width=w, color="#64a6bd", edgecolor="#1d3557", hatch="//", label="Wave 5 Mock Forecast (LSx 3D)")
    ax2.axhline(1.0, color="0.45", ls="--", lw=1.0)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.05, f"{h:.2f}×", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics)
    ax2.set_ylim(0.0, max(max(real_vals), max(mock_vals)) * 1.46)
    ax2.set_ylabel("Precision Gain over Angular 3×2pt Alone")
    ax2.set_title("B. Real Blinded Precision Gain vs Wave 5 Mock Forecast")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax2.grid(True, axis="y", alpha=0.25)

    p_txt = (
        f"Real blinded widths:\n"
        f"3×2pt: $\\sigma(S_8)={fits['unions_3x2pt_no_wlsx']['sigma_S8']:.4f}$, $\\sigma(\\Omega_m)={fits['unions_3x2pt_no_wlsx']['sigma_Om']:.4f}$\n"
        f"Joint: $\\sigma(S_8)={fits['joint_spx3_kmax020']['sigma_S8']:.4f}$, $\\sigma(\\Omega_m)={fits['joint_spx3_kmax020']['sigma_Om']:.4f}$"
    )
    ax2.text(
        0.98, 0.97, p_txt, transform=ax2.transAxes, ha="right", va="top",
        fontsize=7.6, bbox=dict(boxstyle="round,pad=0.30", facecolor="#f8fafc", edgecolor="#94a3b8", alpha=0.95),
    )

    fig.suptitle(f"River 4 Wave 7 · Strictly Blinded Joint LSx 3D $P_\\ell(k)$ + UNIONS 3×2pt Validation  [{stamp_txt}]", fontsize=10.0, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    f1 = FIG_DIR / "r4_w7_blinded_3d_3x2pt_contours.png"
    fig.savefig(f1, dpi=180)
    plt.close(fig)

    # =========================================================================
    # Figure 2: Sensitivity Scorecard (k_max, Depth-Tier Splitting, Kernel, z-LOO)
    # =========================================================================
    rows = [
        ("joint_spx3_kmax020", "Joint Fiducial (spx3, k≤0.20, Lor, r2)", "#1d3557"),
        ("unions_3x2pt_no_wlsx", "UNIONS 3×2pt alone (no w_lsx)", "#0f766e"),
        ("unions_14tr_2d_ref", "UNIONS 14-tr 2D (with w_lsx)", "#2a9d8f"),
        ("lsx3d_spx3_kmax020", "LSx 3D alone (spx3, k≤0.20, Lor)", "#d95f02"),
        ("lsx3d_spx3_kmax015", "LSx 3D alone (spx3, k≤0.15, Lor)", "#e76f51"),
        ("lsx3d_unstrat_kmax020", "LSx 3D alone (unstratified, k≤0.20)", "#f4a261"),
        ("joint_spx3_kmax015", "Joint k_max = 0.15 h/Mpc", "#457b9d"),
        ("joint_unstrat_kmax020", "Joint unstratified (full-footprint)", "#457b9d"),
        ("joint_spx3_wcv_kmax020", "Joint 5-fold CV weights (w_cv)", "#457b9d"),
        ("joint_spx3_gauss_kmax020", "Joint Gaussian photo-z kernel", "#9b2226"),
        ("joint_z1_only", "Joint z1_mid only (0.15–0.35)", "#6c757d"),
        ("joint_z2_only", "Joint z2_high only (0.35–0.55)", "#6c757d"),
    ]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12.6, 6.2), sharey=True)
    y_pos = np.arange(len(rows))[::-1]
    sig_s8_fid = fits["joint_spx3_kmax020"]["sigma_S8"]
    sig_om_fid = fits["joint_spx3_kmax020"]["sigma_Om"]

    for ax, key_d, key_s, sig_fid, xlab in [
        (axL, "dS8", "sigma_S8", sig_s8_fid, r"$\Delta S_8 = S_8 - S_8^{\rm joint,blind}$"),
        (axR, "dOm", "sigma_Om", sig_om_fid, r"$\Delta \Omega_m = \Omega_m - \Omega_m^{\rm joint,blind}$"),
    ]:
        ax.axvspan(-sig_fid, sig_fid, color="#1d3557", alpha=0.10, label=r"Joint fiducial $\pm 1\sigma$")
        ax.axvline(0.0, color="#1d3557", lw=1.1, ls="--")
        for y, (k_fit, _, col) in zip(y_pos, rows):
            f = fits[k_fit]
            val = float(f[key_d])
            err = float(f[key_s])
            ax.errorbar(val, y, xerr=err, fmt="o", color=col, capsize=3.5, lw=1.8, ms=5.5)
        ax.set_xlabel(xlab)
        ax.grid(True, axis="x", alpha=0.25)

    axL.set_yticks(y_pos)
    axL.set_yticklabels([r[1] for r in rows], fontsize=9.2)
    axL.set_title("A. Blinded $\\Delta S_8$ Sensitivity")
    axR.set_title("B. Blinded $\\Delta \\Omega_m$ Sensitivity & Goodness-of-Fit")
    axL.legend(loc="lower left", fontsize=8.5)

    # Annotate rchi2 and rhat on right side of axR
    xlim_r = axR.get_xlim()
    span_r = xlim_r[1] - xlim_r[0]
    axR.set_xlim(xlim_r[0], xlim_r[1] + 0.68 * span_r)
    x_ann = xlim_r[1] + 0.03 * span_r
    for y, (k_fit, _, _) in zip(y_pos, rows):
        f = fits[k_fit]
        axR.text(x_ann, y, f"$\\chi^2/\\nu$={f['rchi2']:.2f}, $p$={f['pte']:.2f}, $\\hat{{R}}$={f['rhat_max']:.3f}", va="center", ha="left", fontsize=8.0, color="0.25")

    fig.suptitle(f"River 4 Wave 7 · Sensitivity to $k_{{\\max}}$, Depth-Tier Splitting, Kernel & Redshift Slice  [{stamp_txt}]", fontsize=10.0, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    f2 = FIG_DIR / "r4_w7_sensitivity_kmax_depth_tiers.png"
    fig.savefig(f2, dpi=180)
    plt.close(fig)

    print(f"Wrote figures:\n  {f1}\n  {f2}")
    return [f1, f2]


if __name__ == "__main__":
    make_figures()
