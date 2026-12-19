#!/usr/bin/env python3
"""River 4 Wave 14: Publication-Grade Figures (2 figures).

1. /project/6001537/cmurray/holiday_watershed/figures/r4_w14_photzp_boundary_desi_nz_and_wsys.png
   L2-L3 Multi-Survey g/r/i Zero-Point / Footprint-Boundary & North-vs-South DESI n_L(z)
   Forensics + Spatial-CV Phot-ZP w_sys Closure & Mock Null.
2. /project/6001537/cmurray/holiday_watershed/figures/r4_w14_joint_3d_3x2pt_xlens_gate_closure.png
   Blinded Joint LSx 3D + UNIONS 3x2pt Pre-Unblinding X_lens-Gate Scorecard, Zero-Centered
   Contours, Probe Compatibility, and X_lens Tightening via LSx 3D.

HARD BLINDING WALL: Strictly zero-centered (Delta Omega_m, Delta S_8) only.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np

R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
DATA_DIR = R4_DIR / "data"
CHAIN_DIR = R4_DIR / "chains"
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _plot_cov_ellipse(ax, samples: np.ndarray, *, color: str, label: str, ls: str = "-", lw: float = 2.0, alpha_fill: float = 0.14):
    mu = np.mean(samples, axis=0)
    cov = np.cov(samples.T)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    for nsig, scale, af in [(1, np.sqrt(2.2957), alpha_fill), (2, np.sqrt(5.9915), alpha_fill * 0.4)]:
        w, h = 2.0 * scale * np.sqrt(np.maximum(vals, 1e-18))
        ell = Ellipse(xy=mu, width=w, height=h, angle=angle, facecolor=color, edgecolor=color,
                      lw=lw if nsig == 1 else lw * 0.8, ls=ls, alpha=af)
        ax.add_patch(ell)
        ell_edge = Ellipse(xy=mu, width=w, height=h, angle=angle, facecolor="none", edgecolor=color,
                           lw=lw if nsig == 1 else lw * 0.7, ls=ls, label=label if nsig == 1 else None)
        ax.add_patch(ell_edge)
    ax.plot(mu[0], mu[1], "o", color=color, ms=4.5)


def make_figure_1() -> Path:
    d = json.loads((DATA_DIR / "wave14_photzp_wsys_forensics.json").read_text())
    ws = d["wsys_retraining"]
    desi = d["desi_specz_north_south_nz"]
    mock = d["mock_oversubtraction_audit"]
    verd = d["verdict"]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.8), dpi=200)
    fig.suptitle(
        "River 4 Wave 14: Multi-Survey g/r/i Phot-ZP / Footprint-Boundary & North-vs-South DESI n(z) Forensics + Phot-ZP w_sys Closure",
        fontsize=12.5, fontweight="bold", y=0.985,
    )

    bins = ["L1", "L2", "L3", "L4"]
    x = np.arange(len(bins))

    # Panel A: Large-scale (nside=64) variance decomposition of post-base-w_sys delta_g
    ax = axes[0, 0]
    w_bar = 0.25
    r_bnd = [ws[b]["nside64_variance_decomp"]["r2_solo"]["discrete_survey_boundaries"] * 100 for b in bins]
    r_zp = [ws[b]["nside64_variance_decomp"]["r2_solo"]["continuous_photzp_locus"] * 100 for b in bins]
    r_dec = [ws[b]["nside64_variance_decomp"]["r2_solo"]["dec_galb_selection"] * 100 for b in bins]
    r_all = [ws[b]["nside64_variance_decomp"]["r2_all"] * 100 for b in bins]

    ax.bar(x - w_bar, r_bnd, w_bar, label="Discrete Survey Boundaries", color="#2b6cb0")
    ax.bar(x, r_zp, w_bar, label="Stellar-Locus / LS Phot-ZP", color="#dd6b20")
    ax.bar(x + w_bar, r_dec, w_bar, label="Dec / Gal-b / Dust Selection", color="#38a169")
    ax.plot(x, r_all, "ko-", ms=5, lw=1.5, label="Combined R² (all 3)")
    ax.set_xticks(x)
    ax.set_xticklabels(bins, fontsize=10.5)
    ax.set_ylabel("Large-Scale (NSIDE=64) δ_g Variance Explained R² (%)", fontsize=10)
    ax.set_title("A. Post-Base-w_sys δ_g Variance Decomposition", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.5, loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Direct DESI DR1 Spec-z North vs South n_L(z) in L2 and L3
    ax = axes[0, 1]
    z_edges = np.linspace(0.0, 1.5, 151)
    z_mids = 0.5 * (z_edges[:-1] + z_edges[1:])
    for b, col_n, col_s in [("L2", "#2b6cb0", "#63b3ed"), ("L3", "#c53030", "#fc8181")]:
        hn = np.asarray(desi[b]["hist_north"])
        hs = np.asarray(desi[b]["hist_south"])
        ax.plot(z_mids, hn, color=col_n, lw=2.0, ls="-",
                label=f"{b} North (W_N/W_S={desi[b]['w_eff_ratio_n_over_s']:.3f}, pred Δw={desi[b]['pred_ns_w_split_from_nz']:+.1%})")
        ax.plot(z_mids, hs, color=col_s, lw=1.8, ls="--", label=f"{b} South")
    ax.set_xlim(0.15, 0.95)
    ax.set_xlabel("DESI DR1 Spectroscopic Redshift z", fontsize=10)
    ax.set_ylabel("Normalized n_L(z)", fontsize=10)
    ax.set_title("B. Direct DESI DR1 Spec-z North vs South n_L(z) (L2 & L3)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.3, loc="upper right", frameon=True)
    ax.grid(alpha=0.3)

    # Panel C: North-vs-South w(theta) split [20'-100'] before vs after phot-ZP w_sys
    ax = axes[1, 0]
    ns_base = [ws[b]["variants"]["base_26"]["ns_split_20_100"] * 100 for b in bins]
    ns_loc = [ws[b]["variants"]["photzp_locus_35"]["ns_split_20_100"] * 100 for b in bins]
    ns_desi = [desi[b]["pred_ns_w_split_from_nz"] * 100 for b in bins]

    ax.bar(x - 0.17, ns_base, 0.34, label="Base 26-SP w_sys", color="#718096")
    ax.bar(x + 0.17, ns_loc, 0.34, label="Phot-ZP Locus (35 maps)", color="#dd6b20")
    ax.plot(x, ns_desi, "D--", color="#2f855a", ms=6, lw=1.6, label="DESI N-S n(z) prediction")
    ax.axhline(0.0, color="k", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(bins, fontsize=10.5)
    ax.set_ylabel("North − South w(θ) Split [20'–100'] (%)", fontsize=10)
    ax.set_title("C. North-vs-South w(θ) Split: Before vs After Phot-ZP w_sys", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.3, loc="lower left", frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # Annotate 8-mock lognormal over-subtraction null
    m_l2 = mock["L2"]["photzp_locus_35"]["max_abs_frac_bias_corrected"] * 100
    m_l3 = mock["L3"]["photzp_locus_35"]["max_abs_frac_bias_corrected"] * 100
    n_mk = mock["L2"]["photzp_locus_35"]["n_mocks"]
    ax.text(
        0.98, 0.96,
        f"{n_mk}-Mock Lognormal Null (photzp_35):\nmax |ΔC_ℓ/C_ℓ| = {m_l2:.1f}% (L2), {m_l3:.1f}% (L3)",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#edf2f7", edgecolor="#a0aec0"),
    )

    # Panel D: Implied X_lens(L1-L5) before vs after phot-ZP w_sys
    ax = axes[1, 1]
    bins5 = ["L1", "L2", "L3", "L4", "L5"]
    x5 = np.arange(5)
    xl_pre = [ws[b]["xlens_w12"] for b in bins5]
    xl_err = [ws[b]["xlens_w12_err"] for b in bins5]
    xl_loc = [ws[b]["xlens_recovery_photzp_locus_35"]["xlens_pred_after"] for b in bins] + [ws["L5"]["xlens_w12"]]
    xl_full = [ws[b]["xlens_recovery_photzp_full_40"]["xlens_pred_after"] for b in bins] + [ws["L5"]["xlens_w12"]]

    ax.axhspan(0.95, 1.05, color="#c6f6d5", alpha=0.35)
    ax.axhline(1.0, color="#2f855a", ls="--", lw=1.3, label="X_lens = 1 (fiducial)")
    ax.errorbar(x5 - 0.14, xl_pre, yerr=xl_err, fmt="o", color="#4a5568", capsize=4, ms=6.5, label="Base 26-SP w_sys (W12/W13)")
    ax.errorbar(x5, xl_loc, yerr=xl_err, fmt="s", color="#dd6b20", capsize=4, ms=6.5, label="Phot-ZP Locus (35 maps)")
    ax.errorbar(x5 + 0.14, xl_full, yerr=xl_err, fmt="^", color="#805ad5", capsize=4, ms=6.5, label="Phot-ZP Full (40 maps)")
    ax.set_xticks(x5)
    ax.set_xticklabels(bins5, fontsize=10.5)
    ax.set_ylim(0.55, 1.42)
    ax.set_ylabel("X_lens (γ_t / w(θ) amplitude ratio)", fontsize=10)
    ax.set_title("D. Implied X_lens(L1–L5) Recovery After Phot-ZP w_sys", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.3, loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.3)

    v_txt = (
        f"Verdict: {verd['recommendation']}\n"
        f"L2: {verd['L2_xlens_before']:.3f} → {verd['L2_xlens_after_loc35']:.3f} ({verd['L2_sigma_from_1_after']:.2f}σ)\n"
        f"L3: {verd['L3_xlens_before']:.3f} → {verd['L3_xlens_after_loc35']:.3f} ({verd['L3_sigma_from_1_after']:.2f}σ)"
    )
    ax.text(
        0.98, 0.04, v_txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff5f5" if not verd["restores_xlens_within_1p5sigma"] else "#f0fff4",
                  edgecolor="#e53e3e" if not verd["restores_xlens_within_1p5sigma"] else "#38a169"),
    )

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_p = FIG_DIR / "r4_w14_photzp_boundary_desi_nz_and_wsys.png"
    fig.savefig(out_p, dpi=200)
    plt.close(fig)
    return out_p


def make_figure_2() -> Path:
    d = json.loads((DATA_DIR / "wave14_joint_xlens_gate.json").read_text())
    nz = np.load(CHAIN_DIR / "wave14_joint_xlens_gate_chains_zero_centered.npz")
    gt = d["gate_decision_table"]
    ch = d["chains"]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.8), dpi=200)
    fig.suptitle(
        f"River 4 Wave 14: Blinded Joint LSx 3D + UNIONS 3×2pt Pre-Unblinding X_lens-Gate Closure (Stamp: {d['blind_sha256']})",
        fontsize=12.5, fontweight="bold", y=0.985,
    )

    opt_order = [k for k in ("opt0", "optB1", "optB2", "optC", "optD") if k in gt]
    opt_labels = {
        "opt0": "Opt 0: Baseline (X=1)",
        "optB1": "Opt B1: Global X_lens",
        "optB2": "Opt B2: X_lens(L2,L3)",
        "optC": "Opt C: L1+L4+L5 (X=1)",
        "optD": "Opt D: Phot-ZP w_sys (X=1)",
    }
    opt_colors = {
        "opt0": "#4a5568",
        "optB1": "#2b6cb0",
        "optB2": "#dd6b20",
        "optC": "#38a169",
        "optD": "#805ad5",
    }

    # Panel A: Strictly Zero-Centered Blinded Contours (Delta Omega_m, Delta S_8)
    ax = axes[0, 0]
    _plot_cov_ellipse(ax, nz["lsx_3d_only"], color="#a0aec0", label="LSx 3D only (k≤0.20)", ls=":", lw=1.6, alpha_fill=0.06)
    _plot_cov_ellipse(ax, nz["cs_prod"], color="#e53e3e", label="UNIONS Cosmic Shear", ls="--", lw=1.6, alpha_fill=0.06)
    for ok in opt_order:
        _plot_cov_ellipse(ax, nz[f"joint_{ok}"], color=opt_colors[ok], label=f"Joint {opt_labels[ok]}", lw=2.0, alpha_fill=0.12)
    ax.axhline(0.0, color="k", lw=0.7, alpha=0.4)
    ax.axvline(0.0, color="k", lw=0.7, alpha=0.4)
    ax.set_xlabel("ΔΩ_m (strictly zero-centered vs Joint Opt 0)", fontsize=10)
    ax.set_ylabel("ΔS_8 (strictly zero-centered vs Joint Opt 0)", fontsize=10)
    ax.set_title("A. Blinded Joint 3D + 3×2pt Posteriors (|ref_mean| < 1e-12)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper right", frameon=True)
    ax.grid(alpha=0.25)

    # Panel B: Joint FoM vs Probe Compatibility (CS vs 2x2pt and 3D vs 3x2pt)
    ax = axes[0, 1]
    x = np.arange(len(opt_order))
    foms = [gt[k]["joint_fom"] for k in opt_order]
    dfoms = [gt[k]["joint_delta_fom_pct"] for k in opt_order]
    t_cs = [gt[k]["tension_cs_vs_2x2pt"]["sigma_2d"] for k in opt_order]
    t_3d = [gt[k]["tension_3d_vs_3x2pt"]["sigma_2d"] for k in opt_order]

    ax2 = ax.twinx()
    bars = ax.bar(x, foms, width=0.48, color=[opt_colors[k] for k in opt_order], alpha=0.75, label="Joint (S_8, Ω_m) FoM")
    for xi, f, df in zip(x, foms, dfoms):
        ax.text(xi, f + 120, f"{f:.0f}\n({df:+.1f}%)", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax2.plot(x, t_cs, "o-", color="#e53e3e", lw=2.0, ms=6.5, label="CS vs 2×2pt (2D σ)")
    ax2.plot(x, t_3d, "s--", color="#1a202c", lw=1.8, ms=6.0, label="3D vs 3×2pt (2D σ)")
    ax2.axhline(2.0, color="#e53e3e", ls=":", lw=1.1, alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([k.upper() for k in opt_order], fontsize=10)
    ax.set_ylabel("Joint (S_8, Ω_m) FoM", fontsize=10)
    ax2.set_ylabel("Probe Tension (2D σ)", fontsize=10, color="#c53030")
    ax.set_ylim(0, max(foms) * 1.25)
    ax2.set_ylim(0, max(max(t_cs), max(t_3d), 3.5) * 1.2)
    ax.set_title("B. Joint FoM Cost vs Probe Compatibility Gate", fontsize=11, fontweight="bold")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8.0, loc="lower left", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: X_lens posterior tightening: 3x2pt-only vs Joint 3D + 3x2pt
    ax = axes[1, 0]
    xl_entries = []
    if "optB1" in gt and "X_lens" in gt["optB1"]["xlens_3x2pt_vs_joint"]:
        xl_entries.append(("Global X_lens\n(Opt B1)", gt["optB1"]["xlens_3x2pt_vs_joint"]["X_lens"]))
    if "optB2" in gt:
        for lbl, key in [("X_lens(L2)\n(Opt B2)", "X_lens_fr_1"), ("X_lens(L3)\n(Opt B2)", "X_lens_fr_2")]:
            if key in gt["optB2"]["xlens_3x2pt_vs_joint"]:
                xl_entries.append((lbl, gt["optB2"]["xlens_3x2pt_vs_joint"][key]))

    y_pos = np.arange(len(xl_entries))
    for i, (lbl, info) in enumerate(xl_entries):
        ax.errorbar(info["three2pt_mean"], i + 0.12, xerr=info["three2pt_std"], fmt="o", color="#718096",
                    capsize=4, ms=7, lw=2.0, label="UNIONS 3×2pt only" if i == 0 else None)
        ax.errorbar(info["joint_mean"], i - 0.12, xerr=info["joint_std"], fmt="s", color="#2b6cb0",
                    capsize=4, ms=7, lw=2.0, label="Joint LSx 3D + 3×2pt" if i == 0 else None)
        ax.text(
            max(info["three2pt_mean"] + info["three2pt_std"], info["joint_mean"] + info["joint_std"]) + 0.015,
            i,
            f"σ: {info['three2pt_std']:.3f} → {info['joint_std']:.3f}\n({info['sigma_tightening_pct']:+.1f}%)",
            va="center", fontsize=8.5,
        )
    ax.axvline(1.0, color="#2f855a", ls="--", lw=1.3, label="X_lens = 1")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([e[0] for e in xl_entries], fontsize=9.5)
    ax.set_xlim(0.62, 1.18)
    ax.set_xlabel("X_lens Posterior (mean ± 1σ)", fontsize=10)
    ax.set_title("C. Does LSx 3D Tighten X_lens via Ω_m?", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.3, loc="lower left", frameon=True)
    ax.grid(axis="x", alpha=0.3)

    # Panel D: Blinded Delta S_8 and Delta Omega_m stability across Joint options
    ax = axes[1, 1]
    ds8 = [gt[k]["joint_delta_s8_vs_opt0"] for k in opt_order]
    ss8 = [gt[k]["joint_sigma_s8"] for k in opt_order]
    dom = [gt[k]["joint_delta_om_vs_opt0"] for k in opt_order]
    som = [gt[k]["joint_sigma_om"] for k in opt_order]

    ax.errorbar(x - 0.12, ds8, yerr=ss8, fmt="o", color="#2b6cb0", capsize=4, ms=6.5, lw=1.8, label="ΔS_8 ± σ(S_8)")
    ax.errorbar(x + 0.12, dom, yerr=som, fmt="s", color="#dd6b20", capsize=4, ms=6.5, lw=1.8, label="ΔΩ_m ± σ(Ω_m)")
    ax.axhline(0.0, color="k", lw=0.9, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels([k.upper() for k in opt_order], fontsize=10)
    ax.set_ylabel("Shift Relative to Joint Opt 0 (Blinded)", fontsize=10)
    ax.set_title("D. Blinded Joint Cosmology Stability & Precision", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.5, loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.3)

    max_rh_j = max(max(m["rhat_cosmo"]) for k, m in ch.items() if k.startswith("joint_"))
    max_nl = max(m["nl_check_max_dchi2"] for m in ch.values())
    ax.text(
        0.98, 0.04,
        f"Exact-NL JAX HMC Audit:\nmax Joint rhat_cosmo = {max_rh_j:.4f} (< 1.01)\nmax |Δχ²|_NL = {max_nl:.1e} (< 1e-11)\nref_mean = {d['ref_zero_center_abs_mean']:.1e}",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f0fff4", edgecolor="#38a169"),
    )

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_p = FIG_DIR / "r4_w14_joint_3d_3x2pt_xlens_gate_closure.png"
    fig.savefig(out_p, dpi=200)
    plt.close(fig)
    return out_p


def main() -> None:
    p1 = make_figure_1()
    print(f"Wrote {p1}")
    p2 = make_figure_2()
    print(f"Wrote {p2}")


if __name__ == "__main__":
    main()
