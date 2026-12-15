"""Diagnostic figures for UNIONS 3x2pt + Higher-Order (Peaks & Wavelets) Wave 3 study.

Reads `results/higher_order_3x2pt_summary.json` and writes:
  1. `results/figures/higher_order_pca2_recovery.png`
  2. `results/figures/higher_order_baryon_blueia_separation.png`
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def make_figures(summary_json: Path, out_dir: Path) -> None:
    d = json.loads(summary_json.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Figure 1: Baryonic PCA2 sigma(S_8) Penalty Recovery & Probe Ablation
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), constrained_layout=True)

    # Panel A: sigma(S_8) across probes (LSx & frostz)
    ax = axes[0]
    labels = [
        "2pt\n(HMCode)",
        "2pt\n(PCA2)",
        "2pt + Wavelets\n(PCA2)",
        "2pt + Peaks\n(PCA2)",
        "2pt + Peaks + Wav\n(PCA2 + Balrog18)",
    ]
    x = np.arange(len(labels))
    w = 0.36
    colors = {"lsx": "#2b5c8f", "frostz": "#c45a28"}

    for idx, (sample, nice) in enumerate([("lsx", "LSx 5-bin"), ("frostz", "frostz DeepOpt 5-bin")]):
        pr = d["samples"][sample]["probes"]
        vals = [
            pr["2pt_only"]["models"]["HMCode_Cheb1"]["sigma_S8"],
            pr["2pt_only"]["models"]["PCA2_Cheb1"]["sigma_S8"],
            pr["2pt_wavelets"]["models"]["PCA2_Cheb1"]["sigma_S8"],
            pr["2pt_peaks"]["models"]["PCA2_Cheb1"]["sigma_S8"],
            pr["2pt_peaks_wavelets_balrog18"]["models"]["PCA2_Cheb1"]["sigma_S8"],
        ]
        bars = ax.bar(x + (idx - 0.5) * w, vals, width=w, label=nice, color=colors[sample], alpha=0.9)
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + 0.0005,
                f"{v:.4f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=0,
            )

    ax.axhline(
        0.0130,
        color="#444444",
        ls="--",
        lw=1.3,
        label=r"Planck 2018/PR4 CMB ($\sigma(S_8)=0.0130$)",
    )
    ax.axhline(
        0.0104,
        color="#2ca02c",
        ls=":",
        lw=1.5,
        label=r"DES Y6-like 2D 3×2pt ($\sigma(S_8)=0.0104$)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel(r"Marginalized $\sigma(S_8)$ (with Cheb-1 blue-IA free)", fontsize=10)
    ax.set_title("Recovery of the ~70% Baryonic PCA2 Penalty", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 0.038)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=8.0, loc="upper right")

    # Panel B: Probe ablation (FoM boost over 2pt PCA2+Cheb1)
    ax = axes[1]
    ab_keys = [
        ("2pt_only", "2pt only"),
        ("2pt_S1_only", "2pt + S1"),
        ("2pt_S1x_only", "2pt + S1x"),
        ("2pt_S2_only", "2pt + S2"),
        ("2pt_all_wavelets", "2pt + all Wavelets"),
        ("2pt_high_peaks_nu>=2.5", "2pt + High Peaks (ν≥2.5)"),
        ("2pt_all_peaks", "2pt + all Peaks"),
        ("2pt_all_HO", "2pt + Peaks + Wavelets"),
    ]
    y = np.arange(len(ab_keys))
    h = 0.36
    for idx, (sample, nice) in enumerate([("lsx", "LSx"), ("frostz", "frostz")]):
        ab = d["samples"][sample]["ablation"]
        f0 = ab["2pt_only"]["fom_2d"]
        ratios = [ab[k]["fom_2d"] / f0 for k, _ in ab_keys]
        ax.barh(y + (idx - 0.5) * h, ratios, height=h, label=nice, color=colors[sample], alpha=0.9)
        for yi, r in zip(y, ratios):
            ax.text(r + 0.04, yi + (idx - 0.5) * h, f"{r:.2f}×", va="center", fontsize=7.5)

    ax.axvline(1.0, color="0.4", ls="--", lw=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in ab_keys], fontsize=8.5)
    ax.set_xlabel(r"$(\Omega_m, S_8)$ FoM Boost over 2pt (PCA2 + Cheb-1 IA)", fontsize=10)
    ax.set_title("Higher-Order Probe Ablation", fontsize=11, fontweight="bold")
    ax.set_xlim(0, 2.05)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(frameon=False, fontsize=9, loc="lower right")

    fig.savefig(out_dir / "higher_order_pca2_recovery.png", dpi=180)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Degeneracy Breaking & Simultaneous Baryon + Blue-IA Bias
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), constrained_layout=True)

    # Panel A: Posterior degeneracy |r| in PCA2 + Cheb-1 (LSx)
    ax = axes[0]
    probe_seq = [
        ("2pt_only", "2pt only"),
        ("2pt_wavelets", "2pt + Wav"),
        ("2pt_peaks", "2pt + Peaks"),
        ("2pt_peaks_wavelets_balrog18", "2pt + Peaks + Wav\n(Balrog18)"),
    ]
    xp = np.arange(len(probe_seq))
    for cname, clbl, col, mk in [
        ("r(S8,pca_1)", r"$|r(S_8, \mathrm{PCA}_1)|$", "#1f77b4", "o"),
        ("r(S8,pca_2)", r"$|r(S_8, \mathrm{PCA}_2)|$", "#d62728", "s"),
        ("r(pca_2,ia_c1)", r"$|r(\mathrm{PCA}_2, c_{1,\mathrm{IA}})|$", "#2ca02c", "^"),
    ]:
        vals_lsx = [abs(d["samples"]["lsx"]["probes"][p]["models"]["PCA2_Cheb1"]["corrs"][cname]) for p, _ in probe_seq]
        vals_frz = [abs(d["samples"]["frostz"]["probes"][p]["models"]["PCA2_Cheb1"]["corrs"][cname]) for p, _ in probe_seq]
        ax.plot(xp, vals_lsx, f"-{mk}", color=col, lw=2.0, label=f"{clbl} (LSx)")
        ax.plot(xp, vals_frz, f"--{mk}", color=col, lw=1.4, alpha=0.7, label=f"{clbl} (frostz)")

    ax.set_xticks(xp)
    ax.set_xticklabels([lbl for _, lbl in probe_seq], fontsize=8.5)
    ax.set_ylabel("Posterior Correlation Magnitude $|r|$", fontsize=10)
    ax.set_ylim(0, 0.92)
    ax.set_title("Baryonic Degeneracy Breaking & Orthogonality to Blue-IA", fontsize=10.5, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=7.8, ncol=2)

    # Panel B: Simultaneous FLAMINGO_strong + Blue-IA Zero-Crossing S_8 Bias
    ax = axes[1]
    cases = [
        ("HMCode + NLA-z\n(2pt)", "2pt_only", "HMCode_NLAz"),
        ("HMCode + NLA-z\n(2pt+HO)", "2pt_peaks_wavelets_balrog18", "HMCode_NLAz"),
        ("PCA2 + Cheb-1\n(2pt)", "2pt_only", "PCA2_Cheb1"),
        ("PCA2 + Cheb-1\n(2pt+HO+Bal18)", "2pt_peaks_wavelets_balrog18", "PCA2_Cheb1"),
    ]
    xc = np.arange(len(cases))
    for idx, (sample, nice) in enumerate([("lsx", "LSx"), ("frostz", "frostz")]):
        vals = [
            abs(d["samples"][sample]["probes"][p]["models"][m]["biases"]["FLAMINGO_plus_BlueIA"]["bias_S8_sig"])
            for _, p, m in cases
        ]
        bars = ax.bar(xc + (idx - 0.5) * 0.36, vals, width=0.36, label=nice, color=colors[sample], alpha=0.9)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.06, f"{v:.2f}σ", ha="center", va="bottom", fontsize=8)

    ax.axhline(0.3, color="#d62728", ls="--", lw=1.2, label=r"$0.3\sigma$ science gate")
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for lbl, _, _ in cases], fontsize=8.5)
    ax.set_ylabel(r"$|\Delta S_8| / \sigma(S_8)$ under FLAMINGO $f_{\rm gas}-8\sigma$ + Blue-IA", fontsize=9.5)
    ax.set_title("Simultaneous Strong-Baryon + Blue-IA Bias Budget", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 3.8)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=8.5)

    fig.savefig(out_dir / "higher_order_baryon_blueia_separation.png", dpi=180)
    plt.close(fig)
    print(f"Saved figures to {out_dir}")


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    make_figures(base / "results" / "higher_order_3x2pt_summary.json", base / "results" / "figures")
