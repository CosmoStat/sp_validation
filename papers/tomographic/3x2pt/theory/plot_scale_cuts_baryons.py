"""Publication-ready diagnostic plots for UNIONS 3x2pt scale cuts & baryonic bias budget.

Reads `scale_cuts_baryons_results.json` produced by `scale_cuts_baryons.py` and writes:
  1. fig1_baryons_and_1loop_physics.png
  2. fig2_bias_vs_rmin_lsx_vs_frostz.png
  3. fig3_shear_thetacut_and_pareto.png
  4. fig4_bias_budget_heatmap.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.labelsize": 11.5,
        "axes.titlesize": 12.0,
        "legend.fontsize": 9.0,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "figure.dpi": 160,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def make_fig1(res: dict, out_dir: Path) -> None:
    c = res["lsx"]["curves_z03"]
    k_h = np.array(c["k_h"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    styles = [
        (
            "HMCode_7.8_BAHAMAS",
            "HMCode2020 ($\\log_{10} T_{\\rm AGN}=7.8$, BAHAMAS)",
            "#1f77b4",
            "-",
        ),
        (
            "HMCode_8.0_BAHAMAS_hi",
            "HMCode2020 ($\\log_{10} T_{\\rm AGN}=8.0$, BAHAMAS-hi)",
            "#0b3d91",
            "--",
        ),
        ("FLAMINGO_fid", "FLAMINGO fiducial (L1_m9)", "#2ca02c", "-"),
        (
            "FLAMINGO_strong",
            "FLAMINGO strong ($f_{\\rm gas}-8\\sigma$)",
            "#d62728",
            "-.",
        ),
        ("BCM_fid", "BCM fiducial ($\\log_{10} M_c = 14.08$)", "#9467bd", ":"),
        ("BCM_strong", "BCM strong ($\\log_{10} M_c = 14.50$)", "#8c564b", ":"),
    ]
    for key, label, col, ls in styles:
        ax1.semilogx(k_h, c["baryon_S"][key], label=label, color=col, ls=ls, lw=2.0)

    ax1.axhline(1.0, color="0.5", lw=0.9, ls="--")
    for rmin, col in [(12, "0.65"), (8, "0.45"), (6, "#e67e22"), (4, "#c0392b")]:
        keff = np.pi / (2.0 * rmin)
        ax1.axvline(keff, color=col, lw=1.0, ls=":", alpha=0.85)
        ax1.text(
            keff * 1.04,
            0.935,
            f"$R={rmin}$",
            fontsize=8.0,
            color=col,
            rotation=90,
            va="top",
        )
    ax1.set_xlim(0.05, 8.0)
    ax1.set_ylim(0.70, 1.04)
    ax1.set_xlabel("$k\\ [h\\,{\\rm Mpc}^{-1}]$")
    ax1.set_ylabel("$P_{\\rm hydro}(k) / P_{\\rm DMO}(k)$ at $z=0.3$")
    ax1.set_title("Baryonic Feedback Truth Suite")
    ax1.legend(loc="lower left", frameon=False, fontsize=8.2)
    ax1.grid(alpha=0.25)

    # Panel 2: 1-loop nonlinear galaxy bias shift
    ax2.semilogx(
        k_h,
        c["pgg_ratio_1loop"],
        color="#1f77b4",
        lw=2.2,
        label="$P_{gg}^{\\rm 1-loop} / (b_1^2 P_{\\rm NL})$",
    )
    ax2.semilogx(
        k_h,
        c["pgm_ratio_1loop"],
        color="#d62728",
        lw=2.2,
        ls="--",
        label="$P_{g\\delta}^{\\rm 1-loop} / (b_1 P_{\\rm NL})$",
    )
    ax2.axhline(1.0, color="0.5", lw=0.9, ls="--")
    ax2.axhspan(0.98, 1.02, color="0.85", alpha=0.45, label="$\\pm 2\\%$ band")
    for rmin, col in [(12, "0.65"), (8, "0.45"), (6, "#e67e22"), (4, "#c0392b")]:
        keff = np.pi / (2.0 * rmin)
        ax2.axvline(keff, color=col, lw=1.1, ls=":", alpha=0.85)
        ax2.text(
            keff * 1.04,
            0.62,
            f"$R={rmin}$ Mpc/$h$",
            fontsize=8.0,
            color=col,
            rotation=90,
        )
    ax2.set_xlim(0.03, 0.60)
    ax2.set_ylim(0.60, 1.08)
    ax2.set_xlabel("$k\\ [h\\,{\\rm Mpc}^{-1}]$")
    ax2.set_ylabel("Ratio to linear-bias hybrid model ($z=0.3$, $b_1=1.4$)")
    ax2.set_title("1-Loop EFTofLSS Nonlinear Galaxy Bias")
    ax2.legend(loc="upper left", frameon=False, fontsize=8.6)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "fig1_baryons_and_1loop_physics.png")
    plt.close(fig)


def make_fig2(res: dict, out_dir: Path) -> None:
    rlabels = ["R4_4", "R6_6", "R8_8", "R12_12"]
    rvals = [4.0, 6.0, 8.0, 12.0]

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.2), sharex=True)
    model_styles = [
        ("DMO_lin", "DMO + linear bias", "#7f7f7f", "o", ":"),
        ("HMCode_lin", "HMCode ($T_{\\rm AGN}$) + linear bias", "#ff7f0e", "s", "--"),
        (
            "HMCode_EFT_coev",
            "HMCode ($T_{\\rm AGN}$) + 1-loop EFT (coev)",
            "#1f77b4",
            "D",
            "-",
        ),
        ("PCA1_EFT_coev", "Baryon PCA (1 mode) + 1-loop EFT", "#2ca02c", "^", "-."),
        ("PCA2_EFT_coev", "Baryon PCA (2 modes) + 1-loop EFT", "#9467bd", "v", "-"),
    ]

    for row_idx, (sample, stitle) in enumerate(
        [
            ("lsx", "LSx v0.92 Lenses ($0.05<z<0.55$)"),
            ("frostz", "frostz DeepOpt Lenses ($0.20<z<0.85$)"),
        ]
    ):
        sw = res[sample]["rmin_sweep"]
        for col_idx, (tname, ttitle) in enumerate(
            [
                (
                    "HMCode_8.0+1loop",
                    "Truth: BAHAMAS-hi ($\\log T_{\\rm AGN}=8.0$) + 1-loop EFT",
                ),
                (
                    "FLAMINGO_strong+1loop",
                    "Truth: FLAMINGO strong ($f_{\\rm gas}-8\\sigma$) + 1-loop EFT",
                ),
            ]
        ):
            ax = axes[row_idx, col_idx]
            for mkey, mlabel, col, mk, ls in model_styles:
                y = [
                    abs(sw[rl]["models"][mkey][tname]["bias_S8_sig"]) for rl in rlabels
                ]
                ax.plot(
                    rvals, y, marker=mk, color=col, ls=ls, lw=2.0, ms=6.5, label=mlabel
                )
            ax.axhline(
                0.3,
                color="#d62728",
                lw=1.4,
                ls="--",
                label="DES/KiDS $0.3\\sigma$ threshold",
            )
            ax.axhspan(0.0, 0.3, color="#2ecc71", alpha=0.10)
            ax.set_yscale("log")
            ax.set_ylim(0.003, 15.0)
            ax.set_xticks(rvals)
            ax.set_xticklabels([f"{int(r)}" for r in rvals])
            ax.grid(alpha=0.25, which="both")
            if row_idx == 0:
                ax.set_title(ttitle, fontsize=11.0)
            if row_idx == 1:
                ax.set_xlabel(
                    "$R_{\\min}\\ [{\\rm Mpc}/h]$ (both $w(\\theta)$ and $\\gamma_t$)"
                )
            if col_idx == 0:
                ax.set_ylabel(f"{stitle}\n$|\\Delta S_8| / \\sigma_{{S_8}}$")
            if row_idx == 0 and col_idx == 0:
                ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=8.0)

    fig.suptitle(
        "UNIONS 3$\\times$2pt $S_8$ Parameter Bias vs Minimum Lens/GGL Scale $R_{\\min}$ ($\\theta_{\\min}^+=2.5',\\ \\theta_{\\min}^-=25'$)",
        y=1.01,
        fontsize=12.5,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_bias_vs_rmin_lsx_vs_frostz.png")
    plt.close(fig)


def make_fig3(res: dict, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    # Left: cosmic-shear theta_min sweep on LSx at R_min = 6 Mpc/h
    slabels = ["S_2p5_25", "S_4_40", "S_6_60", "S_8_80", "S_12_83"]
    xvals = [2.5, 4.0, 6.0, 8.0, 12.0]
    sw_s = res["lsx"]["shear_sweep"]
    plot_items = [
        (
            "DMO_lin",
            "HMCode_8.0+1loop",
            "DMO+lin (BAHAMAS 8.0 + 1L)",
            "#7f7f7f",
            "o",
            ":",
        ),
        (
            "HMCode_EFT_coev",
            "HMCode_8.0+1loop",
            "HMCode+EFT (BAHAMAS 8.0 + 1L)",
            "#1f77b4",
            "D",
            "-",
        ),
        (
            "HMCode_EFT_coev",
            "FLAMINGO_strong+1loop",
            "HMCode+EFT (FLAMINGO-str + 1L)",
            "#d62728",
            "s",
            "--",
        ),
        (
            "HMCode_EFT_coev",
            "BCM_fid+1loop",
            "HMCode+EFT (BCM-fid + 1L)",
            "#ff7f0e",
            "^",
            "-.",
        ),
        (
            "PCA2_EFT_coev",
            "FLAMINGO_strong+1loop",
            "PCA(2)+EFT (FLAMINGO-str + 1L)",
            "#9467bd",
            "v",
            "-",
        ),
    ]
    for mkey, tkey, lbl, col, mk, ls in plot_items:
        y = [abs(sw_s[sl]["models"][mkey][tkey]["bias_S8_sig"]) for sl in slabels]
        ax1.plot(xvals, y, marker=mk, color=col, ls=ls, lw=2.0, ms=6.0, label=lbl)
    ax1.axhline(0.3, color="#d62728", lw=1.3, ls="--")
    ax1.axhspan(0.0, 0.3, color="#2ecc71", alpha=0.10)
    ax1.set_yscale("log")
    ax1.set_ylim(0.003, 12.0)
    ax1.set_xticks(xvals)
    ax1.set_xticklabels(["2.5'/25'", "4'/40'", "6'/60'", "8'/80'", "12'/83'"])
    ax1.set_xlabel(
        "Cosmic-shear cut $\\theta_{\\min}^+ / \\theta_{\\min}^-$ (at $R_{\\min}=6\\,{\\rm Mpc}/h$)"
    )
    ax1.set_ylabel("$|\\Delta S_8| / \\sigma_{S_8}$ (LSx 3$\\times$2pt)")
    ax1.set_title("Shear Scale-Cut Sensitivity")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.8)
    ax1.grid(alpha=0.25, which="both")

    # Right: Pareto frontier — sigma(S8) vs worst-case bias across realistic suite (HMCode 7.8/8.0, FLAMINGO fid/strong, BCM fid + 1loop)
    realistic_truths = [
        "HMCode_7.8+1loop",
        "HMCode_8.0+1loop",
        "FLAMINGO_fid+1loop",
        "FLAMINGO_strong+1loop",
        "BCM_fid+1loop",
    ]
    rlabels = ["R4_4", "R6_6", "R8_8", "R12_12"]
    m_meta = [
        ("HMCode_lin", "HMCode + linear", "#ff7f0e", "s"),
        ("HMCode_EFT_coev", "HMCode + 1-loop EFT", "#1f77b4", "D"),
        ("PCA1_EFT_coev", "PCA(1) + 1-loop EFT", "#2ca02c", "^"),
        ("PCA2_EFT_coev", "PCA(2) + 1-loop EFT", "#9467bd", "v"),
    ]
    sw_r = res["lsx"]["rmin_sweep"]
    for mkey, mlbl, col, mk in m_meta:
        xs, ys, tags = [], [], []
        for rl in rlabels:
            d = sw_r[rl]["models"][mkey]
            sig = d["HMCode_8.0+1loop"]["sigma_S8"]
            worst = max(abs(d[t]["bias_S8_sig"]) for t in realistic_truths)
            xs.append(worst)
            ys.append(sig)
            tags.append(rl.split("_")[0])
        ax2.plot(xs, ys, color=col, lw=1.6, alpha=0.8)
        ax2.scatter(xs, ys, color=col, marker=mk, s=55, label=mlbl, zorder=4)
        for x, y, tg in zip(xs, ys, tags):
            ax2.annotate(
                tg,
                (x, y),
                textcoords="offset points",
                xytext=(5, 3),
                fontsize=7.8,
                color=col,
            )

    ax2.axvline(0.3, color="#d62728", lw=1.4, ls="--", label="$0.3\\sigma$ bias gate")
    ax2.axvspan(0.0, 0.3, color="#2ecc71", alpha=0.10)
    ax2.set_xscale("log")
    ax2.set_xlim(0.005, 5.0)
    ax2.set_xlabel(
        "Worst-case $|\\Delta S_8|/\\sigma_{S_8}$ across 5 hydro+1-loop truths"
    )
    ax2.set_ylabel("Marginalized $\\sigma(S_8)$ (LSx 3$\\times$2pt)")
    ax2.set_title("Precision vs Robustness Pareto Frontier")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=8.0)
    ax2.grid(alpha=0.25, which="both")

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_shear_thetacut_and_pareto.png")
    plt.close(fig)


def make_fig4(res: dict, out_dir: Path) -> None:
    truth_keys = [
        ("pure_HMCode_7.8", "Pure BAHAMAS 7.8"),
        ("pure_HMCode_8.0", "Pure BAHAMAS 8.0"),
        ("pure_FLAMINGO_strong", "Pure FLAMINGO-str"),
        ("pure_BCM_fid", "Pure BCM fid"),
        ("pure_1loop_coev", "Pure 1-loop (coev)"),
        ("pure_1loop_strong", "Pure 1-loop (strong)"),
        ("HMCode_7.8+1loop", "BAHAMAS 7.8 + 1L"),
        ("HMCode_8.0+1loop", "BAHAMAS 8.0 + 1L"),
        ("FLAMINGO_fid+1loop", "FLAMINGO fid + 1L"),
        ("FLAMINGO_strong+1loop", "FLAMINGO str + 1L"),
        ("BCM_fid+1loop", "BCM fid + 1L"),
        ("HMCode_8.0+1loop_strong", "BAHAMAS 8 + 1L-str"),
    ]
    model_keys = [
        ("DMO_lin", "DMO\nlin"),
        ("HMCode_lin", "HMCode\nlin"),
        ("HMCode_EFT_coev", "HMCode\nEFT-coev"),
        ("HMCode_EFT_full", "HMCode\nEFT-full"),
        ("PCA1_EFT_coev", "PCA(1)\nEFT-coev"),
        ("PCA2_EFT_coev", "PCA(2)\nEFT-coev"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2), sharey=True)
    for ax, sample, title in [
        (axes[0], "lsx", "LSx v0.92 at $R_{\\min}=6\\,{\\rm Mpc}/h$"),
        (axes[1], "frostz", "frostz DeepOpt at $R_{\\min}=6\\,{\\rm Mpc}/h$"),
    ]:
        sw = res[sample]["rmin_sweep"]["R6_6"]["models"]
        mat = np.zeros((len(truth_keys), len(model_keys)))
        for i, (tk, _) in enumerate(truth_keys):
            for j, (mk, _) in enumerate(model_keys):
                mat[i, j] = abs(sw[mk][tk]["bias_S8_sig"])

        im = ax.imshow(
            np.clip(mat, 0.0, 1.5), cmap="RdYlGn_r", vmin=0.0, vmax=1.0, aspect="auto"
        )
        for i in range(len(truth_keys)):
            for j in range(len(model_keys)):
                v = mat[i, j]
                txt = f"{v:.2f}" if v < 10 else f"{v:.1f}"
                col = "white" if v > 0.72 else "black"
                weight = "bold" if v < 0.30 else "normal"
                ax.text(
                    j,
                    i,
                    txt,
                    ha="center",
                    va="center",
                    color=col,
                    fontsize=8.5,
                    fontweight=weight,
                )
        ax.set_xticks(range(len(model_keys)))
        ax.set_xticklabels([ml for _, ml in model_keys], fontsize=9.0)
        ax.set_yticks(range(len(truth_keys)))
        ax.set_yticklabels([tl for _, tl in truth_keys], fontsize=9.0)
        ax.set_title(title, fontsize=11.5)

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, pad=0.02)
    cbar.set_label(
        "$|\\Delta S_8| / \\sigma_{S_8}$ (bold = passes $< 0.3\\sigma$ gate)"
    )
    fig.suptitle(
        "UNIONS 3$\\times$2pt Parameter Bias Budget at $R_{\\min}=6\\,{\\rm Mpc}/h$ ($\\theta_{\\min}^+=2.5',\\ \\theta_{\\min}^-=25'$)",
        y=0.99,
        fontsize=12.5,
    )
    fig.savefig(out_dir / "fig4_bias_budget_heatmap.png")
    plt.close(fig)


def main():
    in_json = Path(
        sys.argv[1]
        if len(sys.argv) > 1
        else Path(__file__).resolve().parent
        / "results"
        / "scale_cuts_baryons_results.json"
    )
    out_dir = in_json.parent
    res = json.loads(in_json.read_text())
    make_fig1(res, out_dir)
    make_fig2(res, out_dir)
    make_fig3(res, out_dir)
    make_fig4(res, out_dir)
    print(f"Wrote 4 diagnostic figures to {out_dir}")


if __name__ == "__main__":
    main()
