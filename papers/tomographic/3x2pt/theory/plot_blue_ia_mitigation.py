"""Plot Wave 2 UNIONS blue-source IA zero-crossing mitigation summary figure.

Reads results/blue_ia_zero_crossing_mitigation.json and produces a 3-panel summary:
  (A) Residual |Delta S8|/sigma vs sigma(S8) statistical penalty (Mix-StrongCross)
  (B) True vs MAP-reconstructed A1(z) profiles showing why power-law NLA-z fails
  (C) Internal detection significance of the zero-crossing: unsplit vs size-split
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ia_3x2pt_engine import (
    CHEB_Z_RANGE_DEFAULT,
    UNIONS_F_BLUE,
    UNIONS_F_RED,
    UNIONS_RE_MED_KPC,
    UNIONS_RE_PIVOT_KPC,
    eval_chebyshev_a1,
)


def make_summary_figure(json_path: Path, out_png: Path) -> None:
    data = json.loads(json_path.read_text())
    srv_lsx = data["surveys"]["unions_lsx_3x2pt"]
    srv_frz = data["surveys"]["unions_lsx_frostz_overlap"]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), constrained_layout=True)

    # --- Panel A: Bias vs Penalty trade-off (Mix-StrongCross, nonlinear MAP) ---
    ax = axes[0]
    plot_models = [
        ("nla_z", "NLA-z (2p)", "#d62728", "X"),
        ("tatt", "TATT (5p)", "#ff7f0e", "s"),
        ("twopop_size", "2-pop size (3p)", "#9467bd", "D"),
        ("cheb_1", "Cheb-1 (2p)", "#1f77b4", "o"),
        ("cheb_2", "Cheb-2 (3p)", "#17becf", "^"),
        ("nla_perbin", "Per-bin NLA (4p)", "#2ca02c", "P"),
        ("cheb_1_tatt", "Cheb-1+TATT (4p)", "#8c564b", "v"),
        ("tatt_perbin", "Per-bin TATT (6p)", "#7f7f7f", "*"),
    ]
    for srv, alpha, ls_tag in [(srv_lsx, 0.45, "LSx"), (srv_frz, 1.0, "LSx+frostz")]:
        mc = srv["nonlinear_map_checks"]["Mix-StrongCross"]
        mat = srv["matrix"]["Mix-StrongCross"]["fits"]
        for key, lbl, col, mk in plot_models:
            pen = mat[key]["s8_penalty_pct_vs_nla"]
            bias = abs(mc[key]["dS8_over_sigma"])
            ax.scatter(
                pen,
                bias,
                c=col,
                marker=mk,
                s=95 if alpha == 1.0 else 55,
                alpha=alpha,
                edgecolors="k" if alpha == 1.0 else "none",
                linewidths=0.7,
                label=lbl if alpha == 1.0 else None,
            )
    # Add size-split exact (LSx+frostz)
    ss_frz = srv_frz["size_split_exact"]["models"]
    for skey, slbl, scol, smk in [
        ("sizesplit_nla_perbin_uninf", "Size-split (8p, Fisher)", "#e377c2", "h"),
        (
            "sizesplit_nla_perbin_lsx_delta",
            "Size-split+LSx ΔA1 (Fisher)",
            "#bcbd22",
            "H",
        ),
    ]:
        pen = ss_frz[skey]["s8_penalty_pct_vs_unsplit_nla"]
        bias = abs(ss_frz[skey]["fits"]["Mix-StrongCross"]["dS8_over_sigma"])
        ax.scatter(
            pen,
            bias,
            c=scol,
            marker=smk,
            s=110,
            edgecolors="k",
            linewidths=0.7,
            label=slbl,
        )

    ax.axhline(0.15, color="#2ca02c", ls="--", lw=1.3, label="Target < 0.15σ")
    ax.axhspan(0.0, 0.15, color="#2ca02c", alpha=0.08)
    ax.set_xlabel(r"$\sigma(S_8)$ penalty vs unsplit NLA [%]", fontsize=11)
    ax.set_ylabel(
        r"Residual $|\Delta S_8| / \sigma(S_8)$ (Mix-StrongCross)", fontsize=11
    )
    ax.set_title("A. Bias vs Precision (solid: LSx+frostz, faded: LSx)", fontsize=11)
    ax.set_ylim(-0.04, 1.15)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper right", ncol=1, framealpha=0.92)

    # --- Panel B: True vs Reconstructed A1(z) on Mix-StrongCross (LSx+frostz) ---
    ax = axes[1]
    z_grid = np.linspace(0.15, 1.15, 200)
    z_means = np.array(srv_frz["z_means"])
    a1_blue_z0 = np.array([0.93, 0.24, -0.33, -0.82])
    a1_true = UNIONS_F_RED * 4.0 + UNIONS_F_BLUE * a1_blue_z0
    ax.axhline(0.0, color="k", ls=":", lw=1.0)
    ax.plot(
        z_means, a1_true, "ko-", lw=2.2, ms=7, label="Truth: Mix-StrongCross", zorder=5
    )

    mc = srv_frz["nonlinear_map_checks"]["Mix-StrongCross"]
    # NLA-z
    p_nlaz = mc["nla_z"]["theta_bf_ia"]
    a1_nlaz = p_nlaz["A1"] * ((1.0 + z_grid) / (1.0 + 0.62)) ** p_nlaz["eta1"]
    ax.plot(
        z_grid,
        a1_nlaz,
        color="#d62728",
        ls="--",
        lw=2.0,
        label=f"NLA-z (dS8={mc['nla_z']['dS8_over_sigma']:+.2f}σ)",
    )

    # Cheb-1
    p_c1 = mc["cheb_1"]["theta_bf_ia"]
    a1_c1 = eval_chebyshev_a1(z_grid, (p_c1["c0"], p_c1["c1"]), CHEB_Z_RANGE_DEFAULT)
    ax.plot(
        z_grid,
        a1_c1,
        color="#1f77b4",
        lw=2.0,
        label=f"Cheb-1 (dS8={mc['cheb_1']['dS8_over_sigma']:+.2f}σ)",
    )

    # Cheb-2
    p_c2 = mc["cheb_2"]["theta_bf_ia"]
    a1_c2 = eval_chebyshev_a1(
        z_grid, (p_c2["c0"], p_c2["c1"], p_c2["c2"]), CHEB_Z_RANGE_DEFAULT
    )
    ax.plot(
        z_grid,
        a1_c2,
        color="#17becf",
        ls="-.",
        lw=1.8,
        label=f"Cheb-2 (dS8={mc['cheb_2']['dS8_over_sigma']:+.2f}σ)",
    )

    # Per-bin NLA
    p_pb = mc["nla_perbin"]["theta_bf_ia"]
    a1_pb = [p_pb[f"A1_b{j}"] for j in range(4)]
    ax.plot(
        z_means,
        a1_pb,
        "P",
        color="#2ca02c",
        ms=8,
        label=f"Per-bin NLA (dS8={mc['nla_perbin']['dS8_over_sigma']:+.2f}σ)",
    )

    # 2-pop size
    p_2p = mc["twopop_size"]["theta_bf_ia"]
    a1_2p = [
        UNIONS_F_RED[j] * p_2p["A1_red"]
        + UNIONS_F_BLUE[j]
        * (
            p_2p["A1_blue0"]
            + p_2p["alpha_blue"] * (UNIONS_RE_MED_KPC[j] - UNIONS_RE_PIVOT_KPC)
        )
        for j in range(4)
    ]
    ax.plot(
        z_means,
        a1_2p,
        "D",
        color="#9467bd",
        ms=6.5,
        alpha=0.85,
        label=f"2-pop size (dS8={mc['twopop_size']['dS8_over_sigma']:+.2f}σ)",
    )

    ax.set_xlabel("Redshift $z$", fontsize=11)
    ax.set_ylabel(r"Effective linear IA amplitude $A_1(z)$", fontsize=11)
    ax.set_title("B. MAP $A_1(z)$ Reconstruction (LSx + frostz)", fontsize=11)
    ax.set_ylim(-0.85, 1.85)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.2, loc="upper right", framealpha=0.92)

    # --- Panel C: Internal detection significance of the zero-crossing ---
    ax = axes[2]
    mat_frz = srv_frz["matrix"]["Mix-StrongCross"]["fits"]
    mat_lsx = srv_lsx["matrix"]["Mix-StrongCross"]["fits"]
    mc_lsx = srv_lsx["nonlinear_map_checks"]["Mix-StrongCross"]
    mc_frz = srv_frz["nonlinear_map_checks"]["Mix-StrongCross"]
    dchi2_lsx = math.sqrt(
        max(0.0, mc_lsx["nla_z"]["chi2_resid"] - mc_lsx["cheb_1"]["chi2_resid"])
    )
    dchi2_frz = math.sqrt(
        max(0.0, mc_frz["nla_z"]["chi2_resid"] - mc_frz["cheb_1"]["chi2_resid"])
    )

    bars_labels = [
        "Unsplit √Δχ² MAP\n(Cheb-1 vs NLA-z)",
        "Unsplit A1(z4)<0\n(Cheb-1)",
        "Unsplit slope\n(-c1 / σ_c1)",
        "Size-split ΔA1\n(4 bins, uninf)",
    ]
    vals_lsx = [
        dchi2_lsx,
        mat_lsx["cheb_1"]["diagnostics"]["z4_negative_snr"],
        mat_lsx["cheb_1"]["diagnostics"]["slope_snr"],
        srv_lsx["size_split_exact"]["models"]["sizesplit_nla_perbin_uninf"]["fits"][
            "Mix-StrongCross"
        ]["delta_A1_combined_snr"],
    ]
    vals_frz = [
        dchi2_frz,
        mat_frz["cheb_1"]["diagnostics"]["z4_negative_snr"],
        mat_frz["cheb_1"]["diagnostics"]["slope_snr"],
        srv_frz["size_split_exact"]["models"]["sizesplit_nla_perbin_uninf"]["fits"][
            "Mix-StrongCross"
        ]["delta_A1_combined_snr"],
    ]

    x = np.arange(len(bars_labels))
    w = 0.36
    b1 = ax.bar(
        x - w / 2,
        vals_lsx,
        w,
        color="#aec7e8",
        edgecolor="#1f77b4",
        label="UNIONS × LSx (5-bin)",
    )
    b2 = ax.bar(
        x + w / 2,
        vals_frz,
        w,
        color="#1f77b4",
        edgecolor="k",
        label="UNIONS × LSx+frostz (7-bin)",
    )
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.2,
                f"{h:.1f}σ",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax.axhline(3.0, color="#d62728", ls="--", lw=1.1, label="3σ threshold")
    ax.set_xticks(x)
    ax.set_xticklabels(bars_labels, fontsize=9)
    ax.set_ylabel(r"Internal Detection Significance ($\sigma$)", fontsize=11)
    ax.set_title("C. Detecting the Zero-Crossing Internally", fontsize=11)
    ax.set_ylim(0, max(vals_frz) + 1.8)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper left", framealpha=0.92)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"Saved summary figure to {out_png}")


if __name__ == "__main__":
    base = Path(__file__).parent / "results"
    make_summary_figure(
        base / "blue_ia_zero_crossing_mitigation.json",
        base / "blue_ia_zero_crossing_mitigation.png",
    )
