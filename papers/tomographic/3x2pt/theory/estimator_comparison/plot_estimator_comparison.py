"""Generate publication-quality diagnostic figures for Wave 4 UNIONS 3x2pt estimator comparison.

Reads `results/estimator_comparison_summary.json` and `results/estimator_kernels.npz`
and writes 4 figures to `results/figures/`:
  1. fig1_eb_purity_patchy_mask.png:
       Patchy UNIONS mask E -> B leakage (analytic curved-sky spin-2 vs healpy MC),
       apodization f_sky_eff vs leakage trade-off, real-space bandpowers finite-theta leakage,
       and COSEBIs continuous (<1e-12) vs discrete theta-binning leakage.
  2. fig2_kernel_sharpness_baryons.png:
       Normalized ell-space filter kernels |W(ell)| for xi_+, xi_-, pseudo-C_ell,
       real-space bandpowers, and COSEBIs E1..E5 overlaid with FLAMINGO/BAHAMAS P(k) suppression.
  3. fig3_baryon_bias_fom_pca2.png:
       (Left) FLAMINGO_strong & BAHAMAS 8.0 S8 bias (Fisher + nonlinear MAP) vs sigma(S8)
       Pareto frontier across all 4 estimator families;
       (Right) 2-mode Baryonic PCA sigma(S8) penalty and residual FLAMINGO_strong bias.
  4. fig4_blue_ia_zero_crossing.png:
       UNIONS blue-source IA size zero-crossing stealth bias (Fisher + nonlinear MAP)
       under NLA-z vs Cheb-1 across all 4 flagship estimators.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_THEORY_DIR = Path(__file__).resolve().parents[1]
_RES_DIR = _THEORY_DIR / "results"
_FIG_DIR = _RES_DIR / "figures"

FAMILY_COLORS = {
    "realspace": "#1f5a96",
    "pseudo_cl": "#c44e2b",
    "realspace_bp": "#2b8a57",
    "cosebis": "#7b3fa0",
}
FAMILY_LABELS = {
    "realspace": r"Real-space ($\xi_\pm + \gamma_t + w$)",
    "pseudo_cl": r"Pseudo-$C_\ell$ (Master, patchy)",
    "realspace_bp": r"Real-space Bandpowers (KiDS)",
    "cosebis": r"COSEBIs ($E_n$)",
}


def plot_fig1_eb_purity(summary: dict) -> None:
    eb = summary["eb_purity"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)

    # Panel A: E -> B leakage vs ell across mask geometries and estimators
    ax = axes[0]
    pcl = eb["pseudo_cl"]
    for key, label, col, ls in [
        ("cap_apod0.00", "Pseudo-$C_\\ell$: circular cap (unapod)", "#888888", "--"),
        ("patchy_apod0.00", "Pseudo-$C_\\ell$: UNIONS patchy (12% holes)", "#c44e2b", "-"),
        ("patchy_apod0.50", "Pseudo-$C_\\ell$: UNIONS patchy + $0.5^\\circ$ C2 apod", "#e68a2e", "-."),
        ("fragmented_apod0.00", "Pseudo-$C_\\ell$: fragmented (22% holes)", "#7a1c1c", ":"),
    ]:
        e = pcl[key]
        ax.loglog(e["ell_eff"], e["raw_bb_over_ee"], color=col, ls=ls, lw=2.0, label=label)
        if "mc_decoupled_bb_std_over_ee" in e and key == "patchy_apod0.00":
            ax.loglog(
                e["ell_eff"],
                e["mc_decoupled_bb_std_over_ee"],
                color=col,
                ls=":",
                lw=1.5,
                marker="o",
                ms=3.5,
                label=r"Master-decoupled $\sigma(B)/E$ (healpy MC)",
            )

    rbp = eb["realspace_bp"]
    ax.loglog(
        rbp["ell_eff"],
        rbp["finite_theta_abs_b_over_e"],
        color="#2b8a57",
        lw=2.2,
        marker="s",
        ms=4,
        label=r"Real-space BP (0 mask leak; finite-$\theta$ only)",
    )
    ax.axhline(1e-2, color="#444444", ls="--", lw=0.8, alpha=0.5)
    ax.text(22, 1.15e-2, "1% leakage", fontsize=8, color="#444444")
    ax.set_xlabel(r"Multipole $\ell_{\rm eff}$")
    ax.set_ylabel(r"$E \to B$ leakage fraction $|B / E|$")
    ax.set_title("Patchy UNIONS Mask: $E/B$ Separation Purity")
    ax.set_xlim(20, 2200)
    ax.set_ylim(5e-4, 1.2)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.5, loc="lower left")

    # Panel B: COSEBIs continuous (<1e-12) vs discrete theta-binning leakage
    ax = axes[1]
    cos = eb["cosebis"]
    modes = np.arange(1, 6)
    for nb, col, mk in [
        ("20", "#d95f02", "o"),
        ("50", "#7570b3", "s"),
        ("100", "#1b9e77", "^"),
        ("400", "#1f5a96", "D"),
    ]:
        vals = cos["discrete_binning_abs_b_over_e_n1_5"][nb]
        ax.semilogy(modes, vals, color=col, marker=mk, lw=1.8, label=f"$N_\\theta = {nb}$ log bins")
    ax.semilogy(
        modes,
        cos["continuous_abs_b_over_e_n1_8"][:5],
        color="#111111",
        ls="--",
        lw=1.6,
        label=r"Exact continuous COSEBIs ($<10^{-12}$)",
    )
    ax.axhline(1e-2, color="#444444", ls="--", lw=0.8, alpha=0.5)
    ax.set_xticks(modes)
    ax.set_xlabel(r"COSEBIs mode $n$")
    ax.set_ylabel(r"Discrete binning $|B_n / E_n|$ on pure-$E$ sky")
    ax.set_title(r"COSEBIs $[2.5', 250']$: Exact Zero Mask Leak, Fine-Bin Requirement")
    ax.set_ylim(1e-15, 5.0)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8, loc="center right")

    fig.tight_layout()
    fig.savefig(_FIG_DIR / "fig1_eb_purity_patchy_mask.png")
    plt.close(fig)


def plot_fig2_kernel_sharpness(kernels: dict[str, np.ndarray]) -> None:
    ell = kernels["ell"]
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.0), dpi=160, sharex=True)

    def norm_abs(w: np.ndarray) -> np.ndarray:
        return np.abs(w) / np.maximum(np.max(np.abs(w)), 1e-30)

    # 1. Real-space xi_+ and xi_-
    ax = axes[0, 0]
    th = kernels["theta_centers"]
    for idx_th, lbl, col in [(0, f"$\\xi_+ (\\theta={th[0]:.1f}')$", "#1f5a96"), (5, f"$\\xi_+ (\\theta={th[5]:.1f}')$", "#5ba3d0")]:
        ax.semilogx(ell, norm_abs(kernels["M_xip"][idx_th]), color=col, lw=1.8, label=lbl)
    for idx_th, lbl, col in [(9, f"$\\xi_- (\\theta={th[9]:.1f}')$", "#c44e2b"), (13, f"$\\xi_- (\\theta={th[13]:.1f}')$", "#e69f00")]:
        ax.semilogx(ell, norm_abs(kernels["M_xim"][idx_th]), color=col, ls="--", lw=1.6, label=lbl)
    ax.axvspan(1500, 6000, color="#ffcccc", alpha=0.35, label=r"Strong baryons ($\ell > 1500$)")
    ax.set_title(r"Real-space $\xi_\pm(\theta)$: Broad High-$\ell$ Tails")
    ax.set_ylabel(r"Normalized $|W(\ell)|$")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)

    # 2. Pseudo-C_ell (Master bandpowers on patchy mask)
    ax = axes[0, 1]
    ell_p = kernels["ell_eff_pcl"]
    for ib in [4, 8, 12, 16]:
        ax.semilogx(ell, norm_abs(kernels["M_pcl_ll"][ib]), lw=1.8, label=f"$\\ell_{{\\rm eff}}={ell_p[ib]:.0f}$")
    ax.axvspan(1500, 6000, color="#ffcccc", alpha=0.35)
    ax.set_title(r"Pseudo-$C_\ell$ (Master, patchy mask): Sharp $\ell$-Space Localization")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)

    # 3. Real-space-derived Bandpowers (KiDS-1000)
    ax = axes[1, 0]
    ell_r = kernels["ell_eff_rbp"]
    for ib in [2, 5, 8, 11]:
        ax.semilogx(ell, norm_abs(kernels["M_rbp_ll"][ib]), lw=1.8, label=f"$\\ell_{{\\rm eff}}={ell_r[ib]:.0f}$")
    ax.axvspan(1500, 6000, color="#ffcccc", alpha=0.35)
    ax.set_title(r"Real-space Bandpowers $[0.5', 300']$: Sharp Localization + Zero Mask Leak")
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"Normalized $|W(\ell)|$")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)

    # 4. Logarithmic COSEBIs E1..E5
    ax = axes[1, 1]
    for n in range(5):
        ax.semilogx(ell, norm_abs(kernels["M_cosebis_25"][n]), lw=1.8, label=f"COSEBIs $E_{n+1}$")
    ax.axvspan(1500, 6000, color="#ffcccc", alpha=0.35)
    ax.set_title(r"Logarithmic COSEBIs $[2.5', 250']$: Compact Support Below $\ell \sim 1500$")
    ax.set_xlabel(r"Multipole $\ell$")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)

    for ax in axes.flat:
        ax.set_xlim(15, 5000)
        ax.set_ylim(0, 1.08)

    fig.tight_layout()
    fig.savefig(_FIG_DIR / "fig2_kernel_sharpness_baryons.png")
    plt.close(fig)


def plot_fig3_baryons_fom_pca2(summary: dict) -> None:
    ests = summary["estimators"]
    maps = summary["nonlinear_map_checks"]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=160)

    # Panel A: Pareto frontier — |FLAMINGO_strong bias| vs sigma(S8)
    ax = axes[0]
    plotted_fam = set()
    for name, d in ests.items():
        fam = d["family"]
        col = FAMILY_COLORS[fam]
        sig = d["hmcode_nla"]["sigma_S8"]
        bias = abs(d["baryons_hmcode"]["FLAMINGO_strong"]["bias_S8_sigma"])
        lbl = FAMILY_LABELS[fam] if fam not in plotted_fam else None
        plotted_fam.add(fam)
        ax.scatter(sig, bias, color=col, s=65, zorder=3, label=lbl)
        ax.annotate(name, (sig, bias), textcoords="offset points", xytext=(5, 3), fontsize=7, color=col)
        if name in maps:
            mb = abs(maps[name]["FLAMINGO_strong_hmcode"]["bias_S8_sigma"])
            ax.scatter(sig, mb, facecolors="none", edgecolors=col, s=115, lw=1.8, zorder=4)

    ax.axhline(0.3, color="#222222", ls="--", lw=1.1, label=r"$0.3\sigma$ bias gate")
    ax.scatter([], [], facecolors="none", edgecolors="#222222", s=95, lw=1.6, label="Nonlinear MAP check")
    ax.set_xlabel(r"Marginalized $\sigma(S_8)$ (HMCode2020 + 1-loop EFT)")
    ax.set_ylabel(r"$|\Delta S_8| / \sigma(S_8)$ on FLAMINGO strong ($f_{\rm gas}-8\sigma$)")
    ax.set_title(r"Baryon Bias vs Precision Frontier (Fisher + Nonlinear MAP)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper right")

    # Panel B: 2-mode Baryonic PCA penalty (%) & residual bias for flagship estimators
    ax = axes[1]
    show_names = [
        "RS_W1",
        "RS_cons",
        "PseudoCl_l1000",
        "PseudoCl_l1500",
        "RealBP_l1000",
        "RealBP_l1500",
        "COSEBIs_5_RS",
        "COSEBIs_5_BP",
    ]
    x = np.arange(len(show_names))
    penalties = [ests[n]["pca2"]["sigma_S8_penalty_pct"] for n in show_names]
    cols = [FAMILY_COLORS[ests[n]["family"]] for n in show_names]
    bars = ax.bar(x, penalties, color=cols, alpha=0.85, edgecolor="#222222", lw=0.7)
    for bar, n in zip(bars, show_names, strict=True):
        b_res = abs(ests[n]["pca2"]["FLAMINGO_strong_bias_sigma"])
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 1.5,
            f"{bar.get_height():.0f}%\n({b_res:.2f}$\\sigma$)",
            ha="center",
            va="bottom",
            fontsize=7.2,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(show_names, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel(r"2-Mode Baryonic PCA $\sigma(S_8)$ Penalty (%)")
    ax.set_title(r"Does Estimator Choice Reduce the PCA2 Penalty? (Residual FLAMINGO Bias)")
    ax.set_ylim(0, max(penalties) * 1.25)
    ax.grid(True, axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(_FIG_DIR / "fig3_baryon_bias_fom_pca2.png")
    plt.close(fig)


def plot_fig4_blue_ia(summary: dict) -> None:
    ests = summary["estimators"]
    maps = summary["nonlinear_map_checks"]
    flagships = ["RS_W1", "PseudoCl_l1500", "RealBP_l1500", "COSEBIs_5_RS"]

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=160)
    x = np.arange(len(flagships))
    w = 0.25

    nla_fish = [ests[n]["blue_ia"]["Mix-StrongCross"]["nla_z"]["bias_S8_sigma"] for n in flagships]
    nla_map = [maps[n]["BlueIA_Strong_nla"]["bias_S8_sigma"] for n in flagships]
    cheb_map = [maps[n]["BlueIA_Strong_cheb1"]["bias_S8_sigma"] for n in flagships]

    ax.bar(x - w, nla_fish, width=w, color="#c44e2b", alpha=0.75, label="NLA-z (Fisher)")
    ax.bar(x, nla_map, width=w, color="#7a1c1c", alpha=0.92, label="NLA-z (Nonlinear MAP)")
    ax.bar(x + w, cheb_map, width=w, color="#2b8a57", alpha=0.92, label="Cheb-1 sign-crossing (Nonlinear MAP)")

    ax.axhline(0.3, color="#222222", ls="--", lw=1.0)
    ax.axhline(-0.3, color="#222222", ls="--", lw=1.0, label=r"$\pm 0.3\sigma$ bias gate")
    ax.axhline(0.0, color="#111111", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(flagships, fontsize=10)
    ax.set_ylabel(r"$\Delta S_8 / \sigma(S_8)$ on UNIONS Blue-IA Strong Zero-Crossing")
    ax.set_title(r"Blue-Source IA Zero-Crossing Bias Is Estimator-Invariant (Redshift-Tomographic)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(_FIG_DIR / "fig4_blue_ia_zero_crossing.png")
    plt.close(fig)


def main() -> None:
    _FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads((_RES_DIR / "estimator_comparison_summary.json").read_text())
    kernels = dict(np.load(_RES_DIR / "estimator_kernels.npz"))
    plot_fig1_eb_purity(summary)
    plot_fig2_kernel_sharpness(kernels)
    plot_fig3_baryons_fom_pca2(summary)
    plot_fig4_blue_ia(summary)
    print(f"Wrote 4 figures to {_FIG_DIR}")


if __name__ == "__main__":
    main()
