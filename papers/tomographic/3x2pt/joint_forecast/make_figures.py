"""Figures for the UNIONS + DES Y6 + DECADE + LSx + MagLim-type 3x2pt forecast.

Reads results/lcdm_forecasts.json, results/w0wa_forecasts.json, and
results/survey_assumptions.json, and writes PNGs to figures/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np

from surveys import UNIONS_LENS_SAMPLE, Z_GRID, load_all_surveys

HERE = Path(__file__).resolve().parent
RES_DIR = HERE / "results"
FIG_DIR = HERE / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
SERIES = ("#257de0", "#f47230", "#00b894")
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
X_MODES = (("X=1", "consistency assumed (X = 1)", "o"),
           ("X free on MagLim", "X free for each MagLim bin", "s"),
           ("X free on all lenses", "X free for every lens bin, LSx too", "D"))
OPTS = (("shear", "shear only"), ("lsx", "+ LSx"), ("ml6", "+ MagLim, 6 bins"),
        ("lsx_mlhi", "+ LSx + MagLim z > 0.55"), ("lsx_ml6", "+ LSx + MagLim, 6 bins"))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.labelsize": 11,
    "legend.fontsize": 9.2,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 160,
    "savefig.dpi": 180,
    "savefig.bbox": "tight",
})

PALETTE = {
    "unions": "#1f77b4",     # blue
    "des": "#d62728",        # crimson
    "decade": "#e69f00",     # amber
    "lsx": "#2ca02c",        # green
    "pair": "#7f3c8d",       # plum
    "full": "#111827",       # near-black ink
    "shear": "#6b7280",      # slate
}


def _plot_ellipse(ax, mean_x, mean_y, cov2, nsigma=1.0, **kwargs):
    """Plot a 2D Gaussian confidence ellipse (68% => scale = sqrt(2.2957))."""
    scale = np.sqrt(2.2957489) if nsigma == 1.0 else np.sqrt(6.1800743)
    vals, vecs = np.linalg.eigh(cov2)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    w, h = 2.0 * scale * np.sqrt(np.maximum(vals, 1e-18))
    ell = Ellipse((mean_x, mean_y), w, h, angle=theta, **kwargs)
    ax.add_patch(ell)
    return ell


def fig_lens_samples(lcdm: dict) -> None:
    """sigma(S8) and sigma(Omega_m) per shear survey and lens sample, with X fixed and free."""
    L = lcdm["lens_samples"]
    cols = (("unions", "UNIONS"), ("des", "DES Y6"), ("decade", "DECADE"), ("all", "All three"))
    fig, axes = plt.subplots(2, 4, figsize=(14.0, 6.6), sharey=True, sharex="row")
    y = np.arange(len(OPTS))[::-1]
    for j, (sk, title) in enumerate(cols):
        for i, (q, lab) in enumerate((("sigma_S8", r"$\sigma(S_8)$"), ("sigma_Omega_m", r"$\sigma(\Omega_m)$"))):
            ax = axes[i, j]
            ax.axvline(L[sk]["lsx"]["X=1"][q], color=INK2, lw=1.0, ls=(0, (4, 3)), zorder=1)
            for m, (xk, xl, mk) in enumerate(X_MODES):
                pts = [(L[sk][o][xk][q], yy + 0.2 * (1 - m)) for (o, _), yy in zip(OPTS, y)
                       if xk in L[sk][o] and not (o == "lsx" and m == 1) and not (o == "ml6" and m == 2)]
                ax.plot(*zip(*pts), mk, ms=8, color=SERIES[m], mec="white", mew=1.2, label=xl, zorder=3)
            ax.set_yticks(y, [t for _, t in OPTS])
            ax.grid(axis="x", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(length=0)
            ax.set_xlabel(lab)
            ax.set_xlim(*((0.0065, 0.0215) if i == 0 else (0.008, 0.055)))
            ax.set_xticks((0.01, 0.015, 0.02) if i == 0 else (0.01, 0.03, 0.05))
            if i == 0:
                ax.set_title(title, loc="left", fontweight="bold")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_lens_samples.png")
    plt.close(fig)


def fig_unions_maglim() -> None:
    """The measured UNIONS MagLim-type sample: n(z) against LSx and held-out spectra, and density against DES."""
    s = load_all_surveys()
    u, d, lsx = s["unions_maglim"], s["des_maglim"], s["lsx"]
    raw = np.load(RES_DIR / "unions_lens_samples_nz.npz")
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.2, 4.8), gridspec_kw={"width_ratios": [1.9, 1]})
    for i in range(5):
        a.fill_between(Z_GRID, lsx.n_gal[i] * lsx.nz[i], color="#c9c9c9", alpha=0.6, lw=0, label="LSx L1–L5" if i == 0 else None)
    for i in range(6):
        a.plot(Z_GRID, u.n_gal[i] * u.nz[i], color=SERIES[0], lw=2, label="MagLim-type on UNIONS" if i == 0 else None)
        h = raw[f"deep_{UNIONS_LENS_SAMPLE}_{i + 1}"].astype(float)
        zc, hh = raw["z"][: 300 // 5 * 5].reshape(-1, 5).mean(1), h[: 300 // 5 * 5].reshape(-1, 5).sum(1)
        a.step(zc, u.n_gal[i] * hh / hh.sum() / 0.05, where="mid", color=SERIES[1], lw=1, alpha=0.8,
               label="same cut, true z of held-out deep spectra" if i == 0 else None)
        k = np.argmax(u.nz[i])
        a.annotate(f"M{i + 1}", (Z_GRID[k], u.n_gal[i] * u.nz[i][k]), xytext=(0, 5), textcoords="offset points", ha="center", color=INK)
    a.set(xlim=(0, 1.6), ylim=(0, None), xlabel="redshift", ylabel=r"galaxies arcmin$^{-2}$ per unit $z$")
    a.legend(frameon=False)
    x = np.arange(6)
    b.bar(x - 0.2, u.n_gal, 0.38, color=SERIES[0], label="UNIONS, every usable detection")
    b.bar(x + 0.2, d.n_gal, 0.38, color=SERIES[1], label="DES Y6 MagLim++")
    b.set_xticks(x, d.labels)
    b.set(ylabel=r"galaxies arcmin$^{-2}$", ylim=(0, 0.175))
    b.legend(frameon=False, loc="upper center")
    for ax in (a, b):
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_unions_maglim.png")
    plt.close(fig)


def fig1_surveys_and_nz(assump: dict) -> None:
    """2-panel figure: (left) non-overlapping sky-area budget; (right) tomographic n(z)."""
    s = load_all_surveys()
    ov = assump["overlaps"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Left panel: sky-area & overlap accounting (horizontal stacked bars)
    labels = [
        "UNIONS v2\n(tomographic)",
        "DES Y6\n(joint mask)",
        "DECADE NGC\n(DECam, b>10°)",
        "DECADE SGC\n(DECam, b<-10°)",
        "LSx v0.92\n(clustering r2)",
    ]
    y = np.arange(len(labels))[::-1]
    # Segments: [unique with LSx, unique shear-only, subtracted overlap with UNIONS]
    a_with_lsx = [
        ov["unions_x_lsx"]["area_deg2"],
        ov["des_y6_x_lsx"]["area_deg2"],
        ov["decade_ngc_indep"]["area_deg2"],
        ov["decade_sgc_indep"]["area_deg2"],
        ov["unions_x_lsx"]["area_deg2"] + ov["des_y6_x_lsx"]["area_deg2"]
        + ov["decade_ngc_indep"]["area_deg2"] + ov["decade_sgc_indep"]["area_deg2"],
    ]
    a_extra = [
        ov["unions_only_no_lsx"]["area_deg2"],
        0.0,
        0.0,
        0.0,
        ov["lsx_outer_clustering_only"]["area_deg2"],
    ]
    a_ov_sub = [
        0.0,
        0.0,
        ov["unions_x_decade_ngc_upper"]["area_deg2"],
        ov["unions_x_decade_sgc_upper"]["area_deg2"],
        0.0,
    ]
    colors_main = [PALETTE["unions"], PALETTE["des"], PALETTE["decade"], "#c97a00", PALETTE["lsx"]]

    for i in range(len(labels)):
        ax1.barh(y[i], a_with_lsx[i], height=0.58, color=colors_main[i], alpha=0.88,
                 label="3×2pt overlap sky" if i == 0 else None)
        if a_extra[i] > 0:
            ax1.barh(y[i], a_extra[i], left=a_with_lsx[i], height=0.58,
                     color=colors_main[i], alpha=0.35, hatch="//", edgecolor=colors_main[i])
        if a_ov_sub[i] > 0:
            ax1.barh(y[i], a_ov_sub[i], left=a_with_lsx[i], height=0.58,
                     color="#d1d5db", edgecolor="#6b7280", hatch="xx",
                     label="Subtracted UNIONS∩DECADE upper bound" if i == 2 else None)
        tot = a_with_lsx[i] + a_extra[i] + a_ov_sub[i]
        ax1.text(tot + 250, y[i], f"{tot:,.0f} deg²", va="center", fontsize=9.2, fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlabel("Footprint area [deg²]")
    ax1.set_xlim(0, 25500)
    ax1.set_title("Sky-area accounting (16,433 deg² unique shear sky)")
    # Custom compact legend
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor="#4b5563", alpha=0.88, label="Active 3×2pt region"),
        Patch(facecolor="#4b5563", alpha=0.35, hatch="//", edgecolor="#4b5563", label="Single-probe outer region"),
        Patch(facecolor="#d1d5db", hatch="xx", edgecolor="#6b7280", label="Subtracted UNIONS∩DECADE (949 deg²)"),
    ]
    ax1.legend(handles=handles, loc="center right", bbox_to_anchor=(1.0, 0.61), frameon=True, framealpha=0.92, fontsize=7.8)
    ax1.grid(axis="x", alpha=0.25)

    # Right panel: tomographic n(z) stacked by survey
    offsets = {"unions": 3.6, "decade": 2.4, "des_src": 1.2, "lenses": 0.0}
    scale_h = 0.92
    for key, obj, col, lbl in [
        ("unions", s["unions"], PALETTE["unions"], "UNIONS v2 sources (4 bins, n_eff=4.08)"),
        ("decade", s["decade_ngc"], PALETTE["decade"], "DECADE sources (4 bins, n_eff=4.71 / 4.45)"),
        ("des_src", s["des_sources"], PALETTE["des"], "DES Y6 sources (4 bins, n_eff=8.60)"),
    ]:
        y0 = offsets[key]
        for bi in range(len(obj.n_eff)):
            nz = obj.nz[bi]
            nz_norm = nz / max(nz.max(), 1e-9) * scale_h
            ax2.fill_between(Z_GRID, y0, y0 + nz_norm, color=col, alpha=0.22)
            ax2.plot(Z_GRID, y0 + nz_norm, color=col, lw=1.35)
        ax2.text(2.95, y0 + 0.58, lbl, color=col, fontsize=8.8, fontweight="bold", ha="right")

    # Lenses: LSx L1-L5 (green) + DES MagLim++ 3,4,5,6 (dark red dashed)
    y0 = offsets["lenses"]
    for bi in range(len(s["lsx"].n_gal)):
        nz = s["lsx"].nz[bi]
        nz_norm = nz / max(nz.max(), 1e-9) * scale_h
        ax2.fill_between(Z_GRID, y0, y0 + nz_norm, color=PALETTE["lsx"], alpha=0.24)
        ax2.plot(Z_GRID, y0 + nz_norm, color=PALETTE["lsx"], lw=1.3)
    for bi in range(2, 6):  # MagLim++ bins 3, 4, 5, 6
        nz = s["des_maglim"].nz[bi]
        nz_norm = nz / max(nz.max(), 1e-9) * scale_h * 0.85
        ax2.plot(Z_GRID, y0 + nz_norm, color="#991b1b", lw=1.35, ls="--")
    ax2.text(2.95, y0 + 0.65, "LSx L1–L5 (solid), DES MagLim 3–6 (dashed)",
             color="#166534", fontsize=8.6, fontweight="bold", ha="right")

    ax2.set_xlim(0.0, 3.0)
    ax2.set_ylim(-0.05, 4.75)
    ax2.set_yticks([])
    ax2.set_xlabel("Redshift $z$")
    ax2.set_title("Normalized tomographic redshift distributions $n(z)$")
    ax2.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_survey_footprints_nz.png")
    plt.close(fig)


def fig2_constraints_ladder(lcdm: dict) -> None:
    """Main headline figure: (left) 68% (Omega_m, S8) ellipses; (right) sigma(S8) & sigma(Omega_m) ladder."""
    combos = {**lcdm["combos"], "full_ml": lcdm["lens_samples"]["all"]["lsx_mlhi"]["X=1"]}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2), gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Left: 68% confidence ellipses in (Omega_m, S8)
    ellipse_specs = [
        ("unions_shear", "UNIONS v2 shear", PALETTE["unions"], ":", 1.5, 0.0),
        ("unions_lsx", "UNIONS v2 + LSx 3×2pt", PALETTE["unions"], "-", 2.0, 0.08),
        ("des_3x2", "DES Y6 3×2pt (MagLim++)", PALETTE["des"], "--", 1.8, 0.06),
        ("decade_lsx", "DECADE + LSx 3×2pt", PALETTE["decade"], "-.", 1.9, 0.07),
        ("unions_des_lsx", "UNIONS + DES + LSx", PALETTE["pair"], "-", 1.9, 0.08),
        ("all_shear", "UNIONS + DES + DECADE (shear)", PALETTE["shear"], "--", 1.6, 0.0),
        ("full_3x2", "UNIONS + DES + DECADE + LSx", PALETTE["full"], "-", 2.5, 0.16),
        ("full_ml", "… + MagLim z > 0.55 on all three", "#00b894", "-", 2.0, 0.0),
    ]
    ref = combos["full_3x2"]
    om0, s80 = ref["Omega_m_fid"], ref["S8_fid"]

    for key, lbl, col, ls, lw, alpha in ellipse_specs:
        c = combos[key]
        # Reorder cov from [S8, Om] to [Om, S8]
        cov_s8_om = np.array(c["cov_S8_Omega_m"])
        cov_om_s8 = cov_s8_om[np.ix_([1, 0], [1, 0])]
        if alpha > 0:
            _plot_ellipse(ax1, om0, s80, cov_om_s8, nsigma=1.0, facecolor=col, edgecolor="none", alpha=alpha)
        _plot_ellipse(ax1, om0, s80, cov_om_s8, nsigma=1.0, facecolor="none", edgecolor=col, ls=ls, lw=lw, label=lbl)

    ax1.plot(om0, s80, "+", color="#111827", ms=8, mew=1.5)
    ax1.set_xlabel(r"$\Omega_m$")
    ax1.set_ylabel(r"$S_8 = \sigma_8 \sqrt{\Omega_m / 0.3}$")
    ax1.set_title(r"68% CL forecast contours ($\Lambda$CDM, $20 < \ell < 2000$)")
    ax1.set_xlim(om0 - 0.125, om0 + 0.125)
    ax1.set_ylim(s80 - 0.04, s80 + 0.095)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.4)
    ax1.grid(alpha=0.25)

    # Right: grouped horizontal bar chart of sigma(S8) and sigma(Omega_m)
    order = [
        ("unions_shear", "UNIONS shear"),
        ("unions_lsx", "UNIONS + LSx 3×2pt"),
        ("des_3x2", "DES Y6 3×2pt (MagLim)"),
        ("des_lsx", "DES Y6 + LSx + MagLim z>0.55"),
        ("decade_shear", "DECADE (N+S) shear"),
        ("decade_lsx", "DECADE + LSx 3×2pt"),
        ("unions_des_lsx", "UNIONS + DES + LSx"),
        ("unions_decade_lsx", "UNIONS + DECADE + LSx"),
        ("des_decade_lsx", "DES + DECADE + LSx"),
        ("all_shear", "All 3 shear only"),
        ("full_3x2", "All three + LSx"),
        ("full_ml", "All three + LSx + MagLim z>0.55"),
    ]
    y = np.arange(len(order))[::-1]
    sig_s8 = [combos[k]["sigma_S8"] for k, _ in order]
    sig_om = [combos[k]["sigma_Omega_m"] for k, _ in order]
    foms = [combos[k]["FoM_S8_Omega_m"] for k, _ in order]

    h = 0.36
    bars1 = ax2.barh(y + h / 2, [100.0 * s / s80 for s in sig_s8], height=h, color="#1f77b4", alpha=0.88,
                     label=r"$\sigma(S_8) / S_8$ [%]")
    bars2 = ax2.barh(y - h / 2, [100.0 * o / om0 for o in sig_om], height=h, color="#e69f00", alpha=0.85,
                     label=r"$\sigma(\Omega_m) / \Omega_m$ [%]")

    for i, (k, _) in enumerate(order):
        x_txt = max(100.0 * sig_s8[i] / s80, 100.0 * sig_om[i] / om0) + 0.6
        fw = "bold" if k == "full_ml" else "normal"
        ax2.text(
            x_txt, y[i],
            f"σ(S₈)={sig_s8[i]:.4f}  σ(Ωₘ)={sig_om[i]:.3f}  FoM={foms[i]:,.0f}",
            va="center", fontsize=8.3, fontweight=fw,
        )

    ax2.set_yticks(y)
    ax2.set_yticklabels([lbl for _, lbl in order])
    ax2.set_xlabel("Relative 1σ uncertainty [%]")
    ax2.set_xlim(0, max(100.0 * o / om0 for o in sig_om) + 18.5)
    ax2.set_title("What each survey & lens combination buys")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.6)
    ax2.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_constraints_ladder.png")
    plt.close(fig)


def fig3_systematics_budget(lcdm: dict) -> None:
    """Systematics ablation on UNIONS + DES + DECADE + LSx + MagLim z>0.55."""
    ab = {**lcdm["ablation"], **{k[4:]: v for k, v in lcdm["ablation"].items() if k.startswith("ml__")}}
    items = [
        ("fix_baryons", "Fix baryons (log₁₀ T_AGN)"),
        ("fix_ia", "Fix IA (A_IA, η_IA)"),
        ("fix_source_dz", "Fix source photo-z (Δz_L)"),
        ("fix_m", "Fix shear bias (m_i)"),
        ("fix_lens_bias", "Fix lens bias (b_i)"),
        ("fix_lens_dz_mag", "Fix lens n(z) + magnification"),
        ("fix_baryons_and_ia", "Fix baryons + IA"),
        ("fix_all_sys", "Fix ALL systematics (stat floor)"),
        ("indep_survey_ia", "Stress: 3× independent IA"),
        ("shear_lmax_1000", "Stress: shear ℓ_max = 1000"),
    ]
    y = np.arange(len(items))[::-1]
    g_s8 = [ab[k]["gain_S8_pct"] for k, _ in items]
    g_om = [ab[k]["gain_Om_pct"] for k, _ in items]
    fom_r = [ab[k]["fom_ratio"] for k, _ in items]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), gridspec_kw={"width_ratios": [1.35, 1.0]})

    h = 0.36
    ax1.barh(y + h / 2, g_s8, height=h, color="#1f77b4", alpha=0.88, label=r"$\sigma(S_8)$ change [%]")
    ax1.barh(y - h / 2, g_om, height=h, color="#e69f00", alpha=0.85, label=r"$\sigma(\Omega_m)$ change [%]")
    ax1.axvline(0.0, color="#111827", lw=1.0)
    ax1.axhline(1.5, color="#9ca3af", lw=0.9, ls="--")

    for i, (k, _) in enumerate(items):
        val = max(g_s8[i], g_om[i])
        pos = max(val, 0.0) + 1.2
        ax1.text(pos, y[i], f"S₈:{g_s8[i]:+.1f}%, Ωₘ:{g_om[i]:+.1f}%", va="center", ha="left", fontsize=8.3)

    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl in items])
    ax1.set_xlabel("Tightening (+) or degradation (−) vs full baseline [%]")
    ax1.set_xlim(-22, max(max(g_s8), max(g_om)) + 42)
    ax1.set_title("Systematics budget, all three surveys with LSx + MagLim z>0.55")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.6)
    ax1.grid(axis="x", alpha=0.25)

    # Right panel: FoM multiplier
    cols = ["#0f766e" if r >= 1.0 else "#b91c1c" for r in fom_r]
    ax2.barh(y, fom_r, height=0.55, color=cols, alpha=0.85)
    ax2.axvline(1.0, color="#111827", lw=1.0, ls="-")
    ax2.axhline(1.5, color="#9ca3af", lw=0.9, ls="--")
    for i, r in enumerate(fom_r):
        ax2.text(r + 0.05, y[i], f"×{r:.2f}", va="center", fontsize=8.8, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.set_xlabel(r"$\mathrm{FoM}_{S_8,\Omega_m}$ ratio vs baseline")
    ax2.set_xlim(0.0, max(fom_r) * 1.22)
    ax2.set_title("Figure-of-Merit gain when fixing each systematic")
    ax2.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_systematics_budget.png")
    plt.close(fig)


def fig4_w0wa(w0wa: dict) -> None:
    """2-panel (w0, wa) 68% CL forecast: standalone 3x2pt (left) and + Planck early-universe prior (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.7), sharey=True)
    specs = [
        ("unions_lsx", "UNIONS v2 + LSx 3×2pt", PALETTE["unions"], ":", 1.8, 0.0),
        ("des_3x2", "DES Y6 3×2pt (MagLim++)", PALETTE["des"], "--", 1.8, 0.06),
        ("des_lsx", "DES Y6 + LSx 3×2pt", "#b91c1c", "-.", 1.8, 0.05),
        ("unions_des_lsx", "UNIONS + DES + LSx", PALETTE["pair"], "-", 1.9, 0.08),
        ("full_3x2", "UNIONS + DES + DECADE + LSx", PALETTE["full"], "-", 2.4, 0.16),
        ("full_3x2_ml", "… + MagLim z > 0.55", "#00b894", "-", 2.0, 0.0),
    ]

    for ax, mode, title in [
        (axes[0], "standalone", r"$w_0$–$w_a$ standalone (3×2pt only)"),
        (axes[1], "with_planck_early_prior", r"$w_0$–$w_a$ with Planck early-universe prior"),
    ]:
        data = w0wa[mode]
        for key, lbl, col, ls, lw, alpha in specs:
            c = data[key]
            cov_w = np.array(c["cov_w0_wa"])
            lbl_full = f"{lbl} (FoM={c['FoM_DETF']:.1f})"
            if alpha > 0:
                _plot_ellipse(ax, -1.0, 0.0, cov_w, nsigma=1.0, facecolor=col, edgecolor="none", alpha=alpha)
            _plot_ellipse(ax, -1.0, 0.0, cov_w, nsigma=1.0, facecolor="none", edgecolor=col, ls=ls, lw=lw, label=lbl_full)
        ax.plot(-1.0, 0.0, "+", color="#111827", ms=8, mew=1.5)
        ax.set_xlabel(r"$w_0$")
        ax.set_title(title)
        ax.set_xlim(-1.95, -0.05)
        ax.set_ylim(-2.1, 2.1)
        ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.2)
        ax.grid(alpha=0.25)

    axes[0].set_ylabel(r"$w_a$")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_w0wa_forecast.png")
    plt.close(fig)


def main() -> None:
    assump = json.loads((RES_DIR / "survey_assumptions.json").read_text())
    lcdm = json.loads((RES_DIR / "lcdm_forecasts.json").read_text())
    w0wa = json.loads((RES_DIR / "w0wa_forecasts.json").read_text())
    fig_lens_samples(lcdm)
    fig_unions_maglim()
    fig1_surveys_and_nz(assump)
    fig2_constraints_ladder(lcdm)
    fig3_systematics_budget(lcdm)
    fig4_w0wa(w0wa)
    print("Wrote 6 figures to", FIG_DIR)


if __name__ == "__main__":
    main()
