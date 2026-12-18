#!/usr/bin/env python3
"""Generate 2 publication-grade figures for River 4 Wave 13:
  1. /project/6001537/cmurray/holiday_watershed/figures/r4_w13_scale_split_footprint_and_dr1_purity.png
  2. /project/6001537/cmurray/holiday_watershed/figures/r4_w13_desi_nz_width_and_gate_closure.png

HARD BLINDING WALL:
  - Strictly zero-centered (Delta Omega_m, Delta S_8) only; carries blind stamp
    `unions-r4-3x2pt-v1:b82796449dfc760e`.
  - Strictly Euclid DR1-only (north_h225, ZERO Q1).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np

R4_DATA = Path("/project/6001537/cmurray/holiday_watershed/river4/data")
R4_CHAINS = Path("/project/6001537/cmurray/holiday_watershed/river4/chains")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _cov_ellipse(ax, samples: np.ndarray, color: str, label: str, ls: str = "-", lw: float = 2.0, alpha_fill: float = 0.14) -> None:
    mean = np.mean(samples, axis=0)
    cov = np.cov(samples.T)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    # 68% 2D contour: sqrt(2.2957)
    for scale, af, lbl in [(np.sqrt(2.2957), alpha_fill, label)]:
        w, h = 2.0 * scale * np.sqrt(np.maximum(vals, 1e-18))
        ell = Ellipse(xy=mean, width=w, height=h, angle=angle, edgecolor=color, facecolor=color,
                      alpha=af, lw=lw, ls=ls)
        ax.add_patch(ell)
        ell_edge = Ellipse(xy=mean, width=w, height=h, angle=angle, edgecolor=color, facecolor="none",
                           lw=lw, ls=ls, label=lbl)
        ax.add_patch(ell_edge)
    ax.plot(mean[0], mean[1], marker="o", color=color, ms=4.5)


def make_fig1(scale_d: dict, cat_d: dict) -> Path:
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
    })
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=200)

    # Panel A: Angular-Scale R-Band X_lens Decomposition
    ax = axes[0]
    rb = scale_d["rband_xlens"]["dz_only"]
    bands = ["R_6_15", "R_15_40", "R_40_100"]
    x_pos = np.array([0.0, 1.0, 2.0])
    x_labels = ["[6–15]\nMpc/h", "[15–40]\nMpc/h", "[40–100]\nMpc/h"]

    series = [
        ("Global X_lens", [rb[b]["global"]["params"]["X_lens"] for b in bands], "#1b4965", "o", -0.14),
        ("L2 (z=0.36–0.52)", [rb[b]["per_bin"]["params"]["X_lens_fr_1"] for b in bands], "#c1121f", "s", 0.0),
        ("L3 (z=0.52–0.68)", [rb[b]["per_bin"]["params"]["X_lens_fr_2"] for b in bands], "#e07a5f", "D", +0.14),
    ]
    ax.axhline(1.0, color="k", ls="--", lw=1.1, alpha=0.7, label="Unity (X_lens = 1)")
    ax.axhspan(0.75, 0.85, color="#c1121f", alpha=0.07)
    for lbl, pts, col, mk, dx in series:
        y = [p["mean"] for p in pts]
        ye = [p["std"] for p in pts]
        ax.errorbar(x_pos + dx, y, yerr=ye, fmt=f"{mk}-", color=col, lw=1.8, ms=6, capsize=3.5, label=lbl)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    ax.set_ylim(0.55, 1.24)
    ax.set_ylabel(r"$X_{\rm lens} = b_{\gamma_t} / b_w$ (fixed $\sigma_{z,L}=1$)")
    ax.set_title("A · Monotonic Scale-Dependent $X_{\\rm lens}(R)$ Drop")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    # Compact theta_max ladder callout
    tl = scale_d["theta_max_w_ladder"]
    note = (
        r"$\theta_{\max,w}$ ladder (Global $X_{\rm lens}$):" "\n"
        f"100': {tl['tmax_100']['global']['params']['X_lens']['mean']:.3f}±{tl['tmax_100']['global']['params']['X_lens']['std']:.3f}\n"
        f" 60': {tl['tmax_60']['global']['params']['X_lens']['mean']:.3f}±{tl['tmax_60']['global']['params']['X_lens']['std']:.3f}\n"
        f" 40': {tl['tmax_40']['global']['params']['X_lens']['mean']:.3f}±{tl['tmax_40']['global']['params']['X_lens']['std']:.3f}"
    )
    ax.text(0.03, 0.04, note, transform=ax.transAxes, fontsize=7.6, family="monospace",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc", alpha=0.92))

    # Panel B: Sky-Footprint Splits Heatmap (20'-100') across L1-L4
    ax = axes[1]
    splits = [
        ("north_vs_south", "North vs South"),
        ("deep_vs_shallow", "Deep vs Shallow"),
        ("high_vs_low_galb", "High vs Low |b|"),
        ("low_vs_high_stardens", "Low vs High Stars"),
        ("interior_vs_boundary", "Interior vs Edge"),
        ("east_vs_west", "East vs West"),
        ("low_vs_high_ebv", "Low vs High E(B-V)"),
        ("good_vs_poor_seeing", "Good vs Poor IQ"),
    ]
    mat = np.zeros((len(splits), 4), dtype=np.float64)
    for r_i, (sk, _) in enumerate(splits):
        for c_i in range(4):
            mat[r_i, c_i] = 100.0 * float(cat_d["footprint_splits"][sk]["bins"][f"L{c_i+1}"]["rel_diff_20_100"])

    im = ax.imshow(mat, cmap="RdBu_r", vmin=-40.0, vmax=40.0, aspect="auto")
    ax.set_xticks(range(4))
    ax.set_xticklabels(["L1", "L2", "L3", "L4"])
    ax.set_yticks(range(len(splits)))
    ax.set_yticklabels([s[1] for s in splits])
    for r_i in range(len(splits)):
        for c_i in range(4):
            val = mat[r_i, c_i]
            tc = "white" if abs(val) > 22 else "black"
            ax.text(c_i, r_i, f"{val:+.0f}%", ha="center", va="center", color=tc, fontsize=8.3,
                    fontweight="bold" if abs(val) >= 18 else "normal")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label(r"$(w_A - w_B)/w_{\rm full}$ [20'–100'] (%)")
    ax.set_title(r"B · Post-$w_{\rm sys}$ Footprint Splits ($L2$–$L3$ Anomaly)")

    # Panel C: Euclid DR1 Purity (Ruled Out) & 4000A Break Colour Locus
    ax = axes[2]
    bins_5 = ["L1", "L2", "L3", "L4", "L5"]
    x5 = np.arange(5)
    ep = cat_d["euclid_dr1_purity"]["bins"]
    f_star_pct = [100.0 * ep[b]["f_star_pt50"] for b in bins_5]
    f_blend_pct = [100.0 * ep[b]["f_blend_2arcsec"] for b in bins_5]
    gr_med = [ep[b]["colour_locus"]["g_minus_r_med"] for b in bins_5]
    ri_med = [ep[b]["colour_locus"]["r_minus_i_med"] for b in bins_5]

    bars = ax.bar(x5 - 0.18, f_star_pct, width=0.34, color="#2a9d8f", label=r"Euclid DR1 $f_{\rm star}$ (%)")
    ax.bar(x5 + 0.18, f_blend_pct, width=0.34, color="#457b9d", alpha=0.75, label=r"DR1 $<2''$ blend (%)")
    ax.set_xticks(x5)
    ax.set_xticklabels(bins_5)
    ax.set_ylabel("Euclid DR1 Contamination / Blend (%)")
    ax.set_ylim(0.0, 14.5)
    ax.grid(axis="y", alpha=0.25)

    ax2 = ax.twinx()
    ax2.plot(x5, gr_med, "o-", color="#c1121f", lw=2.0, ms=6.5, label=r"Median $g-r$ (4000Å break)")
    ax2.plot(x5, ri_med, "s--", color="#e07a5f", lw=1.6, ms=5.5, label=r"Median $r-i$")
    ax2.set_ylabel("UNIONS Median Colour (mag)", color="#c1121f")
    ax2.set_ylim(0.0, 1.55)
    ax2.tick_params(axis="y", labelcolor="#c1121f")

    # Combined legend
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.5, frameon=True, framealpha=0.92)
    ax.set_title("C · Euclid DR1 Purity (0.03–0.16% Stars) & Colour Locus")
    ax.text(0.97, 0.97, "DR1 clustered stars:\nX_lens_pred = 1.00000\n(all 5 bins, ZERO Q1)",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.3", fc="#eefaf8", ec="#2a9d8f", alpha=0.92))

    fig.suptitle(
        "River 4 Wave 13 · frostz L2–L3 X_lens < 1 Forensics: Scale Dependence, Footprint Splits & Euclid DR1 Purity "
        f"(Blind: {scale_d['blind_id']}:{scale_d['blind_sha256']})",
        fontsize=11.0, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_p = FIG_DIR / "r4_w13_scale_split_footprint_and_dr1_purity.png"
    fig.savefig(out_p, dpi=200)
    plt.close(fig)
    return out_p


def make_fig2(scale_d: dict, cat_d: dict, gate_d: dict, chains_npz: dict) -> Path:
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
    })
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2), dpi=200)

    # Panel A: DESI DR1 n_L(z) Width Prediction vs Observed X_lens(L1..L5)
    ax = axes[0]
    bins_5 = ["L1", "L2", "L3", "L4", "L5"]
    x5 = np.arange(5)
    # Observed Wave 12 HMC per-bin X_lens (from Wave 12 fiber / ref_xlens_perbin_dz_stretch)
    w12_obs_m = [0.963, 0.764, 0.788, 0.930, 1.029]
    w12_obs_e = [0.099, 0.061, 0.086, 0.177, 0.290]

    dw = cat_d["desi_nz_width_audit"]["bins"]
    xl_wz = [dw[b]["ratios"]["xlens_pred_wz_vs_som_full"] for b in bins_5]
    xl_sp = [dw[b]["ratios"]["xlens_pred_desi_spec"] for b in bins_5]
    xl_spdeep = [dw[b]["ratios"]["xlens_pred_spec_npz_deep"] for b in bins_5[:4]]

    ax.axhline(1.0, color="k", ls="--", lw=1.1, alpha=0.7)
    ax.errorbar(x5 - 0.12, w12_obs_m, yerr=w12_obs_e, fmt="o", color="#c1121f", ms=7, lw=2.0, capsize=4,
                label="Observed 3×2pt $X_{\\rm lens}$ (Wave 12 HMC)")
    ax.plot(x5 + 0.06, xl_wz, "s-", color="#1b4965", ms=6.5, lw=1.8, label=r"DESI DR1 $w_z$ pred $\sqrt{W_{\rm eff,wz}/W_{\rm eff,SOM}}$")
    ax.plot(x5 + 0.16, xl_sp, "^--", color="#2a9d8f", ms=6.5, lw=1.6, label=r"DESI DR1 spec-$z$ pred (443k matches)")
    ax.plot(x5[:4] + 0.24, xl_spdeep, "D:", color="#e07a5f", ms=5.5, lw=1.4, label=r"UNIONS `spec.npz` deep val pred")

    ax.set_xticks(x5)
    ax.set_xticklabels(bins_5)
    ax.set_ylim(0.60, 1.32)
    ax.set_ylabel(r"$X_{\rm lens}$ (Observed vs $n_L(z)$-Width Predicted)")
    ax.set_title(r"A · DESI DR1 $n_L(z)$ Width Explains ~6% in L3, 0% in L2")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.5)

    # Panel B: Blinded Zero-Centered (Delta Omega_m, Delta S_8) Contours Across Gate Options
    ax = axes[1]
    contour_specs = [
        ("cs_prod_dcosmo", "#6c757d", "CS only (prod)", ":", 1.8, 0.08),
        ("three2pt_prod_dcosmo", "#1b4965", "Opt 0: 5-bin X_lens=1 (ref)", "-", 2.2, 0.14),
        ("three2pt_desi_nz_xl1_dcosmo", "#e9c46a", "Opt A: DESI n(z) width, X_lens=1", "--", 1.8, 0.10),
        ("three2pt_xlens_global_dcosmo", "#2a9d8f", "Opt B1: Global X_lens (rec.)", "-", 2.2, 0.14),
        ("three2pt_xlens_l2l3_dcosmo", "#e07a5f", "Opt B2: X_lens(L2,L3) only", "-.", 2.0, 0.12),
        ("three2pt_drop_l2l3_dcosmo", "#9b5de5", "Opt C: L1+L4+L5 fallback", "--", 1.9, 0.10),
    ]
    ax.axhline(0.0, color="k", lw=0.7, alpha=0.4)
    ax.axvline(0.0, color="k", lw=0.7, alpha=0.4)
    for key, col, lbl, ls, lw, af in contour_specs:
        if key in chains_npz:
            _cov_ellipse(ax, chains_npz[key], col, lbl, ls=ls, lw=lw, alpha_fill=af)
    ax.set_xlabel(r"$\Delta \Omega_m$ (zero-centered at `three2pt_prod`)")
    ax.set_ylabel(r"$\Delta S_8$ (zero-centered at `three2pt_prod`)")
    ax.set_title("B · Blinded Pre-Unblinding Gate Posteriors (68% CL)")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", frameon=True, framealpha=0.90, fontsize=7.4)

    # Panel C: Decision Table — FoM Retention & CS vs 2x2pt Tension
    ax = axes[2]
    dt = gate_d["decision_table"]
    opts = [
        ("Opt 0\n(Base\nX=1)", dt["option_0_baseline_5bin_xl1"]["fom"], 3.32, "#c1121f"),
        ("Opt A\n(DESI\nX=1)", dt["option_a_desi_nz_xl1"]["fom"], dt["option_a_desi_nz_xl1"]["cs_vs_2x2pt"]["sigma_2d_indep"], "#e9c46a"),
        ("Opt B1\n(Global\nX_lens)", dt["option_b1_xlens_global"]["fom"], dt["option_b1_xlens_global"]["cs_vs_2x2pt"]["sigma_2d_indep"], "#2a9d8f"),
        ("Opt B2\n(L2–L3\nX_lens)", dt["option_b2_xlens_l2l3"]["fom"], dt["option_b2_xlens_l2l3"]["cs_vs_2x2pt"]["sigma_2d_indep"], "#e07a5f"),
        ("Opt C\n(L1+L4\n+L5)", dt["option_c_drop_l2l3"]["fom"], dt["option_c_drop_l2l3"]["cs_vs_2x2pt"]["sigma_2d_indep"], "#9b5de5"),
    ]
    xo = np.arange(len(opts))
    foms = [o[1] for o in opts]
    tens = [o[2] for o in opts]
    cols = [o[3] for o in opts]

    ax.bar(xo - 0.18, foms, width=0.35, color=cols, alpha=0.85, label="3×2pt FoM")
    for i, f in enumerate(foms):
        ax.text(i - 0.18, f + 90, f"{f:.0f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(xo)
    ax.set_xticklabels([o[0] for o in opts], fontsize=8.0)
    ax.set_ylabel("3×2pt $(S_8, \\Omega_m)$ FoM")
    ax.set_ylim(0, max(foms) * 1.25)
    ax.grid(axis="y", alpha=0.25)

    ax2 = ax.twinx()
    ax2.plot(xo + 0.18, tens, "D-", color="#1b4965", lw=2.0, ms=7.0, label=r"CS vs 2×2pt tension ($\sigma$)")
    ax2.axhline(2.0, color="#c1121f", ls=":", lw=1.2, alpha=0.8, label=r"$2\sigma$ consistency gate")
    for i, t in enumerate(tens):
        ax2.text(i + 0.18, t + 0.16, f"{t:.2f}σ", ha="center", va="bottom", fontsize=7.6, color="#1b4965", fontweight="bold")
    ax2.set_ylabel(r"CS vs 2×2pt Tension ($\sigma$)", color="#1b4965")
    ax2.set_ylim(0.0, 4.4)
    ax2.tick_params(axis="y", labelcolor="#1b4965")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.4, frameon=True, framealpha=0.92)
    ax.set_title("C · Pre-Unblinding Gate Decision Scorecard")

    fig.suptitle(
        "River 4 Wave 13 · DESI DR1 n_L(z) Width Closure & Blinded Pre-Unblinding Gate Comparison "
        f"(Blind: {gate_d['blind_id']}:{gate_d['blind_sha256']})",
        fontsize=11.0, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_p = FIG_DIR / "r4_w13_desi_nz_width_and_gate_closure.png"
    fig.savefig(out_p, dpi=200)
    plt.close(fig)
    return out_p


def main() -> None:
    scale_d = json.loads((R4_DATA / "wave13_scale_split_forensics.json").read_text())
    cat_d = json.loads((R4_DATA / "wave13_catalogue_forensics.json").read_text())
    gate_d = json.loads((R4_DATA / "wave13_mitigation_and_gate_closure.json").read_text())
    chains_npz = dict(np.load(R4_CHAINS / "wave13_gate_closure_chains_zero_centered.npz"))

    p1 = make_fig1(scale_d, cat_d)
    p2 = make_fig2(scale_d, cat_d, gate_d, chains_npz)
    print(f"Wrote {p1} and {p2}")


if __name__ == "__main__":
    main()
