"""Generate publication-grade diagnostic figures for the joint 3x2pt n(z) calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Clean, colorblind-safe Okabe-Ito inspired scientific palette
C_PRIOR = "#566573"
C_WZ = "#E67E22"
C_COMB = "#1F618D"
C_MAG = "#8E44AD"
C_ALT = "#16A085"
C_RED = "#C0392B"
TRACER_COLORS = {
    "BGS_BRIGHT": "#2E86C1",
    "LRG": "#D35400",
    "ELG_LOPnotqso": "#27AE60",
    "QSO": "#7D3C98",
}


def _style():
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 160,
        }
    )


def fig_joint_nz_curves(curves: dict, report: dict, out_path: Path) -> None:
    """9-panel overview: 5 LSx lens bins (top) + 4 UNIONS source bins (bottom), prior vs WZ vs combined."""
    z = curves["z_grid"]
    z_mid = curves["z_mid"]
    tracers = curves["tracer"]
    samples = curves["samples"].tolist()
    nb = curves["nb"]
    nb_err = curves["nb_err"]
    prior_nz = curves["prior_nz"]
    post_nz = curves["posterior_nz"]
    wz_nz = curves["wz_only_nz"]
    nb_mag = curves["nb_mag_only_all"]
    b0 = curves["b0_mean"]
    alpha = curves["alpha_mean"]

    fig = plt.figure(figsize=(15.5, 8.8))
    gs = fig.add_gridspec(2, 10, hspace=0.38, wspace=0.28)

    # Top row: 5 lens bins (each spans 2 columns)
    for k in range(5):
        ax = fig.add_subplot(gs[0, 2 * k : 2 * k + 2])
        idx = samples.index(f"g{k}")
        zp = float(np.trapezoid(post_nz[idx] * z, z))
        scale = b0[idx] * ((1.0 + z_mid) / (1.0 + zp)) ** alpha[idx]
        # Plot magnification-subtracted clustering points divided by best-fit bias
        y_pts = (nb[idx] - nb_mag[idx]) / np.maximum(scale, 1e-6)
        y_err = nb_err[idx] / np.maximum(scale, 1e-6)
        m_z = (z_mid >= max(0.0, 0.05 + 0.1 * k - 0.14)) & (
            z_mid <= 0.15 + 0.1 * k + 0.16
        )
        for tr_name, col in TRACER_COLORS.items():
            mt = m_z & (tracers == tr_name)
            if np.any(mt):
                ax.errorbar(
                    z_mid[mt],
                    y_pts[mt],
                    yerr=y_err[mt],
                    fmt="o",
                    ms=3.5,
                    lw=1.0,
                    color=col,
                    alpha=0.85,
                    label=tr_name if k == 0 else None,
                )
        ax.plot(
            z,
            prior_nz[idx],
            "--",
            color=C_PRIOR,
            lw=1.4,
            label="Photo-z stack" if k == 0 else None,
        )
        ax.plot(
            z, wz_nz[idx], ":", color=C_WZ, lw=1.7, label="WZ only" if k == 0 else None
        )
        ax.plot(
            z,
            post_nz[idx],
            "-",
            color=C_COMB,
            lw=2.2,
            label="Combined" if k == 0 else None,
        )
        pr = report["priors"]["lenses"][f"g{k}"]
        ax.set_title(
            f"LSx L{k + 1} (g{k})\n"
            f"$\\langle z \\rangle = {pr['mean_z']:.3f} \\pm {pr['delta_z_G']['scale']:.3f}$"
        )
        ax.set_xlim(max(0.0, 0.05 + 0.1 * k - 0.15), 0.15 + 0.1 * k + 0.18)
        ax.set_ylim(-1.2, max(float(post_nz[idx].max()) * 1.28, 8.0))
        ax.axhline(0.0, color="#CBD5E1", lw=0.8)
        ax.set_xlabel("$z$")
        if k == 0:
            ax.set_ylabel("$n(z)$ [norm.]")
            ax.legend(frameon=False, loc="upper right", fontsize=7.5)

    # Bottom row: 4 source bins (shifted across 10 columns, centered: cols 0..2.5 etc via GridSpec)
    gs_bot = gs[1, :].subgridspec(1, 4, wspace=0.25)
    for k in range(4):
        ax = fig.add_subplot(gs_bot[0, k])
        idx = samples.index(f"l{k}")
        zp = float(np.trapezoid(post_nz[idx] * z, z))
        scale = b0[idx] * ((1.0 + z_mid) / (1.0 + zp)) ** alpha[idx]
        y_pts = (nb[idx] - nb_mag[idx]) / np.maximum(scale, 1e-6)
        y_err = nb_err[idx] / np.maximum(scale, 1e-6)
        m_z = z_mid <= (1.5 if k < 3 else 2.6)
        for tr_name, col in TRACER_COLORS.items():
            mt = m_z & (tracers == tr_name)
            if np.any(mt):
                ax.errorbar(
                    z_mid[mt],
                    y_pts[mt],
                    yerr=y_err[mt],
                    fmt="o",
                    ms=3.5,
                    lw=1.0,
                    color=col,
                    alpha=0.85,
                    label=tr_name if k == 3 else None,
                )
        ax.plot(
            z,
            prior_nz[idx],
            "--",
            color=C_PRIOR,
            lw=1.5,
            label="SOM prior" if k == 0 else None,
        )
        ax.plot(
            z, wz_nz[idx], ":", color=C_WZ, lw=1.8, label="WZ only" if k == 0 else None
        )
        ax.plot(
            z,
            post_nz[idx],
            "-",
            color=C_COMB,
            lw=2.3,
            label="SOM + WZ" if k == 0 else None,
        )
        # Overlay magnification contribution (scaled by b0) to visualize its amplitude
        ax.plot(
            z_mid[m_z],
            nb_mag[idx][m_z] / np.maximum(scale[m_z], 1e-6),
            "-.",
            color=C_MAG,
            lw=1.1,
            alpha=0.75,
            label="Mag. term" if k == 0 else None,
        )
        pr = report["priors"]["sources"][f"l{k}"]
        ax.set_title(
            f"UNIONS Source Bin {k + 1} (l{k})\n"
            f"$\\langle z \\rangle = {pr['mean_z']:.3f} \\pm {pr['delta_z_L']['scale']:.3f}$ "
            f"(SOM {pr['mean_z_som']:.3f})"
        )
        ax.set_xlim(0.0, 1.55 if k < 3 else 2.55)
        ax.set_ylim(-0.6, max(float(post_nz[idx].max()) * 1.32, 2.2))
        ax.axhline(0.0, color="#CBD5E1", lw=0.8)
        ax.set_xlabel("$z$")
        if k == 0:
            ax.set_ylabel("$n(z)$ [norm.]")
            ax.legend(frameon=False, loc="upper right", fontsize=7.5)
        elif k == 3:
            ax.legend(frameon=False, loc="upper right", fontsize=7.5)

    fig.suptitle(
        "Joint 3×2pt Redshift Calibration: LSx v0.92 Lenses (L1–L5) & UNIONS v2 Sources (l0–l3) × DESI DR1",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig_bias_mag_and_delta_z(curves: dict, report: dict, out_path: Path) -> None:
    """3-panel diagnostic: (a) Delta <z> SOM vs WZ vs Combined, (b) bias evolution alpha posteriors & DESI b_r(z), (c) joint cross-bin correlation matrix."""
    fig, axes = plt.subplots(
        1, 3, figsize=(16.0, 4.9), gridspec_kw={"width_ratios": [1.25, 1.1, 1.0]}
    )

    # Panel A: Prior vs WZ-only vs Combined Delta <z> relative to Combined
    ax = axes[0]
    agr = report["agreement"]
    labels = [r["field"] for r in agr]
    y_pos = np.arange(len(labels))
    comb_z = np.array([r["combined_mean_z"] for r in agr])
    comb_e = np.array([r["combined_std"] for r in agr])
    prior_z = np.array([r["prior_mean_z"] for r in agr])
    prior_e = np.array([r["prior_std"] for r in agr])
    wz_z = np.array([r["wz_mean_z"] for r in agr])
    wz_e = np.array([r["wz_std"] for r in agr])

    ax.axvline(0.0, color="#94A3B8", lw=1.0, ls="--")
    ax.errorbar(
        prior_z - comb_z,
        y_pos + 0.18,
        xerr=prior_e,
        fmt="s",
        color=C_PRIOR,
        ms=5,
        label="Prior (SOM / photo-z)",
    )
    ax.errorbar(
        wz_z - comb_z,
        y_pos - 0.18,
        xerr=wz_e,
        fmt="^",
        color=C_WZ,
        ms=5.5,
        label="DESI WZ only",
    )
    ax.errorbar(
        np.zeros_like(comb_z),
        y_pos,
        xerr=comb_e,
        fmt="o",
        color=C_COMB,
        ms=5.5,
        lw=1.8,
        label="Combined posterior",
    )
    # Also overlay analytic Gaussian SOM+WZ fusion for source bins l0..l3
    gf_x, gf_e, gf_y = [], [], []
    for k in range(4):
        gf = report["priors"]["sources"][f"l{k}"].get("gaussian_fusion")
        if gf:
            gf_x.append(gf["mean_z"] - comb_z[5 + k])
            gf_e.append(gf["mean_z_std"])
            gf_y.append(5 + k - 0.34)
    if gf_x:
        ax.errorbar(
            gf_x,
            gf_y,
            xerr=gf_e,
            fmt="D",
            color=C_ALT,
            ms=4.5,
            lw=1.2,
            label="Gaussian SOM+WZ fusion",
        )
    ax.axhline(4.5, color="#CBD5E1", lw=1.0, ls=":")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(
        [
            f"L{i + 1} ({lbl})" if i < 5 else f"S{i - 4} ({lbl})"
            for i, lbl in enumerate(labels)
        ]
    )
    ax.set_xlabel("$\\langle z \\rangle - \\langle z \\rangle_{\\mathrm{combined}}$")
    ax.set_title("(a) Prior vs WZ-only vs Combined $\\langle z \\rangle$")
    ax.set_xlim(-0.08, 0.08)
    ax.legend(frameon=False, loc="lower left", fontsize=8)

    # Panel B: DESI reference bias b_r(z) + source bias evolution alpha posteriors inset
    ax = axes[1]
    z_mid = curves["z_mid"]
    b_r = curves["b_r"]
    b_r_err = curves["b_r_err"]
    tracers = curves["tracer"]
    for tr_name, col in TRACER_COLORS.items():
        m = tracers == tr_name
        if np.any(m):
            ax.errorbar(
                z_mid[m],
                b_r[m],
                yerr=b_r_err[m],
                fmt="o-",
                ms=4,
                lw=1.2,
                color=col,
                label=tr_name,
            )
    ax.set_xlabel("Reference redshift $z$")
    ax.set_ylabel("Reference bias $b_r(z)$ from $w_{rr}$")
    ax.set_title("(b) DESI DR1 Reference Bias $b_r(z)$ (1.5–5 Mpc/$h$)")
    ax.set_ylim(0.5, 4.2)
    ax.legend(frameon=False, loc="upper left", fontsize=8)

    # Panel C: Joint 9x9 cross-bin <z> correlation matrix (g0..g4, l0..l3)
    ax = axes[2]
    corr = np.asarray(report["priors"]["joint_mean_z_corr"])
    im = ax.imshow(corr, vmin=-1.0, vmax=1.0, cmap="RdBu_r", origin="upper")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.axhline(4.5, color="k", lw=1.0)
    ax.axvline(4.5, color="k", lw=1.0)
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = corr[i, j]
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=6.5,
                color="white" if abs(val) > 0.55 else "black",
            )
    fig.colorbar(
        im, ax=ax, fraction=0.046, pad=0.04, label="Corr($\\Delta z_i, \\Delta z_j$)"
    )
    ax.set_title("(c) Joint 3×2pt $\\Delta z$ Correlation Matrix")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig_stability_and_systematics(report: dict, out_path: Path) -> None:
    """3-panel stability suite: (a) Physical scale cuts r_p, (b) Magnification & bias-slope priors, (c) Sky splits (N/S, Seeing, Depth)."""
    fields = report["priors"]["fields"]
    fid = np.asarray(report["priors"]["joint_mean_z"])
    fid_wz = np.array([r["wz_mean_z"] for r in report["agreement"]])
    fid_e = np.asarray(report["priors"]["joint_mean_z_std"])
    y_pos = np.arange(len(fields))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), sharey=True)

    # Panel A: Scale-range stability (WZ-only shift relative to fiducial 1.5-5 Mpc/h)
    ax = axes[0]
    scales = report["scale_stability"]
    scale_styles = [
        ("small_0p45_1p5", "0.45–1.5 Mpc/h", "#C0392B", "v", -0.22),
        ("fiducial_1p5_5p0", "1.5–5.0 Mpc/h (fid)", C_COMB, "o", 0.0),
        ("mid_2p2_7p5", "2.2–7.5 Mpc/h", "#16A085", "s", +0.14),
        ("large_5p0_16p7", "5.0–16.7 Mpc/h", "#8E44AD", "^", +0.28),
    ]
    ax.axvline(0.0, color="#94A3B8", ls="--", lw=1.0)
    for k in range(len(fields)):
        ax.axvspan(
            -fid_e[k],
            fid_e[k],
            ymin=max(0, (k - 0.4) / len(fields)),
            ymax=min(1, (k + 0.4) / len(fields)),
            color="#EBF5FB",
            alpha=0.5,
        )
    for key, lbl, col, mk, dy in scale_styles:
        if key not in scales:
            continue
        vals = np.asarray(scales[key]["wz_only_mean_z"]) - fid_wz
        errs = np.asarray(scales[key]["wz_only_std"])
        ax.errorbar(
            vals, y_pos + dy, xerr=errs, fmt=mk, color=col, ms=4.5, lw=1.1, label=lbl
        )
    ax.axhline(4.5, color="#CBD5E1", lw=1.0, ls=":")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(
        [
            f"L{i + 1} ({f})" if i < 5 else f"S{i - 4} ({f})"
            for i, f in enumerate(fields)
        ]
    )
    ax.set_xlabel("$\\Delta \\langle z \\rangle_{\\mathrm{WZ}}$ vs 1.5–5 Mpc/$h$")
    ax.set_xlim(-0.075, 0.075)
    ax.set_title("(a) Physical Scale-Range Stability ($r_p$)")
    ax.legend(frameon=False, loc="lower left", fontsize=7.5)

    # Panel B: Magnification & bias-evolution prior sensitivity (combined shift vs fiducial)
    ax = axes[1]
    sens = report["systematic_sensitivity"]
    sens_styles = [
        ("no_magnification", "Mag OFF ($c_u=c_r=0$)", C_RED, "x", -0.24),
        ("mag_2x", "Mag $2\\times$", C_MAG, "+", -0.12),
        ("alpha_fixed_0", "Fixed $\\alpha = 0$", C_WZ, "s", 0.0),
        (
            "alpha_tight_1_0p5",
            "$\\alpha \\sim \\mathcal{N}(1, 0.5)$",
            C_ALT,
            "d",
            +0.12,
        ),
        ("alpha_wide_0_2", "$\\alpha \\sim \\mathcal{N}(0, 2)$", "#2C3E50", "^", +0.24),
    ]
    ax.axvline(0.0, color="#94A3B8", ls="--", lw=1.0)
    for key, lbl, col, mk, dy in sens_styles:
        if key not in sens:
            continue
        vals = np.asarray(sens[key]["mean_z"]) - fid
        ax.plot(vals, y_pos + dy, mk, color=col, ms=6.0, label=lbl)
    # Also show LRG-to-0.80 vs LRG-to-1.10 and veto-safe ELG scale cut shifts!
    lt = report.get("lrg_transition", {})
    if "lrg_to_0p80_wz_only" in lt:
        d_lrg = np.asarray(lt["lrg_to_0p80_wz_only"]) - np.asarray(
            lt["lrg_to_1p10_wz_only"]
        )
        ax.plot(
            d_lrg,
            y_pos + 0.30,
            "P",
            color="#7F8C8D",
            ms=5.5,
            label="LRG<0.8 + ELG≥0.8 (WZ)",
        )
    if "elg_veto_safe_combined" in lt:
        d_vs = np.asarray(lt["elg_veto_safe_combined"]) - fid
        ax.plot(
            d_vs,
            y_pos - 0.32,
            "*",
            color="#27AE60",
            ms=7.0,
            label="Veto-safe ELG (2.5–10 Mpc/h)",
        )
    ax.axhline(4.5, color="#CBD5E1", lw=1.0, ls=":")
    ax.set_xlabel("$\\Delta \\langle z \\rangle_{\\mathrm{combined}}$ vs fiducial")
    ax.set_xlim(-0.045, 0.045)
    ax.set_title("(b) Magnification & Bias-Slope Sensitivity")
    ax.legend(frameon=False, loc="lower left", fontsize=7.5)

    # Panel C: Sky splits (North vs South, Sharp vs Broad seeing, Deep vs Shallow 5-band)
    ax = axes[2]
    splits = report.get("sky_splits", {})
    pairs = [
        ("north", "south", "North − South (DR9N−DR10S)", C_COMB, "o", -0.20),
        (
            "sharp_seeing",
            "broad_seeing",
            "Sharp − Broad seeing ($\\langle w \\rangle$)",
            C_ALT,
            "s",
            0.0,
        ),
        (
            "deep_5band",
            "shallow_5band",
            "Deep − Shallow (5-band comp.)",
            C_WZ,
            "^",
            +0.20,
        ),
    ]
    ax.axvline(0.0, color="#94A3B8", ls="--", lw=1.0)
    for a_k, b_k, lbl, col, mk, dy in pairs:
        if (
            a_k in splits
            and b_k in splits
            and "wz_only_mean_z" in splits[a_k]
            and "wz_only_mean_z" in splits[b_k]
        ):
            da = np.asarray(splits[a_k]["wz_only_mean_z"])
            db = np.asarray(splits[b_k]["wz_only_mean_z"])
            ea = np.asarray(splits[a_k]["wz_only_std"])
            eb = np.asarray(splits[b_k]["wz_only_std"])
            ax.errorbar(
                da - db,
                y_pos + dy,
                xerr=np.hypot(ea, eb),
                fmt=mk,
                color=col,
                ms=5,
                lw=1.1,
                label=lbl,
            )
    ax.axhline(4.5, color="#CBD5E1", lw=1.0, ls=":")
    ax.set_xlabel("$\\Delta \\langle z \\rangle_{\\mathrm{WZ}}$ (Half A − Half B)")
    ax.set_xlim(-0.10, 0.10)
    ax.set_title("(c) Footprint Split Stability (N/S, Seeing, Depth)")
    ax.legend(frameon=False, loc="lower left", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig_som_budget_and_gates(som_summary: dict, report: dict, out_path: Path) -> None:
    """2-panel figure: (a) SOM term-by-term sigma(<z>) error budget vs combined, (b) Known-answer DESI tracer gates."""
    fig, axes = plt.subplots(
        1, 2, figsize=(13.0, 4.6), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    # Panel A: SOM error budget per source bin + combined posterior sigma(<z>)
    ax = axes[0]
    budget = som_summary["error_budget_sigma_z"]
    x = np.arange(4)
    term_labels = [
        ("bootstrap_shot_noise", "Shot noise", "#5DADE2"),
        ("lss_density", "EGS LSS density", "#2874A6"),
        ("zero_points", "Zero points", "#F39C12"),
        ("specz_failure", "Spec-z failures", "#AF7AC5"),
        ("gold_qc_nmad", "Gold QC NMAD", "#52BE80"),
        ("specz_selection", "Spec-z selection", "#E74C3C"),
    ]
    width = 0.11
    offset_idx = 0
    for key, lbl, col in term_labels:
        if key in budget:
            ax.bar(
                x + (offset_idx - 2.5) * width,
                budget[key],
                width=width,
                color=col,
                label=lbl,
            )
            offset_idx += 1
    comb_src_std = [
        report["priors"]["sources"][f"l{k}"]["delta_z_L"]["scale"] for k in range(4)
    ]
    som_tot_std = som_summary["mean_z_std"]
    ax.plot(x, som_tot_std, "ko--", lw=1.5, ms=6, label="Total SOM prior")
    ax.plot(
        x, comb_src_std, "D-", color=C_COMB, lw=2.0, ms=6.5, label="Combined SOM+WZ"
    )
    gf_stds = [
        report["priors"]["sources"][f"l{k}"]["gaussian_fusion"]["mean_z_std"]
        for k in range(4)
        if report["priors"]["sources"][f"l{k}"].get("gaussian_fusion")
    ]
    if len(gf_stds) == 4:
        ax.plot(
            x,
            gf_stds,
            "s:",
            color=C_ALT,
            lw=1.7,
            ms=6,
            label="Gaussian SOM+WZ fusion",
        )
    ax.set_xticks(x)
    ax.set_xticklabels([f"Source Bin {k + 1} (l{k})" for k in range(4)])
    ax.set_ylabel("$\\sigma(\\langle z \\rangle)$")
    ax.set_title("(a) Source $n(z)$ Uncertainty Budget (SOM Terms vs Combined)")
    ax.legend(frameon=False, ncol=2, fontsize=7.5, loc="upper right")

    # Panel B: Known-answer tracer gates (50/50 split of DESI BGS_BRIGHT & LRG)
    ax = axes[1]
    gates = report.get("gates", {})
    for tname, col in [
        ("BGS_BRIGHT", TRACER_COLORS["BGS_BRIGHT"]),
        ("LRG", TRACER_COLORS["LRG"]),
    ]:
        if tname not in gates:
            continue
        g = gates[tname]
        zm = np.asarray(g["z_mid"])
        ax.plot(
            zm,
            g["n_truth"],
            "-",
            color=col,
            lw=1.8,
            alpha=0.8,
            label=f"{tname} true half",
        )
        ax.errorbar(
            zm,
            g["n_est"],
            yerr=g["n_err"],
            fmt="o",
            ms=4,
            color=col,
            label=f"{tname} WZ ($\\Delta\\langle z\\rangle={g['mean_z_est'] - g['mean_z_truth']:+.4f}$, {g['mean_z_pull']:+.1f}$\\sigma$)",
        )
    ax.axhline(0.0, color="#CBD5E1", lw=0.8)
    ax.set_xlabel("$z$")
    ax.set_ylabel("$n(z)$ [norm.]")
    ax.set_title("(b) Known-Answer Spectroscopic Gates (50/50 DESI Split)")
    ax.legend(frameon=False, fontsize=7.8, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig_desi_systematics_and_veto(
    veto_prof: dict | None, report: dict, out_path: Path
) -> None:
    """3-panel DESI systematics figure:
    (a) Smoking-gun 1.48' DESI fiber-assignment priority-veto radial profile w_ur(r_p),
    (b) LRG vs ELG_LOPnotqso overlap (0.80-1.10) across physical scales,
    (c) Source Landy-Szalay vs Davis-Peebles & DESI spectroscopic completeness checks.
    """
    fig, axes = plt.subplots(
        1, 3, figsize=(16.5, 4.9), gridspec_kw={"width_ratios": [1.25, 1.05, 1.1]}
    )

    # Panel A: Radial profile of g4, l2, l3 cross-correlated with ELG (1.1-1.6) vs LRG (0.8-1.1) & QSO (1.6-2.8)
    ax = axes[0]
    if veto_prof is not None:
        r_mid = veto_prof["r_mid"]
        # At z = 1.3, chi(z) = 2784 Mpc/h -> 1.48 arcmin = 1.20 Mpc/h, 2.96 arcmin = 2.40 Mpc/h
        r_patrol = 1.20
        ax.axvspan(
            0.4,
            r_patrol,
            color="#FADBD8",
            alpha=0.45,
            label="DESI patrol $\\theta < 1.48'$",
        )
        ax.axvspan(
            r_patrol,
            2.0 * r_patrol,
            color="#FDEBD0",
            alpha=0.45,
            label="2× patrol ($1.48'$–$2.96'$)",
        )
        ax.axvline(r_patrol, color=C_RED, ls="--", lw=1.1)
        ax.axvline(2.0 * r_patrol, color=C_WZ, ls=":", lw=1.1)
        ax.axhline(0.0, color="#94A3B8", lw=0.9)
        curves_cfg = [
            ("elg_g4", "LSx L5 (g4) × ELG (1.1–1.6)", C_RED, "o-"),
            ("elg_l2", "UNIONS l2 × ELG (1.1–1.6)", "#E67E22", "s-"),
            ("elg_l3", "UNIONS l3 × ELG (1.1–1.6)", "#27AE60", "^-"),
            ("lrg_g4", "LSx L5 (g4) × LRG (0.8–1.1)", C_COMB, "D--"),
            ("qso_g4", "LSx L5 (g4) × QSO (1.6–2.8)", C_MAG, "v:"),
        ]
        for prefix, lbl, col, fmt in curves_cfg:
            mk = f"{prefix}_mean"
            ek = f"{prefix}_err"
            if mk in veto_prof:
                ax.errorbar(
                    r_mid,
                    veto_prof[mk],
                    yerr=veto_prof[ek],
                    fmt=fmt,
                    color=col,
                    ms=4,
                    lw=1.3,
                    label=lbl,
                )
        ax.set_xscale("log")
        ax.set_xlim(0.42, 18.0)
        ax.set_ylim(-0.105, 0.045)
        ax.set_xlabel("Projected separation $r_p$ [Mpc/$h$]")
        ax.set_ylabel("Mean $w_{ur}(r_p)$ across background slices")
        ax.set_title("(a) DESI LRG→ELG Fiber-Assignment Priority Veto")
        ax.legend(frameon=False, fontsize=7.0, loc="lower right", ncol=1)

    # Panel B: LRG - ELG overlap difference on [0.80, 1.10] across scales
    ax = axes[1]
    ms_ov = report.get("lrg_transition", {}).get("multiscale_overlaps", {})
    ov_samples = ["g3", "g4", "l2", "l3"]
    x_ov = np.arange(len(ov_samples))
    scale_ov_cfg = [
        ("small_0p45_1p5", "0.45–1.5 Mpc/h", C_RED, "v", -0.22),
        ("fiducial_1p5_5p0", "1.5–5.0 Mpc/h", C_COMB, "o", 0.0),
        ("large_5p0_16p7", "5.0–16.7 Mpc/h", C_ALT, "^", +0.22),
    ]
    ax.axhline(0.0, color="#94A3B8", ls="--", lw=0.9)
    for skey, lbl, col, mk, dx in scale_ov_cfg:
        ov_s = ms_ov.get(skey, {}).get("samples", {})
        if not ov_s:
            continue
        means, errs = [], []
        for s in ov_samples:
            info = ov_s.get(s)
            if info:
                diff = np.asarray(info["diff"])
                derr = np.asarray(info["diff_err"])
                w_iv = 1.0 / np.maximum(derr**2, 1e-6)
                means.append(float(np.sum(diff * w_iv) / np.sum(w_iv)))
                errs.append(float(1.0 / np.sqrt(np.sum(w_iv))))
            else:
                means.append(np.nan)
                errs.append(0.0)
        ax.errorbar(
            x_ov + dx, means, yerr=errs, fmt=mk, color=col, ms=6, lw=1.4, label=lbl
        )
    ax.set_xticks(x_ov)
    ax.set_xticklabels(
        ["LSx L4\n(g3)", "LSx L5\n(g4)", "UNIONS\nS3 (l2)", "UNIONS\nS4 (l3)"]
    )
    ax.set_ylabel(
        "Mean $\\Delta(nb) = nb_{\\mathrm{LRG}} - nb_{\\mathrm{ELG}}$ on $z \\in [0.8, 1.1]$"
    )
    ax.set_title("(b) LRG − ELG Overlap Consistency vs Scale")
    ax.legend(frameon=False, fontsize=7.8, loc="upper right")

    # Panel C: Source Landy-Szalay vs Davis-Peebles + DESI LRG spectroscopic completeness
    # Compare apples-to-apples against matched BGS+LRG baseline (z <= 1.10)
    ax = axes[2]
    fields = report["priors"]["fields"]
    comp = report.get("desi_completeness", {})
    base_wz = np.asarray(
        comp.get("baseline_bgs_lrg", {}).get(
            "wz_only", [r["wz_mean_z"] for r in report["agreement"]]
        )
    )
    y_pos = np.arange(len(fields))
    ax.axvline(0.0, color="#94A3B8", ls="--", lw=0.9)

    comp_cfg = [
        ("unweighted", "LRG unweighted ($w=1$)", C_WZ, "s", -0.22),
        ("ntile_high", "LRG NTILE ≥ 3", C_COMB, "o", 0.0),
        ("ntile_low", "LRG NTILE ≤ 2", C_ALT, "^", +0.22),
    ]
    for ckey, lbl, col, mk, dy in comp_cfg:
        if ckey in comp and "wz_only" in comp[ckey]:
            dw = np.asarray(comp[ckey]["wz_only"]) - base_wz
            ew = np.asarray(comp[ckey]["wz_only_std"])
            ax.errorbar(
                dw, y_pos + dy, xerr=ew, fmt=mk, color=col, ms=4.5, lw=1.1, label=lbl
            )

    # Source Landy-Szalay vs Davis-Peebles (matched BGS+LRG on l0..l3)
    sls = report.get("source_ls_vs_dp", {})
    if "ls_wz_only" in sls:
        src_y = np.arange(5, 9)
        dp_base = np.asarray(sls.get("dp_bgs_lrg_wz_only", base_wz[5:9]))
        dw_ls = np.asarray(sls["ls_wz_only"]) - dp_base
        ew_ls = np.asarray(sls["ls_wz_std"])
        ax.errorbar(
            dw_ls,
            src_y + 0.34,
            xerr=ew_ls,
            fmt="D",
            color=C_MAG,
            ms=5,
            lw=1.2,
            label="Sources Landy–Szalay",
        )
    ax.axhline(4.5, color="#CBD5E1", lw=1.0, ls=":")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(
        [
            f"L{i + 1} ({f})" if i < 5 else f"S{i - 4} ({f})"
            for i, f in enumerate(fields)
        ]
    )
    ax.set_xlabel(
        "$\\Delta \\langle z \\rangle_{\\mathrm{WZ}}$ vs matched BGS+LRG baseline"
    )
    ax.set_xlim(-0.045, 0.045)
    ax.set_title("(c) DESI Completeness & Source LS vs DP")
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--fig-dir", required=True)
    args = p.parse_args(argv)

    _style()
    work_dir = Path(args.work_dir)
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    curves = dict(
        np.load(work_dir / "combined" / "wz_fiducial_curves.npz", allow_pickle=False)
    )
    report = json.loads((work_dir / "combined" / "full_report.json").read_text())
    som_summary = json.loads((work_dir / "som" / "som_summary.json").read_text())
    veto_p = work_dir / "combined" / "elg_veto_profile.npz"
    veto_prof = dict(np.load(veto_p, allow_pickle=False)) if veto_p.exists() else None

    fig_joint_nz_curves(curves, report, fig_dir / "joint_nz_curves.png")
    fig_bias_mag_and_delta_z(curves, report, fig_dir / "bias_mag_delta_z.png")
    fig_stability_and_systematics(report, fig_dir / "stability_systematics.png")
    fig_som_budget_and_gates(som_summary, report, fig_dir / "som_budget_gates.png")
    fig_desi_systematics_and_veto(
        veto_prof, report, fig_dir / "desi_systematics_veto.png"
    )
    print(f"[make_figures] Wrote 5 figures to {fig_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
