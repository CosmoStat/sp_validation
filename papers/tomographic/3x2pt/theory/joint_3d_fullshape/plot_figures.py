#!/usr/bin/env python3
"""Generate publication-quality forecast figures from results_joint_3d_fullshape.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse


def _draw_ellipse(ax, mean, cov2, color, label=None, ls="-", lw=2.0, alpha_fill=0.14):
    vals, vecs = np.linalg.eigh(cov2)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    for nsig, a_f, l_s in [(2.48, alpha_fill * 0.5, ls), (1.52, alpha_fill, ls)]:
        # 68% (Delta chi^2 = 2.30 -> sqrt=1.517), 95% (Delta chi^2 = 6.17 -> sqrt=2.484)
        w, h = 2.0 * nsig * np.sqrt(np.maximum(vals, 0.0))
        ell = Ellipse(
            xy=mean,
            width=w,
            height=h,
            angle=angle,
            edgecolor=color,
            facecolor=color if a_f > 0 else "none",
            alpha=a_f,
            lw=0,
        )
        ax.add_patch(ell)
        ell_edge = Ellipse(
            xy=mean,
            width=w,
            height=h,
            angle=angle,
            edgecolor=color,
            facecolor="none",
            lw=lw if nsig < 2 else lw * 0.7,
            ls=l_s,
            label=label if nsig < 2 else None,
        )
        ax.add_patch(ell_edge)


def make_fig1_contours(res: dict, out_dir: Path) -> None:
    fid = res["fiducial_cosmology"]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

    probes = [
        ("2d_3x2pt_lsx", "UNIONS 2D 3×2pt (LSx)", "#2b6cb0", "-"),
        ("3d_fs_lsx_highz", "3D Full-Shape (LSx + high-z)", "#d97706", "--"),
        ("joint_exact", "Joint (2D shear+GGL + 3D FS)", "#0f766e", "-"),
    ]

    # Panel 1: (Omega_m, S_8) in LCDM
    ax = axes[0]
    for key, label, col, ls in probes:
        d = res["probe_comparisons"]["LCDM"][key]
        cov = np.array(d["cov_cosmo"])
        sub = cov[np.ix_([0, 1], [0, 1])]
        _draw_ellipse(ax, (fid["omega_m"], fid["S_8"]), sub, col, label=label, ls=ls)
    ax.plot(fid["omega_m"], fid["S_8"], "k+", ms=7, mew=1.5)
    ax.set_xlabel(r"$\Omega_m$", fontsize=12)
    ax.set_ylabel(r"$S_8 = \sigma_8 (\Omega_m / 0.3)^{1/2}$", fontsize=12)
    ax.set_title(r"$\Lambda$CDM: $(\Omega_m, S_8)$", fontsize=12)
    ax.set_xlim(fid["omega_m"] - 0.085, fid["omega_m"] + 0.085)
    ax.set_ylim(fid["S_8"] - 0.085, fid["S_8"] + 0.085)
    ax.grid(alpha=0.25)

    # Panel 2: (Omega_m, h) in LCDM
    ax = axes[1]
    for key, label, col, ls in probes:
        d = res["probe_comparisons"]["LCDM"][key]
        cov = np.array(d["cov_cosmo"])
        sub = cov[np.ix_([0, 2], [0, 2])]
        _draw_ellipse(ax, (fid["omega_m"], fid["h"]), sub, col, label=label, ls=ls)
    ax.plot(fid["omega_m"], fid["h"], "k+", ms=7, mew=1.5)
    ax.set_xlabel(r"$\Omega_m$", fontsize=12)
    ax.set_ylabel(r"$h$", fontsize=12)
    ax.set_title(r"$\Lambda$CDM: $(\Omega_m, h)$", fontsize=12)
    ax.set_xlim(fid["omega_m"] - 0.085, fid["omega_m"] + 0.085)
    ax.set_ylim(fid["h"] - 0.22, fid["h"] + 0.22)
    ax.grid(alpha=0.25)

    # Panel 3: (w0, wa) in w0waCDM
    ax = axes[2]
    for key, label, col, ls in probes:
        d = res["probe_comparisons"]["w0waCDM"][key]
        cov = np.array(d["cov_cosmo"])
        sub = cov[np.ix_([5, 6], [5, 6])]
        _draw_ellipse(ax, (fid["w0"], fid["wa"]), sub, col, label=label, ls=ls)
    ax.plot(fid["w0"], fid["wa"], "k+", ms=7, mew=1.5)
    ax.set_xlabel(r"$w_0$", fontsize=12)
    ax.set_ylabel(r"$w_a$", fontsize=12)
    ax.set_title(r"$w_0 w_a$CDM: $(w_0, w_a)$", fontsize=12)
    ax.set_xlim(fid["w0"] - 1.2, fid["w0"] + 1.2)
    ax.set_ylim(fid["wa"] - 3.2, fid["wa"] + 3.2)
    ax.grid(alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=11,
        bbox_to_anchor=(0.5, 1.03),
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "fig1_probe_contours.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_fig2_sensitivity(res: dict, out_dir: Path) -> None:
    grid = res["sensitivity_grid"]
    sigs = sorted({g["sigma_nmad"] for g in grid})
    fouts = sorted({g["f_out"] for g in grid})

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
    colors = {0.005: "#0f766e", 0.020: "#2b6cb0", 0.050: "#b91c1c"}
    markers = {0.005: "o", 0.020: "s", 0.050: "^"}

    for fout in fouts:
        sub = sorted(
            [g for g in grid if g["f_out"] == fout], key=lambda x: x["sigma_nmad"]
        )
        x = [g["sigma_nmad"] for g in sub]
        y_om = [g["joint_LCDM"]["sigmas"]["omega_m"] for g in sub]
        y_fom = [g["joint_w0waCDM"]["fom_w0wa"] for g in sub]
        y_mnu = [g["joint_LCDM_mnu"]["sigmas"]["sum_mnu"] for g in sub]

        lbl = f"$f_{{\\rm out}} = {fout * 100:.1f}\\%$"
        axes[0].plot(x, y_om, marker=markers[fout], color=colors[fout], lw=2, label=lbl)
        axes[1].plot(
            x, y_fom, marker=markers[fout], color=colors[fout], lw=2, label=lbl
        )
        axes[2].plot(
            x, y_mnu, marker=markers[fout], color=colors[fout], lw=2, label=lbl
        )

    # Reference lines: 2D 3x2pt alone
    ref_om = res["probe_comparisons"]["LCDM"]["2d_3x2pt_lsx"]["sigmas"]["omega_m"]
    ref_fom = res["probe_comparisons"]["w0waCDM"]["2d_3x2pt_lsx"]["fom_w0wa"]
    ref_mnu = res["probe_comparisons"]["LCDM_mnu"]["2d_3x2pt_lsx"]["sigmas"]["sum_mnu"]
    axes[0].axhline(ref_om, color="gray", ls=":", lw=1.5, label="2D 3×2pt alone")
    axes[1].axhline(ref_fom, color="gray", ls=":", lw=1.5, label="2D 3×2pt alone")
    axes[2].axhline(ref_mnu, color="gray", ls=":", lw=1.5, label="2D 3×2pt alone")

    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(sigs)
        ax.set_xticklabels(["0.0005\n(spec)", "0.005", "0.010", "0.020"])
        ax.set_xlabel(r"High-$z$ $\sigma_{\rm NMAD}$", fontsize=11)
        ax.grid(alpha=0.25)

    axes[0].set_ylabel(r"Joint $\sigma(\Omega_m)$ ($\Lambda$CDM)", fontsize=11)
    axes[0].set_title(r"$\Omega_m$ Precision", fontsize=12)
    axes[1].set_ylabel(r"Joint DETF FoM $(w_0, w_a)$", fontsize=11)
    axes[1].set_title(r"Dark Energy FoM $(w_0, w_a)$", fontsize=12)
    axes[2].set_ylabel(r"Joint $\sigma(\sum m_\nu)$ [eV]", fontsize=11)
    axes[2].set_title(r"Neutrino Mass $\sigma(\sum m_\nu)$", fontsize=12)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=10.5,
        bbox_to_anchor=(0.5, 1.03),
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_dir / "fig2_photoz_outlier_grid.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_fig3_sweetspot(res: dict, out_dir: Path) -> None:
    sg = res["sweetspot_grid"]
    nbars = sorted({g["n_bar_h3mpc3"] for g in sg})
    sigs = sorted({g["sigma_nmad"] for g in sg})

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))
    z_labels = [
        ("z_055_085", r"$z \in [0.55, 0.85]$"),
        ("z_055_105", r"$z \in [0.55, 1.05]$"),
        ("z_055_125", r"$z \in [0.55, 1.25]$"),
    ]

    for ax, (zl, ztitle) in zip(axes, z_labels):
        mat = np.zeros((len(nbars), len(sigs)))
        for i, nb in enumerate(nbars):
            for j, sig in enumerate(sigs):
                hit = [
                    g
                    for g in sg
                    if g["z_label"] == zl
                    and g["n_bar_h3mpc3"] == nb
                    and g["sigma_nmad"] == sig
                ][0]
                mat[i, j] = hit["fom_w0wa"]
        im = ax.imshow(mat, origin="lower", aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(sigs)))
        ax.set_xticklabels([f"{s:.3f}" for s in sigs])
        ax.set_yticks(range(len(nbars)))
        ax.set_yticklabels([f"{nb:.0e}" for nb in nbars])
        ax.set_xlabel(r"$\sigma_{\rm NMAD}$", fontsize=11)
        if ax is axes[0]:
            ax.set_ylabel(r"$\bar{n}\; [h^3\,{\rm Mpc}^{-3}]$", fontsize=11)
        ax.set_title(f"DETF FoM $(w_0, w_a)$: {ztitle}", fontsize=11)
        for i in range(len(nbars)):
            for j in range(len(sigs)):
                ax.text(
                    j,
                    i,
                    f"{mat[i, j]:.1f}",
                    ha="center",
                    va="center",
                    color="white" if mat[i, j] < np.median(mat) else "black",
                    fontsize=9,
                    fontweight="bold",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        r"High-$z$ frostz Sweet-Spot Map (Joint UNIONS 2D + 3D Full-Shape, $f_{\rm out}=2\%$)",
        fontsize=12.5,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_frostz_sweetspot.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    res = json.loads(args.results.read_text())
    make_fig1_contours(res, args.out)
    make_fig2_sensitivity(res, args.out)
    make_fig3_sweetspot(res, args.out)
    print(f"Saved figures to {args.out}")


if __name__ == "__main__":
    main()
