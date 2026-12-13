"""Generate publication-quality diagnostic figures for the Wave 2 beyond-LCDM forecasts:
1. fig1_w0wa_contours.png        - (w0, wa) 68%/95% contours & DETF FoM comparison
2. fig2_mnu_constraints.png      - sigma(sum m_nu) comparison & sigma_NMAD scaling
3. fig3_mu0_Sigma0_contours.png  - (mu0, Sigma0) orthogonal degeneracy breaking vs DESI / DES Y6
4. fig4_eg_gravity_test.png      - Per-bin E_G(z) forecast vs GR & published measurements
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse


def _draw_ellipse(
    ax: plt.Axes,
    mean: tuple[float, float],
    cov2: np.ndarray,
    color: str,
    label: str | None = None,
    ls: str = "-",
    lw: float = 2.0,
    fill_alpha: float = 0.14,
) -> None:
    vals, vecs = np.linalg.eigh(cov2)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    for nsig, alpha in [(2.48, fill_alpha * 0.5), (1.52, fill_alpha)]:
        w, h = 2.0 * nsig * np.sqrt(np.maximum(vals, 1e-30))
        e = Ellipse(
            xy=mean,
            width=w,
            height=h,
            angle=angle,
            facecolor=color if fill_alpha > 0 else "none",
            edgecolor=color,
            alpha=alpha if nsig > 2 else 1.0,
            lw=lw if nsig < 2 else lw * 0.6,
            ls=ls,
        )
        if nsig < 2 and fill_alpha > 0:
            e_fill = Ellipse(
                xy=mean,
                width=w,
                height=h,
                angle=angle,
                facecolor=color,
                edgecolor="none",
                alpha=fill_alpha,
            )
            ax.add_patch(e_fill)
            e.set_facecolor("none")
        ax.add_patch(e)
    if label:
        ax.plot([], [], color=color, ls=ls, lw=lw, label=label)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    res = json.loads(args.results.read_text())

    plt.rcParams.update({"font.size": 10.5, "axes.grid": True, "grid.alpha": 0.25})

    # --- Fig 1: (w0, wa) contours ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    w = res["w0wa"]
    for key, col, lbl, ls in [
        (
            "UNIONS_2D_3x2pt",
            "#7f8c8d",
            f"UNIONS 2D 3x2pt (FoM={w['UNIONS_2D_3x2pt']['fom_w0wa']:.1f})",
            "--",
        ),
        (
            "UNIONS_3D_FS",
            "#2980b9",
            f"UNIONS 3D FS (FoM={w['UNIONS_3D_FS']['fom_w0wa']:.1f})",
            "-.",
        ),
        (
            "UNIONS_Joint_2D_3D",
            "#d35400",
            f"UNIONS Joint 2D+3D (FoM={w['UNIONS_Joint_2D_3D']['fom_w0wa']:.1f})",
            "-",
        ),
    ]:
        _draw_ellipse(
            ax1, (-1.0, 0.0), np.array(w[key]["cov2x2"]["w0_wa"]), col, lbl, ls=ls
        )
    ax1.plot(-1.0, 0.0, "k+", ms=9, mew=1.8)
    ax1.set_xlim(-1.9, -0.1)
    ax1.set_ylim(-3.5, 3.5)
    ax1.set_xlabel(r"$w_0$")
    ax1.set_ylabel(r"$w_a$")
    ax1.set_title("UNIONS Alone (Zero External Priors)")
    ax1.legend(loc="upper right", fontsize=8.8)

    for key, col, lbl, ls in [
        (
            "DESI_DR2_plus_Planck",
            "#7f8c8d",
            f"Planck + DESI DR2 (FoM={w['DESI_DR2_plus_Planck']['fom_w0wa']:.0f})",
            "--",
        ),
        (
            "DES_Y6_like_plus_Planck_DESI_DR2",
            "#27ae60",
            f"+ DES Y6-like 2D (FoM={w['DES_Y6_like_plus_Planck_DESI_DR2']['fom_w0wa']:.0f})",
            "-.",
        ),
        (
            "UNIONS_Joint_plus_Planck_DESI_DR2",
            "#c0392b",
            f"+ UNIONS Joint 2D+3D (FoM={w['UNIONS_Joint_plus_Planck_DESI_DR2']['fom_w0wa']:.0f})",
            "-",
        ),
    ]:
        _draw_ellipse(
            ax2, (-1.0, 0.0), np.array(w[key]["cov2x2"]["w0_wa"]), col, lbl, ls=ls
        )
    ax2.plot(-1.0, 0.0, "k+", ms=9, mew=1.8)
    ax2.set_xlim(-1.25, -0.75)
    ax2.set_ylim(-0.9, 0.9)
    ax2.set_xlabel(r"$w_0$")
    ax2.set_ylabel(r"$w_a$")
    ax2.set_title("With Planck Primary CMB + DESI DR2 BAO")
    ax2.legend(loc="upper right", fontsize=8.8)
    fig.tight_layout()
    fig.savefig(args.out / "fig1_w0wa_contours.png", dpi=180)
    plt.close(fig)

    # --- Fig 2: sum(m_nu) constraints ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    m = res["sum_mnu"]
    keys_m = [
        ("Planck_primary_plus_DESI_DR1", "Planck + DESI DR1"),
        ("Planck_primary_plus_DESI_DR2", "Planck + DESI DR2"),
        ("KiDS_Legacy_like_plus_Planck_DESI_DR2", "+ KiDS-Legacy-like"),
        ("DES_Y6_like_plus_Planck_DESI_DR2", "+ DES Y6-like 2D"),
        ("UNIONS_2D_plus_Planck_DESI_DR2", "+ UNIONS 2D 3x2pt"),
        ("UNIONS_Joint_plus_Planck_DESI_DR2", "+ UNIONS Joint 2D+3D"),
        ("UNIONS_Joint_plus_PlanckLens_DESI_DR2", "+ UNIONS Joint + CMB Lens"),
    ]
    vals_m = [1000.0 * m[k]["sigmas"]["sum_mnu"] for k, _ in keys_m]
    labels_m = [lbl for _, lbl in keys_m]
    colors_m = [
        "#95a5a6",
        "#7f8c8d",
        "#8e44ad",
        "#27ae60",
        "#2980b9",
        "#c0392b",
        "#8e2323",
    ]
    y_pos = np.arange(len(keys_m))
    ax1.barh(y_pos, vals_m, color=colors_m, alpha=0.88)
    for yp, vm in zip(y_pos, vals_m):
        ax1.text(vm + 1.2, yp, f"{vm:.1f} meV", va="center", fontsize=8.8)
    ax1.axvline(60.0, color="k", ls=":", lw=1.2, label="NH min (60 meV)")
    ax1.axvline(100.0, color="k", ls="--", lw=1.2, label="IH min (100 meV)")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels_m, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel(r"$1\sigma(\sum m_\nu)$ [meV]")
    ax1.set_xlim(0, max(vals_m) * 1.22)
    ax1.set_title(r"Neutrino Mass Uncertainty ($\Lambda$CDM + $\sum m_\nu$)")
    ax1.legend(loc="lower right", fontsize=8.5)

    sw = res["sigma_nmad_sweep"]
    xs = [r["sigma_nmad"] for r in sw]
    ax2.plot(
        xs,
        [1000.0 * r["sigma_mnu_plus_P_D2"] for r in sw],
        "o-",
        color="#c0392b",
        lw=2.2,
    )
    ax2.set_xscale("log")
    ax2.set_xlabel(r"High-$z$ `frostz` $\sigma_{\rm NMAD}$")
    ax2.set_ylabel(r"$1\sigma(\sum m_\nu)$ [meV] (+ Planck + DESI DR2)")
    ax2.set_title(r"$\sum m_\nu$ Sensitivity to High-$z$ Photo-$z$ Precision")
    fig.tight_layout()
    fig.savefig(args.out / "fig2_mnu_constraints.png", dpi=180)
    plt.close(fig)

    # --- Fig 3: (mu0, Sigma0) contours ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    g = res["modified_gravity"]
    for key, col, lbl, ls in [
        (
            "UNIONS_2D_plus_Planck_DESI_DR2",
            "#2980b9",
            f"UNIONS 2D + P + D2 (FoM={g['UNIONS_2D_plus_Planck_DESI_DR2']['fom_mu0_Sigma0']:.0f})",
            "--",
        ),
        (
            "UNIONS_3D_plus_Planck_DESI_DR2",
            "#27ae60",
            "UNIONS 3D + P + D2 (blind to $\\Sigma_0$)",
            "-.",
        ),
        (
            "UNIONS_Joint_plus_Planck_DESI_DR2",
            "#c0392b",
            f"UNIONS Joint + P + D2 (FoM={g['UNIONS_Joint_plus_Planck_DESI_DR2']['fom_mu0_Sigma0']:.0f})",
            "-",
        ),
    ]:
        _draw_ellipse(
            ax1, (0.0, 0.0), np.array(g[key]["cov2x2"]["mu0_Sigma0"]), col, lbl, ls=ls
        )
    ax1.plot(0.0, 0.0, "k+", ms=9, mew=1.8)
    ax1.set_xlim(-0.8, 0.8)
    ax1.set_ylim(-0.35, 0.35)
    ax1.set_xlabel(r"$\mu_0$ (matter growth)")
    ax1.set_ylabel(r"$\Sigma_0$ (light deflection / lensing)")
    ax1.set_title("Orthogonal Degeneracy Breaking: 2D Lensing vs 3D RSD")
    ax1.legend(loc="upper right", fontsize=8.5)

    for key, col, lbl, ls in [
        (
            "DESI_DR2_BAO_RSD_plus_Planck",
            "#7f8c8d",
            "DESI DR2 (BAO+RSD) + Planck (blind to $\\Sigma_0$)",
            ":",
        ),
        (
            "DES_Y6_like_plus_Planck_DESI_DR2",
            "#27ae60",
            f"DES Y6-like 2D + P + D2 (FoM={g['DES_Y6_like_plus_Planck_DESI_DR2']['fom_mu0_Sigma0']:.0f})",
            "-.",
        ),
        (
            "UNIONS_Joint_linear_cuts_plus_Planck_DESI_DR2",
            "#d35400",
            f"UNIONS Joint (linear cuts) + P + D2 (FoM={g['UNIONS_Joint_linear_cuts_plus_Planck_DESI_DR2']['fom_mu0_Sigma0']:.0f})",
            "--",
        ),
        (
            "UNIONS_Joint_plus_Planck_DESI_DR2",
            "#c0392b",
            f"UNIONS Joint (baseline) + P + D2 (FoM={g['UNIONS_Joint_plus_Planck_DESI_DR2']['fom_mu0_Sigma0']:.0f})",
            "-",
        ),
    ]:
        _draw_ellipse(
            ax2, (0.0, 0.0), np.array(g[key]["cov2x2"]["mu0_Sigma0"]), col, lbl, ls=ls
        )
    ax2.plot(0.0, 0.0, "k+", ms=9, mew=1.8)
    ax2.set_xlim(-0.55, 0.55)
    ax2.set_ylim(-0.25, 0.25)
    ax2.set_xlabel(r"$\mu_0$")
    ax2.set_ylabel(r"$\Sigma_0$")
    ax2.set_title("Survey Benchmark (+ Planck Primary + DESI DR2)")
    ax2.legend(loc="upper right", fontsize=8.2)
    fig.tight_layout()
    fig.savefig(args.out / "fig3_mu0_Sigma0_contours.png", dpi=180)
    plt.close(fig)

    # --- Fig 4: E_G(z) gravity test ---
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    eg_bins = res["eg_gravity_test"]["ggl_plus_3d_plus_planck_desi"]["per_bin"]
    z_arr = np.linspace(0.02, 1.25, 200)
    om0 = res["fiducial"]["omega_m"]
    om_z = om0 * (1.0 + z_arr) ** 3 / (om0 * (1.0 + z_arr) ** 3 + (1.0 - om0))
    eg_curve = om0 / (om_z**0.545)
    ax.plot(
        z_arr,
        eg_curve,
        "k-",
        lw=1.8,
        label=r"GR $\Lambda$CDM: $E_G(z) = \Omega_{m,0}/f(z)$",
    )

    # Published reference measurements (illustrative error bars)
    lit = [
        (0.32, 0.39, 0.06, "Reyes+10 (SDSS)"),
        (0.27, 0.43, 0.055, "Amon+18 (KiDS+GAMA)"),
        (0.57, 0.30, 0.04, "Blake+20 (KiDS+BOSS)"),
        (0.56, 0.36, 0.032, "Wenzl+24 (ACT+BOSS)"),
    ]
    for zl, egl, sl, lbl in lit:
        ax.errorbar(
            zl + 0.012,
            egl,
            yerr=sl,
            fmt="s",
            color="#95a5a6",
            ms=5.5,
            capsize=3,
            alpha=0.75,
        )
    ax.errorbar(
        [],
        [],
        yerr=[],
        fmt="s",
        color="#95a5a6",
        ms=5.5,
        capsize=3,
        label="Published $E_G$ (SDSS / KiDS / ACT)",
    )

    lsx_b = [b for b in eg_bins if b["sample"] == "lsx"]
    hz_b = [b for b in eg_bins if b["sample"] == "highz"]
    ax.errorbar(
        [b["z_mid"] for b in lsx_b],
        [b["E_G_GR"] for b in lsx_b],
        yerr=[b["sigma_EG"] for b in lsx_b],
        fmt="o",
        color="#2980b9",
        ms=7,
        lw=2,
        capsize=4,
        label=f"UNIONS GGL + LSx 3D (comb. {res['eg_gravity_test']['ggl_plus_3d_plus_planck_desi']['lsx_combined_frac_err_pct']:.1f}%)",
    )
    ax.errorbar(
        [b["z_mid"] for b in hz_b],
        [b["E_G_GR"] for b in hz_b],
        yerr=[b["sigma_EG"] for b in hz_b],
        fmt="D",
        color="#c0392b",
        ms=7,
        lw=2,
        capsize=4,
        label=f"UNIONS GGL + high-z frostz 3D (comb. {res['eg_gravity_test']['ggl_plus_3d_plus_planck_desi']['highz_combined_frac_err_pct']:.1f}%)",
    )
    comb_pct = res["eg_gravity_test"]["ggl_plus_3d_plus_planck_desi"][
        "combined_frac_err_pct"
    ]
    ax.set_xlabel("Redshift $z$")
    ax.set_ylabel(r"$E_G(z)$")
    ax.set_ylim(0.18, 0.65)
    ax.set_xlim(0.02, 1.20)
    ax.set_title(
        f"UNIONS $E_G(z)$ Gravity Test Forecast (All-Bin Combined: {comb_pct:.1f}%)"
    )
    ax.legend(loc="upper right", fontsize=8.8)
    fig.tight_layout()
    fig.savefig(args.out / "fig4_eg_gravity_test.png", dpi=180)
    plt.close(fig)
    print(f"Saved 4 figures to {args.out}")


if __name__ == "__main__":
    main()
