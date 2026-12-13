#!/usr/bin/env python
"""Generate publication-quality diagnostic figures for LSx v0.92 3D full-shape clustering."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fullshape_obs import DEFAULT_SLICES, SYSTEMATIC_TEMPLATES

SLICE_COLORS = {"z0_lowz": "#d95f02", "z1_mid": "#1b9e77", "z2_high": "#7570b3"}
SLICE_LABELS = {
    "z0_lowz": "z0: 0.05–0.15 (low-z)",
    "z1_mid": "z1: 0.15–0.35 (mid-z)",
    "z2_high": "z2: 0.35–0.55 (high-z)",
}


def fig_3d_multipoles_and_wp(meas_dir: Path, fig_dir: Path) -> None:
    """Plot k*P_l(k), s^2*xi_l(s), w_p(r_p), and pypower vs narcissus parity."""
    fig, axes = plt.subplots(3, 3, figsize=(15, 11.5), constrained_layout=True)

    for sname in DEFAULT_SLICES:
        c = SLICE_COLORS[sname]
        lbl = SLICE_LABELS[sname]
        pk = np.load(meas_dir / f"pk_{sname}_r2.npz")
        xi = np.load(meas_dir / f"xi_{sname}_r2.npz")
        k = pk["k"]
        m_k = np.isfinite(k) & (k >= 0.01) & (k <= 0.30)

        # Row 0: k * P_0, k * P_2, k * P_4
        for j, ell in enumerate((0, 2, 4)):
            ax = axes[0, j]
            y = k[m_k] * pk["poles"][j, m_k]
            ye = k[m_k] * pk["sigma_gauss"][j, m_k]
            ax.errorbar(k[m_k], y, yerr=ye, fmt="-o", ms=2.5, lw=1.2, color=c, alpha=0.85, label=lbl)
            ax.axhline(0, color="0.5", lw=0.7, ls="--")
            ax.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
            ax.set_ylabel(rf"$k\,P_{ell}(k)\ [h^{{-2}}\,\mathrm{{Mpc}}^2]$")
            ax.set_title(rf"Yamamoto FKP $P_{ell}(k)$ (blinded)")

        # Row 1: s^2 * xi_0, s^2 * xi_2, s^2 * xi_4
        s = xi["s"]
        for j, ell in enumerate((0, 2, 4)):
            ax = axes[1, j]
            y = (s ** 2) * xi["xi_poles"][j]
            ye = (s ** 2) * xi["xi_err"][j]
            ax.errorbar(s, y, yerr=ye, fmt="-o", ms=2.5, lw=1.2, color=c, alpha=0.85, label=lbl)
            ax.axhline(0, color="0.5", lw=0.7, ls="--")
            ax.set_xlabel(r"$s\ [h^{-1}\,\mathrm{Mpc}]$")
            ax.set_ylabel(rf"$s^2\,\xi_{ell}(s)\ [h^{{-2}}\,\mathrm{{Mpc}}^2]$")
            ax.set_title(rf"Landy-Szalay $\xi_{ell}(s)$ (60-JK)")

        # Row 2, col 0: w_p(r_p)
        ax_wp = axes[2, 0]
        rp = xi["rp"]
        wp = xi["wp"]
        wpe = xi["wp_err"]
        pos = wp > 0
        ax_wp.errorbar(rp[pos], wp[pos], yerr=wpe[pos], fmt="-o", ms=3, lw=1.2, color=c, label=lbl)
        ax_wp.set_xscale("log")
        ax_wp.set_yscale("log")
        ax_wp.set_xlabel(r"$r_p\ [h^{-1}\,\mathrm{Mpc}]$")
        ax_wp.set_ylabel(r"$w_p(r_p)\ [h^{-1}\,\mathrm{Mpc}]$")
        ax_wp.set_title(r"Projected $w_p(r_p)$ ($\pi_{\max}=80\ h^{-1}\mathrm{Mpc}$)")

        # Row 2, col 1 & 2: pypower vs narcissus parity
        xc_path = meas_dir / f"pk_crosscheck_{sname}.npz"
        if xc_path.exists():
            xc = np.load(xc_path)
            kc = xc["k"]
            mc = np.isfinite(kc) & (kc >= 0.015) & (kc <= 0.16)
            dp0 = (xc["narcissus_poles"][0, mc] - xc["pypower_poles"][0, mc]) / np.maximum(np.abs(xc["pypower_poles"][0, mc]), 1.0)
            dp2 = (xc["narcissus_poles"][1, mc] - xc["pypower_poles"][1, mc]) / np.maximum(np.abs(xc["pypower_poles"][0, mc]), 1.0)
            axes[2, 1].plot(kc[mc], 100.0 * dp0, "-o", ms=2.5, lw=1.2, color=c, label=lbl)
            axes[2, 2].plot(kc[mc], 100.0 * dp2, "-o", ms=2.5, lw=1.2, color=c, label=lbl)

    axes[2, 1].axhline(0, color="0.5", ls="--", lw=0.8)
    axes[2, 1].set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
    axes[2, 1].set_ylabel(r"$(P_0^{\mathrm{narc}} - P_0^{\mathrm{pyp}}) / P_0\ [\%]$")
    axes[2, 1].set_title(r"Estimator parity: $P_0$ (`pypower` vs `narcissus`)")

    axes[2, 2].axhline(0, color="0.5", ls="--", lw=0.8)
    axes[2, 2].set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
    axes[2, 2].set_ylabel(r"$(P_2^{\mathrm{narc}} - P_2^{\mathrm{pyp}}) / P_0\ [\%]$")
    axes[2, 2].set_title(r"Estimator parity: $P_2$ (`pypower` vs `narcissus`)")

    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle("LSx v0.92 Blinded 3D Full-Shape Data Vectors & Estimator Cross-Check", fontsize=13)
    fig.savefig(fig_dir / "fig1_3d_multipoles_and_wp.png", dpi=160)
    plt.close(fig)


def fig_window_multipoles(meas_dir: Path, fig_dir: Path) -> None:
    """Plot survey window multipoles Q_l(s) and narcissus WindowMatrix kernel."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)

    for idx, sname in enumerate(DEFAULT_SLICES):
        win = np.load(meas_dir / f"window_{sname}.npz")
        s = win["s_win"]
        q = win["q_win"]
        q_ells = win["q_ells"]
        ax = axes[idx]
        for i, ell in enumerate(q_ells):
            ax.plot(s, q[i], lw=1.5, label=rf"$Q_{ell}(s)$")
        ax.axhline(0, color="0.5", ls="--", lw=0.7)
        ax.axhline(1, color="0.7", ls=":", lw=0.7)
        ax.set_xscale("log")
        ax.set_xlim(1.0, 3000.0)
        ax.set_ylim(-0.6, 1.15)
        ax.set_xlabel(r"$s\ [h^{-1}\,\mathrm{Mpc}]$")
        ax.set_ylabel(r"$Q_\ell(s)$")
        ax.set_title(SLICE_LABELS[sname])
        if idx == 0:
            ax.legend(fontsize=8, frameon=False)

    fig.suptitle("LSx v0.92 Exact Survey Window Multipoles $Q_\\ell(s)$ (ready for `narcissus.fullshape`)", fontsize=13)
    fig.savefig(fig_dir / "fig2_window_multipoles.png", dpi=160)
    plt.close(fig)


def fig_systematics_and_weights(sys_dir: Path, meas_dir: Path, fig_dir: Path) -> None:
    """Plot 1D systematics template trends (DR10S z1_mid) and P_l(k) weight sensitivity."""
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), constrained_layout=True)
    with open(sys_dir / "systematics_z1_mid.json") as fh:
        sys_z1 = json.load(fh)
    reg_data = sys_z1["regions"].get("DR10S", next(iter(sys_z1["regions"].values())))

    vstyles = {
        "unweighted": ("0.55", "--", "unweighted"),
        "w_sel": ("#e6ab02", "-.", "w_sel only"),
        "w_r2": ("#1b9e77", "-", "w_r2 (shipped)"),
        "w_cv": ("#7570b3", "-", "w_cv (5-fold CV)"),
    }
    for i, tmpl in enumerate(SYSTEMATIC_TEMPLATES):
        ax = axes[i // 4, i % 4]
        for vname, (col, ls, lbl) in vstyles.items():
            tr = reg_data["trends"][vname].get(tmpl)
            if not tr or not tr["x"]:
                continue
            ax.errorbar(tr["x"], tr["y"], yerr=tr["yerr"], color=col, ls=ls, lw=1.3, ms=2.5, fmt="o", label=lbl)
        ax.axhline(0, color="k", lw=0.6, alpha=0.5)
        ax.set_xlabel(tmpl)
        ax.set_ylabel(r"$\delta_{\mathrm{gal}}$")
        ax.set_ylim(-0.12, 0.12)
        if i == 0:
            ax.legend(fontsize=7.5, frameon=False)

    fig.suptitle("LSx v0.92 (z1: 0.15–0.35, DR10S) Systematics Template Trends Before & After Weights", fontsize=13)
    fig.savefig(fig_dir / "fig3a_systematics_trends.png", dpi=160)
    plt.close(fig)

    # Weight sensitivity of P_0(k) and P_2(k) across all three slices
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5), constrained_layout=True)
    for col_i, sname in enumerate(DEFAULT_SLICES):
        pk_r2 = np.load(meas_dir / f"pk_{sname}_r2.npz")
        k = pk_r2["k"]
        m = np.isfinite(k) & (k >= 0.008) & (k <= 0.25)
        for vname, (col, ls, lbl) in [
            ("unweighted", ("0.5", "--", "unweighted - r2")),
            ("w_sel", ("#e6ab02", "-.", "w_sel - r2")),
            ("w_cv", ("#7570b3", "-", "w_cv - r2")),
        ]:
            p_path = meas_dir / f"pk_{sname}_{vname}.npz"
            if not p_path.exists():
                continue
            pk_v = np.load(p_path)
            dp0 = (pk_v["poles"][0, m] - pk_r2["poles"][0, m]) / np.maximum(np.abs(pk_r2["poles"][0, m]), 1.0)
            dp2 = (pk_v["poles"][1, m] - pk_r2["poles"][1, m]) / np.maximum(np.abs(pk_r2["poles"][0, m]), 1.0)
            axes[0, col_i].plot(k[m], 100.0 * dp0, color=col, ls=ls, lw=1.4, label=lbl)
            axes[1, col_i].plot(k[m], 100.0 * dp2, color=col, ls=ls, lw=1.4, label=lbl)

        axes[0, col_i].axhline(0, color="k", lw=0.6)
        axes[0, col_i].axvline(0.02, color="r", ls=":", lw=0.8)
        axes[0, col_i].set_xscale("log")
        axes[0, col_i].set_ylim(-25, 25)
        axes[0, col_i].set_title(SLICE_LABELS[sname])
        axes[0, col_i].set_ylabel(r"$\Delta P_0 / P_0^{\mathrm{r2}}\ [\%]$")

        axes[1, col_i].axhline(0, color="k", lw=0.6)
        axes[1, col_i].axvline(0.02, color="r", ls=":", lw=0.8)
        axes[1, col_i].set_xscale("log")
        axes[1, col_i].set_ylim(-15, 15)
        axes[1, col_i].set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
        axes[1, col_i].set_ylabel(r"$\Delta P_2 / P_0^{\mathrm{r2}}\ [\%]$")
        if col_i == 0:
            axes[0, col_i].legend(fontsize=8, frameon=False)

    fig.suptitle("Sensitivity of 3D Power-Spectrum Multipoles to Systematics Weights (red line: k = 0.02 h/Mpc)", fontsize=13)
    fig.savefig(fig_dir / "fig3b_pk_weight_sensitivity.png", dpi=160)
    plt.close(fig)


def fig_null_tests(null_dir: Path, fig_dir: Path) -> None:
    """Plot North/South, galdepth_r, and spx_nobs split null tests across slices."""
    splits = [
        ("north_vs_south_r2", "North (DR9N) vs South (DR10S)"),
        ("galdepth_r_split_r2", "Optical Depth (galdepth_r) Deep vs Shallow"),
        ("spx_nobs_split_r2", "SPHEREx Coverage (spx_nobs) Deep vs Shallow"),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(15, 10.5), constrained_layout=True)

    for row_i, (skey, stitle) in enumerate(splits):
        for col_i, sname in enumerate(DEFAULT_SLICES):
            ax = axes[row_i, col_i]
            npz_path = null_dir / f"null_{sname}_{skey}.npz"
            if not npz_path.exists():
                ax.text(0.5, 0.5, "Split not available", ha="center", va="center", transform=ax.transAxes, color="0.5")
                if row_i == 0:
                    ax.set_title(SLICE_LABELS[sname])
                continue
            d = np.load(npz_path)
            k = d["k"]
            m = np.isfinite(k) & (k >= 0.015) & (k <= 0.22)
            p0_mean = 0.5 * (d["pk_A"][0, m] + d["pk_B"][0, m])
            p0_abs = np.maximum(np.abs(p0_mean), 1.0)
            dp0_pct = 100.0 * (d["pk_A"][0, m] - d["pk_B"][0, m]) / p0_abs
            sig0_pct = 100.0 * np.sqrt(d["sigma_pk_A"][0, m] ** 2 + d["sigma_pk_B"][0, m] ** 2) / p0_abs
            dp2_pct = 100.0 * (d["pk_A"][1, m] - d["pk_B"][1, m]) / p0_abs

            ax.fill_between(k[m], -2.0 * sig0_pct, 2.0 * sig0_pct, color="#1b9e77", alpha=0.15, label=r"$\pm 2\sigma$ Gauss ($P_0$)")
            ax.plot(k[m], dp0_pct, "-o", ms=2.5, lw=1.3, color="#1b9e77", label=r"$\Delta P_0 / P_0$ [%]")
            ax.plot(k[m], dp2_pct, "-s", ms=2.2, lw=1.1, color="#7570b3", alpha=0.85, label=r"$\Delta P_2 / P_0$ [%]")
            ax.axhline(0, color="k", lw=0.7)
            ax.axvline(0.02, color="r", ls=":", lw=0.8)
            ax.set_ylim(-25, 35)

            m_sci = (k[m] >= 0.02) & (k[m] <= 0.20)
            mean_frac = float(np.mean(dp0_pct[m_sci]))
            s = d["s"]
            ms = (s >= 20.0) & (s <= 80.0)
            xi_ratio = float(np.mean(d["xi_A"][0, ms] / np.maximum(np.abs(d["xi_B"][0, ms]), 1e-6)))
            ax.text(
                0.03,
                0.95,
                rf"$\langle \Delta P_0/P_0 \rangle = {mean_frac:+.1f}\%$" + "\n" + rf"$\langle \xi_{{0,A}}/\xi_{{0,B}} \rangle_{{20-80}} = {xi_ratio:.3f}$",
                transform=ax.transAxes,
                va="top",
                fontsize=8,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.85, ec="0.7"),
            )
            if row_i == 0:
                ax.set_title(SLICE_LABELS[sname])
            if col_i == 0:
                ax.set_ylabel(f"{stitle}\n" + r"$\Delta P_\ell / P_0\ [\%]$")
            if row_i == 2:
                ax.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
            if row_i == 0 and col_i == 0:
                ax.legend(fontsize=7.5, frameon=False, loc="lower right")

    fig.suptitle("LSx v0.92 3D Null Tests: Footprint & Depth Splits (r2 weights)", fontsize=13)
    fig.savefig(fig_dir / "fig4_null_tests_splits.png", dpi=160)
    plt.close(fig)


def fig_radial_smearing(smear_dir: Path, fig_dir: Path) -> None:
    """Plot truth-calibrated D_emp(k_par), observed vs predicted P_2/P_0, and xi(r_p, pi)."""
    with open(smear_dir / "radial_smearing_summary.json") as fh:
        summ = json.load(fh)["slices"]

    fig, axes = plt.subplots(3, 3, figsize=(15, 11), constrained_layout=True)
    for col_i, sname in enumerate(DEFAULT_SLICES):
        d = np.load(smear_dir / f"radial_smearing_{sname}.npz")
        info = summ[sname]
        c = SLICE_COLORS[sname]

        # Row 0: Empirical Fourier damping kernel D_emp(k_par)
        ax0 = axes[0, col_i]
        kp = d["k_par_grid"]
        ax0.plot(kp, d["D_emp"], color=c, lw=1.8, label="Truth all (w_sel)")
        if np.all(np.isfinite(d["D_emp_faint"])):
            ax0.plot(kp, d["D_emp_faint"], color="k", ls="--", lw=1.3, label="Truth faint (r >= 19.5)")
        ax0.axhline(0.5, color="0.6", ls=":", lw=0.8)
        ax0.set_xlim(0, 0.25)
        ax0.set_ylim(0, 1.05)
        ax0.set_xlabel(r"$k_\parallel\ [h\,\mathrm{Mpc}^{-1}]$")
        ax0.set_ylabel(r"$D_{\mathrm{emp}}(k_\parallel)$")
        ax0.set_title(
            f"{SLICE_LABELS[sname]}\n"
            + rf"$\sigma_{{\mathrm{{NMAD}}}}(\chi)={info['sigma_nmad_chi_mpc_h']:.1f}\ h^{{-1}}\mathrm{{Mpc}}$, "
            + rf"$k_{{\parallel,1/2}}={info['k_par_half_h_mpc']:.3f}$"
        )
        ax0.legend(fontsize=7.5, frameon=False)

        # Row 1: Observed P_2(k)/P_0(k) vs truth-calibrated prediction (blinded beta envelope)
        ax1 = axes[1, col_i]
        k = d["k"]
        m = np.isfinite(k) & (k >= 0.015) & (k <= 0.22)
        ax1.fill_between(
            k[m], d["ratio_pred_lo"][m], d["ratio_pred_hi"][m], color=c, alpha=0.2, label=r"Truth kernel ($\beta\in[0.25,0.55]$)"
        )
        ax1.plot(k[m], d["ratio_pred_nom"][m], color=c, lw=1.5, label=r"Truth ($\eta_\sigma=1.0$)")
        if np.all(np.isfinite(d["ratio_pred_faint"][m])):
            ax1.plot(k[m], d["ratio_pred_faint"][m], color="k", ls="--", lw=1.2, label=r"Faint truth ($r\geq 19.5$)")
        ax1.plot(
            k[m],
            d["ratio_pred_best"][m],
            color="#e7298a",
            ls="-.",
            lw=1.5,
            label=rf"Best $\eta_\sigma={info['eta_sigma_obs_over_truth_beta040']:.2f}$",
        )
        ax1.errorbar(k[m], d["ratio_obs"][m], yerr=d["ratio_err"][m], fmt="o", ms=3, color="k", alpha=0.85, label="LSx v0.92 obs")
        ax1.axhline(0, color="0.5", ls=":", lw=0.7)
        ax1.set_ylim(-1.6, 0.8)
        ax1.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
        ax1.set_ylabel(r"$P_2(k) / P_0(k)$")
        ax1.legend(fontsize=7.0, frameon=False, loc="lower left")

        # Row 2: Stacked radial profile xi(r_p in [5, 30], pi)
        ax2 = axes[2, col_i]
        ax2.plot(d["pi_abs"], d["xi_pi_sym"], "-o", ms=3, lw=1.4, color=c)
        ax2.axhline(0, color="0.5", ls=":", lw=0.7)
        ax2.axvline(info["xi_pi_halfmax_mpc_h"], color="#e7298a", ls="--", lw=1.1, label=rf"$\pi_{{1/2}}={info['xi_pi_halfmax_mpc_h']:.1f}\ h^{{-1}}\mathrm{{Mpc}}$")
        ax2.set_xlabel(r"$|\pi|\ [h^{-1}\,\mathrm{Mpc}]$")
        ax2.set_ylabel(r"$\langle \xi(r_p\in[5,30], \pi)\rangle$")
        ax2.legend(fontsize=8, frameon=False)

    fig.suptitle("LSx v0.92 Radial Photo-z Smearing Check vs Truth-Calibrated Kernel (Cosmology Blinded)", fontsize=13)
    fig.savefig(fig_dir / "fig5_radial_smearing_check.png", dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate diagnostic figures for LSx 3D full-shape clustering.")
    ap.add_argument("--sys-dir", type=Path, required=True)
    ap.add_argument("--meas-dir", type=Path, required=True)
    ap.add_argument("--null-dir", type=Path, required=True)
    ap.add_argument("--smear-dir", type=Path, required=True)
    ap.add_argument("--fig-dir", type=Path, required=True)
    args = ap.parse_args()

    args.fig_dir.mkdir(parents=True, exist_ok=True)
    fig_3d_multipoles_and_wp(args.meas_dir, args.fig_dir)
    fig_window_multipoles(args.meas_dir, args.fig_dir)
    fig_systematics_and_weights(args.sys_dir, args.meas_dir, args.fig_dir)
    fig_null_tests(args.null_dir, args.fig_dir)
    fig_radial_smearing(args.smear_dir, args.fig_dir)
    print(f"[figures] Wrote all 5 diagnostic figure sets to {args.fig_dir}", flush=True)


if __name__ == "__main__":
    main()
