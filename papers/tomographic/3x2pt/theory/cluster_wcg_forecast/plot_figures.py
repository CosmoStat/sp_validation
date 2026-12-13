"""Generate publication-quality figures for the UNIONS 3x2pt + Cluster (N + WL + w_cg) forecast."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

from .config import default_cluster_surveys, load_lens_bins, load_unions_source_bins
from .model_3x2pt_and_clusters import JointCluster3x2ptModel


def _draw_ellipse(
    ax,
    mean_x,
    mean_y,
    sig_x,
    sig_y,
    corr,
    color,
    label,
    ls="-",
    lw=2.0,
    fill=False,
    alpha=0.14,
):
    cov2 = np.array(
        [[sig_x**2, corr * sig_x * sig_y], [corr * sig_x * sig_y, sig_y**2]]
    )
    vals, vecs = np.linalg.eigh(cov2)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    # 68% CL for 2D Gaussian: sqrt(2.30) = 1.515
    scale = np.sqrt(2.30)
    w, h = 2.0 * scale * np.sqrt(vals)
    if fill:
        ax.add_patch(
            Ellipse(
                (mean_x, mean_y),
                w,
                h,
                angle=angle,
                facecolor=color,
                edgecolor="none",
                alpha=alpha,
            )
        )
    ax.add_patch(
        Ellipse(
            (mean_x, mean_y),
            w,
            h,
            angle=angle,
            facecolor="none",
            edgecolor=color,
            lw=lw,
            ls=ls,
            label=label,
        )
    )


def make_all_figures(results_path: Path | None = None) -> list[Path]:
    if results_path is None:
        results_path = (
            Path(__file__).resolve().parent
            / "results"
            / "cluster_3x2pt_forecast_results.json"
        )
    out_dir = results_path.parent
    data = json.loads(results_path.read_text())

    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.labelsize": 11.5,
            "axes.titlesize": 12.0,
            "legend.fontsize": 9.2,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.dpi": 180,
        }
    )

    saved: list[Path] = []

    # -------------------------------------------------------------------------
    # Figure 1: (Omega_m, S_8) ellipses + FoM ladder across probes & variants
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0))
    om0, s80 = 0.3153, 0.8315

    r_prior = data["ladder_results"]["prior_bsel_0.05"]
    r_free = data["ladder_results"]["free_bsel0"]

    specs = [
        (r_prior["3x2pt"], "#4c72b0", "UNIONS 3x2pt alone", "-", True),
        (r_prior["N+WL"], "#dd8452", "Clusters (N + WL) alone", "--", False),
        (r_prior["3x2pt+N+WL"], "#55a868", "3x2pt + N + WL", "-.", False),
        (
            r_free["3x2pt+N+WL+wcg"],
            "#8172b3",
            r"3x2pt + N + WL + $w_{cg}$ (free $b_{\rm sel}$)",
            ":",
            False,
        ),
        (
            r_prior["3x2pt+N+WL+wcg"],
            "#c44e52",
            r"3x2pt + N + WL + $w_{cg}$ ($\sigma_{b_{\rm sel}}=0.05$)",
            "-",
            True,
        ),
    ]
    for r, col, lbl, ls, fl in specs:
        s = r["sigmas"]
        _draw_ellipse(
            ax1,
            om0,
            s80,
            s["omega_m"],
            s["S_8"],
            r["corr_om_s8"],
            col,
            lbl,
            ls=ls,
            fill=fl,
        )

    ax1.plot(om0, s80, "k+", ms=7, mew=1.5)
    ax1.set_xlim(om0 - 0.048, om0 + 0.048)
    ax1.set_ylim(s80 - 0.032, s80 + 0.032)
    ax1.set_xlabel(r"$\Omega_m$")
    ax1.set_ylabel(r"$S_8 = \sigma_8 \sqrt{\Omega_m / 0.3}$")
    ax1.set_title(r"68% CL ($\Omega_m, S_8$) — UNIONS v2 + LSx/frostz + AMICO")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Right panel: FoM bar comparison
    bar_items = [
        (
            "UNIONS 3x2pt (LSx 5-bin)",
            data["comparisons"]["lsx5_amico20"]["results"]["3x2pt"]["fom_om_s8"],
            "#9ecae1",
        ),
        ("UNIONS 3x2pt (LSx+frostz 6-bin)", r_prior["3x2pt"]["fom_om_s8"], "#4c72b0"),
        ("Clusters N + WL alone", r_prior["N+WL"]["fom_om_s8"], "#dd8452"),
        ("3x2pt + N + WL", r_prior["3x2pt+N+WL"]["fom_om_s8"], "#55a868"),
        ("3x2pt + N + WL + w_cc", r_prior["3x2pt+N+WL+wcc"]["fom_om_s8"], "#937860"),
        (
            "3x2pt + N + WL + w_cg (free b_sel)",
            r_free["3x2pt+N+WL+wcg"]["fom_om_s8"],
            "#8172b3",
        ),
        (
            "3x2pt + N + WL + w_cg (LSx 5-bin)",
            data["comparisons"]["lsx5_amico20"]["results"]["3x2pt+N+WL+wcg"][
                "fom_om_s8"
            ],
            "#f4a582",
        ),
        (
            "3x2pt + N + WL + w_cg (redMaPPer)",
            data["comparisons"]["lsx_frostz6_redmapper20"]["results"]["3x2pt+N+WL+wcg"][
                "fom_om_s8"
            ],
            "#d6604d",
        ),
        (
            "3x2pt + N + WL + w_cg (AMICO >=20)",
            r_prior["3x2pt+N+WL+wcg"]["fom_om_s8"],
            "#c44e52",
        ),
        (
            "3x2pt + N + WL + w_cg (AMICO >=10)",
            data["comparisons"]["lsx_frostz6_amico10"]["results"]["3x2pt+N+WL+wcg"][
                "fom_om_s8"
            ],
            "#8b0000",
        ),
    ]
    labels = [b[0] for b in bar_items]
    vals = [b[1] for b in bar_items]
    cols = [b[2] for b in bar_items]
    y = np.arange(len(labels))
    ax2.barh(y, vals, color=cols, edgecolor="k", linewidth=0.5, alpha=0.9)
    for yi, v in zip(y, vals):
        ax2.text(v * 1.015, yi, f"{v:,.0f}", va="center", fontsize=8.8)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=8.8)
    ax2.set_xlim(0, max(vals) * 1.18)
    ax2.set_xlabel(
        r"$\mathrm{FoM}(\Omega_m, S_8) = [\det \mathrm{Cov}(\Omega_m, S_8)]^{-1/2}$"
    )
    ax2.set_title("Probe & Survey Architecture Comparison")

    fig.tight_layout()
    p1 = out_dir / "fig1_probe_ladder_and_fom.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(p1)

    # -------------------------------------------------------------------------
    # Figure 2: Mass-richness & selection self-calibration
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    cl_params = ["ln_lambda0", "alpha_M", "gamma_z", "sigma_int", "b_sel0"]
    cl_labels = [
        r"$\ln \lambda_0$",
        r"$\alpha_M$",
        r"$\gamma_z$",
        r"$\sigma_{\rm int}$",
        r"$b_{{\rm sel},0}$",
    ]
    probe_compare = [
        ("N + WL", r_free["N+WL"], "#dd8452"),
        ("N + WL + w_cg", r_free["N+WL+wcg"], "#8172b3"),
        ("3x2pt + N + WL", r_free["3x2pt+N+WL"], "#55a868"),
        ("3x2pt + N + WL + w_cg", r_free["3x2pt+N+WL+wcg"], "#c44e52"),
    ]
    x = np.arange(len(cl_params))
    w_bar = 0.19
    for idx_p, (plbl, pdict, col) in enumerate(probe_compare):
        sigs = [pdict["sigmas"].get(k, np.nan) for k in cl_params]
        ax1.bar(
            x + (idx_p - 1.5) * w_bar,
            sigs,
            width=w_bar,
            color=col,
            label=plbl,
            edgecolor="k",
            lw=0.4,
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(cl_labels)
    ax1.set_ylabel(r"Marginalized $1\sigma$ uncertainty (free $b_{{\rm sel},0}$)")
    ax1.set_title("Mass-Richness & Selection Self-Calibration")
    ax1.set_yscale("log")
    ax1.set_ylim(0.01, 0.55)
    ax1.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.92, fontsize=8.4)

    # Right panel: FoM & sigma(sigma_int) vs prior on b_sel0
    grid = data["self_cal_bsel_grid"]
    keys = ["fixed_0", "prior_0.02", "prior_0.05", "prior_0.10", "prior_0.20", "free"]
    xlbls = ["0\n(fixed)", "0.02", "0.05", "0.10", "0.20", r"$\infty$" + "\n(free)"]
    foms = [grid[k]["fom_om_s8"] for k in keys]
    sig_sints = [grid[k]["sigmas"]["sigma_int"] for k in keys]
    xg = np.arange(len(keys))

    color_fom = "#c44e52"
    color_sint = "#4c72b0"
    ax2.plot(
        xg,
        foms,
        "o-",
        color=color_fom,
        lw=2.2,
        ms=6.5,
        label=r"$\mathrm{FoM}(\Omega_m, S_8)$",
    )
    ax2.axhline(
        r_prior["3x2pt"]["fom_om_s8"],
        color="0.4",
        ls="--",
        lw=1.3,
        label="3x2pt alone FoM",
    )
    ax2.set_xticks(xg)
    ax2.set_xticklabels(xlbls)
    ax2.set_xlabel(
        r"External prior on optical selection bias $\sigma_{\rm prior}(b_{{\rm sel},0})$"
    )
    ax2.set_ylabel(r"$\mathrm{FoM}(\Omega_m, S_8)$", color=color_fom)
    ax2.tick_params(axis="y", labelcolor=color_fom)
    ax2.set_title(r"Sensitivity to Optical Selection-Bias Prior ($b_{{\rm sel},0}$)")

    ax2b = ax2.twinx()
    ax2b.plot(
        xg,
        sig_sints,
        "s--",
        color=color_sint,
        lw=2.0,
        ms=6.0,
        label=r"$\sigma(\sigma_{\rm int})$",
    )
    ax2b.set_ylabel(r"Marginalized $\sigma(\sigma_{\rm int})$", color=color_sint)
    ax2b.tick_params(axis="y", labelcolor=color_sint)
    ax2b.grid(False)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    ax2.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="center right",
        frameon=True,
        framealpha=0.92,
    )

    fig.tight_layout()
    p2 = out_dir / "fig2_mass_richness_self_calibration.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(p2)

    # -------------------------------------------------------------------------
    # Figure 3: Real-space w_cg(theta) + Nonlinear projection-bias stress test
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))

    sb, dz_cov = load_unions_source_bins()
    lb = load_lens_bins("lsx_frostz_6bin")
    cs = default_cluster_surveys()["amico_unions"]
    m = JointCluster3x2ptModel(sb, lb, cs, dz_cov, include_wcc=False)
    p0 = m.default_params()
    theta_arcmin = np.geomspace(2.0, 90.0, 28)
    lam_labels = [
        r"$\lambda \in [20, 30]$",
        r"$\lambda \in [30, 45]$",
        r"$\lambda \in [45, 70]$",
        r"$\lambda \in [70, 200]$",
    ]
    pal = ["#4c72b0", "#55a868", "#dd8452", "#c44e52"]
    # Plot z-bin 1 (0.35-0.50) x lens bin 2 (L3_lsx 0.317-0.450)
    for ilam in range(4):
        wcg = m.compute_real_space_wcg(
            p0, iz=1, ilam=ilam, ilens=2, theta_arcmin=theta_arcmin
        )
        ax1.loglog(
            theta_arcmin,
            np.maximum(wcg, 1e-6),
            lw=2.0,
            color=pal[ilam],
            label=lam_labels[ilam],
        )
    # Mark KP4 r_p = 5 Mpc cut at z = 0.425 (~14.8 arcmin)
    ax1.axvline(14.8, color="k", ls="--", lw=1.3, label=r"KP4 cut $r_p = 5\,$Mpc")
    ax1.axvspan(2.0, 14.8, color="0.85", alpha=0.45)
    ax1.set_xlabel(r"Angular separation $\theta$ [arcmin]")
    ax1.set_ylabel(
        r"$w_{cg}(\theta)$  ($z_c \in [0.35, 0.50] \times \mathrm{L3}_{\rm LSx}$)"
    )
    ax1.set_title(r"Cluster-Galaxy Cross-Clustering $w_{cg}(\theta)$ by Richness")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92)

    # Right panel: Projection-bias injection test
    inj = data["validation"]["gate5_projection_bias_injection"]
    cases = [
        ("Fixed $b_{\\rm sel}=1$\n(unmodeled)", "fixed_bsel_1 (unmodeled)"),
        ("Free $b_{{\\rm sel},0}$\nonly", "free_bsel0_only"),
        (
            "Prior $\\sigma=0.15$\n($b_{{\\rm sel},0}, \\alpha_{\\rm sel}$)",
            "prior_bsel0_0.15_alpha_0.15",
        ),
        ("Free\n($b_{{\\rm sel},0}, \\alpha_{\\rm sel}$)", "free_bsel0_and_alpha_sel"),
    ]
    xc = np.arange(len(cases))
    ds8_sig = [abs(inj[k]["d_S8_sigma"]) for _, k in cases]
    dom_sig = [abs(inj[k]["d_omega_m_sigma"]) for _, k in cases]
    ax2.bar(
        xc - 0.18,
        ds8_sig,
        width=0.34,
        color="#c44e52",
        label=r"$|\Delta S_8| / \sigma(S_8)$",
        edgecolor="k",
        lw=0.5,
    )
    ax2.bar(
        xc + 0.18,
        dom_sig,
        width=0.34,
        color="#4c72b0",
        label=r"$|\Delta \Omega_m| / \sigma(\Omega_m)$",
        edgecolor="k",
        lw=0.5,
    )
    ax2.axhline(
        0.25, color="k", ls="--", lw=1.2, label=r"$0.25\sigma$ UNIONS bias gate"
    )
    for xi, a, b in zip(xc, ds8_sig, dom_sig):
        ax2.text(xi - 0.18, a + 0.08, f"{a:.2f}", ha="center", fontsize=8.5)
        ax2.text(xi + 0.18, b + 0.08, f"{b:.2f}", ha="center", fontsize=8.5)
    ax2.set_xticks(xc)
    ax2.set_xticklabels([c[0] for c in cases], fontsize=9.0)
    ax2.set_ylabel(r"Parameter bias $|\Delta\theta| / \sigma(\theta)$")
    ax2.set_ylim(0.0, 2.10)
    ax2.set_title(
        r"Projection-Bias Stress Test ($b_{{\rm sel},0}=1.15, \alpha_{\rm sel}=-0.10$)"
    )
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

    fig.tight_layout()
    p3 = out_dir / "fig3_projection_bias_and_wcg_profiles.png"
    fig.savefig(p3)
    plt.close(fig)
    saved.append(p3)

    return saved


if __name__ == "__main__":
    paths = make_all_figures()
    for p in paths:
        print(f"Saved {p}")
