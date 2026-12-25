"""Publication figures for the small-scale shear-ratio tapestry (strictly blind-safe)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common import chain_weights

DES_OUT = Path("/n23data1/cdaley/3x2pt/shear-ratio/out/des_y6")
UNIONS_MOCKS = Path("/n23data1/cdaley/3x2pt/shear-ratio/out/unions_mocks/unions_mocks_blinding_sys.json")
UNIONS_BLIND = Path("/n23data1/cdaley/3x2pt/shear-ratio/out/unions_blinded")
FIVEBAND_OUT = Path("/n23data1/cdaley/3x2pt/shear-ratio/out/fiveband_forecast/fiveband_forecast.json")
DES_RECIPE = Path(__file__).resolve().parents[1] / "config/des_y6.yaml"
UNIONS_RECIPE = Path(__file__).resolve().parents[1] / "config/unions_v2_lsx.yaml"


def _set_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "legend.fontsize": 9.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 160,
        }
    )


def _contour_2d(ax, x, y, w, color, label, ls="-", lw=2.0, fill_alpha=0.14):
    """Draw 68% and 95% weighted KDE/histogram contours."""
    from scipy.ndimage import gaussian_filter

    w = w / np.sum(w)
    mx, my = float(w @ x), float(w @ y)
    sx = float(np.sqrt(max(float(w @ (x - mx) ** 2), 1e-12)))
    sy = float(np.sqrt(max(float(w @ (y - my) ** 2), 1e-12)))
    rx = [mx - 3.8 * sx, mx + 3.8 * sx]
    ry = [my - 3.8 * sy, my + 3.8 * sy]
    H, xe, ye = np.histogram2d(x, y, bins=52, range=[rx, ry], weights=w)
    H = gaussian_filter(H.T, sigma=1.35)
    flat = np.sort(H.ravel())[::-1]
    cdf = np.cumsum(flat) / np.sum(flat)
    lvl68 = flat[np.searchsorted(cdf, 0.6827)]
    lvl95 = flat[np.searchsorted(cdf, 0.9545)]
    xc = 0.5 * (xe[:-1] + xe[1:])
    yc = 0.5 * (ye[:-1] + ye[1:])
    if fill_alpha > 0:
        ax.contourf(xc, yc, H, levels=[lvl68, H.max() * 1.01], colors=[color], alpha=fill_alpha)
    ax.contour(xc, yc, H, levels=[lvl95, lvl68], colors=[color], linestyles=[":", ls], linewidths=[lw * 0.85, lw])
    ax.plot([], [], color=color, ls=ls, lw=lw, label=label)


def _load_chain_cols(npz_path: Path, cols_wanted: list[str]):
    d = np.load(npz_path, allow_pickle=False)
    cols = [str(c) for c in d["columns"]]
    samples = np.asarray(d["samples"], float)
    w = chain_weights(cols, samples)
    return {c: samples[:, cols.index(c)] for c in cols_wanted if c in cols}, w


def plot_des_y6_validation(out_dir: Path):
    """3-panel DES Y6 validation: (a) SR data vs MAP, (b) S8-Om contours, (c) A1-A2 contours."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

    # Panel A: DES Y6 9-ratio data vs MAP (no-bin2 L0, L2, L3)
    val = json.loads((DES_OUT / "des_y6_sr_validation.json").read_text())
    sr9 = val["sr9_L0_L2_L3"]
    labels = sr9["labels"]
    x = np.arange(len(labels))
    data = np.array(sr9["data"])
    fid = np.array(sr9["fiducial"])
    err = np.array(sr9["sigma_data"])

    ax = axes[0]
    ax.errorbar(x, data, yerr=err, fmt="o", color="#1b4965", ms=5.5, capsize=3, label="DES Y6 public data")
    ax.plot(x, fid, "s--", color="#d95f02", ms=5, lw=1.3, label="CLOE TATT (3x2pt fid.)")
    ax.axhline(0.0, color="0.5", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl.replace(":", "\n") for lbl in labels], fontsize=7.8)
    ax.set_ylabel(r"Shear ratio $R^{(l_i, s_j, s_4)}$")
    ax.set_title("DES Y6 small-scale SR (2–6 Mpc/h)")
    ax.legend(frameon=False, loc="upper right")

    # Panel B & C: Contours (S8 vs Omega_m) and (A1 vs A2)
    summ = json.loads((DES_OUT / "des_y6_all_summary.json").read_text())
    sh_pct = summ.get("comparisons", {}).get("shear_tatt_sr9_vs_shear_tatt", {}).get("cosmo_relative", {}).get("S8", {}).get("pct_change")
    sh_sr_lbl = f"DES Y6 shear + SR9 ({sh_pct:+.1f}% σ(S8))" if sh_pct is not None else "DES Y6 shear + SR9"
    chains_to_plot = [
        ("shear_tatt", "DES Y6 shear (TATT)", "#6c757d", "--", 0.08),
        ("shear_tatt_sr9", sh_sr_lbl, "#0077b6", "-", 0.14),
        ("3x2pt_lin", "DES Y6 3x2pt (lin)", "#e76f51", "--", 0.08),
        ("3x2pt_lin_sr9", "DES Y6 3x2pt + SR9", "#2a9d8f", "-", 0.16),
    ]
    for name, lbl, col, ls, fa in chains_to_plot:
        p = DES_OUT / name / "chain.npz"
        if not p.exists():
            continue
        vals, w = _load_chain_cols(p, ["S8", "Omega_m", "A_IA", "A2_IA"])
        _contour_2d(axes[1], vals["Omega_m"], vals["S8"], w, col, lbl, ls=ls, fill_alpha=fa)
        _contour_2d(axes[2], vals["A_IA"], vals["A2_IA"], w, col, lbl, ls=ls, fill_alpha=fa)

    # Mark DES Y6 released 3x2pt mean
    pub = summ["released"]["des_pub_3x2pt_lin"]
    axes[1].errorbar(
        pub["Omega_m"]["mean"], pub["S8"]["mean"],
        xerr=pub["Omega_m"]["sd"], yerr=pub["S8"]["sd"],
        fmt="*", color="black", ms=9, capsize=3, zorder=10, label="DES Y6 pub. 3x2pt (lin)",
    )
    axes[2].errorbar(
        pub["A_IA"]["mean"], pub["A2_IA"]["mean"],
        xerr=pub["A_IA"]["sd"], yerr=pub["A2_IA"]["sd"],
        fmt="*", color="black", ms=9, capsize=3, zorder=10, label="DES Y6 pub. 3x2pt (lin)",
    )

    axes[1].set_xlim(0.21, 0.43)
    axes[1].set_ylim(0.725, 0.855)
    axes[1].set_xlabel(r"$\Omega_m$")
    axes[1].set_ylabel(r"$S_8$")
    axes[1].set_title(r"DES Y6 $(S_8, \Omega_m)$: 68% / 95% contours")
    axes[1].legend(frameon=True, framealpha=0.88, edgecolor="none", loc="upper right", fontsize=8.0)

    axes[2].set_xlim(-0.65, 1.35)
    axes[2].set_ylim(-2.1, 2.0)
    axes[2].set_xlabel(r"$A_1$ (NLA/TATT)")
    axes[2].set_ylabel(r"$A_2$ (TATT tidal torque)")
    axes[2].set_title(r"DES Y6 IA $(A_1, A_2)$ breaking degeneracy")
    axes[2].legend(frameon=True, framealpha=0.88, edgecolor="none", loc="upper right", fontsize=8.0)

    fig.tight_layout()
    fig.savefig(out_dir / "des_y6_sr_validation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_unions_blinded_nuisance(out_dir: Path):
    """Strictly blind-safe 3-panel UNIONS v2.0.1 blinded figure:
    (a) Per-bin A_IA_0..3 posteriors (no-SR vs +SR vs SR-only vs prior),
    (b) Free b_TA posteriors across real/harmonic/shear/SR-only,
    (c) 15-ratio standardized residual pulls (R_obs - R_MAP) / sigma_R.
    """
    summ = json.loads((UNIONS_BLIND / "unions_blinded_summary.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.5))

    # Panel A: A_IA_0..3
    ax = axes[0]
    bins = np.arange(4)
    prior_mu = [0.69, 0.73, 0.29, 0.01]
    prior_sd = [0.50, 0.50, 0.50, 0.50]
    ax.errorbar(bins - 0.24, prior_mu, yerr=prior_sd, fmt="s", color="0.6", capsize=3, label="Pop.-mix prior (±0.5)")

    series = [
        ("real_pb_freebta", "Real 3x2pt", "#e76f51", -0.11),
        ("real_pb_freebta_sr_geom", "Real + 4 geom. SR", "#f4a261", +0.02),
        ("real_pb_freebta_sr_xcov", "Real + 15 SR (xcov)", "#1b4965", +0.15),
        ("harm_pb_freebta_sr", "Harm. + 15 SR", "#2a9d8f", +0.28),
    ]
    for key, lbl, col, dx in series:
        if key not in summ["chains"]:
            continue
        p = summ["chains"][key]["params"]
        mus = [p[f"A_IA_{i}"]["mean"] for i in range(4)]
        sds = [p[f"A_IA_{i}"]["sd"] for i in range(4)]
        ax.errorbar(bins + dx, mus, yerr=sds, fmt="o", color=col, ms=5.5, capsize=3, label=lbl)
    ax.axhline(0.0, color="0.4", ls=":", lw=1.0)
    ax.set_xticks(bins)
    ax.set_xticklabels([f"S{i}" for i in range(4)])
    ax.set_ylabel(r"Per-bin IA amplitude $A_{\rm IA, i}$")
    ax.set_title("Blinded UNIONS v2.0.1: per-bin IA")
    ax.legend(frameon=False, fontsize=8.0, loc="lower left")

    # Panel B: b_TA posteriors
    ax = axes[1]
    bta_items = [
        ("shear_pb_freebta", "Shear"),
        ("shear_pb_freebta_sr", "Shear + 15 SR"),
        ("real_pb_freebta", "Real 3x2pt"),
        ("real_pb_freebta_sr_geom", "Real + 4 geom. SR"),
        ("real_pb_freebta_sr", "Real + 15 SR"),
        ("real_pb_freebta_sr_xcov", "Real + 15 SR (xcov)"),
        ("harm_pb_freebta", "Harm. 3x2pt"),
        ("harm_pb_freebta_sr", "Harm. + 15 SR"),
    ]
    ys, labels_b = [], []
    for idx, (key, lbl) in enumerate(bta_items):
        if key not in summ["chains"] or "b_TA" not in summ["chains"][key]["params"]:
            continue
        st = summ["chains"][key]["params"]["b_TA"]
        col = "#1b4965" if "sr" in key else "#e76f51"
        ax.errorbar(st["mean"], len(ys), xerr=st["sd"], fmt="o", color=col, ms=6, capsize=3)
        ys.append(len(ys))
        labels_b.append(lbl)
    ax.axvline(0.0, color="0.4", ls=":", lw=1.0, label=r"$b_{\rm TA}=0$")
    ax.axvline(1.0, color="0.6", ls="--", lw=1.0, label=r"$b_{\rm TA}=1$ (TATT def.)")
    ax.set_yticks(ys)
    ax.set_yticklabels(labels_b, fontsize=9.0)
    ax.set_xlim(-2.05, 2.05)
    ax.set_xlabel(r"Density-weighting $b_{\rm TA}$ (flat $[-2, 2]$)")
    ax.set_title(r"Blinded UNIONS v2.0.1: free $b_{\rm TA}$")
    ax.legend(frameon=False, fontsize=8.0, loc="lower right")

    # Panel C: Standardized residual pulls on the 15 blinded UNIONS ratios at baseline 3x2pt MAP
    # colored by geometric (non-overlapping) vs overlapping IA-sensitive ratios.
    from matplotlib.patches import Patch

    ax = axes[2]
    gof_key = "real_pb_freebta" if "real_pb_freebta" in summ["sr_gof"] else next(iter(summ["sr_gof"]))
    gof = summ["sr_gof"][gof_key]
    pulls = np.array(gof["pulls_sigma"])
    r_labels = gof["labels"]
    geom_set = {"L0:S1/S3", "L0:S2/S3", "L1:S2/S3", "L2:S2/S3"}
    xp = np.arange(len(pulls))
    cols_bar = ["#2a9d8f" if lbl in geom_set else "#c1121f" for lbl in r_labels]
    ax.bar(xp, pulls, color=cols_bar, alpha=0.88, width=0.68)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.axhspan(-2, 2, color="0.88", alpha=0.35, zorder=0)
    ax.set_xticks(xp)
    ax.set_xticklabels([lbl.replace(":", "\n") for lbl in r_labels], fontsize=6.6, rotation=0)
    ax.set_ylabel(r"$(R_{\rm obs} - R_{\rm 3\times 2pt\,MAP}) / \sigma_R$")
    sp = gof["split_consistency"]
    ax.set_title(
        f"Blinded SR pulls at 3x2pt MAP\n"
        f"(geom $\\chi^2$={sp['subset_a']['chi2']:.1f}/4, p={sp['subset_a']['pte']:.2f}; "
        f"ovlp={sp['subset_b']['chi2']:.1f}/11)"
    )
    ax.legend(
        handles=[
            Patch(facecolor="#2a9d8f", label="Geometric (4 ratios)"),
            Patch(facecolor="#c1121f", label="Overlapping (11 ratios)"),
        ],
        frameon=True,
        framealpha=0.88,
        edgecolor="none",
        fontsize=8.0,
        loc="upper left",
    )

    fig.tight_layout()
    fig.savefig(out_dir / "unions_blinded_sr_nuisance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_v2_vs_fiveband_gains(out_dir: Path):
    """3-panel forecast & systematics figure:
    (a) % tightening on S8, b_TA, A_IA_0..3, Delta z_0..3 for v2.0.1 vs 5-band 5,700 deg^2,
    (b) Small-scale systematic bias Delta S8 / sigma vs r_min (2, 3, 4 Mpc/h),
    (c) Throwaway blind leakage check on Delta S8 and nuisance params.
    """
    mocks = json.loads(UNIONS_MOCKS.read_text())
    fb = json.loads(FIVEBAND_OUT.read_text())
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))

    # Panel A: Fisher % error reduction from adding SR to real 3x2pt (data_alignment_per_bin_free_bta)
    ax = axes[0]
    m_key = "data_alignment_per_bin_free_bta"
    v2_base = mocks["ia_and_fisher"]["fisher_gains"][m_key]["real_3x2pt"]
    v2_sr = mocks["ia_and_fisher"]["fisher_gains"][m_key]["real_3x2pt_sr"]
    fb_base = fb["fisher"][m_key]["real_3x2pt"]
    fb_sr = fb["fisher"][m_key]["real_3x2pt_sr"]

    params = ["S8", "Omega_m", "b_TA", "A_IA_0", "A_IA_1", "A_IA_2", "A_IA_3", "delta_z_L0", "delta_z_L1", "delta_z_L2"]
    plabels = [r"$S_8$", r"$\Omega_m$", r"$b_{\rm TA}$", r"$A_{\rm IA,0}$", r"$A_{\rm IA,1}$", r"$A_{\rm IA,2}$", r"$A_{\rm IA,3}$", r"$\Delta z_0$", r"$\Delta z_1$", r"$\Delta z_2$"]
    pct_v2 = [100.0 * (v2_sr[p] / v2_base[p] - 1.0) for p in params]
    pct_fb = [100.0 * (fb_sr[p] / fb_base[p] - 1.0) for p in params]
    y = np.arange(len(params))
    h = 0.36
    ax.barh(y - h / 2, pct_v2, height=h, color="#457b9d", label="UNIONS v2.0.1 (4.1k deg², n=3.9)")
    ax.barh(y + h / 2, pct_fb, height=h, color="#e76f51", label="5-band full area (5.7k deg², n=13.3)")
    ax.axvline(0.0, color="black", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(plabels)
    ax.set_xlabel("Error-bar change from adding SR (%)")
    ax.set_title("Real 3x2pt + SR tightening (per-bin IA + free $b_{\\rm TA}$)")
    ax.legend(frameon=False, fontsize=8.0, loc="lower left")

    # Panel B: Small-scale systematics Delta S8 / sigma vs r_min (2, 3, 4 Mpc/h)
    ax = axes[1]
    sys_d = mocks["small_scale_systematics"]
    rmins = [2, 3, 4]
    conts = [
        ("nlbias_db2_045", "1-loop NL bias ($\\Delta b_2=0.45$)", "#d62828", "o"),
        ("baryon_logT_83", "Baryons ($\\log T_{\\rm AGN}=8.3$)", "#f77f00", "s"),
        ("point_mass_3e12", "Point mass ($3\\times 10^{12} M_\\odot$)", "#2a9d8f", "^"),
        ("omit_boost", "Omit boost factor", "#6c757d", "D"),
    ]
    for ck, lbl, col, mk in conts:
        vals = [abs(sys_d[f"rmin_{r}"]["contaminants"][ck]["dS8_sigma"]) for r in rmins]
        ax.plot(rmins, vals, f"{mk}-", color=col, lw=2.0, ms=6.5, label=lbl)
    ax.axhline(0.30, color="black", ls="--", lw=1.1, label=r"$0.3\sigma$ threshold")
    ax.set_xticks(rmins)
    ax.set_ylim(0.0, 0.37)
    ax.set_xlabel(r"SR lower cut $R_{\min}$ [$h^{-1}$ Mpc]")
    ax.set_ylabel(r"$|\Delta S_8| / \sigma(S_8)$ (3x2pt + SR MAP)")
    ax.set_title("Small-scale modeling bias vs $R_{\\min}$")
    ax.legend(frameon=True, framealpha=0.88, edgecolor="none", fontsize=8.0, loc="upper right")

    # Panel C: Throwaway blind leakage check (popmix_bta0 vs uniform_a083_bta1)
    ax = axes[2]
    bl = mocks["blinding_invariance"]
    cases = ["dS8_plus006", "dS8_minus006", "dS8_p004_dOm_m004"]
    clabels = [r"$\Delta S_8=+0.06$", r"$\Delta S_8=-0.06$", r"$+0.04,-0.04\Omega_m$"]
    xc = np.arange(len(cases))
    w = 0.34
    for i_t, (tname, tlbl, col) in enumerate([
        ("popmix_bta0", "Pop.-mix IA ($b_{\\rm TA}=0$)", "#2a9d8f"),
        ("uniform_a083_bta1", "Uniform IA ($A=0.83, b_{\\rm TA}=1$)", "#e76f51"),
    ]):
        leaks = [abs(bl[tname]["blinds"][c]["leak_in_rel_S8_sigma"]) for c in cases]
        ax.bar(xc + (i_t - 0.5) * w, leaks, width=w, color=col, label=tlbl)
    ax.axhline(0.1, color="0.4", ls=":", lw=1.0, label=r"$0.1\sigma$ leak")
    ax.set_xticks(xc)
    ax.set_xticklabels(clabels, fontsize=8.8)
    ax.set_ylabel(r"$|\Delta S_8^{\rm blind} - \Delta S_8^{\rm unblind}| / \sigma(S_8)$")
    ax.set_title("Throwaway-blind invariance of $\\Delta S_8$(+SR)")
    ax.legend(frameon=False, fontsize=8.0, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_dir / "unions_sr_forecast_and_sys.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_radial_la_vs_nla(out_dir: Path):
    """4-panel blind-safe radial shear-ratio profile (2-35 Mpc/h) diagnosing 1-halo IA damping:
    UNIONS L1:S0/S3, L2:S0/S3, L3:S1/S3 (plus DES Y6 L0:S0/S3), comparing blinded data
    against pure lensing, nonlinear NLA(P_nl), and 2-halo linear LA(P_lin).
    """
    import copy

    import jax.numpy as jnp
    import sacc
    from cloelib.cosmology import cosmopower_jax_traced as traced

    from sp_validation import sacc_io
    from sp_validation.cloe import data as cloe_data
    from sp_validation.cloe import shear_ratio as sr
    from sp_validation.cloe import theory as cloe_theory
    from sp_validation.cloe.survey import Survey
    from sp_validation.cloe.systematics import NzModes

    def _lin_pert(pert):
        emu = pert._linear_emulator
        nodes = np.log(np.asarray(emu.k_emu, float))
        lnk = np.log(np.asarray(pert.k, float))
        inside = np.clip(lnk, nodes[0], nodes[-1])
        mat = np.asarray(traced.spline_matrix(nodes, inside), float)
        lnp_emu = np.log(np.asarray(pert._linear_spectrum(pert.z, emu.k_emu, cold=False), float))
        lnp_lin = lnp_emu @ mat.T
        lo = (lnp_emu[:, 1:2] - lnp_emu[:, 0:1]) / (nodes[1] - nodes[0])
        hi = (lnp_emu[:, -1:] - lnp_emu[:, -2:-1]) / (nodes[-1] - nodes[-2])
        lnp_lin = (
            lnp_lin
            + lo * np.minimum(lnk[None, :] - nodes[0], 0.0)
            + hi * np.maximum(lnk[None, :] - nodes[-1], 0.0)
        )
        p_lin = copy.copy(pert)
        p_lin.lnp = jnp.asarray(lnp_lin, dtype=pert.lnp.dtype)
        return p_lin

    def _pred(th, p_nl, p_lin, nz_arr, pdict, *, lin_ia: bool):
        def gp(n, d=0.0):
            return jnp.asarray(pdict.get(n, d), float)

        if not lin_ia:
            cls = th._project(gp, p_nl, nz_arr)
        else:
            p0 = {**pdict, "A_IA": 0.0, "A2_IA": 0.0, "b_TA": 0.0}
            for i in range(4):
                if f"A_IA_{i}" in p0:
                    p0[f"A_IA_{i}"] = 0.0

            def gp0(n, d=0.0):
                return jnp.asarray(p0.get(n, d), float)

            cls = (
                th._project(gp0, p_nl, nz_arr)
                + th._project(gp, p_lin, nz_arr)
                - th._project(gp0, p_lin, nz_arr)
            )
        return np.asarray(
            jnp.einsum("pbl,pl->pb", th._operators, cls).reshape(-1)[th._selection], float
        )

    # UNIONS v2.0.1 blinded radial profile
    sv = Survey.load(str(UNIONS_RECIPE), "data_alignment_per_bin_free_bta")
    s_u = sacc_io.load(
        "/n23data1/cdaley/3x2pt/unions-v2.0.1-elais/unions/data-unions/real/vector.sacc",
        blind="unions",
    )
    nz_u, _ = NzModes.load(sv["probe"]["nz_modes"])
    fid = {**sv.truth, "b_TA": 1.0}
    sr_w = sr.build_shear_ratio_data(
        s_u,
        engine=sv["probe"]["engine"],
        reference=sv.reference,
        fiducial=fid,
        fixed=sv.fixed,
        ratios=[(1, 0, 3), (2, 0, 3), (3, 1, 3)],
        r_min=1.5,
        r_max=35.0,
        xi_operator="angular",
        xi_lmax=25000,
        ia_model="TATT",
        ia_z_pivot=0.62,
        magnification=True,
        n_massive_nu=1,
        nz_modes=nz_u,
        galaxies_trace="cb",
        nbody_power=True,
        cov_method="analytic",
    )
    summ_u = json.loads((UNIONS_BLIND / "unions_blinded_summary.json").read_text())
    p_base = summ_u["chains"]["real_pb_freebta"]["params"]
    base_p = {k: v for k, v in sv.truth.items() if k not in ("A_IA", "eta_IA")}
    base_p.update(
        {
            f"A_IA_{i}": p_base[f"A_IA_{i}"]["mean"]
            for i in range(4)
        }
    )
    base_p.update({"b_TA": 0.0, "A2_IA": 0.0, "eta2_IA": 0.0})
    fid_u = sr._normalize_fiducial_params(
        sv.reference,
        sv.fixed,
        base_p,
        gc_bins=sr_w.vector.gc_bins,
        wl_bins=sr_w.vector.wl_bins,
        nz_modes=nz_u,
        n_massive_nu=1,
        feedback=True,
    )
    th_u = cloe_theory.CloeTheory(
        sr_w.vector,
        basis=sr.Basis.from_names(fid_u),
        m_nu=fid_u.get("m_nu"),
        correction_reference=sv.reference,
    )
    def gp_u(n, d=0.0):
        return jnp.asarray(fid_u.get(n, d), float)

    pert_u = th_u._make_perturbations(th_u.cosmology(gp_u)).with_nbody_power(0.0)
    pert_u_lin = _lin_pert(pert_u)
    nz_u_arr, _ = th_u.nz_model.evaluate(gp_u)
    gt_u_obs = np.asarray(sr_w.vector.data, float)
    cov_u = np.asarray(sr_w.vector.cov, float)
    gt_u_0 = _pred(
        th_u,
        pert_u,
        pert_u_lin,
        nz_u_arr,
        {**fid_u, "A_IA_0": 0.0, "A_IA_1": 0.0, "A_IA_2": 0.0, "A_IA_3": 0.0},
        lin_ia=False,
    )
    gt_u_nla = _pred(th_u, pert_u, pert_u_lin, nz_u_arr, fid_u, lin_ia=False)
    gt_u_la = _pred(th_u, pert_u, pert_u_lin, nz_u_arr, fid_u, lin_ia=True)
    chi_u = cloe_data._lens_chi_bar(s_u, sv.reference)

    # DES Y6 L0:S0/S3 public radial profile
    sv_d = Survey.load(str(DES_RECIPE))
    s_d = sacc.Sacc.load_fits("/n23data1/cdaley/3x2pt/des/y6/public.sacc")
    nz_d, _ = NzModes.load(sv_d["probe"]["nz_modes"])
    fid_d = sr._normalize_fiducial_params(
        sv_d.reference,
        sv_d.fixed,
        sv_d.truth,
        gc_bins=list(range(sv_d.n_lens)),
        wl_bins=list(range(sv_d.n_source)),
        n_massive_nu=3,
    )
    fid_d.update({"A_IA": 0.45, "A2_IA": -0.66, "eta_IA": -0.35, "eta2_IA": -1.13, "b_TA": 1.0})
    sr_d = sr.build_shear_ratio_data(
        s_d,
        engine=sv_d["probe"]["engine"],
        reference=sv_d.reference,
        fiducial=fid_d,
        fixed=sv_d.fixed,
        ratios=[(0, 0, 3)],
        r_min=1.5,
        r_max=35.0,
        xi_operator="angular",
        xi_lmax=40000,
        ia_model="TATT",
        ia_z_pivot=0.3,
        magnification=True,
        n_massive_nu=3,
        nz_modes=nz_d,
        cov_method="analytic",
    )
    th_d = cloe_theory.CloeTheory(
        sr_d.vector,
        basis=sr.Basis.from_names(fid_d),
        m_nu=fid_d.get("m_nu"),
        correction_reference=sv_d.reference,
    )
    def gp_d(n, d=0.0):
        return jnp.asarray(fid_d.get(n, d), float)

    pert_d = th_d._make_perturbations(th_d.cosmology(gp_d))
    pert_d_lin = _lin_pert(pert_d)
    nz_d_arr, _ = th_d.nz_model.evaluate(gp_d)
    gt_d_obs = np.asarray(sr_d.vector.data, float)
    cov_d = np.asarray(sr_d.vector.cov, float)
    gt_d_0 = _pred(
        th_d,
        pert_d,
        pert_d_lin,
        nz_d_arr,
        {**fid_d, "A_IA": 0.0, "A2_IA": 0.0, "b_TA": 0.0},
        lin_ia=False,
    )
    gt_d_tatt = _pred(th_d, pert_d, pert_d_lin, nz_d_arr, fid_d, lin_ia=False)
    gt_d_la = _pred(
        th_d,
        pert_d,
        pert_d_lin,
        nz_d_arr,
        {**fid_d, "A2_IA": 0.0, "b_TA": 0.0},
        lin_ia=True,
    )
    chi_d = cloe_data._lens_chi_bar(s_d, sv_d.reference)

    fig, axes = plt.subplots(1, 4, figsize=(15.6, 4.0))
    panels = [
        (axes[0], "UNIONS L1:S0/S3 (blinded)", sr_w.specs[0], chi_u, gt_u_obs, cov_u, gt_u_0, gt_u_nla, gt_u_la, "NLA ($P_{\\rm NL}$)"),
        (axes[1], "UNIONS L2:S0/S3 (blinded)", sr_w.specs[1], chi_u, gt_u_obs, cov_u, gt_u_0, gt_u_nla, gt_u_la, "NLA ($P_{\\rm NL}$)"),
        (axes[2], "UNIONS L3:S1/S3 (blinded)", sr_w.specs[2], chi_u, gt_u_obs, cov_u, gt_u_0, gt_u_nla, gt_u_la, "NLA ($P_{\\rm NL}$)"),
        (axes[3], "DES Y6 L0:S0/S3 (public)", sr_d.specs[0], chi_d, gt_d_obs, cov_d, gt_d_0, gt_d_tatt, gt_d_la, "DES Y6 TATT ($b_{\\rm TA}=1$)"),
    ]
    for idx, (ax, title, sp, chi_map, g_obs, c_gt, g0, g_nl, g_la, nl_lbl) in enumerate(panels):
        r_mpc = chi_map[f"G{sp.lens}"] * np.radians(sp.theta / 60.0)
        pn, pd = sp.num_pos, sp.den_pos
        ro = g_obs[pn] / g_obs[pd]
        gn0, gd0 = g0[pn], g0[pd]
        c_nn = np.diag(c_gt)[pn]
        c_dd = np.diag(c_gt)[pd]
        c_nd = c_gt[pn, pd]
        sg = np.sqrt(np.maximum(c_nn / gd0**2 + gn0**2 * c_dd / gd0**4 - 2 * gn0 * c_nd / gd0**3, 1e-12))
        ax.axvspan(2.0, 6.0, color="#ffd166", alpha=0.22, label="SR zone (2–6 Mpc/h)" if idx == 0 else None)
        ax.axvline(6.0, color="0.45", ls=":", lw=1.0)
        ax.plot(r_mpc, gn0 / gd0, ":", color="0.45", lw=1.5, label="Pure lensing ($A_{\\rm IA}=0$)")
        ax.plot(r_mpc, g_nl[pn] / g_nl[pd], "--", color="#d62828", lw=2.0, label=nl_lbl)
        ax.plot(r_mpc, g_la[pn] / g_la[pd], "-", color="#2a9d8f", lw=2.2, label="2-halo IA ($P_{\\rm lin}$)")
        ax.errorbar(r_mpc, ro, yerr=sg, fmt="o", color="#1b4965", ms=4.8, capsize=2.5, label="Data")
        ax.set_xscale("log")
        ax.set_xlim(1.8, 38.0)
        ax.set_xticks([2, 4, 6, 10, 20, 35])
        ax.set_xticklabels(["2", "4", "6", "10", "20", "35"])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlabel(r"Projected scale $R_p$ [$h^{-1}$ Mpc]")
        if idx == 0:
            ax.set_ylabel(r"Shear ratio $R(R_p) = \gamma_t^{\rm num}/\gamma_t^{S_3}$")
        ax.set_title(title)
        ax.legend(frameon=True, framealpha=0.88, edgecolor="none", fontsize=7.6, loc="lower left")

    fig.tight_layout()
    fig.savefig(out_dir / "radial_la_vs_nla_diagnosis.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("/n23data1/cdaley/3x2pt/shear-ratio/out/plots"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    _set_style()
    plot_des_y6_validation(args.out)
    plot_unions_blinded_nuisance(args.out)
    plot_v2_vs_fiveband_gains(args.out)
    plot_radial_la_vs_nla(args.out)
    print("Plots written to", args.out)


if __name__ == "__main__":
    main()
