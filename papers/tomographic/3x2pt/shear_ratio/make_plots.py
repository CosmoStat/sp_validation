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

    qx = np.quantile(x, [0.002, 0.998])
    qy = np.quantile(y, [0.002, 0.998])
    pad_x = 0.08 * (qx[1] - qx[0])
    pad_y = 0.08 * (qy[1] - qy[0])
    H, xe, ye = np.histogram2d(
        x, y, bins=48, range=[[qx[0] - pad_x, qx[1] + pad_x], [qy[0] - pad_y, qy[1] + pad_y]], weights=w
    )
    H = gaussian_filter(H.T, sigma=1.4)
    flat = np.sort(H.ravel())[::-1]
    cdf = np.cumsum(flat) / np.sum(flat)
    lvl68 = flat[np.searchsorted(cdf, 0.6827)]
    lvl95 = flat[np.searchsorted(cdf, 0.9545)]
    xc = 0.5 * (xe[:-1] + xe[1:])
    yc = 0.5 * (ye[:-1] + ye[1:])
    if fill_alpha > 0:
        ax.contourf(xc, yc, H, levels=[lvl68, H.max() * 1.01], colors=[color], alpha=fill_alpha)
    ax.contour(xc, yc, H, levels=[lvl95, lvl68], colors=[color], linestyles=[":", ls], linewidths=[lw * 0.8, lw])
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

    axes[1].set_xlabel(r"$\Omega_m$")
    axes[1].set_ylabel(r"$S_8$")
    axes[1].set_title(r"DES Y6 $(S_8, \Omega_m)$: 68% / 95% contours")
    axes[1].legend(frameon=False, loc="best", fontsize=8.0)

    axes[2].set_xlabel(r"$A_1$ (NLA/TATT)")
    axes[2].set_ylabel(r"$A_2$ (TATT tidal torque)")
    axes[2].set_title(r"DES Y6 IA $(A_1, A_2)$ breaking degeneracy")
    axes[2].legend(frameon=False, loc="best", fontsize=8.0)

    fig.tight_layout()
    fig.savefig(out_dir / "des_y6_sr_validation.png", dpi=180, bbox_inches="tight")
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
        ("sr_only_pb_freebta", "SR only (2–6 Mpc/h)", "#9b5de5", -0.08),
        ("real_pb_freebta", "Real 3x2pt", "#e76f51", +0.08),
        ("real_pb_freebta_sr", "Real 3x2pt + SR", "#1b4965", +0.22),
        ("harm_pb_freebta_sr", "Harm. 3x2pt + SR", "#2a9d8f", +0.34),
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
        ("sr_only_pb_freebta", "SR only"),
        ("shear_pb_freebta", "Shear"),
        ("shear_pb_freebta_sr", "Shear + SR"),
        ("real_pb_freebta", "Real 3x2pt"),
        ("real_pb_freebta_sr", "Real 3x2pt + SR"),
        ("real_pb_freebta_sr_xcov", "Real + SR (xcov)"),
        ("harm_pb_freebta", "Harm. 3x2pt"),
        ("harm_pb_freebta_sr", "Harm. 3x2pt + SR"),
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

    # Panel C: Standardized residual pulls on the 15 blinded UNIONS ratios at joint MAP
    ax = axes[2]
    gof_key = "real_pb_freebta_sr" if "real_pb_freebta_sr" in summ["sr_gof"] else next(iter(summ["sr_gof"]))
    gof = summ["sr_gof"][gof_key]
    pulls = np.array(gof["pulls_sigma"])
    r_labels = gof["labels"]
    xp = np.arange(len(pulls))
    cols_bar = ["#d62828" if abs(v) > 2.0 else "#1b4965" for v in pulls]
    ax.bar(xp, pulls, color=cols_bar, alpha=0.85, width=0.68)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.axhspan(-1, 1, color="0.85", alpha=0.35, zorder=0)
    ax.axhspan(-2, 2, color="0.92", alpha=0.25, zorder=0)
    ax.set_xticks(xp)
    ax.set_xticklabels([lbl.replace(":", "\n") for lbl in r_labels], fontsize=6.8, rotation=0)
    ax.set_ylabel(r"$(R_{\rm obs} - R_{\rm MAP}) / \sigma_R$")
    ax.set_title(
        f"Blinded UNIONS SR pulls\n"
        f"($\\chi^2$/dof = {gof['chi2_sr_at_map']:.1f}/{gof['n_ratios']}, PTE = {gof['pte']:.2f})"
    )

    fig.tight_layout()
    fig.savefig(out_dir / "unions_blinded_sr_nuisance.png", dpi=180, bbox_inches="tight")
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
    ax.set_xlabel(r"SR lower cut $R_{\min}$ [$h^{-1}$ Mpc]")
    ax.set_ylabel(r"$|\Delta S_8| / \sigma(S_8)$ (3x2pt + SR MAP)")
    ax.set_title("Small-scale modeling bias vs $R_{\\min}$")
    ax.legend(frameon=False, fontsize=8.0, loc="upper right")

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
    fig.savefig(out_dir / "unions_sr_forecast_and_sys.png", dpi=180, bbox_inches="tight")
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
    print("Plots written to", args.out)


if __name__ == "__main__":
    main()
