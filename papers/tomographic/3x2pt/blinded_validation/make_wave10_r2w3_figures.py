#!/usr/bin/env python3
"""River 2 Wave 3: Publication-grade figures for SOM nz_som_deep, DESI DR1
clustering-z (w_ur), exact flux-perturbed alpha_mag, and strictly blinded
4-bin vs 5-bin internal-consistency closure.

HARD BLINDING WALL:
- Every cosmology axis is strictly zero-centered (Delta S_8, Delta Omega_m or sigma_diff).
- Never plots or prints absolute (Omega_m, S_8, sigma_8).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R4_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4/data")
HW_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")

PALETTE_5 = ["#1d6f7a", "#2e7d5b", "#c97a2b", "#7a3b69", "#3a5a8c"]
PALETTE_4 = ["#1d6f7a", "#2e7d5b", "#c97a2b", "#6b4e71"]


def make_fig1_som_nz_desi_wz_alpha(som_nz: dict, desi_wz: dict, alpha_w10: dict, closure: dict) -> Path:
    """3-panel figure: (A) 5-bin nz_som_deep + DESI w_ur, (B) 4-bin nz_som_deep + DESI w_ur,
    (C) Flux-perturbed alpha_mag + DESI dz_wz consistency.
    """
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=200)
    z_mids = np.asarray(desi_wz["z_mids"], dtype=np.float64)
    refit = closure["desi_clustering_z_refit"]

    # Panels A & B: 5-bin and 4-bin nz_som_deep vs DESI DR1 w_ur
    for ax, scheme, title, pal in [
        (axes[0], "depth_stratified_q70", "A. 5-bin depth_stratified_q70: SOM n(z) vs DESI w_ur", PALETTE_5),
        (axes[1], "opt_4bin_strat_q70", "B. 4-bin opt_4bin_strat_q70: SOM n(z) vs DESI w_ur", PALETTE_4),
    ]:
        sc = som_nz[scheme]
        n_b = int(sc["n_bins"])
        for k in range(n_b):
            col = pal[k]
            curve = sc["nz_curves"][str(k + 1)]
            zg = np.asarray(curve["z"], dtype=np.float64)
            nz_som = np.asarray(curve["nz_som_deep"], dtype=np.float64)
            nz_raw = np.asarray(curve["nz_raw_deep"], dtype=np.float64)
            peak = max(float(np.max(nz_som)), 1e-6)

            ax.fill_between(zg, 0.0, nz_som / peak, color=col, alpha=0.18)
            ax.plot(zg, nz_som / peak, color=col, lw=2.0, label=f"L{k+1} SOM (z={sc['bins'][k]['z_mean_som_deep']:.3f})")
            ax.plot(zg, nz_raw / peak, color=col, lw=1.0, ls="--", alpha=0.7)

            # Overlay DESI DR1 w_ur scaled by fitted amplitude
            b_rec = desi_wz["schemes"][scheme][k]
            rf = refit[scheme][k]["vs_nz_som_deep_1_5"]
            amp = max(float(rf.get("amp", 1.0)), 1e-6)
            y15 = np.array([np.nan if x is None else float(x) for x in b_rec["y_wz_1_5"]], dtype=np.float64)
            e15 = np.array([np.nan if x is None else float(x) for x in b_rec["y_err_1_5"]], dtype=np.float64)
            edges = b_rec["z_edges"]
            m_ok = np.isfinite(y15) & (z_mids >= edges[0] - 0.14) & (z_mids <= edges[1] + 0.14)
            ax.errorbar(
                z_mids[m_ok],
                y15[m_ok] / (amp * peak),
                yerr=e15[m_ok] / (amp * peak),
                fmt="o", ms=3.5, lw=1.0, color=col, capsize=1.5, alpha=0.85,
            )

        ax.set_xlim(0.10, 1.05)
        ax.set_ylim(-0.22, 1.32)
        ax.axhline(0.0, color="0.5", lw=0.7, ls=":")
        ax.set_xlabel("Redshift z")
        ax.set_ylabel("Normalized n(z) & DESI w_ur(z) / A")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.legend(fontsize=7.5, loc="upper right", frameon=True, framealpha=0.88)
        ax.grid(alpha=0.22)

    # Panel C: Flux-perturbed alpha_mag (5-bin & 4-bin vs old raw_deepopt) + inset dz_wz
    ax = axes[2]
    old_a = json.loads((HW_DATA_DIR / "frostz_alpha_mag_perturbed.json").read_text())
    z5_old = [0.27, 0.40, 0.53, 0.66, 0.78]
    a5_old = [float(b["alpha_mag_flux"]) for b in old_a["scheme_5bin"]["full_dk0p01"]["bins"]]
    e5_old = [float(b["alpha_mag_flux_err"]) for b in old_a["scheme_5bin"]["full_dk0p01"]["bins"]]

    z5 = [float(b["z_mean_som_deep"]) for b in som_nz["depth_stratified_q70"]["bins"]]
    a5 = [float(b["alpha_mag_flux"]) for b in alpha_w10["depth_stratified_q70"]["full_dk0p01"]["bins"]]
    e5 = [float(b["alpha_mag_flux_err"]) for b in alpha_w10["depth_stratified_q70"]["full_dk0p01"]["bins"]]
    a5_q = [float(b["alpha_mag_flux"]) for b in alpha_w10["depth_stratified_q70"]["ablation_quality_threshold_only"]["bins"]]

    z4 = [float(b["z_mean_som_deep"]) for b in som_nz["opt_4bin_strat_q70"]["bins"]]
    a4 = [float(b["alpha_mag_flux"]) for b in alpha_w10["opt_4bin_strat_q70"]["full_dk0p01"]["bins"]]
    e4 = [float(b["alpha_mag_flux_err"]) for b in alpha_w10["opt_4bin_strat_q70"]["full_dk0p01"]["bins"]]

    ax.errorbar(z5_old, a5_old, yerr=e5_old, fmt="s--", color="0.45", ms=5, lw=1.3, capsize=2.5, label="Old raw_deepopt (5-bin)")
    ax.errorbar(z5, a5, yerr=e5, fmt="o-", color="#1d6f7a", ms=6, lw=2.0, capsize=3.0, label="5-bin depth_stratified_q70 (exact)")
    ax.errorbar(z4, a4, yerr=e4, fmt="D-", color="#c97a2b", ms=6, lw=2.0, capsize=3.0, label="4-bin opt_4bin_strat_q70 (exact)")
    ax.plot(z5, a5_q, "^:", color="#2e7d5b", ms=5, lw=1.4, label="5-bin quality-threshold term only")
    ax.axhline(1.0, color="0.3", lw=0.9, ls="--", label="C_mag = 0 (alpha = 1)")

    ax.set_xlabel("Bin mean redshift z_mean (SOM deep)")
    ax.set_ylabel("Magnification slope alpha_mag (C_mag = 2[alpha - 1])")
    ax.set_title("C. Exact Flux-Perturbed Magnification alpha_mag", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper left", frameon=True, framealpha=0.9)
    ax.grid(alpha=0.22)

    fig.suptitle(
        "River 2 Wave 3: Full SOM n(z), DESI DR1 Clustering-z (w_ur), & Flux-Perturbed Magnification (3x2pt Lenses Only)",
        fontsize=12, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    out = FIG_DIR / "r2_w3_som_nz_and_desi_wz.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig2_blinded_4bin_vs_5bin_closure(closure: dict) -> Path:
    """3-panel strictly blinded internal-consistency closure figure (zero absolute cosmology!)."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=200)
    sc5 = closure["schemes"]["depth_stratified_q70"]
    sc4 = closure["schemes"]["opt_4bin_strat_q70"]

    # Panel A: LOO dOm_sigma_diff across drop_L1..LN & drop_S1..S4
    ax = axes[0]
    keys_5 = [f"drop_L{k}" for k in range(1, 6)] + [f"drop_S{i}" for i in range(1, 5)]
    x5 = np.arange(len(keys_5))
    y5_old = [sc5["ablations"]["w8_raw_deep_old_alpha"]["loo"].get(k, {}).get("dOm_sigma_diff", np.nan) for k in keys_5]
    y5_prod = [sc5["ablations"]["w10_prod_som_deep_new_alpha"]["loo"][k]["dOm_sigma_diff"] for k in keys_5]

    keys_4 = [f"drop_L{k}" for k in range(1, 5)] + [f"drop_S{i}" for i in range(1, 5)]
    x4_map = [0, 1, 2, 3, 5, 6, 7, 8]
    y4_prod = [sc4["ablations"]["w10_prod_som_deep_new_alpha"]["loo"][k]["dOm_sigma_diff"] for k in keys_4]

    ax.axhspan(-2.0, 2.0, color="#2e7d5b", alpha=0.10)
    ax.axhline(0.0, color="0.4", lw=0.8)
    ax.axhline(3.0, color="#b03a2e", lw=0.9, ls=":")
    ax.axhline(-3.0, color="#b03a2e", lw=0.9, ls=":")

    ax.plot(x5[:5] - 0.14, y5_old[:5], "s", color="0.55", ms=6, label="5-bin Wave 2 (raw deep + old alpha)")
    ax.plot(x5, y5_prod, "o-", color="#1d6f7a", ms=6.5, lw=1.8, label="5-bin Wave 10 (SOM + new alpha)")
    ax.plot(np.array(x4_map) + 0.14, y4_prod, "D-", color="#c97a2b", ms=6.0, lw=1.8, label="4-bin Wave 10 (SOM + new alpha)")

    ax.set_xticks(x5)
    ax.set_xticklabels(keys_5, rotation=38, ha="right", fontsize=8.5)
    ax.set_ylabel("Blinded LOO shift dOmega_m / sigma_diff")
    ax.set_title("A. Tomographic LOO Closure (Blinded Omega_m)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.6, loc="best", frameon=True)
    ax.grid(alpha=0.22)

    # Panel B: Blinded (dS8, dOm) shifts for scale cuts & probe splits relative to each fiducial 3x2pt
    ax = axes[1]
    vtags = ["3x2pt_12_12", "2x2pt_eft_8_6", "2x2pt_12_12", "cosmic_shear_only"]
    vlabels = ["3x2pt 12/12", "2x2pt 8/6", "2x2pt 12/12", "Shear only"]
    y_pos = np.arange(len(vtags))
    d5_s8 = [sc5["variants_extra"][v]["dS8_over_full_sigma"] for v in vtags]
    d5_om = [sc5["variants_extra"][v]["dOm_over_full_sigma"] for v in vtags]
    d4_s8 = [sc4["variants_extra"][v]["dS8_over_full_sigma"] for v in vtags]
    d4_om = [sc4["variants_extra"][v]["dOm_over_full_sigma"] for v in vtags]

    ax.axvspan(-1.0, 1.0, color="#2e7d5b", alpha=0.10)
    ax.axvline(0.0, color="0.4", lw=0.8)
    ax.plot(d5_s8, y_pos + 0.16, "o", color="#1d6f7a", ms=7, label="5-bin dS8 / sig_full")
    ax.plot(d5_om, y_pos + 0.05, "s", color="#3a5a8c", ms=6.5, label="5-bin dOm / sig_full")
    ax.plot(d4_s8, y_pos - 0.06, "D", color="#c97a2b", ms=6.5, label="4-bin dS8 / sig_full")
    ax.plot(d4_om, y_pos - 0.17, "^", color="#6b4e71", ms=6.5, label="4-bin dOm / sig_full")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(vlabels, fontsize=9)
    ax.set_xlabel("Blinded shift vs fiducial 3x2pt (units of sigma_full)")
    ax.set_title("B. Scale Cuts & Probe Splits (Strictly Blinded)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.6, loc="best", frameon=True)
    ax.grid(alpha=0.22)

    # Panel C: Precision & FoM comparison vs Wave 6 baseline
    ax = axes[2]
    b6 = closure["wave6_baseline"]
    p5 = sc5["ablations"]["w10_prod_som_deep_new_alpha"]
    p4 = sc4["ablations"]["w10_prod_som_deep_new_alpha"]

    names = ["W6 baseline\n(5-bin i<22.5)", "W10 5-bin\n(strat_q70)", "W10 4-bin\n(strat_q70)"]
    sig_s8 = [b6["sigma_S8"], p5["sigma_S8"], p4["sigma_S8"]]
    sig_om = [b6["sigma_Om"], p5["sigma_Om"], p4["sigma_Om"]]
    x = np.arange(len(names))
    w = 0.34
    b1 = ax.bar(x - w / 2, sig_s8, width=w, color="#1d6f7a", alpha=0.88, label="sigma(S_8)")
    b2 = ax.bar(x + w / 2, sig_om, width=w, color="#c97a2b", alpha=0.88, label="sigma(Omega_m)")
    for bars in (b1, b2):
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.0004, f"{h:.4f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.8)
    ax.set_ylabel("Blinded 1-sigma posterior width")
    ax.set_ylim(0.0, max(max(sig_s8), max(sig_om)) * 1.24)
    ax.set_title("C. Blinded Precision & FoM Scorecard", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.2, loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.22)

    verd = closure["production_verdict"]
    fig.suptitle(
        f"River 2 Wave 3 Strictly Blinded 4-Bin vs 5-Bin Closure  |  Stamp: {closure['blind_id']}:{closure['blind_sha256']}  |  "
        f"Verdict: {verd['recommended_scheme']}",
        fontsize=11.5, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    out = FIG_DIR / "r2_w3_4bin_vs_5bin_blinded_closure.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    som_nz = json.loads((R4_DATA_DIR / "wave10_frostz_som_nz.json").read_text())
    desi_wz = json.loads((R4_DATA_DIR / "wave10_desi_clustering_z.json").read_text())
    alpha_w10 = json.loads((R4_DATA_DIR / "wave10_frostz_alpha_mag.json").read_text())
    closure = json.loads((R4_DATA_DIR / "wave10_4bin_vs_5bin_closure.json").read_text())

    f1 = make_fig1_som_nz_desi_wz_alpha(som_nz, desi_wz, alpha_w10, closure)
    f2 = make_fig2_blinded_4bin_vs_5bin_closure(closure)
    print(f"Saved figures:\n  {f1}\n  {f2}", flush=True)


if __name__ == "__main__":
    main()
