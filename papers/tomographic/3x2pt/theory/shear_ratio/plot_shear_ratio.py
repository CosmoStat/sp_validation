"""Generate 3-panel summary figure for the UNIONS 3x2pt Shear-Ratio (SR) study.

Reads `papers/tomographic/3x2pt/theory/results/shear_ratio_study_summary.json` and writes
`papers/tomographic/3x2pt/theory/results/shear_ratio_diagnostics_summary.png` (untracked).

Panels:
  1. Cancellation audit: induced MAP bias on max|dz|/sigma and |dA1|/sigma across cosmology,
     1-loop EFT bias, point-mass, baryonic feedback (BAHAMAS 8.0, FLAMINGO fgas-8sigma),
     and systematics omissions (magnification, boost factor).
  2. Photo-z (dz_1..4) uncertainty reduction from UNIONS SR (LSx vs LSx+frostz, [2,6] vs [1,6] Mpc/h)
     relative to the external UNIONS v2.0.0 prior.
  3. UNIONS blue-source IA size zero-crossing detection SNR: unsplit SR Cheb-1 slope |c1|/sigma
     vs size-split 8-bin SR (R_e = 4.6 kpc) Delta A1 detection SNR.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

THEORY_DIR = Path(__file__).resolve().parent.parent
SUMMARY_PATH = THEORY_DIR / "results" / "shear_ratio_study_summary.json"
OUT_PNG = THEORY_DIR / "results" / "shear_ratio_diagnostics_summary.png"


def main() -> None:
    data = json.loads(SUMMARY_PATH.read_text())
    s1 = data["study1_cancellation_audit"]["lsx_frostz_2_6"]["perturbations"]
    s2 = data["study2_photoz_ia_and_blue_crossing"]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=160)
    plt.rcParams.update({"font.size": 10})

    # --- Panel 1: Cancellation Audit (lsx+frostz, R in [2, 6] Mpc/h) ---
    ax = axes[0]
    keys = [
        ("Cosmo_S8_plus_0.05", r"$\Delta S_8 = +0.05$"),
        ("Cosmo_Om_plus_0.05", r"$\Delta \Omega_m = +0.05$"),
        ("Cosmo_w0_minus_0.8", r"$w_0 = -0.8$"),
        ("EFT_1loop_Coev", "1-loop EFT (coev)"),
        ("EFT_1loop_ExtremeNeg", r"1-loop EFT ($b_2=-1.5$)"),
        ("Baryon_BAHAMAS_8.0", "BAHAMAS 8.0"),
        ("Baryon_FLAMINGO_fgas8", r"FLAMINGO $f_{\rm gas}-8\sigma$"),
        ("PointMass_50pct_Rmin", r"Point mass (+50% @ $R_{\min}$)"),
        ("Sys_BoostErr_30pct", "Boost error (30%)"),
        ("Sys_Omit_BoostFactor", "Omit boost factor"),
        ("Sys_Omit_Magnification", "Omit magnification"),
    ]
    y = np.arange(len(keys))
    dz_vals = [abs(s1[k]["max_abs_dz_bias_sigma"]) for k, _ in keys]
    a1_vals = [abs(s1[k]["A1_bias_sigma"]) for k, _ in keys]

    h = 0.36
    ax.barh(y - h / 2, dz_vals, height=h, color="#1f77b4", label=r"$\max|\Delta z_i|/\sigma$")
    ax.barh(y + h / 2, a1_vals, height=h, color="#d95f02", alpha=0.85, label=r"$|\Delta A_1|/\sigma$")
    ax.axvline(0.15, color="gray", ls="--", lw=1.0, label=r"$0.15\sigma$ gate")
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in keys], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel(r"Induced MAP bias ($\sigma$)")
    ax.set_title(r"1. SR Cancellation Audit (LSx+frostz, $2\text{–}6\,{\rm Mpc}/h$)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.grid(axis="x", alpha=0.25)

    # --- Panel 2: Photo-z Error Reduction ---
    ax = axes[1]
    bins = np.arange(4)
    w = 0.25
    configs = [
        ("lsx_2_6", r"LSx ($2\text{–}6\,{\rm Mpc}/h$)", "#7570b3"),
        ("lsx_frostz_2_6", r"LSx+frostz ($2\text{–}6\,{\rm Mpc}/h$)", "#1b9e77"),
        ("lsx_frostz_1_6", r"LSx+frostz ($1\text{–}6\,{\rm Mpc}/h$)", "#e7298a"),
    ]
    for idx, (tag, lbl, col) in enumerate(configs):
        red = s2["photoz_and_ia_fisher"][tag]["models"]["cheb_1"]["dz_reduction_pct"]
        vals = [red[f"dz_s{j+1}"] for j in range(4)]
        ax.bar(bins + (idx - 1) * w, vals, width=w, color=col, alpha=0.9, label=lbl)
    ax.set_xticks(bins)
    ax.set_xticklabels([f"S{j+1}" for j in range(4)])
    ax.set_ylim(0.0, 35.5)
    ax.set_ylabel(r"$\sigma(\Delta z_i)$ reduction vs UNIONS prior (%)")
    ax.set_title(r"2. Source Photo-$z$ Tightening (Cheb-1 IA)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # --- Panel 3: Blue-IA Size Zero-Crossing Detection SNR ---
    ax = axes[2]
    unsp_lsx = s2["unsplit_blue_ia_zero_crossing"]["lsx_2_6"]
    unsp_lf = s2["unsplit_blue_ia_zero_crossing"]["lsx_frostz_2_6"]
    sp_lsx = s2["size_split_blue_ia_sr"]["lsx_2_6"]
    sp_lf = s2["size_split_blue_ia_sr"]["lsx_frostz_2_6"]

    labels = [
        "Unsplit\nMix-SizeCross",
        "Unsplit\nMix-StrongCross",
        "Unsplit\nMix-ContCross",
        "Size-Split 8-bin\n(diff-$dz$=0.015)",
        "Size-Split 8-bin\n(matched $n(z)$)",
    ]
    snr_lsx = [
        unsp_lsx["Mix-SizeCross"]["c1_snr"],
        unsp_lsx["Mix-StrongCross"]["c1_snr"],
        unsp_lsx["Mix-ContCross"]["c1_snr"],
        sp_lsx["total_snr_diff_dz_0p015"],
        sp_lsx["total_snr_with_dz_and_m_priors"],
    ]
    snr_lf = [
        unsp_lf["Mix-SizeCross"]["c1_snr"],
        unsp_lf["Mix-StrongCross"]["c1_snr"],
        unsp_lf["Mix-ContCross"]["c1_snr"],
        sp_lf["total_snr_diff_dz_0p015"],
        sp_lf["total_snr_with_dz_and_m_priors"],
    ]
    x = np.arange(len(labels))
    ax.bar(x - 0.18, snr_lsx, width=0.35, color="#7570b3", label="LSx (5-bin)")
    ax.bar(x + 0.18, snr_lf, width=0.35, color="#1b9e77", label="LSx+frostz (7-bin)")
    ax.axhline(3.0, color="gray", ls="--", lw=1.0, label=r"$3\sigma$ detection")
    ax.axhline(5.0, color="black", ls=":", lw=1.0, label=r"$5\sigma$ discovery")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel(r"Detection SNR ($\sigma$)")
    ax.set_title(r"3. Blue-IA Size Zero-Crossing Detection in SR")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=160, bbox_inches="tight")
    print(f"Saved summary figure to {OUT_PNG}")


if __name__ == "__main__":
    main()
