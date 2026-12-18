#!/usr/bin/env python3
"""Generate publication-grade strictly zero-centered figures for River 4 Wave 11.

Produces:
  1. `/project/6001537/cmurray/holiday_watershed/figures/r4_w11_bias_scalecut_whisker_and_tension.png`
     - Strictly zero-centered 1-Loop Bias Ladder & 2x2pt Scale-Cut Whisker (Joint 3D+3x2pt)
     - Updated `CS vs 2x2pt` tension panel (`n_sigma` and `PTE`) across bias, scale cuts, and prod model
  2. `/project/6001537/cmurray/holiday_watershed/figures/r4_w11_lens_nz_selfcal_and_prod_scorecard.png`
     - `L1-L5` lens photo-z shift (`dz_L`) & width-stretch (`sz_L`) self-calibration (`sigma_post / sigma_prior`)
     - Lens photo-z ladder & full production-candidate (`nl_b1_b2_coev + dz_L + sz_L + alpha_5 + baryons`) scorecard

HARD BLINDING WALL:
  - Reads ONLY the strictly zero-centered `wave11_nlbias_and_lens_nz_closure.json`.
  - Verifies `blind_sha256 == b82796449dfc760e` and `max(|ref_zero_center_abs_mean|) < 1e-12`.
  - Plots ONLY relative shifts `(Delta S_8, Delta Omega_m)` and non-cosmological nuisances.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R4_DATA = Path("/project/6001537/cmurray/holiday_watershed/river4/data")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
EXPECTED_SHA = "b82796449dfc760e"


def load_verified_w11() -> dict:
    path = R4_DATA / "wave11_nlbias_and_lens_nz_closure.json"
    data = json.loads(path.read_text())
    if data.get("blind_sha256") != EXPECTED_SHA:
        raise RuntimeError(f"Blind SHA256 mismatch: {data.get('blind_sha256')}")
    ref_mean = data.get("ref_zero_center_abs_mean", [1.0, 1.0])
    if max(abs(float(x)) for x in ref_mean) >= 1e-12:
        raise RuntimeError(f"Zero-centering invariant failed: {ref_mean}")
    return data


def make_figure_1_bias_scalecuts_and_tension(data: dict) -> Path:
    fits = data["fits"]
    tensions = data["cs_vs_2x2pt_tensions"]
    chi2_ref = float(fits["joint_w10_ref"]["chi2_map"])

    joint_rows = [
        ("joint_w10_ref", "Wave 10 Ref (phenom loop, 8/6)"),
        ("joint_linear_b1_only", "Linear $b_1$ only (8/6)"),
        ("joint_nl_b1_b2_coev", "1-Loop $b_1+b_2$ co-ev (8/6)"),
        ("joint_nl_b1_b2_free_bs2", "1-Loop $b_1+b_2+$free $b_{s^2}$ (8/6)"),
        ("joint_nl_b1_b2_bk2", "1-Loop $b_1+b_2+$free $b_{k^2}$ (8/6)"),
        ("joint_nl_b1_b2_coev_prior2x", "1-Loop co-ev, $2\\times b_2$ prior"),
        ("joint_sc_10_8_linear", "Scale cut (10/8), linear $b_1$"),
        ("joint_sc_12_8_linear", "Scale cut (12/8), linear $b_1$"),
        ("joint_sc_10_8_coev", "Scale cut (10/8), 1-loop co-ev"),
        ("joint_sc_12_8_coev", "Scale cut (12/8), 1-loop co-ev"),
    ]

    two2_rows = [
        ("two2pt_w10_ref", "W10 Ref (8/6)"),
        ("two2pt_linear_b1_only", "Linear $b_1$ (8/6)"),
        ("two2pt_nl_b1_b2_coev", "1-Loop co-ev (8/6)"),
        ("two2pt_nl_b1_b2_free_bs2", "Free $b_{s^2}$ (8/6)"),
        ("two2pt_nl_b1_b2_bk2", "Free $b_{k^2}$ (8/6)"),
        ("two2pt_sc_10_8_lin", "Linear (10/8)"),
        ("two2pt_sc_12_8_lin", "Linear (12/8)"),
        ("two2pt_sc_12_8_coev", "1-Loop co-ev (12/8)"),
        ("two2pt_prod_candidate_full", "Prod. Cand. (co-ev+$\\sigma_z$+$\\alpha_5$)"),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.6, 6.6), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    plt.subplots_adjust(wspace=0.45, left=0.22, right=0.97, top=0.83, bottom=0.11)

    # Panel 1: Joint whisker plot (zero-centered at Wave 10 fiducial)
    y_pos = np.arange(len(joint_rows))[::-1]
    ax1.axvspan(-0.3, 0.3, color="#d4edda", alpha=0.65, label=r"UNIONS $\pm 0.3\sigma$ budget")
    ax1.axvline(0.0, color="0.35", lw=1.0, ls="--")
    ax1.axhline(3.5, color="0.75", lw=0.9, ls=":")

    for idx, (key, label) in enumerate(joint_rows):
        y = y_pos[idx]
        f = fits[key]
        ds8 = float(f["dS8_sigma_ref"])
        dom = float(f["dOm_sigma_ref"])
        fom = float(f["fom_S8_Om"])
        dchi2 = float(f["chi2_map"]) - chi2_ref

        ax1.plot(ds8, y + 0.14, "o", color="#1f5a96", ms=7.0, label=r"$\Delta S_8 / \sigma_{\rm ref}$" if idx == 0 else None)
        ax1.plot(dom, y - 0.14, "s", color="#c0392b", ms=6.2, label=r"$\Delta \Omega_m / \sigma_{\rm ref}$" if idx == 0 else None)
        ax1.plot([0.0, ds8], [y + 0.14, y + 0.14], color="#1f5a96", lw=1.4, alpha=0.7)
        ax1.plot([0.0, dom], [y - 0.14, y - 0.14], color="#c0392b", lw=1.4, alpha=0.7)
        ax1.text(
            0.52,
            y,
            f"FoM={fom:,.0f}  ($\\Delta\\chi^2={dchi2:+.1f}$)",
            va="center",
            ha="left",
            fontsize=8.2,
            color="0.2",
        )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([r[1] for r in joint_rows], fontsize=9.0)
    ax1.set_xlim(-1.05, 1.42)
    ax1.set_ylim(-0.6, len(joint_rows) - 0.35)
    ax1.set_xlabel(r"Strictly Blinded Joint Shift Relative to Wave 10 Fiducial [$\sigma_{\rm stat, ref}$]", fontsize=9.8)
    ax1.set_title("A. Joint 3D+3x2pt: 1-Loop Bias & 2x2pt Scale-Cut Ladder", fontsize=10.6, fontweight="bold", pad=24)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3, fontsize=8.1, frameon=False)
    ax1.grid(axis="x", alpha=0.25)

    # Panel 2: CS vs 2x2pt tension panel
    y2 = np.arange(len(two2_rows))[::-1]
    nsigs = [float(tensions[k]["n_sigma_2d"]) for k, _ in two2_rows]
    ptes = [float(tensions[k]["pte_2d"]) for k, _ in two2_rows]
    colors = ["#2c7bb6" if n < 2.5 else ("#d95f02" if n < 3.0 else "#b2182b") for n in nsigs]

    ax2.barh(y2, nsigs, height=0.62, color=colors, alpha=0.85, edgecolor="0.25", lw=0.7)
    ax2.axvline(2.029, color="0.3", ls="--", lw=1.1, label="Wave 10 CS vs 2x2pt (2.03$\\sigma$)")
    ax2.axvline(3.0, color="#b2182b", ls=":", lw=1.1, label="3.0$\\sigma$ tension threshold")

    for idx, (n, pte) in enumerate(zip(nsigs, ptes)):
        ax2.text(
            n + 0.07,
            y2[idx],
            f"{n:.2f}$\\sigma$ (PTE={pte:.4f})" if pte < 0.01 else f"{n:.2f}$\\sigma$ (PTE={pte:.3f})",
            va="center",
            ha="left",
            fontsize=8.2,
            color="0.15",
        )

    ax2.set_yticks(y2)
    ax2.set_yticklabels([r[1] for r in two2_rows], fontsize=8.8)
    ax2.set_xlim(0.0, 5.45)
    ax2.set_ylim(-0.6, len(two2_rows) - 0.35)
    ax2.set_xlabel(r"CS vs 2x2pt Tension $n_\sigma$ (2D Gaussian, Blinded)", fontsize=9.8)
    ax2.set_title("B. Standalone CS vs 2x2pt Tension Across Models", fontsize=10.6, fontweight="bold", pad=24)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, fontsize=8.0, frameon=False)
    ax2.grid(axis="x", alpha=0.25)

    fig.suptitle(
        "UNIONS 5-Bin L5_unwise_bright Joint 3D+3x2pt (Blinded, stamp b82796449dfc760e): 1-Loop Bias & Scale-Cut Closure",
        fontsize=11.6,
        fontweight="bold",
        y=0.96,
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIG_DIR / "r4_w11_bias_scalecut_whisker_and_tension.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def make_figure_2_lens_nz_and_prod_scorecard(data: dict) -> Path:
    fits = data["fits"]
    prod = fits["joint_prod_candidate_full"]
    cal = prod["nuisance_calibration"]
    chi2_coev = float(fits["joint_nl_b1_b2_coev"]["chi2_map"])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.0, 6.2), gridspec_kw={"width_ratios": [1.0, 1.25]}
    )
    plt.subplots_adjust(wspace=0.62, left=0.06, right=0.98, top=0.82, bottom=0.17)

    # Panel A: L1-L5 shift & stretch self-calibration (sigma_post / sigma_prior)
    bins = np.arange(5)
    labels = ["L1\n($z\\approx 0.30$)", "L2\n($z\\approx 0.44$)", "L3\n($z\\approx 0.60$)", "L4\n($z\\approx 0.75$)", "L5 bright\n($z\\approx 0.90$)"]
    dz_ratios = [float(cal[f"dz_fr_{k}"]["sigma_post_over_prior"]) for k in range(5)]
    sz_ratios = [float(cal[f"sz_fr_{k}"]["sigma_post_over_prior"]) for k in range(5)]
    sz_means = [float(cal[f"sz_fr_{k}"]["post_mean"]) for k in range(5)]
    sz_errs = [float(cal[f"sz_fr_{k}"]["post_sigma"]) for k in range(5)]

    w = 0.36
    b1 = ax1.bar(bins - w / 2, dz_ratios, width=w, color="#4e79a7", alpha=0.88, edgecolor="0.2", label=r"Shift $\Delta z_L$: $\sigma_{\rm post}/\sigma_{\rm prior}$")
    b2 = ax1.bar(bins + w / 2, sz_ratios, width=w, color="#e15759", alpha=0.88, edgecolor="0.2", label=r"Width stretch $\sigma_{z,L}$: $\sigma_{\rm post}/\sigma_{\rm prior}$")
    ax1.axhline(1.0, color="0.4", ls="--", lw=1.0, label="Prior-dominated limit (=1.0)")

    for k in range(5):
        ax1.text(bins[k] - w / 2, dz_ratios[k] + 0.025, f"{dz_ratios[k]:.2f}", ha="center", va="bottom", fontsize=8.0, color="#1f4e79")
        ax1.text(
            bins[k] + w / 2,
            sz_ratios[k] + 0.025,
            f"{sz_ratios[k]:.2f}\n($s={sz_means[k]:.2f}$)",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#8c1d18",
        )

    ax1.set_xticks(bins)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylim(0.0, 1.24)
    ax1.set_ylabel(r"Self-Calibration Ratio $\sigma_{\rm post} / \sigma_{\rm prior}$", fontsize=9.8)
    ax1.set_title("A. L1-L5 Lens Photo-$z$ Self-Calibration (Prod. Candidate)", fontsize=10.6, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8.2, framealpha=0.92)
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: Lens Photo-z Ladder & Production-Candidate Scorecard (relative to Wave 10 fiducial)
    sc_rows = [
        ("joint_w10_ref", "Wave 10 Fiducial (phenom + $\\Delta z_L$)"),
        ("joint_nl_b1_b2_coev", "1-Loop co-ev + SOM $\\Delta z_L$ only"),
        ("joint_lens_nz_fixed", "1-Loop co-ev + Fixed lens $n(z)$"),
        ("joint_lens_nz_dz_stretch", "1-Loop co-ev + $\\Delta z_L$ + $\\sigma_{z,L}$ stretch"),
        ("joint_lens_nz_2x_prior", "1-Loop co-ev + $2\\times(\\Delta z_L, \\sigma_{z,L})$*"),
        ("joint_prod_candidate_full", "Full Prod. Candidate (+$\\alpha_5$ + baryons)"),
    ]
    y_sc = np.arange(len(sc_rows))[::-1]
    ax2.axvspan(-0.3, 0.3, color="#d4edda", alpha=0.65, label=r"UNIONS $\pm 0.3\sigma$ budget (vs W10 ref)")
    ax2.axvline(0.0, color="0.35", lw=1.0, ls="--")

    for idx, (key, label) in enumerate(sc_rows):
        y = y_sc[idx]
        f = fits[key]
        ds8 = float(f["dS8_sigma_ref"])
        dom = float(f["dOm_sigma_ref"])
        fom = float(f["fom_S8_Om"])
        dchi2 = float(f["chi2_map"]) - chi2_coev

        mk_s = 8.2 if key == "joint_prod_candidate_full" else 7.0
        ax2.plot(ds8, y + 0.14, "o", color="#1f5a96", ms=mk_s, label=r"$\Delta S_8 / \sigma_{\rm ref}$" if idx == 0 else None)
        ax2.plot(dom, y - 0.14, "s", color="#c0392b", ms=mk_s - 0.8, label=r"$\Delta \Omega_m / \sigma_{\rm ref}$" if idx == 0 else None)
        ax2.plot([0.0, ds8], [y + 0.14, y + 0.14], color="#1f5a96", lw=1.5, alpha=0.75)
        ax2.plot([0.0, dom], [y - 0.14, y - 0.14], color="#c0392b", lw=1.5, alpha=0.75)
        ax2.text(
            0.34,
            y,
            f"FoM={fom:,.0f} ($\\Delta\\chi^2_{{\\rm coev}}={dchi2:+.1f}$)",
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight="bold" if key == "joint_prod_candidate_full" else "normal",
            color="0.15",
        )

    ax2.set_yticks(y_sc)
    ax2.set_yticklabels([r[1] for r in sc_rows], fontsize=8.8)
    ax2.set_xlim(-0.75, 1.32)
    ax2.set_ylim(-0.6, len(sc_rows) - 0.4)
    ax2.set_xlabel(r"Strictly Blinded Joint Shift Relative to Wave 10 Fiducial [$\sigma_{\rm stat, ref}$]", fontsize=9.8)
    ax2.set_title("B. Lens Photo-$z$ Closure & Production-Candidate Scorecard", fontsize=10.6, fontweight="bold", pad=24)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3, fontsize=8.0, frameon=False)
    ax2.grid(axis="x", alpha=0.25)
    fig.text(
        0.52,
        0.02,
        r"*$2\times$ stretch stress test had $\hat{R}_{\max}=1.052$ (upper bound wall); all other 22/23 chains converged with $\hat{R}_{\max} \leq 1.0076$, $|\Delta\chi^2| < 5\times 10^{-12}$.",
        ha="center",
        fontsize=8.1,
        color="0.3",
    )

    fig.suptitle(
        "UNIONS 5-Bin L5_unwise_bright Joint 3D+3x2pt (Blinded, stamp b82796449dfc760e): Lens Photo-$z$ Stretch & Production Closure",
        fontsize=11.4,
        fontweight="bold",
        y=0.96,
    )

    out_path = FIG_DIR / "r4_w11_lens_nz_selfcal_and_prod_scorecard.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def main() -> None:
    data = load_verified_w11()
    p1 = make_figure_1_bias_scalecuts_and_tension(data)
    p2 = make_figure_2_lens_nz_and_prod_scorecard(data)
    print("Generated figures:")
    print(" ", p1)
    print(" ", p2)


if __name__ == "__main__":
    main()
