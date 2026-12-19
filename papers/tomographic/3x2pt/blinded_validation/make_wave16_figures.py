#!/usr/bin/env python3
"""River 4 Wave 16: Publication-Grade Figures for Blinded Option B1 Baryonic Feedback,
Scale-Cut Ladder, Spin-2 M_31 PSF Marginalization & w0CDM Extension Closure.

Generates 2 publication-grade PNG figures at `/project/6001537/cmurray/holiday_watershed/figures/`:
  1. `r4_w16_blinded_baryon_and_scalecut_stability.png`:
     Zero-centered Delta S_8, Delta Omega_m whiskered shifts + Gratton-Challinor sigma_diff
     & FoM across DMO / A_mod / HMcode / S19 and Conservative / Fiducial / Aggressive scale cuts
     for Option B1 3x2pt & Joint LSx 3D + 3x2pt.
  2. `r4_w16_blinded_m31_marginalization_and_wcdm.png`:
     River 1 Wave 22 Zhang+23 spin-2 M_31 marginalization closure (closing Wave 15 Conditional #2)
     + strictly zero-centered Delta w_0 - Delta S_8 - Delta Omega_m contour comparison for
     Option B1 3x2pt vs Joint LSx 3D + 3x2pt.

HARD BLINDING WALL:
  - Reads ONLY the strictly zero-centered summary JSON and zero-centered chain NPZ.
  - Every plotted cosmology axis is strictly zero-centered (Delta S_8, Delta Omega_m, Delta w_0).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse

R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
DATA_DIR = R4_DIR / "data"
CHAIN_DIR = R4_DIR / "chains"
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")

SUMMARY_JSON = DATA_DIR / "wave16_baryon_scalecut_m31_wcdm_summary.json"
CHAINS_NPZ = CHAIN_DIR / "wave16_baryon_scalecut_m31_wcdm_chains_zero_centered.npz"

FIG1_PATH = FIG_DIR / "r4_w16_blinded_baryon_and_scalecut_stability.png"
FIG2_PATH = FIG_DIR / "r4_w16_blinded_m31_marginalization_and_wcdm.png"


def _add_cov_ellipse(
    ax: plt.Axes,
    samples_2d: np.ndarray,
    *,
    color: str,
    label: str | None = None,
    ls: str = "-",
    alpha_fill: float = 0.16,
    lw: float = 2.0,
) -> None:
    """Draw 68% and 95% Gaussianized posterior contours from 2D zero-centered samples."""
    mu = np.mean(samples_2d, axis=0)
    cov = np.cov(samples_2d.T)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals = np.maximum(evals[order], 1e-18)
    evecs = evecs[:, order]
    angle = np.degrees(np.arctan2(evecs[1, 0], evecs[0, 0]))
    for idx, (scale, a_f, a_e) in enumerate([(2.4477, alpha_fill * 0.55, 0.75), (1.5152, alpha_fill, 1.0)]):
        w = 2.0 * scale * np.sqrt(evals[0])
        h = 2.0 * scale * np.sqrt(evals[1])
        ell_fill = Ellipse(mu, w, h, angle=angle, facecolor=color, edgecolor="none", alpha=a_f)
        ell_edge = Ellipse(
            mu, w, h, angle=angle, facecolor="none", edgecolor=color,
            lw=lw if idx == 1 else lw * 0.75, ls=ls, alpha=a_e,
            label=label if idx == 1 else None,
        )
        ax.add_patch(ell_fill)
        ax.add_patch(ell_edge)
    ax.plot(mu[0], mu[1], marker="o", ms=4.5, color=color, zorder=5)


def make_fig1_baryon_and_scalecut(d: dict, zc: dict[str, np.ndarray]) -> None:
    """Figure 1: Blinded Option B1 Baryonic Feedback & Scale-Cut Stability Whisker + FoM Summary."""
    plt.rcParams.update({"font.size": 10.5, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.4), gridspec_kw={"width_ratios": [1.15, 1.15, 1.0]})

    rows = [
        ("HMcode-2020 (Fid.)", "three2pt_optB1_hmcode", "joint_optB1_hmcode", "baryon"),
        ("DMO (No Baryons)", "three2pt_optB1_dmo", "joint_optB1_dmo", "baryon"),
        (r"$A_{\rm mod}$ [0.5, 1.2]", "three2pt_optB1_amod", "joint_optB1_amod", "baryon"),
        (r"Schneider19 ($M_c, \theta_{\rm ej}$)", "three2pt_optB1_s19", "joint_optB1_s19", "baryon"),
        ("Conservative (12/9 Mpc/h)", "three2pt_optB1_cons", "joint_optB1_cons", "scale"),
        ("Aggressive (6/4 Mpc/h)", "three2pt_optB1_agg", "joint_optB1_agg", "scale"),
    ]

    # Reference zero-centered means for 3x2pt and Joint separately so each probe is centered on its own fiducial
    mu_3x2_ref = np.mean(zc["three2pt_optB1_hmcode"], axis=0)
    sig_3x2_ref = np.std(zc["three2pt_optB1_hmcode"], axis=0)
    mu_jnt_ref = np.mean(zc["joint_optB1_hmcode"], axis=0)
    sig_jnt_ref = np.std(zc["joint_optB1_hmcode"], axis=0)

    y_pos = np.arange(len(rows))[::-1].astype(float)
    c_3x2 = "#1f77b4"
    c_jnt = "#d62728"

    ax_s8, ax_om, ax_fom = axes

    for ax, col_idx, xlabel, sig_ref_j, sig_ref_3 in [
        (ax_s8, 1, r"$\Delta S_8 = S_8 - S_{8,\mathrm{fid}}$ (Blinded)", sig_jnt_ref[1], sig_3x2_ref[1]),
        (ax_om, 0, r"$\Delta \Omega_m = \Omega_m - \Omega_{m,\mathrm{fid}}$ (Blinded)", sig_jnt_ref[0], sig_3x2_ref[0]),
    ]:
        ax.axvline(0.0, color="k", lw=1.1, ls="-", alpha=0.6)
        ax.axvspan(-0.25 * sig_ref_j, 0.25 * sig_ref_j, color="#2ca02c", alpha=0.10, label=r"$\pm 0.25\sigma_{\rm Joint}$ gate")
        ax.axvspan(-sig_ref_j, sig_ref_j, color="gray", alpha=0.07, label=r"$\pm 1\sigma_{\rm Joint}$")
        ax.axhline(1.5, color="k", ls=":", lw=1.0, alpha=0.55)

        for idx, (lbl, k3, kj, grp) in enumerate(rows):
            y = y_pos[idx]
            s3 = zc[k3][:, col_idx] - mu_3x2_ref[col_idx]
            sj = zc[kj][:, col_idx] - mu_jnt_ref[col_idx]
            ax.errorbar(
                np.mean(s3), y + 0.14, xerr=np.std(s3), fmt="s", color=c_3x2, ms=6.0, capsize=3.5, lw=1.6,
                label="Option B1 3x2pt" if idx == 0 else None,
            )
            ax.errorbar(
                np.mean(sj), y - 0.14, xerr=np.std(sj), fmt="o", color=c_jnt, ms=6.2, capsize=3.5, lw=1.8,
                label="Option B1 Joint 3D+3x2pt" if idx == 0 else None,
            )

            # Annotate Gratton-Challinor sigma_diff on scale-cut rows
            if grp == "scale":
                sc_key = "cons_vs_fid" if "cons" in kj else "agg_vs_fid"
                gc_s = d["scalecut_ladder_comparison"]["joint_optB1"][sc_key]
                gval = gc_s["gc_delta_s8_sigma_diff"] if col_idx == 1 else gc_s["gc_delta_om_sigma_diff"]
                ax.text(
                    np.mean(sj) + np.std(sj) + (0.002 if col_idx == 1 else 0.0025),
                    y - 0.14,
                    f"GC {gval:+.2f}σ",
                    va="center", ha="left", fontsize=8.5, color=c_jnt, fontweight="bold",
                )

        ax.set_xlabel(xlabel)
        ax.set_yticks(y_pos)
        if col_idx == 1:
            ax.set_yticklabels([r[0] for r in rows])
            ax.set_title(r"Blinded $\Delta S_8$ Stability (Option B1)")
            ax.set_xlim(-0.036, 0.032)
            ax.legend(loc="upper left", fontsize=8.0, framealpha=0.92)
        else:
            ax.set_yticklabels([])
            ax.set_title(r"Blinded $\Delta \Omega_m$ Stability (Option B1)")
            ax.set_xlim(-0.033, 0.025)

    # Panel 3: 2D (S_8, Omega_m) FoM comparison across all 6 models
    fom_3x2 = [d["chains"][r[1]]["fom_2d"] for r in rows]
    fom_jnt = [d["chains"][r[2]]["fom_2d"] for r in rows]
    bar_h = 0.34
    ax_fom.barh(y_pos + bar_h / 2, fom_3x2, height=bar_h, color=c_3x2, alpha=0.82, label="3x2pt")
    ax_fom.barh(y_pos - bar_h / 2, fom_jnt, height=bar_h, color=c_jnt, alpha=0.82, label="Joint 3D+3x2pt")
    ax_fom.axhline(1.5, color="k", ls=":", lw=1.0, alpha=0.55)
    for idx in range(len(rows)):
        ax_fom.text(fom_3x2[idx] + 120, y_pos[idx] + bar_h / 2, f"{fom_3x2[idx]:.0f}", va="center", fontsize=8.3, color=c_3x2)
        ax_fom.text(fom_jnt[idx] + 120, y_pos[idx] - bar_h / 2, f"{fom_jnt[idx]:.0f}", va="center", fontsize=8.3, color=c_jnt)
    ax_fom.set_yticks(y_pos)
    ax_fom.set_yticklabels([])
    ax_fom.set_xlabel(r"2D $(S_8, \Omega_m)$ Figure of Merit")
    ax_fom.set_title("Constraining Power (FoM)")
    ax_fom.set_xlim(0, max(fom_jnt) * 1.28)
    ax_fom.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

    fig.suptitle(
        "UNIONS 5-Bin frostz 3x2pt + LSx 3D (Option B1, Blinded): Baryonic Feedback & Scale-Cut Stability\n"
        f"Exact-NL JAX HMC (max Rhat_cosmo = {d['max_rhat_cosmo']:.4f} < 1.01, max |dchi2| = {d['max_nl_check_dchi2']:.1e} < 1e-11, "
        f"stamp {d['blind_sha256'][:12]})",
        fontsize=12.0, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG1_PATH, dpi=200)
    plt.close(fig)


def make_fig2_m31_and_wcdm(d: dict, zc: dict[str, np.ndarray]) -> None:
    """Figure 2: Spin-2 M_31 Marginalization Closure & Blinded w0CDM 3x2pt vs Joint Contours."""
    plt.rcParams.update({"font.size": 10.5, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.6))

    c_3x2 = "#1f77b4"
    c_jnt = "#d62728"
    c_m31 = "#2ca02c"

    # Panel 1: Spin-2 M_31 Marginalization Closure on Blinded Option B1 (Delta Om, Delta S8)
    ax0 = axes[0]
    _add_cov_ellipse(ax0, zc["three2pt_optB1_hmcode"], color=c_3x2, ls="-", label="3x2pt Opt B1 (Base)", alpha_fill=0.14)
    _add_cov_ellipse(ax0, zc["three2pt_optB1_m31"], color="#17becf", ls="--", label=r"3x2pt + $M_{31}$ marg", alpha_fill=0.06)
    _add_cov_ellipse(ax0, zc["joint_optB1_hmcode"], color=c_jnt, ls="-", label="Joint Opt B1 (Base)", alpha_fill=0.18)
    _add_cov_ellipse(ax0, zc["joint_optB1_m31"], color=c_m31, ls="--", label=r"Joint + $M_{31}$ marg", alpha_fill=0.06)
    ax0.axvline(0.0, color="k", lw=0.8, ls=":", alpha=0.5)
    ax0.axhline(0.0, color="k", lw=0.8, ls=":", alpha=0.5)
    ax0.set_xlabel(r"$\Delta \Omega_m$ (Blinded, Joint Ref)")
    ax0.set_ylabel(r"$\Delta S_8$ (Blinded, Joint Ref)")
    ax0.set_title(r"Zhang+23 Spin-2 $M_{31}$ PSF Closure")
    ax0.legend(loc="upper right", fontsize=8.3, framealpha=0.92)

    m31_3 = d["m31_psf_marginalization_closure"]["three2pt_optB1"]
    m31_j = d["m31_psf_marginalization_closure"]["joint_optB1"]
    verdict = "PASS (Closes Cond. #2)" if d["m31_psf_marginalization_closure"]["closes_wave15_conditional_2"] else "CHECK"
    box_txt = (
        f"3x2pt: |ΔS8|={abs(m31_3['delta_s8_sigma_ref']):.3f}σ, |ΔΩm|={abs(m31_3['delta_om_sigma_ref']):.3f}σ\n"
        f"          FoM retention = {m31_3['fom_retention_pct']:.2f}%\n"
        f"Joint: |ΔS8|={abs(m31_j['delta_s8_sigma_ref']):.3f}σ, |ΔΩm|={abs(m31_j['delta_om_sigma_ref']):.3f}σ\n"
        f"          FoM retention = {m31_j['fom_retention_pct']:.2f}%\n"
        f"Gate (<0.05σ, >98%): {verdict}"
    )
    ax0.text(
        0.03, 0.03, box_txt, transform=ax0.transAxes, fontsize=8.2,
        va="bottom", ha="left", bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.92, edgecolor="#2ca02c"),
    )

    # Panel 2: Blinded w0CDM (Delta w_0 vs Delta S_8)
    ax1 = axes[1]
    w3 = zc["three2pt_optB1_wcdm"]
    wj = zc["joint_optB1_wcdm"]
    _add_cov_ellipse(ax1, w3[:, [2, 1]], color=c_3x2, ls="-", label=r"Option B1 3x2pt ($w_0$CDM)", alpha_fill=0.16)
    _add_cov_ellipse(ax1, wj[:, [2, 1]], color=c_jnt, ls="-", label=r"Option B1 Joint 3D+3x2pt ($w_0$CDM)", alpha_fill=0.22)
    ax1.axvline(0.0, color="k", lw=0.8, ls=":", alpha=0.5)
    ax1.axhline(0.0, color="k", lw=0.8, ls=":", alpha=0.5)
    ax1.set_xlabel(r"$\Delta w_0 = w_0 - w_{0,\mathrm{blind,ref}}$ (Strictly Blinded)")
    ax1.set_ylabel(r"$\Delta S_8$ (Blinded, Joint $w_0$CDM Ref)")
    ax1.set_title(r"Blinded $w_0$CDM: $(\Delta w_0, \Delta S_8)$")
    ax1.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

    # Panel 3: Blinded w0CDM (Delta w_0 vs Delta Omega_m) + FoM & X_lens-w_0 summary box
    ax2 = axes[2]
    _add_cov_ellipse(ax2, w3[:, [2, 0]], color=c_3x2, ls="-", label=r"3x2pt ($w_0$CDM)", alpha_fill=0.16)
    _add_cov_ellipse(ax2, wj[:, [2, 0]], color=c_jnt, ls="-", label=r"Joint 3D+3x2pt ($w_0$CDM)", alpha_fill=0.22)
    ax2.axvline(0.0, color="k", lw=0.8, ls=":", alpha=0.5)
    ax2.axhline(0.0, color="k", lw=0.8, ls=":", alpha=0.5)
    ax2.set_xlabel(r"$\Delta w_0 = w_0 - w_{0,\mathrm{blind,ref}}$ (Strictly Blinded)")
    ax2.set_ylabel(r"$\Delta \Omega_m$ (Blinded, Joint $w_0$CDM Ref)")
    ax2.set_title(r"Blinded $w_0$CDM: $(\Delta w_0, \Delta \Omega_m)$")
    ax2.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

    ws = d["wcdm_extension_summary"]
    w3m = ws["three2pt_optB1_wcdm"]
    wjm = ws["joint_optB1_wcdm"]
    wbox = (
        f"3x2pt: σ(w0)={w3m['sigma_w0']:.3f}, σ(S8)={w3m['sigma_s8']:.4f}\n"
        f"          3D FoM={w3m['fom_3d']:.0f}, r(X_lens, w0)={w3m['corr_xlens_w0']:+.2f}\n"
        f"Joint: σ(w0)={wjm['sigma_w0']:.3f}, σ(S8)={wjm['sigma_s8']:.4f}\n"
        f"          3D FoM={wjm['fom_3d']:.0f}, r(X_lens, w0)={wjm['corr_xlens_w0']:+.2f}\n"
        f"Joint vs 3x2pt: {ws['joint_vs_3x2pt_fom_3d_gain_pct']:+.1f}% 3D FoM, "
        f"{ws['joint_vs_3x2pt_sigma_w0_reduction_pct']:+.1f}% tighter σ(w0)"
    )
    ax2.text(
        0.03, 0.03, wbox, transform=ax2.transAxes, fontsize=8.2,
        va="bottom", ha="left", bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.92, edgecolor="#d62728"),
    )

    fig.suptitle(
        r"UNIONS Option B1 Pre-Unblinding Closure: Spin-2 $M_{31}$ Marginalization & Blinded $w_0$CDM Sensitivity" + "\n"
        f"Strictly zero-centered behind Hard Blinding Wall (stamp {d['blind_sha256'][:12]}, unblinded=False)",
        fontsize=12.0, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG2_PATH, dpi=200)
    plt.close(fig)


def main() -> None:
    d = json.loads(SUMMARY_JSON.read_text())
    zc_npz = np.load(CHAINS_NPZ)
    zc = {k: np.asarray(zc_npz[k], dtype=np.float64) for k in zc_npz.files}
    make_fig1_baryon_and_scalecut(d, zc)
    make_fig2_m31_and_wcdm(d, zc)
    print(f"Wrote {FIG1_PATH}")
    print(f"Wrote {FIG2_PATH}")


if __name__ == "__main__":
    main()
