#!/usr/bin/env python3
"""Generate crisp publication-quality figures for River 2 Wave 6 (Wave 13):
  1. r2_w6_l5_bright_bmode_forensics.png — L5_unwise_bright gamma_x B-mode forensics
     (per-bin theta*gamma_x, shot vs 32-patch JK scale-cut scan, PSF/edge/systematics nulls)
  2. r2_w6_magbias_b2_ia_and_hybrid_cov.png — Strictly blinded (zero-centered Delta S_8,
     Delta Omega_m ONLY!) steep magnification, b2/scale-cut, NLA vs TATT IA, and exact
     hybrid footprint covariance closure + 9-bin LOO.

HARD BLINDING WALL:
- Reads ONLY strictly blinded zero-centered JSON summaries and B-mode/PSF diagnostics.
- NEVER plots or prints absolute (Omega_m, S_8, sigma_8).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4/data")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def make_bmode_figure() -> Path:
    d = json.loads((DATA_DIR / "wave13_l5_bright_bmode_forensics.json").read_text())
    theta = np.asarray(d["theta_arcmin"], dtype=np.float64)
    gx = np.asarray(d["gx_base"], dtype=np.float64)
    err_shot = np.asarray(d["gx_err_diag"], dtype=np.float64)
    err_jk = np.asarray(d["gx_err_jk_diag"], dtype=np.float64)
    gx_psf = np.asarray(d["gx_psf"], dtype=np.float64)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=180)
    plt.subplots_adjust(wspace=0.28, left=0.06, right=0.98, top=0.84, bottom=0.14)

    # Panel A: theta * gamma_x per source bin S1-S4 with shot vs JK errorbars
    ax = axes[0]
    colors = ["#2b6cb0", "#2f855a", "#d69e2e", "#c53030"]
    ax.axvspan(9.6, 100.0, color="#c6f6d5", alpha=0.45, label="Prod EFT 6 Mpc/h [9.6', 100']")
    ax.axvspan(100.0, 260.0, color="#fed7d7", alpha=0.35, label="Excluded >100' (3.4x JK var)")
    ax.axhline(0.0, color="0.35", lw=1.0, ls="--")
    for j in range(4):
        fac = 1.0 + 0.04 * (j - 1.5)
        y = theta * gx[j] * 1e3
        e_s = theta * err_shot[j] * 1e3
        e_j = theta * err_jk[j] * 1e3
        ax.errorbar(
            theta * fac, y, yerr=e_j, fmt="o", ms=3.5, lw=1.1, capsize=2.0,
            color=colors[j], alpha=0.9, label=f"S{j + 1} (32-patch JK)"
        )
        ax.errorbar(
            theta * fac, y, yerr=e_s, fmt="none", lw=2.2, color=colors[j], alpha=0.4
        )
    # Overlay mean |theta * gamma_x^PSF|
    ax.plot(
        theta, theta * np.mean(gx_psf, axis=0) * 1e3, "k:", lw=1.4,
        label=f"Mean PSF $\\gamma_\\times$ (r={d['psf_diagnostics']['corr_gx_gal_vs_gx_psf_7_250']:+.2f})"
    )
    ax.set_xscale("log")
    ax.set_xlim(2.2, 265.0)
    ax.set_ylim(-4.3, 4.4)
    ax.set_xlabel(r"Angular separation $\theta$ [arcmin]", fontsize=10.5)
    ax.set_ylabel(r"$10^3 \times \theta\,\gamma_\times(\theta)$ [arcmin]", fontsize=10.5)
    ax.set_title("A. $L5_{\\rm unwise,bright}$ $\\gamma_\\times(\\theta)$ (Shot vs 32-Patch JK)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=7.6, loc="upper left", ncol=2, framealpha=0.9)
    ax.grid(alpha=0.25)

    # Panel B: Scale-cut rchi2 (shot vs JK)
    ax = axes[1]
    sc_keys = [
        ("theta_ge_7_full", "[7', 250']\n(W12 all)"),
        ("theta_gt_100_large", "[100', 250']\n(excl.)"),
        ("theta_7_100", "[7', 100']"),
        ("theta_9p6_100_eft6", "[9.6', 100']\n(EFT prod)"),
        ("theta_15_100", "[15', 100']"),
        ("theta_20_100", "[20', 100']"),
    ]
    x = np.arange(len(sc_keys))
    r_shot = [d["scale_cut_scan"][k]["rchi2_diag"] for k, _ in sc_keys]
    r_jk = [d["scale_cut_scan"][k]["rchi2_jk_diag"] for k, _ in sc_keys]
    p_shot = [d["scale_cut_scan"][k]["pte_diag"] for k, _ in sc_keys]
    p_jk = [d["scale_cut_scan"][k]["pte_jk_diag"] for k, _ in sc_keys]

    w = 0.36
    b1 = ax.bar(x - w / 2, r_shot, w, color="#e53e3e", alpha=0.82, label="Pure shot-noise $\\sigma_{\\rm diag}$")
    b2 = ax.bar(x + w / 2, r_jk, w, color="#2b6cb0", alpha=0.88, label="32-patch Jackknife $\\sigma_{\\rm JK}$")
    ax.axhline(1.0, color="0.3", ls="--", lw=1.0)
    for rect, p in zip(b1, p_shot):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.06, f"p={p:.2f}",
                ha="center", va="bottom", fontsize=7.2, color="#9b2c2c", rotation=0)
    for rect, p in zip(b2, p_jk):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.06, f"p={p:.2f}",
                ha="center", va="bottom", fontsize=7.2, color="#1a365d", rotation=0)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in sc_keys], fontsize=8.3)
    ax.set_ylim(0, max(r_shot) * 1.18)
    ax.set_ylabel(r"Reduced $\chi^2 / \nu$ for $\gamma_\times = 0$", fontsize=10.5)
    ax.set_title("B. Scale-Cut Breakdown: Excess Only at $\\theta > 100'$", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.5, loc="upper right", framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Edge masking & systematics splits on [10', 100'] vs [7', 250']
    ax = axes[2]
    diag_items = [
        ("Tile-edge trim", d["edge_masking_tests"]["tile_interior_sources"]["theta_10_100"]["rchi2_diag"],
         d["edge_masking_tests"]["tile_interior_sources"]["theta_ge_7_full"]["rchi2_diag"]),
        ("Footprint trim", d["edge_masking_tests"]["footprint_interior_lenses"]["theta_10_100"]["rchi2_diag"],
         d["edge_masking_tests"]["footprint_interior_lenses"]["theta_ge_7_full"]["rchi2_diag"]),
    ]
    split_labels = {
        "star_density": "Star density Δ",
        "ebv_dust": "Extinction E(B-V) Δ",
        "psfdepth_w1": "WISE W1 depth Δ",
        "depth_opt": "Optical depth Δ",
        "star_T_psf": "PSF size T Δ",
    }
    for k, lbl in split_labels.items():
        diag_items.append((
            lbl,
            d["systematics_splits"][k]["diff_10_100"]["rchi2_diag"],
            d["systematics_splits"][k]["diff_7_250"]["rchi2_diag"],
        ))
    y_pos = np.arange(len(diag_items))
    v_10 = [it[1] for it in diag_items]
    v_7 = [it[2] for it in diag_items]
    h = 0.35
    ax.barh(y_pos + h / 2, v_7, h, color="#cbd5e0", edgecolor="#718096", label="[7', 250'] (incl. >100')")
    ax.barh(y_pos - h / 2, v_10, h, color="#38a169", alpha=0.88, label="[10', 100'] (prod scales)")
    ax.axvline(1.0, color="0.3", ls="--", lw=1.0)
    ax.axvline(1.6, color="#c53030", ls=":", lw=1.1, label="Gate $\\chi^2/\\nu = 1.6$")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([it[0] for it in diag_items], fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(0, 2.35)
    ax.set_xlabel(r"Shot-noise $\chi^2 / \nu$", fontsize=10.5)
    ax.set_title("C. Edge-Mask & Systematics Split Nulls", fontsize=11, fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper right", framealpha=0.95)
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle(
        "River 2 Wave 6: L5_unwise_bright $\\gamma_\\times$ B-Mode Forensics — Clean on Production EFT Scales [9.6', 100'] (PTE=0.70 shot / 0.96 JK)",
        fontsize=12.5, fontweight="bold", y=0.96,
    )
    out = FIG_DIR / "r2_w6_l5_bright_bmode_forensics.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def make_stress_and_hybrid_figure() -> Path:
    d = json.loads((DATA_DIR / "wave13_l5_bright_stress_and_hybrid_closure.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.6), dpi=180)
    plt.subplots_adjust(wspace=0.32, left=0.09, right=0.98, top=0.83, bottom=0.14)

    # Panel A: Blinded (Delta S8/sigma, Delta Om/sigma) for Magnification, b2, and L5 theta_min
    ax = axes[0]
    mag = d["magnification_stress_test"]
    b2 = d["b2_and_scale_cut_stress_test"]
    ia5 = d["ia_stress_test"]["5bin_hybrid"]
    rows = [
        ("Marg $\\alpha_5$ (5.43±0.60)", mag["marg_alpha_l5"]),
        ("Marg all 5 $\\alpha_k$", mag["marg_alpha_all5"]),
        ("Fixed $\\alpha_5 + 1\\sigma$", mag["fixed_alpha_l5_plus1sig"]),
        ("Fixed $\\alpha_5 - 1\\sigma$", mag["fixed_alpha_l5_minus1sig"]),
        ("L5 linear ($b_{2,5}=0$)", b2["l5_b2_zero_8_6"]),
        ("All linear ($b_2=0$, 8/6)", b2["linear_b2_zero_8_6"]),
        ("L5 $\\theta_{\\min}(\\gamma_t)=7'$", b2["l5_gt_thmin_7_eft"]),
        ("L5 $\\theta_{\\min}(\\gamma_t)=10'$", b2["l5_gt_thmin_10_eft"]),
        ("L5 $\\theta_{\\min}(\\gamma_t)=15'$", b2["l5_gt_thmin_15_eft"]),
        ("L5 $\\theta_{\\min}(\\gamma_t)=20'$", b2["l5_gt_thmin_20_eft"]),
        ("IA: NLA + $\\eta_{\\rm IA}$", ia5["nla_z_evol"]),
        ("IA: TATT (no $\\eta$)", ia5["tatt_no_eta"]),
        ("IA: TATT full", ia5["tatt_full"]),
    ]
    y = np.arange(len(rows))
    ds8 = [r[1]["dS8_over_ref_sigma"] for r in rows]
    dom = [r[1]["dOm_over_ref_sigma"] for r in rows]
    ax.axvspan(-0.5, 0.5, color="#e6fffa", alpha=0.75, label="$\\pm 0.5\\sigma$ band")
    ax.axvline(0.0, color="0.3", ls="--", lw=1.0)
    ax.scatter(ds8, y - 0.14, s=42, marker="o", color="#2b6cb0", label=r"$\Delta S_8 / \sigma_{\rm fid}$", zorder=3)
    ax.scatter(dom, y + 0.14, s=42, marker="s", color="#dd6b20", label=r"$\Delta \Omega_m / \sigma_{\rm fid}$", zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.4)
    ax.invert_yaxis()
    lim = max(1.2, max(max(abs(v) for v in ds8), max(abs(v) for v in dom)) * 1.25)
    ax.set_xlim(-lim, lim)
    ax.set_xlabel(r"Blinded shift relative to 5-bin hybrid fiducial [$\sigma$]", fontsize=10.0)
    ax.set_title("A. Blinded $\\alpha_{\\rm mag}$, $b_2$, $\\theta_{\\min}$, IA Shifts", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.0, loc="lower right", framealpha=0.92)
    ax.grid(axis="x", alpha=0.25)

    # Panel B: FoM(S8, Om) across Covariance Models & IA Models (4-bin vs 5-bin Hybrid)
    ax = axes[1]
    bc = d["baseline_comparison"]
    ia4 = d["ia_stress_test"]["4bin"]
    cats = [
        ("NLA\n(base)", bc["4bin_opt_strat_q70"]["fom_S8_Om"], bc["5bin_w6_hybrid_exact"]["fom_S8_Om"]),
        ("NLA+η", ia4["nla_z_evol"]["fom_S8_Om"], ia5["nla_z_evol"]["fom_S8_Om"]),
        ("TATT\n(no η)", ia4["tatt_no_eta"]["fom_S8_Om"], ia5["tatt_no_eta"]["fom_S8_Om"]),
        ("TATT\nfull", ia4["tatt_full"]["fom_S8_Om"], ia5["tatt_full"]["fom_S8_Om"]),
        ("W5 comm\n(3073)", bc["4bin_opt_strat_q70"]["fom_S8_Om"], bc["5bin_w5_common_3073"]["fom_S8_Om"]),
        ("Marg α5\n(hyb)", bc["4bin_opt_strat_q70"]["fom_S8_Om"], mag["marg_alpha_l5"]["fom_S8_Om"]),
    ]
    xb = np.arange(len(cats))
    f4 = [c[1] for c in cats]
    f5 = [c[2] for c in cats]
    w = 0.36
    ax.bar(xb - w / 2, f4, w, color="#a0aec0", label="4-bin optical (3,722 deg²)")
    bars5 = ax.bar(xb + w / 2, f5, w, color="#2b6cb0", alpha=0.9, label="5-bin + $L5_{\\rm bright}$ (hybrid cov)")
    for rect, v4, v5 in zip(bars5, f4, f5):
        pct = 100.0 * (v5 / v4 - 1.0)
        ax.text(rect.get_x() + rect.get_width() / 2, v5 + 70, f"{pct:+.1f}%",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1a365d")
    ax.set_xticks(xb)
    ax.set_xticklabels([c[0] for c in cats], fontsize=8.3)
    ax.set_ylim(0, max(f5) * 1.18)
    ax.set_ylabel(r"Blinded $\mathrm{FoM}(S_8, \Omega_m) = [\det C(S_8,\Omega_m)]^{-1/2}$", fontsize=9.8)
    ax.set_title("B. Exact Hybrid Covariance & IA FoM Gain", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.2, loc="lower right", framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Full 9-Bin Hybrid LOO Pulls
    ax = axes[2]
    loo = d["loo_9bin_hybrid"]
    lkeys = list(loo.keys())
    yl = np.arange(len(lkeys))
    ls8 = [loo[k]["dS8_sigma_diff"] for k in lkeys]
    lom = [loo[k]["dOm_sigma_diff"] for k in lkeys]
    ax.axvspan(-2.6, 2.6, color="#c6f6d5", alpha=0.35, label="Gate $|{\\rm LOO}| < 2.6\\sigma$")
    ax.axvline(0.0, color="0.3", ls="--", lw=1.0)
    ax.axvline(2.6, color="#c53030", ls=":", lw=1.1)
    ax.axvline(-2.6, color="#c53030", ls=":", lw=1.1)
    ax.scatter(ls8, yl - 0.14, s=46, marker="o", color="#2b6cb0", label=r"$\Delta S_8 / \sigma_{\rm diff}$", zorder=3)
    ax.scatter(lom, yl + 0.14, s=46, marker="s", color="#dd6b20", label=r"$\Delta \Omega_m / \sigma_{\rm diff}$", zorder=3)
    ax.set_yticks(yl)
    ax.set_yticklabels([k.replace("drop_", "Drop ").replace("L5_unwise_bright", "L5_bright") for k in lkeys], fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(-3.2, 3.2)
    ax.set_xlabel(r"Nested-data LOO pull $\Delta\theta / \sqrt{\sigma_{\rm sub}^2 - \sigma_{\rm full}^2}$ [$\sigma$]", fontsize=9.6)
    ax.set_title(f"C. 9-Bin Hybrid LOO (max = {d['max_abs_loo_sigma']:.2f}$\\sigma$ < 2.6$\\sigma$)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.0, loc="lower left", framealpha=0.92)
    ax.grid(axis="x", alpha=0.25)

    stamp = d["blinding"]["blind_id"]
    sha = d["blinding"]["blind_sha256"]
    fig.suptitle(
        f"River 2 Wave 6 (STRICTLY BLINDED — Zero-Centered Only, {stamp}:{sha}): "
        f"Hybrid Cov FoM +{bc['5bin_w6_hybrid_exact']['fom_change_pct_vs_ref']:.1f}%, "
        f"$\\sigma(\\Omega_m)$ -{bc['5bin_w6_hybrid_exact']['sigma_Om_tightening_pct_vs_4bin']:.1f}%, All {d['n_chains_total']} Chains $\\hat{{R}}\\leq${d['max_rhat_all_chains']:.4f}",
        fontsize=11.5, fontweight="bold", y=0.96,
    )
    out = FIG_DIR / "r2_w6_magbias_b2_ia_and_hybrid_cov.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main() -> None:
    p1 = make_bmode_figure()
    p2 = make_stress_and_hybrid_figure()
    print(f"Generated:\n  {p1}\n  {p2}")


if __name__ == "__main__":
    main()
