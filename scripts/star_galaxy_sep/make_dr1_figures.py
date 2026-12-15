#!/usr/bin/env python3
"""Generate 4 publication-quality figures for the Euclid DR1 validation of UNIONS v2.0.0
star-galaxy separation, PSF star purity, Galactic-latitude faint-star dilution, and blending."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path("/project/6001537/cmurray/euclid_dr1_sg_validation")
RES_DIR = BASE_DIR / "results"
FIG_DIR = BASE_DIR / "figures"
Q1_RES_DIR = Path("/project/6001537/cmurray/sharp_seeing_sg_sep/results")

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "figure.dpi": 180,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def fig1_paired_q1_vs_dr1(summary):
    paired = summary["paired_q1_vs_dr1_edfn"]
    edfn = summary["fields"]["dr1_edfn_deep"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

    # Left: PSF star purity (Q1 vs DR1 paired + c_vis check)
    labels = ["Q1 paired\n(plp>=0.8)", "DR1 Deep paired\n(plp>=0.8)", "DR1 Deep\n(c_vis>0.95)"]
    vals = [
        100 * paired["stars_purity_q1"],
        100 * paired["stars_purity_dr1"],
        100 * edfn["psf_stars"]["overall"]["purity_cvis95"],
    ]
    colors = ["#7b8fa1", "#1f6f8b", "#2a9d8f"]
    bars = ax1.bar(labels, vals, color=colors, width=0.55, edgecolor="k", linewidth=0.6)
    ax1.set_ylim(95.0, 100.4)
    ax1.set_ylabel("UNIONS v2.0.0 PSF star purity [%]")
    ax1.set_title(f"EDF-N PSF Star Purity: Q1 vs DR1 Deep (n={paired['n_paired_stars']:,})")
    ax1.grid(axis="y", alpha=0.25)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}%", ha="center", va="bottom", fontweight="bold")

    # Right: Calibrated WL galaxy faint-star contamination by tomographic bin
    bins = ["1", "2", "3", "4", "tomo_1_4", "0"]
    blabels = ["Bin 1", "Bin 2", "Bin 3", "Bin 4", "Bins 1-4", "Bin 0"]
    q1_v = [100 * paired["cal_by_tomo_paired"][b]["f_star_w_q1"] for b in bins]
    dr1_v = [100 * paired["cal_by_tomo_paired"][b]["f_star_w_dr1"] for b in bins]
    cvis_v = [
        100 * (edfn["calibrated_galaxies"]["tomo_1_4"]["f_star_cvis95_w"] if b == "tomo_1_4"
               else edfn["calibrated_galaxies"]["by_tomo_bin"][b]["f_star_cvis95_w"])
        for b in bins
    ]
    x = np.arange(len(bins))
    w = 0.27
    ax2.bar(x - w, q1_v, width=w, color="#7b8fa1", edgecolor="k", linewidth=0.5, label="Euclid Q1 (paired)")
    ax2.bar(x, dr1_v, width=w, color="#1f6f8b", edgecolor="k", linewidth=0.5, label="Euclid DR1 Deep (paired)")
    ax2.bar(x + w, cvis_v, width=w, color="#2a9d8f", edgecolor="k", linewidth=0.5, label="DR1 pure VIS c_vis>0.95")
    ax2.set_xticks(x)
    ax2.set_xticklabels(blabels)
    ax2.set_ylabel("w_des-weighted faint-star contamination f_star [%]")
    ax2.set_title(f"EDF-N WL Galaxy Star Contamination (n={paired['n_paired_cal']:,})")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(frameon=False)
    for i, (vq, vd) in enumerate(zip(q1_v, dr1_v)):
        ax2.text(x[i], max(vq, vd) + 0.015, f"{vd:.2f}%", ha="center", va="bottom", fontsize=8, color="#1f6f8b", fontweight="bold")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_dr1_vs_q1_edfn_paired.png", dpi=180)
    plt.close(fig)


def fig2_wide_psf_stars(summary):
    edfn = summary["fields"]["dr1_edfn_deep"]["psf_stars"]
    wide = summary["dr1_wide_north_combined"]["psf_stars"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

    # Left: Purity vs seeing (EDF-N Deep vs Wide North)
    see_keys = ["0.00-0.55", "0.55-0.70", "0.70-0.85", "0.85-2.00"]
    see_lbls = ["<0.55\"", "0.55-0.70\"", "0.70-0.85\"", ">0.85\""]
    x = np.arange(len(see_keys))
    p_edfn = [100 * edfn["by_seeing"][k]["purity"] if edfn["by_seeing"][k]["n"] >= 20 else np.nan for k in see_keys]
    p_wide = [100 * wide["by_seeing"][k]["purity"] if wide["by_seeing"][k]["n"] >= 20 else np.nan for k in see_keys]
    g_wide = [100 * wide["by_seeing"][k]["gal_leakage"] if wide["by_seeing"][k]["n"] >= 20 else np.nan for k in see_keys]
    ax1.plot(x, p_edfn, "o-", color="#e76f51", linewidth=2, markersize=7, label="DR1 EDF-N Deep (|b|~30 deg)")
    ax1.plot(x, p_wide, "s-", color="#1f6f8b", linewidth=2, markersize=7, label="DR1 Wide North (|b|=26-60 deg)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(see_lbls)
    ax1.set_ylim(97.0, 100.3)
    ax1.set_xlabel("MegaCam PSF FWHM [arcsec]")
    ax1.set_ylabel("UNIONS v2.0.0 PSF star purity [%]")
    ax1.set_title("PSF Star Purity vs Seeing (Euclid DR1 Truth)")
    ax1.grid(alpha=0.25)
    ax1.legend(frameon=False, loc="lower left")
    for i, (pw, gw) in enumerate(zip(p_wide, g_wide)):
        if np.isfinite(pw):
            n_w = wide["by_seeing"][see_keys[i]]["n"]
            ax1.text(x[i], pw + 0.08, f"{pw:.2f}%\n(n={n_w:,})", ha="center", va="bottom", fontsize=7.5, color="#1f6f8b")

    # Right: PSF size residual dT/T & rms de for isolated star vs close-pair/blended star vs leaked galaxy
    ov = wide["overall"]
    cats = ["Isolated\ntrue star", "Close-pair/binary\ntrue star (<1.5\")", "Leaked\ngalaxy"]
    dt_vals = [1e3 * ov["med_dT_T_star_iso"], 1e3 * ov["med_dT_T_star_blend"], 1e3 * ov["med_dT_T_gal"]]
    de_vals = [ov["rms_de_star_iso"], ov["rms_de_star_blend"], ov["rms_de_gal"]]
    xc = np.arange(len(cats))
    ax2.bar(xc - 0.18, dt_vals, width=0.35, color="#264653", label="Median dT/T [10^-3]")
    ax2.axhline(0, color="k", linewidth=0.6)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(cats)
    ax2.set_ylabel("Median PSF size residual dT/T [10^-3]", color="#264653")
    ax2.set_title("PSF Residuals by DR1 Morphology & Blending (Wide North)")
    ax2.grid(axis="y", alpha=0.25)
    ax2b = ax2.twinx()
    ax2b.spines["top"].set_visible(False)
    ax2b.bar(xc + 0.18, de_vals, width=0.35, color="#e76f51", alpha=0.85, label="RMS |de| (per comp)")
    ax2b.set_ylabel("Ellipticity residual RMS", color="#e76f51")
    for i, (dt, de) in enumerate(zip(dt_vals, de_vals)):
        ax2.text(xc[i] - 0.18, dt + (1.0 if dt >= 0 else -3.0), f"{dt:+.1f}", ha="center", fontsize=8, color="#264653", fontweight="bold")
        ax2b.text(xc[i] + 0.18, de + 0.0005, f"{de:.4f}", ha="center", fontsize=8, color="#e76f51", fontweight="bold")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_dr1_wide_psf_star_purity.png", dpi=180)
    plt.close(fig)


def fig3_gal_latitude_and_blending(summary):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6))

    # Left: f_star(w) vs Galactic latitude |b| across the DR1 patches with tomographic coverage
    fnames = ["dr1_wide_b28", "dr1_edfn_deep", "dr1_wide_b47", "dr1_wide_b57"]
    b_meds = [summary["fields"][f]["euclid_sanity"]["abs_b_med_deg"] for f in fnames]
    f_t14 = [100 * summary["fields"][f]["calibrated_galaxies"]["tomo_1_4"]["f_star_w"] for f in fnames]
    f_b4 = [100 * summary["fields"][f]["calibrated_galaxies"]["by_tomo_bin"]["4"]["f_star_w"] for f in fnames]
    all_fnames = ["dr1_wide_b28", "dr1_edfn_deep", "dr1_wide_b41", "dr1_wide_b47", "dr1_wide_b57"]
    b_all = [summary["fields"][f]["euclid_sanity"]["abs_b_med_deg"] for f in all_fnames]
    f_all = [100 * summary["fields"][f]["calibrated_galaxies"]["overall"]["f_star_w"] for f in all_fnames]

    ax1.plot(b_all, f_all, "^--", color="#264653", linewidth=1.4, markersize=5, alpha=0.75, label="All calibrated (incl. unbinned)")
    ax1.plot(b_meds, f_t14, "o-", color="#1f6f8b", linewidth=2, markersize=7, label="Tomo Bins 1-4 combined")
    ax1.plot(b_meds, f_b4, "s-", color="#e76f51", linewidth=2, markersize=7, label="Tomographic Bin 4")

    # Overlay csc|b| scaling anchored at EDF-N
    b_grid = np.linspace(24, 62, 100)
    csc_ratio = (1.0 / np.sin(np.radians(b_grid))) / (1.0 / np.sin(np.radians(b_meds[1])))
    ax1.plot(b_grid, f_t14[1] * csc_ratio, "--", color="#1f6f8b", alpha=0.45, label="csc|b| scaling (anchored EDF-N)")
    ax1.plot(b_grid, f_b4[1] * csc_ratio, "--", color="#e76f51", alpha=0.45)

    u_b = summary["unions_v2_abs_b"]["median_abs_b_deg"]
    ax1.axvline(u_b, color="#2a9d8f", linestyle=":", linewidth=1.8, label=f"UNIONS v2.0.0 median |b|={u_b:.1f} deg")
    ax1.set_xlabel("Galactic latitude |b| [deg]")
    ax1.set_ylabel("w_des-weighted faint-star contamination f_star [%]")
    ax1.set_title("Faint-Star Shear Dilution vs Galactic Latitude (DR1)")
    ax1.grid(alpha=0.25)
    ax1.legend(frameon=False, fontsize=8)

    # Right: Sub-MegaCam-PSF blending in UNIONS calibrated galaxies (DR1 Wide North)
    wide_cal = summary["dr1_wide_north_combined"]["calibrated_galaxies"]
    bins = ["1", "2", "3", "4", "tomo_1_4"]
    blabels = ["Bin 1", "Bin 2", "Bin 3", "Bin 4", "Bins 1-4"]
    m10 = [100 * (wide_cal["tomo_1_4"]["f_multi_1p0_w"] if b == "tomo_1_4" else wide_cal["by_tomo_bin"][b]["f_multi_1p0_w"]) for b in bins]
    gg15 = [100 * (wide_cal["tomo_1_4"]["f_gg_blend_1p5_w"] if b == "tomo_1_4" else wide_cal["by_tomo_bin"][b]["f_gg_blend_1p5_w"]) for b in bins]
    gs15 = [100 * (wide_cal["tomo_1_4"]["f_gs_blend_1p5_w"] if b == "tomo_1_4" else wide_cal["by_tomo_bin"][b]["f_gs_blend_1p5_w"]) for b in bins]
    x = np.arange(len(bins))
    ax2.bar(x - 0.18, m10, width=0.34, color="#264653", label=">=2 DR1 sources < 1.0\"")
    ax2.bar(x + 0.18, gg15, width=0.34, color="#2a9d8f", label="Gal+Gal blend < 1.5\"")
    ax2.bar(x + 0.18, gs15, bottom=gg15, width=0.34, color="#f4a261", label="Gal+Star blend < 1.5\"")
    ax2.set_xticks(x)
    ax2.set_xticklabels(blabels)
    ax2.set_ylabel("w_des-weighted blended fraction [%]")
    ax2.set_title("DR1 0.16\" Sub-PSF Blending in UNIONS Calibrated Galaxies")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(frameon=False, fontsize=8)
    for i, (v10, v15) in enumerate(zip(m10, [a + b for a, b in zip(gg15, gs15)])):
        ax2.text(x[i] - 0.18, v10 + 0.25, f"{v10:.1f}%", ha="center", fontsize=7.5, color="#264653", fontweight="bold")
        ax2.text(x[i] + 0.18, v15 + 0.25, f"{v15:.1f}%", ha="center", fontsize=7.5, color="#2a9d8f", fontweight="bold")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_dr1_wide_wl_star_contam_and_blending.png", dpi=180)
    plt.close(fig)


def fig4_sharp_seeing_dr1_vs_q1():
    exps = [("2617273", "0.54\""), ("2617492", "0.77\""), ("2621086", "0.91\"")]
    modes = [
        ("C_pr1026_1031_m225", "#1031 r<22.5"),
        ("D_pr1026_1031_m220", "#1031 r<22.0"),
        ("F_asym_m220", "Asym -4<n<+2.5\nr<22.0"),
    ]
    comp = json.loads((RES_DIR / "sharp_seeing_exposures_dr1_vs_q1.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), sharey=True)
    for ax, (eid, see) in zip(axes, exps):
        ed = comp[eid]
        x = np.arange(len(modes))
        w = 0.2
        pre_q1 = [100 * ed[m]["q1"]["pre_pur"] for m, _ in modes]
        pre_d1 = [100 * ed[m]["dr1"]["pre_pur"] for m, _ in modes]
        post_q1 = [100 * ed[m]["q1"]["post_pur"] for m, _ in modes]
        post_d1 = [100 * ed[m]["dr1"]["post_pur"] for m, _ in modes]
        ax.bar(x - 1.5 * w, pre_q1, width=w, color="#a8b8c8", label="Pre-PSFEx (Q1)")
        ax.bar(x - 0.5 * w, pre_d1, width=w, color="#457b9d", label="Pre-PSFEx (DR1)")
        ax.bar(x + 0.5 * w, post_q1, width=w, color="#f4a261", label="Post-PSFEx (Q1)")
        ax.bar(x + 1.5 * w, post_d1, width=w, color="#e76f51", label="Post-PSFEx (DR1)")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in modes], fontsize=8.5)
        ax.set_title(f"Exp {eid} (seeing {see})")
        ax.set_ylim(45, 102)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Star purity [%]")
    axes[2].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("ShapePipe #1026+#1031 Cut Verification: Euclid DR1 Deep vs Q1 Truth", y=0.99)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_sharp_seeing_cuts_dr1_vs_q1.png", dpi=180)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads((RES_DIR / "euclid_dr1_validation_summary.json").read_text())
    fig1_paired_q1_vs_dr1(summary)
    fig2_wide_psf_stars(summary)
    fig3_gal_latitude_and_blending(summary)
    fig4_sharp_seeing_dr1_vs_q1()
    print("Generated all 4 DR1 validation figures in", FIG_DIR, flush=True)


if __name__ == "__main__":
    main()
