#!/usr/bin/env python3
"""Generate publication-quality figures for the sharp-seeing PSF star selection
and Euclid Q1 EDF-N deep-field truth test of UNIONS v2.0.0 star-galaxy separation."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES_DIR = "/project/6001537/cmurray/sharp_seeing_sg_sep/results"
FIG_DIR = "/project/6001537/cmurray/sharp_seeing_sg_sep/figures"

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 180,
    "savefig.bbox": "tight",
})


def fig1_edfn_psf_stars(summary):
    ps = summary["psf_stars"]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))

    # Panel A: Galaxy leakage (%) vs magnitude and seeing
    ax = axes[0]
    mag_keys = list(ps["by_mag"].keys())
    x = np.arange(len(mag_keys))
    leak = [100.0 * ps["by_mag"][k]["gal_leakage"] for k in mag_keys]
    ambig = [100.0 * ps["by_mag"][k]["ambig_frac"] for k in mag_keys]
    ns = [ps["by_mag"][k]["n"] for k in mag_keys]
    bars = ax.bar(x, leak, color="#c0392b", alpha=0.85, label="Euclid-resolved galaxy")
    ax.bar(x, ambig, bottom=leak, color="#f39c12", alpha=0.65, label="Ambiguous (0.2 < p < 0.8)")
    for xi, l, a, n in zip(x, leak, ambig, ns):
        ax.text(xi, l + a + 0.25, f"{l:.1f}%\n(n={n//1000}k)" if n >= 1000 else f"{l:.1f}%\n(n={n})",
                ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["18–19.5", "19.5–20.5", "20.5–21.25", "21.25–22"])
    ax.set_xlabel("UNIONS r-band MAG")
    ax.set_ylabel("Contamination in UNIONS v2.0.0 PSF stars (%)")
    ax.set_title("PSF star contamination vs magnitude")
    ax.set_ylim(0, max([l + a for l, a in zip(leak, ambig)]) * 1.32 + 1.0)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Galaxy leakage (%) vs seeing (split by mag)
    ax = axes[1]
    see_keys = list(ps["by_seeing"].keys())
    sx = np.arange(len(see_keys))
    s_leak = [100.0 * ps["by_seeing"][k]["gal_leakage"] for k in see_keys]
    s_n = [ps["by_seeing"][k]["n"] for k in see_keys]
    ax.plot(sx, s_leak, "o-", color="#c0392b", lw=2, ms=6, label="All 18 < r < 22")
    # Overlay faintest bin 21.25-22.0 from 2D grid
    see2d = [("0.00", "0.65"), ("0.65", "0.80"), ("0.80", "0.90"), ("0.90", "2.00")]
    faint_x, faint_y = [], []
    for idx2, (sa, sb) in enumerate(see2d):
        k2 = f"see_{sa}_{sb}__mag_21.25_22.00"
        if k2 in ps["by_2d"] and ps["by_2d"][k2].get("n", 0) >= 20:
            faint_x.append(idx2 + 0.5 if idx2 == 0 else idx2 + 1)
            faint_y.append(100.0 * ps["by_2d"][k2]["gal_leakage"])
    if faint_x:
        ax.plot(faint_x, faint_y, "s--", color="#8e44ad", lw=1.8, ms=5.5, label="Faint bin 21.25 < r < 22.0")
    for xi, val, n in zip(sx, s_leak, s_n):
        ax.annotate(f"{val:.1f}%", (xi, val), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    ax.set_xticks(sx)
    ax.set_xticklabels(["<0.60\"", "0.60-0.70\"", "0.70-0.80\"", "0.80-0.90\"", ">0.90\""], rotation=15)
    ax.set_xlabel("PSF FWHM seeing (arcsec)")
    ax.set_ylabel("Euclid-resolved galaxy leakage (%)")
    ax.set_title("PSF star contamination vs seeing")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel C: PSF size residual dT/T histogram for true stars vs leaked galaxies
    ax = axes[2]
    st = pd.read_parquet(os.path.join(RES_DIR, "edfn_stars_x_euclid.parquet"),
                         columns=["euc_matched", "euc_cls", "dT_T", "de_abs", "HSM_FLAG_PSF", "HSM_FLAG_STAR"])
    st = st[st["euc_matched"] & (st["HSM_FLAG_PSF"] == 0) & (st["HSM_FLAG_STAR"] == 0) & (st["dT_T"].abs() < 0.25)]
    bins = np.linspace(-0.08, 0.16, 65)
    s_dt = st.loc[st["euc_cls"] == 1, "dT_T"].to_numpy()
    g_dt = st.loc[st["euc_cls"] == 0, "dT_T"].to_numpy()
    ax.hist(s_dt * 1e3, bins=bins * 1e3, density=True, histtype="stepfilled", color="#2980b9", alpha=0.45,
            label=f"Euclid true stars\nmed={np.median(s_dt)*1e3:+.1f}e-3")
    ax.hist(g_dt * 1e3, bins=bins * 1e3, density=True, histtype="step", color="#c0392b", lw=2.0,
            label=f"Leaked galaxies\nmed={np.median(g_dt)*1e3:+.1f}e-3")
    ax.axvline(0, color="k", ls=":", lw=1)
    ax.set_xlabel(r"PSF size residual $\delta T / T \times 10^3$")
    ax.set_ylabel("Normalized density")
    ax.set_title("PSF size residual: stars vs leaked galaxies")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(alpha=0.25)

    fig.suptitle("UNIONS v2.0.0 PSF Star Validation vs Euclid Q1 (0.16\" VIS Truth, EDF-N)", y=1.03, fontsize=12, fontweight="bold")
    out = os.path.join(FIG_DIR, "fig1_edfn_psf_star_purity.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


def fig2_edfn_wl_contamination(summary):
    cg = summary["calibrated_galaxies"]
    cmix = summary["comprehensive_mix"]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8))

    # Panel A: Weighted star contamination by tomographic bin
    ax = axes[0, 0]
    bins_lbl = ["Bin 1", "Bin 2", "Bin 3", "Bin 4", "Unbinned\n(Bin 0)", "Tomo 1-4\n(All)"]
    vals_w = [
        100 * cg["by_tomo_bin"]["1"]["f_star_w"],
        100 * cg["by_tomo_bin"]["2"]["f_star_w"],
        100 * cg["by_tomo_bin"]["3"]["f_star_w"],
        100 * cg["by_tomo_bin"]["4"]["f_star_w"],
        100 * cg["by_tomo_bin"]["0"]["f_star_w"],
        100 * cg["tomo_1_4"]["f_star_w"],
    ]
    vals_95 = [
        100 * cg["by_tomo_bin"]["1"]["f_star95_w"],
        100 * cg["by_tomo_bin"]["2"]["f_star95_w"],
        100 * cg["by_tomo_bin"]["3"]["f_star95_w"],
        100 * cg["by_tomo_bin"]["4"]["f_star95_w"],
        100 * cg["by_tomo_bin"]["0"]["f_star95_w"],
        100 * cg["tomo_1_4"]["f_star95_w"],
    ]
    x = np.arange(len(bins_lbl))
    ax.bar(x - 0.18, vals_w, width=0.35, color="#2c3e50", alpha=0.85, label="Euclid star (p >= 0.8)")
    ax.bar(x + 0.18, vals_95, width=0.35, color="#16a085", alpha=0.85, label="Strict star (p >= 0.95)")
    for xi, vw in zip(x, vals_w):
        ax.text(xi - 0.18, vw + 0.02, f"{vw:.2f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(bins_lbl)
    ax.set_ylabel(r"$w_{\rm des}$-weighted star fraction (%)")
    ax.set_title(r"WL galaxy sample star contamination ($\Delta m_{\rm dil} \approx -f_\star$)")
    ax.set_ylim(0, max(vals_w) * 1.18)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Weighted star fraction vs MAG_AUTO
    ax = axes[0, 1]
    mk = list(cg["by_mag"].keys())
    mx = np.arange(len(mk))
    mv = [100 * cg["by_mag"][k]["f_star_w"] for k in mk]
    mv95 = [100 * cg["by_mag"][k]["f_star95_w"] for k in mk]
    ax.plot(mx, mv, "o-", color="#2c3e50", lw=2, label="Euclid star (p >= 0.8)")
    ax.plot(mx, mv95, "s--", color="#16a085", lw=1.6, label="Strict star (p >= 0.95)")
    for xi, v in zip(mx, mv):
        ax.annotate(f"{v:.2f}%", (xi, v), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    ax.set_xticks(mx)
    ax.set_xticklabels(mk)
    ax.set_xlabel("UNIONS MAG_AUTO")
    ax.set_ylabel(r"$w_{\rm des}$-weighted star fraction (%)")
    ax.set_title("WL sample star contamination vs magnitude")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)

    # Panel C: Weighted star fraction vs SIZE_RATIO (T / T_PSF)
    ax = axes[1, 0]
    sk = list(cg["by_size_ratio"].keys())
    sx = np.arange(len(sk))
    sv = [100 * cg["by_size_ratio"][k]["f_star_w"] for k in sk]
    ax.bar(sx, sv, color="#e67e22", alpha=0.85)
    for xi, v in zip(sx, sv):
        ax.text(xi, v + 0.03, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(sx)
    ax.set_xticklabels(sk)
    ax.set_xlabel(r"ngmix SIZE_RATIO ($T / T_{\rm PSF}$)")
    ax.set_ylabel(r"$w_{\rm des}$-weighted star fraction (%)")
    ax.set_title("WL sample star contamination vs ngmix size ratio")
    ax.set_ylim(0, max(sv) * 1.16)
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Comprehensive detections true star vs galaxy fraction (18-23 mag)
    ax = axes[1, 1]
    ck = list(cmix.keys())
    cx = np.arange(len(ck))
    c_star = [100 * cmix[k]["true_star_frac"] for k in ck]
    c_gal = [100 * cmix[k]["true_gal_frac"] for k in ck]
    ax.bar(cx, c_star, color="#2980b9", alpha=0.85, label="Euclid true stars")
    ax.bar(cx, c_gal, bottom=c_star, color="#c0392b", alpha=0.75, label="Euclid true galaxies")
    ax.axvline(3.5, color="k", ls="--", lw=1.5, label="r = 22.0 cut")
    for xi, s_f in zip(cx, c_star):
        ax.text(xi, s_f / 2, f"{s_f:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
    ax.set_xticks(cx)
    ax.set_xticklabels(ck, rotation=15)
    ax.set_xlabel("UNIONS comprehensive MAG_AUTO")
    ax.set_ylabel("True population share (%)")
    ax.set_title("True star vs galaxy mix (why 22.0-22.5 contaminates PSF stars)")
    ax.legend(frameon=False, loc="center right")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("UNIONS v2.0.0 Weak-Lensing Galaxy Sample vs Euclid Q1 VIS Truth (EDF-N)", y=1.01, fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig2_edfn_wl_star_contamination.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


def fig3_and_fig4_sharp_seeing(rows):
    df = pd.DataFrame(rows)
    df = df[df["n_det"] > 0].copy()

    # Extract per-CCD CR8 hit rates and arm metrics
    cr8_18_22 = [r["cr8_stats"]["18.0-22.0"]["ima_bit8_frac"] for r in rows if r["n_det"] > 0]
    cr8_core = [r["cr8_stats"]["18.0-22.0"]["core_bit8_frac"] for r in rows if r["n_det"] > 0]
    cr8_19_205 = [r["cr8_stats"]["19.0-20.5"]["ima_bit8_frac"] for r in rows if r["n_det"] > 0]
    df["cr8_ima"] = cr8_18_22
    df["cr8_core"] = cr8_core
    df["cr8_bright"] = cr8_19_205

    # --- Figure 3: CR flag 8 core-clipping mechanism vs seeing ---
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))
    exp_colors = {
        "2873893": "#c0392b",
        "2873896": "#e74c3c",
        "2617273": "#e67e22",
        "2617492": "#2980b9",
        "2621086": "#16a085",
    }
    exp_labels = {
        "2873893": "2873893 (broken sharp, Gaia)",
        "2873896": "2873896 (broken sharp, Gaia)",
        "2617273": "2617273 (EDF-N sharp, Euclid)",
        "2617492": "2617492 (EDF-N median, Euclid)",
        "2621086": "2621086 (EDF-N poor, Euclid)",
    }

    ax = axes[0]
    for exp_id, grp in df.groupby("exp"):
        ax.scatter(grp["true_fwhm_arcsec"], 100.0 * grp["cr8_ima"],
                   s=28, alpha=0.8, color=exp_colors.get(exp_id, "gray"), label=exp_labels.get(exp_id, exp_id))
    ax.axvline(0.55, color="k", ls="--", lw=1.2, alpha=0.7, label="0.55\" sharp-seeing threshold")
    ax.set_xlabel("True stellar FWHM on CCD (arcsec)")
    ax.set_ylabel("True stars (18 < r < 22) hit by CR flag 8 (%)")
    ax.set_title("Delivered CR flag 8 clips sharp star cores across all CCDs")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel B: CR flag 8 vs magnitude for each exposure
    ax = axes[1]
    mag_bins = ["17.5-19.0", "19.0-20.5", "20.5-22.0"]
    mx = np.arange(len(mag_bins))
    for exp_id in ["2873893", "2873896", "2617273", "2617492", "2621086"]:
        sub = [r for r in rows if r["exp"] == exp_id and r["n_det"] > 0]
        if not sub:
            continue
        ys = []
        for mb in mag_bins:
            vals = [r["cr8_stats"][mb]["ima_bit8_frac"] for r in sub if np.isfinite(r["cr8_stats"][mb]["ima_bit8_frac"])]
            ys.append(100.0 * np.median(vals) if vals else np.nan)
        fwhm_med = np.nanmedian([r["true_fwhm_arcsec"] for r in sub])
        ax.plot(mx, ys, "o-", lw=2, color=exp_colors[exp_id], label=f"{exp_id} ({fwhm_med:.2f}\")")
    ax.set_xticks(mx)
    ax.set_xticklabels(mag_bins)
    ax.set_xlabel("r-band MAG_AUTO bin")
    ax.set_ylabel("Median per-CCD CR flag 8 hit rate (%)")
    ax.set_title("CR flag 8 hits faint & mid-mag stars hardest in sharp seeing")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.25)

    fig.suptitle("Why Sharp Seeing Breaks Run 1 PSF Star Selection (CR Flag 8 Mechanism)", y=1.02, fontsize=12, fontweight="bold")
    fig.tight_layout()
    out3 = os.path.join(FIG_DIR, "fig3_sharp_seeing_cr8_mechanism.png")
    fig.savefig(out3)
    plt.close(fig)
    print(f"Wrote {out3}")

    # --- Figure 4: Arm comparison & PSFEx validation on sharp-seeing & EDF-N exposures ---
    arm_order = [
        ("A_run1", "Run 1"),
        ("B_noCR8_run1box", "No-CR8\n+Run1"),
        ("C_pr1026_1031_m225", "#1026+1031\n(r<22.5)"),
        ("D_pr1026_1031_m220", "#1026+1031\n(r<22.0)"),
        ("E_gaia_anchor_m220", "Gaia-anch\n(r<22.0)"),
        ("F_asym_m220", "Asym<+2.5σ\n(r<22.0)"),
    ]
    arm_colors = ["#c0392b", "#e67e22", "#8e44ad", "#2980b9", "#16a085", "#27ae60"]

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))

    # Panel A: Galaxy-trained CCDs (out of 80 CCDs on 2873893 + 2873896)
    ax = axes[0]
    sharp_rows = [r for r in rows if r["exp"] in ("2873893", "2873896") and r["n_det"] > 0]
    x = np.arange(len(arm_order))
    gal_tr = [sum(1 for r in sharp_rows if r["arms"][k]["galaxy_trained"]) for k, _ in arm_order]
    comp_med = [100 * np.nanmedian([r["arms"][k]["completeness_220"] for r in sharp_rows]) for k, _ in arm_order]
    ax.bar(x, gal_tr, color=arm_colors, alpha=0.85)
    for xi, g, c in zip(x, gal_tr, comp_med):
        ax.text(xi, g + 1.0, f"{g}/{len(sharp_rows)}\n(comp {c:.0f}%)", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in arm_order], fontsize=7.8)
    ax.set_ylabel("Galaxy-trained CCDs (box_ratio > 1.20)")
    ax.set_title("2873893 + 2873896 (80 sharp CCDs)")
    ax.set_ylim(0, max(gal_tr) * 1.28 + 6)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Pre-PSFEx vs Post-PSFEx Purity & Completeness on EDF-N Euclid exposures
    ax = axes[1]
    edfn_rows = [r for r in rows if r["exp"] in ("2617273", "2617492", "2621086") and r["n_det"] > 0]
    for (k, lbl), col in zip(arm_order, arm_colors):
        pur_pre = 100 * np.nanmedian([r["arms"][k]["purity_matched"] for r in edfn_rows])
        cmp = 100 * np.nanmedian([r["arms"][k]["completeness_220"] for r in edfn_rows])
        ax.scatter([cmp], [pur_pre], s=95, color=col, marker="o", zorder=4, label=lbl.replace("\n", " "))
        post_vals = [r["arms"][k].get("psfex_accepted_purity", np.nan) for r in edfn_rows]
        if np.any(np.isfinite(post_vals)):
            pur_post = 100 * np.nanmedian(post_vals)
            ax.scatter([cmp], [pur_post], s=110, facecolors="none", edgecolors=col, linewidths=2.0, marker="^", zorder=5)
            ax.plot([cmp, cmp], [pur_pre, pur_post], ":", color=col, lw=1.2)
    ax.scatter([], [], s=70, color="gray", marker="o", label="Pre-PSFEx (setools)")
    ax.scatter([], [], s=80, facecolors="none", edgecolors="gray", linewidths=1.8, marker="^", label="Post-PSFEx (FLAGS_PSF=0)")
    ax.set_xlabel("Median per-CCD completeness (18 < r < 22, %)")
    ax.set_ylabel("Median per-CCD Euclid star purity (%)")
    ax.set_title("EDF-N (Euclid 0.16\" truth, 120 CCDs)")
    ax.legend(frameon=False, fontsize=7.2, loc="lower left", ncol=2)
    ax.grid(alpha=0.25)

    # Panel C: PSFEx reserve-star RMS(de) on sharp exposures 2873893 + 2873896
    ax = axes[2]
    psf_arms = [
        ("A_run1", "Run 1"),
        ("C_pr1026_1031_m225", "#1026+#1031\n(r<22.5)"),
        ("D_pr1026_1031_m220", "#1026+#1031\n(r<22.0)"),
        ("E_gaia_anchor_m220", "Gaia-anchor\n(r<22.0)"),
        ("F_asym_m220", "Asym <+2.5σ\n(r<22.0)"),
    ]
    data_box = []
    labels_box = []
    for k, lbl in psf_arms:
        vals = [r["arms"][k]["psfex_med_abs_de"] for r in sharp_rows if r["arms"][k].get("psfex_ok")]
        data_box.append(vals if vals else [np.nan])
        med = np.nanmedian(vals) if vals else np.nan
        n_ok = len(vals)
        n_bad = sum(1 for v in vals if v > 0.04)
        labels_box.append(f"{lbl}\nmed={med:.3f}\n({n_ok}/80, >0.04:{n_bad})")
    bp = ax.boxplot(data_box, tick_labels=labels_box, showfliers=False, patch_artist=True)
    for patch, col in zip(bp["boxes"], ["#c0392b", "#8e44ad", "#2980b9", "#16a085", "#27ae60"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
    ax.axhline(0.04, color="k", ls="--", lw=1.2, label="Run-2 0.04 QA gate")
    ax.set_ylabel(r"PSFEx reserve-star median $|\delta e|$ on true Gaia stars")
    ax.set_title("PSFEx recovery on sharp exposures 2873893 & 2873896")
    ax.tick_params(axis="x", labelsize=7.2)
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Sharp-Seeing Star Selection Fixes & PSFEx Model Validation", y=1.02, fontsize=12, fontweight="bold")
    fig.tight_layout()
    out4 = os.path.join(FIG_DIR, "fig4_sharp_seeing_fixes_psfex.png")
    fig.savefig(out4)
    plt.close(fig)
    print(f"Wrote {out4}")


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    with open(os.path.join(RES_DIR, "edfn_euclid_summary.json")) as f:
        summary = json.load(f)
    fig1_edfn_psf_stars(summary)
    fig2_edfn_wl_contamination(summary)

    exp_json = os.path.join(RES_DIR, "sharp_seeing_exposures_results.json")
    if os.path.exists(exp_json):
        with open(exp_json) as f:
            rows = json.load(f)
        fig3_and_fig4_sharp_seeing(rows)


if __name__ == "__main__":
    main()
