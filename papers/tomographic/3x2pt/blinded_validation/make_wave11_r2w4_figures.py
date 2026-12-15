#!/usr/bin/env python3
"""River 2 Wave 4: Generate Strictly Blinded Publication Figures for
(1) 5-bin L3 DESI DR1 clustering-z rescue test, and
(2) High-z frostz+unWISE L5_unwise calibration, null tests, and 4-bin vs 5-bin closure.

HARD BLINDING WALL:
- Reads ONLY zero-centered summary JSONs carrying verified blind stamps.
- NEVER plots absolute (Omega_m, S_8, sigma_8).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BV_DIR = Path(__file__).resolve().parent
R4_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4/data")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")

if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from blinding import require_blind_stamp  # noqa: E402
from wave11_5bin_l3_desi_rescue import shift_and_stretch_nz  # noqa: E402

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 160,
})


def make_fig1_l3_rescue() -> Path:
    resc = json.loads((R4_DATA_DIR / "wave11_5bin_l3_desi_rescue.json").read_text())
    require_blind_stamp({"BLIND_ID": resc["blind_id"], "BLIND_MODE": resc["blind_mode"]})
    som = json.loads((R4_DATA_DIR / "wave10_frostz_som_nz.json").read_text())
    desi = json.loads((R4_DATA_DIR / "wave10_desi_clustering_z.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2))

    # Panel A: drop_L3 pulls across all 6 rescue variants
    vkeys = [
        ("baseline_w10_som", "Wave 10 SOM\n(baseline)"),
        ("anchor_L3_desi_template", "Anchor L3\n(DESI template)"),
        ("anchor_L3_desi_direct", "Anchor L3\n(DESI direct)"),
        ("anchor_all5_desi_template", "Anchor all 5\n(DESI template)"),
        ("anchor_all5_desi_direct", "Anchor all 5\n(DESI direct)"),
        ("free_L3_dz_wide_prior", "Free L3 dz\n(sigma=0.05)"),
    ]
    y_pos = np.arange(len(vkeys))
    om_vals = [resc["variants"][k]["loo"]["drop_L3"]["dOm_sigma_diff"] for k, _ in vkeys]
    s8_vals = [resc["variants"][k]["loo"]["drop_L3"]["dS8_sigma_diff"] for k, _ in vkeys]
    max_om = [resc["variants"][k]["max_abs_drop_L_Om"] for k, _ in vkeys]

    ax1.axvspan(-2.0, 2.0, color="#d4edda", alpha=0.55, label=r"$\pm 2\sigma$ target")
    ax1.axvline(0.0, color="k", lw=0.8, ls="--")
    ax1.barh(y_pos - 0.18, om_vals, height=0.34, color="#c0392b", alpha=0.88, label=r"$\mathrm{drop\_L3}\;\Delta\Omega_m / \sigma_{\mathrm{diff}}$")
    ax1.barh(y_pos + 0.18, s8_vals, height=0.34, color="#2980b9", alpha=0.88, label=r"$\mathrm{drop\_L3}\;\Delta S_8 / \sigma_{\mathrm{diff}}$")
    for i, (ov, sv, mo) in enumerate(zip(om_vals, s8_vals, max_om)):
        ax1.text(ov + (0.08 if ov >= 0 else -0.08), i - 0.18, f"{ov:+.2f}σ", va="center",
                 ha="left" if ov >= 0 else "right", fontsize=8.5, fontweight="bold", color="#922b21")
        ax1.text(sv + (0.08 if sv >= 0 else -0.08), i + 0.18, f"{sv:+.2f}σ", va="center",
                 ha="left" if sv >= 0 else "right", fontsize=8.2, color="#1f618d")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([lbl for _, lbl in vkeys])
    ax1.invert_yaxis()
    ax1.set_xlabel(r"Blinded $\mathrm{drop\_L3}$ Shift ($\Delta\theta / \sigma_{\mathrm{diff}}$)")
    ax1.set_title("5-Bin L3 DESI Clustering-z Rescue Test (Re-Blinded)")
    ax1.set_xlim(-3.0, 4.5)
    ax1.legend(loc="upper left", frameon=True, fontsize=8.0)
    ax1.grid(axis="x", alpha=0.25)

    # Panel B: L3 n(z) vs DESI DR1 w_ur
    curve3 = som["depth_stratified_q70"]["nz_curves"]["3"]
    zg = np.asarray(curve3["z"], dtype=np.float64)
    nz_som = np.asarray(curve3["nz_som_deep"], dtype=np.float64)
    nz_som /= np.trapezoid(nz_som, zg)

    b3_rec = desi["schemes"]["depth_stratified_q70"][2]
    z_mids = np.asarray(desi["z_mids"], dtype=np.float64)
    y15 = np.array([np.nan if x is None else float(x) for x in b3_rec["y_wz_1_5"]], dtype=np.float64)
    e15 = np.array([np.nan if x is None else float(x) for x in b3_rec["y_err_1_5"]], dtype=np.float64)
    mw = np.isfinite(y15) & (z_mids >= 0.28) & (z_mids <= 0.78)
    # Normalize DESI w_ur to match area of nz_som in window
    area_wz = float(np.trapezoid(np.clip(y15[mw], 0.0, None), z_mids[mw]))
    scale = 1.0 / max(area_wz, 1e-6)

    nz_tpl = shift_and_stretch_nz(zg, nz_som, dz=-0.0170, stretch=1.0989)
    nz_dir = shift_and_stretch_nz(zg, nz_som, dz=resc["desi_direct_shifts"][2]["dz_direct"], stretch=resc["desi_direct_shifts"][2]["stretch_direct"])

    ax2.plot(zg, nz_som, lw=2.2, color="#2c3e50", label=f"Wave 10 SOM deep (z={resc['variants']['baseline_w10_som']['z_means'][2]:.3f})")
    ax2.plot(zg, nz_tpl, lw=1.8, ls="--", color="#e67e22", label=f"DESI template anchor (z={resc['variants']['anchor_L3_desi_template']['z_means'][2]:.3f})")
    ax2.plot(zg, nz_dir, lw=1.8, ls=":", color="#27ae60", label=f"DESI direct anchor (z={resc['variants']['anchor_L3_desi_direct']['z_means'][2]:.3f})")
    ax2.errorbar(z_mids[mw], y15[mw] * scale, yerr=e15[mw] * scale, fmt="o", ms=4.5, color="#8e44ad", capsize=2.5, label="DESI DR1 w_ur (1–5 Mpc/h)")
    ax2.set_xlim(0.25, 0.80)
    ax2.set_ylim(-0.3, 12.6)
    ax2.set_xlabel("Redshift z")
    ax2.set_ylabel("Normalized n(z)")
    ax2.set_title("5-Bin L3 [0.46, 0.59]: SOM n(z) vs DESI DR1 w_ur")
    ax2.legend(loc="upper right", frameon=True)
    ax2.grid(alpha=0.25)

    verdict_txt = resc["verdict"]["summary"]
    fig.suptitle(f"River 2 Wave 4 — 5-Bin L3 DESI Rescue Test (STRICTLY BLINDED | {resc['blind_id']})", fontsize=12, fontweight="bold")
    fig.text(0.5, 0.01, verdict_txt, ha="center", fontsize=8.8, style="italic", color="#333333")
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    out = FIG_DIR / "r2_w4_5bin_l3_desi_rescue.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def make_fig2_l5_unwise_and_closure() -> Path:
    cal = json.loads((R4_DATA_DIR / "wave11_l5_unwise_som_nz_and_alpha.json").read_text())
    wz = json.loads((R4_DATA_DIR / "wave11_l5_unwise_desi_wz.json").read_text())
    meas = json.loads((R4_DATA_DIR / "wave11_l5_unwise_measure.json").read_text())
    cl = json.loads((R4_DATA_DIR / "wave11_4bin_plus_l5_closure.json").read_text())
    require_blind_stamp({"BLIND_ID": cl["blind_id"], "BLIND_MODE": cl["blind_mode"]})

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6))
    ax1, ax2, ax3, ax4 = axes.ravel()

    # Panel A: L5_unwise n(z) calibration (SOM deep, SOM all, raw deep, DESI DR1 LRG+ELG w_ur)
    som = cal["som_nz"]
    zg = np.asarray(som["nz_curves"]["z"], dtype=np.float64)
    nz_sd = np.asarray(som["nz_curves"]["nz_som_deep"], dtype=np.float64)
    nz_sa = np.asarray(som["nz_curves"]["nz_som_all"], dtype=np.float64)
    nz_rd = np.asarray(som["nz_curves"]["nz_raw_deep"], dtype=np.float64)

    zm_wz = np.asarray(wz["z_mids"], dtype=np.float64)
    y15 = np.array([np.nan if x is None else float(x) for x in wz["y_wz_1_5"]], dtype=np.float64)
    e15 = np.array([np.nan if x is None else float(x) for x in wz["y_err_1_5"]], dtype=np.float64)
    mw = np.isfinite(y15) & (zm_wz >= 0.60) & (zm_wz <= 1.28)
    scale = 1.0 / max(float(np.trapezoid(np.clip(y15[mw], 0.0, None), zm_wz[mw])), 1e-6)

    ax1.plot(zg, nz_sd, lw=2.3, color="#1f77b4", label=f"8-band SOM deep (z={som['z_mean_som_deep']:.3f}, cov={100*som['som_cov10_deep']:.0f}%)")
    ax1.plot(zg, nz_sa, lw=1.9, ls="--", color="#2ca02c", label=f"8-band SOM all-val (z={som['z_mean_som_all']:.3f}, cov={100*som['som_cov10_all']:.0f}%)")
    ax1.plot(zg, nz_rd, lw=1.4, ls=":", color="#7f7f7f", label=f"Raw deep (z={som['z_mean_raw_deep']:.3f})")
    ax1.errorbar(zm_wz[mw], y15[mw] * scale, yerr=e15[mw] * scale, fmt="o", ms=4.5, color="#8e44ad", capsize=2.5,
                 label=f"DESI LRG+ELG w_ur (z_dir={wz['direct_moments_1_5']['z_mean_wz_direct']:.3f})")
    ax1.axvspan(0.80, 1.05, color="#f0f0f0", alpha=0.5, zorder=0)
    ax1.set_xlim(0.55, 1.30)
    ax1.set_ylim(-0.3, None)
    ax1.set_xlabel("Redshift z")
    ax1.set_ylabel("Normalized n(z)")
    alpha_v = cal["alpha_mag"]["full_dk0p01"]["alpha_mag_flux"]
    alpha_e = cal["alpha_mag"]["full_dk0p01"]["alpha_mag_err"]
    ax1.set_title(f"L5_unwise [0.80, 1.05]: n(z) & alpha_mag={alpha_v:.2f}±{alpha_e:.2f}")
    ax1.legend(loc="upper right", frameon=True)
    ax1.grid(alpha=0.25)

    # Panel B: Depth-selection coupling (optical & WISE W1) + null-test summary
    dc = meas["depth_selection_coupling"]
    cats = ["Raw szn≤0.025\n(opt depth)", "Raw szn≤0.025\n(WISE W1)", "q70 strat\n(opt depth)", "q70 strat\n(WISE W1)", "q70 strat\n(combined)"]
    vals = [
        abs(dc["raw_szn025_vs_opt_depth"]["slope_per_sigma_depth"]),
        abs(dc["raw_szn025_vs_wise_w1_depth"]["slope_per_sigma_depth"]),
        abs(dc["q70_vs_opt_depth"]["slope_per_sigma_depth"]),
        abs(dc["q70_vs_wise_w1_depth"]["slope_per_sigma_depth"]),
        abs(dc["q70_vs_comb_depth"]["slope_per_sigma_depth"]),
    ]
    colors = ["#c0392b", "#e67e22", "#27ae60", "#16a085", "#2980b9"]
    ax2.bar(np.arange(len(cats)), vals, color=colors, alpha=0.88)
    ax2.set_ylim(0.0, max(vals) * 1.18)
    for i, v in enumerate(vals):
        ax2.text(i, v + 0.0005, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(np.arange(len(cats)))
    ax2.set_xticklabels(cats, fontsize=8.5)
    ax2.set_ylabel(r"$|d f_{\mathrm{sel}} / d(\mathrm{depth}/\sigma)|$")
    gx_n = meas["null_tests"]["gamma_x_theta_ge_7"]
    opt_sp = meas["null_tests"]["opt_depth_split_w"]
    w1_sp = meas["null_tests"]["wise_w1_depth_split_w"]
    ax2.set_title("L5_unwise Depth-Invariance & Null Tests")
    ax2.text(
        0.97, 0.95,
        f"N_lenses = {meas['n_selected_l5_unwise']:,} ({meas['area_eff_deg2']:.0f} deg²)\n"
        f"w_sys(opt+W1): R²_oof={meas['wsys_opt_plus_w1']['r2_oof']:.4f}, std={meas['wsys_opt_plus_w1']['w_std']:.3f}\n"
        f"γ_× null (θ≥7'): χ²/ν={gx_n['rchi2']:.2f} (PTE={gx_n['pte']:.2f})\n"
        f"Opt-depth Δw χ²/ν={opt_sp['rchi2_shot_10_100']:.2f} | W1 Δw χ²/ν={w1_sp['rchi2_shot_10_100']:.2f}",
        transform=ax2.transAxes, ha="right", va="top", fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )
    ax2.grid(axis="y", alpha=0.25)

    # Panel C: Full LOO internal consistency for 4-bin + L5_unwise
    loo = cl["five_bin_with_l5_unwise"]["loo"]
    lkeys = ["drop_L1", "drop_L2", "drop_L3", "drop_L4", "drop_L5_unwise", "drop_S1", "drop_S2", "drop_S3", "drop_S4"]
    x_l = np.arange(len(lkeys))
    s8_l = [loo[k]["dS8_sigma_diff"] for k in lkeys]
    om_l = [loo[k]["dOm_sigma_diff"] for k in lkeys]
    ax3.axhspan(-2.0, 2.0, color="#d4edda", alpha=0.5, label=r"$\pm 2\sigma$")
    ax3.axhline(0.0, color="k", lw=0.8, ls="--")
    ax3.bar(x_l - 0.18, s8_l, width=0.34, color="#2980b9", alpha=0.88, label=r"$\Delta S_8 / \sigma_{\mathrm{diff}}$")
    ax3.bar(x_l + 0.18, om_l, width=0.34, color="#c0392b", alpha=0.88, label=r"$\Delta\Omega_m / \sigma_{\mathrm{diff}}$")
    ax3.set_xticks(x_l)
    ax3.set_xticklabels([k.replace("drop_", "-").replace("_unwise", "\n(unWISE)") for k in lkeys], fontsize=8.5)
    ax3.set_ylabel(r"Blinded LOO Shift ($\Delta\theta / \sigma_{\mathrm{diff}}$)")
    ax3.set_title("4-Bin + L5_unwise Full LOO Internal Consistency")
    ax3.legend(loc="upper right", frameon=True)
    ax3.grid(axis="y", alpha=0.25)

    # Panel D: Blinded precision & FoM comparison + zero-centered shifts
    b4 = cl["four_bin_baseline"]
    b5 = cl["five_bin_with_l5_unwise"]
    sens = b5["nz_sensitivity"]
    vext = b5["variants_extra"]
    rows_cmp = [
        ("4-bin prod\n(EFT 8/6)", 0.0, 0.0, b4["sigma_S8"], b4["sigma_Om"], b4["fom_S8_Om"]),
        ("4-bin + L5_unwise\n(EFT 8/6)", b5["dS8_over_4bin_sigma"], b5["dOm_over_4bin_sigma"], b5["sigma_S8"], b5["sigma_Om"], b5["fom_S8_Om"]),
        ("4-bin + L5_unwise\n(12/12 Mpc/h)", vext["3x2pt_12_12"]["dS8_vs_5b_unwise"] / b4["sigma_S8"] + b5["dS8_over_4bin_sigma"],
         vext["3x2pt_12_12"]["dOm_vs_5b_unwise"] / b4["sigma_Om"] + b5["dOm_over_4bin_sigma"],
         vext["3x2pt_12_12"]["sigma_S8"], vext["3x2pt_12_12"]["sigma_Om"], np.nan),
        ("4-bin + L5_unwise\n(SOM all-val)", sens["l5_nz_som_all"]["dS8_over_prod_sigma"] + b5["dS8_over_4bin_sigma"],
         sens["l5_nz_som_all"]["dOm_over_prod_sigma"] + b5["dOm_over_4bin_sigma"],
         sens["l5_nz_som_all"]["sigma_S8"], sens["l5_nz_som_all"]["sigma_Om"], sens["l5_nz_som_all"]["fom_S8_Om"]),
        ("4-bin + L5_unwise\n(DESI anchored)", sens["l5_desi_wz_anchored"]["dS8_over_prod_sigma"] + b5["dS8_over_4bin_sigma"],
         sens["l5_desi_wz_anchored"]["dOm_over_prod_sigma"] + b5["dOm_over_4bin_sigma"],
         sens["l5_desi_wz_anchored"]["sigma_S8"], sens["l5_desi_wz_anchored"]["sigma_Om"], sens["l5_desi_wz_anchored"]["fom_S8_Om"]),
    ]
    yp = np.arange(len(rows_cmp))
    ax4.axvline(0.0, color="k", lw=0.8, ls="--")
    ax4.axvspan(-1.0, 1.0, color="#ebf5fb", alpha=0.6)
    ax4.errorbar([r[1] for r in rows_cmp], yp - 0.14, xerr=[r[3] / b4["sigma_S8"] for r in rows_cmp],
                 fmt="o", color="#2980b9", capsize=3, label=r"$\Delta S_8 / \sigma_{4\mathrm{bin}}$")
    ax4.errorbar([r[2] for r in rows_cmp], yp + 0.14, xerr=[r[4] / b4["sigma_Om"] for r in rows_cmp],
                 fmt="s", color="#c0392b", capsize=3, label=r"$\Delta\Omega_m / \sigma_{4\mathrm{bin}}$")
    for i, r in enumerate(rows_cmp):
        fom_str = f"FoM={r[5]:.0f}" if np.isfinite(r[5]) else f"σS8={r[3]:.4f}"
        ax4.text(2.15, i, f"{fom_str}\nσΩm={r[4]:.4f}", va="center", ha="left", fontsize=8.0)
    ax4.set_yticks(yp)
    ax4.set_yticklabels([r[0] for r in rows_cmp], fontsize=8.5)
    ax4.set_ylim(len(rows_cmp) - 0.05, -0.60)
    ax4.set_xlim(-2.3, 3.6)
    ax4.set_xlabel(r"Zero-Centered Blinded Shift ($\Delta\theta / \sigma_{4\mathrm{bin}}$)")
    ax4.set_title(f"4-Bin vs 4-Bin+L5_unwise: FoM {b4['fom_S8_Om']:.0f}→{b5['fom_S8_Om']:.0f} ({b5['fom_gain_pct']:+.1f}%)")
    ax4.legend(loc="lower right", frameon=True, fontsize=8.0)
    ax4.grid(axis="x", alpha=0.25)

    fig.suptitle(f"River 2 Wave 4 — High-z frostz+unWISE L5_unwise & Blinded 3x2pt Closure ({cl['blind_id']})", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0.01, 1, 0.96])
    out = FIG_DIR / "r2_w4_highz_unwise_l5_and_closure.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p1 = make_fig1_l3_rescue()
    print(f"Saved {p1}")
    p2 = make_fig2_l5_unwise_and_closure()
    print(f"Saved {p2}")


if __name__ == "__main__":
    main()
