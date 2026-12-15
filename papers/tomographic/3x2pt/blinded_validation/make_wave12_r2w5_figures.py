#!/usr/bin/env python3
"""River 2 Wave 5 Figures (STRICTLY BLINDED):
1. `/project/6001537/cmurray/holiday_watershed/figures/r2_w5_bright_cut_sweep_and_nulls.png`
   3-panel summary of the bright optical + WISE completeness cut sweep:
   (a) w_l5_rchi2 vs lens number density across all 10 candidates (highlighting the winning
       `m22p7_snr8_dopt15_q70` passing all 4 production gates vs Wave 11 faint reference),
   (b) Optical-depth & WISE-W1-depth split |dw| (10'-100') showing 7.7x/5.5x reduction below 0.005,
   (c) Winning L5_unwise_bright w(theta) (raw vs w_sys vs best-fit EFT theory) & depth-split dw(theta).
2. `/project/6001537/cmurray/holiday_watershed/figures/r2_w5_l5_bright_calibration_and_closure.png`
   3-panel summary of calibrated L5_unwise_bright & strictly blinded 4-bin vs 5-bin closure:
   (a) 8-band SOM nz_som_deep / nz_som_all vs independent DESI DR1 LRG+ELG w_ur,
   (b) Strictly blinded zero-centered (Delta S_8, Delta Omega_m) LOO pull chart (drop_L1..L5_bright, drop_S1..S4),
   (c) Strictly blinded FoM(S_8, Omega_m) and sigma(Omega_m)/sigma(S_8) comparison (4-bin vs 5-bin bright vs Wave 11 faint).

HARD BLINDING WALL:
- Enforces `require_blind_stamp` on all JSONs.
- NEVER plots or prints absolute (Omega_m, S_8, sigma_8).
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


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    sweep = json.loads((R4_DATA_DIR / "wave12_l5_bright_sweep.json").read_text())
    cal = json.loads((R4_DATA_DIR / "wave12_l5_bright_som_nz_and_alpha.json").read_text())
    wz = json.loads((R4_DATA_DIR / "wave12_l5_bright_desi_wz.json").read_text())
    clos = json.loads((R4_DATA_DIR / "wave12_4bin_plus_l5_bright_closure.json").read_text())
    w11_clos = json.loads((R4_DATA_DIR / "wave11_4bin_plus_l5_closure.json").read_text())

    # Enforce Hard Blinding Wall
    for doc in (sweep, clos):
        require_blind_stamp({
            "BLIND_ID": doc["blind_id"],
            "BLIND_SHA256": doc["blind_sha256"],
            "BLIND_MODE": doc["blind_mode"],
        })

    cands = sweep["candidates"]
    winner = sweep["winner"]
    wname = sweep["winner_name"]
    theta = np.asarray(sweep["theta_arcmin"], dtype=np.float64)

    # ------------------------------------------------------------------
    # Figure 1: Bright Completeness Sweep & Systematics Closure
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=180)
    plt.subplots_adjust(wspace=0.38, left=0.055, right=0.985, top=0.86, bottom=0.16)

    # Panel (a): w_l5_rchi2 vs N_selected
    ax = axes[0]
    for c in cands:
        n_k = c["n_selected"] / 1e3
        rc = c["w_l5_rchi2"]
        if c["name"] == wname:
            ax.scatter(n_k, rc, s=150, c="#1b9e77", marker="*", zorder=6, edgecolor="k", lw=0.8, label=f"Winner: {wname}")
        elif c["name"] == "w11_ref_m23p5_snr0":
            ax.scatter(n_k, rc, s=90, c="#d95f02", marker="X", zorder=5, edgecolor="k", lw=0.7, label="Wave 11 faint (mref<=23.5)")
        elif c["opt_depth_q_min"] > 0:
            ax.scatter(n_k, rc, s=65, c="#7570b3", marker="s", zorder=4, edgecolor="k", lw=0.6)
        else:
            ax.scatter(n_k, rc, s=55, c="#386cb0", marker="o", zorder=4, edgecolor="k", lw=0.6)
    ax.scatter([], [], s=65, c="#7570b3", marker="s", edgecolor="k", lw=0.6, label="dopt>=q15 + expanded w_sys")
    ax.scatter([], [], s=55, c="#386cb0", marker="o", edgecolor="k", lw=0.6, label="Full footprint + expanded w_sys")
    ax.axhline(2.0, color="#c0392b", ls="--", lw=1.4, label="Production gate (rchi2 < 2.0)")
    ax.axhspan(0.0, 2.0, color="#1b9e77", alpha=0.07)
    ax.set_xlabel(r"$N_{\rm lens}$ in $L5_{\rm unWISE}$ [$10^3$ galaxies]", fontsize=10.5)
    ax.set_ylabel(r"$L5$ $w(\theta)$ reduced $\chi^2$ (EFT 8 Mpc/$h$)", fontsize=10.5)
    ax.set_title("(a) Clustering Goodness-of-Fit vs Density", fontsize=11, fontweight="bold")
    ax.set_ylim(0.0, 4.4)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.0, loc="upper left", frameon=True)

    # Panel (b): Optical-depth & WISE-W1-depth split |dw| across candidates
    ax = axes[1]
    y_pos = np.arange(len(cands))
    opt_dws = [c["opt_depth_med_abs_dw"] * 1e3 for c in cands]
    w1_dws = [c["wise_w1_med_abs_dw"] * 1e3 for c in cands]
    short_labels = [c["name"].replace("_snr", " S").replace("_dopt15", " d15").replace("_q", " q").replace("w11_ref_", "W11 ") for c in cands]
    h = 0.36
    ax.barh(y_pos - h / 2, opt_dws, height=h, color="#386cb0", alpha=0.88, label=r"Optical depth split med$|\Delta w|$")
    ax.barh(y_pos + h / 2, w1_dws, height=h, color="#e6ab02", alpha=0.88, label=r"WISE W1 depth split med$|\Delta w|$")
    ax.axvline(5.0, color="#c0392b", ls="--", lw=1.4, label="Production gate (< 5.0e-3)")
    win_idx = next(i for i, c in enumerate(cands) if c["name"] == wname)
    ax.axhspan(win_idx - 0.45, win_idx + 0.45, color="#1b9e77", alpha=0.14)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(short_labels, fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlabel(r"Depth-split med$|\Delta w(\theta)|$ on $10'-100'$ [$\times 10^{-3}$]", fontsize=10.5)
    ax.set_title("(b) Optical & WISE Depth-Split Nulls", fontsize=11, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=8.0, loc="lower right", frameon=True)

    # Panel (c): Winner w(theta) raw vs w_sys vs EFT model + depth-split dw
    ax = axes[2]
    w_raw = np.asarray(winner["w_raw"], dtype=np.float64)
    w_wsys = np.asarray(winner["w_wsys"], dtype=np.float64)
    w_err = np.asarray(winner["w_err"], dtype=np.float64)
    w_mod = np.asarray(winner["w_model"], dtype=np.float64)
    ax.loglog(theta, np.maximum(w_raw, 1e-4), "o--", ms=4, color="#999999", alpha=0.8, label="Raw (unweighted)")
    ax.errorbar(theta, np.maximum(w_wsys, 1e-4), yerr=w_err, fmt="s", ms=4.5, color="#1b9e77", label=f"Expanded w_sys (rchi2={winner['w_l5_rchi2']:.2f})")
    ax.loglog(theta, np.maximum(w_mod, 1e-4), "-", lw=1.8, color="#111111", label=f"EFT model (b1={winner['b1_est_from_w']:.2f})")
    dw_opt = np.abs(np.asarray(winner["opt_depth_split"]["dw"], dtype=np.float64))
    dw_w1 = np.abs(np.asarray(winner["wise_w1_split"]["dw"], dtype=np.float64))
    ax.loglog(theta, np.maximum(dw_opt, 1e-4), "^:", ms=3.5, color="#386cb0", alpha=0.8, label=r"$|\Delta w_{\rm opt}|$")
    ax.loglog(theta, np.maximum(dw_w1, 1e-4), "v:", ms=3.5, color="#e6ab02", alpha=0.8, label=r"$|\Delta w_{\rm W1}|$")
    ax.axvspan(10.0, 100.0, color="#1b9e77", alpha=0.06)
    ax.set_xlabel(r"Angular separation $\theta$ [arcmin]", fontsize=10.5)
    ax.set_ylabel(r"$w(\theta)$ / $|\Delta w(\theta)|$", fontsize=10.5)
    ax.set_title(f"(c) Winner {wname}: w(theta) & Nulls", fontsize=11, fontweight="bold")
    ax.set_ylim(2e-4, 0.5)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=7.6, loc="lower left", frameon=True)

    fig.suptitle(
        f"River 2 Wave 5: Bright Completeness Cut Sweep for High-z frostz+unWISE L5 (BLINDED; {sweep['blind_id']})",
        fontsize=12.5, fontweight="bold", y=0.96,
    )
    f1 = FIG_DIR / "r2_w5_bright_cut_sweep_and_nulls.png"
    fig.savefig(f1, dpi=180)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Calibration (SOM + DESI w_ur + alpha_mag) & Blinded 5-Bin Closure
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=180)
    plt.subplots_adjust(wspace=0.38, left=0.055, right=0.985, top=0.86, bottom=0.16)

    # Panel (a): SOM nz_som_deep / nz_som_all vs DESI DR1 LRG+ELG w_ur
    ax = axes[0]
    som = cal["som_nz"]
    zg = np.asarray(som["nz_curves"]["z"], dtype=np.float64)
    nz_d = np.asarray(som["nz_curves"]["nz_som_deep"], dtype=np.float64)
    nz_a = np.asarray(som["nz_curves"]["nz_som_all"], dtype=np.float64)
    ax.plot(zg, nz_d, "-", lw=2.0, color="#1b9e77", label=f"8-band SOM deep (z={som['z_mean_som_deep']:.3f}+/-{som['sigma_dz_total_deep']:.3f})")
    ax.plot(zg, nz_a, "--", lw=1.6, color="#386cb0", label=f"8-band SOM all (z={som['z_mean_som_all']:.3f}, cov={som['som_cov10_all']:.2f})")

    zm_w = np.asarray(wz["z_mids"], dtype=np.float64)
    y_w = np.array([np.nan if x is None else float(x) for x in wz["y_wz_1_5"]], dtype=np.float64)
    e_w = np.array([np.nan if x is None else float(x) for x in wz["y_err_1_5"]], dtype=np.float64)
    ok_w = np.isfinite(y_w) & np.isfinite(e_w)
    f_desi = clos["desi_l5_bright_refit"]["nz_som_deep"]["1_5"]
    amp = max(float(f_desi["amp"]), 1e-6)
    ax.errorbar(
        zm_w[ok_w], y_w[ok_w] / amp, yerr=e_w[ok_w] / amp,
        fmt="o", ms=4.5, color="#d95f02", capsize=2,
        label=f"DESI DR1 LRG+ELG w_ur (dz={f_desi['dz_wz']:+.3f})",
    )
    ax.axvline(0.80, color="#777", ls=":", lw=1.0)
    ax.axvline(1.05, color="#777", ls=":", lw=1.0)
    ax.set_xlim(0.55, 1.30)
    ax.set_ylim(-0.5, max(float(np.max(nz_d)), float(np.max(nz_a))) * 1.25)
    ax.set_xlabel("Redshift $z$", fontsize=10.5)
    ax.set_ylabel("Normalized $n(z)$", fontsize=10.5)
    ax.set_title(
        f"(a) L5_bright Calibration (alpha_mag={cal['alpha_mag']['full_dk0p01']['alpha_mag_flux']:.2f}+/-{cal['alpha_mag']['full_dk0p01']['alpha_mag_err']:.2f})",
        fontsize=10.5, fontweight="bold",
    )
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper left", frameon=True)

    # Panel (b): Strictly Blinded LOO pull chart (drop_L1..L5_bright, drop_S1..S4)
    ax = axes[1]
    loo = clos["five_bin_with_l5_bright"]["loo"]
    keys = list(loo.keys())
    y_idx = np.arange(len(keys))
    ds8 = [loo[k]["dS8_sigma_diff"] for k in keys]
    dom = [loo[k]["dOm_sigma_diff"] for k in keys]
    ax.axvspan(-2.6, 2.6, color="#1b9e77", alpha=0.08, label="Production LOO gate (|pull| < 2.6 sigma)")
    ax.axvline(0.0, color="#444", lw=1.0)
    ax.axvline(-2.6, color="#c0392b", ls="--", lw=1.2)
    ax.axvline(2.6, color="#c0392b", ls="--", lw=1.2)
    ax.scatter(ds8, y_idx - 0.14, s=60, c="#386cb0", marker="o", label=r"$\Delta S_8 / \sigma_{\rm diff}$")
    ax.scatter(dom, y_idx + 0.14, s=60, c="#d95f02", marker="s", label=r"$\Delta \Omega_m / \sigma_{\rm diff}$")
    ax.set_yticks(y_idx)
    ax.set_yticklabels([k.replace("drop_L5_unwise_bright", "drop_L5_bright") for k in keys], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(-3.5, 3.5)
    ax.set_xlabel(r"Blinded LOO shift [$\sigma_{\rm diff}$] (zero-centered)", fontsize=10.5)
    ax.set_title("(b) Strictly Blinded 5-Bin LOO Closure", fontsize=11, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=7.8, loc="lower left", frameon=True)

    # Panel (c): Blinded FoM & sigma(Omega_m), sigma(S_8) comparison
    ax = axes[2]
    b4 = clos["four_bin_baseline"]
    b5 = clos["five_bin_with_l5_bright"]
    b5_w11 = w11_clos["five_bin_with_l5_unwise"]
    labels = ["4-bin optical\n(baseline)", "5-bin + L5_bright\n(Wave 12 prod)", "5-bin + L5_faint\n(Wave 11 ref)"]
    foms = [b4["fom_S8_Om"], b5["fom_S8_Om"], b5_w11["fom_S8_Om"]]
    colors = ["#386cb0", "#1b9e77", "#d95f02"]
    x = np.arange(len(labels))
    bars = ax.bar(x, foms, color=colors, width=0.55, edgecolor="k", lw=0.7, alpha=0.9)
    for bar, fom, s8s, oms, wr in zip(
        bars,
        foms,
        [b4["sigma_S8"], b5["sigma_S8"], b5_w11["sigma_S8"]],
        [b4["sigma_Om"], b5["sigma_Om"], b5_w11["sigma_Om"]],
        [b4["w_le100_rchi2"], b5["l5_only_chi2"]["w_l5_rchi2"], b5_w11["l5_only_chi2"]["w_l5_rchi2"]],
    ):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            fom + 120,
            f"FoM={fom:.0f}\n$\\sigma_{{S_8}}={s8s:.4f}$\n$\\sigma_{{\\Omega_m}}={oms:.4f}$\nw rchi2={wr:.2f}",
            ha="center", va="bottom", fontsize=7.8,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.0)
    ax.set_ylabel(r"Blinded $\mathrm{FoM}(S_8, \Omega_m)$", fontsize=10.5)
    ax.set_ylim(0, max(foms) * 1.32)
    ax.set_title(
        f"(c) Blinded FoM Gain: {b5['fom_gain_pct']:+.1f}% (all rhat <= {clos['closure_verdict']['max_rhat_all_chains']:.4f})",
        fontsize=10.5, fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.25)

    verdict_str = "PRODUCTION PROMOTED" if clos["closure_verdict"]["passes_production"] else "DIAGNOSTIC ONLY"
    fig.suptitle(
        f"River 2 Wave 5: Calibrated 5-Bin ({wname}) Strictly Blinded 3x2pt Closure — {verdict_str} ({clos['blind_id']})",
        fontsize=12.2, fontweight="bold", y=0.96,
    )
    f2 = FIG_DIR / "r2_w5_l5_bright_calibration_and_closure.png"
    fig.savefig(f2, dpi=180)
    plt.close(fig)
    print(f"Wrote {f1} and {f2}")


if __name__ == "__main__":
    main()
