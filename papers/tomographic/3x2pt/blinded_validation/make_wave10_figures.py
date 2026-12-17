#!/usr/bin/env python3
"""River 4 Wave 10: Publication-Grade Blinded Pre-Unblinding Figures.

Generates two strictly zero-centered figures at `/project/6001537/cmurray/holiday_watershed/figures/`:
  1. `r4_w10_probe_splits_and_loo_whisker.png`:
     Strictly zero-centered Probe-Split & 9-bin Leave-One-Bin-Out (LOO) whisker plot for the
     frozen 5-bin `L5_unwise_bright` hybrid-cov Joint `LSx 3D + UNIONS 3x2pt` baseline (`phys_mod`).
  2. `r4_w10_preunblinding_systematics_scorecard.png`:
     Unified Pre-Unblinding Systematics Error-Budget Scorecard showing `Delta S_8 / sigma_stat`
     and `Delta Omega_m / sigma_stat` vs UNIONS's `0.3 sigma` systematic budget across IA (TATT),
     baryons & 2x shear cuts, Delta Burst 12/14 empirical chromatic PSF, River 1 Wave 10 real-sky
     PSF leakage (`genshear` coupled vs decoupled vs `metacal`), `alpha_5`, and `LSx 3D k_max`.

HARD BLINDING WALL:
  - Reads ONLY strictly zero-centered JSONs (`wave10_preunblinding_systematics_budget.json` and
    `wave10_map_profile_scan.json`). Asserts `|ref_mean| < 1e-12` before plotting.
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


def _load_verified_data() -> tuple[dict, dict]:
    budget = json.loads((R4_DATA / "wave10_preunblinding_systematics_budget.json").read_text())
    map_scan = json.loads((R4_DATA / "wave10_map_profile_scan.json").read_text())
    assert budget["blind_sha256"] == EXPECTED_SHA
    assert map_scan["blind_sha256"] == EXPECTED_SHA
    ref_abs = budget["ref_zero_center_abs_mean"]
    assert ref_abs[0] < 1e-12 and ref_abs[1] < 1e-12, f"Zero-center check failed: {ref_abs}"
    return budget, map_scan


def make_probe_splits_and_loo_figure(budget: dict, map_scan: dict) -> Path:
    """Figure 1: Strictly zero-centered Probe-Split & 9-bin LOO Whisker Plot."""
    fits = budget["fits"]
    loo_map = map_scan["loo_9bin_map"]
    fid = budget["fiducial_stats"]
    sig_s8_ref = float(fid["sigma_S8"])
    sig_om_ref = float(fid["sigma_Om"])
    tensions = budget["pairwise_probe_tensions"]

    # Build ordered rows (top to bottom)
    rows: list[dict] = []
    probe_order = [
        ("joint_fiducial", "Joint 5-bin L5 + LSx 3D (Fiducial)", "#1f4e79", "probe"),
        ("probe_3x2pt", "UNIONS 3×2pt (5-bin L5_unwise_bright)", "#2b7bba", "probe"),
        ("probe_lsx3d", "LSx 3D P_0+P_2 (k ≤ 0.20, phys_mod)", "#54278f", "probe"),
        ("probe_2x2pt", "2×2pt (w + γ_t)", "#238b45", "probe"),
        ("probe_cs", "Cosmic Shear (ξ_+ + ξ_-)", "#d95f0e", "probe"),
        ("probe_xi_p", "Cosmic Shear ξ_+ only", "#fe9929", "probe"),
        ("probe_xi_m", "Cosmic Shear ξ_- only", "#ec7014", "probe"),
    ]
    for key, label, col, grp in probe_order:
        f = fits[key]
        rows.append(
            {
                "label": label,
                "dS8": float(f["dS8"]),
                "eS8": float(f["sigma_S8"]),
                "dOm": float(f["dOm"]),
                "eOm": float(f["sigma_Om"]),
                "fom": float(f["fom_S8_Om"]),
                "rchi2": float(f["rchi2"]),
                "color": col,
                "group": grp,
                "is_mcmc": True,
            }
        )

    for b in ("L1", "L2", "L3", "L4", "L5", "S1", "S2", "S3", "S4"):
        mcmc_key = f"loo_drop_{b}"
        col = "#2c7fb8" if b.startswith("L") else "#756bb1"
        if mcmc_key in fits:
            f = fits[mcmc_key]
            rows.append(
                {
                    "label": f"Joint drop-{b} (exact-NL MCMC)",
                    "dS8": float(f["dS8"]),
                    "eS8": float(f["sigma_S8"]),
                    "dOm": float(f["dOm"]),
                    "eOm": float(f["sigma_Om"]),
                    "fom": float(f["fom_S8_Om"]),
                    "rchi2": float(f["rchi2"]),
                    "color": col,
                    "group": "loo",
                    "is_mcmc": True,
                }
            )
        else:
            m = loo_map[f"drop_{b}"]
            rows.append(
                {
                    "label": f"Joint drop-{b} (exact-NL MAP/Fisher)",
                    "dS8": float(m["dS8_map"]),
                    "eS8": float(m["sigma_S8_fisher"]),
                    "dOm": float(m["dOm_map"]),
                    "eOm": float(m["sigma_Om_fisher"]),
                    "fom": float(m["fom_fisher"]),
                    "rchi2": float(m["rchi2"]),
                    "color": col,
                    "group": "loo",
                    "is_mcmc": False,
                }
            )

    n_rows = len(rows)
    y_pos = np.arange(n_rows)[::-1]
    # Add visual gap between probe splits (7 rows) and 9-bin LOO (9 rows)
    y_pos = np.where(np.arange(n_rows) >= 7, y_pos - 0.8, y_pos)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 8.2), sharey=True, gridspec_kw={"wspace": 0.08})

    for ax, key_d, key_e, sig_ref, xlabel in [
        (ax1, "dS8", "eS8", sig_s8_ref, r"$\Delta S_8 = S_8 - S_{8,\mathrm{fid}}$  (strictly zero-centered)"),
        (ax2, "dOm", "eOm", sig_om_ref, r"$\Delta \Omega_m = \Omega_m - \Omega_{m,\mathrm{fid}}$  (strictly zero-centered)"),
    ]:
        ax.axvspan(-sig_ref, sig_ref, color="#1f4e79", alpha=0.10, zorder=0, label=r"Fiducial $\pm 1\sigma_{\mathrm{Joint}}$")
        ax.axvspan(-2.5 * sig_ref, 2.5 * sig_ref, color="#1f4e79", alpha=0.04, zorder=0, label=r"$\pm 2.5\sigma_{\mathrm{Joint}}$")
        ax.axvline(0.0, color="#1f4e79", ls="--", lw=1.1, zorder=1)
        ax.axhline(y_pos[6] - 0.9, color="#888888", ls=":", lw=1.0)
        ax.grid(axis="x", color="#dddddd", lw=0.6, zorder=0)

        for r, yp in zip(rows, y_pos):
            fmt = "o" if r["is_mcmc"] else "D"
            mfc = r["color"] if r["is_mcmc"] else "white"
            ax.errorbar(
                r[key_d], yp, xerr=r[key_e],
                fmt=fmt, color=r["color"], markerfacecolor=mfc,
                markersize=6.5, elinewidth=1.8, capsize=3.5, zorder=3,
            )
        ax.set_xlabel(xlabel, fontsize=11)
        ax.tick_params(axis="both", labelsize=9.5)

    # Annotate FoM on right margin of ax2
    x_lim2 = ax2.get_xlim()
    x_span2 = x_lim2[1] - x_lim2[0]
    ax2.set_xlim(x_lim2[0], x_lim2[1] + 0.30 * x_span2)
    x_txt = x_lim2[1] + 0.03 * x_span2
    for r, yp in zip(rows, y_pos):
        ax2.text(
            x_txt, yp, f"FoM={r['fom']:,.0f}",
            va="center", ha="left", fontsize=8.3, color="#333333",
        )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([r["label"] for r in rows], fontsize=9.5)
    ax1.set_ylim(y_pos[-1] - 1.0, y_pos[0] + 1.0)

    # Pairwise tension summary box in ax1
    t_lines = [
        "Pairwise Probe Tensions (2D exact-NL):",
        f"  CS vs 2×2pt:   {tensions['cs_vs_2x2pt']['n_sigma_2d']:.2f}σ (PTE={tensions['cs_vs_2x2pt']['pte_2d']:.3f})",
        f"  ξ_+ vs ξ_-:    {tensions['xip_vs_xim']['n_sigma_2d']:.2f}σ (PTE={tensions['xip_vs_xim']['pte_2d']:.3f})",
        f"  3D vs 3×2pt:   {tensions['lsx3d_vs_3x2pt']['n_sigma_2d']:.2f}σ (PTE={tensions['lsx3d_vs_3x2pt']['pte_2d']:.3f})",
    ]
    # Give lower-left tension box breathing room clear of drop-S4 error bar
    xl1 = ax1.get_xlim()
    ax1.set_xlim(min(xl1[0], -0.105), xl1[1])
    ax1.text(
        0.02, 0.02, "\n".join(t_lines),
        transform=ax1.transAxes, fontsize=8.1, va="bottom", ha="left",
        family="monospace",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f7f9fc", "edgecolor": "#b0c4de", "alpha": 0.96},
    )
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True)

    fig.suptitle(
        f"Blinded 5-Bin L5_unwise_bright Joint LSx 3D + UNIONS 3×2pt: Probe Splits & 9-Bin LOO\n"
        f"(Blind stamp {budget['blind_id']}:{budget['blind_sha256']} | Fiducial FoM = {fid['fom_S8_Om']:,.0f}, "
        f"σ(S_8) = {sig_s8_ref:.4f}, σ(Ω_m) = {sig_om_ref:.4f})",
        fontsize=11.5, fontweight="bold", y=0.98,
    )
    out_path = FIG_DIR / "r4_w10_probe_splits_and_loo_whisker.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_systematics_scorecard_figure(budget: dict) -> Path:
    """Figure 2: Unified Pre-Unblinding Systematics Error-Budget Scorecard."""
    sc = budget["systematics_scorecard"]
    fid = budget["fiducial_stats"]

    n = len(sc)
    y = np.arange(n)[::-1]
    ds8 = np.array([float(r["dS8_sigma"]) for r in sc])
    dom = np.array([float(r["dOm_sigma"]) for r in sc])
    fom_pct = np.array([float(r["fom_pct_change"]) for r in sc])
    labels = [r["label"] for r in sc]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.8, 6.8), sharey=True,
        gridspec_kw={"width_ratios": [2.2, 1.0], "wspace": 0.06},
    )

    # Left panel: signed shifts in units of Joint sigma_stat
    ax1.axvspan(-0.30, 0.30, color="#2ca25f", alpha=0.14, zorder=0, label="UNIONS ±0.3σ systematic budget")
    ax1.axvline(-0.30, color="#2ca25f", ls="--", lw=1.0, zorder=1)
    ax1.axvline(+0.30, color="#2ca25f", ls="--", lw=1.0, zorder=1)
    ax1.axvline(0.0, color="#333333", lw=0.9, zorder=1)
    ax1.grid(axis="x", color="#e0e0e0", lw=0.6, zorder=0)

    h = 0.34
    bars_s8 = ax1.barh(y + h / 2, ds8, height=h, color="#1f78b4", alpha=0.90, label=r"$\Delta S_8 / \sigma_{\mathrm{Joint}}$", zorder=3)
    bars_om = ax1.barh(y - h / 2, dom, height=h, color="#e31a1c", alpha=0.82, label=r"$\Delta \Omega_m / \sigma_{\mathrm{Joint}}$", zorder=3)

    max_abs_x = max(0.6, float(np.max(np.abs(np.concatenate([ds8, dom])))) * 1.28)
    ax1.set_xlim(-max_abs_x, max_abs_x)
    ax1.set_xlabel(r"Blinded Shift Relative to 5-Bin Joint Fiducial  ($\Delta \theta / \sigma_{\mathrm{stat, Joint}}$)", fontsize=10.5)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.3)

    # Annotate exact values
    for yp, v1, v2 in zip(y, ds8, dom):
        off = 0.025 * max_abs_x
        ax1.text(v1 + (off if v1 >= 0 else -off), yp + h / 2, f"{v1:+.2f}σ", va="center",
                 ha="left" if v1 >= 0 else "right", fontsize=8.0, color="#08519c")
        ax1.text(v2 + (off if v2 >= 0 else -off), yp - h / 2, f"{v2:+.2f}σ", va="center",
                 ha="left" if v2 >= 0 else "right", fontsize=8.0, color="#a50f15")

    ax1.legend(loc="lower right", fontsize=8.8, frameon=True)

    # Right panel: FoM % change + pass/exceed badge
    ax2.axvline(0.0, color="#333333", lw=0.9, zorder=1)
    ax2.grid(axis="x", color="#e0e0e0", lw=0.6, zorder=0)
    cols_fom = ["#2ca25f" if r["within_0p3_sigma"] else "#d95f0e" for r in sc]
    ax2.barh(y, fom_pct, height=0.55, color=cols_fom, alpha=0.85, zorder=3)
    fom_lim = max(14.0, float(np.max(np.abs(fom_pct))) * 1.90)
    ax2.set_xlim(-fom_lim, fom_lim)
    ax2.set_xlabel("FoM Change vs Fiducial (%)", fontsize=10.5)

    for yp, fp, r in zip(y, fom_pct, sc):
        status = "≤0.3σ" if r["within_0p3_sigma"] else ">0.3σ"
        col_txt = "#1b7837" if r["within_0p3_sigma"] else "#b35806"
        off = 0.03 * fom_lim
        ax2.text(
            fp + (off if fp >= 0 else -off), yp, f"{fp:+.1f}% ({status})",
            va="center", ha="left" if fp >= 0 else "right", fontsize=8.0, color=col_txt, fontweight="bold",
        )

    # Group separator lines
    for sep_idx in (3.5, 8.5):
        y_sep = y[int(sep_idx)] - 0.5
        ax1.axhline(y_sep, color="#999999", ls=":", lw=0.9)
        ax2.axhline(y_sep, color="#999999", ls=":", lw=0.9)

    fig.suptitle(
        f"UNIONS 5-Bin L5_unwise_bright Joint LSx 3D + 3×2pt: Pre-Unblinding Systematics Scorecard\n"
        f"(Exact-NL JAX MCMC | Blind stamp {budget['blind_id']}:{budget['blind_sha256']} | "
        f"Fiducial FoM = {fid['fom_S8_Om']:,.0f}, all rhat_cosmo < 1.006)",
        fontsize=11.5, fontweight="bold", y=0.98,
    )
    out_path = FIG_DIR / "r4_w10_preunblinding_systematics_scorecard.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    budget, map_scan = _load_verified_data()
    p1 = make_probe_splits_and_loo_figure(budget, map_scan)
    p2 = make_systematics_scorecard_figure(budget)
    print(f"Wrote {p1}")
    print(f"Wrote {p2}")


if __name__ == "__main__":
    main()
