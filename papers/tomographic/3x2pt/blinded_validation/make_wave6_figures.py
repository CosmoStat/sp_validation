#!/usr/bin/env python3
"""River 4 Wave 6 Publication-Grade Strictly-Blinded Figures:
1. r4_w6_brightstar_remeasure.png:
   - Panel A: Before vs After Delta Burst 5b Gaia DR3 bright-star spike & 6.5' ghost-ring mask
              chi2/dof across w(theta<=100'), w(theta>100'), gamma_t, and full 3x2pt.
   - Panel B: Strictly zero-centered blinded (Delta Omega_m, Delta S_8) shifts after minus
              before masking overlaid on the zero-centered 1-sigma / 2-sigma posterior ellipse.
2. r4_w6_internal_consistency_matrix.png:
   - DES Y3/Y6-grade strictly blinded pre-unblinding internal-consistency scorecard
     (Delta S_8 / sigma_diff and Delta Omega_m / sigma_diff, chi2/dof, rhat_max < 1.01)
     for both standalone frostz 5-band and regularized 14-tracer LSx + frostz.

HARD BLINDING WALL:
- Reads only strictly blinded JSON summaries and zero-centered chains (|mean| < 1e-12).
- Never plots or prints unshifted real-data cosmology means.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np

R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
DATA_DIR = R4_DIR / "data"
CHAIN_DIR = R4_DIR / "chains"
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _draw_cov_ellipse(ax, dOm: np.ndarray, dS8: np.ndarray, nsig: float, **kw) -> None:
    assert abs(float(np.mean(dOm))) < 1e-11 and abs(float(np.mean(dS8))) < 1e-11
    cov = np.cov(dOm, dS8)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    scale = np.sqrt(2.30) if nsig == 1 else np.sqrt(6.17)
    w, h = 2.0 * scale * np.sqrt(np.maximum(vals, 1e-12))
    ax.add_patch(Ellipse((0.0, 0.0), width=w, height=h, angle=theta, **kw))


def make_fig1_brightstar(bs: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=180)
    fig.subplots_adjust(wspace=0.28, top=0.84, bottom=0.14, left=0.07, right=0.97)

    fid = bs["regimes"]["fiducial_eft86_th100"]
    w4r = bs["regimes"]["wave4_eft44_th250"]
    ret = bs["mask_retention"]

    # Panel A: Grouped bar chart of chi2/dof for w<=100', w>100', gamma_t, and 3x2pt (fiducial EFT 8/6)
    cats = ["w(θ ≤ 100')", "w(θ > 100')", "γ_t(θ)", "Full 3×2pt\n(EFT 8/6, θ≤100')"]
    keys = ["unmasked_w4", "b5b_spikes", "b5b_recommended"]
    labels = [
        "Unmasked W4 5b_mlp",
        f"Burst 5b Spikes G<11 (−{ret['tier2_spikes_only']['area_lost_pct']:.1f}% area)",
        f"Burst 5b Rec: Spikes+6.5' Ghost (−{ret['tier2_recommended']['area_lost_pct']:.1f}% area)",
    ]
    colors = ["#6c757d", "#2a9d8f", "#1d4e89"]

    x = np.arange(len(cats))
    bw = 0.25
    for i, (k, lab, col) in enumerate(zip(keys, labels, colors)):
        r = fid[k]
        vals = [
            r["w_only_le100"]["rchi2"],
            r["probe_chi2_at_map"]["w_gt100"]["rchi2"],
            r["probe_chi2_at_map"]["gt_all"]["rchi2"],
            r["rchi2_3x2"],
        ]
        bars = ax1.bar(x + (i - 1) * bw, vals, width=bw, color=col, alpha=0.90, edgecolor="white", linewidth=0.8, label=lab)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2.0, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col)

    ax1.axhline(1.0, color="#222222", ls="--", lw=1.0, alpha=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=9.5)
    ax1.set_ylabel(r"Reduced $\chi^2 / \nu$", fontsize=10.5)
    ax1.set_ylim(0.0, max(3.6, max(fid[k]["probe_chi2_at_map"]["w_gt100"]["rchi2"] for k in keys) * 1.25))
    ax1.set_title("A. Goodness-of-Fit Before vs After Burst 5b Masking", fontsize=11, fontweight="bold", pad=8)
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)
    ax1.grid(axis="y", alpha=0.25)

    # Stability callout box in Panel A (top-right, clear of bars)
    r_u, r_r = fid["unmasked_w4"], fid["b5b_recommended"]
    box_txt = (
        f"drop_L2: {r_u['drops']['drop_L2']['dS8_sigma_diff']:+.2f}σ → {r_r['drops']['drop_L2']['dS8_sigma_diff']:+.2f}σ\n"
        f"drop_L5: {r_u['drops']['drop_L5']['dS8_sigma_diff']:+.2f}σ → {r_r['drops']['drop_L5']['dS8_sigma_diff']:+.2f}σ\n"
        f"3×2pt p: {r_u['pte_3x2']:.3f} → {r_r['pte_3x2']:.3f}"
    )
    ax1.text(
        0.98, 0.97, box_txt, transform=ax1.transAxes, ha="right", va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#adb5bd", lw=0.9),
    )

    # Panel B: Zero-centered blinded (Delta Omega_m, Delta S_8) shift after minus before masking
    ch = np.load(CHAIN_DIR / "blinded_frostz_w6_b5b_rec_zerocentered.npz")
    dOm_ch = np.asarray(ch["dOm"], dtype=np.float64)
    dS8_ch = np.asarray(ch["dS8"], dtype=np.float64)
    _draw_cov_ellipse(ax2, dOm_ch, dS8_ch, 2, facecolor="#dce8f5", edgecolor="#1d4e89", lw=1.0, ls="--", alpha=0.55, label="Blinded frostz 68% / 95% (zero-centered)")
    _draw_cov_ellipse(ax2, dOm_ch, dS8_ch, 1, facecolor="#9bc1e6", edgecolor="#1d4e89", lw=1.3, alpha=0.65)

    ax2.axhline(0.0, color="#666666", ls=":", lw=0.9)
    ax2.axvline(0.0, color="#666666", ls=":", lw=0.9)
    ax2.scatter([0.0], [0.0], marker="+", s=90, color="#222222", lw=1.6, zorder=5, label="Unmasked W4 baseline (0, 0)")

    pts = [
        (fid["b5b_spikes"], "EFT 8/6 (θ≤100'): Spikes G<11", "#2a9d8f", "o"),
        (fid["b5b_recommended"], "EFT 8/6 (θ≤100'): Spikes + 6.5' Ghost", "#1d4e89", "s"),
        (w4r["b5b_spikes"], "EFT 4/4 (θ≤250'): Spikes G<11", "#e76f51", "^"),
        (w4r["b5b_recommended"], "EFT 4/4 (θ≤250'): Spikes + 6.5' Ghost", "#9b2226", "D"),
    ]
    for r, lab, col, mk in pts:
        ax2.scatter(
            [r["dOm_vs_unmasked"]], [r["dS8_vs_unmasked"]],
            s=85, color=col, marker=mk, edgecolor="white", linewidth=0.9, zorder=6,
            label=f"{lab} ({r['dOm_vs_unmasked_sigma']:+.2f}σ, {r['dS8_vs_unmasked_sigma']:+.2f}σ)",
        )

    s_om = float(ch["sigma_Om"])
    s_s8 = float(ch["sigma_S8"])
    ax2.set_xlim(-2.6 * s_om, 2.6 * s_om)
    ax2.set_ylim(-2.6 * s_s8, 2.6 * s_s8)
    ax2.set_xlabel(r"Blinded $\Delta\Omega_m = \Omega_m^{\mathrm{masked}} - \Omega_m^{\mathrm{unmasked}}$", fontsize=10.5)
    ax2.set_ylabel(r"Blinded $\Delta S_8 = S_8^{\mathrm{masked}} - S_8^{\mathrm{unmasked}}$", fontsize=10.5)
    ax2.set_title("B. Blinded Cosmology Shift (Masked − Unmasked)", fontsize=11, fontweight="bold", pad=8)
    ax2.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)
    ax2.grid(alpha=0.25)

    fig.suptitle(
        f"UNIONS v2.0.0 frostz 3×2pt · Delta Burst 5b Bright-Star Spike & 6.5' Ghost Mask Re-Measurement  "
        f"[STRICTLY BLIND: {bs['blind_id']}]",
        fontsize=11.5, fontweight="bold", y=0.96,
    )
    out_path = FIG_DIR / "r4_w6_brightstar_remeasure.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def make_fig2_ic_matrix(ic: dict) -> Path:
    rows: list[tuple[str, str, float, float, float, float, str]] = []
    # (group, label, dS8_sig, dOm_sig, rchi2, rhat, color)
    fr = ic["frostz_5band"]
    jt = ic["joint_14tracer"]

    # Standalone frostz LOO
    for k in ("drop_L1", "drop_L2", "drop_L3", "drop_L4", "drop_L5", "drop_S1", "drop_S2", "drop_S3", "drop_S4"):
        r = fr["tomographic_loo"][k]
        rows.append(("frostz LOO", f"frostz · {k}", r["dS8_sigma_diff"], r["dOm_sigma_diff"], r["rchi2"], r["rhat_max"], "#2a9d8f"))

    # Standalone frostz footprint & SP splits
    sp_map = [
        ("north_vs_south", "frostz · North vs South"),
        ("seeing_good_vs_poor", "frostz · Seeing Good vs Poor"),
        ("depth_deep_vs_shallow", "frostz · Depth Deep vs Shallow"),
        ("theta_max_250_vs_100", "frostz · θ_max 250' vs 100'"),
    ]
    for k, lab in sp_map:
        r = fr["footprint_and_sp_splits"][k]
        rchi2 = r["rchi2"] if "rchi2" in r else 0.5 * (r["half_a"]["rchi2"] + r["half_b"]["rchi2"])
        rhat = r["rhat_max"] if "rhat_max" in r else max(r["half_a"]["rhat_max"], r["half_b"]["rhat_max"])
        rows.append(("frostz Splits", lab, r["dS8_sigma_diff"], r["dOm_sigma_diff"], rchi2, rhat, "#e76f51"))

    # Standalone frostz model stress
    for k, lab in [
        ("eft_12_12", "frostz · EFT 12/12 vs 8/6"),
        ("linear_12_12", "frostz · Linear 12/12 vs EFT 8/6"),
        ("tatt_ia", "frostz · TATT vs NLA"),
        ("fixed_alpha_mag", "frostz · Fixed vs Flux α_mag"),
    ]:
        r = fr["model_and_nuisance_stress"][k]
        rows.append(("frostz Model", lab, r["dS8_sigma_diff"], r["dOm_sigma_diff"], r["rchi2"], r["rhat_max"], "#6c757d"))

    # 14-tracer LSx+frostz LOO
    for k in (
        "drop_fr_L1", "drop_fr_L2", "drop_fr_L3", "drop_fr_L4", "drop_fr_L5",
        "drop_lsx_L1", "drop_lsx_L2", "drop_lsx_L3", "drop_lsx_L4", "drop_lsx_L5",
        "drop_S1", "drop_S2", "drop_S3", "drop_S4",
    ):
        r = jt["tomographic_loo"][k]
        rows.append(("14-tr LOO", f"14-tr · {k}", r["dS8_sigma_diff"], r["dOm_sigma_diff"], r["rchi2"], r["rhat_max"], "#1d4e89"))

    # 14-tracer scale & model stress
    for k, lab in [
        ("theta_max_250_vs_100", "14-tr · θ_max 250' vs 100'"),
        ("eft_12_12", "14-tr · EFT 12/12 vs 8/6"),
        ("linear_12_12", "14-tr · Linear 12/12 vs EFT 8/6"),
        ("tatt_ia", "14-tr · TATT vs NLA"),
        ("fixed_alpha_mag", "14-tr · Fixed vs Flux α_mag"),
    ]:
        r = jt["scale_and_model_stress"][k]
        rows.append(("14-tr Stress", lab, r["dS8_sigma_diff"], r["dOm_sigma_diff"], r["rchi2"], r["rhat_max"], "#7b2cbf"))

    n = len(rows)
    y = np.arange(n)[::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 11.8), dpi=180, sharey=True)
    fig.subplots_adjust(left=0.23, right=0.87, top=0.92, bottom=0.06, wspace=0.08)

    xlim = max(3.6, max(max(abs(r[2]), abs(r[3])) for r in rows) + 0.6)
    for ax in (ax1, ax2):
        ax.axvspan(-1.0, 1.0, color="#d8f3dc", alpha=0.55, zorder=0)
        ax.axvspan(-2.0, -1.0, color="#fff3cd", alpha=0.45, zorder=0)
        ax.axvspan(1.0, 2.0, color="#fff3cd", alpha=0.45, zorder=0)
        ax.axvspan(-3.0, -2.0, color="#fde2e4", alpha=0.45, zorder=0)
        ax.axvspan(2.0, 3.0, color="#fde2e4", alpha=0.45, zorder=0)
        ax.axvline(0.0, color="#222222", lw=0.9, zorder=1)
        for v in (-3.0, 3.0):
            ax.axvline(v, color="#c1121f", ls="--", lw=0.9, alpha=0.75, zorder=1)
        ax.set_xlim(-xlim, xlim)
        ax.grid(axis="x", alpha=0.25)

    # Section dividers
    prev_grp = rows[0][0]
    for i, (grp, lab, ds8, dom, rchi2, rhat, col) in enumerate(rows):
        yi = y[i]
        if grp != prev_grp:
            for ax in (ax1, ax2):
                ax.axhline(yi + 0.5, color="#adb5bd", ls="-", lw=0.8, alpha=0.8)
            prev_grp = grp
        ax1.hlines(yi, 0.0, ds8, color=col, lw=2.2, alpha=0.85, zorder=3)
        ax1.scatter([ds8], [yi], color=col, s=38, edgecolor="white", lw=0.6, zorder=4)
        ax2.hlines(yi, 0.0, dom, color=col, lw=2.2, alpha=0.85, zorder=3)
        ax2.scatter([dom], [yi], color=col, s=38, edgecolor="white", lw=0.6, zorder=4)

        # Right-margin diagnostic text (chi2/dof & rhat)
        ax2.text(
            xlim + 0.12, yi, f"χ²/ν={rchi2:.2f}  R̂={rhat:.3f}",
            va="center", ha="left", fontsize=7.4, family="monospace", color="#333333",
            clip_on=False,
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels([r[1] for r in rows], fontsize=8.3)
    ax1.set_ylim(-0.8, n - 0.2)
    ax1.set_xlabel(r"Blinded $\Delta S_8 / \sigma_{\mathrm{diff}}$  (or $/ \sigma_{\mathrm{fid}}$ for model stress)", fontsize=10.0)
    ax2.set_xlabel(r"Blinded $\Delta \Omega_m / \sigma_{\mathrm{diff}}$  (or $/ \sigma_{\mathrm{fid}}$ for model stress)", fontsize=10.0)
    ax1.set_title(r"Blinded $S_8$ Internal Consistency", fontsize=11, fontweight="bold", pad=8)
    ax2.set_title(r"Blinded $\Omega_m$ Internal Consistency", fontsize=11, fontweight="bold", pad=8)

    jf = jt["fiducial"]
    ff = fr["fiducial"]
    fig.suptitle(
        f"UNIONS v2.0.0 Pre-Unblinding Internal-Consistency Matrix (DES Y3/Y6 Grade)  [STRICTLY BLIND: {ic['blind_id']}]\n"
        f"frostz 5-band: χ²/ν={ff['rchi2']:.3f} (p={ff['pte']:.3f}, R̂={ff['rhat_max']:.4f})  |  "
        f"14-tracer LSx+frostz (LW λ=0.02, cond(R)={jf['cond_R']:.0f}): χ²/ν={jf['rchi2']:.3f} (p={jf['pte']:.3f}, R̂={jf['rhat_max']:.4f})",
        fontsize=10.5, fontweight="bold", y=0.975,
    )
    out_path = FIG_DIR / "r4_w6_internal_consistency_matrix.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def main() -> None:
    bs = json.loads((DATA_DIR / "wave6_brightstar_remeasure.json").read_text())
    ic = json.loads((DATA_DIR / "wave6_internal_consistency_matrix.json").read_text())
    p1 = make_fig1_brightstar(bs)
    p2 = make_fig2_ic_matrix(ic)
    print(f"Saved:\n  {p1}\n  {p2}")


if __name__ == "__main__":
    main()
