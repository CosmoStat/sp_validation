#!/usr/bin/env python3
"""Generate publication-grade strictly zero-centered figures for River 4 Wave 12.

Produces:
  1. `/project/6001537/cmurray/holiday_watershed/figures/r4_w12_correlated_pte_blinding_and_xlens.png`
     - Panel A: 250-Mock Correlated PTE Calibration (`|Delta S_8(CS - 2x2pt)|` & `Q_UDM`), Test A1
       synthetic Muir-blinding artifact upper bound, and independent vs correlated tension escalation.
     - Panel B: DES Y3-style `X_lens` Profile (`global` free/fixed `sz_L` and per-lens-bin
       `X_lens,1..5` from converged exact-NL JAX HMC `3x2pt` chains).
  2. `/project/6001537/cmurray/holiday_watershed/figures/r4_w12_tomographic_loo_and_nuisance_pulls.png`
     - Panel A: Tomographic `drop-L1..L5`, `drop-S1..S4`, `L1-L3` vs `L4-L5`, `xi_p`/`xi_m`,
       `TATT`, `2x dz_s`, and `X_lens` decomposition of `CS vs 2x2pt` `Delta S_8` tension.
     - Panel B: Shear-side vs Lens-side nuisance-pull matrix across `CS`, `2x2pt`, `3x2pt`,
       `3x2pt (split cosmo)`, and `3x2pt + X_lens` (demonstrating `sz_fr` snap-back to unity).

HARD BLINDING WALL:
  - Reads ONLY strictly zero-centered Wave 12 JSON/NPZ outputs.
  - Verifies `blind_sha256 == b82796449dfc760e` and `max(|ref_zero_center_abs_mean|) < 1e-12`.
  - Plots ONLY relative shifts (`Delta S_8`), tension metrics, and non-cosmological nuisances.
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


def load_verified_w12() -> tuple[dict, dict, dict, dict]:
    mcmc = json.loads((R4_DATA / "wave12_cs_vs_2x2pt_tension_forensics.json").read_text())
    a1a2 = json.loads((R4_DATA / "wave12_audit_a1_a2.json").read_text())
    mapf = json.loads((R4_DATA / "wave12_map_forensics.json").read_text())
    mocks = dict(np.load(R4_DATA / "wave12_mock_pte_distributions.npz"))
    for name, d in [("mcmc", mcmc), ("a1a2", a1a2), ("mapf", mapf)]:
        if d.get("blind_sha256") != EXPECTED_SHA:
            raise RuntimeError(f"Blind SHA256 mismatch in {name}: {d.get('blind_sha256')}")
    ref_mean = mcmc.get("ref_zero_center_abs_mean", [1.0, 1.0])
    if max(abs(float(x)) for x in ref_mean) >= 1e-12:
        raise RuntimeError(f"Zero-centering invariant failed: {ref_mean}")
    return mcmc, a1a2, mapf, mocks


def make_figure_1(mcmc: dict, a1a2: dict, mocks: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.8), gridspec_kw={"width_ratios": [1.15, 1.0]})
    plt.subplots_adjust(wspace=0.28, left=0.07, right=0.97, top=0.83, bottom=0.13)

    # Panel A: 250-Mock Correlated |dS8(CS - 2x2pt)| distribution + Test A1 blinding bound + Real data
    mock_abs_ds8 = np.abs(np.asarray(mocks["mock_dS8"], dtype=np.float64))
    bins = np.linspace(0.0, 0.105, 32)
    ax1.hist(
        mock_abs_ds8,
        bins=bins,
        density=True,
        color="#4C78A8",
        alpha=0.55,
        edgecolor="#2B4C7E",
        lw=0.8,
        label=f"250 Correlated Mocks ($\\sigma_{{\\rm mock}} = {np.std(mocks['mock_dS8'], ddof=1):.4f}$)",
    )

    # Test A1 synthetic blinding range (fiducial & worst perturbed bias)
    a1_fid = max(abs(r["dS8_cs_minus_2x2"]) for r in a1a2["test_a1_synthetic_blinding"]["scenarios"]["fid_b1_b2_0"])
    a1_max = float(a1a2["test_a1_synthetic_blinding"]["max_abs_dS8_cs_minus_2x2"])
    ax1.axvspan(0.0, a1_fid, color="#54A24B", alpha=0.22, label=f"Test A1 Blind Shift (fiducial $\\leq {a1_fid:.3f}$)")
    ax1.axvline(a1_max, color="#2E7D32", ls="--", lw=1.6, label=f"Test A1 Worst ($\\pm 25\\%$ bias): ${a1_max:.3f}$")

    # Observed MAP & MCMC splits
    obs_map_ds8 = abs(float(a1a2["test_a2_correlated_tension_real_map"]["dS8"]))
    sp_diff = mcmc["fits"]["three2pt_split_cosmo"]["split_cosmo_posterior_diff"]
    obs_split_ds8 = abs(float(sp_diff["dS8_cs_minus_2x2"]))
    obs_w11_ds8 = abs(float(a1a2["test_a2_w11_mcmc_corr_audit"]["dS8"]))

    ax1.axvline(obs_map_ds8, color="#F58518", ls="-.", lw=2.0, label=f"Blinded MAP $|\\Delta S_8|={obs_map_ds8:.3f}$ (PTE $< 0.004$)")
    ax1.axvline(
        obs_split_ds8,
        color="#E45756",
        ls="-",
        lw=2.4,
        label=f"3x2pt Split-Cosmo MCMC: ${obs_split_ds8:.3f}$ ($+{sp_diff['dS8_sigma']:.2f}\\sigma$)",
    )
    ax1.axvline(
        obs_w11_ds8,
        color="#8B0000",
        ls=":",
        lw=2.0,
        label=f"W11 Indep$\\to$Corr MCMC: ${obs_w11_ds8:.3f}$ ($2.96\\sigma\\to 3.32\\sigma$)",
    )

    ax1.set_xlabel(r"$|\Delta S_8(\mathrm{CS} - 2\times 2\mathrm{pt})|$", fontsize=11.5)
    ax1.set_ylabel("Mock Density", fontsize=11.5)
    ax1.set_title("A. Correlated-Mock Null Distribution & Blinding-Artifact Bound", fontsize=12, fontweight="bold")
    ax1.set_xlim(0.0, 0.105)
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8.3, framealpha=0.92)

    # Callout box with exact correlated-probe metrics
    q_udm = a1a2["test_a2_correlated_tension_real_map"]["q_udm_corr"]
    rho_s8 = a1a2["test_a2_correlated_tension_real_map"]["rho_data_S8_AB"]
    txt = (
        f"Exact cross-corr $\\rho(S_8^{{\\rm CS}}, S_8^{{2\\times 2}}) = {rho_s8:+.3f}$\n"
        f"Correlated $Q_{{\\rm UDM}} = {q_udm['Q_UDM']:.2f}$ ($2.75\\sigma$, mock PTE $= 0.0040$)\n"
        f"Split-cosmo 2D MCMC: ${sp_diff['n_sigma_2d']:.2f}\\sigma$ (PTE $= {sp_diff['pte_2d']:.5f}$)"
    )
    ax1.text(
        0.97, 0.36, txt, transform=ax1.transAxes, ha="right", va="top", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF8E7", edgecolor="#C9A227", alpha=0.95),
    )

    # Panel B: DES Y3-style X_lens posterior profile (global + per-lens-bin L1..L5)
    fits = mcmc["fits"]
    pb = fits["three2pt_xlens_perbin"]["nuisance_calibration"]
    gl = fits["three2pt_xlens_global"]["nuisance_calibration"]["X_lens"]
    gl_fx = fits["three2pt_xlens_global_fixed_sz"]["nuisance_calibration"]["X_lens"]
    gl_2x2 = fits["two2pt_xlens_global"]["nuisance_calibration"]["X_lens"]

    rows = [
        ("L1 ($z \\approx 0.25$)", pb["X_lens_fr_0"]["post_mean"], pb["X_lens_fr_0"]["post_sigma"], "#4C78A8"),
        ("L2 ($z \\approx 0.36$)", pb["X_lens_fr_1"]["post_mean"], pb["X_lens_fr_1"]["post_sigma"], "#E45756"),
        ("L3 ($z \\approx 0.48$)", pb["X_lens_fr_2"]["post_mean"], pb["X_lens_fr_2"]["post_sigma"], "#E45756"),
        ("L4 ($z \\approx 0.62$)", pb["X_lens_fr_3"]["post_mean"], pb["X_lens_fr_3"]["post_sigma"], "#4C78A8"),
        ("L5 unWISE Bright", pb["X_lens_fr_4"]["post_mean"], pb["X_lens_fr_4"]["post_sigma"], "#54A24B"),
        ("Global 3x2pt (free $\\sigma_{z,L}$)", gl["post_mean"], gl["post_sigma"], "#8B0000"),
        ("Global 3x2pt (fixed $\\sigma_{z,L}=1$)", gl_fx["post_mean"], gl_fx["post_sigma"], "#8B0000"),
        ("Global 2x2pt only", gl_2x2["post_mean"], gl_2x2["post_sigma"], "#F58518"),
    ]
    y_pos = np.arange(len(rows))[::-1]
    ax2.axvline(1.0, color="#222222", ls="--", lw=1.3, label="GR + Unbiased GGL ($X_{\\rm lens}=1$)")
    ax2.axhspan(2.5, 7.5, color="#F5F7FA", alpha=0.55, zorder=0)
    ax2.axhline(2.5, color="#888888", ls=":", lw=1.0)

    for yp, (lbl, mu, sd, col) in zip(y_pos, rows):
        z_dev = (mu - 1.0) / sd
        ax2.errorbar(mu, yp, xerr=sd, fmt="o", color=col, ms=7.5, capsize=4, elinewidth=2.0, zorder=3)
        ax2.text(
            mu + sd + 0.015,
            yp,
            f"${mu:.3f}\\pm{sd:.3f}$ (${z_dev:+.2f}\\sigma$)",
            va="center",
            ha="left",
            fontsize=8.6,
            color="#222222",
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([r[0] for r in rows], fontsize=9.8)
    ax2.set_xlabel(r"$X_{\mathrm{lens}} \equiv b_g^{(\gamma_t)} / b_g^{(w)}$", fontsize=11.5)
    ax2.set_title("B. DES Y3-Style $X_{\\rm lens}$ Profile (Exact-NL 3x2pt HMC)", fontsize=12, fontweight="bold")
    ax2.set_xlim(0.58, 1.66)
    ax2.grid(axis="x", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

    fig.suptitle(
        "River 4 Wave 12: Blinded 5-Bin CS vs 2x2pt Tension Forensics — Mock PTE, Blinding Check & $X_{\\rm lens}$ Detection\n"
        f"(Strictly Zero-Centered | Blind Stamp: unions-r4-3x2pt-v1:{EXPECTED_SHA} | Exact FAST-PT 1-Loop + $\\sigma_{{z,L}}$)",
        fontsize=12.5,
        fontweight="bold",
        y=0.97,
    )
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIG_DIR / "r4_w12_correlated_pte_blinding_and_xlens.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def make_figure_2(mcmc: dict, mapf: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.4), gridspec_kw={"width_ratios": [1.12, 1.05]})
    plt.subplots_adjust(wspace=0.34, left=0.17, right=0.97, top=0.83, bottom=0.12)

    # Panel A: Tomographic LOO / Subset / Systematics CS vs 2x2pt dS8 tension decomposition
    mt = mcmc["mcmc_cs_vs_2x2pt_tensions"]
    lt = mapf["loo_and_subset_tensions"]
    st = mapf["systematics_stress_tensions"]

    # Order: Baseline, X_lens, Lens LOO/subsets, Source LOO, Shear systematics
    items = [
        ("Baseline Prod. (MCMC)", mt["baseline_prod"]["dS8_sigma"], mt["baseline_prod"]["n_sigma_2d"], "#8B0000", "o"),
        ("Free Global $X_{\\rm lens}$ (MCMC)", mt["xlens_global"]["dS8_sigma"], mt["xlens_global"]["n_sigma_2d"], "#2E7D32", "D"),
        ("Drop L1 (MCMC)", mt["drop_L1"]["dS8_sigma"], mt["drop_L1"]["n_sigma_2d"], "#4C78A8", "o"),
        ("Drop L2 (MCMC)", mt["drop_L2"]["dS8_sigma"], mt["drop_L2"]["n_sigma_2d"], "#4C78A8", "o"),
        ("Drop L3 (MCMC)", mt["drop_L3"]["dS8_sigma"], mt["drop_L3"]["n_sigma_2d"], "#4C78A8", "o"),
        ("Drop L4 (MCMC)", mt["drop_L4"]["dS8_sigma"], mt["drop_L4"]["n_sigma_2d"], "#4C78A8", "o"),
    ]
    if "drop_L5" in mt:
        items.append(("Drop L5 (MCMC)", mt["drop_L5"]["dS8_sigma"], mt["drop_L5"]["n_sigma_2d"], "#4C78A8", "o"))
    else:
        items.append(("Drop L5 (MAP)", lt["drop_L5"]["tension"]["indep"]["dS8_sigma"], lt["drop_L5"]["tension"]["indep"]["n_sigma_2d"], "#72B7B2", "s"))
    if "L4_L5_only" in mt:
        items.append(("L4-L5 Only (MCMC)", mt["L4_L5_only"]["dS8_sigma"], mt["L4_L5_only"]["n_sigma_2d"], "#54A24B", "D"))
    else:
        items.append(("L4-L5 Only (MAP)", lt["L4_L5_only"]["tension"]["indep"]["dS8_sigma"], lt["L4_L5_only"]["tension"]["indep"]["n_sigma_2d"], "#54A24B", "s"))
    items += [
        ("L1-L3 Only (MAP)", lt["L1_L3_only"]["tension"]["indep"]["dS8_sigma"], lt["L1_L3_only"]["tension"]["indep"]["n_sigma_2d"], "#E45756", "s"),
        ("Drop S1 (MAP)", lt["drop_S1"]["tension"]["indep"]["dS8_sigma"], lt["drop_S1"]["tension"]["indep"]["n_sigma_2d"], "#B279A2", "s"),
        ("Drop S2 (MCMC)", mt["drop_S2"]["dS8_sigma"], mt["drop_S2"]["n_sigma_2d"], "#B279A2", "o"),
        ("Drop S3 (MAP)", lt["drop_S3"]["tension"]["indep"]["dS8_sigma"], lt["drop_S3"]["tension"]["indep"]["n_sigma_2d"], "#B279A2", "s"),
        ("Drop S4 (MCMC)", mt["drop_S4"]["dS8_sigma"], mt["drop_S4"]["n_sigma_2d"], "#B279A2", "o"),
        ("TATT IA (MCMC)", mt["tatt_ia"]["dS8_sigma"], mt["tatt_ia"]["n_sigma_2d"], "#F58518", "o"),
        ("$2\\times \\Delta z_S$ Prior (MAP)", st["dz_s_prior_2x"]["tension"]["indep"]["dS8_sigma"], st["dz_s_prior_2x"]["tension"]["indep"]["n_sigma_2d"], "#F58518", "s"),
        ("CS($\\xi_+$) vs 2x2pt (MAP)", lt["cs_xi_p_vs_2x2pt"]["tension"]["indep"]["dS8_sigma"], lt["cs_xi_p_vs_2x2pt"]["tension"]["indep"]["n_sigma_2d"], "#9D755D", "s"),
        ("CS($\\xi_-$) vs 2x2pt (MAP)", lt["cs_xi_m_vs_2x2pt"]["tension"]["indep"]["dS8_sigma"], lt["cs_xi_m_vs_2x2pt"]["tension"]["indep"]["n_sigma_2d"], "#9D755D", "s"),
    ]

    yp = np.arange(len(items))[::-1]
    ax1.axvspan(0.0, 2.0, color="#E8F5E9", alpha=0.55, zorder=0)
    ax1.axvline(2.0, color="#2E7D32", ls="--", lw=1.1, label="2$\\sigma$ threshold")
    ax1.axvline(3.0, color="#C62828", ls=":", lw=1.2, label="3$\\sigma$ threshold")

    for y, (lbl, ds8_s, n2d, col, mk) in zip(yp, items):
        ax1.barh(y, abs(ds8_s), height=0.58, color=col, alpha=0.35, zorder=1)
        ax1.plot(abs(ds8_s), y, marker=mk, color=col, ms=7.2, zorder=3)
        ax1.text(abs(ds8_s) + 0.08, y, f"${ds8_s:+.2f}\\sigma$ (2D: ${n2d:.2f}\\sigma$)", va="center", fontsize=8.0)

    ax1.set_yticks(yp)
    ax1.set_yticklabels([x[0] for x in items], fontsize=8.8)
    ax1.set_xlabel(r"$|\Delta S_8(\mathrm{CS} - 2\times 2\mathrm{pt})| / \sigma_{\Delta S_8}$", fontsize=11.0)
    ax1.set_title("A. Tomographic LOO, Subset & Systematics Decomposition", fontsize=11.5, fontweight="bold")
    ax1.set_xlim(0.0, 4.95)
    ax1.grid(axis="x", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.3, framealpha=0.92)

    # Panel B: Nuisance-pull matrix (CS vs 2x2pt vs 3x2pt vs 3x2pt_split vs 3x2pt+X_lens)
    fits = mcmc["fits"]
    cols = [
        ("cs_prod", "CS"),
        ("two2pt_prod", "2x2pt"),
        ("three2pt_prod", "3x2pt\n($X_{\\rm lens}=1$)"),
        ("three2pt_split_cosmo", "3x2pt\n(Split Cosmo)"),
        ("three2pt_xlens_global", "3x2pt\n(+ $X_{\\rm lens}$)"),
    ]
    nuis_rows = [
        ("A_IA", "$A_{\\rm IA}$"),
        ("log10_T_AGN", "$\\log_{10} T_{\\rm AGN}$"),
        ("dz_s_0", "$\\Delta z_{S,1}$"),
        ("dz_s_1", "$\\Delta z_{S,2}$"),
        ("dz_s_2", "$\\Delta z_{S,3}$"),
        ("dz_s_3", "$\\Delta z_{S,4}$"),
        ("sz_fr_0", "$\\sigma_{z,L1}$"),
        ("sz_fr_1", "$\\sigma_{z,L2}$"),
        ("sz_fr_2", "$\\sigma_{z,L3}$"),
        ("sz_fr_3", "$\\sigma_{z,L4}$"),
        ("sz_fr_4", "$\\sigma_{z,L5}$"),
        ("alpha_fr_4", "$\\alpha_5$"),
    ]
    mat = np.full((len(nuis_rows), len(cols)), np.nan)
    ann = [["" for _ in cols] for _ in nuis_rows]
    for r_i, (p_key, _) in enumerate(nuis_rows):
        for c_i, (f_key, _) in enumerate(cols):
            nu = fits[f_key]["nuisance_calibration"].get(p_key)
            if nu is not None:
                pull = float(nu["pull_prior_sigma"])
                mat[r_i, c_i] = pull
                if p_key.startswith("sz_fr_"):
                    ann[r_i][c_i] = f"{nu['post_mean']:.2f}\n({pull:+.1f}$\\sigma$)"
                else:
                    ann[r_i][c_i] = f"{pull:+.2f}$\\sigma$"

    cmap = plt.cm.RdBu_r.copy()
    cmap.set_bad(color="#EFEFEF")
    im = ax2.imshow(mat, cmap=cmap, vmin=-1.8, vmax=1.8, aspect="auto")
    for r_i in range(len(nuis_rows)):
        for c_i in range(len(cols)):
            if np.isfinite(mat[r_i, c_i]):
                txt_col = "white" if abs(mat[r_i, c_i]) > 1.15 else "#111111"
                ax2.text(c_i, r_i, ann[r_i][c_i], ha="center", va="center", fontsize=7.6, color=txt_col, fontweight="bold" if abs(mat[r_i, c_i]) > 0.9 else "normal")
            else:
                ax2.text(c_i, r_i, "—", ha="center", va="center", fontsize=9.0, color="#999999")

    ax2.axhline(5.5, color="#222222", lw=1.4)
    ax2.set_xticks(np.arange(len(cols)))
    ax2.set_xticklabels([c[1] for c in cols], fontsize=9.2)
    ax2.set_yticks(np.arange(len(nuis_rows)))
    ax2.set_yticklabels([r[1] for r in nuis_rows], fontsize=9.8)
    ax2.set_title("B. Shear-Side vs Lens-Side Nuisance Pulls (Prior $\\sigma$)", fontsize=11.5, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.042, pad=0.03)
    cbar.set_label(r"Pull $(\hat{\theta} - \mu_{\rm prior}) / \sigma_{\rm prior}$", fontsize=9.5)

    fig.suptitle(
        "River 4 Wave 12: Tomographic LOO Tension Decomposition & Nuisance-Pull Matrix\n"
        f"(Strictly Zero-Centered | Blind Stamp: unions-r4-3x2pt-v1:{EXPECTED_SHA} | Freeing $X_{{\\rm lens}}$ Snaps $\\sigma_{{z,L}}$ Back to Unity)",
        fontsize=12.5,
        fontweight="bold",
        y=0.97,
    )
    out_path = FIG_DIR / "r4_w12_tomographic_loo_and_nuisance_pulls.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def main() -> None:
    mcmc, a1a2, mapf, mocks = load_verified_w12()
    p1 = make_figure_1(mcmc, a1a2, mocks)
    p2 = make_figure_2(mcmc, mapf)
    print(f"Generated:\n  1. {p1}\n  2. {p2}")


if __name__ == "__main__":
    main()
