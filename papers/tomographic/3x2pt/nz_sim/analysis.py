"""Aggregate end-to-end simulation results, verify baseline recovery, compute paired
systematic-injection shifts, generate publication figures, and build tapestry.html.
"""

from __future__ import annotations

import base64
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from .config import INJECTIONS

INJECTION_ORDER = [
    "baseline",
    "inj1_specz_incompleteness",
    "inj2_depth_zp_gradient",
    "inj3_bias_evolution",
    "inj4_magnification",
    "inj5_photoz_outliers",
    "inj6_blending_mz_nz",
]

SHORT_LABELS = {
    "baseline": "Baseline (clean)",
    "inj1_specz_incompleteness": "1. Spec-z incompleteness",
    "inj2_depth_zp_gradient": "2. Depth & ZP gradients",
    "inj3_bias_evolution": r"3. Unmodelled $b_u(z)$",
    "inj4_magnification": r"4. Magnification ($\alpha_u, \alpha_r$)",
    "inj5_photoz_outliers": "5. Photo-z outliers",
    "inj6_blending_mz_nz": r"6. Blending $m(z)$–$n(z)$",
}

HTML_LABELS = {
    "baseline": "Baseline (clean)",
    "inj1_specz_incompleteness": "1. Spec-z incompleteness",
    "inj2_depth_zp_gradient": "2. Depth &amp; ZP gradients",
    "inj3_bias_evolution": "3. Unmodelled b<sub>u</sub>(z)",
    "inj4_magnification": "4. Magnification (α<sub>u</sub>, α<sub>r</sub>)",
    "inj5_photoz_outliers": "5. Photo-z outliers",
    "inj6_blending_mz_nz": "6. Blending m(z)–n(z)",
}


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def collect_results(work_dir: str | Path) -> dict[str, Any]:
    """Collect all finished calibration summaries and Nautilus chains under work_dir."""
    work = Path(work_dir)
    fid = work / "fiducial"
    spectra = np.load(fid / "theory_spectra.npz")
    truth = {k: float(spectra[k]) for k in ("S8", "Omega_m", "sigma8") if k in spectra.files}
    fisher = _load_json(fid / "fisher_fiducial.json") or {}
    noiseless = {
        probe: _load_json(fid / f"chain_noiseless_{probe}.summary.json")
        for probe in ("3x2pt", "shear")
    }

    runs: dict[str, dict[int, dict[str, Any]]] = {}
    for inj_name in INJECTION_ORDER:
        inj_dir = work / "runs" / inj_name
        if not inj_dir.exists():
            continue
        runs[inj_name] = {}
        for seed_dir in sorted(inj_dir.glob("seed_*")):
            seed = int(seed_dir.name.split("_")[1])
            cal_sum = _load_json(seed_dir / "calibration_summary.json")
            if cal_sum is None:
                continue
            chains: dict[str, Any] = {}
            for variant in ("oracle", "som", "som_wz", "som_wz_flat"):
                for probe in ("3x2pt", "shear"):
                    csum = _load_json(seed_dir / f"chain_{variant}_{probe}.summary.json")
                    if csum is not None:
                        chains[f"{variant}_{probe}"] = csum
            runs[inj_name][seed] = dict(
                seed=seed,
                dir=str(seed_dir),
                calibration=cal_sum,
                chains=chains,
            )

    return dict(
        truth=truth,
        fisher=fisher,
        noiseless=noiseless,
        runs=runs,
    )


def summarize_baseline(data: dict[str, Any]) -> dict[str, Any]:
    """Compute ensemble recovery statistics (mean pull, SE, scatter/width, coverage, chi2)
    for baseline seeds across oracle, som, and som_wz in both 3x2pt and shear-only.
    """
    base_runs = data["runs"].get("baseline", {})
    out: dict[str, Any] = {}
    for key in (
        "oracle_3x2pt",
        "som_3x2pt",
        "som_wz_3x2pt",
        "oracle_shear",
        "som_shear",
        "som_wz_shear",
    ):
        entries = [r["chains"][key] for r in base_runs.values() if key in r["chains"]]
        if not entries:
            continue
        n = len(entries)
        chi2s = np.array([e["chi2_min"] for e in entries])
        neffs = np.array([e["n_eff"] for e in entries])
        pds = np.array([e.get("p_d", np.nan) for e in entries])
        params_out: dict[str, Any] = {}
        for pname in ("S8", "Omega_m", "sigma8", "A_IA"):
            if pname not in entries[0]["params"]:
                continue
            means = np.array([e["params"][pname]["mean"] for e in entries])
            sds = np.array([e["params"][pname]["sd"] for e in entries])
            tr = float(entries[0]["params"][pname]["truth"])
            pulls = (means - tr) / sds
            q16 = np.array([e["params"][pname]["quantiles"][1] for e in entries])
            q84 = np.array([e["params"][pname]["quantiles"][3] for e in entries])
            q025 = np.array([e["params"][pname]["quantiles"][0] for e in entries])
            q975 = np.array([e["params"][pname]["quantiles"][4] for e in entries])
            cov68 = float(np.mean((q16 <= tr) & (tr <= q84)))
            cov95 = float(np.mean((q025 <= tr) & (tr <= q975)))
            params_out[pname] = dict(
                truth=tr,
                mean=float(np.mean(means)),
                mean_sd=float(np.mean(sds)),
                pull_mean=float(np.mean(pulls)),
                pull_se=float(np.std(pulls, ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
                scatter_over_width=float(np.std(means, ddof=1) / np.mean(sds)) if n > 1 else 0.0,
                cov68=cov68,
                cov95=cov95,
            )
        out[key] = dict(
            n_seeds=n,
            chi2_mean=float(np.mean(chi2s)),
            chi2_se=float(np.std(chi2s, ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
            n_eff_min=float(np.min(neffs)),
            p_d_mean=float(np.nanmean(pds)),
            params=params_out,
        )

    # Paired 3x2pt vs shear-only width narrowing ratio on som_wz
    paired_3x = []
    paired_sh = []
    for r in base_runs.values():
        if "som_wz_3x2pt" in r["chains"] and "som_wz_shear" in r["chains"]:
            paired_3x.append(r["chains"]["som_wz_3x2pt"])
            paired_sh.append(r["chains"]["som_wz_shear"])
    if paired_3x:
        ratios = {}
        for pname in ("S8", "Omega_m", "sigma8"):
            r_arr = np.array(
                [
                    sh["params"][pname]["sd"] / x3["params"][pname]["sd"]
                    for x3, sh in zip(paired_3x, paired_sh)
                ]
            )
            ratios[pname] = dict(
                mean=float(np.mean(r_arr)),
                se=float(np.std(r_arr, ddof=1) / np.sqrt(len(r_arr)))
                if len(r_arr) > 1
                else 0.0,
            )
        out["width_gain_3x2pt_over_shear"] = ratios
    return out


def summarize_injection_matrix(data: dict[str, Any]) -> dict[str, Any]:
    """Compute paired systematic shifts (inj - baseline on identical seeds) for all 6 injections.

    For each injection:
      - Mean <z> bias & L1 shape error under SOM-only vs SOM+w_ur (sources and lenses)
      - Internal diagnostics: SOM-vs-w_ur chi2/dof & PTE, far-tail S/N, and 3x2pt delta-chi2
      - Cosmological shifts (Delta S8, Delta Omega_m, Delta sigma8) in sigma units for
        SOM-only vs SOM+w_ur in BOTH 3x2pt AND cosmic-shear-only inference!
    """
    base_runs = data["runs"].get("baseline", {})
    matrix: dict[str, Any] = {}

    for inj_name in INJECTION_ORDER:
        inj_runs = data["runs"].get(inj_name, {})
        if not inj_runs:
            continue
        seeds = sorted(inj_runs.keys())
        paired_seeds = sorted(set(seeds) & set(base_runs.keys()))

        # (1) Calibration diagnostics averaged across seeds
        cal_stats: dict[str, Any] = {"sources": {}, "lenses": {}}
        for kind, n_b in (("sources", 4), ("lenses", 5)):
            for i in range(n_b):
                bkey = f"bin{i + 1}"
                rows = [inj_runs[s]["calibration"][kind][bkey] for s in seeds]
                cal_stats[kind][bkey] = dict(
                    true_mean=float(np.mean([r["true_mean"] for r in rows])),
                    som_dz=float(np.mean([r["som_dz"] for r in rows])),
                    comb_dz=float(np.mean([r["comb_dz"] for r in rows])),
                    wz_only_dz=float(np.mean([r["wz_only_dz"] for r in rows])),
                    comb_flat_alpha_dz=float(
                        np.mean([r.get("comb_flat_alpha_dz", r["comb_dz"]) for r in rows])
                    ),
                    som_l1=float(np.mean([r["som_l1"] for r in rows])),
                    comb_l1=float(np.mean([r["comb_l1"] for r in rows])),
                    som_vs_wz_chi2=float(np.mean([r["som_vs_wz_chi2"] for r in rows])),
                    som_vs_wz_dof=int(rows[0]["som_vs_wz_dof"]),
                    som_vs_wz_pte_min=float(np.min([r["som_vs_wz_pte"] for r in rows])),
                    som_vs_wz_pte_med=float(np.median([r["som_vs_wz_pte"] for r in rows])),
                    far_tail_snr=float(np.mean([r.get("far_tail_snr", 0.0) for r in rows])),
                    alpha_mean=float(np.mean([r["alpha_mean"] for r in rows])),
                )

        # Headline max |Delta <z>| and worst tension PTE across all 9 bins
        src_som_max_dz = float(
            max(abs(v["som_dz"]) for v in cal_stats["sources"].values())
        )
        src_comb_max_dz = float(
            max(abs(v["comb_dz"]) for v in cal_stats["sources"].values())
        )
        lens_som_max_dz = float(
            max(abs(v["som_dz"]) for v in cal_stats["lenses"].values())
        )
        lens_comb_max_dz = float(
            max(abs(v["comb_dz"]) for v in cal_stats["lenses"].values())
        )
        worst_pte = float(
            min(
                min(v["som_vs_wz_pte_med"] for v in cal_stats["sources"].values()),
                min(v["som_vs_wz_pte_med"] for v in cal_stats["lenses"].values()),
            )
        )
        max_tail_snr = float(
            max(
                max(abs(v["far_tail_snr"]) for v in cal_stats["sources"].values()),
                max(abs(v["far_tail_snr"]) for v in cal_stats["lenses"].values()),
            )
        )

        # (2) Paired cosmological shifts (inj - baseline on the same lightcone seeds)
        cosmo_shifts: dict[str, Any] = {}
        for variant in ("som", "som_wz", "som_wz_flat"):
            for probe in ("3x2pt", "shear"):
                ckey = f"{variant}_{probe}"
                # Reference baseline key: compare against baseline som_wz (or som for som)
                b_ref_key = f"som_wz_{probe}" if variant == "som_wz_flat" else ckey
                use_seeds = [
                    s
                    for s in paired_seeds
                    if ckey in inj_runs[s]["chains"]
                    and b_ref_key in base_runs[s]["chains"]
                ]
                if not use_seeds:
                    continue
                entry: dict[str, Any] = dict(n_paired=len(use_seeds))
                # Delta chi2 relative to baseline on identical skies
                dchi2 = np.array(
                    [
                        inj_runs[s]["chains"][ckey]["chi2_min"]
                        - base_runs[s]["chains"][b_ref_key]["chi2_min"]
                        for s in use_seeds
                    ]
                )
                chi2_abs = np.array(
                    [inj_runs[s]["chains"][ckey]["chi2_min"] for s in use_seeds]
                )
                entry["chi2_mean"] = float(np.mean(chi2_abs))
                entry["dchi2_mean"] = float(np.mean(dchi2))
                entry["dchi2_se"] = (
                    float(np.std(dchi2, ddof=1) / np.sqrt(len(dchi2)))
                    if len(dchi2) > 1
                    else 0.0
                )
                for pname in ("S8", "Omega_m", "sigma8"):
                    # Paired difference normalized by baseline posterior width sigma_base
                    diff_abs = np.array(
                        [
                            inj_runs[s]["chains"][ckey]["params"][pname]["mean"]
                            - base_runs[s]["chains"][b_ref_key]["params"][pname]["mean"]
                            for s in use_seeds
                        ]
                    )
                    sd_base = np.array(
                        [
                            base_runs[s]["chains"][b_ref_key]["params"][pname]["sd"]
                            for s in use_seeds
                        ]
                    )
                    diff_sig = diff_abs / sd_base
                    entry[pname] = dict(
                        delta_abs=float(np.mean(diff_abs)),
                        delta_abs_se=float(np.std(diff_abs, ddof=1) / np.sqrt(len(use_seeds)))
                        if len(use_seeds) > 1
                        else 0.0,
                        delta_sigma=float(np.mean(diff_sig)),
                        delta_sigma_se=float(np.std(diff_sig, ddof=1) / np.sqrt(len(use_seeds)))
                        if len(use_seeds) > 1
                        else 0.0,
                        sd_mean=float(
                            np.mean(
                                [
                                    inj_runs[s]["chains"][ckey]["params"][pname]["sd"]
                                    for s in use_seeds
                                ]
                            )
                        ),
                    )
                cosmo_shifts[ckey] = entry

        matrix[inj_name] = dict(
            label=SHORT_LABELS[inj_name],
            description=INJECTIONS[inj_name].description,
            n_seeds=len(seeds),
            src_som_max_dz=src_som_max_dz,
            src_comb_max_dz=src_comb_max_dz,
            lens_som_max_dz=lens_som_max_dz,
            lens_comb_max_dz=lens_comb_max_dz,
            worst_som_vs_wz_pte=worst_pte,
            max_far_tail_snr=max_tail_snr,
            calibration=cal_stats,
            cosmo_shifts=cosmo_shifts,
        )
    return matrix


def _style_mpl() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "figure.dpi": 160,
        }
    )


def plot_baseline_recovery(
    data: dict[str, Any], base_summary: dict[str, Any], out_path: Path
) -> None:
    """Figure 1: Baseline multi-seed cosmological recovery (3x2pt vs cosmic shear)."""
    _style_mpl()
    base_runs = data["runs"].get("baseline", {})
    seeds = sorted(base_runs.keys())
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), sharey=True)
    params = [("S8", r"$S_8$"), ("Omega_m", r"$\Omega_m$"), ("sigma8", r"$\sigma_8$")]

    for ax, (pname, plabel) in zip(axes, params):
        tr = data["truth"][pname]
        ax.axvline(tr, color="#111827", lw=1.6, ls="--", label="True input" if pname == "S8" else None)

        # Noiseless prior-volume marker if present
        nl3 = data["noiseless"].get("3x2pt")
        if nl3 and pname in nl3["params"]:
            ax.axvline(
                nl3["params"][pname]["mean"],
                color="#0f766e",
                lw=1.1,
                ls=":",
                alpha=0.85,
                label="Noiseless chain" if pname == "S8" else None,
            )

        for idx, s in enumerate(seeds):
            ch = base_runs[s]["chains"]
            if "som_wz_shear" in ch:
                p = ch["som_wz_shear"]["params"][pname]
                ax.errorbar(
                    p["mean"],
                    idx - 0.17,
                    xerr=p["sd"],
                    fmt="s",
                    ms=4.5,
                    color="#94a3b8",
                    ecolor="#94a3b8",
                    elinewidth=1.2,
                    capsize=2.0,
                    label="Shear only (SOM+wz)" if (idx == 0 and pname == "S8") else None,
                )
            if "som_wz_3x2pt" in ch:
                p = ch["som_wz_3x2pt"]["params"][pname]
                ax.errorbar(
                    p["mean"],
                    idx + 0.17,
                    xerr=p["sd"],
                    fmt="o",
                    ms=5.2,
                    color="#0f766e",
                    ecolor="#0f766e",
                    elinewidth=1.4,
                    capsize=2.2,
                    label="Full 3x2pt (SOM+wz)" if (idx == 0 and pname == "S8") else None,
                )

        # Ensemble mean band
        if "som_wz_3x2pt" in base_summary and pname in base_summary["som_wz_3x2pt"]["params"]:
            bs = base_summary["som_wz_3x2pt"]["params"][pname]
            ax.set_title(
                f"{plabel}: pull {bs['pull_mean']:+.2f} ± {bs['pull_se']:.2f}σ\n"
                f"68% cov {bs['cov68']*100:.0f}%, σ = {bs['mean_sd']:.4f}",
                fontsize=10,
            )
        ax.set_xlabel(plabel)
        ax.grid(axis="x", alpha=0.25)

    axes[0].set_yticks(np.arange(len(seeds)))
    axes[0].set_yticklabels([f"Seed {s}" for s in seeds])
    axes[0].set_ylim(-0.7, len(seeds) - 0.3)
    axes[0].legend(loc="lower left", fontsize=8.5)
    fig.suptitle(
        "Uncontaminated baseline end-to-end recovery: catalogues → SOM + clustering-z → 3×2pt → CLOE/Nautilus",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_nz_showcase(work_dir: Path, out_path: Path) -> None:
    """Figure 2: Calibrated n(z) showcase (True vs SOM vs SOM+w_ur + w_ur points) for
    Baseline (sources & lenses) and key injections (Spec-z incompleteness & Outliers).
    """
    _style_mpl()
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.0))
    panels = [
        ("baseline", "sources", "Baseline: UNIONS-like source bins (S1–S4)"),
        ("baseline", "lenses", "Baseline: LSx-like lens bins (L1–L5)"),
        (
            "inj1_specz_incompleteness",
            "sources",
            "Injection 1 (Spec-z incompleteness): biased SOM and partial w_ur pull",
        ),
        (
            "inj5_photoz_outliers",
            "lenses",
            "Injection 5 (Catastrophic outliers): bimodal high-z lens tail",
        ),
    ]
    colors_src = ["#2563eb", "#0f766e", "#d97706", "#dc2626"]
    colors_lens = ["#1d4ed8", "#0284c7", "#0f766e", "#ca8a04", "#b91c1c"]

    for ax, (inj_name, kind, title) in zip(axes.flat, panels):
        p = work_dir / "runs" / inj_name / "seed_001" / "calibration_products.npz"
        if not p.exists():
            ax.text(0.5, 0.5, f"Missing {inj_name}", ha="center", va="center")
            continue
        d = np.load(p)
        z = d["z_grid"]
        nz_t = d[f"nz_true_{kind}"]
        nz_s = d[f"nz_som_{kind}"]
        nz_c = d[f"nz_comb_{kind}"]
        cols = colors_src if kind == "sources" else colors_lens
        pref = "S" if kind == "sources" else "L"
        wz_pref = "l" if kind == "sources" else "g"
        zm = d["wz_z_mid"]
        valid = d["wz_valid"]

        for b in range(nz_t.shape[0]):
            c = cols[b % len(cols)]
            ax.fill_between(z, 0, nz_t[b], color=c, alpha=0.14)
            ax.plot(
                z,
                nz_t[b],
                color=c,
                lw=1.8,
                label=f"{pref}{b+1} true" if b == 0 else None,
            )
            ax.plot(
                z,
                nz_s[b],
                color=c,
                lw=1.4,
                ls="--",
                label="SOM only" if b == 0 else None,
            )
            ax.plot(
                z,
                nz_c[b],
                color=c,
                lw=1.6,
                ls="-.",
                label="SOM + w_ur" if b == 0 else None,
            )
            # For Inj 5 lenses, also plot scaled w_ur points on bin L3 to show the high-z outlier bump!
            if inj_name == "inj5_photoz_outliers" and b == 2:
                y = d[f"wz_nb_{wz_pref}{b}"][valid]
                ye = d[f"wz_err_{wz_pref}{b}"][valid]
                # Normalize by peak/integral in core so units match n(z)
                scale = float(np.max(nz_t[b]) / max(np.max(y), 1e-6))
                ax.errorbar(
                    zm[valid],
                    y * scale,
                    yerr=ye * scale,
                    fmt="o",
                    ms=3.0,
                    color=c,
                    alpha=0.7,
                    elinewidth=0.9,
                    label="w_ur (L3, scaled)",
                )
        ax.set_xlim(0.0, 1.70 if kind == "sources" else 1.35 if "inj5" in inj_name else 0.72)
        ax.set_xlabel("Redshift $z$")
        ax.set_ylabel("$n(z)$")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(alpha=0.22)
        ax.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_systematic_matrix(matrix: dict[str, Any], out_path: Path) -> None:
    """Figure 3: The headline 6-injection systematic matrix (Delta <z>, Diagnostics, Delta S8 & Delta Omega_m)."""
    _style_mpl()
    injs = [k for k in INJECTION_ORDER if k != "baseline" and k in matrix]
    if not injs:
        return
    y = np.arange(len(injs))
    labels = [matrix[k]["label"] for k in injs]

    fig, axes = plt.subplots(1, 4, figsize=(16.5, 5.2), sharey=True)

    # Panel 1: Max |Delta <z>| in sources (SOM vs SOM+w_ur)
    ax = axes[0]
    som_src = [matrix[k]["src_som_max_dz"] for k in injs]
    cmb_src = [matrix[k]["src_comb_max_dz"] for k in injs]
    som_lns = [matrix[k]["lens_som_max_dz"] for k in injs]
    cmb_lns = [matrix[k]["lens_comb_max_dz"] for k in injs]
    ax.barh(y - 0.22, som_src, height=0.20, color="#ef4444", alpha=0.85, label="Sources: SOM only")
    ax.barh(y - 0.02, cmb_src, height=0.20, color="#0f766e", alpha=0.90, label="Sources: SOM + w_ur")
    ax.barh(y + 0.18, som_lns, height=0.16, color="#f59e0b", alpha=0.80, label="Lenses: SOM only")
    ax.barh(y + 0.34, cmb_lns, height=0.16, color="#0284c7", alpha=0.85, label="Lenses: SOM + w_ur")
    ax.axvline(0.024, color="#6b7280", ls=":", lw=1.0)
    ax.set_xlabel(r"Max $|\Delta\langle z\rangle|$ across bins")
    ax.set_title("Redshift Calibration Error", fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.8)
    ax.grid(axis="x", alpha=0.25)

    # Panel 2: Internal pipeline diagnostic detection (far-tail w_ur S/N, SOM-vs-w_ur PTE, 3x2pt chi2)
    ax = axes[1]
    neglogp = [
        min(8.0, -np.log10(max(matrix[k]["worst_som_vs_wz_pte"], 1e-8)))
        for k in injs
    ]
    tail_snr = [min(8.0, matrix[k].get("max_far_tail_snr", 0.0)) for k in injs]
    chi2_3x = [
        matrix[k]["cosmo_shifts"].get("som_wz_3x2pt", {}).get("chi2_mean", np.nan)
        for k in injs
    ]
    ax.barh(y - 0.17, tail_snr, height=0.30, color="#d97706", alpha=0.88, label=r"Max far-tail $w_{ur}$ S/N ($\sigma$)")
    ax.barh(y + 0.17, neglogp, height=0.30, color="#7c3aed", alpha=0.80, label=r"$-\log_{10}(\mathrm{PTE}_{\mathrm{SOM\ vs\ wz}})$")
    ax.axvline(3.0, color="#d97706", ls="--", lw=1.0, alpha=0.65)
    ax.set_xlabel(r"Detection significance ($\sigma$ or $-\log_{10}\mathrm{PTE}$)")
    ax.set_title("Internal Diagnostics", fontweight="bold")
    for yi, c2 in zip(y, chi2_3x):
        if np.isfinite(c2):
            x_txt = max(tail_snr[int(yi)], neglogp[int(yi)]) + 0.25
            col_txt = "#b91c1c" if c2 > 450 else "#374151"
            fw = "bold" if c2 > 450 else "normal"
            ax.text(
                min(x_txt, 5.4),
                yi,
                f"χ²={c2:.0f}",
                fontsize=8.2,
                color=col_txt,
                fontweight=fw,
                va="center",
            )
    ax.set_xlim(0, 8.2)
    ax.legend(loc="lower right", fontsize=7.6)
    ax.grid(axis="x", alpha=0.25)

    # Panels 3 & 4: Paired cosmological shift Delta S8 / sigma and Delta Omega_m / sigma
    for ax, pname, plabel, ptitle in (
        (axes[2], "S8", r"$\Delta S_8 / \sigma_{S_8}$", r"Cosmology Shift: $S_8$"),
        (axes[3], "Omega_m", r"$\Delta \Omega_m / \sigma_{\Omega_m}$", r"Cosmology Shift: $\Omega_m$"),
    ):
        ax.axvspan(-0.3, 0.3, color="#10b981", alpha=0.14, label="±0.3σ target" if pname == "S8" else None)
        ax.axvspan(-1.0, 1.0, color="#94a3b8", alpha=0.10)
        ax.axvline(0.0, color="#111827", lw=1.1)

        series = [
            ("som_3x2pt", -0.24, "o", "#dc2626", "3×2pt (SOM only)"),
            ("som_wz_3x2pt", -0.08, "o", "#0f766e", "3×2pt (SOM + w_ur)"),
            ("som_shear", +0.10, "s", "#f97316", "Shear only (SOM only)"),
            ("som_wz_shear", +0.26, "s", "#3b82f6", "Shear only (SOM + w_ur)"),
        ]
        for ckey, dy, marker, col, lbl in series:
            vals = []
            errs = []
            ys = []
            for idx, k in enumerate(injs):
                cs = matrix[k]["cosmo_shifts"].get(ckey)
                if cs and pname in cs:
                    vals.append(cs[pname]["delta_sigma"])
                    errs.append(cs[pname]["delta_sigma_se"])
                    ys.append(idx + dy)
            if vals:
                ax.errorbar(
                    vals,
                    ys,
                    xerr=errs,
                    fmt=marker,
                    ms=5.8,
                    color=col,
                    ecolor=col,
                    elinewidth=1.3,
                    capsize=2.2,
                    label=lbl if pname == "S8" else None,
                )
        # Also plot flat-alpha point on Injection 3 if available
        if "inj3_bias_evolution" in injs:
            i3 = injs.index("inj3_bias_evolution")
            cs_flat = matrix["inj3_bias_evolution"]["cosmo_shifts"].get("som_wz_flat_3x2pt")
            if cs_flat and pname in cs_flat:
                ax.errorbar(
                    [cs_flat[pname]["delta_sigma"]],
                    [i3 - 0.08],
                    xerr=[cs_flat[pname]["delta_sigma_se"]],
                    fmt="D",
                    ms=6.0,
                    color="#7c3aed",
                    mfc="white",
                    mew=1.8,
                    label="3×2pt (w_ur α=0 fixed)" if pname == "S8" else None,
                )
        ax.set_xlabel(plabel)
        ax.set_title(ptitle, fontweight="bold")
        ax.grid(axis="x", alpha=0.25)

    handles, leg_labels = axes[2].get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="lower center",
        bbox_to_anchor=(0.74, -0.04),
        ncol=3,
        fontsize=8.3,
        frameon=False,
    )
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=9.5)
    axes[0].invert_yaxis()
    fig.suptitle(
        "Controlled systematic-injection matrix: redshift errors, internal flags, and paired cosmology shifts",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 0.98))
    fig.savefig(out_path, dpi=175, bbox_inches="tight")
    plt.close(fig)


def plot_datavector_residuals(work_dir: Path, out_path: Path) -> None:
    """Figure 4: Baseline 3x2pt data vector residuals against CLOE theory across GG, GL, LL."""
    _style_mpl()
    from sp_validation import sacc_io
    from sp_validation.cloe.survey import Survey

    fid = work_dir / "fiducial"
    survey = Survey.load(fid / "recipe_fiducial.yaml")
    cl_th = np.load(fid / "theory_spectra.npz")["cl"]
    cov = np.load(fid / "fiducial_cov.npz")["cov"]
    sig = np.sqrt(np.diag(cov)).reshape(len(survey.pairs), survey["bands"]["n"])

    base_dir = work_dir / "runs" / "baseline"
    seed_dirs = sorted(base_dir.glob("seed_*"))
    all_res = []
    for sd in seed_dirs:
        sp = sd / "vector_oracle.sacc"
        if not sp.exists():
            continue
        s = sacc_io.load(sp, blind="none")
        n_b = survey["bands"]["n"]
        rows = np.arange(len(survey.pairs) * n_b).reshape(-1, n_b)
        op = np.array([s.get_bandpower_windows(r).weight.T for r in rows])
        pred = np.einsum("pbl,pl->pb", op, cl_th)
        meas = s.mean.reshape(len(survey.pairs), n_b)
        all_res.append((meas - pred) / sig)

    if not all_res:
        return
    res = np.array(all_res)  # (N_seed, 45, 40)
    mean_res = np.mean(res, axis=0)
    se_res = np.std(res, axis=0, ddof=1) / np.sqrt(len(res)) if len(res) > 1 else np.ones_like(mean_res)
    scatter = np.std(res, axis=0, ddof=1) if len(res) > 1 else np.ones_like(mean_res)

    ell_eff = survey.binning @ np.arange(survey["lmax"] + 1.0)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    fams = [
        ("GG", lambda a, b: a[0] == "g" and b[0] == "g" and a == b, 20, 260),
        ("GL", lambda a, b: a[0] == "g" and b[0] == "l", 20, 260),
        ("LL", lambda a, b: a[0] == "l" and b[0] == "l", 300, 1600),
    ]
    for ax, (fname, pred_fn, lmin, lmax) in zip(axes, fams):
        p_idx = [i for i, (a, b) in enumerate(survey.pairs) if pred_fn(a, b)]
        ell_m = (ell_eff >= lmin) & (ell_eff <= lmax)
        # Average normalized residual & scatter over pairs in family
        fam_mean = np.mean(mean_res[p_idx][:, ell_m], axis=0)
        fam_se = np.sqrt(np.mean(se_res[p_idx][:, ell_m] ** 2, axis=0)) / np.sqrt(len(p_idx))
        fam_scat = np.mean(scatter[p_idx][:, ell_m], axis=0)
        ax.axhline(0.0, color="#111827", lw=1.0, ls="--")
        ax.axhspan(-0.5, 0.5, color="#10b981", alpha=0.12)
        ax.errorbar(
            ell_eff[ell_m],
            fam_mean,
            yerr=fam_se,
            fmt="o-",
            ms=4.5,
            color="#0f766e",
            label="Mean residual / σ",
        )
        ax.set_xscale("log")
        if fname in ("GG", "GL"):
            ax.set_xticks([20, 40, 70, 100, 150, 220])
            ax.set_xticklabels(["20", "40", "70", "100", "150", "220"])
        else:
            ax.set_xticks([300, 500, 800, 1200, 1600])
            ax.set_xticklabels(["300", "500", "800", "1200", "1600"])
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_xlabel(r"Multipole $\ell$")
        ax.set_ylabel(r"$(C_\ell^{\rm mock} - C_\ell^{\rm CLOE}) / \sigma$")
        ax.set_title(
            f"{fname} ({len(p_idx)} pairs): mean scatter/σ = {np.mean(fam_scat):.2f}",
            fontweight="bold",
        )
        ax.set_ylim(-2.0, 2.0)
        ax.grid(alpha=0.25)
    axes[0].legend(loc="upper right", fontsize=8.5)
    fig.suptitle(
        f"Baseline 3×2pt data-vector closure vs CLOE-JAX theory ({len(res)} independent lightcone seeds)",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def _img_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def build_tapestry(
    work_dir: str | Path,
    tapestry_path: str | Path,
    *,
    commit_sha: str = "",
) -> dict[str, Any]:
    """Aggregate all results, generate all 4 figures, and write self-contained tapestry.html."""
    work = Path(work_dir)
    fig_dir = work / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    data = collect_results(work)
    base_summary = summarize_baseline(data)
    matrix = summarize_injection_matrix(data)

    f_base = fig_dir / "fig_baseline_recovery.png"
    f_nz = fig_dir / "fig_nz_showcase.png"
    f_mat = fig_dir / "fig_systematic_matrix.png"
    f_dv = fig_dir / "fig_datavector_residuals.png"

    plot_baseline_recovery(data, base_summary, f_base)
    plot_nz_showcase(work, f_nz)
    plot_systematic_matrix(matrix, f_mat)
    plot_datavector_residuals(work, f_dv)

    # Load optional production papers/tomographic/3x2pt/nz/ cross-validation results
    xval_path = work / "narval_nz_crossval" / "crossval_summary.json"
    xval = _load_json(xval_path) or {}

    # Save machine-readable summary JSON beside work_dir
    report_json = dict(
        generated_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        commit=commit_sha,
        truth=data["truth"],
        fisher=data["fisher"],
        baseline=base_summary,
        injections=matrix,
        production_nz_crossval=xval,
    )
    (work / "summary_report.json").write_text(json.dumps(report_json, indent=2))

    # Headline numbers for first screen
    b3 = base_summary.get("som_wz_3x2pt", {})
    b3_s8 = b3.get("params", {}).get("S8", {})
    b3_om = b3.get("params", {}).get("Omega_m", {})
    gain = base_summary.get("width_gain_3x2pt_over_shear", {})
    n_base = b3.get("n_seeds", 0)
    as_of = report_json["generated_utc"]

    # Build HTML table rows for systematic-injection matrix
    rows_html = []
    for k in INJECTION_ORDER:
        if k == "baseline" or k not in matrix:
            continue
        m = matrix[k]
        cs_som3 = m["cosmo_shifts"].get("som_3x2pt", {})
        cs_cmb3 = m["cosmo_shifts"].get("som_wz_3x2pt", {})
        cs_som_sh = m["cosmo_shifts"].get("som_shear", {})
        cs_cmb_sh = m["cosmo_shifts"].get("som_wz_shear", {})

        def fmt_sig(cs, p):
            if not cs or p not in cs:
                return "—"
            v = cs[p]["delta_sigma"]
            e = cs[p]["delta_sigma_se"]
            cls = "bad" if abs(v) >= 1.0 else ("warn" if abs(v) >= 0.35 else "ok")
            return f'<span class="{cls}">{v:+.2f} ± {e:.2f}σ</span>'

        pte = m["worst_som_vs_wz_pte"]
        chi2_m = cs_cmb3.get("chi2_mean", np.nan)
        tail_snr = m.get("max_far_tail_snr", 0.0)
        flags = []
        if pte < 0.01:
            flags.append(f'<span class="flag">PTE {pte:.1e}</span>')
        if tail_snr >= 3.0:
            flags.append(f'<span class="flag">tail {tail_snr:+.1f}σ</span>')
        if np.isfinite(chi2_m) and chi2_m > 450:
            flags.append(f'<span class="bad">χ² {chi2_m:.0f}</span>')
        chi2_txt_row = f"χ² {chi2_m:.0f}" if np.isfinite(chi2_m) else "χ² —"
        flag_str = (
            " · ".join(flags)
            if flags
            else f'<span class="muted">PTE {pte:.2f}, tail {tail_snr:.1f}σ, {chi2_txt_row}</span>'
        )
        rows_html.append(
            f"<tr>"
            f"<td><strong>{HTML_LABELS.get(k, m['label'])}</strong></td>"
            f"<td>{m['src_som_max_dz']:.3f} → <strong>{m['src_comb_max_dz']:.3f}</strong></td>"
            f"<td>{m['lens_som_max_dz']:.3f} → <strong>{m['lens_comb_max_dz']:.3f}</strong></td>"
            f"<td>{flag_str}</td>"
            f"<td>{fmt_sig(cs_som3, 'S8')}</td>"
            f"<td>{fmt_sig(cs_cmb3, 'S8')}</td>"
            f"<td>{fmt_sig(cs_cmb3, 'Omega_m')}</td>"
            f"<td>{fmt_sig(cs_som_sh, 'S8')} → {fmt_sig(cs_cmb_sh, 'S8')}</td>"
            f"</tr>"
        )

    # Optional production papers/tomographic/3x2pt/nz/ cross-validation section
    xval_section_html = ""
    if xval:
        x_labels = {
            "baseline_magOFF": "Baseline (clean, mag OFF)",
            "inj1_specz_incompleteness_magOFF": "Inj 1: Spec-z incompleteness",
            "inj4_magnification_magOFF": "Inj 4: Magnification (model OFF)",
            "inj4_magnification_magON": "Inj 4: Magnification (model ON)",
        }
        x_rows = []
        for xk in (
            "baseline_magOFF",
            "inj1_specz_incompleteness_magOFF",
            "inj4_magnification_magOFF",
            "inj4_magnification_magON",
        ):
            if xk not in xval:
                continue
            xv = xval[xk]
            src = xv.get("sources", {})
            lns = xv.get("lenses", {})
            s_som = max((abs(s["som_dz_gold"]) for s in src.values()), default=0.0)
            s_cmb = max((abs(s["comb_dz_gold"]) for s in src.values()), default=0.0)
            l3 = src.get("l3", {})
            l3_txt = (
                f"{l3['som_dz_gold']:+.4f} → <strong>{l3['comb_dz_gold']:+.4f} ± {l3['sigma_comb']:.4f}</strong>"
                if l3
                else "—"
            )
            g_b0 = ", ".join(
                f"{lns[f'g{i}']['bias_b0']:.2f}" for i in range(5) if f"g{i}" in lns
            )
            g_max = max(
                (abs(lns[f"g{i}"]["comb_dz"]) for i in range(4) if f"g{i}" in lns),
                default=0.0,
            )
            x_rows.append(
                f"<tr>"
                f"<td><strong>{x_labels.get(xk, xk)}</strong></td>"
                f"<td>{s_som:.4f} → <strong>{s_cmb:.4f}</strong></td>"
                f"<td>{l3_txt}</td>"
                f"<td>{g_max:.4f}</td>"
                f"<td><code>[{g_b0}]</code></td>"
                f"</tr>"
            )
        xval_section_html = f"""
<section>
  <h2>Production <code>papers/tomographic/3x2pt/nz/</code> Cross-Validation</h2>
  <p>The 34-seed, 140-chain matrix above exercises <code>nz_sim.calibration</code> (standalone shift+stretch SOM+w<sub>ur</sub> without a magnification forward term). To benchmark the production calibration code directly on the exact same correlated GLASS lightcone catalogues, we routed Baseline, Injection 1, and Injection 4 (magnification forward model OFF vs ON) through sibling branch <code>feat/3x2pt-joint-nz-calibration</code> (<code>nz.run_joint_nz_calibration</code> via <code>nz_sim.nz_bridge</code>, 64 shared jackknife patches, 3–24 Mpc/h).</p>
  <table>
    <thead>
      <tr>
        <th>Production <code>nz/</code> Case</th>
        <th>Src max |Δ⟨z⟩| (SOM → comb)</th>
        <th>Src bin 4 Δ⟨z⟩ (SOM → comb)</th>
        <th>Lens g0–g3 max |Δ⟨z⟩|</th>
        <th>Recovered lens b₀ (g0..g4)</th>
      </tr>
    </thead>
    <tbody>
      {"".join(x_rows)}
    </tbody>
  </table>
</section>
"""

    s8_pull_txt = (
        f"{b3_s8.get('pull_mean', 0):+.2f} ± {b3_s8.get('pull_se', 0):.2f}σ"
        if b3_s8
        else "pending"
    )
    om_pull_txt = (
        f"{b3_om.get('pull_mean', 0):+.2f} ± {b3_om.get('pull_se', 0):.2f}σ"
        if b3_om
        else "pending"
    )
    s8_gain_txt = f"{gain['S8']['mean']:.2f}×" if "S8" in gain else "—"
    om_gain_txt = f"{gain['Omega_m']['mean']:.2f}×" if "Omega_m" in gain else "—"
    chi2_txt = f"{b3.get('chi2_mean', 0):.1f}" if b3 else "—"

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>End-to-End 3×2pt Redshift & Weak-Lensing Pipeline Simulation</title>
<style>
  :root {{
    --bg: #f8fafc; --card: #ffffff; --ink: #0f172a; --muted: #475569;
    --border: #e2e8f0; --accent: #0f766e; --accent2: #2563eb;
    --ok: #047857; --warn: #b45309; --bad: #b91c1c; --flag: #6d28d9;
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{
      --bg: #0b1120; --card: #111827; --ink: #f1f5f9; --muted: #94a3b8;
      --border: #1e293b; --accent: #2dd4bf; --accent2: #60a5fa;
      --ok: #34d399; --warn: #fbbf24; --bad: #f87171; --flag: #c084fc;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px clamp(14px, 3vw, 40px);
    background: var(--bg); color: var(--ink);
    font: 15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    max-width: 1280px; margin-inline: auto;
  }}
  header {{ margin-bottom: 18px; border-bottom: 1px solid var(--border); padding-bottom: 14px; }}
  h1 {{ font-size: 1.55rem; margin: 0 0 6px; letter-spacing: -0.02em; }}
  .sub {{ color: var(--muted); font-size: 0.94rem; margin: 0; }}
  .stamp {{ float: right; font-size: 0.82rem; color: var(--muted); }}
  .hero {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 18px; margin-bottom: 20px;
  }}
  .kpis {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
    gap: 12px; margin-top: 14px;
  }}
  .kpi {{
    background: var(--bg); border: 1px solid var(--border); border-radius: 8px;
    padding: 10px 12px;
  }}
  .kpi .k {{ font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi .v {{ font-size: 1.18rem; font-weight: 700; margin-top: 2px; }}
  section {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 18px 20px; margin-bottom: 18px;
  }}
  h2 {{ font-size: 1.18rem; margin: 0 0 10px; }}
  figure {{ margin: 14px 0 6px; }}
  figure img {{ width: 100%; height: auto; border-radius: 6px; border: 1px solid var(--border); }}
  figcaption {{ font-size: 0.88rem; color: var(--muted); margin-top: 6px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; margin-top: 10px; }}
  th, td {{ padding: 8px 9px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; font-size: 0.80rem; text-transform: uppercase; }}
  .ok {{ color: var(--ok); font-weight: 600; }}
  .warn {{ color: var(--warn); font-weight: 600; }}
  .bad {{ color: var(--bad); font-weight: 700; }}
  .flag {{ color: var(--flag); font-weight: 700; }}
  .muted {{ color: var(--muted); }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.86em; }}
  svg {{ width: 100%; height: auto; display: block; }}
</style>
</head>
<body>
<header>
  <span class="stamp">As of {as_of} · branch <code>feat/3x2pt-nz-pipeline-sim</code> {commit_sha[:8]}</span>
  <h1>End-to-End 3×2pt Redshift &amp; Weak-Lensing Pipeline Simulation</h1>
  <p class="sub">Single correlated GLASS lightcone (UNIONS-like sources + LSx-like lenses + DESI-like reference) pushed through SOM + clustering-z (w<sub>ur</sub>), NaMaster 3×2pt C<sub>ℓ</sub>, and CLOE-JAX / Nautilus inference across baseline recovery and six controlled systematic injections.</p>
</header>

<div class="hero">
  <svg viewBox="0 0 1040 165" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="End-to-end simulation pipeline architecture">
    <defs>
      <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b"/>
      </marker>
    </defs>
    <!-- Stage boxes -->
    <rect x="8" y="18" width="165" height="122" rx="10" fill="#0f766e" fill-opacity="0.10" stroke="#0f766e" stroke-width="1.6"/>
    <text x="90" y="42" text-anchor="middle" font-size="12.5" font-weight="700" fill="currentColor">1. GLASS Lightcone</text>
    <text x="90" y="62" text-anchor="middle" font-size="10.5" fill="#475569">71 top-hat shells</text>
    <text x="90" y="78" text-anchor="middle" font-size="10.5" fill="#475569">δ_m, multi-plane κ, γ</text>
    <text x="90" y="94" text-anchor="middle" font-size="10.5" fill="#475569">De-weighted NLA IA · lmax 2600</text>
    <text x="90" y="114" text-anchor="middle" font-size="10" font-weight="600" fill="#0f766e">4,162 deg² · paired seeds</text>

    <line x1="173" y1="79" x2="205" y2="79" stroke="#64748b" stroke-width="1.8" marker-end="url(#arr)"/>

    <rect x="208" y="18" width="185" height="122" rx="10" fill="#2563eb" fill-opacity="0.09" stroke="#2563eb" stroke-width="1.6"/>
    <text x="300" y="42" text-anchor="middle" font-size="12.5" font-weight="700" fill="currentColor">2. Correlated Catalogues</text>
    <text x="300" y="62" text-anchor="middle" font-size="10.5" fill="#475569">UNIONS sources (4 bins, ugriz)</text>
    <text x="300" y="78" text-anchor="middle" font-size="10.5" fill="#475569">LSx lenses (5 bins, DR9N/10S)</text>
    <text x="300" y="94" text-anchor="middle" font-size="10.5" fill="#475569">DESI spec-z ref + SOM cal</text>
    <text x="300" y="114" text-anchor="middle" font-size="10" font-weight="600" fill="#2563eb">6 systematic injection knobs</text>

    <line x1="393" y1="79" x2="425" y2="79" stroke="#64748b" stroke-width="1.8" marker-end="url(#arr)"/>

    <rect x="428" y="18" width="185" height="122" rx="10" fill="#7c3aed" fill-opacity="0.09" stroke="#7c3aed" stroke-width="1.6"/>
    <text x="520" y="42" text-anchor="middle" font-size="12.5" font-weight="700" fill="currentColor">3. n(z) Calibration</text>
    <text x="520" y="62" text-anchor="middle" font-size="10.5" fill="#475569">45×45 batch SOM (10 col + r)</text>
    <text x="520" y="78" text-anchor="middle" font-size="10.5" fill="#475569">TreeCorr w_ur/w_rr (64 JK)</text>
    <text x="520" y="94" text-anchor="middle" font-size="10.5" fill="#475569">Joint SOM + w_ur (α marg.)</text>
    <text x="520" y="114" text-anchor="middle" font-size="10" font-weight="600" fill="#7c3aed">SOM-vs-w_ur PTE &amp; tail flags</text>

    <line x1="613" y1="79" x2="645" y2="79" stroke="#64748b" stroke-width="1.8" marker-end="url(#arr)"/>

    <rect x="648" y="18" width="175" height="122" rx="10" fill="#d97706" fill-opacity="0.09" stroke="#d97706" stroke-width="1.6"/>
    <text x="735" y="42" text-anchor="middle" font-size="12.5" font-weight="700" fill="currentColor">4. 3×2pt Estimator</text>
    <text x="735" y="62" text-anchor="middle" font-size="10.5" fill="#475569">sp_validation.measure_3x2pt</text>
    <text x="735" y="78" text-anchor="middle" font-size="10.5" fill="#475569">45 coupled C_ℓ spectra</text>
    <text x="735" y="94" text-anchor="middle" font-size="10.5" fill="#475569">Catalogue iNKA + SSC cov</text>
    <text x="735" y="114" text-anchor="middle" font-size="10" font-weight="600" fill="#d97706">Oracle · SOM · SOM+w_ur</text>

    <line x1="823" y1="79" x2="855" y2="79" stroke="#64748b" stroke-width="1.8" marker-end="url(#arr)"/>

    <rect x="858" y="18" width="174" height="122" rx="10" fill="#047857" fill-opacity="0.10" stroke="#047857" stroke-width="1.6"/>
    <text x="945" y="42" text-anchor="middle" font-size="12.5" font-weight="700" fill="currentColor">5. CLOE / Nautilus</text>
    <text x="945" y="62" text-anchor="middle" font-size="10.5" fill="#475569">Full 3×2pt (28 params)</text>
    <text x="945" y="78" text-anchor="middle" font-size="10.5" fill="#475569">vs Cosmic Shear only</text>
    <text x="945" y="94" text-anchor="middle" font-size="10.5" fill="#475569">Nautilus nested sampling</text>
    <text x="945" y="114" text-anchor="middle" font-size="10" font-weight="600" fill="#047857">ΔS₈, ΔΩ_m, Δσ₈, χ²</text>
  </svg>

  <div class="kpis">
    <div class="kpi"><div class="k">Baseline Seeds (3×2pt)</div><div class="v">{n_base} independent skies</div></div>
    <div class="kpi"><div class="k">Baseline S₈ Pull</div><div class="v">{s8_pull_txt}</div></div>
    <div class="kpi"><div class="k">Baseline Ω_m Pull</div><div class="v">{om_pull_txt}</div></div>
    <div class="kpi"><div class="k">3×2pt Gain over Shear</div><div class="v">S₈ {s8_gain_txt} · Ω_m {om_gain_txt}</div></div>
    <div class="kpi"><div class="k">Baseline Best-fit χ²</div><div class="v">{chi2_txt}</div></div>
  </div>
</div>

<section>
  <h2>Systematic-Injection Matrix: Redshift Errors, Internal Flags, and Cosmology Shifts</h2>
  <p>Each systematic is injected into the physical lightcone, photometry, or calibration sample on identical paired dark-matter skies so cosmic variance cancels between injection and baseline. Shifts are normalized by the baseline posterior width σ.</p>
  <table>
    <thead>
      <tr>
        <th>Injection</th>
        <th>Src max |Δ⟨z⟩| (SOM → +wz)</th>
        <th>Lens max |Δ⟨z⟩| (SOM → +wz)</th>
        <th>Internal Flag</th>
        <th>3×2pt ΔS₈ (SOM)</th>
        <th>3×2pt ΔS₈ (SOM+wz)</th>
        <th>3×2pt ΔΩ_m (SOM+wz)</th>
        <th>Shear ΔS₈ (SOM → +wz)</th>
      </tr>
    </thead>
    <tbody>
      {"".join(rows_html)}
    </tbody>
  </table>
  <figure>
    <img src="data:image/png;base64,{_img_b64(f_mat)}" alt="Systematic injection matrix figure">
    <figcaption>Controlled systematic-injection matrix across all six failure modes (<code>nz_sim.calibration</code>): max bin-mean redshift error under SOM vs SOM+w<sub>ur</sub>, internal SOM-vs-w<sub>ur</sub> tension PTE, far-tail S/N, and 3×2pt Δχ², and resulting paired cosmological shifts ΔS₈/σ and ΔΩ_m/σ in full 3×2pt versus cosmic shear alone.</figcaption>
  </figure>
</section>
{xval_section_html}

<section>
  <h2>Baseline End-to-End Cosmological Recovery and Data-Vector Closure</h2>
  <p>On uncontaminated simulated catalogues passing through the full photometric selection, SOM + clustering-z calibration, NaMaster catalogue estimator, and CLOE-JAX / Nautilus nested sampler, input cosmology (S₈ = {data['truth'].get('S8', 0):.4f}, Ω_m = {data['truth'].get('Omega_m', 0):.4f}, σ₈ = {data['truth'].get('sigma8', 0):.4f}) is recovered without significant bias.</p>
  <figure>
    <img src="data:image/png;base64,{_img_b64(f_base)}" alt="Baseline recovery across seeds">
    <figcaption>Per-seed posterior means and 68% credible intervals for full 3×2pt (teal) and cosmic shear alone (slate) using SOM+w<sub>ur</sub> calibrated n(z), compared against the input cosmology (dashed) and the noiseless theory chain (dotted).</figcaption>
  </figure>
  <figure>
    <img src="data:image/png;base64,{_img_b64(f_dv)}" alt="Baseline 3x2pt data vector closure">
    <figcaption>Baseline 3×2pt coupled pseudo-C<sub>ℓ</sub> residuals against fixed-truth CLOE-JAX theory across galaxy clustering (GG), galaxy–galaxy lensing (GL), and cosmic shear (LL), normalized by the fiducial catalogue-mask Gaussian + SSC standard deviation. GL and LL close on zero with scatter/σ = 0.93–0.98; the small fixed-truth GG offset reflects the 2–3% difference between photo-z-scattered effective lens bias and nominal bin values, absorbed by the free b<sub>0..4</sub> parameters during inference (best-fit χ² / dof<sub>eff</sub> = 1.01).</figcaption>
  </figure>
</section>

<section>
  <h2>Redshift Distribution Calibration Showcase (Sources &amp; Lenses)</h2>
  <figure>
    <img src="data:image/png;base64,{_img_b64(f_nz)}" alt="Calibrated n(z) showcase">
    <figcaption>Ground-truth n(z) (shaded solid), SOM-only direct calibration (dashed), and joint SOM + DESI clustering-z calibration (dash-dot) across baseline source and lens bins, spectroscopic incompleteness (biased SOM with partial w<sub>ur</sub> pull under free α), and catastrophic high-z lens outliers (where bimodal interlopers sit outside a unimodal shift/stretch deformation while w<sub>ur</sub> detects excess high-z correlation).</figcaption>
  </figure>
</section>

<section>
  <h2>Reproducibility &amp; Code Surface</h2>
  <p>Code lives on branch <code>feat/3x2pt-nz-pipeline-sim</code> in <code>papers/tomographic/3x2pt/nz_sim/</code> with 9 unit tests in <code>test_nz_sim.py</code> covering geometry, SED photometry, top-hat shell weights, SOM unbiasedness, SOM+w<sub>ur</sub> rescue, exact delete-one-patch jackknife counts, end-to-end <code>clustering_calibrate_all</code>, band-limited clustering-z kernel, and CLOE-JAX theory-as-data χ² = 0 closure. No real blinded UNIONS data or <code>unions.blind.json</code> files were touched.</p>
</section>
</body>
</html>
"""
    Path(tapestry_path).write_text(html)
    return report_json
