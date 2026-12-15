#!/usr/bin/env python3
"""Held-out spec-z benchmark: retrained 8-band frostz (UNIONS ugrizz2 + unWISE W1/W2)
vs ugrizz2-only (p3_deep_akl_mix50) across z = 0.4 - 1.4.

Evaluates strictly on held-out spatial validation cells (split == 'val', use == True):
  1. Matched-population comparison on identical galaxies in fixed z_true shells
     (all val, unbiased deep fields, DESI DR1 LRG, DESI DR1 ELG, eBOSS/SDSS).
  2. Photo-z shell Pareto frontier (szn <= 0.015, 0.020, 0.025, 0.030) with clean
     chi2 / odds / unimodality gates: n_val, sigma_NMAD, bias, eta_0.10, eta_0.15,
     68% coverage, and yield gain vs ugrizz2-only.
  3. SPHEREx LSx v0.92 overlap check across z = 0.6 - 1.2.
  4. Learned NIR template correction diagnostics (a0(lam), g_b, alpha_b, s_b).

Outputs JSON summary and comparison figures to /project/6001537/cmurray/highz_frostz_unwise/.
"""
from __future__ import annotations

import json
from pathlib import Path

import fitsio
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ZSED_ROOT = Path("/project/6001537/cmurray/zsed_unions")
OUT_ROOT = Path("/project/6001537/cmurray/highz_frostz_unwise")
LSX_PARQUET = Path("/project/6001537/cmurray/spherex-allsky/release/LSx_v0.92/LSx_v0.92.parquet")
DESI_LRG = Path("/project/6001537/cmurray/spherex-allsky/truth/desi_dr1/LRG_full.dat.fits")
DESI_ELG_N = Path("/project/6001537/cdaley/desi-dr1/LSScats-v1.5/ELG_LOPnotqso_NGC_clustering.dat.fits")
DESI_ELG_S = Path("/project/6001537/cdaley/desi-dr1/LSScats-v1.5/ELG_LOPnotqso_SGC_clustering.dat.fits")

BANDS = ("u", "g", "r", "i", "z", "z2", "w1", "w2")
Z_BINS = [(0.4, 0.6), (0.6, 0.8), (0.8, 1.0), (1.0, 1.2), (1.2, 1.4)]


def radec_to_xyz(ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    r, d = np.radians(ra), np.radians(dec)
    c = np.cos(d)
    return np.column_stack((c * np.cos(r), c * np.sin(r), np.sin(d)))


def match_flag(ra_a: np.ndarray, dec_a: np.ndarray, ra_b: np.ndarray, dec_b: np.ndarray, arcsec: float = 1.5) -> np.ndarray:
    tree = cKDTree(radec_to_xyz(ra_b, dec_b))
    chord = 2.0 * np.sin(0.5 * np.radians(arcsec / 3600.0))
    dist, _ = tree.query(radec_to_xyz(ra_a, dec_a), distance_upper_bound=chord, workers=-1)
    return np.isfinite(dist)


def metrics(z_est: np.ndarray, z_true: np.ndarray, z16=None, z84=None) -> dict:
    ok = np.isfinite(z_est) & np.isfinite(z_true)
    z_est, z_true = z_est[ok], z_true[ok]
    n = int(len(z_est))
    if n < 20:
        return {"n": n}
    dz = (z_est - z_true) / (1.0 + z_true)
    med = float(np.median(dz))
    nmad = float(1.4826 * np.median(np.abs(dz - med)))
    out = {
        "n": n,
        "sigma_nmad": round(nmad, 5),
        "bias": round(med, 5),
        "eta_010": round(float(np.mean(np.abs(dz) > 0.10)), 5),
        "eta_015": round(float(np.mean(np.abs(dz) > 0.15)), 5),
    }
    if z16 is not None and z84 is not None:
        out["cov68"] = round(float(np.mean((z16[ok] <= z_true) & (z_true <= z84[ok]))), 4)
    return out


def main() -> None:
    print("=== Loading spec_unwise.npz and held-out fits ===", flush=True)
    spec = np.load(OUT_ROOT / "data" / "spec_unwise.npz", allow_pickle=False)
    val_idx = np.flatnonzero((spec["split"] == "val") & spec["use"])

    # Load retrained 8-band mix50 fit on val
    fit_8b = pd.read_parquet(OUT_ROOT / "bank" / "p3_deep_unwise" / "fits" / "spec_unwise_learnt_mix50.parquet")
    fit_8b = fit_8b.set_index("row").reindex(val_idx).reset_index()

    # Load stored 6-band production baseline (p3_deep_akl_mix50)
    fit_6b_path = ZSED_ROOT / "bank" / "p3_deep_akl" / "fits" / "spec_learnt_mix50.parquet"
    fit_6b = pd.read_parquet(fit_6b_path).set_index("row").reindex(val_idx).reset_index()

    # Also load optical-only evaluation of the 8-band model if present
    fit_opt_path = OUT_ROOT / "bank" / "p3_deep_unwise" / "fits" / "spec_unwise_learnt_mix50_optonly.parquet"
    fit_opt = pd.read_parquet(fit_opt_path).set_index("row").reindex(val_idx).reset_index() if fit_opt_path.exists() else None

    zt = spec["z_true"][val_idx].astype(float)
    ra = spec["ra"][val_idx].astype(float)
    dec = spec["dec"][val_idx].astype(float)
    pop = spec["pop"][val_idx]
    survey = spec["survey"][val_idx]
    has_w1 = fit_8b["has_w1"].to_numpy(dtype=bool)
    has_w2 = fit_8b["has_w2"].to_numpy(dtype=bool)
    nb_opt = fit_8b["nband_opt"].to_numpy()

    # Tag DESI LRG, DESI ELG, and SPHEREx LSx v0.92 overlap
    print("Cross-matching val to DESI LRG, DESI ELG, and LSx v0.92...", flush=True)
    is_lrg = np.zeros(len(val_idx), dtype=bool)
    if DESI_LRG.exists():
        d = fitsio.read(str(DESI_LRG), columns=["RA", "DEC"])
        is_lrg = match_flag(ra, dec, d["RA"], d["DEC"], 1.5)
    is_elg = np.zeros(len(val_idx), dtype=bool)
    elg_ras, elg_decs = [], []
    for ep in (DESI_ELG_N, DESI_ELG_S):
        if ep.exists():
            d = fitsio.read(str(ep), columns=["RA", "DEC"])
            elg_ras.append(d["RA"]); elg_decs.append(d["DEC"])
    if elg_ras:
        is_elg = match_flag(ra, dec, np.concatenate(elg_ras), np.concatenate(elg_decs), 1.5)

    in_lsx = np.zeros(len(val_idx), dtype=bool)
    if LSX_PARQUET.exists():
        lsx = pd.read_parquet(LSX_PARQUET, columns=["ra", "dec"])
        m_n = lsx["dec"].to_numpy() >= 28.5
        in_lsx = match_flag(ra, dec, lsx["ra"].to_numpy()[m_n], lsx["dec"].to_numpy()[m_n], 1.5)

    # Derived quantities
    szn_8b = (fit_8b["z84"].to_numpy() - fit_8b["z16"].to_numpy()) / (2.0 * (1.0 + fit_8b["z50"].to_numpy()))
    uni_8b = np.abs(fit_8b["z_ml"].to_numpy() - fit_8b["z50"].to_numpy()) / (1.0 + fit_8b["z50"].to_numpy())
    chi2_8b = fit_8b["chi2_min"].to_numpy()
    odds_8b = fit_8b["odds"].to_numpy()
    z50_8b = fit_8b["z50"].to_numpy()
    fail_8b = fit_8b["fail"].to_numpy(dtype=bool)
    nb_8b = fit_8b["nband"].to_numpy()
    chi2_red_8b = chi2_8b / np.maximum(nb_8b - 2, 1)

    szn_6b = (fit_6b["z84"].to_numpy() - fit_6b["z16"].to_numpy()) / (2.0 * (1.0 + fit_6b["z50"].to_numpy()))
    uni_6b = np.abs(fit_6b["z_ml"].to_numpy() - fit_6b["z50"].to_numpy()) / (1.0 + fit_6b["z50"].to_numpy())
    chi2_6b = fit_6b["chi2_min"].to_numpy()
    odds_6b = fit_6b["odds"].to_numpy()
    z50_6b = fit_6b["z50"].to_numpy()
    fail_6b = fit_6b["fail"].to_numpy(dtype=bool)

    results = {
        "n_val_total": int(len(val_idx)),
        "wise_w1_frac_val": round(float(has_w1.mean()), 4),
        "wise_w2_frac_val": round(float(has_w2.mean()), 4),
        "fixed_ztrue_shells": {},
        "photoz_shell_pareto": {},
        "lsx_overlap_by_ztrue": {},
        "learned_params": {},
    }

    # 1. Matched-population comparison on IDENTICAL galaxies in fixed z_true shells
    base_ok = (~fail_8b) & (~fail_6b) & (nb_opt >= 5)
    subpops = {
        "all_5band": base_ok,
        "all_5band_with_w1": base_ok & has_w1,
        "deep_unbiased": base_ok & (pop == "deep"),
        "desi_lrg": base_ok & is_lrg,
        "desi_elg": base_ok & is_elg,
        "eboss_sdss": base_ok & np.isin(survey, ["SDSS_SPECOBJ_None", "SDSS_BHM_v6_2_1", "SDSS_QSO"]),
    }
    for pname, pmask in subpops.items():
        results["fixed_ztrue_shells"][pname] = {}
        for zlo, zhi in Z_BINS:
            m = pmask & (zt >= zlo) & (zt < zhi)
            bkey = f"{zlo:.1f}-{zhi:.1f}"
            entry = {
                "ugrizz2_only": metrics(z50_6b[m], zt[m], fit_6b["z16"].to_numpy()[m], fit_6b["z84"].to_numpy()[m]),
                "ugrizz2_unwise": metrics(z50_8b[m], zt[m], fit_8b["z16"].to_numpy()[m], fit_8b["z84"].to_numpy()[m]),
                "has_w1_frac": round(float(has_w1[m].mean()), 4) if m.sum() > 0 else 0.0,
            }
            if fit_opt is not None:
                entry["retrained_optonly"] = metrics(fit_opt["z50"].to_numpy()[m], zt[m])
            results["fixed_ztrue_shells"][pname][bkey] = entry

    # 2. SPHEREx LSx v0.92 overlap across z_true bins
    for zlo, zhi in Z_BINS:
        m = base_ok & (zt >= zlo) & (zt < zhi)
        results["lsx_overlap_by_ztrue"][f"{zlo:.1f}-{zhi:.1f}"] = {
            "n_val": int(m.sum()),
            "n_in_lsx": int((m & in_lsx).sum()),
            "frac_in_lsx": round(float(in_lsx[m].mean()), 5) if m.sum() else 0.0,
        }

    # 3. Photo-z shell Pareto frontier (clean gate: chi2_min < 12.5 for 8-band vs < 9.5 for 6-band, odds >= 0.90, unimod < 0.02, nb_opt >= 5)
    # Note: 8-band has +2 dof over 6-band; chi2_min < 12.5 corresponds to ~chi2_red < 2.1 (matching 9.5/4 = 2.375)
    clean_6b = (~fail_6b) & (nb_opt >= 5) & (chi2_6b < 9.5) & (odds_6b >= 0.90) & (uni_6b < 0.02)
    clean_8b = (~fail_8b) & (nb_opt >= 5) & (chi2_8b < 12.5) & (odds_8b >= 0.90) & (uni_8b < 0.02)
    clean_8b_w1 = clean_8b & has_w1

    for sz_cut in (0.015, 0.020, 0.025, 0.030):
        ckey = f"szn<={sz_cut:.3f}"
        results["photoz_shell_pareto"][ckey] = {}
        for zlo, zhi in Z_BINS:
            bkey = f"{zlo:.1f}-{zhi:.1f}"
            m6 = clean_6b & (szn_6b <= sz_cut) & (z50_6b >= zlo) & (z50_6b < zhi)
            m8 = clean_8b & (szn_8b <= sz_cut) & (z50_8b >= zlo) & (z50_8b < zhi)
            m8w = clean_8b_w1 & (szn_8b <= sz_cut) & (z50_8b >= zlo) & (z50_8b < zhi)
            m6_d = m6 & (pop == "deep")
            m8_d = m8 & (pop == "deep")
            results["photoz_shell_pareto"][ckey][bkey] = {
                "ugrizz2_only": metrics(z50_6b[m6], zt[m6], fit_6b["z16"].to_numpy()[m6], fit_6b["z84"].to_numpy()[m6]),
                "ugrizz2_unwise": metrics(z50_8b[m8], zt[m8], fit_8b["z16"].to_numpy()[m8], fit_8b["z84"].to_numpy()[m8]),
                "ugrizz2_unwise_hasW1": metrics(z50_8b[m8w], zt[m8w], fit_8b["z16"].to_numpy()[m8w], fit_8b["z84"].to_numpy()[m8w]),
                "ugrizz2_only_deep": metrics(z50_6b[m6_d], zt[m6_d]),
                "ugrizz2_unwise_deep": metrics(z50_8b[m8_d], zt[m8_d]),
                "yield_ratio_8b_over_6b": round(float(m8.sum() / max(m6.sum(), 1)), 3),
            }

    # 4. Learned NIR template & band parameters
    p8 = np.load(OUT_ROOT / "bank" / "p3_deep_unwise" / "params.npz")
    results["learned_params"] = {
        "bands": list(BANDS),
        "zero_point_g": [round(float(x), 4) for x in np.exp(p8["g"])],
        "err_scale_alpha": [round(float(x), 4) for x in np.exp(p8["lnalpha"])],
        "err_floor_sig": [round(float(x), 4) for x in np.exp(p8["lnsig"])],
        "a0_rms_opt_lt1p2": round(float(np.std(p8["a0"][:52])), 4),
        "a0_rms_nir_gt1p2": round(float(np.std(p8["a0"][52:])), 4),
        "ak_rms_opt_lt1p2": round(float(np.std(p8["a"][:, :52])), 4),
        "ak_rms_nir_gt1p2": round(float(np.std(p8["a"][:, 52:])), 4),
    }

    out_json = OUT_ROOT / "products" / "specz_benchmark_unwise.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"Saved benchmark JSON -> {out_json}", flush=True)

    # Print headline table
    print("\n=== HEADLINE PHOTO-Z PARETO (szn <= 0.020 & <= 0.025) ===")
    for sz_cut in (0.015, 0.020, 0.025):
        print(f"\n--- {sz_cut:.3f} ---")
        for zlo, zhi in Z_BINS:
            bkey = f"{zlo:.1f}-{zhi:.1f}"
            d = results["photoz_shell_pareto"][f"szn<={sz_cut:.3f}"][bkey]
            r6, r8 = d["ugrizz2_only"], d["ugrizz2_unwise"]
            print(
                f"  z={bkey} | 6b: N={r6['n']:6d}, sig={r6.get('sigma_nmad', np.nan):.4f}, bias={r6.get('bias', np.nan):+.4f}, eta10={r6.get('eta_010', np.nan)*100:4.2f}% "
                f"|| 8b: N={r8['n']:6d} ({d['yield_ratio_8b_over_6b']:.2f}x), sig={r8.get('sigma_nmad', np.nan):.4f}, bias={r8.get('bias', np.nan):+.4f}, eta10={r8.get('eta_010', np.nan)*100:4.2f}%"
            )

    # Generate comparison figure
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), dpi=150)
    z_mids = [0.5 * (a + b) for a, b in Z_BINS]

    # Panel A: sigma_NMAD vs z_true on identical held-out galaxies (all_5band_with_w1, deep_unbiased, desi_lrg)
    ax = axes[0, 0]
    for label, key, ls, col in [
        ("All 5-band+W1", "all_5band_with_w1", "-", "#1f77b4"),
        ("Deep unbiased", "deep_unbiased", "--", "#2ca02c"),
        ("DESI LRG", "desi_lrg", ":", "#d62728"),
    ]:
        s6 = [results["fixed_ztrue_shells"][key][f"{a:.1f}-{b:.1f}"]["ugrizz2_only"].get("sigma_nmad", np.nan) for a, b in Z_BINS]
        s8 = [results["fixed_ztrue_shells"][key][f"{a:.1f}-{b:.1f}"]["ugrizz2_unwise"].get("sigma_nmad", np.nan) for a, b in Z_BINS]
        ax.plot(z_mids, s6, marker="o", ls=ls, color=col, alpha=0.45, label=f"{label} (ugrizz2)")
        ax.plot(z_mids, s8, marker="s", ls=ls, color=col, lw=2.2, label=f"{label} (+W1/W2)")
    ax.set_xlabel("True redshift $z_{\\rm spec}$")
    ax.set_ylabel("$\\sigma_{\\rm NMAD}$ (untrimmed fixed population)")
    ax.set_title("Matched-population precision: ugrizz2 vs +unWISE W1/W2")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.25)

    # Panel B: Clean sample yield gain & sigma_NMAD for szn <= 0.020 and 0.025
    ax = axes[0, 1]
    for sz_cut, col, mk in [(0.015, "#9467bd", "^"), (0.020, "#1f77b4", "s"), (0.025, "#ff7f0e", "o")]:
        ck = f"szn<={sz_cut:.3f}"
        s6 = [results["photoz_shell_pareto"][ck][f"{a:.1f}-{b:.1f}"]["ugrizz2_only"].get("sigma_nmad", np.nan) for a, b in Z_BINS]
        s8 = [results["photoz_shell_pareto"][ck][f"{a:.1f}-{b:.1f}"]["ugrizz2_unwise"].get("sigma_nmad", np.nan) for a, b in Z_BINS]
        ax.plot(z_mids, s6, marker=mk, ls="--", color=col, alpha=0.45)
        ax.plot(z_mids, s8, marker=mk, ls="-", color=col, lw=2.2, label=f"szn <= {sz_cut:.3f} (+W1/W2)")
    ax.axhline(0.01, color="k", ls=":", lw=1, label="$\\sigma_{\\rm NMAD} = 0.01$")
    ax.set_xlabel("Photo-z bin centre $z_{50}$")
    ax.set_ylabel("Held-out $\\sigma_{\\rm NMAD}$")
    ax.set_title("Clean high-z sample precision (dashed: ugrizz2-only)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    # Panel C: Yield boost (8b / 6b) across z bins
    ax = axes[1, 0]
    w = 0.045
    for i, (sz_cut, col) in enumerate([(0.015, "#9467bd"), (0.020, "#1f77b4"), (0.025, "#ff7f0e")]):
        ck = f"szn<={sz_cut:.3f}"
        yr = [results["photoz_shell_pareto"][ck][f"{a:.1f}-{b:.1f}"]["yield_ratio_8b_over_6b"] for a, b in Z_BINS]
        ax.bar([zm + (i - 1) * w for zm in z_mids], yr, width=w, color=col, label=f"szn <= {sz_cut:.3f}")
    ax.axhline(1.0, color="k", ls="--", lw=1)
    ax.set_xlabel("Photo-z bin centre $z_{50}$")
    ax.set_ylabel("Held-out yield ratio $N_{\\rm 8b} / N_{\\rm 6b}$")
    ax.set_title("High-z clean-sample yield gain from adding unWISE W1/W2")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25, axis="y")

    # Panel D: Learned global template correction a0(lambda) across 0.09 - 5.5 um
    ax = axes[1, 1]
    knots = np.exp(np.arange(np.log(0.0912), np.log(5.5) + 0.05, 0.05))[:len(p8["a0"])]
    ax.plot(knots, np.exp(p8["a0"]), color="#1f77b4", lw=2.2, label="Global $e^{a_0(\\lambda)}$")
    a_p16 = np.percentile(np.exp(p8["a"] + p8["a0"][None, :]), 16, axis=0)
    a_p84 = np.percentile(np.exp(p8["a"] + p8["a0"][None, :]), 84, axis=0)
    ax.fill_between(knots, a_p16, a_p84, color="#1f77b4", alpha=0.2, label="Template 16–84% spread")
    ax.axvline(1.2, color="#d62728", ls="--", lw=1.2, label="Old optical cutoff (1.2 $\\mu$m)")
    ax.axhline(1.0, color="k", ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("Rest-frame wavelength $\\lambda_{\\rm rest}$ [$\\mu$m]")
    ax.set_ylabel("Learned multiplicative SED correction")
    ax.set_title("Jointly learned rest-frame SED corrections (0.09–5.5 $\\mu$m)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    out_fig = OUT_ROOT / "figures" / "specz_benchmark_unwise.png"
    fig.savefig(out_fig)
    plt.close(fig)
    print(f"Saved benchmark figure -> {out_fig}", flush=True)


if __name__ == "__main__":
    main()
