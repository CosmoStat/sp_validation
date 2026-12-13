#!/usr/bin/env python
"""River 2: Quantitative reconnaissance of UNIONS frostz + LSx 'Better-than-MagLim' lens selections.

Evaluates:
  1. Held-out spectroscopic validation (spec.npz val split + frostz p2_sup_akm & p3_deep_akm vs BPZ Z_B):
     - Both ALL held-out spectra (DESI + SDSS + deep + other) and DEEP-FIELD ONLY (unbiased faint draw).
     - Exact MagLim cut (17.5 < i < 4*z + 18) for BPZ vs frostz.
     - Pareto trade-off curve sweeping frostz PDF-width cut sigma_z_norm = (z84 - z16) / (2*(1+z50)) <= tau
       and magnitude limits (i < 4z+18, i < 22.0, i < 22.5, r < 22.5).
  2. Wide-field number density n_bar [arcmin^-2] from phot.npz + phot_learnt.parquet (300k random draw
     from the 191,016,178 UNIONS bound-9 footprint, Area = 4861 deg^2).
  3. Tomographic bin purity, true-z spread, and leakage for 6 MagLim-style bins vs 10 finer frostz bins.
  4. UNIONS x LSx (matched.parquet, 7.13M rows + LSx_v0.92_nz_r2.csv) synergy: LSx ultra-sharp low-z
     (r < 20.5, 0.05 < z < 0.55) paired with UNIONS frostz deep lenses (0.40 < z < 1.05).

Strictly framed for 3x2pt lens selection and catalogue understanding (respecting Bochum's cosmic-shear lane).
"""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ZSED_ROOT = Path("/project/6001537/cmurray/zsed_unions")
LSX_MATCHED = Path("/project/6001537/cmurray/zsed_vs_bpz/products/matched.parquet")
LSX_NZ = Path(
    "/project/6001537/cmurray/spherex-allsky/release/LSx_v0.92/LSx_v0.92_nz_r2.csv"
)
OUT_DIR = Path("/project/6001537/cmurray/holiday_watershed/river2")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

# UNIONS v2 bound-9 catalogue totals (from build_phot.py & v2 all-tiles footprint)
N_BOUND9_TOTAL = 191_016_178
AREA_UNIONS_DEG2 = 4861.0
ARCMIN2_PER_DEG2 = 3600.0

# Published DES Y3 MagLim fiducial 4-bin + 2 high-z bin benchmarks (Porredon et al. 2021, 2022)
DES_Y3_MAGLIM = {
    "edges": [0.20, 0.40, 0.55, 0.70, 0.85, 0.95, 1.05],
    "n_bar_arcmin2": [0.150, 0.107, 0.087, 0.146, 0.106, 0.100],
    "total_4bin_n_bar": 0.490,
    "total_6bin_n_bar": 0.696,
    "typical_sigma68_over_1pz": 0.028,
    "source": "Porredon et al. 2021 (PRD 103, 043503) & 2022 (PRD 106, 103530); DES Y3 MagLim i < 4*z + 18, i > 17.5",
}


def flux_to_mag(f, ok):
    with np.errstate(divide="ignore", invalid="ignore"):
        m = np.where(ok & (f > 0), 23.9 - 2.5 * np.log10(np.maximum(f, 1e-30)), np.nan)
    return m


def photoz_metrics(z_est, z_true, fail=None):
    ok = np.isfinite(z_est) & np.isfinite(z_true)
    if fail is not None:
        ok = ok & (~fail)
    n = int(len(z_true))
    if n < 20 or ok.sum() < 20:
        return dict(n=n, n_ok=int(ok.sum()))
    dz = (z_est - z_true) / (1.0 + z_true)
    d = dz[ok]
    med = float(np.median(d))
    nmad = float(1.4826 * np.median(np.abs(d - med)))
    sig68 = float(0.5 * (np.percentile(d, 84) - np.percentile(d, 16)))
    eta10 = float(np.mean(~ok | (np.abs(np.nan_to_num(dz, nan=9.0)) > 0.10)))
    eta15 = float(np.mean(~ok | (np.abs(np.nan_to_num(dz, nan=9.0)) > 0.15)))
    mean_dz = float(np.mean(np.clip(d, -0.5, 0.5)))
    return dict(
        n=n,
        n_ok=int(ok.sum()),
        sigma_nmad=round(nmad, 5),
        sigma_68=round(sig68, 5),
        median_dz=round(med, 5),
        mean_dz=round(mean_dz, 5),
        eta_0p10=round(eta10, 5),
        eta_0p15=round(eta15, 5),
    )


def main():
    print("Loading spec.npz + frostz fits...", flush=True)
    spec = np.load(ZSED_ROOT / "data" / "spec.npz", allow_pickle=True)
    zt_all = spec["z_true"].astype(float)
    f_all = spec["f"].astype(float)
    ok_all = spec["ok"].astype(bool)
    zb_all = spec["Z_B"].astype(float)
    odds_bpz_all = spec["ODDS"].astype(float)
    pop_all = spec["pop"].astype(str)

    # Exact held-out validation base mask matching score.py
    base = (
        (spec["split"] == "val")
        & np.isin(pop_all, ("desi", "deep", "other"))
        & (zt_all >= 0.01)
        & (zt_all < 3.0)
        & (ok_all.sum(1) >= 3)
        & (zb_all > 0)
        & (spec["mask_flag"] == 0)
        & (spec["survey"] != "none")
    )
    rows = np.flatnonzero(base)
    zt = zt_all[rows]
    pop = pop_all[rows]
    zb = zb_all[rows]
    odds_bpz_all[rows]
    # BANDS = ("u", "g", "r", "i", "z", "z2") -> r=2, i=3
    mag_r = flux_to_mag(f_all[rows, 2], ok_all[rows, 2])
    mag_i = flux_to_mag(f_all[rows, 3], ok_all[rows, 3])
    # Fallback to r if i is missing for r-band cuts, keep strict mag_i for MagLim i-band cut
    has_i = np.isfinite(mag_i)
    has_r = np.isfinite(mag_r)

    fits = {}
    for tag in ("p2_sup_akm", "p3_deep_akm", "p3_deep_akl"):
        df = (
            pd.read_parquet(ZSED_ROOT / "bank" / tag / "fits" / "spec_learnt.parquet")
            .set_index("row")
            .reindex(rows)
        )
        z50 = df["z50"].to_numpy(float)
        z16 = df["z16"].to_numpy(float)
        z84 = df["z84"].to_numpy(float)
        odds = df["odds"].to_numpy(float)
        fail = df["fail"].fillna(True).to_numpy(bool) | (~np.isfinite(z50))
        sig_norm = (z84 - z16) / (2.0 * (1.0 + np.maximum(z50, 0.0)))
        fits[tag] = dict(
            z50=z50, z16=z16, z84=z84, odds=odds, fail=fail, sig_norm=sig_norm
        )

    print(
        "Loading phot.npz + phot_learnt.parquet for wide-field number densities...",
        flush=True,
    )
    phot = np.load(ZSED_ROOT / "data" / "phot.npz", allow_pickle=True)
    ph_fits = {}
    ph_rows = None
    for tag in ("p2_sup_akm", "p3_deep_akm", "p3_deep_akl"):
        dfp = pd.read_parquet(
            ZSED_ROOT / "bank" / tag / "fits" / "phot_learnt.parquet"
        ).sort_values("row")
        if ph_rows is None:
            ph_rows = dfp["row"].to_numpy(int)
        else:
            dfp = dfp.set_index("row").reindex(ph_rows)
        z50 = dfp["z50"].to_numpy(float)
        z16 = dfp["z16"].to_numpy(float)
        z84 = dfp["z84"].to_numpy(float)
        odds = dfp["odds"].to_numpy(float)
        fail = dfp["fail"].fillna(True).to_numpy(bool) | (~np.isfinite(z50))
        sig_norm = (z84 - z16) / (2.0 * (1.0 + np.maximum(z50, 0.0)))
        ph_fits[tag] = dict(
            z50=z50, z16=z16, z84=z84, odds=odds, fail=fail, sig_norm=sig_norm
        )

    n_phot_sample = len(ph_rows)
    ph_zb = phot["Z_B"][ph_rows].astype(float)
    ph_f = phot["f"][ph_rows].astype(float)
    ph_ok = phot["ok"][ph_rows].astype(bool)
    ph_mag_r = flux_to_mag(ph_f[:, 2], ph_ok[:, 2])
    ph_mag_i = flux_to_mag(ph_f[:, 3], ph_ok[:, 3])
    ph_has_i = np.isfinite(ph_mag_i)
    ph_has_r = np.isfinite(ph_mag_r)

    # Wide-field density conversion: fraction of phot.npz sample -> arcmin^-2
    # phot.npz is a uniform random draw of 300k objects from bound-9 (191,016,178 objects over 4,861 deg^2).
    density_scale = (N_BOUND9_TOTAL / float(n_phot_sample)) / (
        AREA_UNIONS_DEG2 * ARCMIN2_PER_DEG2
    )

    results = {
        "meta": {
            "n_spec_val": int(len(rows)),
            "n_spec_val_deep": int((pop == "deep").sum()),
            "n_spec_val_desi": int((pop == "desi").sum()),
            "n_spec_val_other": int((pop == "other").sum()),
            "n_phot_sample": int(n_phot_sample),
            "n_bound9_total": N_BOUND9_TOTAL,
            "area_unions_deg2": AREA_UNIONS_DEG2,
            "raw_bound9_density_arcmin2": round(
                N_BOUND9_TOTAL / (AREA_UNIONS_DEG2 * ARCMIN2_PER_DEG2), 3
            ),
        },
        "des_y3_maglim_reference": DES_Y3_MAGLIM,
        "selections_summary": {},
        "pareto_sweep_frostz": [],
        "tomographic_6bin_comparison": {},
        "tomographic_10bin_frostz": [],
        "prior_sensitivity_p2_vs_p3": {},
        "lsx_synergy": {},
    }

    # --- 1. Head-to-head named selections on 0.20 <= z_phot < 1.05 ---
    f_p2 = fits["p2_sup_akm"]
    p_p2 = ph_fits["p2_sup_akm"]

    named_specs = [
        (
            "BPZ_MagLim",
            "UNIONS BPZ with DES MagLim cut (17.5 < i < 4*Z_B + 18, 0.20 <= Z_B < 1.05)",
            zb,
            np.zeros(len(rows), bool),
            has_i
            & (mag_i > 17.5)
            & (mag_i < 4.0 * zb + 18.0)
            & (zb >= 0.20)
            & (zb < 1.05),
            ph_has_i
            & (ph_mag_i > 17.5)
            & (ph_mag_i < 4.0 * ph_zb + 18.0)
            & (ph_zb >= 0.20)
            & (ph_zb < 1.05),
        ),
        (
            "frostz_MagLim",
            "UNIONS frostz (p2_sup_akm) with DES MagLim cut (17.5 < i < 4*z50 + 18, 0.20 <= z50 < 1.05)",
            f_p2["z50"],
            f_p2["fail"],
            has_i
            & (~f_p2["fail"])
            & (mag_i > 17.5)
            & (mag_i < 4.0 * f_p2["z50"] + 18.0)
            & (f_p2["z50"] >= 0.20)
            & (f_p2["z50"] < 1.05),
            ph_has_i
            & (~p_p2["fail"])
            & (ph_mag_i > 17.5)
            & (ph_mag_i < 4.0 * p_p2["z50"] + 18.0)
            & (p_p2["z50"] >= 0.20)
            & (p_p2["z50"] < 1.05),
        ),
        (
            "frostz_MagLim_sig0p035",
            "frostz MagLim + PDF-width cut sigma_z/(1+z) <= 0.035",
            f_p2["z50"],
            f_p2["fail"],
            has_i
            & (~f_p2["fail"])
            & (mag_i > 17.5)
            & (mag_i < 4.0 * f_p2["z50"] + 18.0)
            & (f_p2["z50"] >= 0.20)
            & (f_p2["z50"] < 1.05)
            & (f_p2["sig_norm"] <= 0.035),
            ph_has_i
            & (~p_p2["fail"])
            & (ph_mag_i > 17.5)
            & (ph_mag_i < 4.0 * p_p2["z50"] + 18.0)
            & (p_p2["z50"] >= 0.20)
            & (p_p2["z50"] < 1.05)
            & (p_p2["sig_norm"] <= 0.035),
        ),
        (
            "frostz_MagLim_sig0p025",
            "frostz MagLim + strict PDF-width cut sigma_z/(1+z) <= 0.025",
            f_p2["z50"],
            f_p2["fail"],
            has_i
            & (~f_p2["fail"])
            & (mag_i > 17.5)
            & (mag_i < 4.0 * f_p2["z50"] + 18.0)
            & (f_p2["z50"] >= 0.20)
            & (f_p2["z50"] < 1.05)
            & (f_p2["sig_norm"] <= 0.025),
            ph_has_i
            & (~p_p2["fail"])
            & (ph_mag_i > 17.5)
            & (ph_mag_i < 4.0 * p_p2["z50"] + 18.0)
            & (p_p2["z50"] >= 0.20)
            & (p_p2["z50"] < 1.05)
            & (p_p2["sig_norm"] <= 0.025),
        ),
        (
            "frostz_DeepOpt_i22p5_sig0p035",
            "frostz deeper-than-MagLim: 17.5 < i < 22.5, sigma_z/(1+z) <= 0.035, odds >= 0.7, 0.20 <= z50 < 1.05",
            f_p2["z50"],
            f_p2["fail"],
            has_i
            & (~f_p2["fail"])
            & (mag_i > 17.5)
            & (mag_i < 22.5)
            & (f_p2["sig_norm"] <= 0.035)
            & (f_p2["odds"] >= 0.7)
            & (f_p2["z50"] >= 0.20)
            & (f_p2["z50"] < 1.05),
            ph_has_i
            & (~p_p2["fail"])
            & (ph_mag_i > 17.5)
            & (ph_mag_i < 22.5)
            & (p_p2["sig_norm"] <= 0.035)
            & (p_p2["odds"] >= 0.7)
            & (p_p2["z50"] >= 0.20)
            & (p_p2["z50"] < 1.05),
        ),
        (
            "frostz_DeepOpt_i22p5_sig0p045",
            "frostz deeper-than-MagLim: 17.5 < i < 22.5, sigma_z/(1+z) <= 0.045, odds >= 0.6, 0.20 <= z50 < 1.05",
            f_p2["z50"],
            f_p2["fail"],
            has_i
            & (~f_p2["fail"])
            & (mag_i > 17.5)
            & (mag_i < 22.5)
            & (f_p2["sig_norm"] <= 0.045)
            & (f_p2["odds"] >= 0.6)
            & (f_p2["z50"] >= 0.20)
            & (f_p2["z50"] < 1.05),
            ph_has_i
            & (~p_p2["fail"])
            & (ph_mag_i > 17.5)
            & (ph_mag_i < 22.5)
            & (p_p2["sig_norm"] <= 0.045)
            & (p_p2["odds"] >= 0.6)
            & (p_p2["z50"] >= 0.20)
            & (p_p2["z50"] < 1.05),
        ),
    ]

    for name, desc, z_est, fail, m_spec, m_phot in named_specs:
        n_bar = float(m_phot.sum() * density_scale)
        m_deep = m_spec & (pop == "deep")
        entry = {
            "description": desc,
            "n_bar_arcmin2": round(n_bar, 4),
            "frac_of_bound9": round(float(m_phot.mean()), 5),
            "all_val": photoz_metrics(z_est[m_spec], zt[m_spec], fail[m_spec]),
            "deep_val": photoz_metrics(z_est[m_deep], zt[m_deep], fail[m_deep]),
        }
        results["selections_summary"][name] = entry
        print(
            f"{name:30s}: n_bar={n_bar:.3f}/arcmin2 | all_val sig={entry['all_val'].get('sigma_nmad')} eta15={entry['all_val'].get('eta_0p15')} "
            f"| deep_val sig={entry['deep_val'].get('sigma_nmad')} eta15={entry['deep_val'].get('eta_0p15')}"
        )

    # --- 2. Continuous Pareto sweep over PDF-width threshold tau for 2 magnitude families ---
    taus = [0.015, 0.020, 0.025, 0.030, 0.035, 0.040, 0.045, 0.055, 0.070, 0.100, 1.0]
    for fam_name, m_sp_base, m_ph_base in [
        (
            "maglim_line",
            has_i
            & (~f_p2["fail"])
            & (mag_i > 17.5)
            & (mag_i < 4.0 * f_p2["z50"] + 18.0)
            & (f_p2["z50"] >= 0.20)
            & (f_p2["z50"] < 1.05),
            ph_has_i
            & (~p_p2["fail"])
            & (ph_mag_i > 17.5)
            & (ph_mag_i < 4.0 * p_p2["z50"] + 18.0)
            & (p_p2["z50"] >= 0.20)
            & (p_p2["z50"] < 1.05),
        ),
        (
            "i_lt_22p5",
            has_i
            & (~f_p2["fail"])
            & (mag_i > 17.5)
            & (mag_i < 22.5)
            & (f_p2["z50"] >= 0.20)
            & (f_p2["z50"] < 1.05),
            ph_has_i
            & (~p_p2["fail"])
            & (ph_mag_i > 17.5)
            & (ph_mag_i < 22.5)
            & (p_p2["z50"] >= 0.20)
            & (p_p2["z50"] < 1.05),
        ),
        (
            "r_lt_22p5",
            has_r
            & (~f_p2["fail"])
            & (mag_r > 17.5)
            & (mag_r < 22.5)
            & (f_p2["z50"] >= 0.20)
            & (f_p2["z50"] < 1.05),
            ph_has_r
            & (~p_p2["fail"])
            & (ph_mag_r > 17.5)
            & (ph_mag_r < 22.5)
            & (p_p2["z50"] >= 0.20)
            & (p_p2["z50"] < 1.05),
        ),
    ]:
        for tau in taus:
            ms = m_sp_base & (f_p2["sig_norm"] <= tau)
            mp = m_ph_base & (p_p2["sig_norm"] <= tau)
            md = ms & (pop == "deep")
            results["pareto_sweep_frostz"].append(
                {
                    "family": fam_name,
                    "tau": tau,
                    "n_bar_arcmin2": round(float(mp.sum() * density_scale), 4),
                    "all_val": photoz_metrics(
                        f_p2["z50"][ms], zt[ms], f_p2["fail"][ms]
                    ),
                    "deep_val": photoz_metrics(
                        f_p2["z50"][md], zt[md], f_p2["fail"][md]
                    ),
                }
            )

    # --- 3. Per-bin tomographic breakdown on the 6 MagLim bins ---
    edges6 = DES_Y3_MAGLIM["edges"]
    for label, z_est, fail, m_spec, m_phot, z_ph in [
        (
            "BPZ_MagLim",
            zb,
            np.zeros(len(rows), bool),
            has_i & (mag_i > 17.5) & (mag_i < 4.0 * zb + 18.0),
            ph_has_i & (ph_mag_i > 17.5) & (ph_mag_i < 4.0 * ph_zb + 18.0),
            ph_zb,
        ),
        (
            "frostz_MagLim",
            f_p2["z50"],
            f_p2["fail"],
            has_i
            & (~f_p2["fail"])
            & (mag_i > 17.5)
            & (mag_i < 4.0 * f_p2["z50"] + 18.0),
            ph_has_i
            & (~p_p2["fail"])
            & (ph_mag_i > 17.5)
            & (ph_mag_i < 4.0 * p_p2["z50"] + 18.0),
            p_p2["z50"],
        ),
        (
            "frostz_DeepOpt_i22p5_sig0p035",
            f_p2["z50"],
            f_p2["fail"],
            has_i
            & (~f_p2["fail"])
            & (mag_i > 17.5)
            & (mag_i < 22.5)
            & (f_p2["sig_norm"] <= 0.035)
            & (f_p2["odds"] >= 0.7),
            ph_has_i
            & (~p_p2["fail"])
            & (ph_mag_i > 17.5)
            & (ph_mag_i < 22.5)
            & (p_p2["sig_norm"] <= 0.035)
            & (p_p2["odds"] >= 0.7),
            p_p2["z50"],
        ),
    ]:
        bins_out = []
        for b in range(len(edges6) - 1):
            zlo, zhi = edges6[b], edges6[b + 1]
            bs = m_spec & (z_est >= zlo) & (z_est < zhi)
            bd = bs & (pop == "deep")
            bp = m_phot & (z_ph >= zlo) & (z_ph < zhi)
            zt_b = zt[bs]
            zt_d = zt[bd]
            in_bin = (
                float(np.mean((zt_b >= zlo) & (zt_b < zhi))) if len(zt_b) else np.nan
            )
            in_bin_d = (
                float(np.mean((zt_d >= zlo) & (zt_d < zhi)))
                if len(zt_d) >= 20
                else np.nan
            )
            sig_zt = (
                float(0.5 * (np.percentile(zt_b, 84) - np.percentile(zt_b, 16)))
                if len(zt_b) >= 20
                else np.nan
            )
            sig_zt_d = (
                float(0.5 * (np.percentile(zt_d, 84) - np.percentile(zt_d, 16)))
                if len(zt_d) >= 20
                else np.nan
            )
            bins_out.append(
                {
                    "bin": b + 1,
                    "z_edges": [zlo, zhi],
                    "n_bar_arcmin2": round(float(bp.sum() * density_scale), 4),
                    "des_y3_n_bar": DES_Y3_MAGLIM["n_bar_arcmin2"][b],
                    "mean_z_true_all": round(float(np.mean(zt_b)), 4)
                    if len(zt_b)
                    else None,
                    "sig68_z_true_all": round(sig_zt, 4)
                    if np.isfinite(sig_zt)
                    else None,
                    "in_bin_frac_all": round(in_bin, 4)
                    if np.isfinite(in_bin)
                    else None,
                    "sig68_z_true_deep": round(sig_zt_d, 4)
                    if np.isfinite(sig_zt_d)
                    else None,
                    "in_bin_frac_deep": round(in_bin_d, 4)
                    if np.isfinite(in_bin_d)
                    else None,
                    "all_val": photoz_metrics(z_est[bs], zt_b, fail[bs]),
                    "deep_val": photoz_metrics(z_est[bd], zt_d, fail[bd]),
                }
            )
        results["tomographic_6bin_comparison"][label] = bins_out

    # --- 4. Finer 10-bin tomography (dz = 0.08 from 0.20 to 1.00) on frostz DeepOpt ---
    edges10 = np.round(np.linspace(0.20, 1.00, 11), 2)
    m_sp_10 = (
        has_i
        & (~f_p2["fail"])
        & (mag_i > 17.5)
        & (mag_i < 22.5)
        & (f_p2["sig_norm"] <= 0.035)
        & (f_p2["odds"] >= 0.7)
    )
    m_ph_10 = (
        ph_has_i
        & (~p_p2["fail"])
        & (ph_mag_i > 17.5)
        & (ph_mag_i < 22.5)
        & (p_p2["sig_norm"] <= 0.035)
        & (p_p2["odds"] >= 0.7)
    )
    for b in range(10):
        zlo, zhi = float(edges10[b]), float(edges10[b + 1])
        bs = m_sp_10 & (f_p2["z50"] >= zlo) & (f_p2["z50"] < zhi)
        bp = m_ph_10 & (p_p2["z50"] >= zlo) & (p_p2["z50"] < zhi)
        zt_b = zt[bs]
        results["tomographic_10bin_frostz"].append(
            {
                "bin": b + 1,
                "z_edges": [zlo, zhi],
                "n_bar_arcmin2": round(float(bp.sum() * density_scale), 4),
                "mean_z_true": round(float(np.mean(zt_b)), 4) if len(zt_b) else None,
                "sig68_z_true": round(
                    float(0.5 * (np.percentile(zt_b, 84) - np.percentile(zt_b, 16))), 4
                )
                if len(zt_b) >= 20
                else None,
                "in_bin_frac": round(float(np.mean((zt_b >= zlo) & (zt_b < zhi))), 4)
                if len(zt_b)
                else None,
                "all_val": photoz_metrics(f_p2["z50"][bs], zt_b, f_p2["fail"][bs]),
            }
        )

    # --- 5. Prior sensitivity: p2_sup_akm vs p3_deep_akm vs p3_deep_akl on lens selection ---
    for tag in ("p2_sup_akm", "p3_deep_akm", "p3_deep_akl"):
        ft = fits[tag]
        pt = ph_fits[tag]
        ms = (
            has_i
            & (~ft["fail"])
            & (mag_i > 17.5)
            & (mag_i < 22.5)
            & (ft["sig_norm"] <= 0.035)
            & (ft["odds"] >= 0.7)
            & (ft["z50"] >= 0.20)
            & (ft["z50"] < 1.05)
        )
        mp = (
            ph_has_i
            & (~pt["fail"])
            & (ph_mag_i > 17.5)
            & (ph_mag_i < 22.5)
            & (pt["sig_norm"] <= 0.035)
            & (pt["odds"] >= 0.7)
            & (pt["z50"] >= 0.20)
            & (pt["z50"] < 1.05)
        )
        md = ms & (pop == "deep")
        results["prior_sensitivity_p2_vs_p3"][tag] = {
            "n_bar_arcmin2": round(float(mp.sum() * density_scale), 4),
            "all_val": photoz_metrics(ft["z50"][ms], zt[ms], ft["fail"][ms]),
            "deep_val": photoz_metrics(ft["z50"][md], zt[md], ft["fail"][md]),
        }

    # --- 6. LSx v0.92 x UNIONS matched synergy ---
    print("Summarizing UNIONS x LSx matched catalogue...", flush=True)
    lsx_cols = [
        "lsx_z_est",
        "lsx_sigma_z_norm",
        "lsx_zq_fit",
        "lsx_zq_sigma",
        "lsx_is_star_v4",
        "lsx_list",
        "lsx_mag_r",
        "Z_B",
    ]
    m_tbl = pq.read_table(LSX_MATCHED, columns=lsx_cols)
    lsx_z = m_tbl["lsx_z_est"].to_numpy()
    lsx_sig = m_tbl["lsx_sigma_z_norm"].to_numpy()
    lsx_qual = (
        m_tbl["lsx_zq_fit"].to_numpy().astype(bool)
        & m_tbl["lsx_zq_sigma"].to_numpy().astype(bool)
        & (~m_tbl["lsx_is_star_v4"].to_numpy().astype(bool))
        & np.isin(m_tbl["lsx_list"].to_numpy(), (0, 1, 4))
    )
    lsx_qual_055 = lsx_qual & (lsx_z >= 0.05) & (lsx_z < 0.55)
    lsx_qual_020_055 = lsx_qual & (lsx_z >= 0.20) & (lsx_z < 0.55)
    lsx_qual_055_105 = lsx_qual & (lsx_z >= 0.55) & (lsx_z < 1.05)
    results["lsx_synergy"] = {
        "n_matched_total": int(len(lsx_z)),
        "n_lsx_quality_total": int(lsx_qual.sum()),
        "n_lsx_quality_0p05_0p55": int(lsx_qual_055.sum()),
        "n_bar_lsx_quality_0p05_0p55_arcmin2": round(
            float(lsx_qual_055.sum() / (AREA_UNIONS_DEG2 * ARCMIN2_PER_DEG2)), 4
        ),
        "n_bar_lsx_quality_0p20_0p55_arcmin2": round(
            float(lsx_qual_020_055.sum() / (AREA_UNIONS_DEG2 * ARCMIN2_PER_DEG2)), 4
        ),
        "n_bar_lsx_quality_0p55_1p05_arcmin2": round(
            float(lsx_qual_055_105.sum() / (AREA_UNIONS_DEG2 * ARCMIN2_PER_DEG2)), 4
        ),
        "median_sigma_z_norm_lsx_0p05_0p55": round(
            float(np.nanmedian(lsx_sig[lsx_qual_055])), 5
        ),
        "lsx_readme_spec_sigma_nmad": 0.0064,
        "lsx_readme_spec_eta": 0.0046,
        "takeaway": "LSx dominates z < 0.55 (r < 20.5) with sigma_NMAD ~ 0.0064 and ~0.35/arcmin2; above z = 0.55 LSx drops off sharply while UNIONS frostz supplies the deep high-z lens pillar (0.40 < z < 1.05).",
    }
    print("LSx synergy:", json.dumps(results["lsx_synergy"], indent=2))

    with open(OUT_DIR / "frostz_lens_recon.json", "w") as fh:
        json.dump(results, fh, indent=2)

    # --- 7. Generate 3-panel publication figure ---
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4), dpi=160)
    plt.rcParams.update({"font.size": 9.2})

    # Panel A: Pareto trade-off curve (sigma_NMAD vs n_bar)
    ax = axes[0]
    for fam, col, ls, lbl in [
        ("maglim_line", "#2e7d5b", "-", "frostz (MagLim i<4z+18) + σ_z cut"),
        ("i_lt_22p5", "#1d6f7a", "-", "frostz (i<22.5) + σ_z cut"),
        ("r_lt_22p5", "#3a5a8c", "--", "frostz (r<22.5) + σ_z cut"),
    ]:
        pts = [
            p
            for p in results["pareto_sweep_frostz"]
            if p["family"] == fam and "sigma_nmad" in p["all_val"]
        ]
        xs = [p["n_bar_arcmin2"] for p in pts]
        ys = [p["all_val"]["sigma_nmad"] for p in pts]
        ys_d = [p["deep_val"].get("sigma_nmad", np.nan) for p in pts]
        ax.plot(
            xs, ys, color=col, ls=ls, lw=2.0, marker="o", ms=3.5, label=lbl + " (all)"
        )
        if fam == "i_lt_22p5":
            ax.plot(
                xs,
                ys_d,
                color=col,
                ls=":",
                lw=1.6,
                marker="s",
                ms=3.0,
                alpha=0.85,
                label="frostz (i<22.5) deep-field val",
            )

    # Mark BPZ MagLim & DES Y3 MagLim reference
    bpz_m = results["selections_summary"]["BPZ_MagLim"]
    ax.scatter(
        [bpz_m["n_bar_arcmin2"]],
        [bpz_m["all_val"]["sigma_nmad"]],
        color="#c8553d",
        s=75,
        marker="X",
        zorder=6,
        label="UNIONS BPZ (MagLim cut)",
    )
    ax.scatter(
        [DES_Y3_MAGLIM["total_6bin_n_bar"]],
        [DES_Y3_MAGLIM["typical_sigma68_over_1pz"]],
        color="#e9a23b",
        s=85,
        marker="*",
        edgecolor="#222",
        lw=0.6,
        zorder=6,
        label="DES Y3 MagLim (6-bin ref)",
    )
    ax.set_xlabel("Wide-field lens density n_bar [arcmin^-2] (0.20 <= z < 1.05)")
    ax.set_ylabel(r"Photo-$z$ scatter $\sigma_{\mathrm{NMAD}}$")
    ax.set_title("A. Lens Quality vs Density Pareto Front")
    ax.set_xlim(0.0, 2.2)
    ax.set_ylim(0.010, 0.055)
    ax.legend(fontsize=7.0, frameon=True, loc="upper right")
    ax.grid(True, alpha=0.25)

    # Panel B: Per-bin scatter across the 6 MagLim bins
    ax = axes[1]
    zc = [0.5 * (edges6[i] + edges6[i + 1]) for i in range(6)]
    for key, col, mk, lbl in [
        ("BPZ_MagLim", "#c8553d", "X", "UNIONS BPZ (MagLim)"),
        ("frostz_MagLim", "#2e7d5b", "o", "UNIONS frostz (MagLim)"),
        (
            "frostz_DeepOpt_i22p5_sig0p035",
            "#1d6f7a",
            "s",
            "frostz DeepOpt (i<22.5, σ≤0.035)",
        ),
    ]:
        rows_b = results["tomographic_6bin_comparison"][key]
        sig_a = [r["all_val"].get("sigma_nmad", np.nan) for r in rows_b]
        sig_d = [r["deep_val"].get("sigma_nmad", np.nan) for r in rows_b]
        ax.plot(zc, sig_a, color=col, marker=mk, lw=1.9, ms=5.5, label=lbl + " (all)")
        if key == "frostz_DeepOpt_i22p5_sig0p035":
            ax.plot(
                zc,
                sig_d,
                color=col,
                marker=mk,
                lw=1.3,
                ls="--",
                ms=4.0,
                alpha=0.8,
                label="DeepOpt (deep-field val)",
            )
    ax.axhline(
        DES_Y3_MAGLIM["typical_sigma68_over_1pz"],
        color="#e9a23b",
        ls=":",
        lw=1.5,
        label="DES Y3 MagLim typical σ≈0.028",
    )
    ax.set_xlabel("Tomographic bin centre $z$")
    ax.set_ylabel(r"$\sigma_{\mathrm{NMAD}}$")
    ax.set_title("B. Scatter Across 6 MagLim Bins")
    ax.set_ylim(0.010, 0.065)
    ax.legend(fontsize=7.0, frameon=True, loc="upper left")
    ax.grid(True, alpha=0.25)

    # Panel C: Per-bin number density comparison (UNIONS frostz + LSx vs DES Y3 MagLim)
    ax = axes[2]
    x = np.arange(6)
    w = 0.25
    n_des = DES_Y3_MAGLIM["n_bar_arcmin2"]
    n_fm = [
        r["n_bar_arcmin2"]
        for r in results["tomographic_6bin_comparison"]["frostz_MagLim"]
    ]
    n_do = [
        r["n_bar_arcmin2"]
        for r in results["tomographic_6bin_comparison"]["frostz_DeepOpt_i22p5_sig0p035"]
    ]
    ax.bar(
        x - w,
        n_des,
        width=w,
        color="#e9a23b",
        edgecolor="#222",
        lw=0.6,
        label="DES Y3 MagLim (ref)",
    )
    ax.bar(
        x,
        n_fm,
        width=w,
        color="#2e7d5b",
        edgecolor="#222",
        lw=0.6,
        label="UNIONS frostz MagLim",
    )
    ax.bar(
        x + w,
        n_do,
        width=w,
        color="#1d6f7a",
        edgecolor="#222",
        lw=0.6,
        label="UNIONS frostz DeepOpt",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{edges6[i]:.2f}-{edges6[i + 1]:.2f}" for i in range(6)],
        fontsize=7.5,
        rotation=20,
    )
    ax.set_ylabel(r"Lens density $\bar{n}\ [\mathrm{arcmin}^{-2}]$")
    ax.set_title("C. Number Density per Tomographic Bin")
    ax.legend(fontsize=7.2, frameon=True, loc="upper right")
    ax.grid(True, axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "r2_frostz_vs_maglim.png", dpi=160)
    plt.close(fig)
    print(f"Saved figure to {FIG_DIR / 'r2_frostz_vs_maglim.png'}")


if __name__ == "__main__":
    main()
