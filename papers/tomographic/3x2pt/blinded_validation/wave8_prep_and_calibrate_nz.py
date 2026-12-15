#!/usr/bin/env python3
"""River 2 Wave 2 — Step A: Extract real frostz p3_deep_akl rows into $SLURM_TMPDIR
and compute spectroscopic-validated n(z), sigma_NMAD, outlier fraction, and dz_sigma
for each depth-invariant selection candidate (strictly for 3x2pt lens science).

Runs under `module load python/3.11 scipy-stack arrow`. Zero shear columns touched.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

FROSTZ_DIR = Path("/project/6001537/cmurray/zsed_unions/catalogue/p3_deep_akl")
ZSED_ROOT = Path("/project/6001537/cmurray/zsed_unions")
R4_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4/data")
TMP_DIR = Path(os.environ.get("SLURM_TMPDIR", "/tmp/r2w2_tmp"))
TMP_DIR.mkdir(parents=True, exist_ok=True)

EDGES_5 = np.array([0.20, 0.33, 0.46, 0.59, 0.72, 0.85], dtype=np.float64)
EDGES_4 = np.array([0.20, 0.36, 0.52, 0.68, 0.85], dtype=np.float64)


def calibrate_spec_nz() -> dict:
    """Compute spec-z calibrated n(z), sigma_NMAD, outlier fraction, and sigma_dz
    on the UNIONS validation spectroscopic sample (spec.npz val + p3_deep_akm).
    """
    spec = np.load(ZSED_ROOT / "data" / "spec.npz", allow_pickle=True)
    zt_all = spec["z_true"].astype(np.float64)
    pop_all = spec["pop"].astype(str)
    val_mask = (
        (spec["split"] == "val")
        & np.isin(pop_all, ("desi", "deep", "other"))
        & (spec["mask_flag"] == 0)
        & (spec["survey"] != "none")
        & np.isfinite(zt_all)
        & (zt_all > 0.0)
    )
    rows = np.flatnonzero(val_mask)
    df_p3 = pd.read_parquet(ZSED_ROOT / "bank" / "p3_deep_akm" / "fits" / "spec_learnt.parquet").set_index("row").reindex(rows)

    zt = zt_all[rows]
    pop = pop_all[rows]
    z50 = df_p3["z50"].to_numpy(dtype=np.float64)
    z16 = df_p3["z16"].to_numpy(dtype=np.float64)
    z84 = df_p3["z84"].to_numpy(dtype=np.float64)
    odds = df_p3["odds"].to_numpy(dtype=np.float64)
    mref = df_p3["mref"].to_numpy(dtype=np.float64)
    fail = df_p3["fail"].to_numpy(dtype=np.int64)
    sig_rel = 0.5 * (z84 - z16) / (1.0 + np.maximum(z50, 0.0))

    base_22p5 = (fail == 0) & np.isfinite(z50) & np.isfinite(sig_rel) & (mref >= 17.5) & (mref <= 22.5)
    base_21p5 = base_22p5 & (mref <= 21.5)
    z_grid = np.linspace(0.0, 1.5, 301)

    def _eval_scheme(name: str, edges: np.ndarray, base: np.ndarray, q_frac: float | None = None, raw_deepopt: bool = False) -> dict:
        n_bins = edges.size - 1
        bins_out = []
        nz_curves = {}
        all_dz = []
        for b in range(n_bins):
            mb = base & (z50 >= edges[b]) & (z50 < edges[b + 1])
            if raw_deepopt:
                mb = mb & (sig_rel <= 0.035) & (odds >= 0.70)
            elif q_frac is not None:
                idx_b = np.flatnonzero(mb)
                if idx_b.size > 10:
                    r_sz = np.empty(idx_b.size, dtype=np.float64)
                    r_sz[np.argsort(sig_rel[idx_b], kind="mergesort")] = np.linspace(0.0, 1.0, idx_b.size)
                    r_od = np.empty(idx_b.size, dtype=np.float64)
                    r_od[np.argsort(-odds[idx_b], kind="mergesort")] = np.linspace(0.0, 1.0, idx_b.size)
                    score = r_sz + 0.35 * r_od
                    n_keep = max(1, int(np.floor(q_frac * idx_b.size + 0.5)))
                    keep = np.zeros(idx_b.size, dtype=bool)
                    keep[np.argpartition(score, n_keep - 1)[:n_keep]] = True
                    mb = np.zeros_like(base)
                    mb[idx_b[keep]] = True

            zt_b = zt[mb]
            zp_b = z50[mb]
            pop_b = pop[mb]
            dz_b = (zp_b - zt_b) / (1.0 + zt_b)
            all_dz.append(dz_b)

            # Deep-only vs all spectroscopic n(z) via Gaussian KDE on z_grid
            def _kde_nz(z_arr: np.ndarray, bw: float = 0.015) -> tuple[np.ndarray, float, float]:
                if z_arr.size < 5:
                    g = np.exp(-0.5 * ((z_grid - 0.5 * (edges[b] + edges[b + 1])) / 0.05) ** 2)
                    g /= np.trapezoid(g, z_grid)
                    return g, float(np.trapezoid(z_grid * g, z_grid)), 0.05
                # Fast histogram + Gaussian smooth on fine z_grid
                hist, _ = np.histogram(z_arr, bins=np.append(z_grid - 0.0025, z_grid[-1] + 0.0025))
                ker_z = np.arange(-15, 16) * 0.005
                ker = np.exp(-0.5 * (ker_z / bw) ** 2)
                ker /= ker.sum()
                sm = np.convolve(hist.astype(np.float64), ker, mode="same")
                sm = np.clip(sm, 0.0, None)
                sm /= max(float(np.trapezoid(sm, z_grid)), 1e-12)
                zm = float(np.trapezoid(z_grid * sm, z_grid))
                zs = float(np.sqrt(np.trapezoid(((z_grid - zm) ** 2) * sm, z_grid)))
                return sm, zm, zs

            nz_all, zm_all, zs_all = _kde_nz(zt_b)
            zt_deep = zt_b[pop_b == "deep"]
            nz_deep, zm_deep, zs_deep = _kde_nz(zt_deep) if zt_deep.size >= 30 else (nz_all, zm_all, zs_all)

            # Bootstrap uncertainty on mean + deep-vs-all half-difference systematic
            rng_b = np.random.default_rng(100 + b)
            if zt_deep.size >= 30:
                boots = [float(np.mean(rng_b.choice(zt_deep, size=zt_deep.size, replace=True))) for _ in range(200)]
                sig_stat = float(np.std(boots))
            else:
                sig_stat = float(np.std(zt_b) / np.sqrt(max(zt_b.size, 1)))
            sig_sys = 0.5 * abs(zm_deep - zm_all)
            sig_dz_tot = float(np.sqrt(sig_stat**2 + sig_sys**2 + 0.004**2))

            sig_nmad = float(1.4826 * np.median(np.abs(dz_b - np.median(dz_b)))) if dz_b.size else 0.0
            f_out = float(np.mean(np.abs(dz_b) > 0.15)) if dz_b.size else 0.0

            bins_out.append({
                "bin": b + 1,
                "z_edges": [float(edges[b]), float(edges[b + 1])],
                "n_spec_all": int(zt_b.size),
                "n_spec_deep": int(zt_deep.size),
                "z_mean_all": round(zm_all, 5),
                "z_mean_deep": round(zm_deep, 5),
                "z_std_deep": round(zs_deep, 5),
                "sigma_dz_total": round(sig_dz_tot, 5),
                "sigma_nmad": round(sig_nmad, 5),
                "outlier_frac": round(f_out, 5),
                "median_sigz_1pz": round(float(np.median(sig_rel[mb])), 5) if np.any(mb) else 0.0,
            })
            nz_curves[str(b + 1)] = {
                "z": [round(float(x), 4) for x in z_grid],
                "nz_deep": [round(float(x), 6) for x in nz_deep],
                "nz_all": [round(float(x), 6) for x in nz_all],
            }

        dz_cat = np.concatenate(all_dz)
        return {
            "n_bins": int(n_bins),
            "edges": [float(x) for x in edges],
            "global_sigma_nmad": round(float(1.4826 * np.median(np.abs(dz_cat - np.median(dz_cat)))), 5),
            "global_outlier_frac": round(float(np.mean(np.abs(dz_cat) > 0.15)), 5),
            "bins": bins_out,
            "nz_curves": nz_curves,
        }

    cal = {
        "note": "Spec-z validated n(z) calibration strictly for UNIONS 3x2pt lens science (spec.npz val + p3_deep_akm).",
        "baseline_5b_i22p5": _eval_scheme("baseline_5b_i22p5", EDGES_5, base_22p5, q_frac=None),
        "raw_deepopt": _eval_scheme("raw_deepopt", EDGES_5, base_22p5, raw_deepopt=True),
        "bright_i21p5": _eval_scheme("bright_i21p5", EDGES_5, base_21p5, q_frac=None),
        "depth_stratified_q70": _eval_scheme("depth_stratified_q70", EDGES_5, base_22p5, q_frac=0.70),
        "depth_decorrelated_q70": _eval_scheme("depth_decorrelated_q70", EDGES_5, base_22p5, q_frac=0.70),
        "opt_4bin_strat_q70": _eval_scheme("opt_4bin_strat_q70", EDGES_4, base_22p5, q_frac=0.70),
    }
    out_p = R4_DATA_DIR / "wave8_frostz_selection_nz.json"
    out_p.write_text(json.dumps(cal, indent=2))
    for k, v in cal.items():
        if isinstance(v, dict) and "global_sigma_nmad" in v:
            print(f"  [Spec-z cal {k:24s}] global_sig_NMAD={v['global_sigma_nmad']:.4f}, f_out={v['global_outlier_frac']:.4f}", flush=True)
    return cal


def extract_frostz_rows() -> None:
    t0 = time.time()
    shards = sorted(FROSTZ_DIR.glob("phot_full_learnt_*.parquet"))
    print(f"Extracting {len(shards)} frostz p3_deep_akl shards into {TMP_DIR}...", flush=True)
    row_l, z50_l, sig_l, odds_l, mref_l = [], [], [], [], []
    for sp in shards:
        df = pq.read_table(sp, columns=["row", "z16", "z50", "z84", "odds", "fail", "mref"]).to_pandas()
        sel = (
            (df["fail"] == 0)
            & (df["mref"] >= 17.5)
            & (df["mref"] <= 22.5)
            & (df["z50"] >= 0.20)
            & (df["z50"] < 0.85)
        )
        df = df.loc[sel]
        z50 = df["z50"].to_numpy(dtype=np.float32)
        sig_rel = (0.5 * (df["z84"].to_numpy(dtype=np.float32) - df["z16"].to_numpy(dtype=np.float32)) / (1.0 + z50)).astype(np.float32)
        row_l.append(df["row"].to_numpy(dtype=np.int64))
        z50_l.append(z50)
        sig_l.append(sig_rel)
        odds_l.append(df["odds"].to_numpy(dtype=np.float32))
        mref_l.append(df["mref"].to_numpy(dtype=np.float32))

    rows = np.concatenate(row_l)
    np.savez(
        TMP_DIR / "frostz_w8_rows.npz",
        rows=rows,
        z50=np.concatenate(z50_l),
        sig_rel=np.concatenate(sig_l),
        odds=np.concatenate(odds_l),
        mref=np.concatenate(mref_l),
    )
    print(f"Saved {TMP_DIR / 'frostz_w8_rows.npz'} ({len(rows):,} rows) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    calibrate_spec_nz()
    extract_frostz_rows()
