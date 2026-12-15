#!/usr/bin/env python3
"""River 2 Wave 3: Full SOM-reweighted nz_som_deep and exact flux-perturbed
magnification slopes alpha_mag for depth-invariant UNIONS frostz lenses
(5-bin depth_stratified_q70 and 4-bin opt_4bin_strat_q70).

Strictly for 3x2pt lens science and catalogue understanding (never proposing
production cosmic-shear n(z), per eddy-around-cosmic-shear-nz).

Subcommands:
  --mode som-nz    : Compute full SOM-reweighted nz_som_deep (and nz_som_all),
                     spatial jackknife sigma_dz & sigma_stretch, SOM-grid
                     resolution & prior-swap systematics for 5-bin and 4-bin
                     depth_stratified_q70 on the real clean_5b+tier2_recommended
                     footprint.
  --mode alpha-mag : Draw a representative real clean_5b+tier2_recommended
                     phot_full sample, perturb all 6 GAaP fluxes by
                     f -> f * (1 +/- 2 * dkappa), re-run exact p3_deep_akl
                     frostz inference, and evaluate the exact finite-difference
                     response through the FIXED unperturbed (depth, seeing)
                     stratum q70 rank thresholds.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np

BV_DIR = Path(__file__).resolve().parent
if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from depth_invariant_selection import (  # noqa: E402
    FROSTZ_EDGES_4BIN,
    FROSTZ_EDGES_5BIN,
    compute_composite_depth_and_seeing,
    select_depth_stratified_quality,
)

ZSED_ROOT = Path("/project/6001537/cmurray/zsed_unions")
FROSTZ_DIR = ZSED_ROOT / "catalogue" / "p3_deep_akl"
HW_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")
R4_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4/data")
SHAPE_FITS = Path("/project/6001537/cdaley/cosmo-val-v2-tomo-alltiles/catalogue/shape_catalog_tomo.fits")


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def flux_to_mag(f: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Convert GAaP fluxes (u,g,r,i,z,z2; zp=23.9) to AB magnitudes."""
    f = np.asarray(f, dtype=np.float64)
    ok = np.asarray(ok, dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ok & (f > 0.0), 23.9 - 2.5 * np.log10(np.maximum(f, 1e-30)), np.nan)


def build_6band_color_features(
    f: np.ndarray,
    ok: np.ndarray,
    ref_med: np.ndarray | None = None,
    ref_std: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build 6D standardized color-magnitude features [u-g, g-r, r-i, i-z, z-z2, i_mag]."""
    m = flux_to_mag(f, ok)
    cols = np.column_stack([
        m[:, 0] - m[:, 1],
        m[:, 1] - m[:, 2],
        m[:, 2] - m[:, 3],
        m[:, 3] - m[:, 4],
        m[:, 4] - m[:, 5],
        m[:, 3],
    ])
    cols[:, :5] = np.clip(cols[:, :5], -3.0, 6.0)
    if ref_med is None or ref_std is None:
        ref_med = np.nanmedian(cols, axis=0)
        ref_med = np.where(np.isfinite(ref_med), ref_med, 0.0)
        filled = np.where(np.isfinite(cols), cols, ref_med[None, :])
        ref_std = np.maximum(np.nanstd(filled, axis=0), 1e-3)
    else:
        ref_med = np.asarray(ref_med, dtype=np.float64)
        ref_std = np.asarray(ref_std, dtype=np.float64)
        filled = np.where(np.isfinite(cols), cols, ref_med[None, :])
    X = (filled - ref_med[None, :]) / ref_std[None, :]
    return X, ref_med, ref_std


def train_batch_som(
    X: np.ndarray,
    grid_shape: tuple[int, int] = (15, 15),
    n_epochs: int = 25,
    max_train: int = 120_000,
    seed: int = 20261215,
) -> np.ndarray:
    """Deterministic vectorized batch Kohonen SOM on (N, D) -> codebooks (M, D)."""
    X = np.asarray(X, dtype=np.float64)
    rng = np.random.default_rng(seed)
    gh, gw = grid_shape
    M = gh * gw
    D = X.shape[1]
    if len(X) < M:
        raise ValueError(f"Need at least {M} objects to initialize {grid_shape} SOM, got {len(X)}")
    idx = rng.choice(len(X), size=M, replace=False)
    W = X[idx].copy()

    gy, gx = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
    coords = np.column_stack([gy.ravel(), gx.ravel()]).astype(np.float64)
    d2_grid = np.sum((coords[:, None, :] - coords[None, :, :]) ** 2, axis=-1)

    if len(X) > max_train:
        X_tr = X[rng.choice(len(X), size=max_train, replace=False)]
    else:
        X_tr = X

    x2 = np.sum(X_tr**2, axis=1, keepdims=True)
    sigma0 = max(gh, gw) * 0.25
    for ep in range(n_epochs):
        sigma = sigma0 * (0.55 / max(sigma0, 0.6)) ** (ep / max(n_epochs - 1, 1))
        H = np.exp(-0.5 * d2_grid / (sigma**2))
        bmu = np.empty(len(X_tr), dtype=np.int32)
        w2 = np.sum(W**2, axis=1)[None, :]
        for s in range(0, len(X_tr), 15_000):
            e = min(s + 15_000, len(X_tr))
            dist2 = x2[s:e] + w2 - 2.0 * (X_tr[s:e] @ W.T)
            bmu[s:e] = np.argmin(dist2, axis=1)
        counts = np.bincount(bmu, minlength=M).astype(np.float64)
        sums = np.zeros((M, D), dtype=np.float64)
        np.add.at(sums, bmu, X_tr)
        num = H @ sums
        den = (H @ counts)[:, None]
        W = np.where(den > 1e-8, num / np.maximum(den, 1e-8), W)
    return W


def assign_som_bmu(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Assign each row of X (N, D) to its nearest SOM codebook in W (M, D)."""
    X = np.asarray(X, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    bmu = np.empty(len(X), dtype=np.int32)
    w2 = np.sum(W**2, axis=1)[None, :]
    for s in range(0, len(X), 25_000):
        e = min(s + 25_000, len(X))
        x2 = np.sum(X[s:e] ** 2, axis=1, keepdims=True)
        dist2 = x2 + w2 - 2.0 * (X[s:e] @ W.T)
        bmu[s:e] = np.argmin(dist2, axis=1)
    return bmu


def smooth_nz_histogram(
    z_samples: np.ndarray,
    weights: np.ndarray,
    z_grid: np.ndarray,
    bw_smooth: float = 0.010,
) -> tuple[np.ndarray, float, float]:
    """Weighted histogram on uniform z_grid with light Gaussian KDE smoothing."""
    z_grid = np.asarray(z_grid, dtype=np.float64)
    dz = float(z_grid[1] - z_grid[0])
    edges = np.append(z_grid - 0.5 * dz, z_grid[-1] + 0.5 * dz)
    hist, _ = np.histogram(z_samples, bins=edges, weights=weights)
    if bw_smooth > 0.0:
        half_w = int(np.ceil(4.0 * bw_smooth / dz))
        ker_z = np.arange(-half_w, half_w + 1) * dz
        ker = np.exp(-0.5 * (ker_z / bw_smooth) ** 2)
        ker /= np.sum(ker)
        sm = np.convolve(hist.astype(np.float64), ker, mode="same")
    else:
        sm = hist.astype(np.float64)
    sm = np.clip(sm, 0.0, None)
    norm = float(np.trapezoid(sm, z_grid))
    if norm <= 1e-30:
        return np.zeros_like(z_grid), 0.0, 0.0
    sm /= norm
    zm = float(np.trapezoid(z_grid * sm, z_grid))
    zs = float(np.sqrt(max(float(np.trapezoid(((z_grid - zm) ** 2) * sm, z_grid)), 0.0)))
    return sm, zm, zs


def compute_som_reweighted_nz(
    z_spec: np.ndarray,
    bmu_spec: np.ndarray,
    bmu_wide: np.ndarray,
    z_grid: np.ndarray,
    *,
    n_cells: int,
    bw_smooth: float = 0.010,
    jk_ids: np.ndarray | None = None,
    n_jk_max: int = 16,
) -> dict:
    """Compute SOM-reweighted n(z), wide-field cell coverage, and spatial jackknife errors."""
    z_spec = np.asarray(z_spec, dtype=np.float64)
    bmu_spec = np.asarray(bmu_spec, dtype=np.int32)
    bmu_wide = np.asarray(bmu_wide, dtype=np.int32)
    z_grid = np.asarray(z_grid, dtype=np.float64)

    n_wide_c = np.bincount(bmu_wide, minlength=n_cells).astype(np.float64)
    tot_wide = max(float(n_wide_c.sum()), 1.0)

    def _eval_subset(sel: np.ndarray) -> tuple[np.ndarray, float, float, float, float]:
        cs = bmu_spec[sel]
        zs = z_spec[sel]
        n_spec_c = np.bincount(cs, minlength=n_cells).astype(np.float64)
        valid_c = (n_spec_c > 0) & (n_wide_c > 0)
        cov_frac = float(n_wide_c[valid_c].sum() / tot_wide)
        w = np.where(n_spec_c[cs] > 0, n_wide_c[cs] / np.maximum(n_spec_c[cs], 1.0), 0.0)
        nz, zm, zstd = smooth_nz_histogram(zs, w, z_grid, bw_smooth=bw_smooth)
        w_sum = float(np.sum(w))
        n_eff = float((w_sum**2) / max(float(np.sum(w**2)), 1e-30)) if w_sum > 0 else 0.0
        return nz, zm, zstd, cov_frac, n_eff

    all_m = np.ones(len(z_spec), dtype=bool)
    nz, zm, zstd, cov_frac, n_eff = _eval_subset(all_m)

    # Spatial jackknife across sky patches (e.g. c16)
    sig_dz_jk = float(zstd / np.sqrt(max(n_eff, 1.0)))
    sig_std_jk = float(zstd / np.sqrt(max(2.0 * n_eff, 1.0)))
    n_jk_used = 0
    if jk_ids is not None and len(z_spec) >= 30:
        jk_ids = np.asarray(jk_ids)
        uniq = np.unique(jk_ids)
        if len(uniq) >= 4:
            blocks = np.array_split(uniq, min(n_jk_max, len(uniq)))
            jk_means, jk_stds = [], []
            for blk in blocks:
                m_jk = ~np.isin(jk_ids, blk)
                if int(m_jk.sum()) >= 20:
                    _, zm_j, zs_j, _, _ = _eval_subset(m_jk)
                    if zm_j > 0.0:
                        jk_means.append(zm_j)
                        jk_stds.append(zs_j)
            K = len(jk_means)
            n_jk_used = K
            if K >= 2:
                jm = np.asarray(jk_means, dtype=np.float64)
                js = np.asarray(jk_stds, dtype=np.float64)
                sig_dz_jk = float(np.sqrt((K - 1.0) / K * np.sum((jm - jm.mean()) ** 2)))
                sig_std_jk = float(np.sqrt((K - 1.0) / K * np.sum((js - js.mean()) ** 2)))

    return {
        "nz": nz,
        "z_mean": zm,
        "z_std": zstd,
        "cov_frac": cov_frac,
        "n_eff": n_eff,
        "sigma_dz_jk": sig_dz_jk,
        "sigma_std_jk": sig_std_jk,
        "n_jk_patches": n_jk_used,
    }


def calibrate_stratum_rank_thresholds(
    z_phot: np.ndarray,
    sig_z_rel: np.ndarray,
    odds: np.ndarray,
    depth_per_obj: np.ndarray,
    seeing_per_obj: np.ndarray,
    bin_edges: Sequence[float] = FROSTZ_EDGES_5BIN,
    *,
    keep_frac: float = 0.70,
    n_depth_bins: int = 10,
    n_seeing_bins: int = 3,
    odds_weight: float = 0.35,
    base_mask: np.ndarray | None = None,
) -> dict:
    """Fit and store fixed unperturbed (depth, seeing) stratum empirical CDFs and
    q70 composite score thresholds for exact magnification flux-perturbation response.
    """
    z_phot = np.asarray(z_phot, dtype=np.float64)
    sig_z_rel = np.asarray(sig_z_rel, dtype=np.float64)
    odds = np.asarray(odds, dtype=np.float64)
    depth_per_obj = np.asarray(depth_per_obj, dtype=np.float64)
    seeing_per_obj = np.asarray(seeing_per_obj, dtype=np.float64)
    edges = np.asarray(bin_edges, dtype=np.float64)
    n_bins = edges.size - 1
    if base_mask is None:
        base = np.isfinite(z_phot) & np.isfinite(sig_z_rel) & np.isfinite(odds)
    else:
        base = np.asarray(base_mask, dtype=bool) & np.isfinite(z_phot) & np.isfinite(sig_z_rel) & np.isfinite(odds)

    bins_state = []
    for b in range(n_bins):
        in_b = base & (z_phot >= edges[b]) & (z_phot < edges[b + 1])
        idx_b = np.flatnonzero(in_b)
        d_b = depth_per_obj[idx_b]
        s_b = seeing_per_obj[idx_b]
        d_q = np.quantile(d_b, np.linspace(0.0, 1.0, n_depth_bins + 1))
        d_q[0] -= 1e-9
        d_q[-1] += 1e-9
        d_cell = np.clip(np.digitize(d_b, d_q) - 1, 0, n_depth_bins - 1)
        if n_seeing_bins > 1:
            s_q = np.quantile(s_b, np.linspace(0.0, 1.0, n_seeing_bins + 1))
            s_q[0] -= 1e-9
            s_q[-1] += 1e-9
            s_cell = np.clip(np.digitize(s_b, s_q) - 1, 0, n_seeing_bins - 1)
        else:
            s_q = np.array([-np.inf, np.inf])
            s_cell = np.zeros_like(d_cell)

        cell_id = d_cell * max(n_seeing_bins, 1) + s_cell
        n_cells = n_depth_bins * max(n_seeing_bins, 1)
        sz_b = sig_z_rel[idx_b]
        od_b = odds[idx_b]

        cells = {}
        for cid in range(n_cells):
            loc = np.flatnonzero(cell_id == cid)
            m_n = loc.size
            if m_n == 0:
                cells[cid] = None
                continue
            sz_sorted = np.sort(sz_b[loc])
            neg_od_sorted = np.sort(-od_b[loc])
            # Exact empirical rank in [0, 1] matching select_depth_stratified_quality
            r_sz = np.searchsorted(sz_sorted, sz_b[loc], side="left") / max(m_n - 1, 1)
            r_od = np.searchsorted(neg_od_sorted, -od_b[loc], side="left") / max(m_n - 1, 1)
            score = r_sz + odds_weight * r_od
            n_keep = max(1, int(np.floor(keep_frac * m_n + 0.5)))
            score_cut = float(np.partition(score, n_keep - 1)[n_keep - 1])
            cells[cid] = {
                "sz_sorted": sz_sorted,
                "neg_od_sorted": neg_od_sorted,
                "score_cut": score_cut,
                "n_ref": int(m_n),
            }
        bins_state.append({"d_q": d_q, "s_q": s_q, "cells": cells})

    return {
        "bin_edges": edges,
        "keep_frac": float(keep_frac),
        "n_depth_bins": int(n_depth_bins),
        "n_seeing_bins": int(n_seeing_bins),
        "odds_weight": float(odds_weight),
        "bins": bins_state,
    }


def apply_fixed_stratum_selection(
    z_phot: np.ndarray,
    sig_z_rel: np.ndarray,
    odds: np.ndarray,
    depth_per_obj: np.ndarray,
    seeing_per_obj: np.ndarray,
    thresholds: dict,
    *,
    base_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply FIXED unperturbed (depth, seeing) stratum q70 thresholds to (possibly
    flux-perturbed) galaxy catalogues. Returns (mask_2d (N, n_bins), bin_idx (N,)).
    """
    z_phot = np.asarray(z_phot, dtype=np.float64)
    sig_z_rel = np.asarray(sig_z_rel, dtype=np.float64)
    odds = np.asarray(odds, dtype=np.float64)
    depth_per_obj = np.asarray(depth_per_obj, dtype=np.float64)
    seeing_per_obj = np.asarray(seeing_per_obj, dtype=np.float64)

    edges = thresholds["bin_edges"]
    n_bins = edges.size - 1
    n_d = thresholds["n_depth_bins"]
    n_s = thresholds["n_seeing_bins"]
    ow = thresholds["odds_weight"]
    n = z_phot.shape[0]
    if base_mask is None:
        base = np.isfinite(z_phot) & np.isfinite(sig_z_rel) & np.isfinite(odds)
    else:
        base = np.asarray(base_mask, dtype=bool) & np.isfinite(z_phot) & np.isfinite(sig_z_rel) & np.isfinite(odds)

    mask_2d = np.zeros((n, n_bins), dtype=bool)
    bin_idx = np.full(n, -1, dtype=np.int16)

    for b in range(n_bins):
        in_b = base & (z_phot >= edges[b]) & (z_phot < edges[b + 1])
        idx_b = np.flatnonzero(in_b)
        if idx_b.size == 0:
            continue
        bst = thresholds["bins"][b]
        d_cell = np.clip(np.digitize(depth_per_obj[idx_b], bst["d_q"]) - 1, 0, n_d - 1)
        if n_s > 1:
            s_cell = np.clip(np.digitize(seeing_per_obj[idx_b], bst["s_q"]) - 1, 0, n_s - 1)
        else:
            s_cell = np.zeros_like(d_cell)
        cell_id = d_cell * max(n_s, 1) + s_cell

        sz_b = sig_z_rel[idx_b]
        od_b = odds[idx_b]
        keep_local = np.zeros(idx_b.size, dtype=bool)
        for cid, cst in bst["cells"].items():
            if cst is None:
                continue
            loc = np.flatnonzero(cell_id == cid)
            if loc.size == 0:
                continue
            m_ref = max(cst["n_ref"] - 1, 1)
            r_sz = np.searchsorted(cst["sz_sorted"], sz_b[loc], side="left") / m_ref
            r_od = np.searchsorted(cst["neg_od_sorted"], -od_b[loc], side="left") / m_ref
            score = r_sz + ow * r_od
            keep_local[loc] = score <= cst["score_cut"]

        kept_idx = idx_b[keep_local]
        mask_2d[kept_idx, b] = True
        bin_idx[kept_idx] = b

    return mask_2d, bin_idx


def compute_paired_alpha_mag(
    b0: np.ndarray,
    bp: np.ndarray,
    bm: np.ndarray,
    n_bins: int,
    dkappa: float,
    *,
    n_boot: int = 400,
    seed: int = 20261215,
) -> dict:
    """Compute paired finite-difference magnification slopes alpha_mag_flux, C_mag, s_eff
    with paired galaxy-bootstrap uncertainties.

    Conventions:
      d ln N_cat / d kappa = (N(+dk) - N(-dk)) / (2 * dk * N0)
      alpha_mag_flux = 0.5 * d ln N_cat / d kappa  [d ln n_obs / dk = 2*(alpha - 1)]
      C_mag = 2 * (alpha_mag_flux - 1) = 5 * s_eff - 2  [delta_g^mag = C_mag * kappa]
      s_eff = 0.2 * d ln N_cat / d kappa
    """
    b0 = np.asarray(b0, dtype=np.int16)
    bp = np.asarray(bp, dtype=np.int16)
    bm = np.asarray(bm, dtype=np.int16)
    rng = np.random.default_rng(seed)

    def _stats(m0: np.ndarray, mp: np.ndarray, mm: np.ndarray) -> dict:
        n0 = int(m0.sum())
        np_ = int(mp.sum())
        nm_ = int(mm.sum())
        dln = float((np_ - nm_) / (2.0 * dkappa * max(n0, 1)))
        # Paired bootstrap over objects that enter at least one of (m0, mp, mm)
        active = m0 | mp | mm
        a0 = m0[active].astype(np.int8)
        adiff = mp[active].astype(np.int8) - mm[active].astype(np.int8)
        n_act = a0.size
        if n_act > 10 and n0 > 10:
            boots = np.empty(n_boot, dtype=np.float64)
            for ib in range(n_boot):
                idx = rng.integers(0, n_act, size=n_act)
                n0_b = max(float(a0[idx].sum()), 1.0)
                boots[ib] = float(adiff[idx].sum()) / (2.0 * dkappa * n0_b)
            dln_err = float(np.std(boots))
        else:
            dln_err = 0.0
        alpha = 0.5 * dln
        alpha_err = 0.5 * dln_err
        return {
            "n0": n0,
            "n_plus": np_,
            "n_minus": nm_,
            "dlnN_dkappa": round(dln, 5),
            "dlnN_dkappa_err": round(dln_err, 5),
            "alpha_mag_flux": round(alpha, 5),
            "alpha_mag_flux_err": round(alpha_err, 5),
            "C_mag_5s_minus_2": round(2.0 * (alpha - 1.0), 5),
            "C_mag_err": round(2.0 * alpha_err, 5),
            "s_eff": round(0.2 * dln, 5),
            "s_eff_err": round(0.2 * dln_err, 5),
        }

    bins_out = []
    for k in range(n_bins):
        st = _stats(b0 == k, bp == k, bm == k)
        st["bin"] = k + 1
        bins_out.append(st)
    tot = _stats(b0 >= 0, bp >= 0, bm >= 0)
    return {"total": tot, "bins": bins_out}


# ---------------------------------------------------------------------------
# Mode 0: Stage parquet files into $SLURM_TMPDIR (uses arrow/pandas module)
# ---------------------------------------------------------------------------

def run_prep_parquet(tmp_dir: Path) -> None:
    """Extract frostz p3_deep_akl wide catalogue rows and spec_learnt fits (p3_deep_akl
    & p3_deep_akm) into compact $SLURM_TMPDIR NPZ files so downstream narcissus venv
    does not require pyarrow.
    """
    import pandas as pd
    import pyarrow.parquet as pq

    t0 = time.time()
    tmp_dir.mkdir(parents=True, exist_ok=True)

    shards = sorted(FROSTZ_DIR.glob("phot_full_learnt_*.parquet"))
    log(f"Mode prep-parquet: streaming {len(shards)} frostz p3_deep_akl shards...", t0)
    row_l, z50_l, sig_l, odds_l = [], [], [], []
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

    rows = np.concatenate(row_l)
    np.savez(
        tmp_dir / "r2w3_frostz_rows.npz",
        rows=rows,
        z50=np.concatenate(z50_l),
        sig_rel=np.concatenate(sig_l),
        odds=np.concatenate(odds_l),
    )
    log(f"Saved {tmp_dir / 'r2w3_frostz_rows.npz'} ({len(rows):,} rows).", t0)

    # Extract spec_learnt fits for val split (p3_deep_akl & p3_deep_akm)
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
        & (zt_all < 3.0)
    )
    sp_rows = np.flatnonzero(val_mask)
    payload = {"sp_rows": sp_rows}
    for tag in ("p3_deep_akl", "p3_deep_akm"):
        df_s = pd.read_parquet(ZSED_ROOT / "bank" / tag / "fits" / "spec_learnt.parquet").set_index("row").reindex(sp_rows)
        z50 = df_s["z50"].to_numpy(dtype=np.float64)
        z16 = df_s["z16"].to_numpy(dtype=np.float64)
        z84 = df_s["z84"].to_numpy(dtype=np.float64)
        sig_rel = 0.5 * (z84 - z16) / (1.0 + np.maximum(z50, 0.0))
        payload[f"{tag}_z50"] = z50
        payload[f"{tag}_sig_rel"] = sig_rel
        payload[f"{tag}_odds"] = df_s["odds"].to_numpy(dtype=np.float64)
        payload[f"{tag}_mref"] = df_s["mref"].to_numpy(dtype=np.float64)
        payload[f"{tag}_fail"] = df_s["fail"].fillna(1).to_numpy(dtype=np.int64)
    np.savez(tmp_dir / "r2w3_spec_fits.npz", **payload)
    log(f"Saved {tmp_dir / 'r2w3_spec_fits.npz'} ({len(sp_rows):,} val spec rows).", t0)


# ---------------------------------------------------------------------------
# Mode 1: Full SOM-Reweighted nz_som_deep on Real clean_5b+tier2_recommended
# ---------------------------------------------------------------------------

def run_som_nz_calibration(out_path: Path, tmp_dir: Path, n_wide_sample: int = 600_000) -> dict:
    """Compute full SOM-reweighted nz_som_deep + uncertainty budgets for 5-bin and 4-bin
    depth_stratified_q70 on the real UNIONS clean_5b+tier2_recommended footprint.
    """
    import h5py
    import healpy as hp
    from astropy.io import fits
    from bright_star_mask import (
        BIT_TIER2_RECOMMENDED,
        apply_burst5b_healpix_mask,
        load_burst5b_healpix_bitmask,
    )

    t0 = time.time()
    log("Mode som-nz: loading clean_5b SP map & Delta Burst 5b bitmask...", t0)
    with h5py.File(HW_DATA_DIR / "unions_v2_multiband_sp_nside1024.h5", "r") as hf:
        fp_pix = hf["pix"][:]
        clean_5b = hf["clean_5b"][:].astype(bool)
        all_sp_mat = hf["features"][:].astype(np.float64)
        feat_names = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["feature_names"][:]]

    pix_5b = fp_pix[clean_5b]
    sp_5b = all_sp_mat[clean_5b]
    n_5b = len(pix_5b)
    depth_5b, seeing_5b = compute_composite_depth_and_seeing(sp_5b, feat_names)
    nside_b5, b5_pix, b5_bits = load_burst5b_healpix_bitmask()

    prep = np.load(tmp_dir / "r2w3_frostz_rows.npz")
    fr_rows = prep["rows"]
    fr_z50 = prep["z50"]
    fr_sig = prep["sig_rel"]
    fr_odds = prep["odds"]
    log(f"Loaded {len(fr_rows):,} base frostz candidates from {tmp_dir}; mapping to clean_5b+tier2_recommended...", t0)

    # Map RA/Dec ONLY (zero shear columns touched)
    with fits.open(SHAPE_FITS, memmap=True) as hdul:
        d = hdul[1].data
        ra_full = np.asarray(d["RA"], dtype=np.float32)
        dec_full = np.asarray(d["Dec"], dtype=np.float32)
        fr_ra = ra_full[fr_rows]
        fr_dec = dec_full[fr_rows]
        del ra_full, dec_full
    gc.collect()

    fr_pix = hp.ang2pix(1024, fr_ra.astype(np.float64), fr_dec.astype(np.float64), lonlat=True)
    idx_5b_raw = np.searchsorted(pix_5b, fr_pix)
    in_5b = (idx_5b_raw < n_5b) & (pix_5b[np.minimum(idx_5b_raw, n_5b - 1)] == fr_pix)
    ra_5b = fr_ra[in_5b]
    dec_5b = fr_dec[in_5b]
    idx_5b = idx_5b_raw[in_5b].astype(np.int32)
    rows_5b = fr_rows[in_5b]
    z50_5b = fr_z50[in_5b].astype(np.float64)
    sig_5b = fr_sig[in_5b].astype(np.float64)
    odds_5b = fr_odds[in_5b].astype(np.float64)
    del fr_ra, fr_dec, fr_pix, idx_5b_raw, in_5b, fr_rows, fr_z50, fr_sig, fr_odds, prep
    gc.collect()

    keep_rec = apply_burst5b_healpix_mask(ra_5b, dec_5b, nside_b5, b5_pix, b5_bits, bits=BIT_TIER2_RECOMMENDED)
    rows_l = rows_5b[keep_rec]
    idx_l = idx_5b[keep_rec]
    z50_l = z50_5b[keep_rec]
    sig_l = sig_5b[keep_rec]
    odds_l = odds_5b[keep_rec]
    depth_l = depth_5b[idx_l]
    seeing_l = seeing_5b[idx_l]
    del ra_5b, dec_5b, idx_5b, rows_5b, z50_5b, sig_5b, odds_5b, keep_rec
    gc.collect()
    log(f"Retained {len(rows_l):,} real clean_5b+tier2_recommended lenses.", t0)

    # Apply EXACT depth_stratified_q70 on ALL real lenses for 5-bin and 4-bin
    mask_5b = select_depth_stratified_quality(
        z50_l, sig_l, odds_l, depth_l, seeing_l, FROSTZ_EDGES_5BIN,
        keep_frac=0.70, n_depth_bins=10, n_seeing_bins=3,
    )
    mask_4b = select_depth_stratified_quality(
        z50_l, sig_l, odds_l, depth_l, seeing_l, FROSTZ_EDGES_4BIN,
        keep_frac=0.70, n_depth_bins=10, n_seeing_bins=3,
    )
    n_tot_5b = [int(mask_5b[:, k].sum()) for k in range(5)]
    n_tot_4b = [int(mask_4b[:, k].sum()) for k in range(4)]
    log(f"Real lens counts 5-bin: {n_tot_5b} (sum={sum(n_tot_5b):,})", t0)
    log(f"Real lens counts 4-bin: {n_tot_4b} (sum={sum(n_tot_4b):,})", t0)

    # Draw uniform subsample of n_wide_sample from union of kept 5-bin/4-bin lenses to fetch 6-band GAaP fluxes
    kept_any = np.any(mask_5b, axis=1) | np.any(mask_4b, axis=1)
    kept_idx = np.flatnonzero(kept_any)
    rng = np.random.default_rng(20261215)
    if kept_idx.size > n_wide_sample:
        sub_pos = np.sort(rng.choice(kept_idx, size=n_wide_sample, replace=False))
    else:
        sub_pos = kept_idx

    sub_rows = rows_l[sub_pos]
    sub_m5 = mask_5b[sub_pos]
    sub_m4 = mask_4b[sub_pos]
    sub_z50 = z50_l[sub_pos]

    # Fetch 6-band fluxes from phot_full memmap in sorted row order
    pf = ZSED_ROOT / "data" / "phot_full"
    f_mm = np.load(pf / "f.npy", mmap_mode="r")
    ok_mm = np.load(pf / "ok.npy", mmap_mode="r")
    ord_r = np.argsort(sub_rows)
    inv_ord = np.empty_like(ord_r)
    inv_ord[ord_r] = np.arange(ord_r.size)
    sr_sorted = sub_rows[ord_r]

    f_wide = np.empty((sr_sorted.size, 6), dtype=np.float32)
    ok_wide = np.empty((sr_sorted.size, 6), dtype=bool)
    for s in range(0, sr_sorted.size, 100_000):
        e = min(s + 100_000, sr_sorted.size)
        rr = sr_sorted[s:e]
        f_wide[s:e] = f_mm[rr]
        ok_wide[s:e] = ok_mm[rr]
    f_wide = f_wide[inv_ord]
    ok_wide = ok_wide[inv_ord]
    del mask_5b, mask_4b, rows_l, idx_l, z50_l, sig_l, odds_l, depth_l, seeing_l
    gc.collect()
    log(f"Fetched 6-band GAaP photometry for {len(f_wide):,} real depth_stratified_q70 wide lenses.", t0)

    # Load spectroscopic validation sample (spec.npz val + staged p3_deep_akl & p3_deep_akm fits)
    spec = np.load(ZSED_ROOT / "data" / "spec.npz", allow_pickle=True)
    sp_fits_np = np.load(tmp_dir / "r2w3_spec_fits.npz")
    sp_rows = sp_fits_np["sp_rows"]
    sp_zt = spec["z_true"][sp_rows].astype(np.float64)
    sp_pop = spec["pop"][sp_rows].astype(str)
    sp_c16 = spec["c16"][sp_rows].astype(np.int64)
    sp_f = spec["f"][sp_rows].astype(np.float32)
    sp_ok = spec["ok"][sp_rows].astype(bool)

    sp_models = {}
    for tag in ("p3_deep_akl", "p3_deep_akm"):
        sp_models[tag] = dict(
            z50=sp_fits_np[f"{tag}_z50"],
            sig_rel=sp_fits_np[f"{tag}_sig_rel"],
            odds=sp_fits_np[f"{tag}_odds"],
            mref=sp_fits_np[f"{tag}_mref"],
            fail=sp_fits_np[f"{tag}_fail"],
        )

    # Train 10x10 primary SOM (optimal occupancy for N_deep ~ 200-600) plus 15x15 & 20x20 resolution checks
    X_wide, ref_med, ref_std = build_6band_color_features(f_wide, ok_wide)
    X_spec, _, _ = build_6band_color_features(sp_f, sp_ok, ref_med, ref_std)

    log("Training 10x10 primary SOM plus 15x15 and 20x20 resolution-check SOMs on real wide-field lenses...", t0)
    W10 = train_batch_som(X_wide, grid_shape=(10, 10), n_epochs=25, seed=20261214)
    W15 = train_batch_som(X_wide, grid_shape=(15, 15), n_epochs=25, seed=20261215)
    W20 = train_batch_som(X_wide, grid_shape=(20, 20), n_epochs=25, seed=20261216)
    bmu_w10 = assign_som_bmu(X_wide, W10)
    bmu_s10 = assign_som_bmu(X_spec, W10)
    bmu_w15 = assign_som_bmu(X_wide, W15)
    bmu_s15 = assign_som_bmu(X_spec, W15)
    bmu_w20 = assign_som_bmu(X_wide, W20)
    bmu_s20 = assign_som_bmu(X_spec, W20)

    z_grid = np.linspace(0.0, 1.5, 301)

    def _select_spec_q70(model_dict: dict, edges: np.ndarray, b_idx: int) -> np.ndarray:
        base = (
            (model_dict["fail"] == 0)
            & np.isfinite(model_dict["z50"])
            & np.isfinite(model_dict["sig_rel"])
            & np.isfinite(model_dict["odds"])
            & (model_dict["mref"] >= 17.5)
            & (model_dict["mref"] <= 22.5)
            & (model_dict["z50"] >= edges[b_idx])
            & (model_dict["z50"] < edges[b_idx + 1])
        )
        idx_b = np.flatnonzero(base)
        if idx_b.size <= 10:
            return base
        r_sz = np.empty(idx_b.size, dtype=np.float64)
        r_sz[np.argsort(model_dict["sig_rel"][idx_b], kind="mergesort")] = np.linspace(0.0, 1.0, idx_b.size)
        r_od = np.empty(idx_b.size, dtype=np.float64)
        r_od[np.argsort(-model_dict["odds"][idx_b], kind="mergesort")] = np.linspace(0.0, 1.0, idx_b.size)
        score = r_sz + 0.35 * r_od
        n_keep = max(1, int(np.floor(0.70 * idx_b.size + 0.5)))
        out = np.zeros_like(base)
        out[idx_b[np.argpartition(score, n_keep - 1)[:n_keep]]] = True
        return out

    def _calibrate_scheme(scheme_name: str, edges: np.ndarray, sub_m: np.ndarray, n_real_counts: list[int]) -> dict:
        n_bins = edges.size - 1
        bins_out = []
        nz_curves = {}
        all_dz = []
        m_akl = sp_models["p3_deep_akl"]
        m_akm = sp_models["p3_deep_akm"]

        for b in range(n_bins):
            mw = sub_m[:, b]
            ms_all = _select_spec_q70(m_akl, edges, b)
            ms_deep = ms_all & (sp_pop == "deep")
            ms_akm_deep = _select_spec_q70(m_akm, edges, b) & (sp_pop == "deep")

            # Primary 10x10 SOM on p3_deep_akl (high wide-field occupancy even for sparse deep bins)
            som_deep_10 = compute_som_reweighted_nz(
                sp_zt[ms_deep], bmu_s10[ms_deep], bmu_w10[mw], z_grid,
                n_cells=100, bw_smooth=0.012, jk_ids=sp_c16[ms_deep],
            )
            som_all_10 = compute_som_reweighted_nz(
                sp_zt[ms_all], bmu_s10[ms_all], bmu_w10[mw], z_grid,
                n_cells=100, bw_smooth=0.012, jk_ids=sp_c16[ms_all],
            )
            # Resolution checks: 15x15 and 20x20 SOM
            som_deep_15 = compute_som_reweighted_nz(
                sp_zt[ms_deep], bmu_s15[ms_deep], bmu_w15[mw], z_grid,
                n_cells=225, bw_smooth=0.012, jk_ids=None,
            )
            som_deep_20 = compute_som_reweighted_nz(
                sp_zt[ms_deep], bmu_s20[ms_deep], bmu_w20[mw], z_grid,
                n_cells=400, bw_smooth=0.012, jk_ids=None,
            )
            # Prior-swap check p3_deep_akm on primary 10x10 SOM
            som_akm_10 = compute_som_reweighted_nz(
                sp_zt[ms_akm_deep], bmu_s10[ms_akm_deep], bmu_w10[mw], z_grid,
                n_cells=100, bw_smooth=0.012, jk_ids=None,
            )
            # Unweighted raw deep-field KDE (Wave 2 reference)
            nz_raw_deep, zm_raw_deep, zs_raw_deep = smooth_nz_histogram(
                sp_zt[ms_deep], np.ones(int(ms_deep.sum()), dtype=np.float64), z_grid, bw_smooth=0.015
            )

            # Principled deep-field uncertainty budget:
            # spatial JK + SOM-grid resolution (10x10 vs 15x15) + prior-swap (akl vs akm) + 0.004 CV floor
            # (som_all is recorded as diagnostic only; it carries DESI target-selection bias in z_mean/z_std)
            sig_dz_jk = som_deep_10["sigma_dz_jk"]
            sig_dz_som = max(
                abs(som_deep_15["z_mean"] - som_deep_10["z_mean"]),
                0.5 * abs(som_deep_20["z_mean"] - som_deep_10["z_mean"]),
            )
            sig_dz_prior = abs(som_akm_10["z_mean"] - som_deep_10["z_mean"])
            sig_dz_cv_floor = 0.004
            sig_dz_tot = float(np.sqrt(
                sig_dz_jk**2 + sig_dz_som**2 + sig_dz_prior**2 + sig_dz_cv_floor**2
            ))

            zstd = max(som_deep_10["z_std"], 1e-4)
            sig_st_jk = som_deep_10["sigma_std_jk"] / zstd
            sig_st_som = abs(som_deep_15["z_std"] - som_deep_10["z_std"]) / zstd
            sig_st_prior = abs(som_akm_10["z_std"] - som_deep_10["z_std"]) / zstd
            sig_st_tot = float(np.sqrt(sig_st_jk**2 + sig_st_som**2 + sig_st_prior**2 + 0.02**2))

            dz_spec = (m_akl["z50"][ms_all] - sp_zt[ms_all]) / (1.0 + sp_zt[ms_all])
            all_dz.append(dz_spec)
            sig_nmad = float(1.4826 * np.median(np.abs(dz_spec - np.median(dz_spec)))) if dz_spec.size else 0.0
            f_out = float(np.mean(np.abs(dz_spec) > 0.15)) if dz_spec.size else 0.0

            bins_out.append({
                "bin": b + 1,
                "z_edges": [float(edges[b]), float(edges[b + 1])],
                "n_real_lenses": int(n_real_counts[b]),
                "n_wide_som_sample": int(mw.sum()),
                "n_spec_all": int(ms_all.sum()),
                "n_spec_deep": int(ms_deep.sum()),
                "n_eff_som_deep": round(float(som_deep_10["n_eff"]), 1),
                "som_cov_deep_10x10": round(float(som_deep_10["cov_frac"]), 4),
                "som_cov_deep_15x15": round(float(som_deep_15["cov_frac"]), 4),
                "som_cov_deep_20x20": round(float(som_deep_20["cov_frac"]), 4),
                "som_cov_all_10x10": round(float(som_all_10["cov_frac"]), 4),
                "z_mean_phot_wide": round(float(np.mean(sub_z50[mw])), 5),
                "z_mean_raw_deep": round(float(zm_raw_deep), 5),
                "z_mean_som_deep": round(float(som_deep_10["z_mean"]), 5),
                "z_mean_som_deep_15x15": round(float(som_deep_15["z_mean"]), 5),
                "z_mean_som_deep_20x20": round(float(som_deep_20["z_mean"]), 5),
                "z_mean_som_deep_akm": round(float(som_akm_10["z_mean"]), 5),
                "z_mean_som_all": round(float(som_all_10["z_mean"]), 5),
                "dz_som_minus_raw_deep": round(float(som_deep_10["z_mean"] - zm_raw_deep), 5),
                "z_std_raw_deep": round(float(zs_raw_deep), 5),
                "z_std_som_deep": round(float(som_deep_10["z_std"]), 5),
                "z_std_som_all": round(float(som_all_10["z_std"]), 5),
                "sigma_dz_jk": round(float(sig_dz_jk), 5),
                "sigma_dz_som_grid": round(float(sig_dz_som), 5),
                "sigma_dz_prior": round(float(sig_dz_prior), 5),
                "sigma_dz_total": round(float(sig_dz_tot), 5),
                "sigma_stretch_total": round(float(sig_st_tot), 4),
                "n_jk_patches_deep": int(som_deep_10["n_jk_patches"]),
                "sigma_nmad": round(sig_nmad, 5),
                "outlier_frac": round(f_out, 5),
            })
            nz_curves[str(b + 1)] = {
                "z": [round(float(x), 4) for x in z_grid],
                "nz_som_deep": [round(float(x), 6) for x in som_deep_10["nz"]],
                "nz_som_deep_15x15": [round(float(x), 6) for x in som_deep_15["nz"]],
                "nz_som_all": [round(float(x), 6) for x in som_all_10["nz"]],
                "nz_raw_deep": [round(float(x), 6) for x in nz_raw_deep],
            }
            log(
                f"  [{scheme_name:20s} B{b+1}] N_deep={int(ms_deep.sum()):4d} cov10/15={som_deep_10['cov_frac']:.3f}/{som_deep_15['cov_frac']:.3f} | "
                f"z_raw={zm_raw_deep:.4f} -> z_som_deep={som_deep_10['z_mean']:.4f} (d={som_deep_10['z_mean']-zm_raw_deep:+.4f}) "
                f"| sig_z={som_deep_10['z_std']:.4f} | sig_dz_tot={sig_dz_tot:.4f} sig_st={sig_st_tot:.3f}",
                t0,
            )

        dz_cat = np.concatenate(all_dz)
        return {
            "n_bins": int(n_bins),
            "edges": [float(x) for x in edges],
            "global_sigma_nmad": round(float(1.4826 * np.median(np.abs(dz_cat - np.median(dz_cat)))), 5),
            "global_outlier_frac": round(float(np.mean(np.abs(dz_cat) > 0.15)), 5),
            "bins": bins_out,
            "nz_curves": nz_curves,
        }

    res = {
        "note": (
            "Full 15x15 (with 20x20 resolution check) SOM-reweighted nz_som_deep for real UNIONS "
            "clean_5b+tier2_recommended depth_stratified_q70 lenses (p3_deep_akl). Strictly for 3x2pt lens science."
        ),
        "n_wide_som_sample_total": int(len(f_wide)),
        "depth_stratified_q70": _calibrate_scheme("depth_stratified_q70", FROSTZ_EDGES_5BIN, sub_m5, n_tot_5b),
        "opt_4bin_strat_q70": _calibrate_scheme("opt_4bin_strat_q70", FROSTZ_EDGES_4BIN, sub_m4, n_tot_4b),
        "wall_time_s": round(time.time() - t0, 1),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    log(f"Saved SOM n(z) calibration to {out_path}.", t0)
    return res


# ---------------------------------------------------------------------------
# Mode 2A: Stage representative clean_5b+tier2_recommended sample for alpha_mag
# ---------------------------------------------------------------------------

def run_prep_alpha_sample(tmp_dir: Path, n_sample: int = 140_000, seed: int = 20261215) -> None:
    """Draw n_sample real clean_5b+tier2_recommended galaxies from phot_full with
    their exact (f, e, ok, depth, seeing) and save to $SLURM_TMPDIR/r2w3_alpha_sample.npz.
    """
    import h5py
    import healpy as hp
    from astropy.io import fits
    from bright_star_mask import (
        BIT_TIER2_RECOMMENDED,
        apply_burst5b_healpix_mask,
        load_burst5b_healpix_bitmask,
    )

    t0 = time.time()
    tmp_dir.mkdir(parents=True, exist_ok=True)
    log(f"Mode prep-alpha-sample: drawing {n_sample:,} real clean_5b+tier2_recommended galaxies...", t0)

    with h5py.File(HW_DATA_DIR / "unions_v2_multiband_sp_nside1024.h5", "r") as hf:
        fp_pix = hf["pix"][:]
        clean_5b = hf["clean_5b"][:].astype(bool)
        all_sp_mat = hf["features"][:].astype(np.float64)
        feat_names = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["feature_names"][:]]

    pix_5b = fp_pix[clean_5b]
    sp_5b = all_sp_mat[clean_5b]
    n_5b = len(pix_5b)
    depth_5b, seeing_5b = compute_composite_depth_and_seeing(sp_5b, feat_names)
    nside_b5, b5_pix, b5_bits = load_burst5b_healpix_bitmask()

    pf = ZSED_ROOT / "data" / "phot_full"
    f_mm = np.load(pf / "f.npy", mmap_mode="r")
    e_mm = np.load(pf / "e.npy", mmap_mode="r")
    ok_mm = np.load(pf / "ok.npy", mmap_mode="r")
    found_mm = np.load(pf / "found.npy", mmap_mode="r")
    N_tot = len(f_mm)

    with fits.open(SHAPE_FITS, memmap=True) as hdul:
        d = hdul[1].data
        ra_all = np.asarray(d["RA"], dtype=np.float32)
        dec_all = np.asarray(d["Dec"], dtype=np.float32)

    rng = np.random.default_rng(seed)
    n_draw = min(N_tot, int(n_sample * 10.0))
    cand = np.sort(rng.choice(N_tot, size=n_draw, replace=False))

    f_l, e_l, ok_l, dep_l, see_l = [], [], [], [], []
    n_kept = 0
    chunk = 500_000
    for s in range(0, len(cand), chunk):
        idx = cand[s : s + chunk]
        found = np.asarray(found_mm[idx])
        ok = np.asarray(ok_mm[idx])
        f = np.asarray(f_mm[idx], dtype=np.float32)
        e = np.asarray(e_mm[idx], dtype=np.float32)

        ok3 = found & (ok.sum(axis=1) >= 3) & ok[:, 3] & (f[:, 3] > 0)
        mi = flux_to_mag(f, ok)[:, 3]
        sane = (
            ok3
            & np.isfinite(mi)
            & (mi > 16.8)
            & (mi < 23.2)
            & np.all(np.isfinite(np.where(ok, f, 0.0)), axis=1)
            & np.all(np.isfinite(np.where(ok, e, 1.0)), axis=1)
            & (np.min(np.where(ok, e, 1.0), axis=1) > 1e-6)
        )
        sel = np.flatnonzero(sane)
        if sel.size == 0:
            continue
        rows_s = idx[sel]
        ra_s = ra_all[rows_s].astype(np.float64)
        dec_s = dec_all[rows_s].astype(np.float64)
        pix_s = hp.ang2pix(1024, ra_s, dec_s, lonlat=True)
        i5 = np.searchsorted(pix_5b, pix_s)
        in5 = (i5 < n_5b) & (pix_5b[np.minimum(i5, n_5b - 1)] == pix_s)
        if not np.any(in5):
            continue
        sel = sel[in5]
        ra_s = ra_s[in5]
        dec_s = dec_s[in5]
        i5 = i5[in5]
        krec = apply_burst5b_healpix_mask(ra_s, dec_s, nside_b5, b5_pix, b5_bits, bits=BIT_TIER2_RECOMMENDED)
        if not np.any(krec):
            continue
        sel = sel[krec]
        i5 = i5[krec]
        f_l.append(f[sel])
        e_l.append(e[sel])
        ok_l.append(ok[sel])
        dep_l.append(depth_5b[i5].astype(np.float32))
        see_l.append(seeing_5b[i5].astype(np.float32))
        n_kept += int(sel.size)
        if n_kept >= n_sample:
            break

    del ra_all, dec_all
    gc.collect()
    np.savez(
        tmp_dir / "r2w3_alpha_sample.npz",
        f=np.concatenate(f_l, axis=0)[:n_sample],
        e=np.concatenate(e_l, axis=0)[:n_sample],
        ok=np.concatenate(ok_l, axis=0)[:n_sample],
        depth=np.concatenate(dep_l, axis=0)[:n_sample],
        seeing=np.concatenate(see_l, axis=0)[:n_sample],
    )
    log(f"Saved {tmp_dir / 'r2w3_alpha_sample.npz'} ({min(n_kept, n_sample):,} galaxies).", t0)


# ---------------------------------------------------------------------------
# Mode 2B: Exact Flux-Perturbed Magnification Slopes alpha_mag (PyTorch)
# ---------------------------------------------------------------------------

def run_flux_perturbed_alpha_mag(
    out_path: Path,
    tmp_dir: Path,
    batch_size: int = 1024,
) -> dict:
    """Measure exact flux-perturbed magnification slopes alpha_mag through the
    local-percentile depth_stratified_q70 selection (5-bin and 4-bin) using
    exact production p3_deep_akl frostz inference on the staged sample.
    """
    import torch

    sys.path.insert(0, str(ZSED_ROOT / "wt" / "src"))
    from zsed_unions import model as zm

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    smp = np.load(tmp_dir / "r2w3_alpha_sample.npz")
    f0 = smp["f"].astype(np.float32)
    e0 = smp["e"].astype(np.float32)
    ok0 = smp["ok"].astype(bool)
    dep0 = smp["depth"].astype(np.float64)
    see0 = smp["seeing"].astype(np.float64)
    log(f"Mode alpha-mag: running on device={device} (n_sample={len(f0):,})...", t0)

    # Load exact production p3_deep_akl model (matching catalogue/p3_deep_akl/phot_full_learnt_*.parquet)
    M = zm.Model(device, K=0, G=6)
    M.load(ZSED_ROOT / "bank" / "p3_deep_akl" / "params.npz")
    with torch.no_grad():
        Phi = M.phi()

    def _run_frostz(f_arr: np.ndarray, e_arr: np.ndarray, ok_arr: np.ndarray, tag: str) -> dict[str, np.ndarray]:
        ts = time.time()
        mref = zm.ref_mag({"f": f_arr, "ok": ok_arr})
        N = len(f_arr)
        z50 = np.empty(N, dtype=np.float32)
        z16 = np.empty(N, dtype=np.float32)
        z84 = np.empty(N, dtype=np.float32)
        odds = np.empty(N, dtype=np.float32)
        fail = np.empty(N, dtype=bool)
        with torch.no_grad():
            for s in range(0, N, batch_size):
                end = min(s + batch_size, N)
                wf, wv, q, _ = M.data_tensors(f_arr[s:end], e_arr[s:end], ok_arr[s:end])
                Lzk = M.lnl_zk(Phi, wf, wv, q)
                lp = M.lnprior(mref[s:end], "learnt")
                lnp = torch.logsumexp(Lzk + lp, dim=2).cpu().numpy()
                sm = zm.summaries(lnp, M.zg)
                z50[s:end] = sm["z50"]
                z16[s:end] = sm["z16"]
                z84[s:end] = sm["z84"]
                odds[s:end] = sm["odds"]
                fail[s:end] = sm["fail"]
        sig_rel = (0.5 * (z84 - z16) / np.maximum(1.0 + z50, 1e-6)).astype(np.float32)
        log(f"  frostz p3_deep_akl '{tag}' completed in {time.time() - ts:.1f}s.", t0)
        return {
            "z50": z50,
            "sig_rel": sig_rel,
            "odds": odds,
            "fail": fail,
            "mref": np.asarray(mref, dtype=np.float32),
        }

    # Run base + exact perturbations: dk=0.01 (primary), dk=0.005 (step-size check), dk=0.01 Poisson error check
    runs = {
        "base": (1.00, 1.00),
        "p01": (1.02, 1.00),
        "m01": (0.98, 1.00),
        "p005": (1.01, 1.00),
        "m005": (0.99, 1.00),
        "p01_pe": (1.02, float(np.sqrt(1.02))),
        "m01_pe": (0.98, float(np.sqrt(0.98))),
    }
    res_runs = {}
    for rname, (fsc, esc) in runs.items():
        res_runs[rname] = _run_frostz(f0 * np.float32(fsc), e0 * np.float32(esc), ok0, rname)

    def _base_cut(r: dict[str, np.ndarray]) -> np.ndarray:
        return (~r["fail"]) & np.isfinite(r["mref"]) & (r["mref"] >= 17.5) & (r["mref"] <= 22.5)

    # Calibrate FIXED unperturbed (depth, seeing) stratum q70 thresholds on `base`
    r0 = res_runs["base"]
    bcut0 = _base_cut(r0)
    th_5b = calibrate_stratum_rank_thresholds(
        r0["z50"], r0["sig_rel"], r0["odds"], dep0, see0, FROSTZ_EDGES_5BIN,
        keep_frac=0.70, n_depth_bins=10, n_seeing_bins=3, base_mask=bcut0,
    )
    th_4b = calibrate_stratum_rank_thresholds(
        r0["z50"], r0["sig_rel"], r0["odds"], dep0, see0, FROSTZ_EDGES_4BIN,
        keep_frac=0.70, n_depth_bins=10, n_seeing_bins=3, base_mask=bcut0,
    )

    def _eval_scheme(scheme_name: str, th: dict) -> dict:
        n_bins = th["bin_edges"].size - 1
        _, b0 = apply_fixed_stratum_selection(r0["z50"], r0["sig_rel"], r0["odds"], dep0, see0, th, base_mask=bcut0)
        out_s = {}
        for cname, kp, km, dk in [
            ("full_dk0p01", "p01", "m01", 0.01),
            ("step_dk0p005", "p005", "m005", 0.005),
            ("poisson_err_dk0p01", "p01_pe", "m01_pe", 0.01),
        ]:
            rp, rm = res_runs[kp], res_runs[km]
            _, bp = apply_fixed_stratum_selection(rp["z50"], rp["sig_rel"], rp["odds"], dep0, see0, th, base_mask=_base_cut(rp))
            _, bm = apply_fixed_stratum_selection(rm["z50"], rm["sig_rel"], rm["odds"], dep0, see0, th, base_mask=_base_cut(rm))
            out_s[cname] = compute_paired_alpha_mag(b0, bp, bm, n_bins, dk)

        # Mechanism ablation at dk=0.01:
        # 1) flux_cut_only: perturb mref only, freeze (z50, sig_rel, odds) at base
        rp, rm = res_runs["p01"], res_runs["m01"]
        _, bp_f = apply_fixed_stratum_selection(r0["z50"], r0["sig_rel"], r0["odds"], dep0, see0, th, base_mask=_base_cut(rp))
        _, bm_f = apply_fixed_stratum_selection(r0["z50"], r0["sig_rel"], r0["odds"], dep0, see0, th, base_mask=_base_cut(rm))
        out_s["ablation_flux_cut_only"] = compute_paired_alpha_mag(b0, bp_f, bm_f, n_bins, 0.01)

        # 2) quality_only: perturb (sig_rel, odds), freeze (mref, z50) at base
        _, bp_q = apply_fixed_stratum_selection(r0["z50"], rp["sig_rel"], rp["odds"], dep0, see0, th, base_mask=bcut0)
        _, bm_q = apply_fixed_stratum_selection(r0["z50"], rm["sig_rel"], rm["odds"], dep0, see0, th, base_mask=bcut0)
        out_s["ablation_quality_threshold_only"] = compute_paired_alpha_mag(b0, bp_q, bm_q, n_bins, 0.01)

        # 3) z50_migration_only: perturb z50 only, freeze (mref, sig_rel, odds) at base
        _, bp_z = apply_fixed_stratum_selection(rp["z50"], r0["sig_rel"], r0["odds"], dep0, see0, th, base_mask=bcut0)
        _, bm_z = apply_fixed_stratum_selection(rm["z50"], r0["sig_rel"], r0["odds"], dep0, see0, th, base_mask=bcut0)
        out_s["ablation_z50_migration_only"] = compute_paired_alpha_mag(b0, bp_z, bm_z, n_bins, 0.01)

        log(f"=== {scheme_name} exact flux-perturbed alpha_mag (dk=0.01) ===", t0)
        for b in out_s["full_dk0p01"]["bins"]:
            bf = out_s["ablation_flux_cut_only"]["bins"][b["bin"] - 1]
            bq = out_s["ablation_quality_threshold_only"]["bins"][b["bin"] - 1]
            bz = out_s["ablation_z50_migration_only"]["bins"][b["bin"] - 1]
            log(
                f"  B{b['bin']} N0={b['n0']:5d} | alpha={b['alpha_mag_flux']:+.3f}+/-{b['alpha_mag_flux_err']:.3f} "
                f"(C_mag={b['C_mag_5s_minus_2']:+.3f}) | [flux={bf['alpha_mag_flux']:+.3f}, "
                f"qual={bq['alpha_mag_flux']:+.3f}, z50={bz['alpha_mag_flux']:+.3f}]",
                t0,
            )
        return out_s

    # Also compute baseline_5b_i22p5 (no q70 cut) for reference
    def _bidx_noq(r: dict[str, np.ndarray], edges: np.ndarray) -> np.ndarray:
        m = _base_cut(r) & (r["z50"] >= edges[0]) & (r["z50"] < edges[-1])
        bi = np.full(len(m), -1, dtype=np.int16)
        if np.any(m):
            bi[m] = np.clip(np.searchsorted(edges, r["z50"][m], side="right") - 1, 0, len(edges) - 2)
        return bi

    b0_base = _bidx_noq(r0, FROSTZ_EDGES_5BIN)
    bp_base = _bidx_noq(res_runs["p01"], FROSTZ_EDGES_5BIN)
    bm_base = _bidx_noq(res_runs["m01"], FROSTZ_EDGES_5BIN)

    out = {
        "model": "p3_deep_akl (--prior learnt, exact production catalogue model)",
        "selection": "clean_5b + tier2_recommended, 17.5 <= mref <= 22.5, FIXED unperturbed 10x3 (depth, seeing) q70 rank thresholds",
        "conventions": {
            "alpha_mag_flux": "0.5 * d ln N_cat / d kappa (d ln n_obs / dk = 2*(alpha_mag_flux - 1))",
            "C_mag_5s_minus_2": "2 * (alpha_mag_flux - 1) = 5 * s_eff - 2",
            "s_eff": "0.2 * d ln N_cat / d kappa",
        },
        "n_sample_buffer": int(len(f0)),
        "depth_stratified_q70": _eval_scheme("depth_stratified_q70", th_5b),
        "opt_4bin_strat_q70": _eval_scheme("opt_4bin_strat_q70", th_4b),
        "baseline_5b_i22p5_no_q70": compute_paired_alpha_mag(b0_base, bp_base, bm_base, 5, 0.01),
        "wall_time_s": round(time.time() - t0, 1),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    log(f"Saved flux-perturbed alpha_mag to {out_path}.", t0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["prep-parquet", "som-nz", "prep-alpha-sample", "alpha-mag"], required=True)
    ap.add_argument("--n-sample", type=int, default=140_000)
    ap.add_argument("--n-wide-som", type=int, default=600_000)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--tmp-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    tmp_dir = args.tmp_dir or Path(os.environ.get("SLURM_TMPDIR", "/tmp/r2w3_tmp"))
    if args.mode == "prep-parquet":
        run_prep_parquet(tmp_dir)
    elif args.mode == "som-nz":
        out = args.out or (R4_DATA_DIR / "wave10_frostz_som_nz.json")
        run_som_nz_calibration(out, tmp_dir, n_wide_sample=args.n_wide_som)
    elif args.mode == "prep-alpha-sample":
        run_prep_alpha_sample(tmp_dir, n_sample=args.n_sample)
    else:
        out = args.out or (R4_DATA_DIR / "wave10_frostz_alpha_mag.json")
        run_flux_perturbed_alpha_mag(out, tmp_dir, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
