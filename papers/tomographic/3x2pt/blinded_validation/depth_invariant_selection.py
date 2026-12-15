"""Depth-invariant photo-z lens selection operators for UNIONS frostz 3x2pt.

Addresses the Wave 5–7 finding that raw photo-z quality cuts (sigma_z/(1+z) <= 0.035,
odds >= 0.70) couple strongly to multi-band survey depth, blowing up w(theta) to
chi2/dof = 5.74 on real data and 53.56 on narcissus.population mocks.

Provides three complementary depth-invariant selection families:
  1. Homogeneous bright-limit / joint r-i-z completeness flux cuts well above the
     shallowest 5-band footprint corners.
  2. Depth-stratified local-percentile quality selection: keeps the best X% of
     (sigma_z/(1+z), odds) locally inside (depth, seeing) quantile strata per z-bin,
     enforcing d(f_sel)/d(depth) = 0 by construction.
  3. Depth-decorrelated sigma_z / sigma_{z,pred}(SP) ratio selection: regresses out
     the smooth log-sigma_z dependence on multi-band depth/seeing/dust and selects
     intrinsically sharp-SED (high-break / red-sequence) galaxies uniformly across
     the sky.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

FROSTZ_EDGES_5BIN = np.array([0.20, 0.33, 0.46, 0.59, 0.72, 0.85], dtype=np.float64)
FROSTZ_EDGES_4BIN = np.array([0.20, 0.36, 0.52, 0.68, 0.85], dtype=np.float64)
FROSTZ_EDGES_4BIN_TRIM = np.array([0.20, 0.35, 0.50, 0.65, 0.80], dtype=np.float64)

SP_DEPTH_COLS = ("depth_u", "depth_g", "depth_r", "depth_i", "depth_z", "seeing_T", "ebv_dust")


def compute_composite_depth_and_seeing(
    sp_features: np.ndarray,
    feature_names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Return standardized composite 5-band depth and r-band seeing_T per pixel."""
    name_to_idx = {str(n): i for i, n in enumerate(feature_names)}
    X = np.asarray(sp_features, dtype=np.float64)
    depth_z_list = []
    for col in ("depth_u", "depth_g", "depth_r", "depth_i", "depth_z"):
        if col in name_to_idx:
            c = X[:, name_to_idx[col]]
            fin = np.isfinite(c)
            med = float(np.nanmedian(c[fin])) if np.any(fin) else 0.0
            std = float(np.nanstd(c[fin])) if np.any(fin) else 1.0
            depth_z_list.append(np.where(fin, (c - med) / max(std, 1e-6), 0.0))
    if depth_z_list:
        depth_comp = np.mean(depth_z_list, axis=0)
    else:
        depth_comp = np.zeros(X.shape[0], dtype=np.float64)

    if "seeing_T" in name_to_idx:
        s = X[:, name_to_idx["seeing_T"]]
        fin = np.isfinite(s)
        med = float(np.nanmedian(s[fin])) if np.any(fin) else 0.0
        std = float(np.nanstd(s[fin])) if np.any(fin) else 1.0
        seeing_comp = np.where(fin, (s - med) / max(std, 1e-6), 0.0)
    else:
        seeing_comp = np.zeros(X.shape[0], dtype=np.float64)
    return depth_comp, seeing_comp


def extract_depth_design_matrix(
    sp_features: np.ndarray,
    feature_names: Sequence[str],
    cols: Sequence[str] = SP_DEPTH_COLS,
) -> np.ndarray:
    """Extract standardized survey-property design matrix (N, D) for depth decorrelation."""
    name_to_idx = {str(n): i for i, n in enumerate(feature_names)}
    X = np.asarray(sp_features, dtype=np.float64)
    out = []
    for col in cols:
        if col in name_to_idx:
            c = X[:, name_to_idx[col]]
            fin = np.isfinite(c)
            med = float(np.nanmedian(c[fin])) if np.any(fin) else 0.0
            std = float(np.nanstd(c[fin])) if np.any(fin) else 1.0
            out.append(np.where(fin, (c - med) / max(std, 1e-6), 0.0))
    if not out:
        return np.zeros((X.shape[0], 1), dtype=np.float64)
    return np.column_stack(out)


def select_depth_stratified_quality(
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
) -> np.ndarray:
    """Select the best `keep_frac` of photo-z quality locally inside (depth, seeing) strata.

    Inside each tomographic bin and each `(depth_quantile, seeing_quantile)` cell,
    ranks objects by composite quality score `rank(sig_z/(1+z)) + odds_weight * rank(-odds)`
    and keeps the lowest-score `keep_frac` fraction. Because every (depth, seeing) cell
    keeps the exact same fraction `keep_frac`, the selection is depth-invariant by
    construction (`d f_sel / d depth = 0`).

    Returns boolean array of shape `(N, n_bins)`.
    """
    z_phot = np.asarray(z_phot, dtype=np.float64)
    sig_z_rel = np.asarray(sig_z_rel, dtype=np.float64)
    odds = np.asarray(odds, dtype=np.float64)
    depth_per_obj = np.asarray(depth_per_obj, dtype=np.float64)
    seeing_per_obj = np.asarray(seeing_per_obj, dtype=np.float64)
    edges = np.asarray(bin_edges, dtype=np.float64)
    n_bins = edges.size - 1
    n = z_phot.shape[0]
    if base_mask is None:
        base = np.isfinite(z_phot) & np.isfinite(sig_z_rel) & np.isfinite(odds)
    else:
        base = np.asarray(base_mask, dtype=bool) & np.isfinite(z_phot) & np.isfinite(sig_z_rel) & np.isfinite(odds)

    out = np.zeros((n, n_bins), dtype=bool)
    if not (0.0 < keep_frac <= 1.0):
        raise ValueError(f"keep_frac must be in (0, 1], got {keep_frac}")

    for b in range(n_bins):
        in_b = base & (z_phot >= edges[b]) & (z_phot < edges[b + 1])
        idx_b = np.flatnonzero(in_b)
        if idx_b.size == 0:
            continue
        if keep_frac >= 1.0:
            out[idx_b, b] = True
            continue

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
            s_cell = np.zeros_like(d_cell)

        cell_id = d_cell * max(n_seeing_bins, 1) + s_cell
        n_cells = n_depth_bins * max(n_seeing_bins, 1)

        sz_b = sig_z_rel[idx_b]
        od_b = odds[idx_b]
        keep_local = np.zeros(idx_b.size, dtype=bool)
        for cid in range(n_cells):
            m_c = cell_id == cid
            loc = np.flatnonzero(m_c)
            m_n = loc.size
            if m_n == 0:
                continue
            if m_n == 1:
                keep_local[loc] = True
                continue
            # Composite rank score: lower is better (smaller sig_z, higher odds)
            r_sz = np.empty(m_n, dtype=np.float64)
            r_sz[np.argsort(sz_b[loc], kind="mergesort")] = np.linspace(0.0, 1.0, m_n)
            if odds_weight > 0.0:
                r_od = np.empty(m_n, dtype=np.float64)
                r_od[np.argsort(-od_b[loc], kind="mergesort")] = np.linspace(0.0, 1.0, m_n)
                score = r_sz + odds_weight * r_od
            else:
                score = r_sz
            n_keep = max(1, int(np.floor(keep_frac * m_n + 0.5)))
            thresh_idx = np.argpartition(score, n_keep - 1)[:n_keep]
            keep_local[loc[thresh_idx]] = True

        out[idx_b[keep_local], b] = True
    return out


def select_depth_decorrelated_sigma_z(
    z_phot: np.ndarray,
    sig_z_rel: np.ndarray,
    sp_design_per_obj: np.ndarray,
    bin_edges: Sequence[float] = FROSTZ_EDGES_5BIN,
    *,
    keep_frac: float = 0.70,
    l2: float = 10.0,
    base_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Regress log(sig_z/(1+z)) on survey-property features per z-bin and cut on
    the depth-decorrelated ratio `r_sig = sig_z_rel / sig_z_pred(SP)` at its
    `keep_frac` quantile.

    Returns `(mask_bool (N, n_bins), beta_by_bin)`.
    """
    z_phot = np.asarray(z_phot, dtype=np.float64)
    sig_z_rel = np.asarray(sig_z_rel, dtype=np.float64)
    X_sp = np.asarray(sp_design_per_obj, dtype=np.float64)
    edges = np.asarray(bin_edges, dtype=np.float64)
    n_bins = edges.size - 1
    n = z_phot.shape[0]
    if base_mask is None:
        base = np.isfinite(z_phot) & np.isfinite(sig_z_rel) & (sig_z_rel > 0)
    else:
        base = np.asarray(base_mask, dtype=bool) & np.isfinite(z_phot) & np.isfinite(sig_z_rel) & (sig_z_rel > 0)

    out = np.zeros((n, n_bins), dtype=bool)
    betas: dict[int, np.ndarray] = {}
    d_feat = X_sp.shape[1]

    for b in range(n_bins):
        in_b = base & (z_phot >= edges[b]) & (z_phot < edges[b + 1])
        idx_b = np.flatnonzero(in_b)
        if idx_b.size == 0:
            continue
        y = np.log(np.maximum(sig_z_rel[idx_b], 1e-5))
        Xb = np.column_stack([np.ones(idx_b.size, dtype=np.float64), X_sp[idx_b]])
        # Ridge regression on standardized SP features (unpenalized intercept)
        reg = np.diag([0.0] + [float(l2)] * d_feat)
        beta = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y)
        betas[b] = beta
        log_pred = Xb @ beta
        ratio = np.exp(y - log_pred)
        q_cut = float(np.quantile(ratio, keep_frac))
        out[idx_b[ratio <= q_cut], b] = True
    return out, betas


def depth_selection_coupling_slope(
    kept_mask_1d: np.ndarray,
    base_mask_1d: np.ndarray,
    depth_per_obj: np.ndarray,
    n_bins: int = 8,
) -> dict[str, float]:
    """Measure the fractional selection variation vs local composite depth (in units of sigma_depth).

    A depth-invariant selection has `slope_per_sigma_depth ~ 0` and `max_min_frac_diff ~ 0`.
    """
    base = np.asarray(base_mask_1d, dtype=bool)
    kept = np.asarray(kept_mask_1d, dtype=bool) & base
    d = np.asarray(depth_per_obj, dtype=np.float64)[base]
    k = kept[base].astype(np.float64)
    if d.size < n_bins * 5:
        return {"slope_per_sigma_depth": 0.0, "max_min_frac_diff": 0.0, "mean_frac": float(np.mean(k)) if k.size else 0.0}
    edges = np.quantile(d, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0] -= 1e-9
    edges[-1] += 1e-9
    d_mids, fracs = [], []
    for j in range(n_bins):
        m = (d >= edges[j]) & (d < edges[j + 1])
        if np.any(m):
            d_mids.append(float(np.mean(d[m])))
            fracs.append(float(np.mean(k[m])))
    d_mids_a = np.asarray(d_mids, dtype=np.float64)
    fracs_a = np.asarray(fracs, dtype=np.float64)
    slope = float(np.polyfit(d_mids_a, fracs_a, 1)[0]) if d_mids_a.size >= 2 else 0.0
    return {
        "slope_per_sigma_depth": round(slope, 5),
        "max_min_frac_diff": round(float(np.max(fracs_a) - np.min(fracs_a)), 5),
        "mean_frac": round(float(np.mean(k)), 5),
    }
