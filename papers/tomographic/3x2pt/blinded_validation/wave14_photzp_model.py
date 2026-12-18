#!/usr/bin/env python3
"""River 4 Wave 14: Multi-survey g/r/i/z/z2 Photometric Zero-Point, Footprint-Boundary,
and North-vs-South n_L(z) Forensics Model Utilities.

Pure, shear-free mathematical helpers used by `wave14_prep_locus_maps.py`,
`wave14_photzp_forensics_and_wsys.py`, and unit tests.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def fit_stellar_locus_residual(
    x_color: np.ndarray,
    y_color: np.ndarray,
    *,
    deg: int = 3,
    n_iter: int = 3,
    sigma_clip: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a robust sigma-clipped polynomial stellar locus y(x) and return residuals.

    Parameters
    ----------
    x_color : array-like
        Reference colour (e.g. g-r or r-i), centered internally.
    y_color : array-like
        Target colour whose regional zero-point offset is measured.
    deg : int
        Polynomial degree (default 3, matching UNIONS lens stellar-locus recipe).
    n_iter : int
        Number of 3-sigma MAD clipping passes.
    sigma_clip : float
        MAD-sigma clipping threshold.

    Returns
    -------
    resid : ndarray
        Per-star residual y - poly(x), NaN where inputs are non-finite.
    inlier : ndarray[bool]
        Boolean mask of stars surviving sigma clipping.
    coeffs : ndarray
        Polynomial coefficients in centered x = x_color - x_med.
    """
    x = np.asarray(x_color, dtype=np.float64)
    y = np.asarray(y_color, dtype=np.float64)
    finite = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(finite)) < deg + 10:
        return np.full_like(y, np.nan), np.zeros(len(y), dtype=bool), np.zeros(deg + 1, dtype=np.float64)

    x_med = float(np.median(x[finite]))
    xc = x - x_med
    ok = finite.copy()
    coeffs = np.zeros(deg + 1, dtype=np.float64)
    resid = np.full_like(y, np.nan)
    for _ in range(max(int(n_iter), 1)):
        if int(np.sum(ok)) < deg + 5:
            break
        coeffs = np.polyfit(xc[ok], y[ok], deg)
        resid[finite] = y[finite] - np.polyval(coeffs, xc[finite])
        med_r = float(np.median(resid[ok]))
        mad = 1.4826 * float(np.median(np.abs(resid[ok] - med_r)))
        mad = max(mad, 1e-6)
        ok = finite & (np.abs(resid - med_r) < sigma_clip * mad)
    return resid, ok, coeffs


def aggregate_pixel_medians(
    pix_ids: np.ndarray,
    values: np.ndarray,
    npix: int,
    *,
    min_count: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-pixel median and count on a HEALPix map (returning NaN below min_count)."""
    p = np.asarray(pix_ids, dtype=np.int64)
    v = np.asarray(values, dtype=np.float64)
    good = np.isfinite(v) & (p >= 0) & (p < npix)
    p = p[good]
    v = v[good]

    med_map = np.full(npix, np.nan, dtype=np.float64)
    cnt_map = np.zeros(npix, dtype=np.int32)
    if len(p) == 0:
        return med_map, cnt_map

    order = np.argsort(p, kind="mergesort")
    ps = p[order]
    vs = v[order]
    uniq, start_idx, counts = np.unique(ps, return_index=True, return_counts=True)
    cnt_map[uniq] = counts.astype(np.int32)
    for u, s0, c in zip(uniq, start_idx, counts):
        if c >= min_count:
            med_map[u] = float(np.median(vs[s0 : s0 + c]))
    return med_map, cnt_map


def build_survey_boundary_features(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    sp_mat: np.ndarray,
    feat_names: list[str],
) -> tuple[np.ndarray, list[str]]:
    """Construct explicit multi-survey footprint-boundary and Dec-strip indicator features.

    Captures discrete UNIONS multi-survey edges where g (WHIGS/HSC), r (CFIS),
    i (PS1/HSC), z (WISHES/HSC), and z2 (PS1) change provenance or depth regime.
    """
    dec = np.asarray(dec_deg, dtype=np.float64)
    ra = np.asarray(ra_deg, dtype=np.float64)
    f_ok_g = sp_mat[:, feat_names.index("f_ok_g")]
    f_ok_i = sp_mat[:, feat_names.index("f_ok_i")]
    f_ok_z = sp_mat[:, feat_names.index("f_ok_z")]
    f_ok_z2 = sp_mat[:, feat_names.index("f_ok_z2")]
    depth_g = sp_mat[:, feat_names.index("depth_g")]
    depth_r = sp_mat[:, feat_names.index("depth_r")]
    depth_i = sp_mat[:, feat_names.index("depth_i")]
    depth_z = sp_mat[:, feat_names.index("depth_z")]
    depth_z2 = sp_mat[:, feat_names.index("depth_z2")]

    # Discrete coverage/provenance flags and depth contrasts across survey boundaries
    has_hsc_z = (f_ok_z > 0.5).astype(np.float64)
    has_ps1_z2 = (f_ok_z2 > 0.5).astype(np.float64)
    both_z_z2 = ((f_ok_z > 0.5) & (f_ok_z2 > 0.5)).astype(np.float64)
    dec_north_step = (dec >= float(np.median(dec))).astype(np.float64)
    dec_gt_40 = (dec >= 40.0).astype(np.float64)
    dec_gt_50 = (dec >= 50.0).astype(np.float64)
    # Colour-depth mismatch proxies (depth_g - depth_r, depth_r - depth_i, depth_i - depth_z)
    d_gr = np.nan_to_num(depth_g - depth_r, nan=0.0)
    d_ri = np.nan_to_num(depth_r - depth_i, nan=0.0)
    d_iz = np.nan_to_num(depth_i - depth_z, nan=0.0)
    d_zz2 = np.nan_to_num(depth_z - depth_z2, nan=0.0)
    # Smooth sky-position basis (sin/cos RA, Dec) for diagnostic variance decomposition only
    dec_norm = (dec - float(np.mean(dec))) / max(float(np.std(dec)), 1e-6)
    ra_rad = np.deg2rad(ra)

    names = [
        "has_hsc_z",
        "has_ps1_z2",
        "both_z_z2",
        "dec_north_step",
        "dec_gt_40",
        "dec_gt_50",
        "depth_g_minus_r",
        "depth_r_minus_i",
        "depth_i_minus_z",
        "depth_z_minus_z2",
        "dec_norm",
        "sin_ra",
        "cos_ra",
    ]
    mat = np.column_stack([
        has_hsc_z,
        has_ps1_z2,
        both_z_z2,
        dec_north_step,
        dec_gt_40,
        dec_gt_50,
        d_gr,
        d_ri,
        d_iz,
        d_zz2,
        dec_norm,
        np.sin(ra_rad),
        np.cos(ra_rad),
    ])
    return mat, names


def decompose_delta_g_variance(
    delta_g: np.ndarray,
    groups: dict[str, np.ndarray],
    *,
    l2: float = 1e-2,
) -> dict[str, Any]:
    """Quantify R^2 and partial/incremental R^2 of overdensity delta_g across feature groups.

    Uses standardized ridge regression (small l2 for numerical stability) to report:
      - solo R^2 for each group alone
      - full R^2 for all groups combined
      - unique (semi-partial) Delta R^2 = R^2(all) - R^2(all without group g)
    """
    y = np.asarray(delta_g, dtype=np.float64)
    y = y - np.mean(y)
    var_y = max(float(np.mean(y * y)), 1e-18)

    def _fit_r2(X_raw: np.ndarray) -> float:
        X = np.asarray(X_raw, dtype=np.float64)
        if X.ndim == 1:
            X = X[:, None]
        if X.shape[1] == 0:
            return 0.0
        mu = np.nanmean(X, axis=0)
        sd = np.nanstd(X, axis=0)
        sd = np.where(sd > 1e-12, sd, 1.0)
        Xs = np.where(np.isfinite(X), (X - mu) / sd, 0.0)
        n, p = Xs.shape
        A = (Xs.T @ Xs) / n + l2 * np.eye(p)
        b = (Xs.T @ y) / n
        w = np.linalg.solve(A, b)
        yhat = Xs @ w
        mse = float(np.mean((y - yhat) ** 2))
        return max(0.0, 1.0 - mse / var_y)

    gnames = list(groups.keys())
    solo = {g: round(_fit_r2(groups[g]), 6) for g in gnames}
    all_X = np.hstack([np.asarray(groups[g], dtype=np.float64) for g in gnames])
    r2_all = _fit_r2(all_X)

    unique = {}
    for g in gnames:
        others = [np.asarray(groups[k], dtype=np.float64) for k in gnames if k != g]
        r2_without = _fit_r2(np.hstack(others)) if others else 0.0
        unique[g] = round(max(0.0, r2_all - r2_without), 6)

    return {
        "r2_all": round(r2_all, 6),
        "r2_solo": solo,
        "delta_r2_unique": unique,
    }


def predict_xlens_after_wsys(
    xlens_before: float,
    w_before: np.ndarray,
    w_after: np.ndarray,
    band_mask: np.ndarray,
) -> dict[str, float]:
    """Predict post-w_sys X_lens from the fractional change in w(theta).

    Since galaxy-galaxy lensing gamma_t is insensitive to lens-only imaging systematics
    at first order (b_gt unchanged), reducing spurious w(theta) power scales
    X_lens = b_gt / b_w by sqrt(w_before / w_after).
    """
    wb = np.asarray(w_before, dtype=np.float64)[band_mask]
    wa = np.asarray(w_after, dtype=np.float64)[band_mask]
    valid = (wb > 0) & (wa > 0)
    if not np.any(valid):
        return {
            "rel_dw_mean": 0.0,
            "w_ratio_after_over_before": 1.0,
            "xlens_before": round(float(xlens_before), 4),
            "xlens_pred_after": round(float(xlens_before), 4),
        }
    ratio = float(np.mean(wa[valid] / wb[valid]))
    dw = float(np.mean((wa[valid] - wb[valid]) / wb[valid]))
    xl_after = float(xlens_before) / np.sqrt(max(ratio, 1e-6))
    return {
        "rel_dw_mean": round(dw, 5),
        "w_ratio_after_over_before": round(ratio, 5),
        "xlens_before": round(float(xlens_before), 4),
        "xlens_pred_after": round(xl_after, 4),
    }


def predict_ns_w_split_from_nz(w_eff_north: float, w_eff_south: float) -> float:
    """Predict fractional North-vs-South w(theta) split (w_N - w_S) / w_avg from Limber W_eff.

    In Limber projection, w(theta) ~ ∫ n(z)^2 dz = 1 / W_eff, so
    (w_N - w_S) / w_avg = (1/W_N - 1/W_S) / (0.5*(1/W_N + 1/W_S)) = 2*(W_S - W_N)/(W_S + W_N).
    """
    wn = max(float(w_eff_north), 1e-12)
    ws = max(float(w_eff_south), 1e-12)
    return float(2.0 * (ws - wn) / (ws + wn))
