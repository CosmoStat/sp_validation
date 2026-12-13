#!/usr/bin/env python
"""Systematics template diagnostics and spatially cross-validated 3D imaging weights.

Measures sensitivity of LSx v0.92 galaxy overdensity in each 3D redshift slice to:
  - Imaging depth: galdepth_g, galdepth_r, galdepth_z
  - Seeing: psfsize_r
  - Galactic extinction: ebv
  - Stellar density: stardens
  - SPHEREx coverage & background: spx_nobs, spx_zodi

Derives cross-validated linear-log-density (ridge) weights `w_cv` per region and slice
using 5-fold spatial block cross-validation (grouped by NSIDE=8 HEALPix super-pixels so
adjacent pixels never leak between train and validation folds), comparing against:
  - unweighted (`w = 1`)
  - selection weight only (`w_sel`)
  - shipped release weights (`w_r2 = w_sel * w_sys`)
  - cross-validated 3D weights (`w_cv = w_sel * w_sys_cv`)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import healpy as hp
import numpy as np
from astropy.io import fits

from fullshape_obs import DEFAULT_SLICES, REGION_MAP_PREFIX, REGION_NAMES, SYSTEMATIC_TEMPLATES
from fullshape_obs.utils import write_json

DEFAULT_MAPS_FITS = Path(
    "/project/6001537/cmurray/spherex-allsky/subsets/"
    "LSx_v0.92_maps_rband_2026-12-09/LSx_v0.92_maps_rband_for_Hudson/LSx_v0.92_maps_n256.fits"
)


def load_region_templates(maps_fits: Path, region: int) -> dict[str, np.ndarray]:
    """Load NSIDE-256 RING systematics maps and mask for one region."""
    prefix = REGION_MAP_PREFIX[region]
    out: dict[str, np.ndarray] = {}
    with fits.open(maps_fits) as hdul:
        data = hdul[1].data
        out["fracA"] = np.asarray(data[f"{prefix}_fracA"], dtype=np.float64).ravel()
        out["amask"] = np.asarray(data[f"{prefix}_amask"], dtype=np.float64).ravel()
        for tmpl in SYSTEMATIC_TEMPLATES:
            col = f"{prefix}_{tmpl}"
            if col in data.names:
                out[tmpl] = np.asarray(data[col], dtype=np.float64).ravel()
    return out


def _trend_1d(
    delta: np.ndarray,
    ran_cnt: np.ndarray,
    tvals: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute quantile-binned 1D overdensity trend delta(template) and slope."""
    q = np.linspace(0.02, 0.98, n_bins + 1)
    edges = np.quantile(tvals, q)
    # Ensure strictly monotonic edges
    edges = np.unique(edges)
    if edges.size < 4:
        return {"x": [], "y": [], "yerr": [], "chi2_null": 0.0, "dof": 0, "slope_per_sigma": 0.0}

    x_med, y_mean, y_err = [], [], []
    for i in range(edges.size - 1):
        m = (tvals >= edges[i]) & (tvals < edges[i + 1])
        if np.sum(m) < 20:
            continue
        w = ran_cnt[m]
        mu = float(np.average(delta[m], weights=w))
        var = float(np.average((delta[m] - mu) ** 2, weights=w)) / max(1.0, float(np.sum(m)) - 1.0)
        x_med.append(float(np.median(tvals[m])))
        y_mean.append(mu)
        y_err.append(float(np.sqrt(max(var, 1e-12))))

    y_arr = np.asarray(y_mean)
    e_arr = np.asarray(y_err)
    chi2 = float(np.sum((y_arr / e_arr) ** 2)) if y_arr.size else 0.0

    # Weighted linear slope per template standard deviation
    t_std = float(np.std(tvals))
    if t_std > 0:
        z_t = (tvals - np.average(tvals, weights=ran_cnt)) / t_std
        slope = float(np.sum(ran_cnt * z_t * delta) / np.sum(ran_cnt * z_t * z_t))
    else:
        slope = 0.0

    return {
        "x": x_med,
        "y": y_mean,
        "yerr": y_err,
        "chi2_null": chi2,
        "dof": int(y_arr.size),
        "slope_per_sigma": slope,
    }


def fit_cv_ridge_weights(
    gal_cnt: np.ndarray,
    ran_cnt: np.ndarray,
    X_raw: np.ndarray,
    pix256: np.ndarray,
    n_folds: int = 5,
    alphas: tuple[float, ...] = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4),
    clip: tuple[float, float] = (0.2, 5.0),
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit spatially cross-validated ridge regression on pixel overdensity.

    Groups pixels into NSIDE=8 super-pixels (each ~53 deg^2) and assigns deterministic
    spatial folds so correlated LSS / systematics never leak across folds.
    Returns (w_pix_cv, diagnostics).
    """
    n_pix, n_feat = X_raw.shape
    # Group by NSIDE=8 RING pixel (convert RING -> NEST -> shift -> fold)
    nest256 = hp.ring2nest(256, pix256)
    nest8 = nest256 >> (2 * (8 - 3))  # 256 = 2^8, 8 = 2^3 -> shift by 10 bits
    uniq_blocks = np.unique(nest8)
    rng = np.random.default_rng(42)
    block_folds = rng.integers(0, n_folds, size=uniq_blocks.size)
    fold_map = dict(zip(uniq_blocks.tolist(), block_folds.tolist()))
    folds = np.array([fold_map[int(b)] for b in nest8], dtype=np.int32)

    # Target: relative density ratio y = (gal / mean_ratio) - 1, weighted by ran_cnt
    ratio_mean = float(np.sum(gal_cnt) / np.sum(ran_cnt))
    y = (gal_cnt / (ratio_mean * ran_cnt)) - 1.0
    w = ran_cnt / np.mean(ran_cnt)

    # Standardize features globally (weighted)
    mu_x = np.average(X_raw, axis=0, weights=w)
    sd_x = np.sqrt(np.average((X_raw - mu_x) ** 2, axis=0, weights=w))
    sd_x = np.where(sd_x > 1e-12, sd_x, 1.0)
    X = (X_raw - mu_x) / sd_x

    # Add intercept column (unpenalized)
    X_aug = np.column_stack([np.ones(n_pix), X])
    reg_eye = np.eye(n_feat + 1)
    reg_eye[0, 0] = 0.0

    # Baseline out-of-fold weighted MSE (predicting 0)
    baseline_mse = float(np.average(y ** 2, weights=w))

    cv_scores: dict[float, float] = {}
    oof_preds: dict[float, np.ndarray] = {}
    for alpha in alphas:
        pred = np.zeros(n_pix, dtype=np.float64)
        for f in range(n_folds):
            tr = folds != f
            va = folds == f
            if not np.any(va) or not np.any(tr):
                continue
            Xtr = X_aug[tr]
            wtr = w[tr]
            ytr = y[tr]
            A = (Xtr.T * wtr) @ Xtr + alpha * np.sum(wtr) * reg_eye
            b = (Xtr.T * wtr) @ ytr
            beta = np.linalg.solve(A, b)
            pred[va] = X_aug[va] @ beta
        mse = float(np.average((y - pred) ** 2, weights=w))
        cv_scores[float(alpha)] = mse
        oof_preds[float(alpha)] = pred

    best_alpha = min(cv_scores, key=cv_scores.get)
    best_mse = cv_scores[best_alpha]
    r2_oof = 1.0 - best_mse / baseline_mse if baseline_mse > 0 else 0.0

    # Refit on full region with best_alpha
    A_full = (X_aug.T * w) @ X_aug + best_alpha * np.sum(w) * reg_eye
    b_full = (X_aug.T * w) @ y
    beta_full = np.linalg.solve(A_full, b_full)
    pred_full = X_aug @ beta_full

    # Convert predicted relative overdensity into multiplicative weight 1 / (1 + pred)
    # Only apply if CV shows genuine positive out-of-fold R^2; otherwise keep unity.
    if r2_oof > 1e-4:
        w_pix = 1.0 / np.clip(1.0 + pred_full, 1.0 / clip[1], 1.0 / clip[0])
        w_pix = np.clip(w_pix, clip[0], clip[1])
        # Normalize so mean weighted galaxy count is preserved
        w_pix *= float(np.sum(gal_cnt) / np.sum(gal_cnt * w_pix))
    else:
        w_pix = np.ones(n_pix, dtype=np.float64)

    diag = {
        "n_pixels": int(n_pix),
        "n_blocks_nside8": int(uniq_blocks.size),
        "best_alpha": float(best_alpha),
        "baseline_mse": baseline_mse,
        "best_oof_mse": best_mse,
        "oof_r2": float(r2_oof),
        "applied": bool(r2_oof > 1e-4),
        "beta_std": beta_full[1:].tolist(),
        "w_pix_p05_p50_p95": [float(np.quantile(w_pix, q)) for q in (0.05, 0.50, 0.95)],
        "w_pix_std": float(np.std(w_pix)),
        "cv_curve": {str(k): v for k, v in cv_scores.items()},
    }
    return w_pix, diag


def analyze_slice_systematics(
    slice_name: str,
    gal_npz: Path,
    ran_npz: Path,
    maps_fits: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Run full systematics template analysis and CV weight derivation for one slice."""
    gal = np.load(gal_npz)
    ran = np.load(ran_npz)

    n_pix_all = hp.nside2npix(256)
    g_pix = gal["pix256"]
    g_reg = gal["region"]
    w_r2 = gal["w"].astype(np.float64)
    w_sel = gal["w_sel"].astype(np.float64)
    r_pix = ran["pix256"]
    r_reg = ran["region"]

    # Array of per-galaxy CV weights to save
    w_cv_gal = w_sel.copy()
    w_sys_cv_maps: dict[str, np.ndarray] = {}

    results: dict[str, Any] = {
        "slice": slice_name,
        "templates": list(SYSTEMATIC_TEMPLATES),
        "regions": {},
    }

    for reg in (0, 1, 2):
        reg_name = REGION_NAMES[reg]
        mg = g_reg == reg
        mr = r_reg == reg
        if np.sum(mg) < 1000 or np.sum(mr) < 1000:
            continue

        tmaps = load_region_templates(maps_fits, reg)
        # Pixel counts in this region
        rcnt = np.bincount(r_pix[mr], minlength=n_pix_all).astype(np.float64)
        g_unw = np.bincount(g_pix[mg], minlength=n_pix_all).astype(np.float64)
        g_sel = np.bincount(g_pix[mg], weights=w_sel[mg], minlength=n_pix_all).astype(np.float64)
        g_r2 = np.bincount(g_pix[mg], weights=w_r2[mg], minlength=n_pix_all).astype(np.float64)

        # Valid pixels: have randoms, amask > 0, and finite templates
        ok = (rcnt > 0) & (tmaps["amask"] > 0)
        avail_tmpls = [t for t in SYSTEMATIC_TEMPLATES if t in tmaps]
        for t in avail_tmpls:
            ok &= np.isfinite(tmaps[t])
        pix_idx = np.where(ok)[0]

        X_raw = np.column_stack([tmaps[t][pix_idx] for t in avail_tmpls])
        # Use log10(spx_nobs) and log10(stardens + 1) for cleaner linearity
        for j, t in enumerate(avail_tmpls):
            if t == "spx_nobs":
                X_raw[:, j] = np.log10(np.maximum(X_raw[:, j], 1.0))
            elif t == "stardens":
                X_raw[:, j] = np.log10(np.maximum(X_raw[:, j], 1.0))

        # Fit CV ridge weights on top of w_sel (matching how w_sys is defined on top of w_sel)
        w_pix_cv, cv_diag = fit_cv_ridge_weights(g_sel[pix_idx], rcnt[pix_idx], X_raw, pix_idx)
        w_map = np.ones(n_pix_all, dtype=np.float64)
        w_map[pix_idx] = w_pix_cv
        w_sys_cv_maps[f"w_sys_cv_reg{reg}"] = w_map.astype(np.float32)

        # Assign per-galaxy w_cv = w_sel * w_sys_cv
        w_cv_gal[mg] = w_sel[mg] * w_map[g_pix[mg]]
        g_cv = np.bincount(g_pix[mg], weights=w_cv_gal[mg], minlength=n_pix_all).astype(np.float64)

        # Evaluate 1D template trends for all four weighting schemes
        variants = {
            "unweighted": g_unw[pix_idx],
            "w_sel": g_sel[pix_idx],
            "w_r2": g_r2[pix_idx],
            "w_cv": g_cv[pix_idx],
        }
        trends: dict[str, dict[str, Any]] = {}
        chi2_totals: dict[str, float] = {}
        for vname, gcnt in variants.items():
            alpha = float(np.sum(gcnt) / np.sum(rcnt[pix_idx]))
            delta = gcnt / (alpha * rcnt[pix_idx]) - 1.0
            trends[vname] = {}
            ctot = 0.0
            for j, t in enumerate(avail_tmpls):
                tr = _trend_1d(delta, rcnt[pix_idx], tmaps[t][pix_idx])
                trends[vname][t] = tr
                ctot += tr["chi2_null"]
            chi2_totals[vname] = float(ctot)

        results["regions"][reg_name] = {
            "n_gal": int(np.sum(mg)),
            "templates_used": avail_tmpls,
            "cv_diagnostics": cv_diag,
            "total_template_chi2": chi2_totals,
            "trends": trends,
        }
        print(
            f"[sys] {slice_name} {reg_name}: OOF R2={cv_diag['oof_r2']:.4f} (alpha={cv_diag['best_alpha']}), "
            f"sum(chi2) unw={chi2_totals['unweighted']:.0f} -> w_sel={chi2_totals['w_sel']:.0f} -> "
            f"w_r2={chi2_totals['w_r2']:.0f} -> w_cv={chi2_totals['w_cv']:.0f}",
            flush=True,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / f"w_cv_{slice_name}.npz", w_cv=w_cv_gal.astype(np.float32), **w_sys_cv_maps)
    write_json(out_dir / f"systematics_{slice_name}.json", results)
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Systematics template sensitivity & CV weights.")
    ap.add_argument("--prep-dir", type=Path, required=True)
    ap.add_argument("--maps-fits", type=Path, default=DEFAULT_MAPS_FITS)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--slices", nargs="+", default=list(DEFAULT_SLICES.keys()))
    args = ap.parse_args()

    ran_npz = args.prep_dir / "ran.npz"
    for s in args.slices:
        analyze_slice_systematics(s, args.prep_dir / f"gal_{s}.npz", ran_npz, args.maps_fits, args.out_dir)


if __name__ == "__main__":
    main()
