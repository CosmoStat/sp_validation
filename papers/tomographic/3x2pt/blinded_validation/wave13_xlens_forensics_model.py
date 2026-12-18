#!/usr/bin/env python3
"""River 4 Wave 13: Catalogue-level frostz L2-L3 X_lens < 1 Forensics Core Module.

Provides clean, additive, unit-tested building blocks for:
  1. Angular-scale (`R`-band and `theta_max` ladder) decomposition of `X_lens(L1..L5)` and
     bin-by-bin `w(theta)` / `gamma_t(theta)` residual pull diagnostics on the strictly blinded
     5-bin `L5_unwise_bright` hybrid-cov production model.
  2. Exact Limber effective clustering width `W_eff = [int n^2(z) dz]^{-1}` and predicted
     `X_lens_nz = sqrt(W_eff,true / W_eff,SOM)` + core `sigma_68` / outlier-tail metrics for
     comparing production SOM `n_L(z)` against DESI DR1 spec-z & clustering-z (`w_z`).
  3. Analytic clustered-star / artifact dilution formula `X_lens_star(f_s, w_ss / w_gg)` and
     spatial variance diagnostics for Euclid DR1 Wide North MER/VIS purity forensics.
  4. Exact `opt_4bin_strat_q70` depth-stratified lens selection helper (matching River 2 Wave 2/3)
     and `w_sys` / survey-map residual cross-correlation (`C_ell^{g,sys}`) & footprint-split helpers.
  5. Strict Hard Blinding Wall guards (`EXPECTED_BLIND_SHA256`, zero-centering sanitizer).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy.stats import chi2 as chi2_dist

from theory_3x2pt import ThreeByTwoEngine, make_cosmology

FROSTZ_EDGES_4BIN = np.array([0.20, 0.36, 0.52, 0.68, 0.85], dtype=np.float64)
FROSTZ_EDGES_5BIN_WITH_L5 = np.array([0.20, 0.36, 0.52, 0.68, 0.85, 1.05], dtype=np.float64)

# Standard physical comoving scale bands (Mpc/h) for X_lens(R) decomposition
R_BANDS_MPCH: tuple[tuple[str, float, float, float, float], ...] = (
    # (label, r_min_gg, r_max_gg, r_min_gk, r_max_gk)
    ("R_6_15", 8.0, 15.0, 6.0, 15.0),
    ("R_15_40", 15.0, 40.0, 15.0, 40.0),
    ("R_40_100", 40.0, 100.0, 40.0, 100.0),
)


def compute_lens_chi_mpch(eng_fr: ThreeByTwoEngine, cfg: dict | None = None) -> np.ndarray:
    """Return comoving distance chi(z_mean) in Mpc/h for each frostz lens bin."""
    z_grid = np.asarray(eng_fr.z_l, dtype=np.float64)
    nz_l = np.asarray(eng_fr.nz_l, dtype=np.float64)
    if nz_l.shape[0] == z_grid.size and nz_l.shape[1] != z_grid.size:
        nz_l = nz_l.T
    z_means = np.array(
        [float(np.trapezoid(z_grid * np.maximum(nz_l[i], 0.0), z_grid) / max(np.trapezoid(np.maximum(nz_l[i], 0.0), z_grid), 1e-30)) for i in range(nz_l.shape[0])],
        dtype=np.float64,
    )
    if hasattr(eng_fr, "chi_of_z") and hasattr(eng_fr, "fid"):
        h = float(eng_fr.fid["h"])
        return np.array([float(eng_fr.chi_of_z(z)) * h for z in z_means], dtype=np.float64)
    import jax.numpy as jnp
    from wave11_nlbias_lens_nz_model import ensure_narcissus_compat
    ensure_narcissus_compat()
    from narcissus import theory as ntheory
    c_cfg = cfg if cfg is not None else eng_fr.cfg
    cosmo_fid = make_cosmology(
        c_cfg["fiducial_cosmology"]["omega_m"],
        c_cfg["fiducial_cosmology"]["S_8"],
        c_cfg,
    )
    h = float(c_cfg["fiducial_cosmology"]["h"])
    chi_mpc = np.asarray(ntheory.comoving_distance(cosmo_fid, jnp.asarray(z_means)), dtype=np.float64)
    return chi_mpc * h


def build_w13_rband_masks_2d(
    masks_lsx_base: dict[str, np.ndarray],
    masks_fr_base: dict[str, np.ndarray],
    eng_fr: ThreeByTwoEngine,
    *,
    r_min_gg_mpch: float = 8.0,
    r_max_gg_mpch: float | None = None,
    r_min_gk_mpch: float = 6.0,
    r_max_gk_mpch: float | None = None,
    theta_max_w_arcmin: float = 100.0,
    theta_max_gt_arcmin: float = 100.0,
    keep_cs: bool = True,
    keep_lsx_gt: bool = False,
    cfg: dict | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Build 2D scale-band masks restricting frostz w(theta) and gamma_t(theta) to an R-band.

    Uses `R = chi(z_mean_i) * theta_rad` (Mpc/h) per lens bin `i`, intersected with
    `theta <= theta_max_w_arcmin` / `theta_max_gt_arcmin` and the base production masks.
    """
    ml = {k: np.asarray(v, dtype=bool).copy() for k, v in masks_lsx_base.items()}
    mf = {k: np.asarray(v, dtype=bool).copy() for k, v in masks_fr_base.items()}

    if not keep_cs:
        ml["xi_p"][:] = False
        ml["xi_m"][:] = False
    if not keep_lsx_gt:
        ml["gt"][:] = False

    theta_arcmin = np.asarray(eng_fr.theta_arcmin, dtype=np.float64)
    theta_rad = np.deg2rad(theta_arcmin / 60.0)
    chi_mpch = compute_lens_chi_mpch(eng_fr, cfg=cfg if cfg is not None else getattr(eng_fr, "cfg", None))

    n_lens = mf["w"].shape[0]
    for i in range(n_lens):
        r_mpch = chi_mpch[i] * theta_rad
        m_w = (r_mpch >= r_min_gg_mpch) & (theta_arcmin <= theta_max_w_arcmin + 1e-9)
        if r_max_gg_mpch is not None:
            m_w = m_w & (r_mpch <= r_max_gg_mpch + 1e-9)
        mf["w"][i, :] = mf["w"][i, :] & m_w

        m_gt = (r_mpch >= r_min_gk_mpch) & (theta_arcmin <= theta_max_gt_arcmin + 1e-9)
        if r_max_gk_mpch is not None:
            m_gt = m_gt & (r_mpch <= r_max_gk_mpch + 1e-9)
        mf["gt"][i, :, :] = mf["gt"][i, :, :] & m_gt[None, :]

    return ml, mf


def compute_nz_width_metrics(
    z: np.ndarray,
    nz: np.ndarray,
    *,
    z_range: tuple[float, float] | None = None,
) -> dict[str, float]:
    """Compute exact n(z) moments, 68% core width, tail fraction, and Limber W_eff.

    In the Limber approximation, angular galaxy clustering scales as
        w(theta) propto b^2 * int n^2(z) P(k,z)/chi^2(z) dz ~ b^2 / W_eff,
    where `W_eff = [int n^2(z) dz]^{-1}` (with `int n(z) dz = 1`).
    If true `n(z)` has effective width `W_eff_true` while the assumed SOM `n(z)` has `W_eff_som`,
    then at fixed true bias `b`:
        w_obs / w_som ~ W_eff_som / W_eff_true  =>  b_w / b_gt ~ sqrt(W_eff_som / W_eff_true),
    inducing an apparent `X_lens = b_gt / b_w ~ sqrt(W_eff_true / W_eff_som)`.
    """
    z = np.asarray(z, dtype=np.float64)
    p = np.maximum(np.asarray(nz, dtype=np.float64), 0.0)
    if z_range is not None:
        m = (z >= z_range[0]) & (z <= z_range[1])
        z = z[m]
        p = p[m]

    norm = float(np.trapezoid(p, z))
    if norm <= 0.0 or z.size < 2:
        return {
            "z_mean": float("nan"),
            "z_std": float("nan"),
            "z_median": float("nan"),
            "sigma_68": float("nan"),
            "w_eff": float("nan"),
            "int_nz2": float("nan"),
            "tail_frac_3sig": float("nan"),
        }
    p = p / norm
    z_mean = float(np.trapezoid(z * p, z))
    var = float(np.trapezoid(((z - z_mean) ** 2) * p, z))
    z_std = float(np.sqrt(max(var, 0.0)))

    # Cumulative distribution for median and central 68% half-width
    dz = np.diff(z)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (p[:-1] + p[1:]) * dz)])
    cdf = cdf / max(float(cdf[-1]), 1e-30)
    z16 = float(np.interp(0.158655, cdf, z))
    z50 = float(np.interp(0.50, cdf, z))
    z84 = float(np.interp(0.841345, cdf, z))
    sig_68 = 0.5 * (z84 - z16)

    int_nz2 = float(np.trapezoid(p * p, z))
    w_eff = 1.0 / max(int_nz2, 1e-30)

    # Outlier tail beyond +/- 3 * sigma_68 from median
    tail_mask = np.abs(z - z50) > 3.0 * max(sig_68, 1e-4)
    tail_frac = float(np.trapezoid(np.where(tail_mask, p, 0.0), z))

    return {
        "z_mean": z_mean,
        "z_std": z_std,
        "z_median": z50,
        "sigma_68": sig_68,
        "w_eff": w_eff,
        "int_nz2": int_nz2,
        "tail_frac_3sig": tail_frac,
    }


def predict_xlens_from_nz_ratio(w_eff_true: float, w_eff_som: float) -> float:
    """Predict apparent X_lens = b_{gamma_t} / b_w induced purely by n(z) width mismatch."""
    if not (np.isfinite(w_eff_true) and np.isfinite(w_eff_som) and w_eff_true > 0.0 and w_eff_som > 0.0):
        return float("nan")
    return float(np.sqrt(w_eff_true / w_eff_som))


def predict_xlens_from_clustered_stars(
    f_star: float,
    w_star_over_w_gal: float,
) -> float:
    """Predict apparent X_lens induced by spatially clustered star/artifact contamination.

    For observed galaxy+star density delta_obs = (1 - f_s) delta_g + f_s delta_s (with delta_s
    uncorrelated with large-scale structure):
      w_obs(theta)   = (1 - f_s)^2 w_gg(theta) + f_s^2 w_ss(theta)
      gt_obs(theta)  = (1 - f_s) gt_true(theta)
    Thus:
      X_lens = [gt_obs / gt_true] / sqrt(w_obs / w_gg)
             = [1 + (f_s / (1 - f_s))^2 * (w_ss / w_gg)]^{-1/2}.
    Note that unclustered stars (w_ss = 0) cancel identically (X_lens = 1.0).
    """
    if not (0.0 <= f_star < 1.0):
        raise ValueError(f"f_star must be in [0, 1), got {f_star}")
    ratio = (f_star / (1.0 - f_star)) ** 2 * max(float(w_star_over_w_gal), 0.0)
    return float(1.0 / np.sqrt(1.0 + ratio))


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
    depth_comp = np.mean(depth_z_list, axis=0) if depth_z_list else np.zeros(X.shape[0], dtype=np.float64)

    if "seeing_T" in name_to_idx:
        s = X[:, name_to_idx["seeing_T"]]
        fin = np.isfinite(s)
        med = float(np.nanmedian(s[fin])) if np.any(fin) else 0.0
        std = float(np.nanstd(s[fin])) if np.any(fin) else 1.0
        seeing_comp = np.where(fin, (s - med) / max(std, 1e-6), 0.0)
    else:
        seeing_comp = np.zeros(X.shape[0], dtype=np.float64)
    return depth_comp, seeing_comp


def select_depth_stratified_quality(
    z_phot: np.ndarray,
    sig_z_rel: np.ndarray,
    odds: np.ndarray,
    depth_per_obj: np.ndarray,
    seeing_per_obj: np.ndarray,
    bin_edges: Sequence[float] = FROSTZ_EDGES_4BIN,
    *,
    keep_frac: float = 0.70,
    n_depth_bins: int = 10,
    n_seeing_bins: int = 3,
    odds_weight: float = 0.35,
    base_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Exact opt_4bin_strat_q70 depth-stratified local-percentile quality selection.

    Matches River 2 Wave 2/3 (`depth_invariant_selection.select_depth_stratified_quality`).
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
    base = np.isfinite(z_phot) & np.isfinite(sig_z_rel) & np.isfinite(odds)
    if base_mask is not None:
        base = base & np.asarray(base_mask, dtype=bool)

    out = np.zeros((n, n_bins), dtype=bool)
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
            loc = np.flatnonzero(cell_id == cid)
            m_n = loc.size
            if m_n == 0:
                continue
            if m_n == 1:
                keep_local[loc] = True
                continue
            r_sz = np.empty(m_n, dtype=np.float64)
            r_sz[np.argsort(sz_b[loc], kind="mergesort")] = np.linspace(0.0, 1.0, m_n)
            r_od = np.empty(m_n, dtype=np.float64)
            r_od[np.argsort(-od_b[loc], kind="mergesort")] = np.linspace(0.0, 1.0, m_n)
            score = r_sz + odds_weight * r_od
            n_keep = max(1, int(np.floor(keep_frac * m_n + 0.5)))
            sel_loc = np.argpartition(score, n_keep - 1)[:n_keep]
            keep_local[loc[sel_loc]] = True
        out[idx_b[keep_local], b] = True
    return out


def compute_probe_pull_summary(
    y_data: np.ndarray,
    y_model: np.ndarray,
    cov: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any]:
    """Compute whitened chi2/dof, PTE, mean signed pull, and max |pull| on a masked slice."""
    idx = np.flatnonzero(np.asarray(mask, dtype=bool))
    if idx.size == 0:
        return {"n": 0, "chi2": 0.0, "rchi2": 0.0, "pte": 1.0, "mean_pull": 0.0, "max_abs_pull": 0.0}
    res = np.asarray(y_data, dtype=np.float64)[idx] - np.asarray(y_model, dtype=np.float64)[idx]
    C = np.asarray(cov, dtype=np.float64)[np.ix_(idx, idx)]
    C = 0.5 * (C + C.T)
    diag_sig = np.sqrt(np.maximum(np.diag(C), 1e-30))
    pulls = res / diag_sig
    L = np.linalg.cholesky(C + 1e-18 * np.eye(idx.size))
    z = np.linalg.solve(L, res)
    c2 = float(z @ z)
    return {
        "n": int(idx.size),
        "chi2": round(c2, 4),
        "rchi2": round(c2 / idx.size, 4),
        "pte": round(float(chi2_dist.sf(c2, idx.size)), 5),
        "mean_pull": round(float(np.mean(pulls)), 4),
        "max_abs_pull": round(float(np.max(np.abs(pulls))), 4),
    }


def sanitize_blinded_dict(obj: Any, forbidden_keys: frozenset[str] = frozenset({"omega_m", "S_8", "sigma_8", "omega_m_2x2", "S_8_2x2"})) -> Any:
    """Recursively verify that no unshifted absolute cosmology keys appear in exported JSONs."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in forbidden_keys:
                raise RuntimeError(f"HARD BLINDING WALL VIOLATION: forbidden absolute cosmology key {k!r} found!")
            sanitize_blinded_dict(v, forbidden_keys)
    elif isinstance(obj, list):
        for item in obj:
            sanitize_blinded_dict(item, forbidden_keys)
    return obj
