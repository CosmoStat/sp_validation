#!/usr/bin/env python
"""Footprint and depth split null tests for 3D full-shape clustering on LSx v0.92.

Runs three independent null-test splits per redshift slice:
  1. North (DR9N, region==0) vs South (DR10S, region==1)
  2. Optical depth split: deep vs shallow half in `galdepth_r` (split at per-region median)
  3. SPHEREx coverage split: deep vs shallow half in `spx_nobs` (split at per-region median)

Evaluates both P_0(k), P_2(k), P_4(k) (with independent-sky FKP mode-count variance) and
xi_0(s), xi_2(s) (with 40-patch Jackknife covariance), reporting chi2/dof and PTE over
the fiducial science range k in [0.02, 0.20] h/Mpc and s in [20, 140] Mpc/h (plus
large-scale k < 0.02 h/Mpc diagnostics).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import chi2 as chi2_dist

from fullshape_obs import DEFAULT_SLICES, FIDUCIAL_COSMO
from fullshape_obs.measure import K_EDGES, measure_pk_pypower, measure_xi_and_wp_pycorr, prepare_weighted_slice
from fullshape_obs.systematics import DEFAULT_MAPS_FITS, load_region_templates
from fullshape_obs.utils import FlatLCDMBackground, compute_region_areas_sr, write_json


def _subset_dict(d: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[mask] for k, v in d.items()}


def _split_area_sr(
    ran_reg: np.ndarray,
    ran_mask: np.ndarray,
    full_area_sr: dict[int, float],
) -> dict[int, float]:
    """Scale each region's exact area by the fraction of its randoms in the split."""
    out: dict[int, float] = {}
    for reg, a in full_area_sr.items():
        mr = ran_reg == reg
        n_tot = int(np.sum(mr))
        if n_tot > 0:
            out[reg] = float(a * np.sum(mr & ran_mask) / n_tot)
    return out


def _chi2_pte(diff: np.ndarray, var: np.ndarray) -> dict[str, float]:
    ok = np.isfinite(diff) & np.isfinite(var) & (var > 0)
    dof = int(np.sum(ok))
    if dof == 0:
        return {"chi2": np.nan, "dof": 0, "chi2_red": np.nan, "pte": np.nan}
    c2 = float(np.sum((diff[ok] ** 2) / var[ok]))
    return {
        "chi2": c2,
        "dof": dof,
        "chi2_red": float(c2 / dof),
        "pte": float(chi2_dist.sf(c2, dof)),
    }


def _evaluate_split(
    split_name: str,
    gal: dict[str, np.ndarray],
    ran: dict[str, np.ndarray],
    w_arr: np.ndarray,
    g_mask_a: np.ndarray,
    g_mask_b: np.ndarray,
    r_mask_a: np.ndarray,
    r_mask_b: np.ndarray,
    z_lo: float,
    z_hi: float,
    full_area_sr: dict[int, float],
    bg: FlatLCDMBackground,
    nthreads: int = 32,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Measure P_l(k) and xi_l(s) on disjoint halves A and B and compute null-test stats."""
    area_a = _split_area_sr(ran["region"], r_mask_a, full_area_sr)
    area_b = _split_area_sr(ran["region"], r_mask_b, full_area_sr)

    cat_a = prepare_weighted_slice(
        _subset_dict(gal, g_mask_a),
        _subset_dict(ran, r_mask_a),
        z_lo,
        z_hi,
        area_a,
        bg,
        w_override=w_arr[g_mask_a],
        seed=3001,
    )
    cat_b = prepare_weighted_slice(
        _subset_dict(gal, g_mask_b),
        _subset_dict(ran, r_mask_b),
        z_lo,
        z_hi,
        area_b,
        bg,
        w_override=w_arr[g_mask_b],
        seed=3002,
    )

    pk_a = measure_pk_pypower(cat_a, k_edges=K_EDGES, nmesh=384)
    pk_b = measure_pk_pypower(cat_b, k_edges=K_EDGES, nmesh=384)

    k = pk_a["k"]
    dpk = pk_a["poles"] - pk_b["poles"]
    var_dpk = pk_a["sigma_gauss"] ** 2 + pk_b["sigma_gauss"] ** 2

    m_sci = np.isfinite(k) & (k >= 0.02) & (k <= 0.20)
    m_lowk = np.isfinite(k) & (k < 0.02)

    pk_stats = {}
    for idx, ell in enumerate((0, 2, 4)):
        pk_stats[f"P{ell}_sci"] = _chi2_pte(dpk[idx, m_sci], var_dpk[idx, m_sci])
        pk_stats[f"P{ell}_lowk"] = _chi2_pte(dpk[idx, m_lowk], var_dpk[idx, m_lowk])
        # Fractional difference for P0 in science range
        if ell == 0:
            pmean = 0.5 * (pk_a["poles"][0, m_sci] + pk_b["poles"][0, m_sci])
            pk_stats["P0_mean_frac_diff"] = float(np.mean(dpk[0, m_sci] / np.maximum(np.abs(pmean), 1.0)))

    # Configuration space xi_l(s) with 20-patch Jackknife (subsampled for fast Corrfunc pair counts;
    # P_l(k) above uses 100% of galaxies and randoms with zero subsampling)
    xi_a = measure_xi_and_wp_pycorr(cat_a, nthreads=nthreads, n_jk=20, max_gal_pair=700_000, max_ran_pair=2_100_000, seed=4001)
    xi_b = measure_xi_and_wp_pycorr(cat_b, nthreads=nthreads, n_jk=20, max_gal_pair=700_000, max_ran_pair=2_100_000, seed=4002)

    s = xi_a["s"]
    dxi = xi_a["xi_poles"] - xi_b["xi_poles"]
    var_dxi = xi_a["xi_err"] ** 2 + xi_b["xi_err"] ** 2
    m_s = np.isfinite(s) & (s >= 20.0) & (s <= 140.0)

    # Full jackknife chi2 for xi_0 and xi_2 (using block covariances)
    xi_stats = {}
    n_s = s.size
    for idx, ell in enumerate((0, 2)):
        sl = slice(idx * n_s, (idx + 1) * n_s)
        cov_d = xi_a["xi_cov"][sl, sl] + xi_b["xi_cov"][sl, sl]
        cov_sub = cov_d[np.ix_(m_s, m_s)]
        d_sub = dxi[idx, m_s]
        try:
            c2_full = float(d_sub @ np.linalg.solve(cov_sub, d_sub))
            dof = int(d_sub.size)
            xi_stats[f"xi{ell}_fullcov"] = {
                "chi2": c2_full,
                "dof": dof,
                "chi2_red": float(c2_full / dof),
                "pte": float(chi2_dist.sf(c2_full, dof)),
            }
        except np.linalg.LinAlgError:
            xi_stats[f"xi{ell}_fullcov"] = _chi2_pte(dxi[idx, m_s], var_dxi[idx, m_s])
        xi_stats[f"xi{ell}_diag"] = _chi2_pte(dxi[idx, m_s], var_dxi[idx, m_s])

    summary = {
        "split": split_name,
        "n_gal_A": cat_a["n_gal"],
        "n_gal_B": cat_b["n_gal"],
        "z_eff_A": cat_a["z_eff"],
        "z_eff_B": cat_b["z_eff"],
        "pk_null": pk_stats,
        "xi_null": xi_stats,
    }
    arrays = {
        "k": k,
        "pk_A": pk_a["poles"],
        "pk_B": pk_b["poles"],
        "sigma_pk_A": pk_a["sigma_gauss"],
        "sigma_pk_B": pk_b["sigma_gauss"],
        "s": s,
        "xi_A": xi_a["xi_poles"],
        "xi_B": xi_b["xi_poles"],
        "err_xi_A": xi_a["xi_err"],
        "err_xi_B": xi_b["xi_err"],
    }
    print(
        f"[null] {split_name}: P0 sci chi2/dof={pk_stats['P0_sci']['chi2']:.1f}/{pk_stats['P0_sci']['dof']} "
        f"(PTE={pk_stats['P0_sci']['pte']:.3f}, frac={pk_stats['P0_mean_frac_diff']:+.3f}), "
        f"P2 sci PTE={pk_stats['P2_sci']['pte']:.3f}, "
        f"xi0 fullcov PTE={xi_stats['xi0_fullcov']['pte']:.3f}",
        flush=True,
    )
    return summary, arrays


def _build_template_median_split(
    gal: dict[str, np.ndarray],
    ran: dict[str, np.ndarray],
    maps_fits: Path,
    tmpl_name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split galaxies and randoms into deep (>= median) vs shallow (< median) per region."""
    g_deep = np.zeros(gal["pix256"].size, dtype=bool)
    g_shal = np.zeros(gal["pix256"].size, dtype=bool)
    r_deep = np.zeros(ran["pix256"].size, dtype=bool)
    r_shal = np.zeros(ran["pix256"].size, dtype=bool)

    for reg in (0, 1, 2):
        mg = gal["region"] == reg
        mr = ran["region"] == reg
        if not np.any(mg) or not np.any(mr):
            continue
        tmaps = load_region_templates(maps_fits, reg)
        tmap = tmaps[tmpl_name]
        r_vals = tmap[ran["pix256"][mr]]
        g_vals = tmap[gal["pix256"][mg]]
        med = float(np.nanmedian(r_vals))
        g_deep[mg] = np.isfinite(g_vals) & (g_vals >= med)
        g_shal[mg] = np.isfinite(g_vals) & (g_vals < med)
        r_deep[mr] = np.isfinite(r_vals) & (r_vals >= med)
        r_shal[mr] = np.isfinite(r_vals) & (r_vals < med)
    return g_deep, g_shal, r_deep, r_shal


def run_slice_null_tests(
    slice_name: str,
    prep_dir: Path,
    sys_dir: Path,
    out_dir: Path,
    maps_fits: Path = DEFAULT_MAPS_FITS,
    nthreads: int = 32,
) -> None:
    """Run North/South, optical depth, and SPHEREx coverage null tests for one slice."""
    z_lo, z_hi = DEFAULT_SLICES[slice_name]
    bg = FlatLCDMBackground(FIDUCIAL_COSMO["Omega_m"])
    gal = dict(np.load(prep_dir / f"gal_{slice_name}.npz"))
    ran = dict(np.load(prep_dir / "ran.npz"))
    area_sr = compute_region_areas_sr(ran["region"], ran["pix256"], maps_fits)

    w_r2 = gal["w"].astype(np.float64)
    w_cv_path = sys_dir / f"w_cv_{slice_name}.npz"
    w_cv = np.load(w_cv_path)["w_cv"].astype(np.float64) if w_cv_path.exists() else w_r2

    out_dir.mkdir(parents=True, exist_ok=True)
    all_summaries: dict[str, Any] = {"slice": slice_name, "splits": {}}

    # 1. North (DR9N) vs South (DR10S) under both r2 and w_cv weights
    g_n, g_s = gal["region"] == 0, gal["region"] == 1
    r_n, r_s = ran["region"] == 0, ran["region"] == 1
    for wtag, wvec in [("r2", w_r2), ("cv", w_cv)]:
        key = f"north_vs_south_{wtag}"
        summ, arrs = _evaluate_split(key, gal, ran, wvec, g_n, g_s, r_n, r_s, z_lo, z_hi, area_sr, bg, nthreads)
        all_summaries["splits"][key] = summ
        np.savez(out_dir / f"null_{slice_name}_{key}.npz", **arrs)

    # 2. Optical depth split (galdepth_r: deep vs shallow, with r2 and cv weights)
    gd_d, gd_s, rd_d, rd_s = _build_template_median_split(gal, ran, maps_fits, "galdepth_r")
    for wtag, wvec in [("r2", w_r2), ("cv", w_cv)]:
        key = f"galdepth_r_split_{wtag}"
        summ, arrs = _evaluate_split(key, gal, ran, wvec, gd_d, gd_s, rd_d, rd_s, z_lo, z_hi, area_sr, bg, nthreads)
        all_summaries["splits"][key] = summ
        np.savez(out_dir / f"null_{slice_name}_{key}.npz", **arrs)

    # 3. SPHEREx coverage split (spx_nobs: deep vs shallow, with r2 and cv weights)
    gs_d, gs_s, rs_d, rs_s = _build_template_median_split(gal, ran, maps_fits, "spx_nobs")
    for wtag, wvec in [("r2", w_r2), ("cv", w_cv)]:
        key = f"spx_nobs_split_{wtag}"
        summ, arrs = _evaluate_split(key, gal, ran, wvec, gs_d, gs_s, rs_d, rs_s, z_lo, z_hi, area_sr, bg, nthreads)
        all_summaries["splits"][key] = summ
        np.savez(out_dir / f"null_{slice_name}_{key}.npz", **arrs)

    write_json(out_dir / f"null_tests_{slice_name}.json", all_summaries)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 3D clustering null tests (N/S and depth splits).")
    ap.add_argument("--prep-dir", type=Path, required=True)
    ap.add_argument("--sys-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--slice", required=True, choices=list(DEFAULT_SLICES.keys()))
    ap.add_argument("--threads", type=int, default=32)
    args = ap.parse_args()

    run_slice_null_tests(args.slice, args.prep_dir, args.sys_dir, args.out_dir, nthreads=args.threads)


if __name__ == "__main__":
    main()
