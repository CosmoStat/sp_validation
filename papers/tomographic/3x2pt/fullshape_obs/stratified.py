#!/usr/bin/env python
"""Depth-stratified 3D full-shape clustering measurements on real LSx v0.92.

Splits real LSx v0.92 (z1_mid: 0.15-0.35, z2_high: 0.35-0.55) into disjoint
sky-depth tiers (per region, preserving DR9N/DR10S/DR11S area balance):
  - 3 SPHEREx coverage (`spx_nobs`) tertiles: spx_t0 (shallow), spx_t1 (mid), spx_t2 (deep)
  - 2 optical depth (`galdepth_r`) halves: opt_shallow, opt_deep

For each tier, measures (strictly blinded for cosmology):
  1. 3D Yamamoto FKP P_0(k), P_2(k), P_4(k) via pypower (nmesh=512, 100% of
     galaxies & randoms) under both shipped r2 weights and 5-fold CV weights.
  2. Configuration-space xi_0(s), xi_2(s), xi_4(s) and w_p(r_p) via Corrfunc
     (20-patch angular KMeans jackknife covariance).
  3. Exact tier-specific survey window multipoles Q_l(s) (ell=0,2,4,6,8) and
     `narcissus.fullshape.window.WindowMatrix` W_{ll'}(k_out, k_in).
  4. Tier sample diagnostics (n_gal, z_eff, area_sr, med mag_r, sigma_z_norm
     quantiles, and comoving sigma_r from median sigma_z_norm).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from fullshape_obs import DEFAULT_SLICES, FIDUCIAL_COSMO
from fullshape_obs.measure import (
    K_EDGES,
    S_WIN_LARGE,
    S_WIN_SMALL,
    _corrfunc_smu_counts,
    _xyz_to_radec_chi,
    measure_pk_pypower,
    measure_xi_and_wp_pycorr,
    prepare_weighted_slice,
)
from fullshape_obs.systematics import DEFAULT_MAPS_FITS, load_region_templates
from fullshape_obs.utils import FlatLCDMBackground, compute_region_areas_sr, write_json

TIER_SPECS: dict[str, tuple[str, int, int]] = {
    # tier_name: (template_name, n_tiers, tier_index)
    "spx_t0": ("spx_nobs", 3, 0),
    "spx_t1": ("spx_nobs", 3, 1),
    "spx_t2": ("spx_nobs", 3, 2),
    "opt_shallow": ("galdepth_r", 2, 0),
    "opt_deep": ("galdepth_r", 2, 1),
}

C_LIGHT_KM_S = 299792.458


def build_depth_tier_mask(
    gal: dict[str, np.ndarray],
    ran: dict[str, np.ndarray],
    maps_fits: Path,
    tmpl_name: str,
    n_tiers: int,
    tier_idx: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build per-region equal-area depth-tier masks from randoms' template quantiles."""
    g_mask = np.zeros(gal["pix256"].size, dtype=bool)
    r_mask = np.zeros(ran["pix256"].size, dtype=bool)
    tier_meta: dict[str, Any] = {
        "template": tmpl_name,
        "n_tiers": n_tiers,
        "tier_idx": tier_idx,
        "region_edges": {},
    }

    q_edges = np.linspace(0.0, 100.0, n_tiers + 1)
    for reg in (0, 1, 2):
        mg = gal["region"] == reg
        mr = ran["region"] == reg
        if not np.any(mg) or not np.any(mr):
            continue
        tmaps = load_region_templates(maps_fits, reg)
        tmap = tmaps[tmpl_name]
        r_vals = tmap[ran["pix256"][mr]]
        g_vals = tmap[gal["pix256"][mg]]
        fin_r = np.isfinite(r_vals)
        if not np.any(fin_r):
            continue
        edges = np.percentile(r_vals[fin_r], q_edges)
        lo, hi = float(edges[tier_idx]), float(edges[tier_idx + 1])
        tier_meta["region_edges"][int(reg)] = [lo, hi]
        if tier_idx < n_tiers - 1:
            g_sel = np.isfinite(g_vals) & (g_vals >= lo) & (g_vals < hi)
            r_sel = np.isfinite(r_vals) & (r_vals >= lo) & (r_vals < hi)
        else:
            g_sel = np.isfinite(g_vals) & (g_vals >= lo) & (g_vals <= hi)
            r_sel = np.isfinite(r_vals) & (r_vals >= lo) & (r_vals <= hi)
        g_mask[mg] = g_sel
        r_mask[mr] = r_sel

    return g_mask, r_mask, tier_meta


def _split_area_sr(
    ran_reg: np.ndarray,
    ran_mask: np.ndarray,
    full_area_sr: dict[int, float],
) -> dict[int, float]:
    out: dict[int, float] = {}
    for reg, a in full_area_sr.items():
        mr = ran_reg == reg
        n_tot = int(np.sum(mr))
        if n_tot > 0:
            out[reg] = float(a * np.sum(mr & ran_mask) / n_tot)
    return out


def measure_window_multipoles_narcissus(
    cat: dict[str, Any],
    nthreads: int = 32,
    n_ran_small: int = 2_000_000,
    n_ran_large: int = 400_000,
    seed: int = 777,
) -> dict[str, Any]:
    """Measure exact Q_l(s) (ell=0,2,4,6,8) and build narcissus.fullshape.window.WindowMatrix."""
    from scipy.special import eval_legendre
    from narcissus.fullshape.window import build_window_matrix

    rng = np.random.default_rng(seed)
    pos_r = cat["pos_r"]
    w_r = cat["w_r"]
    q_ells = (0, 2, 4, 6, 8)
    nmu = 60
    mu_edges = np.linspace(0.0, 1.0, nmu + 1)
    mu_mid = 0.5 * (mu_edges[:-1] + mu_edges[1:])

    def _run_rr(s_edges: np.ndarray, n_sub: int) -> tuple[np.ndarray, np.ndarray]:
        if pos_r.shape[0] > n_sub:
            idx = rng.choice(pos_r.shape[0], size=n_sub, replace=False)
            pr, wr = pos_r[idx], w_r[idx]
        else:
            pr, wr = pos_r, w_r
        wr_n = wr / np.sum(wr)
        ra_r, dec_r, chi_r = _xyz_to_radec_chi(pr)
        rr = _corrfunc_smu_counts(ra_r, dec_r, chi_r, wr_n, s_edges, nmu, nthreads)
        vol_s = (4.0 * np.pi / 3.0) * (s_edges[1:] ** 3 - s_edges[:-1] ** 3)
        q_arr = np.zeros((len(q_ells), s_edges.size - 1), dtype=np.float64)
        for i, ell in enumerate(q_ells):
            leg = eval_legendre(ell, mu_mid)
            q_arr[i] = (2 * ell + 1) * np.sum(rr * leg[None, :], axis=1) / vol_s
        s_mid = np.sqrt(s_edges[:-1] * s_edges[1:])
        return s_mid, q_arr

    s_sm, q_sm = _run_rr(S_WIN_SMALL, n_ran_small)
    s_lg, q_lg = _run_rr(S_WIN_LARGE, n_ran_large)

    m_ov_sm = (s_sm >= 100.0) & (s_sm <= 190.0)
    q0_lg_interp = np.interp(s_sm[m_ov_sm], s_lg, q_lg[0])
    stitch_ratio = float(np.median(q_sm[0, m_ov_sm] / np.maximum(q0_lg_interp, 1e-30)))
    overlap_max_rel = float(
        np.max(np.abs(q_sm[0, m_ov_sm] / stitch_ratio - q0_lg_interp) / np.maximum(np.abs(q0_lg_interp), 1e-30))
    )

    keep_sm = s_sm < 150.0
    keep_lg = s_lg >= 150.0
    s_win = np.concatenate([s_sm[keep_sm], s_lg[keep_lg]])
    q_raw = np.concatenate([q_sm[:, keep_sm], q_lg[:, keep_lg] * stitch_ratio], axis=1)

    m_norm = (s_win >= 2.0) & (s_win <= 6.0) & (q_raw[0] > 0)
    if np.any(m_norm):
        q0_norm = float(np.median(q_raw[0, m_norm]))
    else:
        pos = q_raw[0] > 0
        q0_norm = float(q_raw[0, pos][0]) if np.any(pos) else 1.0
    q_win = q_raw / q0_norm

    k_out = 0.5 * (K_EDGES[:-1] + K_EDGES[1:])
    k_in = np.geomspace(1e-3, 1.0, 200)
    wmat = build_window_matrix(
        k_out=k_out,
        k_in=k_in,
        s_win=s_win,
        q_win=q_win,
        ells_out=(0, 2, 4),
        ells_in=(0, 2, 4),
        q_ells=q_ells,
    )

    return {
        "s_win": s_win,
        "q_ells": np.array(q_ells, dtype=np.int32),
        "q_win": q_win,
        "q0_norm": q0_norm,
        "stitch_ratio": stitch_ratio,
        "overlap_max_rel": overlap_max_rel,
        "wmat_matrix": np.asarray(wmat.matrix, dtype=np.float64),
        "wmat_k_out": np.asarray(wmat.k_out, dtype=np.float64),
        "wmat_k_in": np.asarray(wmat.k_in, dtype=np.float64),
        "wmat_ells_out": np.array(wmat.ells_out, dtype=np.int32),
        "wmat_ells_in": np.array(wmat.ells_in, dtype=np.int32),
        "wmat_w_k0": np.asarray(wmat.w_k0, dtype=np.float64) if wmat.w_k0 is not None else np.zeros((3, 200)),
    }


def run_tier(
    slice_name: str,
    tier_name: str,
    prep_dir: Path,
    sys_dir: Path,
    out_dir: Path,
    maps_fits: Path = DEFAULT_MAPS_FITS,
    nthreads: int = 32,
) -> None:
    """Measure P_l(k), xi_l(s), w_p(r_p), and WindowMatrix for one (slice, tier)."""
    z_lo, z_hi = DEFAULT_SLICES[slice_name]
    tmpl_name, n_tiers, tier_idx = TIER_SPECS[tier_name]
    bg = FlatLCDMBackground(FIDUCIAL_COSMO["Omega_m"])

    gal = dict(np.load(prep_dir / f"gal_{slice_name}.npz"))
    ran = dict(np.load(prep_dir / "ran.npz"))
    full_area_sr = compute_region_areas_sr(ran["region"], ran["pix256"], maps_fits)

    g_mask, r_mask, tier_meta = build_depth_tier_mask(gal, ran, maps_fits, tmpl_name, n_tiers, tier_idx)
    tier_area_sr = _split_area_sr(ran["region"], r_mask, full_area_sr)

    gal_t = {k: v[g_mask] for k, v in gal.items()}
    ran_t = {k: v[r_mask] for k, v in ran.items()}

    w_r2 = gal_t["w"].astype(np.float64)
    w_cv_path = sys_dir / f"w_cv_{slice_name}.npz"
    w_cv = np.load(w_cv_path)["w_cv"][g_mask].astype(np.float64) if w_cv_path.exists() else w_r2

    out_dir.mkdir(parents=True, exist_ok=True)
    seed_base = 5000 + 100 * (0 if slice_name == "z1_mid" else 1) + tier_idx

    # 1. P_l(k) with shipped r2 weights (100% galaxies & randoms, nmesh=512)
    print(f"[strat] {slice_name}/{tier_name}: n_gal={gal_t['z'].size:,}, n_ran={ran_t['ra'].size:,}", flush=True)
    cat_r2 = prepare_weighted_slice(gal_t, ran_t, z_lo, z_hi, tier_area_sr, bg, w_override=w_r2, seed=seed_base)
    pk_r2 = measure_pk_pypower(cat_r2, k_edges=K_EDGES, nmesh=512)
    np.savez(out_dir / f"pk_{slice_name}_{tier_name}_r2.npz", **pk_r2)

    # 2. P_l(k) with 5-fold CV weights
    cat_cv = prepare_weighted_slice(gal_t, ran_t, z_lo, z_hi, tier_area_sr, bg, w_override=w_cv, seed=seed_base + 10)
    pk_cv = measure_pk_pypower(cat_cv, k_edges=K_EDGES, nmesh=512)
    np.savez(out_dir / f"pk_{slice_name}_{tier_name}_w_cv.npz", **pk_cv)

    # 3. xi_l(s) and w_p(r_p) with 20-patch Jackknife covariance
    xi_r2 = measure_xi_and_wp_pycorr(
        cat_r2, nthreads=nthreads, n_jk=20, max_gal_pair=700_000, max_ran_pair=2_100_000, seed=seed_base + 20
    )
    np.savez(out_dir / f"xi_{slice_name}_{tier_name}_r2.npz", **xi_r2)

    # 4. Exact tier-specific WindowMatrix
    win = measure_window_multipoles_narcissus(cat_r2, nthreads=nthreads, seed=seed_base + 30)
    np.savez(out_dir / f"window_{slice_name}_{tier_name}.npz", **win)

    # 5. Tier diagnostics (population matching + catalog photo-z precision)
    z_eff = float(cat_r2["z_eff"])
    ez_eff = float(np.sqrt(FIDUCIAL_COSMO["Omega_m"] * (1.0 + z_eff) ** 3 + (1.0 - FIDUCIAL_COSMO["Omega_m"])))
    hz_eff = 100.0 * ez_eff  # h km/s/Mpc -> sigma_r in Mpc/h
    sig_norm = gal_t["sigma_z_norm"].astype(np.float64)
    sig_z = gal_t["sigma_z"].astype(np.float64)
    mag_r = gal_t["mag_r"].astype(np.float64)
    q_sig = np.percentile(sig_norm[np.isfinite(sig_norm)], [10, 25, 50, 75, 90])

    # Median template value on galaxies
    g_tmpl_vals = []
    for reg in (0, 1, 2):
        mg = gal_t["region"] == reg
        if np.any(mg):
            tmap = load_region_templates(maps_fits, reg)[tmpl_name]
            v = tmap[gal_t["pix256"][mg]]
            g_tmpl_vals.append(v[np.isfinite(v)])
    tmpl_all = np.concatenate(g_tmpl_vals) if g_tmpl_vals else np.array([np.nan])

    sigma_z_med = float(q_sig[2] * (1.0 + z_eff))
    sigma_r_cat_med = float((C_LIGHT_KM_S / hz_eff) * sigma_z_med)

    summary = {
        "slice": slice_name,
        "tier": tier_name,
        "tier_meta": tier_meta,
        "n_gal": int(cat_r2["n_gal"]),
        "n_ran": int(cat_r2["n_ran"]),
        "z_eff": z_eff,
        "area_deg2": float(sum(tier_area_sr.values()) * (180.0 / np.pi) ** 2),
        "area_sr_by_region": tier_area_sr,
        "wnorm": float(cat_r2["wnorm"]),
        "shotnoise": float(cat_r2["shotnoise"]),
        "med_mag_r": float(np.nanmedian(mag_r)),
        "mean_mag_r": float(np.nanmean(mag_r)),
        "med_sigma_z_norm": float(q_sig[2]),
        "mean_sigma_z_norm": float(np.nanmean(sig_norm)),
        "sigma_z_norm_quantiles_10_25_50_75_90": [float(x) for x in q_sig],
        "med_sigma_z": float(np.nanmedian(sig_z)),
        "sigma_r_cat_med_mpc_h": sigma_r_cat_med,
        "med_template_val": float(np.nanmedian(tmpl_all)),
        "window_stitch_ratio": float(win["stitch_ratio"]),
        "window_overlap_max_rel": float(win["overlap_max_rel"]),
    }
    write_json(out_dir / f"summary_{slice_name}_{tier_name}.json", summary)
    print(
        f"[strat] Done {slice_name}/{tier_name}: area={summary['area_deg2']:.0f} deg2, "
        f"z_eff={z_eff:.4f}, med_r={summary['med_mag_r']:.3f}, "
        f"med(sig_z_norm)={summary['med_sigma_z_norm']:.5f}, "
        f"sigma_r_cat={sigma_r_cat_med:.2f} Mpc/h, "
        f"win_ov={summary['window_overlap_max_rel']:.4f}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Measure depth-stratified 3D multipoles and windows on LSx v0.92.")
    ap.add_argument("--prep-dir", type=Path, required=True)
    ap.add_argument("--sys-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--slice", required=True, choices=["z1_mid", "z2_high"])
    ap.add_argument("--tier", required=True, choices=list(TIER_SPECS.keys()))
    ap.add_argument("--threads", type=int, default=32)
    args = ap.parse_args()
    run_tier(args.slice, args.tier, args.prep_dir, args.sys_dir, args.out_dir, nthreads=args.threads)


if __name__ == "__main__":
    main()
