#!/usr/bin/env python3
"""River 2 Wave 2 — Mock-First Validation of Depth-Invariant frostz Lens Selections
on `narcissus.population` Spatial-Depth Mocks (Strictly Mock-Based).

Tests 8 candidate lens selection strategies on 6 clustered `narcissus.galaxies` +
`narcissus.population` lightcones with real UNIONS NSIDE=1024->256 multi-band
survey-property maps (`depth_{u,g,r,i,z}`, `seeing_T`, `ebv_dust`):
  1. baseline_i22p5        : 17.5 < i < 22.5, 5-bin (matches Wave 6 clean_5b)
  2. raw_deepopt           : 17.5 < i < 22.5, sig_z/(1+z)<=0.035, odds>=0.70, 5-bin (depth blow-up)
  3. bright_i21p5          : 17.5 < i < 21.5, 5-bin (homogeneous bright-limit cut)
  4. joint_riz_complete    : 17.5 < i < 22.0, r < 22.5, z < 21.8, 5-bin (joint 3-band completeness)
  5. depth_stratified_q70  : 17.5 < i < 22.5, local top-70% (sig_z, odds) in 10x3 (depth, seeing) strata
  6. depth_decorrelated_q70: 17.5 < i < 22.5, top-70% of sig_z / sig_z_pred(SP) per z-bin
  7. opt_4bin_strat_q70    : 4-bin [0.20, 0.36, 0.52, 0.68, 0.85] + depth_stratified_q70
  8. opt_4bin_bright_i21p5 : 4-bin [0.20, 0.36, 0.52, 0.68, 0.85] + bright_i21p5

Zero real galaxy counts or shear are read, computed, or plotted.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_ENABLE_X64", "True")

import h5py
import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

BV_DIR = Path(__file__).resolve().parent
R3W6_SRC = Path("/project/6001537/cmurray/holiday_watershed/narcissus-river3-w6/src")
HW_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")
R4_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4/data")
OUT_JSON = R4_DATA_DIR / "wave8_depth_invariant_mocks.json"

for p in (str(BV_DIR), str(R3W6_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from narcissus import galaxies, lognormal, population as pop, population_mirror as pm, wsys  # noqa: E402
from narcissus.theory import Cosmology, RadialWindow, shell_cls  # noqa: E402
from depth_invariant_selection import (  # noqa: E402
    FROSTZ_EDGES_4BIN,
    FROSTZ_EDGES_5BIN,
    compute_composite_depth_and_seeing,
    depth_selection_coupling_slope,
    extract_depth_design_matrix,
    select_depth_decorrelated_sigma_z,
    select_depth_stratified_quality,
)


def _cl_to_wtheta(cl: np.ndarray, theta_arcmin: np.ndarray, lmin: int = 8) -> np.ndarray:
    """Exact Legendre transform w(theta) = sum_ell (2l+1)/(4pi) C_ell P_ell(cos theta)."""
    ell = np.arange(len(cl), dtype=np.float64)
    c_use = cl.copy()
    c_use[:lmin] = 0.0
    x = np.cos(np.deg2rad(theta_arcmin / 60.0))
    p0 = np.ones_like(x)
    p1 = x.copy()
    w = (2.0 * 0.0 + 1.0) * c_use[0] * p0
    if len(cl) > 1:
        w = w + 3.0 * c_use[1] * p1
    for l in range(2, len(cl)):
        p2 = ((2.0 * l - 1.0) * x * p1 - (l - 1.0) * p0) / l
        if c_use[l] != 0.0:
            w = w + (2.0 * l + 1.0) * c_use[l] * p2
        p0, p1 = p1, p2
    return w / (4.0 * np.pi)


def _measure_wtheta_map(
    counts: np.ndarray,
    pix_fp: np.ndarray,
    nside: int,
    theta_arcmin: np.ndarray,
    weights: np.ndarray | None = None,
    lmax: int = 384,
) -> np.ndarray:
    """Measure shot-noise-subtracted pseudo-Cl -> w(theta) on the UNIONS footprint."""
    npix = hp.nside2npix(nside)
    f_sky = len(pix_fp) / float(npix)
    w_counts = counts.astype(np.float64) if weights is None else counts.astype(np.float64) * weights
    mean_c = float(np.mean(w_counts))
    if mean_c <= 0:
        return np.zeros_like(theta_arcmin)
    delta_map = np.zeros(npix, dtype=np.float64)
    delta_map[pix_fp] = w_counts / mean_c - 1.0
    cl = hp.anafast(delta_map, lmax=lmax) / max(f_sky, 1e-6)
    omega_pix = hp.nside2pixarea(nside)
    if weights is None:
        shot = omega_pix / max(mean_c, 1e-12)
    else:
        shot = omega_pix * float(np.mean((weights**2) * counts)) / max(mean_c**2, 1e-12)
    return _cl_to_wtheta(cl - shot, theta_arcmin, lmin=8)


def _apply_strategy(
    strat: str,
    flux_obs: np.ndarray,
    z_phot: np.ndarray,
    sig_z: np.ndarray,
    odds: np.ndarray,
    depth_obj: np.ndarray,
    seeing_obj: np.ndarray,
    sp_des_obj: np.ndarray,
) -> np.ndarray:
    """Return boolean selection mask of shape (N, n_bins) for a named strategy."""
    mag_r = 22.5 - 2.5 * np.log10(np.maximum(flux_obs[:, 2], 1e-6))
    mag_i = 22.5 - 2.5 * np.log10(np.maximum(flux_obs[:, 3], 1e-6))
    mag_z = 22.5 - 2.5 * np.log10(np.maximum(flux_obs[:, 4], 1e-6))
    sig_rel = sig_z / (1.0 + z_phot)

    def _bin_mask(base: np.ndarray, edges: np.ndarray) -> np.ndarray:
        out = np.zeros((flux_obs.shape[0], edges.size - 1), dtype=bool)
        for b in range(edges.size - 1):
            out[:, b] = base & (z_phot >= edges[b]) & (z_phot < edges[b + 1])
        return out

    if strat == "baseline_i22p5":
        return _bin_mask((mag_i > 17.5) & (mag_i < 22.5), FROSTZ_EDGES_5BIN)
    if strat == "raw_deepopt":
        base = (mag_i > 17.5) & (mag_i < 22.5) & (sig_rel <= 0.035) & (odds >= 0.70)
        return _bin_mask(base, FROSTZ_EDGES_5BIN)
    if strat == "bright_i21p5":
        return _bin_mask((mag_i > 17.5) & (mag_i < 21.5), FROSTZ_EDGES_5BIN)
    if strat == "joint_riz_complete":
        base = (mag_i > 17.5) & (mag_i < 22.0) & (mag_r < 22.5) & (mag_z < 21.8)
        return _bin_mask(base, FROSTZ_EDGES_5BIN)
    if strat == "depth_stratified_q70":
        base = (mag_i > 17.5) & (mag_i < 22.5)
        return select_depth_stratified_quality(
            z_phot, sig_rel, odds, depth_obj, seeing_obj, FROSTZ_EDGES_5BIN,
            keep_frac=0.70, n_depth_bins=10, n_seeing_bins=3, base_mask=base,
        )
    if strat == "depth_decorrelated_q70":
        base = (mag_i > 17.5) & (mag_i < 22.5)
        mask, _ = select_depth_decorrelated_sigma_z(
            z_phot, sig_rel, sp_des_obj, FROSTZ_EDGES_5BIN,
            keep_frac=0.70, l2=10.0, base_mask=base,
        )
        return mask
    if strat == "opt_4bin_strat_q70":
        base = (mag_i > 17.5) & (mag_i < 22.5)
        return select_depth_stratified_quality(
            z_phot, sig_rel, odds, depth_obj, seeing_obj, FROSTZ_EDGES_4BIN,
            keep_frac=0.70, n_depth_bins=10, n_seeing_bins=3, base_mask=base,
        )
    if strat == "opt_4bin_bright_i21p5":
        return _bin_mask((mag_i > 17.5) & (mag_i < 21.5), FROSTZ_EDGES_4BIN)
    raise ValueError(f"Unknown strategy: {strat}")


def _photoz_metrics(z_true: np.ndarray, z_phot: np.ndarray, pop_idx: np.ndarray, mask_2d: np.ndarray) -> dict:
    """Compute sigma_NMAD, outlier fraction, effective bias b1, red fraction, and per-bin std(dz)."""
    m_any = np.any(mask_2d, axis=1)
    dz = (z_phot[m_any] - z_true[m_any]) / (1.0 + z_true[m_any])
    sig_nmad = float(1.4826 * np.median(np.abs(dz - np.median(dz)))) if dz.size else 0.0
    f_out = float(np.mean(np.abs(dz) > 0.15)) if dz.size else 0.0
    f_red = float(np.mean(pop_idx[m_any] == 1)) if dz.size else 0.0
    b1_eff = 1.35 * (1.0 - f_red) + 1.80 * f_red
    per_bin_std = []
    per_bin_nmad = []
    for b in range(mask_2d.shape[1]):
        mb = mask_2d[:, b]
        if np.any(mb):
            dz_b = (z_phot[mb] - z_true[mb]) / (1.0 + z_true[mb])
            per_bin_std.append(round(float(np.std(z_true[mb])), 4))
            per_bin_nmad.append(round(float(1.4826 * np.median(np.abs(dz_b - np.median(dz_b)))), 4))
        else:
            per_bin_std.append(0.0)
            per_bin_nmad.append(0.0)
    return {
        "n_gal": int(np.sum(m_any)),
        "sigma_nmad": round(sig_nmad, 5),
        "outlier_frac": round(f_out, 5),
        "f_red": round(f_red, 4),
        "b1_eff": round(b1_eff, 4),
        "per_bin_ztrue_std": per_bin_std,
        "per_bin_nmad": per_bin_nmad,
    }


def main() -> None:
    t0 = time.time()
    n_mocks = 6
    nside = 256
    strategies = [
        "baseline_i22p5",
        "raw_deepopt",
        "bright_i21p5",
        "joint_riz_complete",
        "depth_stratified_q70",
        "depth_decorrelated_q70",
        "opt_4bin_strat_q70",
        "opt_4bin_bright_i21p5",
    ]
    print(f"Starting River 2 Wave 2 mock depth-invariance benchmark ({len(strategies)} strategies x {n_mocks} mocks)...", flush=True)

    tables = pop.sed_tables(pm.UNIONS_BANDS)
    z_grid, templates = pm.build_sed_mixture_grid(tables)

    # Load ONLY UNIONS multi-band survey-property maps (zero real galaxy counts or shear!)
    sp_h5 = HW_DATA_DIR / "unions_v2_multiband_sp_nside1024.h5"
    with h5py.File(sp_h5, "r") as f:
        pix_1024 = f["pix"][:]
        clean_5b = f["clean_5b"][:].astype(bool)
        feat_names = [x.decode() if isinstance(x, bytes) else str(x) for x in f["feature_names"][:]]
        X_1024 = f["features"][clean_5b].astype(np.float64)
        pix_1024 = pix_1024[clean_5b]

    # Downgrade NSIDE=1024 -> NSIDE=256 via NESTED parent bitshift
    nest_1024 = hp.ring2nest(1024, pix_1024)
    nest_256 = nest_1024 >> 4
    uniq_nest, inv_idx, counts_sub = np.unique(nest_256, return_inverse=True, return_counts=True)
    keep_fp = counts_sub >= 8
    uniq_nest = uniq_nest[keep_fp]
    pix_fp = hp.nest2ring(nside, uniq_nest)
    n_fp = len(pix_fp)
    order = np.argsort(pix_fp)
    pix_fp = pix_fp[order]

    # Average SP features into NSIDE=256 pixels
    ring_256_all = hp.nest2ring(nside, nest_256)
    pos = np.searchsorted(pix_fp, ring_256_all)
    valid = (pos < n_fp) & (pix_fp[np.minimum(pos, n_fp - 1)] == ring_256_all)
    n_feat = X_1024.shape[1]
    X_fp = np.zeros((n_fp, n_feat), dtype=np.float64)
    cnt_fp = np.bincount(pos[valid], minlength=n_fp).astype(np.float64)
    for j in range(n_feat):
        col = X_1024[valid, j]
        fin = np.isfinite(col)
        s = np.bincount(pos[valid][fin], weights=col[fin], minlength=n_fp)
        c = np.bincount(pos[valid][fin], minlength=n_fp).astype(np.float64)
        med_j = float(np.nanmedian(col[fin])) if np.any(fin) else 0.0
        X_fp[:, j] = np.where(c > 0, s / np.maximum(c, 1.0), med_j)

    depth_fp, seeing_fp = compute_composite_depth_and_seeing(X_fp, feat_names)
    sp_des_fp = extract_depth_design_matrix(X_fp, feat_names)
    Z_fp, _, _ = wsys.standardize_features(X_fp)
    folds = wsys.assign_spatial_folds(pix_fp, nside_in=nside, nside_patch=8, n_folds=5, seed=20261214)

    # Precompute lognormal lightcone shells (z in [0.15, 0.95], 8 shells)
    cosmo = Cosmology(omega_m=0.3153, omega_b=0.0493, h=0.6736, n_s=0.9649, sigma_8=0.8111, m_nu=0.06)
    z_edges_shells = np.linspace(0.15, 0.95, 9)
    shells = []
    for i in range(8):
        za = np.linspace(z_edges_shells[i], z_edges_shells[i + 1], 16)
        wa = np.ones_like(za)
        shells.append(RadialWindow(za=za, wa=wa, zeff=0.5 * (za[0] + za[-1])))
    lmax_lc = 2 * nside
    cl_shells = jnp.asarray(
        shell_cls(cosmo, shells, lmax_lc, nonlinear=True, method="limber"),
        dtype=jnp.float64,
    )
    shifts = jnp.full(len(shells), 1.0, dtype=jnp.float64)

    params = pop.default_params()
    nz_pop = np.asarray(pop.galaxy_nz(params.galaxies, tables, mag_limit=23.2, band="panstarrs-i"))
    z_tab = np.asarray(tables.z, dtype=np.float64)
    area_arcmin2 = n_fp * hp.nside2pixarea(nside, degrees=True) * 3600.0
    ngal_blue_raw = float(np.trapezoid(nz_pop[0], z_tab))
    ngal_red_raw = float(np.trapezoid(nz_pop[1], z_tab))
    density_scale = min(1.0, 1_000_000.0 / max((ngal_blue_raw + ngal_red_raw) * area_arcmin2, 1.0))
    ngal_blue = ngal_blue_raw * density_scale
    ngal_red = ngal_red_raw * density_scale
    nz_blue = nz_pop[0] / max(ngal_blue_raw, 1e-12)
    nz_red = nz_pop[1] / max(ngal_red_raw, 1e-12)

    npix = hp.nside2npix(nside)
    vis = np.zeros(npix, dtype=np.float64)
    vis[pix_fp] = 1.0
    ring_to_fp = np.full(npix, -1, dtype=np.int64)
    ring_to_fp[pix_fp] = np.arange(n_fp, dtype=np.int64)

    noise_sp_fp, dust_fp = pm.spatial_noise_from_unions_sp(X_fp, feat_names)
    sky_sp_fp = np.asarray(noise_sp_fp.sky_noise, dtype=np.float64)
    psf_sp_fp = np.asarray(noise_sp_fp.psf_hlr, dtype=np.float64)
    base_noise = pm.unions_default_noise(depth_scatter=0.0)

    theta_arcmin = np.geomspace(18.0, 240.0, 14)
    mask_small = theta_arcmin < 100.0
    mask_large = theta_arcmin >= 100.0

    # Per-strategy accumulators
    store = {
        s: {
            "w_ctrl": [],
            "w_sp_raw": [],
            "w_sp_ridge": [],
            "w_sp_nn": [],
            "w_ctrl_nn": [],
            "pz_metrics": [],
            "depth_coupling": [],
        }
        for s in strategies
    }

    for m in range(n_mocks):
        tm = time.time()
        latents = lognormal.white_noise_latents(jax.random.key(6000 + m * 10), lmax_lc, (len(shells),))
        delta_shells = np.asarray(
            lognormal.lognormal_shells(cl_shells, latents, nside=nside, shifts=shifts, lmax=lmax_lc, nthreads=8),
            dtype=np.float64,
        )
        cat_b = galaxies.sample_galaxies(delta_shells, shells, z_tab, nz_blue, ngal_blue, jax.random.key(6001 + m * 10), bias=1.35, visibility=vis, nthreads=8)
        cat_r = galaxies.sample_galaxies(delta_shells, shells, z_tab, nz_red, ngal_red, jax.random.key(6002 + m * 10), bias=1.80, visibility=vis, nthreads=8)
        ra = np.concatenate([cat_b.ra, cat_r.ra])
        dec = np.concatenate([cat_b.dec, cat_r.dec])
        z_true = np.concatenate([cat_b.z, cat_r.z])
        pop_idx = np.concatenate([np.zeros(cat_b.size, dtype=np.int32), np.ones(cat_r.size, dtype=np.int32)])

        props = pop.sample_galaxy_properties(
            params.galaxies, tables, jnp.asarray(z_true, dtype=jnp.float64),
            jnp.asarray(pop_idx, dtype=jnp.int32), jax.random.key(6003 + m * 10),
            mag_limit=23.2, band="panstarrs-i",
        )
        flux_true = np.asarray(props.flux, dtype=np.float64)
        hlr_true = np.asarray(props.hlr, dtype=np.float64)

        pix_g = hp.ang2pix(nside, np.deg2rad(90.0 - dec), np.deg2rad(ra))
        fp_idx = ring_to_fp[pix_g]
        in_fp = fp_idx >= 0
        fp_idx = fp_idx[in_fp]
        z_true = z_true[in_fp]
        pop_idx = pop_idx[in_fp]
        flux_true = flux_true[in_fp]
        hlr_true = hlr_true[in_fp]

        k_obs = jax.random.key(6005 + m * 10)
        # Pass A: Uniform-depth control
        obs_ctrl = pop.observe(jnp.asarray(flux_true), jnp.asarray(hlr_true), k_obs, base_noise, detection_band=2)
        f_ctrl, e_ctrl = np.asarray(obs_ctrl.flux), np.asarray(obs_ctrl.flux_err)
        zp_c, sz_c, od_c = pm.photoz_batched(f_ctrl, e_ctrl, z_grid, templates)

        # Pass B: Spatially varying real UNIONS depth + seeing + dust
        flux_sp_in = flux_true * dust_fp[fp_idx]
        noise_g = pop.NoiseModel(
            sky_noise=jnp.asarray(sky_sp_fp[fp_idx]),
            aperture=base_noise.aperture,
            poisson_scale=base_noise.poisson_scale,
            depth_scatter=jnp.zeros(5, dtype=jnp.float64),
            psf_hlr=jnp.asarray(psf_sp_fp[fp_idx]),
            psf_scatter=jnp.asarray(0.0, dtype=jnp.float64),
            radius_scale=base_noise.radius_scale,
            radius_noise=base_noise.radius_noise,
        )
        obs_sp = pop.observe(jnp.asarray(flux_sp_in), jnp.asarray(hlr_true), k_obs, noise_g, detection_band=2)
        f_sp, e_sp = np.asarray(obs_sp.flux), np.asarray(obs_sp.flux_err)
        zp_s, sz_s, od_s = pm.photoz_batched(f_sp, e_sp, z_grid, templates)

        depth_obj = depth_fp[fp_idx]
        seeing_obj = seeing_fp[fp_idx]
        sp_des_obj = sp_des_fp[fp_idx]
        mag_i_sp = 22.5 - 2.5 * np.log10(np.maximum(f_sp[:, 3], 1e-6))
        base_22p5_sp = (mag_i_sp > 17.5) & (mag_i_sp < 22.5) & (zp_s >= 0.20) & (zp_s < 0.85)

        for s in strategies:
            m_c = _apply_strategy(s, f_ctrl, zp_c, sz_c, od_c, depth_obj, seeing_obj, sp_des_obj)
            m_s = _apply_strategy(s, f_sp, zp_s, sz_s, od_s, depth_obj, seeing_obj, sp_des_obj)

            c_ctrl = np.bincount(fp_idx[np.any(m_c, axis=1)], minlength=n_fp)
            c_sp = np.bincount(fp_idx[np.any(m_s, axis=1)], minlength=n_fp)

            r_sp = wsys.fit_ridge_wsys(c_sp, Z_fp, l2=50.0)
            nn_sp = wsys.fit_mlp_sysnet_wsys(c_sp, Z_fp, folds, hidden_dims=(32, 16), l2=1e-2, n_epochs=70, seed=700 + m)
            nn_ctrl = wsys.fit_mlp_sysnet_wsys(c_ctrl, Z_fp, folds, hidden_dims=(32, 16), l2=1e-2, n_epochs=70, seed=800 + m)

            store[s]["w_ctrl"].append(_measure_wtheta_map(c_ctrl, pix_fp, nside, theta_arcmin))
            store[s]["w_sp_raw"].append(_measure_wtheta_map(c_sp, pix_fp, nside, theta_arcmin))
            store[s]["w_sp_ridge"].append(_measure_wtheta_map(c_sp, pix_fp, nside, theta_arcmin, weights=r_sp["weights"]))
            store[s]["w_sp_nn"].append(_measure_wtheta_map(c_sp, pix_fp, nside, theta_arcmin, weights=nn_sp["weights"]))
            store[s]["w_ctrl_nn"].append(_measure_wtheta_map(c_ctrl, pix_fp, nside, theta_arcmin, weights=nn_ctrl["weights"]))
            if m == 0:
                store[s]["pz_metrics"] = _photoz_metrics(z_true, zp_s, pop_idx, m_s)
                store[s]["depth_coupling"] = depth_selection_coupling_slope(np.any(m_s, axis=1), base_22p5_sp, depth_obj)

        print(f"  Mock {m + 1}/{n_mocks} complete in {time.time() - tm:.1f}s", flush=True)

    # Summarize chi2/dof vs uniform-depth control across all 6 mocks
    summary = {}
    n_base = float(store["baseline_i22p5"]["pz_metrics"]["n_gal"])
    for s in strategies:
        wc = np.asarray(store[s]["w_ctrl"])
        w_raw = np.asarray(store[s]["w_sp_raw"])
        w_rid = np.asarray(store[s]["w_sp_ridge"])
        w_nn = np.asarray(store[s]["w_sp_nn"])
        w_cnn = np.asarray(store[s]["w_ctrl_nn"])

        # Variance of uniform-depth control w(theta) across mocks (plus 5% floor to prevent tiny-N noise)
        var_w = np.var(wc, axis=0, ddof=1)
        var_w = np.maximum(var_w, (0.04 * np.abs(np.mean(wc, axis=0))) ** 2 + 1e-10)
        mean_ctrl = np.mean(wc, axis=0)

        def _rchi2(arr: np.ndarray, mask: np.ndarray) -> float:
            # Mean chi2/dof per mock against matched-seed control
            diff = arr[:, mask] - wc[:, mask]
            return round(float(np.mean(np.mean((diff**2) / var_w[None, mask], axis=1))), 3)

        pz = store[s]["pz_metrics"]
        summary[s] = {
            "n_frac_vs_baseline": round(pz["n_gal"] / max(n_base, 1.0), 4),
            "sigma_nmad": pz["sigma_nmad"],
            "outlier_frac": pz["outlier_frac"],
            "f_red": pz["f_red"],
            "b1_eff": pz["b1_eff"],
            "per_bin_nmad": pz["per_bin_nmad"],
            "per_bin_ztrue_std": pz["per_bin_ztrue_std"],
            "depth_coupling": store[s]["depth_coupling"],
            "rchi2_raw_all": _rchi2(w_raw, np.ones(len(theta_arcmin), dtype=bool)),
            "rchi2_raw_small": _rchi2(w_raw, mask_small),
            "rchi2_raw_large": _rchi2(w_raw, mask_large),
            "rchi2_ridge_small": _rchi2(w_rid, mask_small),
            "rchi2_ridge_large": _rchi2(w_rid, mask_large),
            "rchi2_nn_all": _rchi2(w_nn, np.ones(len(theta_arcmin), dtype=bool)),
            "rchi2_nn_small": _rchi2(w_nn, mask_small),
            "rchi2_nn_large": _rchi2(w_nn, mask_large),
            "rchi2_null_oversub_all": _rchi2(w_cnn, np.ones(len(theta_arcmin), dtype=bool)),
            "w_ctrl_mean": [round(float(x), 7) for x in mean_ctrl],
            "w_sp_raw_mean": [round(float(x), 7) for x in np.mean(w_raw, axis=0)],
            "w_sp_nn_mean": [round(float(x), 7) for x in np.mean(w_nn, axis=0)],
            "w_ctrl_std": [round(float(x), 7) for x in np.sqrt(var_w)],
        }
        print(
            f"  [{s:24s}] n_frac={summary[s]['n_frac_vs_baseline']:.2f} | "
            f"sig_NMAD={pz['sigma_nmad']:.4f} | b1={pz['b1_eff']:.3f} | "
            f"depth_slope={store[s]['depth_coupling']['slope_per_sigma_depth']:+.4f} | "
            f"raw(<=100/>100)={summary[s]['rchi2_raw_small']:.2f}/{summary[s]['rchi2_raw_large']:.2f} | "
            f"NN(<=100/>100)={summary[s]['rchi2_nn_small']:.2f}/{summary[s]['rchi2_nn_large']:.2f} | "
            f"null_ov={summary[s]['rchi2_null_oversub_all']:.3f}",
            flush=True,
        )

    out = {
        "strictly_mock_based": True,
        "n_mocks": n_mocks,
        "nside": nside,
        "theta_arcmin": [round(float(x), 3) for x in theta_arcmin],
        "strategies": summary,
        "wall_time_s": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"Saved {OUT_JSON} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
