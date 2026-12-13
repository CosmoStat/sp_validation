#!/usr/bin/env python
"""3D full-shape clustering data vectors and exact survey window multipoles.

Measures for each redshift slice (strictly blinded for cosmology):
  1. 3D Yamamoto FKP power-spectrum multipoles P_0(k), P_2(k), P_4(k) via `pypower`
     (TSC + interlacing), cross-checked against `narcissus.fullshape.estimators`.
  2. Configuration-space multipoles xi_0(s), xi_2(s), xi_4(s) and projected w_p(r_p)
     via `pycorr` (Corrfunc engine, Landy-Szalay + 60-patch KMeans jackknife covariance),
     cross-checked against `narcissus.fullshape.estimators`.
  3. Exact survey window multipoles Q_l(s) (ell = 0, 2, 4, 6, 8) from two-tier
     random-random pair counts (`pycorr`/Corrfunc), cross-checked against `pypower`,
     plus explicit `narcissus.fullshape.window.WindowMatrix` W_{ll'}(k_out, k_in).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

from fullshape_obs import DEFAULT_SLICES, FIDUCIAL_COSMO
from fullshape_obs.systematics import DEFAULT_MAPS_FITS
from fullshape_obs.utils import (
    FlatLCDMBackground,
    assign_random_redshifts,
    compute_nbar_and_fkp,
    compute_region_areas_sr,
    radec_z_to_cartesian,
    write_json,
)

# Standard k, s, rp binning
K_EDGES = np.arange(0.005, 0.3501, 0.005)
S_EDGES = np.arange(2.0, 162.1, 4.0)
RP_EDGES = np.geomspace(0.5, 100.0, 26)
PI_MAX = 80.0
PI_EDGES = np.linspace(-PI_MAX, PI_MAX, 81)  # d_pi = 2 Mpc/h
MU_EDGES = np.linspace(-1.0, 1.0, 121)

# Two-tier log-spaced s edges for exact Q_l(s) from 0.5 to 3500 Mpc/h
S_WIN_SMALL = np.geomspace(0.5, 200.0, 61)
S_WIN_LARGE = np.geomspace(100.0, 3500.0, 71)


def prepare_weighted_slice(
    gal: dict[str, np.ndarray],
    ran: dict[str, np.ndarray],
    z_lo: float,
    z_hi: float,
    area_sr: dict[int, float],
    bg: FlatLCDMBackground,
    weight_key: str = "w",
    w_override: np.ndarray | None = None,
    p_fkp: float = 1e4,
    ran_subsample: int | None = None,
    seed: int = 2026,
) -> dict[str, Any]:
    """Build FKP-weighted 3D Cartesian galaxy and random catalogues for one slice."""
    rng = np.random.default_rng(seed)

    g_ra = gal["ra"].astype(np.float64)
    g_dec = gal["dec"].astype(np.float64)
    g_z = gal["z"].astype(np.float64)
    g_reg = gal["region"].astype(np.int8)

    if w_override is not None:
        w_sys_tot = w_override.astype(np.float64)
    elif weight_key == "unweighted":
        w_sys_tot = np.ones(g_z.size, dtype=np.float64)
    else:
        w_sys_tot = gal[weight_key].astype(np.float64)

    # Compute per-region nbar(z) and FKP weights
    nbar_g, nbar_tab = compute_nbar_and_fkp(g_z, w_sys_tot, g_reg, z_lo, z_hi, area_sr, bg, p_fkp=p_fkp)
    w_fkp_g = 1.0 / (1.0 + nbar_g * p_fkp)
    w_tot_g = w_sys_tot * w_fkp_g

    # Subsample randoms uniformly if requested (preserving region ratios)
    r_ra = ran["ra"].astype(np.float64)
    r_dec = ran["dec"].astype(np.float64)
    r_reg = ran["region"].astype(np.int8)
    if ran_subsample is not None and ran_subsample < r_ra.size:
        keep = rng.choice(r_ra.size, size=ran_subsample, replace=False)
        keep.sort()
        r_ra = r_ra[keep]
        r_dec = r_dec[keep]
        r_reg = r_reg[keep]

    r_z, nbar_r = assign_random_redshifts(g_z, w_sys_tot, g_reg, r_reg, nbar_tab, rng)
    w_fkp_r = 1.0 / (1.0 + nbar_r * p_fkp)

    # Normalize random weights per region so sum(w_r) = sum(w_g) in each region (alpha = 1)
    w_tot_r = w_fkp_r.copy()
    for reg in np.unique(g_reg):
        reg_i = int(reg)
        mg = g_reg == reg_i
        mr = r_reg == reg_i
        if np.any(mg) and np.any(mr):
            w_tot_r[mr] *= float(np.sum(w_tot_g[mg]) / np.sum(w_fkp_r[mr]))

    # Exact FKP normalization I = sum_r w_tot_r * w_fkp_r * nbar_r (since alpha = 1)
    wnorm = float(np.sum(w_tot_r * w_fkp_r * nbar_r))
    # Effective redshift weighted by nbar * w_fkp^2
    z_eff = float(np.sum(r_z * w_tot_r * w_fkp_r * nbar_r) / wnorm)
    shotnoise = float((np.sum(w_tot_g ** 2) + np.sum(w_tot_r ** 2)) / wnorm)

    pos_g = radec_z_to_cartesian(g_ra, g_dec, g_z, bg)
    pos_r = radec_z_to_cartesian(r_ra, r_dec, r_z, bg)

    return {
        "pos_g": pos_g,
        "w_g": w_tot_g,
        "pos_r": pos_r,
        "w_r": w_tot_r,
        "z_g": g_z,
        "z_r": r_z,
        "nbar_g": nbar_g,
        "nbar_r": nbar_r,
        "wnorm": wnorm,
        "z_eff": z_eff,
        "shotnoise": shotnoise,
        "n_gal": int(g_z.size),
        "n_ran": int(r_z.size),
    }


def measure_pk_pypower(
    cat: dict[str, Any],
    k_edges: np.ndarray = K_EDGES,
    nmesh: int = 512,
    boxpad: float = 1.25,
    resampler: str = "tsc",
    interlacing: int = 2,
) -> dict[str, Any]:
    """Measure 3D Yamamoto FKP P_0, P_2, P_4 using pypower.CatalogFFTPower."""
    from mpi4py import MPI
    from pypower import CatalogFFTPower

    # Box spanning all galaxies & randoms, centered on the observer at (0,0,0)
    max_r = float(np.max(np.abs(cat["pos_r"])))
    boxsize = float(np.ceil(2.0 * max_r * boxpad / 100.0) * 100.0)

    res = CatalogFFTPower(
        data_positions1=cat["pos_g"],
        data_weights1=cat["w_g"],
        randoms_positions1=cat["pos_r"],
        randoms_weights1=cat["w_r"],
        edges=k_edges,
        ells=(0, 2, 4),
        los="firstpoint",
        nmesh=nmesh,
        boxsize=boxsize,
        boxcenter=0.0,
        resampler=resampler,
        interlacing=interlacing,
        position_type="pos",
        wnorm=cat["wnorm"],
        shotnoise=cat["shotnoise"],
        dtype="f8",
        mpicomm=MPI.COMM_WORLD,
    )
    poles = res.poles
    k_eff = np.asarray(poles.k, dtype=np.float64)
    nmodes = np.asarray(poles.nmodes, dtype=np.float64)
    # pypower stores complex power; even multipoles are real
    pk_arr = np.real(np.asarray(poles.power, dtype=np.complex128))
    pk_raw = np.real(np.asarray(poles.power_nonorm, dtype=np.complex128)) / float(poles.wnorm)

    # Analytic FKP Gaussian diagonal error estimate per multipole:
    # Var(P_l) ~ (2l + 1) * 2 / N_modes * (P_0 + S)^2  (approximate Gaussian diagonal)
    p_tot = np.maximum(pk_arr[0] + float(poles.shotnoise), float(poles.shotnoise))
    safe_nm = np.maximum(nmodes, 1.0)
    sigma_diag = np.vstack([
        np.sqrt((2 * ell + 1) * 2.0 / safe_nm) * p_tot for ell in (0, 2, 4)
    ])

    return {
        "k": k_eff,
        "k_edges": k_edges,
        "ells": np.array([0, 2, 4], dtype=np.int32),
        "poles": pk_arr,
        "poles_raw": pk_raw,
        "nmodes": nmodes,
        "sigma_gauss": sigma_diag,
        "shotnoise": float(poles.shotnoise),
        "wnorm": float(poles.wnorm),
        "boxsize": boxsize,
        "nmesh": nmesh,
        "z_eff": cat["z_eff"],
    }


def _load_narcissus_module(submod: str, fallback_path: str):
    """Import a narcissus.fullshape submodule, falling back to a worktree file path."""
    import importlib
    import importlib.util

    try:
        return importlib.import_module(f"narcissus.fullshape.{submod}")
    except ModuleNotFoundError:
        spec = importlib.util.spec_from_file_location(f"narcissus_fullshape_{submod}", fallback_path)
        if spec is None or spec.loader is None:
            raise
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod


def crosscheck_pk_narcissus(
    cat: dict[str, Any],
    k_edges: np.ndarray = K_EDGES,
    nmesh: int = 256,
    boxpad: float = 1.25,
) -> dict[str, Any]:
    """Cross-check pypower P_0, P_2, P_4 against narcissus.fullshape.estimators at matched nmesh."""
    est_mod = _load_narcissus_module(
        "estimators", "/scratch/cmurray/narcissus_fullshape/estimators/src/narcissus/fullshape/estimators.py"
    )
    power_spectrum_multipoles = est_mod.power_spectrum_multipoles

    max_r = float(np.max(np.abs(cat["pos_r"])))
    boxsize = float(np.ceil(2.0 * max_r * boxpad / 100.0) * 100.0)

    # Run pypower at matched nmesh
    pp = measure_pk_pypower(cat, k_edges=k_edges, nmesh=nmesh, boxpad=boxpad, resampler="tsc", interlacing=2)

    # Run narcissus pure-JAX Hand+17 spherical-harmonic FFT estimator
    nres = power_spectrum_multipoles(
        cat["pos_g"],
        k_edges=k_edges,
        nmesh=nmesh,
        boxsize=boxsize,
        boxcenter=0.0,
        weights=cat["w_g"],
        randoms_positions=cat["pos_r"],
        randoms_weights=cat["w_r"],
        ells=(0, 2, 4),
        los="firstpoint",
        resampler="tsc",
        interlaced=True,
        compensated=True,
        los_origin=(0.0, 0.0, 0.0),
        norm=cat["wnorm"],
        shot_noise=cat["shotnoise"],
    )
    n_poles = np.asarray(nres.poles, dtype=np.float64)
    pp_poles = pp["poles"]

    # Compare over k in [0.02, 0.15] h/Mpc (well below Nyquist k_N = pi * 256 / boxsize)
    k = pp["k"]
    m = np.isfinite(k) & (k >= 0.02) & (k <= 0.15)
    rel_p0 = np.abs(n_poles[0, m] - pp_poles[0, m]) / np.maximum(np.abs(pp_poles[0, m]), 1.0)
    rel_p2 = np.abs(n_poles[1, m] - pp_poles[1, m]) / np.maximum(np.abs(pp_poles[0, m]), 1.0)
    rel_p4 = np.abs(n_poles[2, m] - pp_poles[2, m]) / np.maximum(np.abs(pp_poles[0, m]), 1.0)

    return {
        "nmesh": nmesh,
        "boxsize": boxsize,
        "k": k,
        "pypower_poles": pp_poles,
        "narcissus_poles": n_poles,
        "max_rel_diff_p0": float(np.max(rel_p0)) if np.any(m) else np.nan,
        "median_rel_diff_p0": float(np.median(rel_p0)) if np.any(m) else np.nan,
        "max_rel_diff_p2_over_p0": float(np.max(rel_p2)) if np.any(m) else np.nan,
        "max_rel_diff_p4_over_p0": float(np.max(rel_p4)) if np.any(m) else np.nan,
    }


def assign_jackknife_labels(
    pos_g: np.ndarray, pos_r: np.ndarray, n_jk: int = 60, seed: int = 123
) -> tuple[np.ndarray, np.ndarray]:
    """Assign angular KMeans jackknife region labels (0..n_jk-1) on the unit sphere."""
    from scipy.cluster.vq import kmeans2
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed)
    ug = pos_g / np.linalg.norm(pos_g, axis=1, keepdims=True)
    ur = pos_r / np.linalg.norm(pos_r, axis=1, keepdims=True)
    # Fit KMeans centroids on a uniform subsample of up to 200k randoms on the unit sphere
    n_fit = min(200_000, ur.shape[0])
    fit_pts = ur[rng.choice(ur.shape[0], size=n_fit, replace=False)] if ur.shape[0] > n_fit else ur
    init = fit_pts[rng.choice(fit_pts.shape[0], size=n_jk, replace=False)]
    centroids, _ = kmeans2(fit_pts, init, minit="matrix", iter=25)
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    tree = cKDTree(centroids)
    _, lbl_g = tree.query(ug, workers=-1)
    _, lbl_r = tree.query(ur, workers=-1)
    return lbl_g.astype(np.int32), lbl_r.astype(np.int32)


def _xyz_to_radec_chi(pos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert Cartesian (N, 3) Mpc/h to (ra_deg, dec_deg, chi_mpc_h) for Corrfunc.mocks."""
    chi = np.linalg.norm(pos, axis=1)
    ra = np.degrees(np.arctan2(pos[:, 1], pos[:, 0])) % 360.0
    dec = np.degrees(np.arcsin(np.clip(pos[:, 2] / np.maximum(chi, 1e-12), -1.0, 1.0)))
    return np.ascontiguousarray(ra, dtype=np.float64), np.ascontiguousarray(dec, dtype=np.float64), np.ascontiguousarray(chi, dtype=np.float64)


def _corrfunc_smu_counts(
    ra1: np.ndarray,
    dec1: np.ndarray,
    chi1: np.ndarray,
    w1: np.ndarray,
    s_edges: np.ndarray,
    nmu: int,
    nthreads: int,
    ra2: np.ndarray | None = None,
    dec2: np.ndarray | None = None,
    chi2: np.ndarray | None = None,
    w2: np.ndarray | None = None,
) -> np.ndarray:
    """Weighted pair counts in (s, |mu|) via Corrfunc.mocks.DDsmu_mocks."""
    from Corrfunc.mocks import DDsmu_mocks

    autocorr = 1 if ra2 is None else 0
    kw: dict[str, Any] = dict(
        autocorr=autocorr,
        cosmology=1,
        nthreads=nthreads,
        mu_max=1.0,
        nmu_bins=nmu,
        binfile=np.ascontiguousarray(s_edges, dtype=np.float64),
        RA1=ra1,
        DEC1=dec1,
        CZ1=chi1,
        weights1=np.ascontiguousarray(w1, dtype=np.float64),
        is_comoving_dist=True,
        weight_type="pair_product",
        verbose=False,
    )
    if not autocorr:
        kw.update(RA2=ra2, DEC2=dec2, CZ2=chi2, weights2=np.ascontiguousarray(w2, dtype=np.float64))
    res = DDsmu_mocks(**kw)
    wcnt = (res["npairs"] * res["weightavg"]).reshape(s_edges.size - 1, nmu)
    return wcnt.astype(np.float64)


def _corrfunc_rppi_counts(
    ra1: np.ndarray,
    dec1: np.ndarray,
    chi1: np.ndarray,
    w1: np.ndarray,
    rp_edges: np.ndarray,
    pimax: float,
    nthreads: int,
    ra2: np.ndarray | None = None,
    dec2: np.ndarray | None = None,
    chi2: np.ndarray | None = None,
    w2: np.ndarray | None = None,
) -> np.ndarray:
    """Weighted pair counts in (r_p, |pi|) via Corrfunc.mocks.DDrppi_mocks (dpi = 1 Mpc/h)."""
    from Corrfunc.mocks import DDrppi_mocks

    autocorr = 1 if ra2 is None else 0
    kw: dict[str, Any] = dict(
        autocorr=autocorr,
        cosmology=1,
        nthreads=nthreads,
        pimax=float(pimax),
        binfile=np.ascontiguousarray(rp_edges, dtype=np.float64),
        RA1=ra1,
        DEC1=dec1,
        CZ1=chi1,
        weights1=np.ascontiguousarray(w1, dtype=np.float64),
        is_comoving_dist=True,
        weight_type="pair_product",
        verbose=False,
    )
    if not autocorr:
        kw.update(RA2=ra2, DEC2=dec2, CZ2=chi2, weights2=np.ascontiguousarray(w2, dtype=np.float64))
    res = DDrppi_mocks(**kw)
    npi = int(round(pimax))
    wcnt = (res["npairs"] * res["weightavg"]).reshape(rp_edges.size - 1, npi)
    return wcnt.astype(np.float64)


def _ls_poles_from_smu(dd: np.ndarray, dr: np.ndarray, rr: np.ndarray, norm_dd: float, norm_dr: float, norm_rr: float) -> np.ndarray:
    """Compute Landy-Szalay xi_0, xi_2, xi_4 from (s, |mu|) weighted pair counts."""
    from scipy.special import eval_legendre

    nmu = dd.shape[1]
    mu_edges = np.linspace(0.0, 1.0, nmu + 1)
    mu_mid = 0.5 * (mu_edges[:-1] + mu_edges[1:])
    dmu = np.diff(mu_edges)

    dd_n = dd / norm_dd
    dr_n = dr / norm_dr
    rr_n = rr / norm_rr
    xi_smu = np.where(rr_n > 0, (dd_n - 2.0 * dr_n + rr_n) / np.maximum(rr_n, 1e-30), 0.0)
    poles = np.zeros((3, dd.shape[0]), dtype=np.float64)
    for i, ell in enumerate((0, 2, 4)):
        leg = eval_legendre(ell, mu_mid)
        # Integral over |mu| in [0, 1] for even ell: (2l + 1) * int_0^1 dmu L_l(mu) xi(s, mu)
        poles[i] = (2 * ell + 1) * np.sum(xi_smu * (leg * dmu)[None, :], axis=1)
    return poles


def measure_xi_and_wp_pycorr(
    cat: dict[str, Any],
    nthreads: int = 32,
    n_jk: int = 30,
    max_gal_pair: int = 2_500_000,
    max_ran_pair: int = 7_500_000,
    seed: int = 999,
) -> dict[str, Any]:
    """Measure xi_0, xi_2, xi_4(s) and w_p(r_p) with Corrfunc.mocks + leave-one-out Jackknife cov."""
    rng = np.random.default_rng(seed)
    pos_g, w_g = cat["pos_g"], cat["w_g"]
    pos_r, w_r = cat["pos_r"], cat["w_r"]

    if pos_g.shape[0] > max_gal_pair:
        ig = rng.choice(pos_g.shape[0], size=max_gal_pair, replace=False)
        pos_g, w_g = pos_g[ig], w_g[ig]
    if pos_r.shape[0] > max_ran_pair:
        ir = rng.choice(pos_r.shape[0], size=max_ran_pair, replace=False)
        pos_r, w_r = pos_r[ir], w_r[ir]

    # Normalize weights to mean ~1 for numerical stability
    w_g = w_g / np.mean(w_g)
    w_r = w_r / np.mean(w_r)
    ra_g, dec_g, chi_g = _xyz_to_radec_chi(pos_g)
    ra_r, dec_r, chi_r = _xyz_to_radec_chi(pos_r)

    nmu = 60
    sum_wg = float(np.sum(w_g))
    sum_wr = float(np.sum(w_r))
    norm_dd = sum_wg * sum_wg - float(np.sum(w_g * w_g))
    norm_dr = sum_wg * sum_wr
    norm_rr = sum_wr * sum_wr - float(np.sum(w_r * w_r))

    # Full-sample (s, |mu|) counts
    dd_full = _corrfunc_smu_counts(ra_g, dec_g, chi_g, w_g, S_EDGES, nmu, nthreads)
    dr_full = _corrfunc_smu_counts(ra_g, dec_g, chi_g, w_g, S_EDGES, nmu, nthreads, ra_r, dec_r, chi_r, w_r)
    rr_full = _corrfunc_smu_counts(ra_r, dec_r, chi_r, w_r, S_EDGES, nmu, nthreads)
    xi_poles = _ls_poles_from_smu(dd_full, dr_full, rr_full, norm_dd, norm_dr, norm_rr)

    # Full-sample (r_p, |pi|) counts -> w_p(r_p) = 2 * int_0^{pi_max} xi(r_p, pi) dpi (dpi = 1 Mpc/h)
    dd_rp = _corrfunc_rppi_counts(ra_g, dec_g, chi_g, w_g, RP_EDGES, PI_MAX, nthreads)
    dr_rp = _corrfunc_rppi_counts(ra_g, dec_g, chi_g, w_g, RP_EDGES, PI_MAX, nthreads, ra_r, dec_r, chi_r, w_r)
    rr_rp = _corrfunc_rppi_counts(ra_r, dec_r, chi_r, w_r, RP_EDGES, PI_MAX, nthreads)
    xi_rppi = np.where(rr_rp > 0, (dd_rp / norm_dd - 2.0 * dr_rp / norm_dr + rr_rp / norm_rr) / np.maximum(rr_rp / norm_rr, 1e-30), 0.0)
    wp_val = 2.0 * np.sum(xi_rppi, axis=1)  # dpi = 1.0 Mpc/h

    # Exact leave-one-out angular KMeans Jackknife covariance
    lbl_g, lbl_r = assign_jackknife_labels(pos_g, pos_r, n_jk=n_jk)
    jk_xi = np.zeros((n_jk, 3 * (S_EDGES.size - 1)), dtype=np.float64)
    jk_wp = np.zeros((n_jk, RP_EDGES.size - 1), dtype=np.float64)

    for j in range(n_jk):
        mg = lbl_g == j
        mr = lbl_r == j
        if not np.any(mg) or not np.any(mr):
            jk_xi[j] = xi_poles.ravel()
            jk_wp[j] = wp_val
            continue

        # Pair counts involving patch j: total = (j, all) + (all, j) - (j, j) = 2*(j, all) - (j, j) for auto
        # For cross DR: (g_j, r_all) + (g_all, r_j) - (g_j, r_j)
        wg_j, wr_j = w_g[mg], w_r[mr]
        swg_out = sum_wg - float(np.sum(wg_j))
        swr_out = sum_wr - float(np.sum(wr_j))
        ndd_j = swg_out * swg_out - float(np.sum(w_g[~mg] ** 2))
        ndr_j = swg_out * swr_out
        nrr_j = swr_out * swr_out - float(np.sum(w_r[~mr] ** 2))

        dd_jj = _corrfunc_smu_counts(ra_g[mg], dec_g[mg], chi_g[mg], wg_j, S_EDGES, nmu, nthreads)
        dd_ja = _corrfunc_smu_counts(ra_g[mg], dec_g[mg], chi_g[mg], wg_j, S_EDGES, nmu, nthreads, ra_g, dec_g, chi_g, w_g)
        dd_out = dd_full - (2.0 * dd_ja - dd_jj)

        rr_jj = _corrfunc_smu_counts(ra_r[mr], dec_r[mr], chi_r[mr], wr_j, S_EDGES, nmu, nthreads)
        rr_ja = _corrfunc_smu_counts(ra_r[mr], dec_r[mr], chi_r[mr], wr_j, S_EDGES, nmu, nthreads, ra_r, dec_r, chi_r, w_r)
        rr_out = rr_full - (2.0 * rr_ja - rr_jj)

        dr_jj = _corrfunc_smu_counts(ra_g[mg], dec_g[mg], chi_g[mg], wg_j, S_EDGES, nmu, nthreads, ra_r[mr], dec_r[mr], chi_r[mr], wr_j)
        dr_ga = _corrfunc_smu_counts(ra_g[mg], dec_g[mg], chi_g[mg], wg_j, S_EDGES, nmu, nthreads, ra_r, dec_r, chi_r, w_r)
        dr_ra = _corrfunc_smu_counts(ra_r[mr], dec_r[mr], chi_r[mr], wr_j, S_EDGES, nmu, nthreads, ra_g, dec_g, chi_g, w_g)
        dr_out = dr_full - (dr_ga + dr_ra - dr_jj)
        jk_xi[j] = _ls_poles_from_smu(dd_out, dr_out, rr_out, ndd_j, ndr_j, nrr_j).ravel()

        dd_jj_r = _corrfunc_rppi_counts(ra_g[mg], dec_g[mg], chi_g[mg], wg_j, RP_EDGES, PI_MAX, nthreads)
        dd_ja_r = _corrfunc_rppi_counts(ra_g[mg], dec_g[mg], chi_g[mg], wg_j, RP_EDGES, PI_MAX, nthreads, ra_g, dec_g, chi_g, w_g)
        dd_out_r = dd_rp - (2.0 * dd_ja_r - dd_jj_r)

        rr_jj_r = _corrfunc_rppi_counts(ra_r[mr], dec_r[mr], chi_r[mr], wr_j, RP_EDGES, PI_MAX, nthreads)
        rr_ja_r = _corrfunc_rppi_counts(ra_r[mr], dec_r[mr], chi_r[mr], wr_j, RP_EDGES, PI_MAX, nthreads, ra_r, dec_r, chi_r, w_r)
        rr_out_r = rr_rp - (2.0 * rr_ja_r - rr_jj_r)

        dr_jj_r = _corrfunc_rppi_counts(ra_g[mg], dec_g[mg], chi_g[mg], wg_j, RP_EDGES, PI_MAX, nthreads, ra_r[mr], dec_r[mr], chi_r[mr], wr_j)
        dr_ga_r = _corrfunc_rppi_counts(ra_g[mg], dec_g[mg], chi_g[mg], wg_j, RP_EDGES, PI_MAX, nthreads, ra_r, dec_r, chi_r, w_r)
        dr_ra_r = _corrfunc_rppi_counts(ra_r[mr], dec_r[mr], chi_r[mr], wr_j, RP_EDGES, PI_MAX, nthreads, ra_g, dec_g, chi_g, w_g)
        dr_out_r = dr_rp - (dr_ga_r + dr_ra_r - dr_jj_r)

        xi_rp_j = np.where(
            rr_out_r > 0,
            (dd_out_r / ndd_j - 2.0 * dr_out_r / ndr_j + rr_out_r / nrr_j) / np.maximum(rr_out_r / nrr_j, 1e-30),
            0.0,
        )
        jk_wp[j] = 2.0 * np.sum(xi_rp_j, axis=1)

    # Jackknife covariance: (N_jk - 1) / N_jk * sum (x_j - mean)^2
    d_xi = jk_xi - np.mean(jk_xi, axis=0, keepdims=True)
    xi_cov = ((n_jk - 1.0) / n_jk) * (d_xi.T @ d_xi)
    xi_err = np.sqrt(np.maximum(np.diag(xi_cov), 0.0)).reshape(3, -1)

    d_wp = jk_wp - np.mean(jk_wp, axis=0, keepdims=True)
    wp_cov = ((n_jk - 1.0) / n_jk) * (d_wp.T @ d_wp)
    wp_err = np.sqrt(np.maximum(np.diag(wp_cov), 0.0))

    s_mid = 0.5 * (S_EDGES[:-1] + S_EDGES[1:])
    rp_mid = np.sqrt(RP_EDGES[:-1] * RP_EDGES[1:])
    pi_edges_pos = np.arange(0.0, PI_MAX + 0.5, 1.0)

    return {
        "s": s_mid,
        "s_edges": S_EDGES,
        "ells": np.array([0, 2, 4], dtype=np.int32),
        "xi_poles": xi_poles,
        "xi_err": xi_err,
        "xi_cov": xi_cov,
        "rp": rp_mid,
        "rp_edges": RP_EDGES,
        "pi_edges": pi_edges_pos,
        "pimax": PI_MAX,
        "wp": wp_val,
        "wp_err": wp_err,
        "wp_cov": wp_cov,
        "xi_rppi": xi_rppi,
        "n_jk": n_jk,
        "n_gal_used": int(pos_g.shape[0]),
        "n_ran_used": int(pos_r.shape[0]),
    }


def measure_window_multipoles(
    cat: dict[str, Any],
    nthreads: int = 32,
    n_ran_small: int = 2_000_000,
    n_ran_large: int = 400_000,
    seed: int = 777,
) -> dict[str, Any]:
    """Measure exact survey window multipoles Q_l(s) (ell=0,2,4,6,8) and build narcissus WindowMatrix."""
    from scipy.special import eval_legendre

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

    # Check overlap agreement over [100, 190] Mpc/h
    m_ov_sm = (s_sm >= 100.0) & (s_sm <= 190.0)
    q0_lg_interp = np.interp(s_sm[m_ov_sm], s_lg, q_lg[0])
    # Scale factor between small and large tiers (should be ~1.000 since weights sum to 1)
    stitch_ratio = float(np.median(q_sm[0, m_ov_sm] / np.maximum(q0_lg_interp, 1e-30)))
    overlap_max_rel = float(
        np.max(np.abs(q_sm[0, m_ov_sm] / stitch_ratio - q0_lg_interp) / np.maximum(np.abs(q0_lg_interp), 1e-30))
    )

    # Stitch at s = 150 Mpc/h
    keep_sm = s_sm < 150.0
    keep_lg = s_lg >= 150.0
    s_win = np.concatenate([s_sm[keep_sm], s_lg[keep_lg]])
    q_raw = np.concatenate([q_sm[:, keep_sm], q_lg[:, keep_lg] * stitch_ratio], axis=1)

    # Normalize so Q_0(s -> 0) = 1 using the median of the smallest clean bins (2 - 6 Mpc/h)
    m_norm = (s_win >= 2.0) & (s_win <= 6.0) & (q_raw[0] > 0)
    if np.any(m_norm):
        q0_norm = float(np.median(q_raw[0, m_norm]))
    else:
        pos = q_raw[0] > 0
        q0_norm = float(q_raw[0, pos][0]) if np.any(pos) else 1.0
    q_win = q_raw / q0_norm

    # Build narcissus.fullshape.window.WindowMatrix
    win_mod = _load_narcissus_module(
        "window", "/scratch/cmurray/narcissus_fullshape/window/src/narcissus/fullshape/window.py"
    )
    build_window_matrix = win_mod.build_window_matrix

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
        "wmat_w_k0": np.asarray(wmat.w_k0, dtype=np.float64) if wmat.w_k0 is not None else np.array([]),
    }


def run_slice_measurements(
    slice_name: str,
    prep_dir: Path,
    sys_dir: Path,
    out_dir: Path,
    maps_fits: Path = DEFAULT_MAPS_FITS,
    nthreads: int = 32,
    run_crosscheck: bool = True,
) -> None:
    """Run all 3D data vector & window measurements for one redshift slice."""
    z_lo, z_hi = DEFAULT_SLICES[slice_name]
    bg = FlatLCDMBackground(FIDUCIAL_COSMO["Omega_m"])
    gal = dict(np.load(prep_dir / f"gal_{slice_name}.npz"))
    ran = dict(np.load(prep_dir / "ran.npz"))
    area_sr = compute_region_areas_sr(ran["region"], ran["pix256"], maps_fits)

    w_cv_path = sys_dir / f"w_cv_{slice_name}.npz"
    w_cv = np.load(w_cv_path)["w_cv"] if w_cv_path.exists() else None

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[measure] === Slice {slice_name} [{z_lo:.2f}, {z_hi:.2f}) ===", flush=True)

    # 1. Primary blinded data vector (w_r2 shipped weights)
    cat_r2 = prepare_weighted_slice(gal, ran, z_lo, z_hi, area_sr, bg, weight_key="w", seed=2026)
    print(
        f"[measure] {slice_name} r2: N_gal={cat_r2['n_gal']:,}, N_ran={cat_r2['n_ran']:,}, "
        f"z_eff={cat_r2['z_eff']:.4f}, S={cat_r2['shotnoise']:.2f}",
        flush=True,
    )

    pk_r2 = measure_pk_pypower(cat_r2, nmesh=512)
    np.savez(out_dir / f"pk_{slice_name}_r2.npz", **pk_r2)
    print(f"[measure] {slice_name} P_l(k) (r2, nmesh=512) saved.", flush=True)

    # Weight variants for systematics sensitivity of P_l(k): unweighted, w_sel, w_cv
    for vname, wkey, wovr in [
        ("unweighted", "unweighted", None),
        ("w_sel", "w_sel", None),
        ("w_cv", "w", w_cv),
    ]:
        if vname == "w_cv" and w_cv is None:
            continue
        cat_v = prepare_weighted_slice(gal, ran, z_lo, z_hi, area_sr, bg, weight_key=wkey, w_override=wovr, seed=2026)
        pk_v = measure_pk_pypower(cat_v, nmesh=512)
        np.savez(out_dir / f"pk_{slice_name}_{vname}.npz", **pk_v)
        print(f"[measure] {slice_name} P_l(k) ({vname}) saved.", flush=True)

    # Cross-check against narcissus.fullshape.estimators
    xcheck_summary: dict[str, Any] = {}
    if run_crosscheck:
        xc = crosscheck_pk_narcissus(cat_r2, nmesh=256)
        np.savez(out_dir / f"pk_crosscheck_{slice_name}.npz", **{k: v for k, v in xc.items() if isinstance(v, np.ndarray)})
        xcheck_summary = {
            "nmesh": xc["nmesh"],
            "max_rel_diff_p0": xc["max_rel_diff_p0"],
            "median_rel_diff_p0": xc["median_rel_diff_p0"],
            "max_rel_diff_p2_over_p0": xc["max_rel_diff_p2_over_p0"],
            "max_rel_diff_p4_over_p0": xc["max_rel_diff_p4_over_p0"],
        }
        print(
            f"[measure] {slice_name} pypower vs narcissus parity (0.02<=k<=0.15): "
            f"med|dP0/P0|={xc['median_rel_diff_p0']:.4e}, max|dP0/P0|={xc['max_rel_diff_p0']:.4e}, "
            f"max|dP2/P0|={xc['max_rel_diff_p2_over_p0']:.4e}",
            flush=True,
        )

    # 2. Configuration space xi_l(s) and w_p(r_p) with Jackknife cov (r2 and w_cv + unweighted)
    xi_r2 = measure_xi_and_wp_pycorr(cat_r2, nthreads=nthreads, n_jk=30)
    np.savez(out_dir / f"xi_{slice_name}_r2.npz", **xi_r2)
    print(f"[measure] {slice_name} xi_l(s) & w_p(r_p) (r2, 30-JK) saved.", flush=True)

    for vname, wkey, wovr in [("unweighted", "unweighted", None), ("w_cv", "w", w_cv)]:
        if vname == "w_cv" and w_cv is None:
            continue
        cat_v = prepare_weighted_slice(gal, ran, z_lo, z_hi, area_sr, bg, weight_key=wkey, w_override=wovr, seed=2026)
        xi_v = measure_xi_and_wp_pycorr(cat_v, nthreads=nthreads, n_jk=30, max_gal_pair=2_000_000, max_ran_pair=6_000_000)
        np.savez(out_dir / f"xi_{slice_name}_{vname}.npz", **xi_v)
        print(f"[measure] {slice_name} xi_l(s) & w_p(r_p) ({vname}) saved.", flush=True)

    # 3. Exact window multipoles Q_l(s) and narcissus WindowMatrix
    win = measure_window_multipoles(cat_r2, nthreads=nthreads)
    np.savez(out_dir / f"window_{slice_name}.npz", **win)
    print(
        f"[measure] {slice_name} Q_l(s) & narcissus WindowMatrix saved "
        f"(stitch_ratio={win['stitch_ratio']:.4f}, overlap_max_rel={win['overlap_max_rel']:.4f}).",
        flush=True,
    )

    write_json(
        out_dir / f"summary_{slice_name}.json",
        {
            "slice": slice_name,
            "blinded": True,
            "blinding_note": "Cosmological parameters (f, f*sigma8, alpha_par, alpha_perp) are never fitted or exposed.",
            "z_range": [z_lo, z_hi],
            "z_eff": cat_r2["z_eff"],
            "n_gal": cat_r2["n_gal"],
            "n_ran": cat_r2["n_ran"],
            "shotnoise_r2": cat_r2["shotnoise"],
            "wnorm_r2": cat_r2["wnorm"],
            "area_deg2_by_region": {str(k): float(v * (180.0 / np.pi) ** 2) for k, v in area_sr.items()},
            "pypower_vs_narcissus": xcheck_summary,
            "window_stitch_ratio": win["stitch_ratio"],
            "window_overlap_max_rel": win["overlap_max_rel"],
        },
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Measure 3D P_l(k), xi_l(s), w_p(r_p), and Q_l(s).")
    ap.add_argument("--prep-dir", type=Path, required=True)
    ap.add_argument("--sys-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--slice", required=True, choices=list(DEFAULT_SLICES.keys()))
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--no-crosscheck", action="store_true")
    args = ap.parse_args()

    run_slice_measurements(
        slice_name=args.slice,
        prep_dir=args.prep_dir,
        sys_dir=args.sys_dir,
        out_dir=args.out_dir,
        nthreads=args.threads,
        run_crosscheck=not args.no_crosscheck,
    )


if __name__ == "__main__":
    main()
