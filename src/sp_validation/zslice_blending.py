"""Redshift-sliced blending calibration: joint m and n(z) response (MacCrann et al. 2022).

Measures the integrated effective lensing redshift distribution

    N_{gamma, i}^alpha = int_{z_1^alpha}^{z_2^alpha} dz n_{gamma, i}(z)
                       = Delta g_obs(i, alpha) / Delta g_true(alpha)

per tomographic bin ``i`` and true-redshift slice ``alpha``, alongside the
constant-shear effective response ``R_bar_i = 1 + m_i``, with a joint
delete-one-tile jackknife covariance over ``[R_bar_i, N_{gamma, i}^0, ...]``.
Built directly on :mod:`sp_validation.response` (:class:`Sums`, :func:`estimate`,
:class:`Table`).

Bin assignment supports both Route 1 (true redshift bins) and Route 2
(noisy multi-band truth photometry mapped through the trained UNIONS v2 SOM
onto DR6 BPZ photo-z and bin edges). The smooth perturbation model
``n_gamma(z) = (1 + F(z)) n_gamma^mcal(z) + G(z)`` (MacCrann et al. 2022,
Eqs. 19-25) is fitted to ``[R_bar_i, N_{gamma, i}^alpha]`` via ``emcee`` to
yield per-bin ``(m_i, Delta z_bar_i)`` posteriors and corrected ``n_gamma(z)``
draws.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from . import response
from .nz import calibration as nz_cal


# --- N_gamma^alpha and R_bar measurement ------------------------------------


def _calibrated_mean_shear(sums, table, component, response_key="total"):
    """Calibrated mean shear ``(R^-1 c_e)[component]`` of one simulation."""
    est = response.estimate(sums, table)
    return float(np.linalg.solve(est[response_key], est["c_e"])[component])


def ngamma_estimate(const_pairs, slice_pairs, g_in, table, response_key="total"):
    """Measure ``R_bar = 1 + m``, ``N_gamma^alpha``, and closure residual.

    Parameters
    ----------
    const_pairs : dict[int, tuple[Sums, Sums]]
        Maps shear component ``j`` (0 for g1, 1 for g2) to ``(sums_plus, sums_minus)``
        from constant-shear simulations with shear ``+-g_in`` (``Delta g = 2 g_in``).
    slice_pairs : dict[int, list[tuple[Sums, Sums]]]
        Maps shear component ``j`` to a list of ``K`` pairs ``(sums_hi, sums_lo)``
        for redshift slices ``alpha = 0 .. K-1``, each with differential shear
        ``Delta g = 2 g_in`` inside slice ``alpha`` and zero outside. In DES Y3
        ``minus``-background mode, ``sums_lo`` is the constant ``-g_in`` simulation;
        in paired ``zero``-background mode, ``(sums_hi, sums_lo)`` are the ``+-g_in``
        simulations for slice ``alpha``.
    g_in : float
        Half of the differential shear step (``Delta g = 2 g_in``).
    table : response.Table or callable
        Weight table passed to :func:`sp_validation.response.estimate`.
    response_key : str
        Response matrix key in :func:`response.estimate` (default ``"total"``).
    """
    components = sorted(const_pairs)
    if sorted(slice_pairs) != components:
        raise ValueError("const_pairs and slice_pairs must have the same shear components")
    n_slices = len(slice_pairs[components[0]])
    if any(len(slice_pairs[j]) != n_slices for j in components):
        raise ValueError("Every component must have the same number of redshift slices")

    dg = 2.0 * float(g_in)
    r_bar_comp = np.empty(len(components), dtype=float)
    n_gamma_comp = np.empty((len(components), n_slices), dtype=float)

    for idx_c, j in enumerate(components):
        s_plus, s_minus = const_pairs[j]
        g_plus = _calibrated_mean_shear(s_plus, table, j, response_key)
        g_minus = _calibrated_mean_shear(s_minus, table, j, response_key)
        r_bar_comp[idx_c] = (g_plus - g_minus) / dg

        # Cache calibrated mean shear by Sums object identity so shared
        # reference branches (e.g. sums_minus in DES Y3 mode) are estimated once.
        cache = {id(s_plus): g_plus, id(s_minus): g_minus}
        for a, (s_hi, s_lo) in enumerate(slice_pairs[j]):
            if id(s_hi) not in cache:
                cache[id(s_hi)] = _calibrated_mean_shear(s_hi, table, j, response_key)
            if id(s_lo) not in cache:
                cache[id(s_lo)] = _calibrated_mean_shear(s_lo, table, j, response_key)
            n_gamma_comp[idx_c, a] = (cache[id(s_hi)] - cache[id(s_lo)]) / dg

    r_bar = float(r_bar_comp.mean())
    n_gamma = n_gamma_comp.mean(axis=0)
    closure_comp = n_gamma_comp.sum(axis=1) - r_bar_comp
    closure = float(n_gamma.sum() - r_bar)
    vector = np.concatenate(([r_bar], n_gamma))
    return dict(
        components=components,
        R_bar=r_bar,
        R_bar_comp=r_bar_comp,
        m=r_bar - 1.0,
        m_comp=r_bar_comp - 1.0,
        N_gamma=n_gamma,
        N_gamma_comp=n_gamma_comp,
        closure_residual=closure,
        closure_residual_comp=closure_comp,
        vector=vector,
    )


def ngamma_jackknife(const_pairs, slice_pairs, g_in, table, response_key="total"):
    """Joint delete-one-tile jackknife for ``[R_bar, N_gamma^0, ..., N_gamma^{K-1}]``.

    Deletes each tile simultaneously from every constant and slice :class:`Sums`
    object, recomputing ``R_bar``, ``N_gamma^alpha`` and the closure residual on
    each deletion.
    """
    components = sorted(const_pairs)
    unique_sims = {}
    for j in components:
        for s in const_pairs[j]:
            unique_sims.setdefault(id(s), s)
        for pair in slice_pairs[j]:
            for s in pair:
                unique_sims.setdefault(id(s), s)

    sim_ids = list(unique_sims)
    sims = [unique_sims[k] for k in sim_ids]
    labels = sims[0].labels
    if labels is None or len(labels) < 2:
        raise ValueError("A jackknife needs at least two tile groups")
    if not all(np.array_equal(s.labels, labels) for s in sims):
        raise ValueError("All constant and slice simulations must share tile labels")

    full = ngamma_estimate(const_pairs, slice_pairs, g_in, table, response_key)
    vectors = []
    closures = []
    closures_comp = []
    r_bar_comps = []
    n_gamma_comps = []

    for retained in zip(*(s.deletions() for s in sims), strict=True):
        by_id = dict(zip(sim_ids, retained, strict=True))
        del_const = {j: (by_id[id(p)], by_id[id(m)]) for j, (p, m) in const_pairs.items()}
        del_slice = {
            j: [(by_id[id(hi)], by_id[id(lo)]) for hi, lo in pairs]
            for j, pairs in slice_pairs.items()
        }
        est = ngamma_estimate(del_const, del_slice, g_in, table, response_key)
        vectors.append(est["vector"])
        closures.append(est["closure_residual"])
        closures_comp.append(est["closure_residual_comp"])
        r_bar_comps.append(est["R_bar_comp"])
        n_gamma_comps.append(est["N_gamma_comp"])

    vectors = np.asarray(vectors)
    cov = response._covariance(vectors)
    err = np.sqrt(np.diag(cov))

    closures = np.asarray(closures)[:, None]
    closure_err = float(np.sqrt(response._covariance(closures)[0, 0]))
    closures_comp = np.asarray(closures_comp)
    closure_comp_err = np.sqrt(np.diag(response._covariance(closures_comp)))
    r_bar_comps = np.asarray(r_bar_comps)
    r_bar_comp_err = np.sqrt(np.diag(response._covariance(r_bar_comps)))
    n_gamma_comps = np.asarray(n_gamma_comps)
    n_gamma_comp_err = np.empty_like(full["N_gamma_comp"])
    for c_idx in range(len(components)):
        n_gamma_comp_err[c_idx] = np.sqrt(
            np.diag(response._covariance(n_gamma_comps[:, c_idx, :]))
        )

    return dict(
        labels=labels,
        estimate=full,
        cov=cov,
        R_bar_err=float(err[0]),
        N_gamma_err=err[1:],
        R_bar_comp_err=r_bar_comp_err,
        N_gamma_comp_err=n_gamma_comp_err,
        closure_err=closure_err,
        closure_comp_err=closure_comp_err,
        deleted_vectors=vectors,
    )


# --- Metacalibration prediction N_gamma^{alpha, mcal} -----------------------


def ngamma_mcal_prediction(z_true, weights, r_g, z_slices, z_grid=None):
    """Response-weighted ``N_gamma^{alpha, mcal}`` (MacCrann et al. 2022, Eq. 17).

    Parameters
    ----------
    z_true : (N,) array
        Assigned true redshift of each selected detection in the bin.
    weights : (N,) array
        Lensing weight ``w_j`` of each detection.
    r_g : (N,) or (2, 2, N) array
        Per-object metacalibration shear response. If ``(2, 2, N)``, uses the
        trace average ``(R_11 + R_22) / 2``.
    z_slices : sequence of (z_lo, z_hi)
        Redshift slices ``[z_lo, z_hi)``.
    z_grid : (M,) array, optional
        Uniform redshift grid on which to return the normalized histogram
        ``n_gamma^{mcal}(z)`` (integral = 1).
    """
    z_true = np.asarray(z_true, float)
    w = np.asarray(weights, float)
    r = np.asarray(r_g, float)
    if r.ndim == 3:
        r = 0.5 * (r[0, 0] + r[1, 1])
    wr = w * r
    valid = np.isfinite(z_true) & np.isfinite(wr)
    z_true, wr = z_true[valid], wr[valid]
    total = wr.sum()
    if total <= 0:
        raise ValueError("Non-positive total response weight in ngamma_mcal_prediction")

    n_gamma_mcal = np.array(
        [wr[(z_true >= lo) & (z_true < hi)].sum() / total for lo, hi in z_slices],
        dtype=float,
    )
    out = dict(N_gamma_mcal=n_gamma_mcal, total_weight=float(total))
    if z_grid is not None:
        z_grid = np.asarray(z_grid, float)
        dz = float(z_grid[1] - z_grid[0])
        edges = np.concatenate(([z_grid[0] - 0.5 * dz], z_grid + 0.5 * dz))
        edges[0] = max(0.0, edges[0])
        hist, _ = np.histogram(z_true, bins=edges, weights=wr)
        norm = np.trapezoid(hist, z_grid)
        out["nz_mcal"] = hist / norm if norm > 0 else np.zeros_like(z_grid)
    return out


# --- Truth matching and bin assignment (Routes 1 & 2) -----------------------


def _unit_xyz(ra_deg, dec_deg):
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    cos_dec = np.cos(dec)
    return np.column_stack((cos_dec * np.cos(ra), cos_dec * np.sin(ra), np.sin(dec)))


def match_truth(
    det_ra,
    det_dec,
    truth_ra,
    truth_dec,
    truth_z,
    truth_flux,
    max_radius_arcsec=1.0,
):
    """Match detections to truth galaxies within ``max_radius_arcsec``.

    For blends where multiple truth galaxies lie within ``max_radius_arcsec``
    of a detection, records the nearest match, the brightest match, the
    multiplicity ``n_within``, the flux-weighted mean true redshift, and the
    primary (brightest) flux fraction.
    """
    det_xyz = _unit_xyz(det_ra, det_dec)
    truth_xyz = _unit_xyz(truth_ra, truth_dec)
    truth_z = np.asarray(truth_z, float)
    truth_flux = np.asarray(truth_flux, float)
    n_det = len(det_xyz)

    chord = 2.0 * np.sin(0.5 * np.radians(max_radius_arcsec / 3600.0))
    tree = cKDTree(truth_xyz)
    dist, nearest = tree.query(det_xyz)
    matched = dist <= chord

    # Query all neighbours within radius for detections that matched at least one truth.
    neighbors = tree.query_ball_point(det_xyz, r=chord)

    brightest = np.full(n_det, -1, dtype=np.int64)
    n_within = np.zeros(n_det, dtype=np.int32)
    z_nearest = np.full(n_det, np.nan, dtype=float)
    z_brightest = np.full(n_det, np.nan, dtype=float)
    z_flux_weighted = np.full(n_det, np.nan, dtype=float)
    flux_frac_primary = np.full(n_det, np.nan, dtype=float)

    for i, nbrs in enumerate(neighbors):
        k = len(nbrs)
        n_within[i] = k
        if k == 0:
            continue
        z_nearest[i] = truth_z[nearest[i]]
        if k == 1:
            idx = nbrs[0]
            brightest[i] = idx
            z_brightest[i] = truth_z[idx]
            z_flux_weighted[i] = truth_z[idx]
            flux_frac_primary[i] = 1.0
        else:
            idx_arr = np.asarray(nbrs, dtype=np.int64)
            fl = np.maximum(truth_flux[idx_arr], 0.0)
            f_tot = fl.sum()
            best = int(np.argmax(fl))
            brightest[i] = idx_arr[best]
            z_brightest[i] = truth_z[idx_arr[best]]
            if f_tot > 0:
                z_flux_weighted[i] = float((fl @ truth_z[idx_arr]) / f_tot)
                flux_frac_primary[i] = float(fl[best] / f_tot)
            else:
                z_flux_weighted[i] = z_nearest[i]
                flux_frac_primary[i] = 1.0 / k

    return dict(
        matched=matched,
        nearest_idx=np.where(matched, nearest, -1),
        brightest_idx=brightest,
        n_within=n_within,
        z_nearest=z_nearest,
        z_brightest=z_brightest,
        z_flux_weighted=z_flux_weighted,
        flux_frac_primary=flux_frac_primary,
        neighbors=neighbors,
    )


def assign_bins_true_z(z_true, bin_edges):
    """Route 1: assign tomographic bin IDs ``1..n_bin`` on true redshift.

    Objects outside ``[bin_edges[0], bin_edges[-1])`` or with non-finite ``z_true``
    get bin ID ``0``.
    """
    z = np.asarray(z_true, float)
    edges = np.asarray(bin_edges, float)
    n_bin = len(edges) - 1
    idx = np.searchsorted(edges, z, side="right")  # 1..n_bin inside [edges[0], edges[-1])
    valid = np.isfinite(z) & (z >= edges[0]) & (z < edges[-1])
    return np.where(valid, np.clip(idx, 1, n_bin), 0).astype(np.int32)


def blended_truth_magnitudes(neighbors, truth_mags, zp=30.0):
    """Sum multi-band fluxes of all truth galaxies within the match radius.

    Parameters
    ----------
    neighbors : list[list[int]]
        Output ``neighbors`` from :func:`match_truth`.
    truth_mags : (N_truth, N_band) array
        True magnitudes of each truth galaxy.
    """
    truth_mags = np.asarray(truth_mags, float)
    n_band = truth_mags.shape[1]
    truth_flux = np.where(
        np.isfinite(truth_mags) & (truth_mags > 0) & (truth_mags < 50),
        10.0 ** (-0.4 * (truth_mags - zp)),
        0.0,
    )
    out = np.full((len(neighbors), n_band), np.nan, dtype=float)
    for i, nbrs in enumerate(neighbors):
        if not nbrs:
            continue
        if len(nbrs) == 1:
            out[i] = truth_mags[nbrs[0]]
        else:
            f_sum = truth_flux[nbrs].sum(axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                out[i] = np.where(f_sum > 0, zp - 2.5 * np.log10(f_sum), np.nan)
    return out


# Default UNIONS DR6 5-sigma point-source/aperture depths (u, g, r, i, z).
UNIONS_DEPTHS_5SIGMA = np.array([23.6, 24.5, 24.2, 23.3, 23.4], dtype=float)


def perturb_magnitudes(mag_true, depths_5sigma=UNIONS_DEPTHS_5SIGMA, rng=None, zp=30.0):
    """Add Gaussian flux noise at ``depths_5sigma`` to true magnitudes.

    Non-detections (noisy flux <= 0) become ``np.nan``.
    """
    mag_true = np.asarray(mag_true, float)
    depths = np.asarray(depths_5sigma, float)
    if rng is None:
        rng = np.random.default_rng(0)
    sigma_flux = 10.0 ** (-0.4 * (depths - zp)) / 5.0
    flux_true = np.where(
        np.isfinite(mag_true) & (mag_true > 0) & (mag_true < 50),
        10.0 ** (-0.4 * (mag_true - zp)),
        np.nan,
    )
    flux_noisy = flux_true + rng.normal(0.0, sigma_flux, size=flux_true.shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(flux_noisy > 0, zp - 2.5 * np.log10(flux_noisy), np.nan)


def assign_bins_som_photoz(
    mag_noisy,
    som_model,
    source_photoz_cell,
    bin_edges,
    gold=None,
    workers=1,
):
    """Route 2: assign tomographic bins via UNIONS v2 SOM + DR6 BPZ cell map.

    Maps detected 5-band noisy magnitudes ``(u, g, r, i, z)`` onto the trained
    UNIONS v2 SOM (``nz_som_model.npz``), reads each cell's mean DR6 BPZ photo-z
    (``source_photoz_cell``), bins by ``bin_edges``, and optionally applies the
    v2 gold mask ``gold[bin_idx, group_map[cell]]``.
    """
    mag_noisy = np.asarray(mag_noisy, float)
    n_obj = len(mag_noisy)
    complete = nz_cal.detected(mag_noisy).all(axis=1)

    cell = np.full(n_obj, -1, dtype=np.int64)
    z_phot = np.full(n_obj, np.nan, dtype=float)
    tom_bin = np.zeros(n_obj, dtype=np.int32)

    if complete.any():
        _, c_idx = nz_cal.assign(mag_noisy[complete], som_model, workers=workers)
        cell[complete] = c_idx
        zp_vals = np.asarray(source_photoz_cell, float)[c_idx]
        z_phot[complete] = zp_vals
        bins = assign_bins_true_z(zp_vals, bin_edges)
        if gold is not None:
            group_map = np.asarray(som_model["group_map"], dtype=np.int64)
            groups = group_map[c_idx]
            keep = np.zeros(len(bins), dtype=bool)
            for b in range(1, len(bin_edges)):
                in_b = bins == b
                keep[in_b] = gold[b - 1, groups[in_b]]
            bins = np.where(keep, bins, 0)
        tom_bin[complete] = bins

    return dict(tom_bin=tom_bin, z_phot=z_phot, cell=cell, complete=complete)


# --- Smooth MacCrann et al. (2022) n_gamma(z) model fitter ------------------


def _fit_smooth_phi(z, nz):
    """Fit ``phi(z; a, b, c) ~ z^a exp(-(z/b)^c)`` (MacCrann+22 Eq. 22)."""
    z = np.asarray(z, float)
    nz = np.maximum(np.asarray(nz, float), 0.0)
    norm = np.trapezoid(nz, z)
    if norm <= 0:
        raise ValueError("nz_mcal has non-positive integral")
    y = nz / norm
    z_mean = float(np.trapezoid(z * y, z))
    pos = z > 0

    def model(params):
        a, log_b, log_c = params
        b, c = np.exp(log_b), np.exp(log_c)
        f = np.zeros_like(z)
        zp = z[pos]
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            log_f = a * np.log(zp) - (zp / b) ** c
            log_f -= np.nanmax(log_f)
            f[pos] = np.exp(log_f)
        area = np.trapezoid(f, z)
        return f / area if area > 0 else f

    def loss(params):
        a, log_b, log_c = params
        if not (-0.5 < a < 20.0 and -4.0 < log_b < 2.0 and -1.5 < log_c < 2.5):
            return 1e30
        diff = model(params) - y
        return float(np.dot(diff, diff))

    x0 = [2.0, np.log(max(z_mean, 0.15)), np.log(1.5)]
    res = minimize(loss, x0, method="Nelder-Mead", options={"maxiter": 4000})
    a, log_b, log_c = res.x
    return float(a), float(np.exp(log_b)), float(np.exp(log_c))


def _dlog_phi_dz(z, a, b, c):
    """Analytic ``(1 / phi) d(phi)/dz = a / z - (c / b) (z / b)^{c - 1}``."""
    z = np.asarray(z, float)
    out = np.zeros_like(z)
    pos = z > 1e-4
    zp = z[pos]
    with np.errstate(over="ignore", invalid="ignore"):
        val = a / zp - (c / b) * (zp / b) ** (c - 1.0)
    out[pos] = np.clip(val, -50.0, 50.0)
    return out


def _integrate_slices(z, f, z_slices):
    """Integrate ``f(z)`` over each slice ``[z_lo, z_hi)`` using piecewise-linear quadrature."""
    out = np.empty(len(z_slices), dtype=float)
    for idx, (lo, hi) in enumerate(z_slices):
        hi_eff = min(float(hi), float(z[-1]))
        lo_eff = max(float(lo), float(z[0]))
        if hi_eff <= lo_eff:
            out[idx] = 0.0
            continue
        inner = z[(z > lo_eff) & (z < hi_eff)]
        zg = np.concatenate(([lo_eff], inner, [hi_eff]))
        fg = np.interp(zg, z, f)
        out[idx] = float(np.trapezoid(fg, zg))
    return out


def fit_ngamma_model(
    z_grid,
    nz_mcal,
    z_slices,
    r_bar_obs,
    n_gamma_obs,
    cov,
    *,
    g_template=None,
    n_walkers=16,
    n_steps=3000,
    burn_in=1000,
    thin=5,
    seed=42,
):
    """Fit MacCrann et al. (2022) ``n_gamma(z) = (1 + a_0 + a_1 dlog(phi)/dz) n_mcal + g_0 G(z)``.

    Parameters
    ----------
    z_grid : (M,) array
        Redshift grid of ``nz_mcal``.
    nz_mcal : (M,) array
        Metacalibration response-weighted redshift distribution (normalized to 1).
    z_slices : sequence of (z_lo, z_hi)
        Redshift slices matching ``n_gamma_obs``.
    r_bar_obs : float
        Measured constant-shear ``R_bar = 1 + m`` for this tomographic bin.
    n_gamma_obs : (K,) array
        Measured ``N_gamma^alpha`` for each slice.
    cov : (K+1, K+1) array
        Joint covariance of ``[r_bar_obs, n_gamma_obs[0], ...]``.
    g_template : (M,) array, optional
        Normalized additive blending template ``G(z)`` (integral = 1). If given,
        fits 3 parameters ``(a_0, a_1, g_0)``; otherwise fits 2 parameters ``(a_0, a_1)``.
    """
    import emcee

    z = np.asarray(z_grid, float)
    nz_mcal = np.asarray(nz_mcal, float)
    norm_mcal = float(np.trapezoid(nz_mcal, z))
    nz_mcal = nz_mcal / norm_mcal
    zbar_mcal = float(np.trapezoid(z * nz_mcal, z))

    phi_params = _fit_smooth_phi(z, nz_mcal)
    t1 = _dlog_phi_dz(z, *phi_params)

    # Linear basis curves: n_model(z) = nz_mcal + a0 * b0 + a1 * b1 [+ g0 * G]
    b0 = nz_mcal
    b1 = t1 * nz_mcal
    basis = [b0, b1]
    if g_template is not None:
        g_tpl = np.asarray(g_template, float)
        g_tpl = g_tpl / float(np.trapezoid(g_tpl, z))
        basis.append(g_tpl)
    basis = np.asarray(basis)  # (n_par, M)
    n_par = len(basis)

    # Precompute linear design matrix M_design mapping params -> [R_bar, N_gamma^alpha]
    base_vec = np.concatenate(([1.0], _integrate_slices(z, nz_mcal, z_slices)))
    design = np.empty((len(z_slices) + 1, n_par), dtype=float)
    for k in range(n_par):
        design[0, k] = float(np.trapezoid(basis[k], z))
        design[1:, k] = _integrate_slices(z, basis[k], z_slices)

    obs = np.concatenate(([float(r_bar_obs)], np.asarray(n_gamma_obs, float)))
    cov = np.asarray(cov, float)
    # Regularize only if numerically singular (e.g. an empty slice).
    inv_cov = np.linalg.pinv(cov, rcond=1e-10)

    # Exact linear-Gaussian GLS solution for initialization and verification
    residual_0 = obs - base_vec
    fisher = design.T @ inv_cov @ design
    theta_map = np.linalg.solve(fisher + 1e-12 * np.eye(n_par), design.T @ inv_cov @ residual_0)
    pred_map = base_vec + design @ theta_map
    chi2_map = float((obs - pred_map) @ inv_cov @ (obs - pred_map))
    dof = max(len(obs) - n_par, 1)

    def log_prob(theta):
        if np.any(np.abs(theta) > 2.0):
            return -np.inf
        diff = obs - (base_vec + design @ theta)
        return -0.5 * float(diff @ inv_cov @ diff)

    rng = np.random.default_rng(seed)
    p0 = theta_map + rng.normal(0.0, 1e-3, size=(n_walkers, n_par))
    sampler = emcee.EnsembleSampler(n_walkers, n_par, log_prob)
    sampler.run_mcmc(p0, n_steps, progress=False)
    chain = sampler.get_chain(discard=burn_in, thin=thin, flat=True)

    # Evaluate m and Delta z_bar on every posterior sample (MacCrann+22 Eqs. 24-25)
    nz_samples = nz_mcal[None, :] + chain @ basis
    norms = np.trapezoid(nz_samples, z, axis=1)
    m_samples = norms - 1.0
    dz_samples = np.trapezoid(nz_samples * z[None, :], z, axis=1) / norms - zbar_mcal

    m_mean, m_std = float(m_samples.mean()), float(m_samples.std())
    dz_mean, dz_std = float(dz_samples.mean()), float(dz_samples.std())
    mdz_cov = np.cov(np.vstack((m_samples, dz_samples)))

    return dict(
        phi_params=phi_params,
        theta_map=theta_map,
        pred_map=pred_map,
        chi2_map=chi2_map,
        dof=dof,
        chain=chain,
        m_samples=m_samples,
        dz_samples=dz_samples,
        nz_samples=nz_samples,
        m_mean=m_mean,
        m_std=m_std,
        dz_mean=dz_mean,
        dz_std=dz_std,
        mdz_cov=mdz_cov,
        zbar_mcal=zbar_mcal,
    )


# --- Projection onto William's n(z) modes (#474) ----------------------------


def project_shift_onto_modes(modes, nz_fiducial, nz_shifted):
    """Project a blending-induced n(z) change onto :class:`sp_validation.nz.modes.NzModes`.

    Tests how well the existing likelihood-aware n(z) modes (#474) span the
    blending-induced shape change ``delta_nz = nz_shifted - nz_fiducial``.
    """
    z = modes.z
    nz_fid = np.asarray(nz_fiducial, float)
    nz_sh = np.asarray(nz_shifted, float)
    # Normalize each bin before comparing n(z) shape (normalization enters m_i)
    nz_fid = nz_fid / np.trapezoid(nz_fid, z, axis=-1)[..., None]
    nz_sh = nz_sh / np.trapezoid(nz_sh, z, axis=-1)[..., None]

    delta_true = nz_sh - nz_fid
    u = np.tensordot(delta_true, modes.encoder, axes=([-2, -1], [1, 2]))
    delta_rec = np.tensordot(u, modes.decoder, axes=1)
    residual = delta_true - delta_rec

    zbar_true = np.trapezoid(nz_sh * z, z, axis=-1) - np.trapezoid(nz_fid * z, z, axis=-1)
    nz_rec = nz_fid + delta_rec
    zbar_rec = (
        np.trapezoid(nz_rec * z, z, axis=-1) / np.trapezoid(nz_rec, z, axis=-1)
        - np.trapezoid(nz_fid * z, z, axis=-1)
    )
    rel_l2 = np.linalg.norm(residual, axis=-1) / np.maximum(np.linalg.norm(delta_true, axis=-1), 1e-12)
    return dict(
        u=u,
        delta_true=delta_true,
        delta_reconstructed=delta_rec,
        residual=residual,
        dz_true=zbar_true,
        dz_reconstructed=zbar_rec,
        dz_residual=zbar_true - zbar_rec,
        rel_l2_residual=rel_l2,
    )
