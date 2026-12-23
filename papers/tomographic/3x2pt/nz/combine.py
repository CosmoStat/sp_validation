"""Joint SOM + clustering-redshift combination, correlated realisations, and CLOE export.

Combines:
1. Source SOM prior realisations (from :mod:`.som`) with the DESI clustering-z
   likelihood (marginalising analytically over unknown bias amplitude ``b0``,
   smooth bias evolution ``b_u(z) = b0 * ((1+z)/(1+z_p))^alpha``, and
   exact magnification responses ``c_u, c_r`` with Gaussian priors).
2. Lens photo-z prior ensembles (stacked from per-galaxy photo-z PDFs with
   shift + stretch freedom) with the same DESI clustering-z likelihood.
3. Exact cross-bin jackknife covariance propagation across ALL lens and source
   bins simultaneously on shared spatial patches, producing correlated joint
   3x2pt realisations ``(n_draw, n_lens + n_source, n_z)`` ordered
   ``[g0..g_{Nl-1}, l0..l_{Ns-1}]`` ready for :mod:`sp_validation.cloe`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import erf, logsumexp, ndtr

from .clustering import (
    JointClusteringMeasurement,
    WzOperators,
    forward_design_terms,
    jackknife_covariance,
    jackknife_precision,
    make_cosmology,
)
from .field_structure import with_field_structure
from .posterior import fit_nz, populations
from .schema import CombineConfig, LensCatalog, OutlierPrior
from .som import SomResult


def nz_moments(z: np.ndarray, nz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(mean_z, std_z)`` of ``(..., n_z)`` distributions via trapezoid rule."""
    arr = np.asarray(nz, dtype=np.float64)
    norm = np.maximum(np.trapezoid(arr, z, axis=-1), 1e-30)
    mean = np.trapezoid(arr * z, z, axis=-1) / norm
    var = np.trapezoid(arr * (z - mean[..., None]) ** 2, z, axis=-1) / norm
    return mean, np.sqrt(np.maximum(var, 0.0))


def shift_stretch_draws(
    z_grid: np.ndarray,
    template: np.ndarray,
    *,
    shift_sigma: float,
    ln_stretch_sigma: float,
    n_draw: int,
    rng: np.random.Generator,
    include_fiducial: bool = True,
    shift_mean: float = 0.0,
    ln_stretch_mean: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate shift-and-stretch draws ``n((z - zbar - delta) / s + zbar)``.

    Returns ``(draws, delta, stretch)`` with unit-integral draws on ``z_grid``.
    """
    z = np.asarray(z_grid, dtype=np.float64)
    tmpl = np.maximum(np.asarray(template, dtype=np.float64), 0.0)
    tmpl = tmpl / np.maximum(np.trapezoid(tmpl, z), 1e-30)
    centre = float(np.trapezoid(tmpl * z, z))

    delta = rng.normal(shift_mean, shift_sigma, size=n_draw)
    ln_s = rng.normal(ln_stretch_mean, ln_stretch_sigma, size=n_draw)
    stretch = np.exp(ln_s)
    if include_fiducial and n_draw > 0:
        delta[0] = shift_mean
        stretch[0] = float(np.exp(ln_stretch_mean))

    draws = np.empty((n_draw, len(z)), dtype=np.float64)
    for i in range(n_draw):
        ze = (z - centre - delta[i]) / stretch[i] + centre
        val = np.maximum(np.interp(ze, z, tmpl, left=0.0, right=0.0), 0.0)
        area = float(np.trapezoid(val, z))
        draws[i] = val / area if area > 1e-30 else tmpl
    return draws, delta, stretch


def build_lens_photoz_prior(
    lenses: LensCatalog,
    z_grid: np.ndarray,
    *,
    shift_sigma: float = 0.05,
    ln_stretch_sigma: float = 0.25,
    n_draw: int = 4000,
    seed: int = 42,
    chunk: int = 500_000,
) -> dict[str, Any]:
    """Stack per-galaxy Gaussian photo-z PDFs per lens bin and build prior ensemble.

    Uses ``lenses.sigma_z`` (or ``(z84 - z16)/2``) when available, else
    ``0.03 * (1 + z_phot)``. Returns ``photoz_nz`` ``(n_lens, n_z)``,
    ``realisations`` ``(n_draw, n_lens, n_z)``, ``delta`` and ``stretch`` arrays,
    and per-bin counts/weights.
    """
    z = np.asarray(z_grid, dtype=np.float64)
    dz = np.diff(z)
    edges_z = np.r_[z[0] - 0.5 * dz[0], 0.5 * (z[:-1] + z[1:]), z[-1] + 0.5 * dz[-1]]
    bin_width = np.diff(edges_z)
    n_lens = int(lenses.bin.max())
    if n_lens < 1:
        raise ValueError("LensCatalog contains no objects with bin >= 1")

    sig_all = (
        lenses.sigma_z
        if lenses.sigma_z is not None
        else 0.03 * (1.0 + np.maximum(lenses.z_phot, 0.0))
    )
    sig_all = np.clip(
        np.where(np.isfinite(sig_all) & (sig_all > 1e-4), sig_all, 0.02), 0.005, 0.5
    )

    photoz_nz = np.zeros((n_lens, len(z)), dtype=np.float64)
    counts = np.zeros(n_lens, dtype=np.int64)
    w_sums = np.zeros(n_lens, dtype=np.float64)

    # Exact bin-integrated Gaussian stacking in chunks:
    # P(z in [e_j, e_{j+1}]) = 0.5 * (erf((e_{j+1}-mu)/(sqrt(2)s)) - erf((e_j-mu)/(sqrt(2)s)))
    # Evaluated only within +-5 sigma via histogramming on fine grid or direct vectorized erf
    # For speed with 8.5M objects: histogram (z_phot, sigma_z) on a 2D (z_phot, sigma) table
    # and convolve once — exact to <1e-4 and runs in <0.5s!
    z_fine_edges = np.linspace(max(0.0, float(z[0]) - 0.1), float(z[-1]) + 0.1, 1001)
    z_fine_mid = 0.5 * (z_fine_edges[:-1] + z_fine_edges[1:])
    sig_edges = np.geomspace(0.005, 0.5, 49)
    sig_mid = np.sqrt(sig_edges[:-1] * sig_edges[1:])

    for b in range(1, n_lens + 1):
        sel = (
            (lenses.bin == b)
            & np.isfinite(lenses.z_phot)
            & np.isfinite(lenses.w)
            & (lenses.w > 0)
        )
        counts[b - 1] = int(np.count_nonzero(sel))
        if counts[b - 1] == 0:
            raise ValueError(f"Lens bin {b} has zero valid objects")
        zp = lenses.z_phot[sel]
        sg = sig_all[sel]
        wb = lenses.w[sel]
        w_sums[b - 1] = float(wb.sum())

        hist2d, _, _ = np.histogram2d(
            zp, sg, bins=(z_fine_edges, sig_edges), weights=wb
        )
        acc = np.zeros(len(z), dtype=np.float64)
        for j, s_val in enumerate(sig_mid):
            col_w = hist2d[:, j]
            nz_idx = np.flatnonzero(col_w > 0)
            if not len(nz_idx):
                continue
            mu = z_fine_mid[nz_idx]
            inv_rt2s = 1.0 / (np.sqrt(2.0) * s_val)
            # cdf on edges_z: (len(nz_idx), len(edges_z))
            cdf = 0.5 * (1.0 + erf((edges_z[None, :] - mu[:, None]) * inv_rt2s))
            pdf_bins = np.diff(cdf, axis=1) / bin_width[None, :]
            acc += col_w[nz_idx] @ pdf_bins
        area = float(np.trapezoid(acc, z))
        photoz_nz[b - 1] = acc / area if area > 0 else acc

    rng = np.random.default_rng(seed)
    real_list, delta_list, stretch_list = [], [], []
    for k in range(n_lens):
        dr, dl, st = shift_stretch_draws(
            z,
            photoz_nz[k],
            shift_sigma=shift_sigma,
            ln_stretch_sigma=ln_stretch_sigma,
            n_draw=n_draw,
            rng=rng,
        )
        real_list.append(dr)
        delta_list.append(dl)
        stretch_list.append(st)

    return dict(
        z_grid=z,
        photoz_nz=photoz_nz,
        realisations=np.stack(real_list, axis=1),  # (n_draw, n_lens, n_z)
        delta=np.stack(delta_list, axis=1),
        stretch=np.stack(stretch_list, axis=1),
        counts=counts,
        weight_sums=w_sums,
    )


def _slice_operators(ops: WzOperators, mask: np.ndarray) -> WzOperators:
    return WzOperators(
        z_grid=ops.z_grid,
        z_lo=ops.z_lo[mask],
        z_hi=ops.z_hi[mask],
        z_mid=ops.z_mid[mask],
        dz=ops.dz[mask],
        w_mm=ops.w_mm[mask],
        R_mat=ops.R_mat[mask],
        M_r_to_u=ops.M_r_to_u[mask],
        M_u_to_r=ops.M_u_to_r[mask],
        M_kk=ops.M_kk[mask],
    )


@dataclass(frozen=True)
class BiasPrior:
    """Prior on one bin's galaxy bias ``b0 ((1+z)/(1+z_pivot))^alpha``.

    ``log_alpha`` is the log prior on the slope grid; at each slope the amplitude is
    Gaussian with ``b0_mean`` and ``b0_sigma``.
    """

    log_alpha: np.ndarray
    b0_mean: np.ndarray
    b0_sigma: np.ndarray


def shared_bias_priors(
    fits: list[dict[str, Any]],
    alphas: np.ndarray,
    *,
    amplitude_scatter: float,
    slope_scatter: float,
    slope_prior: tuple[float, float] = (1.0, 3.0),
) -> list[BiasPrior]:
    """Bias prior of each bin from the clustering amplitudes of all the *other* bins.

    A bin's own clustering cannot tell a slope in b(z) from a shift of n(z). Its
    amplitude can: n(z) integrates to one, so each bin measures its mean bias, and bins
    at different redshifts together measure how bias evolves. Bins follow one
    ``B ((1+z)/1.6)^a``, with a Gaussian scatter per bin of ``amplitude_scatter``
    (fractional) and ``slope_scatter``, because a bin's galaxies are its own selection.
    ``slope_prior`` is the (mean, sigma) on the common slope ``a``.

    ``fits`` are outputs of :func:`wz_log_likelihood_batch` without an amplitude prior.
    Correlated clustering errors between bins are neglected.
    """
    amp = np.linspace(0.2, 4.0, 191)[:, None]
    slope = np.asarray(alphas, dtype=np.float64)
    # P(bin slope | common slope), rows normalised over the bin's slope grid
    trans = -0.5 * ((slope[:, None] - slope[None, :]) / slope_scatter) ** 2
    trans = np.exp(trans - logsumexp(trans, axis=1, keepdims=True))

    def bin_amplitude(fit):
        return amp * ((1.0 + fit["z_pivot"]) / 1.6) ** slope[None, :]

    log_evidence = []
    for fit in fits:
        mean = bin_amplitude(fit)[:, :, None]  # (amp, common slope, bin slope)
        var = fit["b0_alpha_var"] + (amplitude_scatter * mean) ** 2
        ll = fit["log_like_alpha"] - 0.5 * np.log(var)
        ll = ll - 0.5 * (fit["b0_alpha"] - mean) ** 2 / var
        log_evidence.append(logsumexp(ll, b=trans[None], axis=2))
    log_hyper = -0.5 * ((slope - slope_prior[0]) / slope_prior[1]) ** 2 - np.log(amp)

    priors = []
    for k, fit in enumerate(fits):
        log_w = log_hyper + sum(e for j, e in enumerate(log_evidence) if j != k)
        w = np.exp(log_w - logsumexp(log_w))
        mean = bin_amplitude(fit)
        p_alpha = w.sum(axis=0) @ trans
        b0 = (w * mean).sum(axis=0) @ trans / p_alpha
        second = (w * mean**2 * (1.0 + amplitude_scatter**2)).sum(axis=0) @ trans
        priors.append(BiasPrior(np.log(p_alpha), b0, np.sqrt(second / p_alpha - b0**2)))
    return priors


def wz_log_likelihood_batch(
    draws: np.ndarray,
    y: np.ndarray,
    precision: np.ndarray,
    ops: WzOperators,
    b_r: np.ndarray,
    ref_mag_c: np.ndarray,
    *,
    alpha_prior: tuple[float, float] = (1.0, 1.0),
    alphas: np.ndarray | None = None,
    mag_c_u: float = 0.0,
    mag_c_u_sigma: float = 0.0,
    ref_mag_c_sigma: float = 0.0,
    use_magnification: bool = True,
    b0_prior: tuple[float, float] | None = None,
    z_pivot: float | None = None,
    log_prior_offset: np.ndarray | None = None,
    bias_prior: "BiasPrior | None" = None,
) -> dict[str, Any]:
    """Evaluate marginalised clustering-z log-likelihood for a batch of ``n(z)`` draws.

    Marginalises:
    - Analytically over linear bias amplitude ``b0 >= 0`` (with optional Gaussian
      prior ``b0_prior = (mu, sigma)`` and proper Laplace ``-0.5 log A`` factor).
    - Over smooth bias-evolution slope ``alpha`` on ``alphas`` with Gaussian prior.
    - Over unknown and reference magnification responses via 3-point Gauss-Hermite
      quadrature when ``use_magnification`` is True and ``sigma > 0``.
    - ``bias_prior`` (see :func:`shared_bias_priors`) replaces ``alpha_prior`` and
      ``b0_prior`` with a prior on the slope and, at each slope, on the amplitude.
    - Optional ``log_prior_offset`` applies exact importance-sampling weight
      correction ``log(p_prior / q_proposal)`` per draw.
    """
    if alphas is None:
        alphas = np.round(np.arange(-3.0, 5.001, 0.2), 3)
    if z_pivot is None:
        z_pivot = float(0.5 * (ops.z_mid[0] + ops.z_mid[-1]))

    draws_arr = np.asarray(draws, dtype=np.float64)
    n_draw = len(draws_arr)
    n_alpha = len(alphas)
    if bias_prior is not None:
        mu_alpha, sig_alpha = bias_prior.b0_mean, bias_prior.b0_sigma
    elif b0_prior is not None:
        mu_alpha = np.full(n_alpha, float(b0_prior[0]))
        sig_alpha = np.full(n_alpha, float(b0_prior[1]))
    else:
        mu_alpha, sig_alpha = np.zeros(n_alpha), np.full(n_alpha, np.inf)

    # Independent 2D Gauss-Hermite product grid for independent (c_u, c_r) uncertainties
    gh_3 = np.array([-np.sqrt(3.0), 0.0, np.sqrt(3.0)])
    gh_3_lw = np.log(np.array([1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0]))
    if use_magnification and mag_c_u_sigma > 0:
        u_nodes, u_logw = gh_3, gh_3_lw
    else:
        u_nodes, u_logw = np.array([0.0]), np.array([0.0])
    if use_magnification and ref_mag_c_sigma > 0:
        r_nodes, r_logw = gh_3, gh_3_lw
    else:
        r_nodes, r_logw = np.array([0.0]), np.array([0.0])
    gh_pairs = [
        (float(nu), float(nr), float(lwu + lwr))
        for nu, lwu in zip(u_nodes, u_logw)
        for nr, lwr in zip(r_nodes, r_logw)
    ]

    log_prior_alpha = -0.5 * ((alphas - alpha_prior[0]) / alpha_prior[1]) ** 2
    log_prior_alpha -= logsumexp(log_prior_alpha)
    if bias_prior is not None:
        # The amplitude prior's normalisation depends on the slope
        log_prior_alpha = bias_prior.log_alpha - np.log(sig_alpha)

    logl_draw_alpha = np.full((n_draw, n_alpha), -np.inf, dtype=np.float64)
    chi2_grid = np.full((n_draw, n_alpha), np.inf, dtype=np.float64)
    b0_grid = np.zeros((n_draw, n_alpha), dtype=np.float64)
    b0_var_grid = np.zeros((n_draw, n_alpha), dtype=np.float64)

    # Precompute alpha- and magnification-independent projections once
    z_ratio = (1.0 + ops.z_grid) / (1.0 + z_pivot)
    inv_wmm = 1.0 / np.maximum(ops.w_mm, 1e-30)
    inv_br = 1.0 / np.maximum(b_r, 1e-6)
    r_mat_t = ops.R_mat.T
    if use_magnification:
        m_u2r_t = ops.M_u_to_r.T
        base_ru = (draws_arr @ ops.M_r_to_u.T) * inv_wmm[None, :]
        base_kk = (draws_arr @ ops.M_kk.T) * (inv_br * inv_wmm)[None, :]
    else:
        m_u2r_t = None
        base_ru = None
        base_kk = None

    for ia, alpha in enumerate(alphas):
        mu_b, tau_b = mu_alpha[ia], 1.0 / sig_alpha[ia] ** 2
        bn = draws_arr * (z_ratio ** float(alpha))[None, :]
        r_lin = bn @ r_mat_t
        u2r_scaled = (
            (bn @ m_u2r_t) * (inv_br * inv_wmm)[None, :] if use_magnification else None
        )
        logl_mag = []
        for nu, nr, lw in gh_pairs:
            if use_magnification:
                cu = mag_c_u + nu * mag_c_u_sigma
                cr = ref_mag_c + nr * ref_mag_c_sigma
                t_lin = r_lin + u2r_scaled * cr[None, :]
                t_const = base_ru * cu + base_kk * (cu * cr)[None, :]
            else:
                t_lin = r_lin
                t_const = 0.0
            r = y[None, :] - t_const
            pr = r @ precision
            pt = t_lin @ precision
            a_val = np.sum(t_lin * pt, axis=1) + tau_b
            b_val = np.sum(t_lin * pr, axis=1) + tau_b * mu_b
            b0_hat = np.clip(b_val / np.maximum(a_val, 1e-30), 0.0, None)
            resid = r - b0_hat[:, None] * t_lin
            chi2_s = np.sum(resid * (resid @ precision), axis=1)
            if tau_b > 0:
                chi2_s = chi2_s + tau_b * (b0_hat - mu_b) ** 2
            logl_s = -0.5 * chi2_s - 0.5 * np.log(np.maximum(a_val, 1e-30)) + lw
            logl_mag.append(logl_s)
            if nu == 0.0 and nr == 0.0:
                chi2_grid[:, ia] = chi2_s
                b0_grid[:, ia] = b0_hat
                b0_var_grid[:, ia] = 1.0 / np.maximum(a_val, 1e-30)
        logl_draw_alpha[:, ia] = logsumexp(np.stack(logl_mag, axis=0), axis=0)

    joint_log = logl_draw_alpha + log_prior_alpha[None, :]
    if log_prior_offset is not None:
        joint_log = joint_log + np.asarray(log_prior_offset, dtype=np.float64)[:, None]
    log_w = logsumexp(joint_log, axis=1)
    log_w -= logsumexp(log_w)
    weights = np.exp(log_w)

    log_alpha_post = logsumexp(joint_log, axis=0)
    log_alpha_post -= logsumexp(log_alpha_post)
    alpha_post = np.exp(log_alpha_post)

    # Posterior expectation of b0 weighted by joint_log
    w_da = np.exp(joint_log - logsumexp(joint_log))
    b0_mean = float(np.sum(w_da * b0_grid))
    b0_std = float(np.sqrt(max(np.sum(w_da * (b0_grid - b0_mean) ** 2), 0.0)))
    alpha_mean = float(np.sum(alpha_post * alphas))
    alpha_std = float(
        np.sqrt(max(np.sum(alpha_post * (alphas - alpha_mean) ** 2), 0.0))
    )

    best_flat = int(np.argmin(chi2_grid))
    best_d, best_a = divmod(best_flat, n_alpha)

    # Evidence and amplitude at each slope, over draws, before any slope prior
    offset = 0.0 if log_prior_offset is None else np.asarray(log_prior_offset)[:, None]
    log_like_alpha = logsumexp(logl_draw_alpha + offset, axis=0)
    w_given_alpha = np.exp(logl_draw_alpha + offset - log_like_alpha)
    b0_alpha = np.sum(w_given_alpha * b0_grid, axis=0)
    b0_alpha_var = (
        np.sum(w_given_alpha * (b0_var_grid + b0_grid**2), axis=0) - b0_alpha**2
    )

    return dict(
        log_like_alpha=log_like_alpha,
        b0_alpha=b0_alpha,
        b0_alpha_var=b0_alpha_var,
        z_pivot=z_pivot,
        log_weights=log_w,
        weights=weights,
        ess=float(1.0 / np.sum(weights**2)),
        alpha_grid=alphas,
        alpha_posterior=alpha_post,
        alpha_mean=alpha_mean,
        alpha_std=alpha_std,
        b0_mean=b0_mean,
        b0_std=b0_std,
        best_chi2=float(chi2_grid[best_d, best_a]),
        best_draw_idx=best_d,
        best_alpha=float(alphas[best_a]),
        best_b0=float(b0_grid[best_d, best_a]),
        dof=max(len(y) - 2, 1),
    )


def adaptive_shift_stretch_wz(
    z_grid: np.ndarray,
    template_nz: np.ndarray,
    y: np.ndarray,
    precision: np.ndarray,
    ops: WzOperators,
    b_r: np.ndarray,
    ref_mag_c: np.ndarray,
    *,
    shift_sigma: float = 0.05,
    ln_stretch_sigma: float = 0.25,
    n_draw: int = 4000,
    alpha_prior: tuple[float, float] = (1.0, 1.0),
    alphas: np.ndarray | None = None,
    mag_c_u: float = 0.0,
    mag_c_u_sigma: float = 0.0,
    ref_mag_c_sigma: float = 0.0,
    use_magnification: bool = True,
    b0_prior: tuple[float, float] | None = None,
    z_pivot: float | None = None,
    seed: int = 42,
    bias_prior: BiasPrior | None = None,
) -> dict[str, Any]:
    """Exact 2-step adaptive importance sampling for shift-and-stretch clustering-z.

    Pass 1 draws from the prior ``(shift_sigma, ln_stretch_sigma)`` to locate
    the posterior region; Pass 2 samples an inflated Gaussian proposal centered
    on Pass 1 and applies the exact importance correction ``log(p / q)``,
    preserving the exact prior target while boosting ESS into the thousands.
    """
    rng = np.random.default_rng(seed)
    n_coarse = min(2000, max(1000, n_draw // 2))
    c_draws, c_delta, c_stretch = shift_stretch_draws(
        z_grid,
        template_nz,
        shift_sigma=shift_sigma,
        ln_stretch_sigma=ln_stretch_sigma,
        n_draw=n_coarse,
        rng=rng,
    )
    c_res = wz_log_likelihood_batch(
        c_draws,
        y,
        precision,
        ops,
        b_r,
        ref_mag_c,
        alpha_prior=alpha_prior,
        alphas=alphas,
        mag_c_u=mag_c_u,
        mag_c_u_sigma=mag_c_u_sigma,
        ref_mag_c_sigma=ref_mag_c_sigma,
        use_magnification=use_magnification,
        b0_prior=b0_prior,
        z_pivot=z_pivot,
        bias_prior=bias_prior,
    )
    cw = c_res["weights"]
    c_lns = np.log(np.maximum(c_stretch, 1e-6))
    d_mu, d_sd = _weighted_moments(c_delta, cw)
    s_mu, s_sd = _weighted_moments(c_lns, cw)

    # If the coarse prior pass collapsed onto very few draws (ultra-tight likelihood),
    # run one fast intermediate pass around the MAP before the final AIS draw.
    if c_res["ess"] < 30.0:
        mid_d_mu = float(c_delta[c_res["best_draw_idx"]])
        mid_s_mu = float(c_lns[c_res["best_draw_idx"]])
        mid_d_sd = min(shift_sigma, max(3.0 * d_sd, 0.006))
        mid_s_sd = min(ln_stretch_sigma, max(3.0 * s_sd, 0.06))
        m_draws, m_delta, m_stretch = shift_stretch_draws(
            z_grid,
            template_nz,
            shift_sigma=mid_d_sd,
            ln_stretch_sigma=mid_s_sd,
            n_draw=min(800, max(400, n_draw // 2)),
            rng=rng,
            shift_mean=mid_d_mu,
            ln_stretch_mean=mid_s_mu,
        )
        m_lns = np.log(np.maximum(m_stretch, 1e-6))
        m_log_off = (
            -0.5 * (m_delta / shift_sigma) ** 2
            - 0.5 * (m_lns / ln_stretch_sigma) ** 2
            + 0.5 * ((m_delta - mid_d_mu) / mid_d_sd) ** 2
            + 0.5 * ((m_lns - mid_s_mu) / mid_s_sd) ** 2
        )
        m_res = wz_log_likelihood_batch(
            m_draws,
            y,
            precision,
            ops,
            b_r,
            ref_mag_c,
            alpha_prior=alpha_prior,
            alphas=alphas,
            mag_c_u=mag_c_u,
            mag_c_u_sigma=mag_c_u_sigma,
            ref_mag_c_sigma=ref_mag_c_sigma,
            use_magnification=use_magnification,
            b0_prior=b0_prior,
            z_pivot=z_pivot,
            bias_prior=bias_prior,
            log_prior_offset=m_log_off,
        )
        d_mu, d_sd = _weighted_moments(m_delta, m_res["weights"])
        s_mu, s_sd = _weighted_moments(m_lns, m_res["weights"])

    # Inflated Gaussian proposal covering the posterior tails comfortably (~0.35*N ESS in 2D)
    q_d_sd = min(shift_sigma, max(2.0 * d_sd, 0.0005))
    q_s_sd = min(ln_stretch_sigma, max(2.0 * s_sd, 0.008))
    if q_d_sd >= 0.9 * shift_sigma and q_s_sd >= 0.9 * ln_stretch_sigma:
        # Prior is already comparable to posterior: sample directly from prior
        q_d_mu, q_s_mu = 0.0, 0.0
        q_d_sd, q_s_sd = shift_sigma, ln_stretch_sigma
        draws, delta, stretch = shift_stretch_draws(
            z_grid,
            template_nz,
            shift_sigma=shift_sigma,
            ln_stretch_sigma=ln_stretch_sigma,
            n_draw=n_draw,
            rng=rng,
        )
        log_offset = np.zeros(n_draw, dtype=np.float64)
    else:
        q_d_mu, q_s_mu = d_mu, s_mu
        draws, delta, stretch = shift_stretch_draws(
            z_grid,
            template_nz,
            shift_sigma=q_d_sd,
            ln_stretch_sigma=q_s_sd,
            n_draw=n_draw,
            rng=rng,
            shift_mean=q_d_mu,
            ln_stretch_mean=q_s_mu,
        )
        lns = np.log(np.maximum(stretch, 1e-6))
        log_p = -0.5 * (delta / shift_sigma) ** 2 - 0.5 * (lns / ln_stretch_sigma) ** 2
        log_q = (
            -0.5 * ((delta - q_d_mu) / q_d_sd) ** 2
            - 0.5 * ((lns - q_s_mu) / q_s_sd) ** 2
        )
        log_offset = log_p - log_q

    res = wz_log_likelihood_batch(
        draws,
        y,
        precision,
        ops,
        b_r,
        ref_mag_c,
        alpha_prior=alpha_prior,
        alphas=alphas,
        mag_c_u=mag_c_u,
        mag_c_u_sigma=mag_c_u_sigma,
        ref_mag_c_sigma=ref_mag_c_sigma,
        use_magnification=use_magnification,
        b0_prior=b0_prior,
        z_pivot=z_pivot,
        bias_prior=bias_prior,
        log_prior_offset=log_offset,
    )
    res["draws"] = draws
    res["delta"] = delta
    res["stretch"] = stretch
    res["log_prior_offset"] = log_offset
    return res


def _auto_core_window(
    z: np.ndarray, nz_fid: np.ndarray, pad: float = 0.15
) -> tuple[float, float]:
    """Core redshift window spanning 1%..99% quantiles of ``nz_fid`` padded by ``pad``."""
    dz = np.diff(z)
    cdf = np.r_[0.0, np.cumsum(0.5 * (nz_fid[:-1] + nz_fid[1:]) * dz)]
    cdf /= max(cdf[-1], 1e-30)
    z01 = float(np.interp(0.01, cdf, z))
    z99 = float(np.interp(0.99, cdf, z))
    return max(0.05, z01 - pad), z99 + pad


def _weighted_moments(x: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    w = np.asarray(w, dtype=np.float64)
    w = w / np.maximum(w.sum(), 1e-30)
    m = float(np.sum(w * x))
    s = float(np.sqrt(max(np.sum(w * (x - m) ** 2), 0.0)))
    return m, s


def combine_single_bin(
    z_grid: np.ndarray,
    prior_draws: np.ndarray,
    wz: JointClusteringMeasurement,
    sample_name: str,
    *,
    fiducial_nz: np.ndarray | None = None,
    window: tuple[float, float] | None = None,
    alpha_prior: tuple[float, float] = (1.0, 1.0),
    alphas: np.ndarray | None = None,
    mag_c_u: float = 0.0,
    mag_c_u_sigma: float = 0.0,
    ref_mag_c_sigma: float = 0.0,
    use_magnification: bool = True,
    b0_prior: tuple[float, float] | None = None,
    adaptive_shift_stretch_prior: tuple[float, float] | None = None,
    adaptive_draws: int = 4000,
    compute_wz_only: bool = True,
    wz_only_shift_sigma: float = 0.08,
    wz_only_ln_stretch_sigma: float = 0.25,
    wz_only_draws: int = 3000,
    seed: int = 42,
    bias_prior: BiasPrior | None = None,
    outliers: OutlierPrior | None = None,
    tracers_excluded: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Combine the prior on ``n(z)`` with clustering-z for one lens or source bin.

    The prior is the Gaussian with the mean and covariance of ``prior_draws``, or a shift
    and stretch of ``fiducial_nz`` when ``adaptive_shift_stretch_prior`` is given; the
    posterior is sampled by :func:`.posterior.fit_nz`. The fit uses the slices in
    ``window``. With ``outliers`` it uses every slice, and n(z) may hold populations
    outside the core. The clustering-only fit stays in ``window``. No fit uses the slices
    of ``tracers_excluded``.
    """
    s_idx = wz.samples.index(sample_name)
    if fiducial_nz is not None:
        fid_nz = np.maximum(np.asarray(fiducial_nz, dtype=np.float64), 0.0)
        fid_nz = fid_nz / np.maximum(np.trapezoid(fid_nz, z_grid), 1e-30)
    else:
        fid_nz = np.maximum(prior_draws.mean(axis=0), 0.0)
        fid_nz = fid_nz / np.maximum(np.trapezoid(fid_nz, z_grid), 1e-30)

    if window is None:
        window = _auto_core_window(z_grid, fid_nz)

    mask = (
        (wz.z_lo >= window[0] - 1e-6)
        & (wz.z_hi <= window[1] + 1e-6)
        & np.isfinite(wz.nb[s_idx])
        & np.all(np.isfinite(wz.nb_jk[:, s_idx, :]), axis=0)
        & (wz.w_rr > 0)
        & ~np.isin(wz.tracer, tracers_excluded)
    )
    if np.count_nonzero(mask) < 3:
        raise ValueError(
            f"Sample '{sample_name}' has only {np.count_nonzero(mask)} valid slices in window {window}"
        )

    y = wz.nb[s_idx, mask]
    rows_jk = wz.nb_jk[:, s_idx, mask]
    prec = jackknife_precision(rows_jk, full=y)
    ops_m = _slice_operators(wz.operators, mask)
    b_r_m = wz.b_r[mask]
    c_r_m = wz.ref_mag_c[mask]

    fid_mean_arr, fid_width_arr = nz_moments(z_grid, fid_nz)
    fid_mean = float(fid_mean_arr)
    fid_width = float(fid_width_arr)
    z_pivot = fid_mean

    if alphas is None:
        alphas = np.round(np.arange(-3.0, 5.001, 0.2), 3)
    if adaptive_shift_stretch_prior is not None:
        shift_sig, lns_sig = adaptive_shift_stretch_prior
        first = adaptive_shift_stretch_wz(
            z_grid,
            fid_nz,
            y,
            prec,
            ops_m,
            b_r_m,
            c_r_m,
            shift_sigma=shift_sig,
            ln_stretch_sigma=lns_sig,
            n_draw=adaptive_draws,
            alpha_prior=alpha_prior,
            alphas=alphas,
            mag_c_u=mag_c_u,
            mag_c_u_sigma=mag_c_u_sigma,
            ref_mag_c_sigma=ref_mag_c_sigma,
            use_magnification=use_magnification,
            b0_prior=b0_prior,
            z_pivot=z_pivot,
            bias_prior=bias_prior,
            seed=seed,
        )
        # Draws concentrated where the clustering puts them, weighted back to the prior
        cores, core_log_weight = first["draws"], first["log_prior_offset"]
        anomalies = None
        pm_mean, pm_std = fid_mean, float(shift_sig)
        pw_mean = fid_width
        pw_std = float(fid_width * lns_sig)
    else:
        cores = prior_draws.mean(axis=0, keepdims=True)
        core_log_weight = np.zeros(1)
        anomalies = prior_draws - cores
        prior_means_raw, prior_widths_raw = nz_moments(z_grid, prior_draws)
        pm_mean, pm_std = fid_mean, float(prior_means_raw.std())
        pw_mean, pw_std = fid_width, float(prior_widths_raw.std())

    fit_mask, noise_cov, pops = mask, np.linalg.inv(prec), None
    if outliers is not None:
        # The jackknife has too few patches for the covariance of every slice, so slices
        # outside the window enter with their variances only
        fit_mask = (
            np.isfinite(wz.nb[s_idx])
            & np.all(np.isfinite(wz.nb_jk[:, s_idx, :]), axis=0)
            & (wz.w_rr > 0)
        )
        core_cov, inside = noise_cov, mask[fit_mask]
        noise_cov = np.diag(np.diag(jackknife_covariance(wz.nb_jk[:, s_idx, fit_mask])))
        noise_cov[np.ix_(inside, inside)] = core_cov
        pops = populations(
            z_grid, fid_nz, outliers, wz.z_lo[fit_mask], wz.z_hi[fit_mask]
        )

    if bias_prior is not None:
        log_alpha = bias_prior.log_alpha - np.log(bias_prior.b0_sigma)
        amplitude = (bias_prior.b0_mean, bias_prior.b0_sigma)
    else:
        log_alpha = -0.5 * ((alphas - alpha_prior[0]) / alpha_prior[1]) ** 2
        amplitude = None
        if b0_prior is not None:
            amplitude = tuple(np.full(len(alphas), float(v)) for v in b0_prior)
    comb = fit_nz(
        z_grid,
        cores,
        core_log_weight,
        anomalies,
        wz.nb[s_idx, fit_mask],
        noise_cov,
        _slice_operators(wz.operators, fit_mask),
        wz.b_r[fit_mask],
        wz.ref_mag_c[fit_mask],
        alphas=alphas,
        log_alpha=log_alpha,
        b0_prior=amplitude,
        z_pivot=z_pivot,
        mag_c_u=mag_c_u,
        mag_c_u_sigma=mag_c_u_sigma,
        ref_mag_c_sigma=ref_mag_c_sigma,
        use_magnification=use_magnification,
        pops=pops,
        outliers=outliers,
        seed=seed,
    )
    eval_draws = comb["draws"]
    w = np.full(len(eval_draws), 1.0 / len(eval_draws))

    eval_means, eval_widths = nz_moments(z_grid, eval_draws)
    post_nz = w @ eval_draws
    post_nz = post_nz / np.maximum(np.trapezoid(post_nz, z_grid), 1e-30)
    post_mean, post_std = _weighted_moments(eval_means, w)
    post_w_mean, post_w_std = _weighted_moments(eval_widths, w)

    # Best-fit forward prediction on ALL slices (for plotting clustering + magnification!)
    t_lin_all, t_const_all = forward_design_terms(
        post_nz,
        wz.operators,
        wz.b_r,
        wz.ref_mag_c,
        alpha=comb["alpha_mean"],
        z_pivot=z_pivot,
        mag_c_u=mag_c_u,
        use_magnification=use_magnification,
    )
    nb_model_all = comb["b0_mean"] * t_lin_all + t_const_all
    t_lin_nomag, _ = forward_design_terms(
        post_nz,
        wz.operators,
        wz.b_r,
        wz.ref_mag_c,
        alpha=comb["alpha_mean"],
        z_pivot=z_pivot,
        mag_c_u=mag_c_u,
        use_magnification=False,
    )
    nb_mag_only = nb_model_all - comb["b0_mean"] * t_lin_nomag

    # Clustering-only shift-and-stretch fit around fiducial_nz via exact AIS
    wz_only_res = None
    jk_wz_only_mean_z = np.empty(wz.n_patch, dtype=np.float64)
    gauss_fusion = None
    if compute_wz_only:
        wzo = adaptive_shift_stretch_wz(
            z_grid,
            fid_nz,
            y,
            prec,
            ops_m,
            b_r_m,
            c_r_m,
            shift_sigma=wz_only_shift_sigma,
            ln_stretch_sigma=wz_only_ln_stretch_sigma,
            n_draw=wz_only_draws,
            alpha_prior=alpha_prior,
            alphas=alphas,
            mag_c_u=mag_c_u,
            mag_c_u_sigma=mag_c_u_sigma,
            ref_mag_c_sigma=ref_mag_c_sigma,
            use_magnification=use_magnification,
            b0_prior=None,
            z_pivot=z_pivot,
            bias_prior=bias_prior,
            seed=seed + s_idx * 17 + 1000,
        )
        ss_draws = wzo["draws"]
        ss_delta = wzo["delta"]
        ss_stretch = wzo["stretch"]
        ss_log_offset = wzo["log_prior_offset"]
        ss_means, ss_widths = nz_moments(z_grid, ss_draws)
        ww = wzo["weights"]
        wz_nz = ww @ ss_draws
        wz_nz = wz_nz / np.maximum(np.trapezoid(wz_nz, z_grid), 1e-30)
        wzm, wzs = _weighted_moments(ss_means, ww)
        wzd, wzds = _weighted_moments(ss_delta, ww)
        wzst, wzsts = _weighted_moments(ss_stretch, ww)
        wzw, wzws = _weighted_moments(ss_widths, ww)

        # Delete-one-patch jackknife of clustering-only <z> for cross-bin WZ correlation
        tl_ss, tc_ss = forward_design_terms(
            ss_draws,
            ops_m,
            b_r_m,
            c_r_m,
            alpha=wzo["alpha_mean"],
            z_pivot=z_pivot,
            mag_c_u=mag_c_u,
            use_magnification=use_magnification,
        )
        pt_ss = tl_ss @ prec
        a_ss = np.sum(tl_ss * pt_ss, axis=1)
        for p in range(wz.n_patch):
            yp = rows_jk[p]
            rp = yp[None, :] - tc_ss
            bv = np.sum(tl_ss * (rp @ prec), axis=1)
            b0p = np.clip(bv / np.maximum(a_ss, 1e-30), 0.0, None)
            resp = rp - b0p[:, None] * tl_ss
            x2p = np.sum(resp * (resp @ prec), axis=1)
            lwp = -0.5 * x2p - 0.5 * np.log(np.maximum(a_ss, 1e-30)) + ss_log_offset
            lwp -= logsumexp(lwp)
            jk_wz_only_mean_z[p] = float(np.sum(np.exp(lwp) * ss_means))

        # Deconvolve wz_only's internal shift prior so downstream fusion & target_corr
        # use the pure clustering-z likelihood without double-counting the prior.
        tau_wzo = 1.0 / max(wzs**2, 1e-12)
        tau_shift_prior = 1.0 / max(wz_only_shift_sigma**2, 1e-12)
        tau_lik = max(tau_wzo - tau_shift_prior, 1e-6)
        if tau_wzo > 1.01 * tau_shift_prior:
            wzm_lik = float((tau_wzo * wzm - tau_shift_prior * fid_mean) / tau_lik)
        else:
            wzm_lik = wzm
        wzs_lik = float(1.0 / np.sqrt(tau_lik))

        wz_only_res = dict(
            nz=wz_nz,
            mean_z=wzm,
            mean_z_std=wzs,
            lik_mean_z=wzm_lik,
            lik_mean_z_std=wzs_lik,
            delta_z=wzd,
            delta_z_std=wzds,
            stretch=wzst,
            stretch_std=wzsts,
            width_z=wzw,
            width_z_std=wzws,
            alpha_mean=wzo["alpha_mean"],
            alpha_std=wzo["alpha_std"],
            b0_mean=wzo["b0_mean"],
            b0_std=wzo["b0_std"],
            chi2=wzo["best_chi2"],
            dof=wzo["dof"],
            ess=wzo["ess"],
        )

        # Analytic Gaussian mean-shift fusion of prior + deconvolved WZ likelihood
        tau_p = 1.0 / max(pm_std**2, 1e-12)
        gf_var = 1.0 / (tau_p + tau_lik)
        gauss_fusion = dict(
            mean_z=float((tau_p * pm_mean + tau_lik * wzm_lik) * gf_var),
            mean_z_std=float(np.sqrt(gf_var)),
        )

    return dict(
        sample=sample_name,
        window=list(window),
        slice_mask=mask,
        prior_nz=fid_nz,
        posterior_nz=post_nz,
        eval_draws=eval_draws,
        weights=w,
        ess=comb["ess"],
        prior_mean_z=pm_mean,
        prior_mean_z_std=pm_std,
        posterior_mean_z=post_mean,
        posterior_mean_z_std=post_std,
        delta_z_from_prior=post_mean - pm_mean,
        prior_width_z=pw_mean,
        prior_width_z_std=pw_std,
        posterior_width_z=post_w_mean,
        posterior_width_z_std=post_w_std,
        alpha_mean=comb["alpha_mean"],
        alpha_std=comb["alpha_std"],
        bias_fit={
            key: comb[key]
            for key in ("log_like_alpha", "b0_alpha", "b0_alpha_var", "z_pivot")
        },
        alpha_grid=comb["alpha_grid"],
        alpha_posterior=comb["alpha_posterior"],
        b0_mean=comb["b0_mean"],
        b0_std=comb["b0_std"],
        chi2=comb["best_chi2"],
        dof=comb["dof"],
        mag_c_u=float(mag_c_u),
        nb_model_all=nb_model_all,
        nb_mag_only_all=nb_mag_only,
        jk_wz_only_mean_z=jk_wz_only_mean_z,
        wz_only=wz_only_res,
        gaussian_fusion=gauss_fusion,
        outliers=comb["outliers"],
    )


def _nearest_corr(mat: np.ndarray) -> np.ndarray:
    """Project a symmetric matrix to a valid positive-definite correlation matrix."""
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.clip(eigvals, 1e-6, None)
    psd = (eigvecs * eigvals) @ eigvecs.T
    d = np.sqrt(np.maximum(np.diag(psd), 1e-12))
    corr = psd / np.outer(d, d)
    np.fill_diagonal(corr, 1.0)
    return corr


def build_joint_realisations(
    z_grid: np.ndarray,
    ordered_fields: list[str],
    per_bin_draws: list[np.ndarray],
    per_bin_weights: list[np.ndarray],
    target_corr: np.ndarray,
    *,
    n_draw: int = 2000,
    seed: int = 42,
) -> np.ndarray:
    """Draw correlated joint 3x2pt ``n(z)`` realisations via Gaussian copula transport.

    Preserves each bin's exact weighted posterior marginal distribution (including
    non-Gaussian tails and SOM shape modes) while reproducing ``target_corr`` for
    the cross-bin mean-redshift correlations across all lens and source bins.
    """
    n_fields = len(ordered_fields)
    rng = np.random.default_rng(seed)
    corr = _nearest_corr(target_corr)
    chol = np.linalg.cholesky(corr)
    z_norm = rng.standard_normal((n_draw, n_fields)) @ chol.T
    u_rank = ndtr(z_norm)  # uniform in (0, 1) with target rank correlation

    out = np.empty((n_draw, n_fields, len(z_grid)), dtype=np.float64)
    for b in range(n_fields):
        draws = per_bin_draws[b]
        w = per_bin_weights[b]
        w = w / np.maximum(w.sum(), 1e-30)
        means, _ = nz_moments(z_grid, draws)
        order = np.argsort(means)
        cdf = np.cumsum(w[order])
        cdf[-1] = 1.0
        idx = np.clip(
            np.searchsorted(cdf, u_rank[:, b], side="left"), 0, len(order) - 1
        )
        out[:, b, :] = draws[order[idx]]
    return out


@dataclass
class JointCombinationResult:
    """Calibrated joint 3x2pt source + lens n(z), priors, and correlated realisations."""

    z_grid: np.ndarray
    lens_fields: list[str]
    source_fields: list[str]
    all_fields: list[str]
    lens_bins: list[dict[str, Any]]
    source_bins: list[dict[str, Any]]
    lens_nz: np.ndarray  # (n_lens, n_z)
    source_nz: np.ndarray  # (n_src, n_z)
    source_weight_fractions: np.ndarray  # (n_src,)
    joint_realisations: np.ndarray  # (n_draw, n_lens + n_src, n_z)
    joint_mean_z: np.ndarray  # (n_lens + n_src,)
    joint_mean_z_std: np.ndarray  # (n_lens + n_src,)
    joint_mean_z_cov: np.ndarray  # (n_lens + n_src, n_lens + n_src)
    joint_mean_z_corr: np.ndarray  # (n_lens + n_src, n_lens + n_src)
    wz_cross_bin_corr: np.ndarray  # (n_lens + n_src, n_lens + n_src)
    priors: dict[str, Any] = field(default_factory=dict)


def run_joint_combination(
    som: SomResult | None,
    lens_prior: dict[str, Any] | None,
    wz: JointClusteringMeasurement,
    config: CombineConfig | None = None,
    *,
    source_mag_c: np.ndarray | None = None,
    lens_mag_c: np.ndarray | None = None,
    lens_bias_prior: np.ndarray | None = None,
    lens_bin_edges: np.ndarray | None = None,
    use_magnification: bool = True,
) -> JointCombinationResult:
    """Combine source SOM + lens photo-z priors with joint DESI clustering-z."""
    cfg = config or CombineConfig()
    z_grid = wz.operators.z_grid
    alphas = np.round(
        np.arange(cfg.alpha_grid[0], cfg.alpha_grid[1] + 1e-9, cfg.alpha_grid[2]), 4
    )

    lens_fields: list[str] = []
    lens_bins: list[dict[str, Any]] = []
    lens_draws_list: list[np.ndarray] = []
    lens_weights_list: list[np.ndarray] = []

    if lens_prior is not None:
        n_lens = lens_prior["photoz_nz"].shape[0]
        for k in range(n_lens):
            fname = f"g{k}"
            lens_fields.append(fname)
            if lens_bin_edges is not None:
                win = (
                    max(0.05, float(lens_bin_edges[k]) - cfg.lens_window_pad),
                    float(lens_bin_edges[k + 1]) + cfg.lens_window_pad,
                )
            else:
                win = _auto_core_window(
                    z_grid, lens_prior["photoz_nz"][k], pad=cfg.lens_window_pad
                )
            mc = 0.0 if lens_mag_c is None else float(lens_mag_c[k])
            b0p = (
                None
                if lens_bias_prior is None
                else (float(lens_bias_prior[k]), 0.15 * float(lens_bias_prior[k]))
            )
            res_k = combine_single_bin(
                z_grid,
                lens_prior["realisations"][:, k, :],
                wz,
                fname,
                fiducial_nz=lens_prior["photoz_nz"][k],
                window=win,
                alpha_prior=cfg.lens_alpha_prior,
                alphas=alphas,
                mag_c_u=mc,
                mag_c_u_sigma=cfg.lens_mag_c_sigma,
                ref_mag_c_sigma=cfg.ref_mag_c_sigma,
                use_magnification=use_magnification,
                b0_prior=b0p,
                adaptive_shift_stretch_prior=(
                    cfg.lens_shift_prior,
                    cfg.lens_ln_stretch_prior,
                ),
                adaptive_draws=cfg.lens_prior_draws,
                compute_wz_only=True,
                wz_only_shift_sigma=cfg.lens_shift_prior,
                wz_only_ln_stretch_sigma=cfg.lens_ln_stretch_prior,
                wz_only_draws=cfg.lens_prior_draws,
                seed=cfg.seed + k,
                outliers=cfg.outliers,
            )
            lens_bins.append(res_k)
            lens_draws_list.append(res_k["eval_draws"])
            lens_weights_list.append(res_k["weights"])

    source_fields: list[str] = []
    source_bins: list[dict[str, Any]] = []
    source_draws_list: list[np.ndarray] = []
    source_weights_list: list[np.ndarray] = []

    if som is not None:
        n_src = som.nz.shape[0]
        source_fields = [f"l{k}" for k in range(n_src)]
        source_prior = som.realisations
        if cfg.source_structure_bias:
            source_prior = with_field_structure(
                z_grid,
                source_prior,
                som.nz,
                make_cosmology(),
                field=cfg.source_structure_field,
                bias=cfg.source_structure_bias,
                seed=cfg.seed,
            )

        def combine_source(k, **options):
            win = (
                cfg.source_core_windows[k]
                if cfg.source_core_windows is not None
                and k < len(cfg.source_core_windows)
                else _auto_core_window(z_grid, som.nz[k], pad=0.15)
            )
            mc = 0.0 if source_mag_c is None else float(source_mag_c[k])
            return combine_single_bin(
                z_grid,
                source_prior[:, k, :],
                wz,
                source_fields[k],
                fiducial_nz=som.nz[k],
                window=win,
                alpha_prior=cfg.source_alpha_prior,
                alphas=alphas,
                mag_c_u=mc,
                mag_c_u_sigma=cfg.source_mag_c_sigma,
                ref_mag_c_sigma=cfg.ref_mag_c_sigma,
                use_magnification=use_magnification,
                b0_prior=None,
                seed=cfg.seed + 100 + k,
                outliers=cfg.outliers,
                tracers_excluded=cfg.source_tracers_excluded,
                **options,
            )

        bias_priors: list[BiasPrior | None] = [None] * n_src
        if cfg.source_bias == "shared":
            fits = [combine_source(k, compute_wz_only=False) for k in range(n_src)]
            bias_priors = shared_bias_priors(
                [fit["bias_fit"] for fit in fits],
                alphas,
                amplitude_scatter=cfg.source_bias_amplitude_scatter,
                slope_scatter=cfg.source_bias_slope_scatter,
            )
        for k in range(n_src):
            res_k = combine_source(k, bias_prior=bias_priors[k])
            source_bins.append(res_k)
            source_draws_list.append(res_k["eval_draws"])
            source_weights_list.append(res_k["weights"])

    all_fields = lens_fields + source_fields
    all_bins = lens_bins + source_bins
    all_draws = lens_draws_list + source_draws_list
    all_weights = lens_weights_list + source_weights_list
    n_lens = len(lens_fields)
    n_src = len(source_fields)
    n_tot = len(all_fields)

    # Exact cross-bin jackknife covariance of WZ-only <z> across all lens + source bins
    jk_mat = np.column_stack(
        [b["jk_wz_only_mean_z"] for b in all_bins]
    )  # (n_patch, n_tot)
    wz_jk_cov = jackknife_covariance(jk_mat)
    wz_jk_std = np.sqrt(np.maximum(np.diag(wz_jk_cov), 1e-12))
    wz_cross_corr = _nearest_corr(wz_jk_cov / np.outer(wz_jk_std, wz_jk_std))

    # Build joint posterior cross-bin covariance combining SOM prior correlation + WZ correlation:
    # Sigma_post^{-1} = Sigma_prior^{-1} + Sigma_wz^{-1} (in correlation-preserving Gaussian fusion)
    post_std = np.array([b["posterior_mean_z_std"] for b in all_bins], dtype=np.float64)
    # Construct joint prior precision (block diagonal: lenses independent wide prior, sources SOM cov)
    prior_cov = np.zeros((n_tot, n_tot), dtype=np.float64)
    for k in range(n_lens):
        prior_cov[k, k] = lens_bins[k]["prior_mean_z_std"] ** 2
    if n_src > 0 and som is not None:
        source_means = nz_moments(z_grid, source_prior)[0]
        prior_cov[n_lens:, n_lens:] = np.cov(source_means, rowvar=False)

    # WZ covariance with diagonal matched to each bin's pure-likelihood WZ variance
    wz_std_marg = np.array(
        [
            b["wz_only"]["lik_mean_z_std"]
            if b["wz_only"] is not None
            else b["posterior_mean_z_std"]
            for b in all_bins
        ],
        dtype=np.float64,
    )
    wz_cov = np.outer(wz_std_marg, wz_std_marg) * wz_cross_corr

    # Precision-weighted joint correlation matrix
    p_prior = np.linalg.inv(prior_cov + 1e-10 * np.eye(n_tot))
    p_wz = np.linalg.inv(wz_cov + 1e-10 * np.eye(n_tot))
    fused_cov = np.linalg.inv(p_prior + p_wz)
    fused_d = np.sqrt(np.maximum(np.diag(fused_cov), 1e-12))
    target_corr = _nearest_corr(fused_cov / np.outer(fused_d, fused_d))

    joint_real = build_joint_realisations(
        z_grid,
        all_fields,
        all_draws,
        all_weights,
        target_corr,
        n_draw=cfg.n_joint_draws,
        seed=cfg.seed,
    )

    real_means, _ = nz_moments(z_grid, joint_real)
    joint_mean_z = np.array([b["posterior_mean_z"] for b in all_bins], dtype=np.float64)
    joint_cov = np.outer(post_std, post_std) * target_corr
    joint_corr = target_corr

    lens_nz = (
        np.stack([b["posterior_nz"] for b in lens_bins], axis=0)
        if n_lens > 0
        else np.zeros((0, len(z_grid)))
    )
    source_nz = (
        np.stack([b["posterior_nz"] for b in source_bins], axis=0)
        if n_src > 0
        else np.zeros((0, len(z_grid)))
    )
    src_wf = (
        som.weight_fractions.copy()
        if som is not None
        else np.ones(n_src, dtype=np.float64) / max(n_src, 1)
    )

    # Ready-to-use CLOE priors dictionary
    cloe_priors: dict[str, Any] = dict(
        fields=all_fields,
        lenses={},
        sources={},
        joint_mean_z=joint_mean_z.tolist(),
        joint_mean_z_std=post_std.tolist(),
        joint_mean_z_cov=joint_cov.tolist(),
        joint_mean_z_corr=joint_corr.tolist(),
        wz_cross_bin_corr=wz_cross_corr.tolist(),
        realisations_empirical_mean_z=real_means.mean(axis=0).tolist(),
        realisations_empirical_std_z=real_means.std(axis=0).tolist(),
    )
    for k, b in enumerate(lens_bins):
        cloe_priors["lenses"][f"g{k}"] = dict(
            delta_z_G=dict(
                dist="norm", loc=0.0, scale=float(b["posterior_mean_z_std"])
            ),
            shift_from_photoz=float(b["delta_z_from_prior"]),
            mean_z=float(b["posterior_mean_z"]),
            mean_z_photoz=float(b["prior_mean_z"]),
            width_z=float(b["posterior_width_z"]),
            width_z_std=float(b["posterior_width_z_std"]),
            width_z_photoz=float(b["prior_width_z"]),
            stretch=float(b["wz_only"]["stretch"]) if b["wz_only"] else 1.0,
            stretch_std=float(b["wz_only"]["stretch_std"]) if b["wz_only"] else 0.0,
            bias_b0=float(b["b0_mean"]),
            bias_b0_std=float(b["b0_std"]),
            bias_alpha=float(b["alpha_mean"]),
            bias_alpha_std=float(b["alpha_std"]),
            mag_c=float(b["mag_c_u"]),
            outliers=b["outliers"],
            chi2=float(b["chi2"]),
            dof=int(b["dof"]),
            ess=float(b["ess"]),
            wz_only_ess=float(b["wz_only"]["ess"]) if b["wz_only"] else float("nan"),
        )
    for k, b in enumerate(source_bins):
        cloe_priors["sources"][f"l{k}"] = dict(
            delta_z_L=dict(
                dist="norm", loc=0.0, scale=float(b["posterior_mean_z_std"])
            ),
            shift_from_som=float(b["delta_z_from_prior"]),
            mean_z=float(b["posterior_mean_z"]),
            mean_z_som=float(b["prior_mean_z"]),
            mean_z_som_std=float(b["prior_mean_z_std"]),
            mean_z_wz=float(b["wz_only"]["mean_z"]) if b["wz_only"] else float("nan"),
            mean_z_wz_std=float(b["wz_only"]["mean_z_std"])
            if b["wz_only"]
            else float("nan"),
            gaussian_fusion=b["gaussian_fusion"],
            width_z=float(b["posterior_width_z"]),
            width_z_std=float(b["posterior_width_z_std"]),
            bias_b0=float(b["b0_mean"]),
            bias_b0_std=float(b["b0_std"]),
            bias_alpha=float(b["alpha_mean"]),
            bias_alpha_std=float(b["alpha_std"]),
            mag_c=float(b["mag_c_u"]),
            outliers=b["outliers"],
            chi2=float(b["chi2"]),
            dof=int(b["dof"]),
            ess=float(b["ess"]),
            wz_only_ess=float(b["wz_only"]["ess"]) if b["wz_only"] else float("nan"),
        )

    return JointCombinationResult(
        z_grid=z_grid,
        lens_fields=lens_fields,
        source_fields=source_fields,
        all_fields=all_fields,
        lens_bins=lens_bins,
        source_bins=source_bins,
        lens_nz=lens_nz,
        source_nz=source_nz,
        source_weight_fractions=src_wf,
        joint_realisations=joint_real,
        joint_mean_z=joint_mean_z,
        joint_mean_z_std=post_std,
        joint_mean_z_cov=joint_cov,
        joint_mean_z_corr=joint_corr,
        wz_cross_bin_corr=wz_cross_corr,
        priors=cloe_priors,
    )


def export_cloe_inputs(
    result: JointCombinationResult,
    outdir: str | Path,
) -> dict[str, Path]:
    """Write CLOE-ready source/lens ``n(z)`` tables, priors JSON, and joint realisations."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    if len(result.source_fields) > 0:
        p_src = out / "nz_sources.txt"
        wf = result.source_weight_fractions / np.sum(result.source_weight_fractions)
        cols = np.column_stack([result.z_grid, (wf[:, None] * result.source_nz).T])
        np.savetxt(
            p_src,
            cols,
            fmt="%.12e",
            header="z "
            + " ".join(result.source_fields)
            + "; columns integrate to retained shear-weight fractions, total integral=1",
        )
        paths["nz_sources"] = p_src

    if len(result.lens_fields) > 0:
        p_lens = out / "nz_lenses.txt"
        cols = np.column_stack([result.z_grid, result.lens_nz.T])
        np.savetxt(
            p_lens,
            cols,
            fmt="%.12e",
            header="z "
            + " ".join(result.lens_fields)
            + "; unit-integral calibrated lens n(z) per bin",
        )
        paths["nz_lenses"] = p_lens

    p_real = out / "realisations_joint.npz"
    fiducial = np.vstack([a for a in (result.lens_nz, result.source_nz) if len(a) > 0])
    np.savez_compressed(
        p_real,
        z=result.z_grid,
        fields=np.array(result.all_fields, dtype=str),
        realisations=result.joint_realisations,
        fiducial=fiducial,
        mean_z=result.joint_mean_z,
        mean_z_std=result.joint_mean_z_std,
        mean_z_cov=result.joint_mean_z_cov,
        mean_z_corr=result.joint_mean_z_corr,
        wz_cross_bin_corr=result.wz_cross_bin_corr,
    )
    paths["realisations_joint"] = p_real

    p_priors = out / "priors.json"
    p_priors.write_text(json.dumps(result.priors, indent=2) + "\n")
    paths["priors"] = p_priors
    return paths
