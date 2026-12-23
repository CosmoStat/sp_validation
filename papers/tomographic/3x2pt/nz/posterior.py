"""Posterior of one bin's n(z) given its prior and the clustering redshifts.

The model of a bin is

    n(z) = (1 - sum_j f_j) core(z) + sum_j f_j B_j(z),    f_j >= 0.

**Core.** For sources the prior on ``core`` is the Gaussian with the mean and covariance
of the self-organizing map's realisations. The clustering is linear in n(z), so the
core is integrated out exactly and drawn exactly. Reweighting the realisations instead
fails once clustering is precise in many slices: one realisation takes all the weight
and the error collapses. For lenses ``core`` is a set of weighted draws with no further
freedom.

**Outliers.** The map and a shift-and-stretch only deform the n(z) they are given, so a
population that the spectra under-represent stays missing whatever the clustering says.
``B_j`` are broad triangles at redshifts outside the core. A positive fraction with a
smooth prior would raise the mean redshift of a bin that has no outliers, so each
population is absent with a prior probability. The clustering measures the fraction
times the bias of the outliers; their bias follows the bin's b(z), times a lognormal
factor of its own.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import nnls
from scipy.special import logsumexp
from scipy.stats import norm

from .clustering import WzOperators
from .schema import OutlierPrior


def populations(
    z: np.ndarray,
    nz: np.ndarray,
    prior: OutlierPrior,
    z_lo: np.ndarray,
    z_hi: np.ndarray,
) -> np.ndarray:
    """Unit-integral triangles ``(n_pop, n_z)`` at the nodes outside the core of ``nz``.

    A population needs three quarters of its galaxies inside the reference slices
    ``z_lo`` to ``z_hi``: elsewhere the clustering says nothing, and the prior alone
    would raise the mean redshift.
    """
    cdf = np.r_[0.0, np.cumsum(0.5 * (nz[1:] + nz[:-1]) * np.diff(z))]
    lo, hi = np.interp(np.array(prior.core) * cdf[-1], cdf, z)
    x = np.r_[prior.support[0], prior.nodes, prior.support[1]]
    out = [
        np.interp(z, x[i - 1 : i + 2], [0.0, 1.0, 0.0], left=0.0, right=0.0)
        for i in range(1, len(x) - 1)
        if not lo <= x[i] <= hi
    ]
    out = np.reshape(out, (-1, len(z)))
    out = out / np.trapezoid(out, z, axis=1)[:, None]
    seen = ((z[:, None] >= z_lo) & (z[:, None] < z_hi)).any(axis=1)
    return out[np.trapezoid(out * seen, z, axis=1) > 0.75]


class _Design:
    """Clustering of each template at each bias slope, in a basis where errors are unit.

    In that basis the covariance the core's prior adds to the data is diagonal,
    ``b0^2 (1-F)^2 eig``.
    """

    def __init__(
        self, y, noise_cov, ops, b_r, ref_mag_c, use_mag, templates, anomalies
    ):
        self.white = np.linalg.inv(np.linalg.cholesky(noise_cov))
        self.y, self.ops, self.use_mag = y, ops, use_mag
        self.ref_mag_c = ref_mag_c
        self.inv = 1.0 / (np.maximum(b_r, 1e-6) * np.maximum(ops.w_mm, 1e-30))
        self.templates, self.anomalies = templates, anomalies
        # The reference galaxies magnify the unknown ones; no galaxy bias of the unknown
        self.t_ru = (templates @ ops.M_r_to_u.T) / np.maximum(ops.w_mm, 1e-30)
        self.t_kk = (templates @ ops.M_kk.T) * self.inv

    def at(self, tilt):
        """Rotated data and templates with the bias tilted by ``tilt(z)``."""
        op = self.ops.R_mat * tilt
        mag = self.ops.M_u_to_r * tilt * self.inv[:, None] * self.use_mag
        op = op + mag * self.ref_mag_c[:, None]
        x = (
            self.anomalies
            @ op.T
            @ self.white.T
            / np.sqrt(max(len(self.anomalies) - 1, 1))
        )
        eig, rot = np.linalg.eigh(x.T @ x)
        turn = self.white.T @ rot
        return dict(
            eig=np.maximum(eig, 0.0),
            y=self.y @ turn,
            signal=self.templates @ op.T @ turn,
            signal_cr=self.templates @ mag.T @ turn,
            ru=self.t_ru @ turn * self.use_mag,
            kk=self.t_kk @ turn * self.use_mag,
            kk_ref=(self.t_kk * self.ref_mag_c) @ turn * self.use_mag,
            prior=x @ rot,
        )


def _compose(rows, pick, keep, g):
    """Clustering of ``keep`` times core ``pick`` plus ``g`` times the populations."""
    n_pop = g.shape[1]
    return keep[:, None] * rows[pick] + g @ rows[len(rows) - n_pop :]


def fit_nz(
    z: np.ndarray,
    cores: np.ndarray,
    core_log_weight: np.ndarray,
    anomalies: np.ndarray | None,
    y: np.ndarray,
    noise_cov: np.ndarray,
    ops: WzOperators,
    b_r: np.ndarray,
    ref_mag_c: np.ndarray,
    *,
    alphas: np.ndarray,
    log_alpha: np.ndarray,
    b0_prior: tuple[np.ndarray, np.ndarray] | None,
    z_pivot: float,
    mag_c_u: float = 0.0,
    mag_c_u_sigma: float = 0.0,
    ref_mag_c_sigma: float = 0.0,
    use_magnification: bool = True,
    pops: np.ndarray | None = None,
    outliers: OutlierPrior | None = None,
    n_draw: int = 6000,
    n_posterior: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    """Sample the bias, the magnification, the outlier fractions and n(z).

    ``cores`` are the possible cores with their log weights; ``anomalies`` are the prior
    realisations minus their mean, whose covariance is the core's Gaussian freedom.
    ``b0_prior`` holds the mean and sigma of the amplitude at each slope of ``alphas``.

    Bias amplitude and slope are integrated on a grid for each draw of the other
    parameters. Outlier fractions are proposed from a mixture refined twice, and the
    draws reweighted to the prior.
    """
    rng = np.random.default_rng(seed)
    pops = np.empty((0, len(z))) if pops is None else pops
    n_pop, n = len(pops), n_draw
    anomalies = np.zeros((1, len(z))) if anomalies is None else anomalies
    design = _Design(
        y,
        noise_cov,
        ops,
        b_r,
        ref_mag_c,
        float(use_magnification),
        np.vstack([cores, pops]),
        anomalies,
    )
    z_ratio = (1.0 + z) / (1.0 + z_pivot)
    parts = [design.at(z_ratio**a) for a in alphas]
    node = np.linspace(-4.0, 4.0, 17)
    dnode = node[1] - node[0]

    def evaluate(pick, g, keep, cu, cr):
        """Log likelihood, and mean and variance of b0, at each draw and slope."""
        out = np.empty((3, n, len(alphas)))
        for a, p in enumerate(parts):
            mu, tau = 0.0, 0.0
            if b0_prior is not None:
                mu, tau = b0_prior[0][a], b0_prior[1][a] ** -2.0
            s = _compose(p["signal"], pick, keep, g)
            s += cr[:, None] * _compose(p["signal_cr"], pick, keep, g)
            r = p["y"] - cu[:, None] * _compose(p["ru"], pick, keep, g)
            r -= cu[:, None] * _compose(p["kk_ref"], pick, keep, g)
            r -= (cu * cr)[:, None] * _compose(p["kk"], pick, keep, g)
            freedom = keep[:, None] ** 2 * p["eig"]
            b = np.ones(n)
            for _ in range(4):
                iv = 1.0 / (1.0 + b[:, None] ** 2 * freedom)
                prec = np.sum(s**2 * iv, axis=1) + tau
                b = np.clip((np.sum(s * r * iv, axis=1) + tau * mu) / prec, 0.02, 10.0)
            width = 1.0 / np.sqrt(prec)
            ll = np.empty((n, len(node)))
            grid = b[:, None] + width[:, None] * node
            for i in range(len(node)):
                bi = grid[:, i]
                v = 1.0 + bi[:, None] ** 2 * freedom
                ll[:, i] = -0.5 * np.sum((r - bi[:, None] * s) ** 2 / v + np.log(v), 1)
                ll[:, i] -= 0.5 * tau * (bi - mu) ** 2
            ll[grid <= 0] = -np.inf
            total = logsumexp(ll, axis=1)
            w = np.exp(ll - total[:, None])
            mean = np.sum(w * grid, axis=1)
            out[0, :, a] = total + np.log(width * dnode)
            out[1, :, a] = mean
            out[2, :, a] = np.sum(w * (grid - mean[:, None]) ** 2, axis=1)
        return out

    # Start the fractions from a linear fit at the central slope
    first = int(np.argmax(log_alpha))
    p = parts[first]
    centre = np.zeros(n_pop)
    width = np.ones(n_pop)
    snr = np.zeros(n_pop)
    if n_pop:
        w_core = np.exp(core_log_weight - logsumexp(core_log_weight))
        lin = np.vstack([w_core @ p["signal"][: len(cores)], p["signal"][len(cores) :]])
        const = mag_c_u * (w_core @ (p["ru"] + p["kk_ref"])[: len(cores)])
        err = 1.0 / np.sqrt(1.0 + p["eig"])
        a_mat, resid = (lin * err).T, (p["y"] - const) * err
        cov = np.linalg.inv(a_mat.T @ a_mat)
        sigma = np.sqrt(np.diag(cov))[1:]
        snr = (cov @ (a_mat.T @ resid))[1:] / sigma
        amp = nnls(a_mat, resid)[0]
        centre, width = amp[1:] / max(amp[0], 0.1), sigma / max(amp[0], 0.1)
    q_absent = np.full(n_pop, 0.5)

    pick = rng.permutation(np.arange(n) % len(cores))
    for step in range(3 if n_pop else 1):
        cu = mag_c_u + mag_c_u_sigma * rng.standard_normal(n)
        cr = ref_mag_c_sigma * rng.standard_normal(n)
        g = f = np.zeros((n, n_pop))
        log_ratio = 0.0
        if n_pop:
            # g, the fraction times the outliers' relative bias, is what the data see.
            # Its proposal is half its prior, half a positive Gaussian at the estimate.
            bias = np.exp(outliers.bias_scatter * rng.standard_normal((n, n_pop)))
            means = np.reshape(outliers.mean_fractions, (-1, 1, 1))
            scale = means * bias
            lower = norm.sf(-centre / width)
            gauss = norm.isf(rng.random((n, n_pop)) * lower) * width + centre
            drawn = rng.choice(outliers.mean_fractions, (n, n_pop)) * bias
            g = np.where(rng.random((n, n_pop)) < 0.5, rng.exponential(drawn), gauss)
            absent = rng.random((n, n_pop)) < q_absent
            prior = np.mean(np.exp(-g / scale) / scale, axis=0)
            prop = 0.5 * prior + 0.5 * norm.pdf(g, centre, width) / lower
            log_ratio = np.where(
                absent,
                np.log(outliers.absent / q_absent),
                np.log((1 - outliers.absent) / (1 - q_absent)) + np.log(prior / prop),
            ).sum(axis=1)
            g = np.where(absent, 0.0, g)
            f = g / bias
        total = f.sum(axis=1)
        keep = 1.0 - np.minimum(total, 0.5)
        offset = core_log_weight[pick] + log_ratio
        offset = np.where(total < 0.5, offset, -np.inf)
        logl, b_mean, b_var = evaluate(pick, g, keep, cu, cr)
        joint = logl + log_alpha + offset[:, None]
        w = np.exp(joint - logsumexp(joint))
        wd = w.sum(axis=1)
        if n_pop:
            here = wd @ (g > 0)
            mean = (wd @ g) / np.maximum(here, 1e-9)
            var = np.sum(wd[:, None] * (g > 0) * (g - mean) ** 2, axis=0)
            sd = np.sqrt(var / np.maximum(here, 1e-9))
            ok = here > 0.02
            q_absent = np.clip(1.0 - here, 0.1, 0.9)
            centre = np.where(ok, mean, centre)
            width = np.where(ok, np.maximum(1.5 * sd, 1e-3), width)

    # n(z): draw the parameters, then the core given the parameters and the data
    flat = rng.choice(w.size, n_posterior, p=w.ravel() / w.sum())
    i_draw, i_alpha = np.divmod(flat, len(alphas))
    b0 = b_mean.ravel()[flat] + np.sqrt(b_var.ravel()[flat]) * rng.standard_normal(
        n_posterior
    )
    b0 = np.maximum(b0, 0.0)
    draws = np.empty((n_posterior, len(z)))
    chi2 = np.empty(n_posterior)
    for a in np.unique(i_alpha):
        at, p = np.flatnonzero(i_alpha == a), parts[a]
        i, b = i_draw[at], b0[at]
        k = keep[i]
        s = _compose(p["signal"], pick[i], k, g[i])
        s += cr[i, None] * _compose(p["signal_cr"], pick[i], k, g[i])
        r = p["y"] - cu[i, None] * _compose(p["ru"], pick[i], k, g[i])
        r -= cu[i, None] * _compose(p["kk_ref"], pick[i], k, g[i])
        r -= (cu * cr)[i, None] * _compose(p["kk"], pick[i], k, g[i])
        r -= b[:, None] * s
        v = 1.0 + (b * k)[:, None] ** 2 * p["eig"]
        chi2[at] = np.sum(r**2 / v, axis=1)
        x = rng.integers(len(anomalies), size=len(at))
        # Correct a prior draw by what it and a draw of the noise leave unexplained
        gap = r - (b * k)[:, None] * p["prior"][x] * np.sqrt(max(len(anomalies) - 1, 1))
        gap -= rng.standard_normal(r.shape)
        gain = anomalies.T @ p["prior"] / np.sqrt(max(len(anomalies) - 1, 1))
        core = cores[pick[i]] + anomalies[x]
        core = core + ((b * k)[:, None] * gap / v) @ gain.T
        core = np.maximum(core, 0.0)
        core /= np.trapezoid(core, z, axis=1)[:, None]
        draws[at] = k[:, None] * core + f[i] @ pops

    log_like_alpha = logsumexp(logl + offset[:, None], axis=0)
    wa = np.exp(logl + offset[:, None] - log_like_alpha)
    b0_alpha = np.sum(wa * b_mean, axis=0)
    alpha_post = w.sum(axis=0)
    alpha_mean = float(alpha_post @ alphas)
    b_all = float(np.sum(w * b_mean))
    return dict(
        draws=draws,
        ess=float(1.0 / np.sum(wd**2)),
        alpha_grid=alphas,
        alpha_posterior=alpha_post,
        alpha_mean=alpha_mean,
        alpha_std=float(np.sqrt(alpha_post @ (alphas - alpha_mean) ** 2)),
        b0_mean=b_all,
        b0_std=float(np.sqrt(np.sum(w * (b_var + b_mean**2)) - b_all**2)),
        best_chi2=float(chi2.min()),
        dof=max(len(y) - 2, 1),
        z_pivot=z_pivot,
        log_like_alpha=log_like_alpha,
        b0_alpha=b0_alpha,
        b0_alpha_var=np.sum(wa * (b_var + b_mean**2), axis=0) - b0_alpha**2,
        outliers=dict(
            z=(pops @ z / pops.sum(axis=1)).tolist(),
            snr=snr.tolist(),
            probability=(wd @ (f > 0)).tolist(),
            fraction=(wd @ f).tolist(),
            total=float(wd @ total),
        ),
    )
