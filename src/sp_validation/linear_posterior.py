"""The posterior of a model linearised about one point.

``t(theta) = t0 + J (theta - theta0)`` with a Gaussian likelihood and Gaussian or
flat priors is a Gaussian truncated to the prior box. That splits a constraint
into the part the data and Gaussian priors set (:meth:`LinearPosterior.mean`,
:meth:`~LinearPosterior.best_fit`, :meth:`~LinearPosterior.profile`) and the part
the box adds (:meth:`~LinearPosterior.sample`), at milliseconds to seconds each:
cheap enough for scale-cut searches (:mod:`sp_validation.scale_cuts`) and for the
false-alarm rate of consistency tests (:mod:`sp_validation.consistency`).

What it leaves out is the model's curvature; :func:`gauss_newton` finds the best
fit of the full model, and a chain settles anything that decides.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import lsq_linear

from .cloe.priors import prior_box, prior_gaussian


def precision(cov, templates=None):
    """Inverse of ``cov`` with the amplitudes of ``templates`` (columns, over the
    same points) marginalised under a flat prior: the directions they span carry
    no information."""
    ci = np.linalg.inv(np.asarray(cov, float))
    ci = 0.5 * (ci + ci.T)
    if templates is None or not np.any(templates):
        return ci
    u = np.asarray(templates, float)
    u = u[:, np.any(u != 0, axis=0)]
    cu = ci @ u
    out = ci - cu @ np.linalg.pinv(u.T @ cu, rcond=1e-10, hermitian=True) @ cu.T
    return 0.5 * (out + out.T)


def marginalised(vector):
    """The shapes the likelihood of ``vector`` (:class:`sp_validation.cloe.data.
    DataVector`) marginalises analytically, one per column: the point mass of
    gamma_t and constants in w(theta) in real space, constants in harmonic spectra. ``None`` without any."""
    shapes = [
        t
        for t in (
            getattr(vector, "point_mass_templates", None),
            getattr(vector, "white_templates", None),
        )
        if t is not None and t.size
    ]
    return np.hstack(shapes) if shapes else None


def truncated_gaussian(mean, cov, lo, hi, n, rng, *, burn=100, thin=2, walkers=64):
    """``n`` draws from the Gaussian (``mean``, ``cov``) truncated to ``[lo, hi]``.

    Exact Hamiltonian Monte Carlo (Pakman & Paninski, arXiv:1208.4118): whitened
    trajectories are arcs that reflect off the walls, so nothing is rejected
    however little of the Gaussian lies inside the box.
    """
    mean, lo, hi = (np.asarray(v, float) for v in (mean, lo, hi))
    chol = np.linalg.cholesky(np.asarray(cov, float))
    d = len(mean)
    low, high = np.isfinite(lo), np.isfinite(hi)
    if np.any(lo >= hi):
        raise ValueError("the box is empty: lo >= hi")
    walls = np.vstack([chol[low], -chol[high]])
    gap = np.concatenate([(mean - lo)[low], (hi - mean)[high]])
    norm2 = np.sum(walls**2, axis=1)
    pad = np.where(low & high, 0.02 * (hi - lo), 0.0)
    start = np.clip(mean, lo + pad, hi - pad)
    z = np.tile(np.linalg.solve(chol, start - mean), (walkers, 1))
    out = []
    per_walker = -(-n // walkers)
    for it in range(burn + per_walker * thin):
        v = rng.standard_normal((walkers, d))
        left = np.full(walkers, np.pi / 2)
        while len(gap) and np.any(left > 0):
            a, b = v @ walls.T, z @ walls.T
            amp = np.hypot(a, b)
            # a wall is left at the root where its distance is falling
            with np.errstate(divide="ignore", invalid="ignore"):
                hit = np.mod(np.arctan2(a, b) + np.arccos(-gap / amp), 2 * np.pi)
            hit = np.where(amp > np.abs(gap), hit, np.inf)
            j = np.argmin(hit, axis=1)
            first = hit[np.arange(walkers), j]
            t = np.minimum(first, left)
            s, c = np.sin(t)[:, None], np.cos(t)[:, None]
            z, v = v * s + z * c, v * c - z * s
            bounce = first < left
            w = walls[j]
            v -= (2 * bounce * np.sum(w * v, axis=1) / norm2[j])[:, None] * w
            left = np.where(bounce, left - t, 0.0)
        if not len(gap):
            z = v
        if it >= burn and (it - burn) % thin == 0:
            out.append(mean + z @ chol.T)
    return np.clip(np.concatenate(out)[:n], lo, hi)


@dataclass(frozen=True)
class LinearModel:
    """A model linearised about ``theta0``, with its priors.

    ``lo``/``hi`` are the prior box (infinite where open); ``prior_mean`` and
    ``prior_sd`` the Gaussian priors (``prior_sd`` infinite where flat).
    ``derived0``/``derived_jacobian`` linearise the parameters quoted (S8, Omega_m).
    """

    names: tuple[str, ...]
    theta0: np.ndarray
    model0: np.ndarray
    jacobian: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    prior_mean: np.ndarray
    prior_sd: np.ndarray
    derived_names: tuple[str, ...]
    derived0: np.ndarray
    derived_jacobian: np.ndarray

    def predict(self, theta):
        """Data vectors at parameter rows ``theta``."""
        return self.model0 + (np.asarray(theta) - self.theta0) @ self.jacobian.T

    def derived(self, theta):
        """Derived parameters at rows ``theta``, one column per :attr:`derived_names`."""
        return self.derived0 + (np.asarray(theta) - self.theta0) @ (
            self.derived_jacobian.T
        )

    @classmethod
    def from_likelihood(cls, likelihood, priors, theta0, *, dz_step=5e-3):
        """Linearise a :class:`sp_validation.cloe.Likelihood` at ``theta0`` (a
        mapping), with ``priors`` in the recipe's form
        (:func:`~sp_validation.cloe.priors.prior_box`)."""
        import jax
        import jax.numpy as jnp

        names = tuple(likelihood.names)
        x = jnp.asarray([float(theta0[n]) for n in names])
        box = np.array([prior_box(priors[n]) for n in names])
        gauss = np.array([prior_gaussian(priors[n]) for n in names])
        return cls(
            names,
            np.asarray(x),
            np.asarray(jax.jit(likelihood.model)(x)),
            model_jacobian(likelihood.model, x, names, dz_step=dz_step),
            box[:, 0],
            box[:, 1],
            gauss[:, 0],
            gauss[:, 1],
            tuple(likelihood.derived_names),
            np.asarray(jax.jit(likelihood.derived)(x)),
            np.asarray(jax.jit(jax.jacobian(likelihood.derived))(x)),
        )


def model_jacobian(model, theta, names, *, dz_step=5e-3):
    """Jacobian of ``model`` at ``theta``. Redshift shifts and stretches
    are differenced over ``dz_step``: the moved n(z) is interpolated linearly, so its
    derivative where nothing moves is one-sided."""
    import jax

    jit = jax.jit(model)
    jac = np.array(jax.jit(jax.jacfwd(model))(theta), float)
    if dz_step:
        for k, name in enumerate(names):
            if name.startswith(("delta_z_", "stretch_")):
                up, down = theta.at[k].add(dz_step), theta.at[k].add(-dz_step)
                jac[:, k] = (np.asarray(jit(up)) - np.asarray(jit(down))) / (
                    2 * dz_step
                )
    return jac


@dataclass
class LinearPosterior:
    """The posterior of :class:`LinearModel` ``model`` given data on the points
    ``rows`` (a mask or indices of the model's points; default all).

    ``cov`` covers all the model's points. ``templates`` are data-vector shapes,
    one per column over the same points, whose amplitudes are marginalised under
    a flat prior (the point mass of gamma_t). Every method takes a full data
    vector and reads only ``rows``.
    """

    model: LinearModel
    cov: np.ndarray
    rows: np.ndarray | None = None
    templates: np.ndarray | None = None
    icov: np.ndarray = field(init=False)
    param_cov: np.ndarray = field(init=False)

    def __post_init__(self):
        n = len(self.model.model0)
        rows = np.arange(n) if self.rows is None else np.asarray(self.rows)
        self.rows = np.flatnonzero(rows) if rows.dtype == bool else rows
        self.icov = precision(
            np.asarray(self.cov)[np.ix_(self.rows, self.rows)],
            None if self.templates is None else self.templates[self.rows],
        )
        jac = self.model.jacobian[self.rows]
        prior = np.diag(self.model.prior_sd**-2.0)
        self._gain = jac.T @ self.icov
        fisher = self._gain @ jac + prior
        # A flat parameter the kept points barely read (a cut lens bin's bias) has no
        # width of its own: a Gaussian thirty boxes wide, flat inside the box, keeps
        # the matrix invertible.
        flat = np.isinf(self.model.prior_sd)
        width = np.where(flat, self.model.hi - self.model.lo, np.inf)
        if np.any((np.diag(fisher) == 0) & np.isinf(width)):
            raise ValueError("a parameter is unconstrained by data and prior")
        fisher[np.diag_indices_from(fisher)] += 1e-3 / width**2
        scale = np.sqrt(np.diag(fisher))
        self.param_cov = np.linalg.inv(fisher / np.outer(scale, scale)) / np.outer(
            scale, scale
        )
        self.param_cov = 0.5 * (self.param_cov + self.param_cov.T)
        self.fisher = fisher

    def mean(self, data):
        """Posterior mean with the box removed; it is also the unbounded best fit."""
        m = self.model
        r = np.asarray(data)[self.rows] - m.model0[self.rows]
        pull = np.where(np.isfinite(m.prior_sd), (m.prior_mean - m.theta0), 0.0)
        return m.theta0 + self.param_cov @ (self._gain @ r + pull * m.prior_sd**-2.0)

    def sample(self, data, n=20000, rng=None, **kw):
        """``n`` draws from the posterior inside the prior box.

        Flat parameters get a Gaussian about the box's centre three boxes wide, flat
        inside it to 1%: a trajectory in a direction the data do not read otherwise
        crosses the box hundreds of times per draw.
        """
        rng = np.random.default_rng(rng)
        lo, hi = self.model.lo, self.model.hi
        boxed = np.isfinite(lo) & np.isfinite(hi) & np.isinf(self.model.prior_sd)
        weight, centre = np.zeros(len(lo)), np.zeros(len(lo))
        weight[boxed] = 0.1 / (hi[boxed] - lo[boxed]) ** 2
        centre[boxed] = 0.5 * (lo[boxed] + hi[boxed])
        fisher = self.fisher + np.diag(weight)
        scale = np.sqrt(np.diag(fisher))
        cov = np.linalg.inv(fisher / np.outer(scale, scale)) / np.outer(scale, scale)
        mean = cov @ (self.fisher @ self.mean(data) + weight * centre)
        return truncated_gaussian(mean, 0.5 * (cov + cov.T), lo, hi, n, rng, **kw)

    def chi2(self, data, theta, *, priors=True):
        """chi^2 of ``data`` at rows ``theta``, with the Gaussian priors' terms."""
        theta = np.atleast_2d(theta)
        r = np.asarray(data)[self.rows] - self.model.predict(theta)[:, self.rows]
        out = np.einsum("ij,jk,ik->i", r, self.icov, r)
        if priors:
            out += np.sum(
                ((theta - self.model.prior_mean) / self.model.prior_sd) ** 2, axis=1
            )
        return out

    def best_fit(self, data, fixed=None):
        """The maximum of the posterior inside the box, and its chi^2. ``fixed``
        ``(name, value)`` holds one derived parameter at a value."""
        m = self.model
        mean = self.mean(data)
        root = np.linalg.cholesky(self.fisher).T
        a, b = root, root @ mean
        if fixed is not None:
            i = m.derived_names.index(fixed[0])
            row = m.derived_jacobian[i]
            weight = 1e4 / np.sqrt(row @ self.param_cov @ row)
            target = fixed[1] - m.derived0[i] + row @ m.theta0
            a = np.vstack([a, weight * row])
            b = np.append(b, weight * target)
        # columns in units of the posterior width, so lsq_linear sees one scale
        sd = np.sqrt(np.diag(self.param_cov))
        fit = lsq_linear(
            a * sd, b, bounds=(m.lo / sd, m.hi / sd), method="bvls", tol=1e-12
        )
        theta = np.clip(fit.x * sd, m.lo, m.hi)
        return theta, float(self.chi2(data, theta)[0])

    def profile(self, data, name, n_sigma=3.0, points=25):
        """The profile of derived parameter ``name``: its best fit, the interval
        with Delta chi^2 < 1, and the profile itself. The box bounds it but its
        volume does not enter."""
        m = self.model
        theta, chi2 = self.best_fit(data)
        i = m.derived_names.index(name)
        best = float(m.derived(theta)[i])
        row = m.derived_jacobian[i]
        sd = float(np.sqrt(row @ self.param_cov @ row))
        grid = best + sd * np.linspace(-n_sigma, n_sigma, points)
        dchi2 = np.array([self.best_fit(data, (name, v))[1] for v in grid]) - chi2
        inside = [np.interp(1.0, dchi2[points // 2 :], grid[points // 2 :])]
        inside.insert(
            0, np.interp(1.0, dchi2[points // 2 :: -1], grid[points // 2 :: -1])
        )
        return {
            "best": best,
            "interval": tuple(map(float, inside)),
            "grid": grid,
            "dchi2": dchi2,
        }


def gauss_newton(likelihood, priors, start, *, steps=30, tol=1e-4):
    """The best fit of the full model of a :class:`sp_validation.cloe.Likelihood`
    inside its prior box: repeated linearisation from ``start`` (a mapping), each
    step shortened until chi^2 falls. Returns the parameters and their chi^2."""
    import jax.numpy as jnp

    names = list(likelihood.names)
    current = {n: float(start[n]) for n in names}
    data, cov = np.asarray(likelihood.data), np.asarray(likelihood.cov)

    def chi2(values):
        x = jnp.asarray([values[n] for n in names])
        gauss = np.array([prior_gaussian(priors[n]) for n in names])
        return float(likelihood.chi2(x)) + float(
            np.sum(((np.asarray(x) - gauss[:, 0]) / gauss[:, 1]) ** 2)
        )

    value = chi2(current)
    for _ in range(steps):
        lin = LinearModel.from_likelihood(likelihood, priors, current)
        shapes = marginalised(likelihood.vector)
        target, _ = LinearPosterior(lin, cov, templates=shapes).best_fit(data)
        step, length = target - lin.theta0, 1.0
        while length > 1e-3:
            trial = dict(zip(names, lin.theta0 + length * step))
            new = chi2(trial)
            if new < value:
                break
            length /= 2
        else:
            break
        gain, value, current = value - new, new, trial
        if gain < tol:
            break
    return current, value
