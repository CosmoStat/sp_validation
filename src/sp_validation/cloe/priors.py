"""Correlated Gaussian prior reparameterizations for the CLOE JAX likelihood.

Samplers such as ``nautilus`` (and ``cloerun``'s 1-D prior specs) draw
independent marginals. :class:`GaussianTransform` maps independent standard
normal (unit-Gaussian) latent parameters ``u ~ N(0, I)`` to correlated physical
parameters ``x = mean + L @ u``, where ``L = cholesky(cov)`` satisfies
``L @ L.T == cov``.

Pure NumPy/SciPy at import time (no JAX).
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular

_DICT_KEYS = frozenset({"parameters", "mean", "cov", "latent"})

#: LEGACY / OUTDATED narrow LSx GGL + ACT/Planck kSZ + CIB-deprojected tSZ prior on
#: HMCode-2020 ``log10(T_AGN / K)`` (``7.70 +/- 0.12`` dex, truncated to ``[7.3, 8.5]``).
#: Superseded by :data:`WIDE_GAS_BARYON_PRIOR` (``7.85 +/- 0.25`` dex) after public
#: gas-probe comparisons showed larger inter-probe spread; kept loadable for
#: reproducibility and historical comparisons.
LSX_BARYON_PRIOR: dict[str, object] = {
    "dist": "truncnorm",
    "a": (7.3 - 7.70) / 0.12,
    "b": (8.5 - 7.70) / 0.12,
    "loc": 7.70,
    "scale": 0.12,
}

#: Recommended wide gas-feedback variant on HMCode-2020 ``log10(T_AGN / K)``
#: (``7.85 +/- 0.25`` dex, truncated strictly to the CosmoPower-JAX emulator box
#: ``[7.3, 8.5]``), bracketing public kSZ, tSZ, X-ray, and DES Y6 / LSx gas
#: measurements (pando ``ocarina/coordinator-lensing/unions-3x2pt-gas-prior-choice``).
WIDE_GAS_BARYON_PRIOR: dict[str, object] = {
    "dist": "truncnorm",
    "a": (7.3 - 7.85) / 0.25,
    "b": (8.5 - 7.85) / 0.25,
    "loc": 7.85,
    "scale": 0.25,
}

#: Pre-registered selectable HMCode-2020 baryon-feedback prior presets.
BARYON_PRIOR_PRESETS: dict[str, dict[str, object]] = {
    "uninformative": {"dist": "flat", "min": 7.3, "max": 8.5},
    "wide_gas": dict(WIDE_GAS_BARYON_PRIOR),
    # Legacy / outdated narrow prior (7.70 +/- 0.12); kept loadable beside wide_gas.
    "lsx_ggl_ksz_tsz": dict(LSX_BARYON_PRIOR),
    "lsx_ggl_ksz_tsz_legacy": dict(LSX_BARYON_PRIOR),
}


def prior_box(prior):
    """The hard edges of a recipe prior (infinite where it has none). ``flat`` has
    ``min`` and ``max``; ``truncnorm`` has ``a`` and ``b`` in units of ``scale`` from
    ``loc``, as scipy defines them; ``norm`` may have ``min`` and ``max``."""
    if prior["dist"] == "flat":
        return float(prior["min"]), float(prior["max"])
    if prior["dist"] == "truncnorm":
        loc, scale = float(prior["loc"]), float(prior["scale"])
        return loc + float(prior["a"]) * scale, loc + float(prior["b"]) * scale
    if prior["dist"] == "norm":
        return float(prior.get("min", -np.inf)), float(prior.get("max", np.inf))
    raise ValueError(f"unknown prior {prior['dist']!r}")


def prior_gaussian(prior):
    """The mean and width of the Gaussian inside a recipe prior's edges (width
    infinite if flat)."""
    prior_box(prior)  # rejects what it does not know
    if prior["dist"] == "flat":
        return 0.0, np.inf
    return float(prior["loc"]), float(prior["scale"])


def prior_moments(prior):
    """The mean and standard deviation of a recipe prior, edges included: the
    Gaussian that stands for it in a Fisher matrix."""
    from scipy.stats import truncnorm

    lo, hi = prior_box(prior)
    loc, scale = prior_gaussian(prior)
    if np.isinf(scale):
        return 0.5 * (lo + hi), (hi - lo) / 12**0.5
    if np.isinf(lo) and np.isinf(hi):
        return loc, scale
    d = truncnorm((lo - loc) / scale, (hi - loc) / scale, loc=loc, scale=scale)
    return float(d.mean()), float(d.std())


class GaussianTransform:
    """Affine map from unit-Gaussian latent variables ``u ~ N(0, I)`` to
    correlated physical parameters ``x = mean + L @ u`` with ``L @ L.T = cov``.

    Parameters
    ----------
    parameters : sequence of str
        Physical parameter names produced by this transform, e.g.
        ``("psf_alpha_0", "psf_beta_0", "psf_eta_0")``.
    mean : array_like
        Prior mean vector of shape ``(d,)``.
    cov : array_like
        Symmetric positive-definite prior covariance matrix of shape ``(d, d)``.
    latent : sequence of str, optional
        Names of the unit-Gaussian latent variables sampled from ``N(0, 1)``.
        Defaults to ``tuple(f"{p}_u" for p in parameters)``.
    """

    def __init__(
        self,
        parameters,
        mean,
        cov,
        *,
        latent=None,
    ):
        self.parameters = tuple(parameters)
        if not self.parameters:
            raise ValueError("GaussianTransform requires at least one parameter")
        if len(set(self.parameters)) != len(self.parameters):
            raise ValueError(f"repeated target parameter names: {self.parameters}")

        d = len(self.parameters)
        self.latent = (
            tuple(f"{p}_u" for p in self.parameters)
            if latent is None
            else tuple(latent)
        )
        if len(self.latent) != d:
            raise ValueError(
                f"latent length ({len(self.latent)}) must match parameters length ({d})"
            )
        if len(set(self.latent)) != d:
            raise ValueError(f"repeated latent parameter names: {self.latent}")

        mean_arr = np.asarray(mean, dtype=float)
        if mean_arr.shape != (d,):
            raise ValueError(f"mean must have shape ({d},); got {mean_arr.shape}")
        if not np.all(np.isfinite(mean_arr)):
            raise ValueError("mean must be finite")

        cov_arr = np.asarray(cov, dtype=float)
        if cov_arr.shape != (d, d):
            raise ValueError(f"cov must have shape ({d}, {d}); got {cov_arr.shape}")
        if not np.all(np.isfinite(cov_arr)):
            raise ValueError("cov must be finite")
        if not np.allclose(cov_arr, cov_arr.T, rtol=1e-8, atol=1e-15):
            raise ValueError("cov must be symmetric")
        cov_arr = 0.5 * (cov_arr + cov_arr.T)
        try:
            chol = np.linalg.cholesky(cov_arr)
        except np.linalg.LinAlgError as exc:
            raise ValueError("cov must be symmetric positive definite") from exc

        self.mean = mean_arr
        self.cov = cov_arr
        self.cholesky = chol

    def forward(self, u):
        """Map unit-Gaussian vector(s) ``u`` of shape ``(..., d)`` to ``mean + L @ u``.

        Works on both NumPy arrays and JAX arrays inside ``jax.jit`` / ``jax.grad``.
        """
        return self.mean + u @ self.cholesky.T

    def inverse(self, x) -> np.ndarray:
        """Map physical vector(s) ``x`` of shape ``(..., d)`` to ``L^{-1} (x - mean)``."""
        diff = np.asarray(x, dtype=float) - self.mean
        if diff.shape[-1] != len(self.parameters):
            raise ValueError(
                f"last axis must have length {len(self.parameters)}; got {diff.shape}"
            )
        flat = diff.reshape(-1, len(self.parameters))
        out = solve_triangular(self.cholesky, flat.T, lower=True).T
        return out.reshape(diff.shape)

    def marginalize(self, keep_indices) -> GaussianTransform:
        """Return the marginal transform over ``keep_indices`` of :attr:`parameters`."""
        idx = [int(i) for i in keep_indices]
        return GaussianTransform(
            tuple(self.parameters[i] for i in idx),
            self.mean[idx],
            self.cov[np.ix_(idx, idx)],
            latent=tuple(self.latent[i] for i in idx),
        )

    @classmethod
    def from_samples(
        cls,
        parameters,
        samples,
        *,
        weights=None,
        latent=None,
    ) -> GaussianTransform:
        """Estimate ``(mean, cov)`` from ``(n_samples, d)`` parameter draws."""
        params = tuple(parameters)
        arr = np.asarray(samples, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != len(params):
            raise ValueError(
                f"samples must have shape (n_samples, {len(params)}); got {arr.shape}"
            )
        if arr.shape[0] <= len(params):
            raise ValueError(
                f"need more samples ({arr.shape[0]}) than parameters ({len(params)})"
            )
        if weights is None:
            mean = np.mean(arr, axis=0)
            cov = np.atleast_2d(np.cov(arr, rowvar=False, ddof=1))
        else:
            w = np.asarray(weights, dtype=float)
            if w.shape != (arr.shape[0],) or np.any(w < 0) or not np.sum(w) > 0:
                raise ValueError("weights must be non-negative 1-D with positive sum")
            mean = np.average(arr, axis=0, weights=w)
            cov = np.atleast_2d(np.cov(arr, rowvar=False, aweights=w))
        return cls(params, mean, cov, latent=latent)

    @classmethod
    def from_dict(cls, spec: dict) -> GaussianTransform:
        """Build a :class:`GaussianTransform` from a YAML/JSON mapping."""
        unknown = sorted(set(spec) - _DICT_KEYS)
        if unknown:
            raise ValueError(f"unknown GaussianTransform keys: {unknown}")
        missing = sorted({"parameters", "mean", "cov"} - set(spec))
        if missing:
            raise ValueError(f"GaussianTransform config is missing {missing}")
        return cls(
            spec["parameters"],
            spec["mean"],
            spec["cov"],
            latent=spec.get("latent"),
        )
