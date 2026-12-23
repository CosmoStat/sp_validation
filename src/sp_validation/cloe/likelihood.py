"""Gaussian likelihood, parameter space validation, batching, and box diagnostics."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from cloelib.cosmology.cosmopower_jax_cosmology import CP_EMULATOR_BOUNDS

from .cosmology import Basis
from .data import DataVector
from .priors import GaussianTransform
from .theory import DERIVED, CloeTheory, _is_conditional_parameter


def reads(data_vector: DataVector, name: str) -> bool:
    """Whether the theory of ``data_vector`` consumes parameter ``name``.

    Returns ``False`` only for known tracer/engine/IA/PSF parameters that do not
    apply to ``data_vector``; unknown or misspelled names (and unit-Gaussian
    latent names) return ``True`` so :class:`ParameterSpace` validates them
    instead of silently dropping them.
    """
    _, allowed = CloeTheory.parameter_spec(data_vector)
    if name in allowed | Basis.all_names():
        return True
    return not _is_conditional_parameter(name)


class ParameterSpace:
    """Validated split of sampled ``names``, ``fixed`` values, and optional
    correlated prior ``transforms`` for a :class:`Likelihood`."""

    def __init__(
        self,
        names: list[str],
        fixed: dict[str, float],
        *,
        required: set[str],
        allowed: set[str],
        transforms: tuple[GaussianTransform, ...] = (),
    ):
        self.names = list(names)
        self.fixed = dict(fixed)
        self.transforms = tuple(transforms)
        if len(set(self.names)) != len(self.names):
            raise ValueError("repeated parameter names")

        produced: set[str] = set()
        latents: set[str] = set()
        for t in self.transforms:
            if not isinstance(t, GaussianTransform):
                raise TypeError(
                    f"transforms must contain GaussianTransform instances; got {type(t).__name__}"
                )
            dup_t = sorted(produced & set(t.parameters))
            if dup_t:
                raise ValueError(f"multiple transforms produce {dup_t}")
            dup_l = sorted(latents & set(t.latent))
            if dup_l:
                raise ValueError(f"multiple transforms share latent parameters {dup_l}")
            produced.update(t.parameters)
            latents.update(t.latent)

        unknown_targets = sorted(produced - allowed)
        if unknown_targets:
            raise ValueError(f"Likelihood does not evaluate {unknown_targets}")
        overlap_direct = sorted((set(self.names) | set(self.fixed)) & produced)
        if overlap_direct:
            raise ValueError(
                f"{overlap_direct} are produced by a transform and cannot be passed directly"
            )
        latent_collision = sorted(latents & (allowed - produced))
        if latent_collision:
            raise ValueError(
                f"latent parameter names collide with model parameters: {latent_collision}"
            )

        effective_allowed = (allowed - produced) | latents
        effective_required = (required - produced) | latents
        unknown = sorted((set(self.names) | set(self.fixed)) - effective_allowed)
        if unknown:
            raise ValueError(f"Likelihood does not evaluate {unknown}")
        both = sorted(set(self.names) & set(self.fixed))
        if both:
            raise ValueError(f"{both} are both sampled and fixed")
        missing = sorted(
            n for n in effective_required if n not in self.names and n not in self.fixed
        )
        if missing:
            raise ValueError(f"{missing} neither sampled nor fixed")
        self._index = {n: i for i, n in enumerate(self.names)}
        self.transformed_names = tuple(p for t in self.transforms for p in t.parameters)

    def array(self, values: dict[str, float]) -> np.ndarray:
        """Parameter array in :attr:`names` order from a mapping."""
        return np.array([values[n] for n in self.names], dtype=float)

    def resolve_transformed(self, theta) -> dict:
        """Evaluate every attached :class:`~.priors.GaussianTransform` at ``theta``."""
        if not self.transforms:
            return {}
        resolved = {}
        index = self._index
        fixed = self.fixed
        for t in self.transforms:
            u = jnp.stack(
                [
                    theta[index[n]]
                    if n in index
                    else jnp.asarray(fixed[n], dtype=float)
                    for n in t.latent
                ]
            )
            vals = t.forward(u)
            for i, name in enumerate(t.parameters):
                resolved[name] = vals[i]
        return resolved

    def getter(self, theta):
        """Return a ``get_param(name, default)`` closure over JAX vector ``theta``."""
        index = self._index
        fixed = self.fixed
        transformed = self.resolve_transformed(theta)

        def get_param(name: str, default):
            if name in transformed:
                return transformed[name]
            if name in index:
                return theta[index[name]]
            return jnp.asarray(fixed.get(name, default), dtype=float)

        return get_param


class Likelihood:
    """Gaussian log-likelihood composing a :class:`~.data.DataVector`,
    :class:`~.theory.CloeTheory`, and :class:`ParameterSpace`.

    The names given in ``names`` / ``fixed`` choose the cosmological basis
    (:class:`~.cosmology.Basis`: ``logA``, ``A_s_1e9`` or ``S8``; ``omch2`` or
    ``Omega_m``; ``w0``, ``wa``). Supports optional correlated Gaussian prior
    reparameterizations via ``transforms`` (:class:`~.priors.GaussianTransform`).
    In the ``S8`` basis, points whose mapped ``ln 10^10 A_s`` falls outside the
    CosmoPower-JAX training box are rejected (``loglike = -1e300``) by default
    via ``enforce_box``.

    With ``scaled_bias`` the log-likelihoods carry the Jacobian that makes flat
    priors on the galaxy biases flat in ``b1 sigma8`` and ``b2 sigma8^2``
    (:meth:`log_volume`); :meth:`chi2` never does.
    """

    DERIVED = DERIVED
    #: Power of sigma8 in the combination the data measure, per bias parameter.
    BIAS_POWERS = {"bias_": 1, "b2_": 2, "bs2_": 2, "b3nl_": 2}

    def __init__(
        self,
        data_vector: DataVector,
        names: list[str],
        *,
        fixed: dict[str, float],
        transforms: tuple[GaussianTransform, ...] = (),
        enforce_box: bool | None = None,
        scaled_bias: bool = False,
        **theory_kw,
    ):
        transforms = tuple(transforms)
        transformed_targets = {p for t in transforms for p in t.parameters}
        basis = Basis.from_names({*names, *fixed, *transformed_targets})
        required, allowed = CloeTheory.parameter_spec(data_vector, basis)
        self.space = ParameterSpace(
            names, fixed, required=required, allowed=allowed, transforms=transforms
        )
        self.vector = data_vector
        self.transforms = self.space.transforms
        self.derived_names = DERIVED + self.space.transformed_names
        self.s8_basis = basis.amplitude == "S8"
        self.enforce_box = self.s8_basis if enforce_box is None else bool(enforce_box)
        self.sigma8_power = scaled_bias * sum(
            power
            for name in names
            for prefix, power in self.BIAS_POWERS.items()
            if name.startswith(prefix)
        )
        self.theory = CloeTheory(
            data_vector,
            basis=basis,
            m_nu=self.space.fixed.get("m_nu"),
            **theory_kw,
        )
        self.data = np.asarray(data_vector.data, float)
        self.cov = np.asarray(data_vector.cov, float)
        self.icov = np.asarray(data_vector.icov, float)
        self._jit_chi2 = jax.jit(self._chi2_with_status)

    @property
    def names(self) -> list[str]:
        return self.space.names

    @property
    def fixed(self) -> dict[str, float]:
        return self.space.fixed

    @property
    def labels(self) -> list:
        return self.vector.labels

    def params(self, values: dict[str, float]) -> np.ndarray:
        """Parameter array in :attr:`names` order from a dict."""
        return self.space.array(values)

    def cosmology(self, theta) -> dict:
        """Resolved cosmology dict (with ``logA``) at ``theta``."""
        return self.theory.cosmology(self.space.getter(theta))

    def spectra(self, theta, *, lnp=None):
        """``(C_ell_nodes, status)`` at ``theta``."""
        return self.theory.spectra(self.space.getter(theta), lnp=lnp)

    def model(self, theta):
        """Predicted kept data vector (plus attached systematics) in :attr:`labels` order."""
        return self.theory.predict_vector(self.space.getter(theta))[0]

    def _chi2_with_status(self, theta):
        vec, status = self.theory.predict_vector(self.space.getter(theta))
        delta = vec - self.data
        chi2 = delta @ (self.icov @ delta)
        valid = (status["residual"] < 1e-9) & jnp.isfinite(chi2)
        if self.enforce_box:
            valid = valid & status["in_box"]
        return chi2, valid, status["in_box"]

    def chi2(self, theta):
        return self._jit_chi2(jnp.asarray(theta, dtype=float))[0]

    def log_volume(self, theta):
        """``sigma8_power * ln sigma8``: ln of the prior density in the sampled
        biases of a prior flat in ``b1 sigma8`` and ``b2 sigma8^2``. The data fix
        those products, so with priors flat in the biases themselves the room each
        one has grows as sigma8 falls, and the posterior drifts to low sigma8."""
        if not self.sigma8_power:
            return 0.0
        return self.sigma8_power * jnp.log(self.derived(theta)[0])

    def _loglike_with_box(self, theta):
        def _chi2_only(t):
            chi2, valid, in_box = self._chi2_with_status(t)
            return chi2, (valid, in_box)

        @jax.custom_vjp
        def _eval(t):
            chi2, (valid, in_box) = _chi2_only(t)
            return jnp.where(valid, -0.5 * chi2, -1e300), in_box

        def _fwd(t):
            chi2, vjp_fn, (valid, in_box) = jax.vjp(_chi2_only, t, has_aux=True)
            return (jnp.where(valid, -0.5 * chi2, -1e300), in_box), (valid, vjp_fn)

        def _bwd(res, g):
            valid, vjp_fn = res
            g_ll, _ = g
            (g_t,) = vjp_fn(-0.5 * jnp.where(valid, g_ll, 0.0))
            return (jnp.where(valid, g_t, 0.0),)

        _eval.defvjp(_fwd, _bwd)
        value, in_box = _eval(theta)
        if self.sigma8_power:
            value = jnp.where(value > -1e299, value + self.log_volume(theta), value)
        return value, in_box

    def loglike(self, theta):
        return self._loglike_with_box(theta)[0]

    def derived(self, theta):
        get_param = self.space.getter(theta)
        base = self.theory.derived(get_param)
        if not self.space.transformed_names:
            return base
        extra = jnp.stack([get_param(n, np.nan) for n in self.space.transformed_names])
        return jnp.concatenate([base, extra])

    def fill(self, theta) -> np.ndarray:
        """Set :attr:`data` to the model at ``theta`` (noiseless Rung-1 check)."""
        self.data = np.asarray(jax.jit(self.model)(jnp.asarray(theta, float)))
        self._jit_chi2 = jax.jit(self._chi2_with_status)
        return self.data

    @staticmethod
    def _batched(single, chunk: int | None):
        vectorized = jax.vmap(single)
        if chunk is None:
            return jax.jit(vectorized)

        @jax.jit
        def chunked(thetas):
            n = thetas.shape[0]
            pad = (-n) % chunk
            padded = jnp.concatenate([thetas, jnp.repeat(thetas[-1:], pad, axis=0)])
            out = jax.lax.map(vectorized, padded.reshape(-1, chunk, thetas.shape[1]))
            return jax.tree_util.tree_map(
                lambda o: o.reshape((-1,) + o.shape[2:])[:n], out
            )

        return chunked

    def batched_loglike(self, *, chunk: int | None = None):
        return self._batched(self._loglike_with_box, chunk)

    def batched_derived(self, *, chunk: int | None = None):
        return self._batched(self.derived, chunk)


def box_edge_fraction(
    likelihood: Likelihood, samples, weights=None, margin: float = 0.05
) -> float:
    """Weighted fraction of posterior ``samples`` within ``margin`` of the
    CosmoPower-JAX ``ln 10^10 A_s`` training-box edges ``[1.61, 5.0]`` (or outside)."""
    if isinstance(samples, dict):
        theta = jnp.stack(
            [jnp.asarray(samples[n], float) for n in likelihood.names], axis=-1
        )
    else:
        theta = jnp.asarray(samples, float)
    log_a = np.asarray(
        jax.jit(jax.vmap(lambda x: likelihood.cosmology(x)["logA"]))(theta)
    )
    lo, hi = CP_EMULATOR_BOUNDS["lnAs"]
    near = (log_a <= lo + float(margin)) | (log_a >= hi - float(margin))
    if weights is None:
        return float(np.mean(near))
    w = np.asarray(weights, float)
    return float(np.sum(w * near) / np.sum(w))
