"""Gaussian likelihood, parameter space validation, batching, and box diagnostics."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from cloelib.cosmology.cosmopower_jax_cosmology import CP_EMULATOR_BOUNDS

from .data import DataVector
from .theory import DERIVED, CloeTheory, _is_conditional_parameter


def reads(data_vector: DataVector, name: str) -> bool:
    """Whether the theory of ``data_vector`` consumes parameter ``name``.

    Returns ``False`` only for known tracer/engine/IA/PSF parameters that do not
    apply to ``data_vector``; unknown or misspelled names return ``True`` so
    :class:`ParameterSpace` raises instead of silently dropping them.
    """
    _, allowed_loga = CloeTheory.parameter_spec(data_vector, s8_basis=False)
    _, allowed_s8 = CloeTheory.parameter_spec(data_vector, s8_basis=True)
    if name in (allowed_loga | allowed_s8):
        return True
    return not _is_conditional_parameter(name)


class ParameterSpace:
    """Validated split of sampled ``names`` and ``fixed`` values for a :class:`Likelihood`."""

    def __init__(
        self,
        names: list[str],
        fixed: dict[str, float],
        *,
        required: set[str],
        allowed: set[str],
    ):
        self.names = list(names)
        self.fixed = dict(fixed)
        if len(set(self.names)) != len(self.names):
            raise ValueError("repeated parameter names")
        unknown = sorted((set(self.names) | set(self.fixed)) - allowed)
        if unknown:
            raise ValueError(f"Likelihood does not evaluate {unknown}")
        if "m_nu" in self.names:
            raise ValueError(
                "m_nu cannot be sampled: the neutrino tables and emulator m_nu are fixed at build"
            )
        both = sorted(set(self.names) & set(self.fixed))
        if both:
            raise ValueError(f"{both} are both sampled and fixed")
        missing = sorted(
            n for n in required if n not in self.names and n not in self.fixed
        )
        if missing:
            raise ValueError(f"{missing} neither sampled nor fixed")
        self._index = {n: i for i, n in enumerate(self.names)}

    def array(self, values: dict[str, float]) -> np.ndarray:
        """Parameter array in :attr:`names` order from a mapping."""
        return np.array([values[n] for n in self.names], dtype=float)

    def getter(self, theta):
        """Return a ``get_param(name, default)`` closure over JAX vector ``theta``."""
        index = self._index
        fixed = self.fixed

        def get_param(name: str, default):
            if name in index:
                return theta[index[name]]
            return jnp.asarray(fixed.get(name, default), dtype=float)

        return get_param


class Likelihood:
    """Gaussian log-likelihood composing a :class:`~.data.DataVector`,
    :class:`~.theory.CloeTheory`, and :class:`ParameterSpace`.

    Supports sampling in either ``logA`` or ``S8`` basis (selected automatically
    from ``names`` / ``fixed``). In the ``S8`` basis, points whose mapped
    ``ln 10^10 A_s`` falls outside the CosmoPower-JAX training box are rejected
    (``loglike = -1e300``) by default via ``enforce_box``.
    """

    DERIVED = DERIVED

    def __init__(
        self,
        data_vector: DataVector,
        names: list[str],
        *,
        fixed: dict[str, float],
        enforce_box: bool | None = None,
        **theory_kw,
    ):
        s8_basis = "S8" in names or "S8" in fixed
        required, allowed = CloeTheory.parameter_spec(data_vector, s8_basis=s8_basis)
        self.space = ParameterSpace(names, fixed, required=required, allowed=allowed)
        self.vector = data_vector
        self.s8_basis = s8_basis
        self.enforce_box = s8_basis if enforce_box is None else bool(enforce_box)
        self.theory = CloeTheory(
            data_vector,
            s8_basis=s8_basis,
            m_nu=float(self.space.fixed["m_nu"]),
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

    def loglike(self, theta):
        chi2, valid, _ = self._chi2_with_status(theta)
        return jnp.where(valid, -0.5 * chi2, -1e300)

    def derived(self, theta):
        return self.theory.derived(self.space.getter(theta))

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
        def single(theta):
            chi2, valid, in_box = self._chi2_with_status(theta)
            return jnp.where(valid, -0.5 * chi2, -1e300), in_box

        return self._batched(single, chunk)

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
