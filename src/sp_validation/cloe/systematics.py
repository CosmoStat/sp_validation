"""Nuisance and systematic models for the CLOE JAX likelihood.

This module holds two families of systematic components:

- :class:`NzShiftModel`: realized-mean redshift shift and stretch (``delta_z``,
  ``stretch``) solved by safeguarded Newton/bisection with implicit
  differentiation, followed by Akima regridding onto the Limber redshift grid.
- :class:`AdditiveSystematic` and :class:`PsfLeakage`: composable data-vector
  systematics applied after the linear ``C_ell`` projection and multiplicative
  shear bias. Any :class:`AdditiveSystematic` passed to
  ``DataVector(..., systematics=(...))`` composes into :mod:`.theory` and
  :mod:`.likelihood` without editing either module; ``DataVector.from_sacc``
  wires :class:`PsfLeakage` via ``psf=True``.

JAX is imported lazily inside the evaluation methods so SACC loading and
template extraction stay JAX-free at import time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from scipy.integrate import simpson

from .. import sacc_io

#: SACC rho/tau data types used by the two-parameter (alpha, beta) PSF-leakage model.
PSF_RHO_TYPES = tuple(
    fmt.format(k=k) for k in (0, 1, 2) for fmt in (sacc_io.RHO_PLUS, sacc_io.RHO_MINUS)
)
PSF_TAU_TYPES = (
    sacc_io.TAU_PLUS.format(k=0),
    sacc_io.TAU_PLUS.format(k=2),
)
PSF_SHARED_PARAMETERS = ("psf_alpha", "psf_beta")


# --------------------------------------------------------------------------- #
# Additive data-vector systematics protocol and PSF leakage
# --------------------------------------------------------------------------- #
@runtime_checkable
class AdditiveSystematic(Protocol):
    """A systematic model that modifies a predicted data vector in JAX."""

    @property
    def extra_labels(self) -> list:
        """Labels for any auxiliary data points appended by this systematic."""
        ...

    def parameter_names(self, wl_bins: list[int], gc_bins: list[int]) -> set[str]:
        """Allowed parameter names consumed by this systematic."""
        ...

    def apply(self, vec, get_param, wl_bins: list[int]):
        """Return the updated predicted vector with this systematic applied."""
        ...


def _filter_grid(s, idx, grid):
    if grid is None:
        return np.asarray(idx, dtype=int)
    return np.array(
        [i for i in idx if s.data[i].tags.get("grid", grid) == grid], dtype=int
    )


def _read_rho_series(s, k: int, sign: str, grid):
    fmt = sacc_io.RHO_PLUS if sign == "plus" else sacc_io.RHO_MINUS
    dtype = fmt.format(k=k)
    idx = _filter_grid(
        s, s.indices(dtype, (sacc_io.PSF_TRACER, sacc_io.PSF_TRACER)), grid
    )
    if len(idx) == 0:
        raise ValueError(f"SACC is missing PSF template {dtype}")
    theta = np.array([s.data[i].tags["theta"] for i in idx], float)
    order = np.argsort(theta)
    return theta[order], s.mean[idx[order]]


@dataclass
class PsfLeakage:
    """Two-parameter ``(alpha, beta)`` PSF-leakage model for ``xi_pm`` and ``tau``.

    Adds ``xi_sys = alpha_i alpha_j rho_0 + beta_i beta_j rho_1 +
    (alpha_i beta_j + alpha_j beta_i) rho_2`` to cosmological ``xi_pm`` after
    multiplicative shear bias, and appends optional ``tau_0+``, ``tau_2+``
    predictions ``tau_0+ = alpha_i rho_0+ + beta_i rho_2+``,
    ``tau_2+ = alpha_i rho_2+ + beta_i rho_1+``.
    """

    xi_indices: np.ndarray
    xi_bin_a: np.ndarray
    xi_bin_b: np.ndarray
    xi_rho0: np.ndarray
    xi_rho1: np.ndarray
    xi_rho2: np.ndarray
    tau_bin: np.ndarray
    tau_rho_alpha: np.ndarray
    tau_rho_beta: np.ndarray
    tau_labels: list

    @property
    def extra_labels(self) -> list:
        return list(self.tau_labels)

    def parameter_names(self, wl_bins: list[int], gc_bins: list[int]) -> set[str]:
        return set(PSF_SHARED_PARAMETERS) | {
            f"psf_{k}_{i}" for k in ("alpha", "beta") for i in wl_bins
        }

    @classmethod
    def from_sacc(
        cls, s, xi_meta: list, wl_bins: list[int], grid: str | None
    ) -> tuple[PsfLeakage, np.ndarray]:
        """Extract ``rho_{0,1,2}`` templates and ``tau_{0,2}+`` SACC indices."""
        rho = {
            (k, sign): _read_rho_series(s, k, sign, grid)
            for k in (0, 1, 2)
            for sign in ("plus", "minus")
        }
        xi_indices, bin_a, bin_b, r0, r1, r2 = [], [], [], [], [], []
        for pos, (sign, a, b, th) in enumerate(xi_meta):
            xi_indices.append(pos)
            bin_a.append(a)
            bin_b.append(b)
            r0.append(np.interp(th, *rho[0, sign]))
            r1.append(np.interp(th, *rho[1, sign]))
            r2.append(np.interp(th, *rho[2, sign]))

        tau_idx, tau_bin, tau_a, tau_b, tau_labels = [], [], [], [], []
        tau_specs = [
            (sacc_io.TAU_PLUS.format(k=0), (0, "plus"), (2, "plus")),
            (sacc_io.TAU_PLUS.format(k=2), (2, "plus"), (1, "plus")),
        ]
        available = set(s.get_data_types())
        for dtype, ka, kb in tau_specs:
            if dtype not in available:
                continue
            for b in wl_bins:
                pair = (sacc_io.source_name(b), sacc_io.PSF_TRACER)
                idx = _filter_grid(s, s.indices(dtype, pair), grid)
                if len(idx) == 0:
                    continue
                th = np.array([s.data[i].tags["theta"] for i in idx], float)
                tau_idx.append(idx)
                tau_bin.extend([b] * len(idx))
                tau_a.append(np.interp(th, *rho[ka]))
                tau_b.append(np.interp(th, *rho[kb]))
                tau_labels.extend((f"{dtype}:L{b}", k) for k in range(len(idx)))

        tau_indices = np.concatenate(tau_idx) if tau_idx else np.array([], dtype=int)
        model = cls(
            xi_indices=np.asarray(xi_indices, dtype=int),
            xi_bin_a=np.asarray(bin_a, dtype=int),
            xi_bin_b=np.asarray(bin_b, dtype=int),
            xi_rho0=np.asarray(r0, float),
            xi_rho1=np.asarray(r1, float),
            xi_rho2=np.asarray(r2, float),
            tau_bin=np.asarray(tau_bin, dtype=int),
            tau_rho_alpha=np.concatenate(tau_a) if tau_a else np.array([], float),
            tau_rho_beta=np.concatenate(tau_b) if tau_b else np.array([], float),
            tau_labels=tau_labels,
        )
        return model, tau_indices

    def apply(self, vec, get_param, wl_bins: list[int]):
        """Add ``xi_sys`` to the ``xi_pm`` slots and append ``tau`` predictions."""
        import jax.numpy as jnp

        bin_pos = {b: i for i, b in enumerate(wl_bins)}
        xi_idx = jnp.asarray(self.xi_indices, dtype=int)
        xi_a = jnp.asarray([bin_pos[int(b)] for b in self.xi_bin_a], dtype=int)
        xi_b = jnp.asarray([bin_pos[int(b)] for b in self.xi_bin_b], dtype=int)
        shared_a = get_param("psf_alpha", 0.0)
        shared_b = get_param("psf_beta", 0.0)
        alpha = jnp.stack([get_param(f"psf_alpha_{b}", shared_a) for b in wl_bins])
        beta = jnp.stack([get_param(f"psf_beta_{b}", shared_b) for b in wl_bins])
        aa, ab = alpha[xi_a], alpha[xi_b]
        ba, bb = beta[xi_a], beta[xi_b]
        xi_sys = (
            aa * ab * jnp.asarray(self.xi_rho0, dtype=float)
            + ba * bb * jnp.asarray(self.xi_rho1, dtype=float)
            + (aa * bb + ab * ba) * jnp.asarray(self.xi_rho2, dtype=float)
        )
        vec = vec.at[xi_idx].add(xi_sys)
        if len(self.tau_bin):
            tau_b = jnp.asarray([bin_pos[int(b)] for b in self.tau_bin], dtype=int)
            tau = alpha[tau_b] * jnp.asarray(self.tau_rho_alpha, dtype=float) + beta[
                tau_b
            ] * jnp.asarray(self.tau_rho_beta, dtype=float)
            vec = jnp.concatenate([vec, tau])
        return vec


# --------------------------------------------------------------------------- #
# Redshift distribution shift/stretch + Akima regrid onto Limber grid
# --------------------------------------------------------------------------- #
def _scipy_simpson_weights(x: np.ndarray) -> np.ndarray:
    """Linear weight vector matching ``scipy.integrate.simpson`` on nodes ``x``."""
    eye = np.eye(len(x))
    return np.array([simpson(row, x=x) for row in eye])


def _akima_slopes(x, y):
    """Node slopes of SciPy's ``Akima1DInterpolator`` through ``(x, y)``."""
    import jax.numpy as jnp

    m = jnp.diff(y, axis=-1) / jnp.diff(x)
    left1 = 2.0 * m[..., :1] - m[..., 1:2]
    left0 = 2.0 * left1 - m[..., :1]
    right1 = 2.0 * m[..., -1:] - m[..., -2:-1]
    right2 = 2.0 * right1 - m[..., -1:]
    m = jnp.concatenate([left0, left1, m, right1, right2], axis=-1)
    dm = jnp.abs(jnp.diff(m, axis=-1))
    f1, f2 = dm[..., 2:], dm[..., :-2]
    f12 = f1 + f2
    defined = f12 > 1e-9 * jnp.max(f12, axis=-1, keepdims=True)
    safe = jnp.where(defined, f12, 1.0)
    return jnp.where(
        defined,
        (f1 * m[..., 1:-2] + f2 * m[..., 2:-1]) / safe,
        0.5 * (m[..., 3:] + m[..., :-3]),
    )


def _uniform_interp(x, xp, fp):
    """Linear interpolation on a uniform grid ``xp`` (zero outside)."""
    import jax.numpy as jnp

    step = (xp[-1] - xp[0]) / (len(xp) - 1)
    i = jnp.clip(jnp.floor((x - xp[0]) / step).astype(int) + 1, 1, len(xp) - 1)
    xp = jnp.asarray(xp)
    lo, hi = xp[i - 1], xp[i]
    f = fp[i - 1] + ((x - lo) / (hi - lo)) * (fp[i] - fp[i - 1])
    return jnp.where((x < xp[0]) | (x > xp[-1]), 0.0, f)


class NzShiftModel:
    """Realized-mean ``delta_z`` + ``stretch`` shift and Akima regrid onto ``z_limber``."""

    SHIFT_TOLERANCE = 1e-15

    def __init__(
        self,
        nz_names: list[str],
        nz_dict: dict[str, tuple[np.ndarray, np.ndarray]],
        z_limber: np.ndarray,
        *,
        newton_steps: int = 16,
        shift_bracket: float | None = None,
    ):
        self.nz_names = list(nz_names)
        grids = [np.asarray(nz_dict[t][0], float) for t in self.nz_names]
        z_n = grids[0]
        if not all(np.array_equal(g, z_n) for g in grids):
            raise ValueError("every n(z) must share one redshift grid")
        step = np.diff(z_n)
        if not np.allclose(step, step[0], rtol=0, atol=1e-9 * step[0]):
            raise ValueError("the n(z) grid must be uniform")
        self.z_n = z_n
        self.nz = np.stack([np.asarray(nz_dict[t][1], float) for t in self.nz_names])
        self._simpson_n = _scipy_simpson_weights(z_n)
        self.nz_mean = (self.nz @ (self._simpson_n * z_n)) / (self.nz @ self._simpson_n)
        self._source_z = np.r_[
            z_n[0] - (z_n[1] - z_n[0]), z_n, z_n[-1] + (z_n[-1] - z_n[-2])
        ]
        z = np.asarray(z_limber, float)
        self._regrid_inside = (z >= z_n[0]) & (z <= z_n[-1])
        self._regrid_i = np.clip(
            np.searchsorted(z_n, z, side="right") - 1, 0, len(z_n) - 2
        )
        self._regrid_s = z - z_n[self._regrid_i]
        self.newton_steps = int(newton_steps)
        self.shift_bracket = shift_bracket

    def _shifted_copy(self, nz, mean, shift, stretch):
        import jax.numpy as jnp

        z = self.z_n
        stretch = jnp.where(stretch > 0, stretch, 1.0)
        sample = mean + (z - mean - shift) / stretch
        source = jnp.concatenate([jnp.zeros(1), nz, jnp.zeros(1)])
        copy = _uniform_interp(sample, self._source_z, source) / stretch
        norm = jnp.dot(copy, self._simpson_n)
        copy = copy / jnp.where(norm > 0, norm, 1.0)
        return copy, jnp.dot(copy, self._simpson_n * z), norm

    def _solve_shift(self, excess, delta_z, span):
        import jax
        import jax.numpy as jnp

        def step(state):
            k, d, lo, hi, _ = state
            r, slope = jax.jvp(excess, (d,), (jnp.ones_like(d),))
            lo = jnp.where(r < 0, d, lo)
            hi = jnp.where(r > 0, d, hi)
            newton = d - r / jnp.where(slope > 0, slope, 1.0)
            inside = (slope > 0) & (newton > lo) & (newton < hi)
            done = jnp.abs(r) <= self.SHIFT_TOLERANCE
            d = jnp.where(done, d, jnp.where(inside, newton, 0.5 * (lo + hi)))
            return k + 1, d, lo, hi, done

        def going(state):
            k, _, _, _, done = state
            return (k < self.newton_steps) & ~done

        init = (
            0,
            delta_z * jnp.ones(()),
            delta_z - span,
            delta_z + span,
            jnp.array(False),
        )
        return jax.lax.while_loop(going, step, init)[1]

    def shift_one(self, nz, mean, delta_z, stretch):
        """Realized-mean shift + stretch of one normalized n(z); returns ``(n, residual)``."""
        import jax
        import jax.numpy as jnp

        span = (
            float(self.z_n[-1] - self.z_n[0]) + 1.0
            if self.shift_bracket is None
            else float(self.shift_bracket)
        )

        def excess(d, dz_val, st_val):
            _, realized, norm = self._shifted_copy(nz, mean, d, st_val)
            return jnp.where(norm > 0, realized - (mean + dz_val), jnp.sign(d))

        fixed = jax.lax.stop_gradient((delta_z, stretch))
        d = jax.lax.stop_gradient(
            self._solve_shift(lambda x: excess(x, *fixed), fixed[0], span)
        )
        r, slope = jax.jvp(
            lambda x: excess(x, delta_z, stretch), (d,), (jnp.ones_like(d),)
        )
        newton = -r / jax.lax.stop_gradient(jnp.where(slope > 0, slope, 1.0))
        d = d + (newton - jax.lax.stop_gradient(newton))
        copy, realized, norm = self._shifted_copy(nz, mean, d, stretch)
        residual = jnp.abs(realized - (mean + delta_z))
        return copy, jnp.where((norm > 0) & (stretch > 0), residual, jnp.inf)

    def evaluate(self, get_param):
        """Return ``(nz_on_limber_grid, max_shift_residual)``."""
        import jax
        import jax.numpy as jnp

        delta = jnp.stack(
            [get_param(f"delta_z_{t[0]}_{t[1:]}", 0.0) for t in self.nz_names]
        )
        stretch = jnp.stack(
            [get_param(f"stretch_{t[0]}_{t[1:]}", 1.0) for t in self.nz_names]
        )
        nz, residual = jax.vmap(self.shift_one)(
            jnp.asarray(self.nz), jnp.asarray(self.nz_mean), delta, stretch
        )
        x = self.z_n
        slopes = _akima_slopes(x, nz)
        i, s = self._regrid_i, self._regrid_s
        h = x[i + 1] - x[i]
        m = (nz[:, i + 1] - nz[:, i]) / h
        t0, t1 = slopes[:, i], slopes[:, i + 1]
        value = (
            nz[:, i]
            + t0 * s
            + (3.0 * m - 2.0 * t0 - t1) / h * s**2
            + (t0 + t1 - 2.0 * m) / h**2 * s**3
        )
        return jnp.where(self._regrid_inside, value, 0.0), jnp.max(residual)
