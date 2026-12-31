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

import re
import warnings
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from scipy.integrate import simpson
from scipy.linalg import block_diag, cho_factor, cho_solve

from .. import sacc_io
from .priors import GaussianTransform

#: SACC rho/tau data types for the two-parameter (alpha, beta) and
#: three-parameter (alpha, beta, eta) PSF-leakage models.
PSF_RHO_TYPES_2P = tuple(
    fmt.format(k=k) for k in (0, 1, 2) for fmt in (sacc_io.RHO_PLUS, sacc_io.RHO_MINUS)
)
PSF_RHO_TYPES = tuple(
    fmt.format(k=k) for k in range(6) for fmt in (sacc_io.RHO_PLUS, sacc_io.RHO_MINUS)
)
PSF_TAU_TYPES_2P = (
    sacc_io.TAU_PLUS.format(k=0),
    sacc_io.TAU_PLUS.format(k=2),
)
PSF_TAU_TYPES = (
    sacc_io.TAU_PLUS.format(k=0),
    sacc_io.TAU_PLUS.format(k=2),
    sacc_io.TAU_PLUS.format(k=5),
)
PSF_SHARED_PARAMETERS = ("psf_alpha", "psf_beta", "psf_eta")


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


def _gls_gaussian(design: np.ndarray, y: np.ndarray, cov: np.ndarray):
    """Exact GLS posterior ``(mean, cov)`` for linear model ``y = design @ theta + eps``."""
    scale = np.sqrt(np.diag(cov))
    if not np.all(scale > 0):
        raise ValueError("tau covariance diagonal must be strictly positive")
    corr = cov / np.outer(scale, scale)
    corr = 0.5 * (corr + corr.T)
    fac = cho_factor(corr)
    cinv_r = cho_solve(fac, design / scale[:, None]) / scale[:, None]
    cinv_y = cho_solve(fac, y / scale) / scale
    precision = design.T @ cinv_r
    precision = 0.5 * (precision + precision.T)
    pfac = cho_factor(precision)
    param_cov = cho_solve(pfac, np.eye(design.shape[1]))
    param_cov = 0.5 * (param_cov + param_cov.T)
    param_mean = cho_solve(pfac, design.T @ cinv_y)
    return param_mean, param_cov


def _psf_param_names(use_eta: bool, bin_id: int | None = None) -> tuple[str, ...]:
    keys = ("alpha", "beta", "eta") if use_eta else ("alpha", "beta")
    if bin_id is None:
        return tuple(f"psf_{k}" for k in keys)
    return tuple(f"psf_{k}_{bin_id}" for k in keys)


@dataclass
class PsfLeakage:
    """Two- or three-parameter ``(alpha, beta[, eta])`` PSF-leakage model for
    ``xi_pm`` and ``tau``.

    Adds the tomographic PSF-leakage signal after multiplicative shear bias::

        xi_sys(a, b) = alpha_a alpha_b rho_0 + beta_a beta_b rho_1
                     + (alpha_a beta_b + beta_a alpha_b) rho_2
                     + eta_a eta_b rho_3
                     + (beta_a eta_b + eta_a beta_b) rho_4
                     + (alpha_a eta_b + eta_a alpha_b) rho_5

    (omitting the ``eta`` terms when ``use_eta=False``), and optionally appends
    ``tau_0+``, ``tau_2+`` (and ``tau_5+`` when ``use_eta=True``) predictions:

        tau_0+ = alpha_i rho_0+ + beta_i rho_2+ + eta_i rho_5+
        tau_2+ = alpha_i rho_2+ + beta_i rho_1+ + eta_i rho_4+
        tau_5+ = alpha_i rho_5+ + beta_i rho_4+ + eta_i rho_3+

    Parameters may be sampled per tomographic bin (``psf_alpha_<i>``,
    ``psf_beta_<i>``, ``psf_eta_<i>``), shared across bins (``psf_alpha``,
    ``psf_beta``, ``psf_eta``), or generated from unit-Gaussian latent variables
    via :class:`~.priors.GaussianTransform` (see :meth:`fit_tau_prior`).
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
    xi_rho3: np.ndarray | None = None
    xi_rho4: np.ndarray | None = None
    xi_rho5: np.ndarray | None = None
    tau_rho_eta: np.ndarray | None = None
    use_eta: bool = True

    @property
    def extra_labels(self) -> list:
        return list(self.tau_labels)

    def parameter_names(self, wl_bins: list[int], gc_bins: list[int]) -> set[str]:
        names = set(_psf_param_names(self.use_eta))
        for i in wl_bins:
            names.update(_psf_param_names(self.use_eta, i))
        return names

    @classmethod
    def _tau_specs(cls, use_eta: bool):
        specs = [
            (sacc_io.TAU_PLUS.format(k=0), (0, "plus"), (2, "plus"), (5, "plus")),
            (sacc_io.TAU_PLUS.format(k=2), (2, "plus"), (1, "plus"), (4, "plus")),
        ]
        if use_eta:
            specs.append(
                (sacc_io.TAU_PLUS.format(k=5), (5, "plus"), (4, "plus"), (3, "plus"))
            )
        return specs

    @classmethod
    def from_sacc(
        cls,
        s,
        xi_meta: list,
        wl_bins: list[int],
        grid: str | None,
        *,
        use_eta: bool = True,
        include_tau: bool = True,
    ) -> tuple[PsfLeakage, np.ndarray]:
        """Extract ``rho_{0..5}`` (or ``rho_{0..2}``) templates and optional
        ``tau_{0,2[,5]}+`` SACC indices."""
        rho_ks = range(6) if use_eta else (0, 1, 2)
        rho = {
            (k, sign): _read_rho_series(s, k, sign, grid)
            for k in rho_ks
            for sign in ("plus", "minus")
        }
        xi_indices, bin_a, bin_b = [], [], []
        r_cols = {k: [] for k in rho_ks}
        for vec_pos, sign, a, b, th in xi_meta:
            xi_indices.append(vec_pos)
            bin_a.append(a)
            bin_b.append(b)
            for k in rho_ks:
                r_cols[k].append(np.interp(th, *rho[k, sign]))

        tau_idx, tau_bin, tau_a, tau_b, tau_e, tau_labels = [], [], [], [], [], []
        if include_tau:
            available = set(s.get_data_types())
            for dtype, ka, kb, ke in cls._tau_specs(use_eta):
                if dtype not in available:
                    warnings.warn(
                        f"PsfLeakage: SACC is missing {dtype} "
                        f"(include_tau=True, use_eta={use_eta})",
                        UserWarning,
                        stacklevel=2,
                    )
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
                    if use_eta:
                        tau_e.append(np.interp(th, *rho[ke]))
                    tau_labels.extend((f"{dtype}:L{b}", k) for k in range(len(idx)))

        tau_indices = np.concatenate(tau_idx) if tau_idx else np.array([], dtype=int)
        model = cls(
            xi_indices=np.asarray(xi_indices, dtype=int),
            xi_bin_a=np.asarray(bin_a, dtype=int),
            xi_bin_b=np.asarray(bin_b, dtype=int),
            xi_rho0=np.asarray(r_cols[0], float),
            xi_rho1=np.asarray(r_cols[1], float),
            xi_rho2=np.asarray(r_cols[2], float),
            tau_bin=np.asarray(tau_bin, dtype=int),
            tau_rho_alpha=np.concatenate(tau_a) if tau_a else np.array([], float),
            tau_rho_beta=np.concatenate(tau_b) if tau_b else np.array([], float),
            tau_labels=tau_labels,
            xi_rho3=np.asarray(r_cols[3], float) if use_eta else None,
            xi_rho4=np.asarray(r_cols[4], float) if use_eta else None,
            xi_rho5=np.asarray(r_cols[5], float) if use_eta else None,
            tau_rho_eta=(
                (np.concatenate(tau_e) if tau_e else np.array([], float))
                if use_eta
                else None
            ),
            use_eta=bool(use_eta),
        )
        return model, tau_indices

    @classmethod
    def fit_tau_prior(
        cls,
        s,
        wl_bins: list[int] | None = None,
        *,
        grid: str | None = "reporting",
        use_eta: bool = True,
        per_bin: bool = True,
        joint: bool | None = None,
    ) -> tuple[GaussianTransform, ...]:
        """Analytic GLS Gaussian posterior of ``(alpha, beta[, eta])`` from the
        ``rho`` and ``tau`` blocks in SACC ``s``.

        When ``s`` has block-diagonal ``(xi, tau)`` covariance, pairing the
        returned :class:`~.priors.GaussianTransform` with
        ``DataVector.from_sacc(..., psf=True, psf_include_tau=False)`` and unit
        Gaussian priors ``u ~ N(0, I)`` yields the exact same posterior as the
        joint ``xi + tau`` likelihood with flat priors on ``(alpha, beta[, eta])``.
        """
        if s.covariance is None:
            raise ValueError("SACC has no covariance")
        tau_specs = cls._tau_specs(use_eta)
        available = set(s.get_data_types())
        if wl_bins is None:
            found = set()
            for dtype, *_ in tau_specs:
                if dtype not in available:
                    continue
                for tr_a, tr_b in s.get_tracer_combinations(dtype):
                    if tr_b != sacc_io.PSF_TRACER or not tr_a.startswith("source_"):
                        continue
                    idx = _filter_grid(s, s.indices(dtype, (tr_a, tr_b)), grid)
                    if len(idx):
                        found.add(int(tr_a.rsplit("_", 1)[1]))
            wl_bins = sorted(found)
        else:
            wl_bins = [int(b) for b in wl_bins]
        if not wl_bins:
            raise ValueError(
                "SACC contains no PSF tau statistics for the requested bins"
            )

        psf_model, tau_idx = cls.from_sacc(
            s, [], wl_bins, grid, use_eta=use_eta, include_tau=True
        )
        k_dim = 3 if use_eta else 2
        cols = [psf_model.tau_rho_alpha, psf_model.tau_rho_beta]
        if use_eta:
            cols.append(psf_model.tau_rho_eta)
        full_design = np.column_stack(cols) if len(tau_idx) else np.empty((0, k_dim))

        bin_idx, bin_design = [], []
        for b in wl_bins:
            mask = psf_model.tau_bin == b
            rows = tau_idx[mask]
            if len(rows) == 0:
                raise ValueError(f"SACC has no tau points for source_{b}")
            if len(rows) < k_dim:
                raise ValueError(
                    f"source_{b} has only {len(rows)} tau points for {k_dim} PSF parameters"
                )
            bin_idx.append(rows)
            bin_design.append(full_design[mask])

        all_idx = np.concatenate(bin_idx)
        y_all = s.mean[all_idx]
        cov_all = s.covariance.dense[np.ix_(all_idx, all_idx)]

        if not per_bin:
            mean, cov = _gls_gaussian(np.vstack(bin_design), y_all, cov_all)
            return (GaussianTransform(_psf_param_names(use_eta), mean, cov),)

        slices = []
        cursor = 0
        for rows in bin_idx:
            slices.append(slice(cursor, cursor + len(rows)))
            cursor += len(rows)

        has_cross = any(
            np.any(cov_all[slices[i], slices[j]] != 0.0)
            for i in range(len(wl_bins))
            for j in range(i + 1, len(wl_bins))
        )
        use_joint = has_cross if joint is None else bool(joint)
        if use_joint and len(wl_bins) > 1:
            mean, cov = _gls_gaussian(block_diag(*bin_design), y_all, cov_all)
            params = tuple(p for b in wl_bins for p in _psf_param_names(use_eta, b))
            return (GaussianTransform(params, mean, cov),)

        transforms = []
        for b, sl, design in zip(wl_bins, slices, bin_design):
            mean, cov = _gls_gaussian(design, y_all[sl], cov_all[sl, sl])
            transforms.append(
                GaussianTransform(_psf_param_names(use_eta, b), mean, cov)
            )
        return tuple(transforms)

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
        if self.use_eta:
            shared_e = get_param("psf_eta", 0.0)
            eta = jnp.stack([get_param(f"psf_eta_{b}", shared_e) for b in wl_bins])
            ea, eb = eta[xi_a], eta[xi_b]
            xi_sys = (
                xi_sys
                + ea * eb * jnp.asarray(self.xi_rho3, dtype=float)
                + (ba * eb + ea * bb) * jnp.asarray(self.xi_rho4, dtype=float)
                + (aa * eb + ea * ab) * jnp.asarray(self.xi_rho5, dtype=float)
            )
        vec = vec.at[xi_idx].add(xi_sys)
        if len(self.tau_bin):
            tau_b = jnp.asarray([bin_pos[int(b)] for b in self.tau_bin], dtype=int)
            tau = alpha[tau_b] * jnp.asarray(self.tau_rho_alpha, dtype=float) + beta[
                tau_b
            ] * jnp.asarray(self.tau_rho_beta, dtype=float)
            if self.use_eta:
                tau = tau + eta[tau_b] * jnp.asarray(self.tau_rho_eta, dtype=float)
            vec = jnp.concatenate([vec, tau])
        return vec


@dataclass
class ClusteringSlope:
    """Per-lens-bin low-ell clustering systematic slope for harmonic GG auto-spectra.

    Adds an additive power-law tilt calibrated at each lens bin's median kept
    multipole ``ell_med_i``::

        Delta C_ell^{gg, i} = A_tilt_i * C_{ell_med_i}^{gg, i} * (ell / ell_med_i)^(-power)

    where ``C_{ell_med_i}^{gg, i}`` is linearly interpolated from the predicted
    auto-spectrum of bin ``i`` at ``ell_med_i``, so ``A_tilt_i = 0.10`` means
    ``+10%`` of that bin's clustering power at its median kept multipole. At
    ``A_tilt_i = 0`` it adds identically zero.
    """

    bin_indices: tuple[tuple[int, np.ndarray, np.ndarray, float], ...]
    power: float = 1.5

    @property
    def extra_labels(self) -> list:
        return []

    def parameter_names(self, wl_bins: list[int], gc_bins: list[int]) -> set[str]:
        return {f"A_tilt_{b}" for b, *_ in self.bin_indices}

    @classmethod
    def from_vector(cls, vector, *, power: float = 1.5) -> ClusteringSlope:
        """Extract kept GG auto-spectrum band positions and effective multipoles."""
        ell = np.asarray(vector.ells, float)
        nband = vector.operators.shape[1]
        w_sum = vector.operators.sum(axis=-1)
        ell_eff = np.where(
            w_sum > 0.0,
            (vector.operators @ ell) / np.where(w_sum > 0.0, w_sum, 1.0),
            0.0,
        )
        by_bin: dict[int, tuple[list[int], list[float]]] = {}
        for pos, flat_idx in enumerate(vector.indices):
            p, k = divmod(int(flat_idx), nband)
            a, b = vector.pairs[p]
            if a == b and a.startswith("G"):
                gi = int(a[1:])
                by_bin.setdefault(gi, ([], []))
                by_bin[gi][0].append(pos)
                by_bin[gi][1].append(float(ell_eff[p, k]))
        entries = []
        for gi in sorted(by_bin):
            idx_arr = np.asarray(by_bin[gi][0], dtype=int)
            ell_arr = np.asarray(by_bin[gi][1], dtype=float)
            order = np.argsort(ell_arr)
            idx_arr = idx_arr[order]
            ell_arr = ell_arr[order]
            med_ell = float(np.median(ell_arr))
            entries.append((gi, idx_arr, ell_arr, med_ell))
        return cls(tuple(entries), power=float(power))

    def apply(self, vec, get_param, wl_bins: list[int]):
        """Add ``A_tilt_i * C(ell_med_i) * (ell / ell_med_i)^(-power)`` to each GG auto."""
        import jax.numpy as jnp

        for gi, idx_arr, ell_arr, med_ell in self.bin_indices:
            amp = get_param(f"A_tilt_{gi}", 0.0)
            idx = jnp.asarray(idx_arr, dtype=int)
            ells = jnp.asarray(ell_arr, dtype=float)
            cl_med = jnp.interp(med_ell, ells, vec[idx])
            shape = (ells / med_ell) ** (-self.power)
            vec = vec.at[idx].add(amp * cl_med * shape)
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


def _uniform_akima(x, xp, fp, slopes=None):
    """Akima cubic interpolation on a uniform grid ``xp`` (zero outside)."""
    import jax.numpy as jnp

    xp = jnp.asarray(xp)
    if slopes is None:
        slopes = _akima_slopes(xp, fp)
    h = (xp[-1] - xp[0]) / (len(xp) - 1)
    i = jnp.clip(jnp.floor((x - xp[0]) / h).astype(int), 0, len(xp) - 2)
    s = x - xp[i]
    f0, f1 = fp[i], fp[i + 1]
    m = (f1 - f0) / h
    t0, t1 = slopes[i], slopes[i + 1]
    val = (
        f0
        + t0 * s
        + (3.0 * m - 2.0 * t0 - t1) / h * s**2
        + (t0 + t1 - 2.0 * m) / h**2 * s**3
    )
    return jnp.where((x < xp[0]) | (x > xp[-1]), 0.0, val)


@dataclass
class NzModes:
    """n(z) uncertainty as a sum of fixed shapes, ``n = mean + sum_k a_k d_k``.

    ``directions`` is ``(n_mode, n_tracer, n_z)`` on the n(z) grid ``z``, for tracers
    labelled ``"G0"``, ``"L0"``, ...; one mode may move several bins. The amplitude
    ``a_k`` is the sampled parameter ``names[k]``, read through the piecewise-linear
    table ``percentiles[k]`` on ``gauss_grid`` where one is given (it maps a
    unit-Gaussian parameter to a non-Gaussian amplitude).
    """

    names: tuple[str, ...]
    tracers: tuple[str, ...]
    z: np.ndarray
    directions: np.ndarray
    gauss_grid: np.ndarray | None = None
    percentiles: np.ndarray | None = None

    @classmethod
    def load(cls, path) -> tuple[NzModes, GaussianTransform | None]:
        """Modes and their prior from ``path`` (npz).

        ``param_names`` lists the mode amplitudes, then any parameter that shares
        their Gaussian ``prior_mean`` and ``prior_cov`` (the shear biases ``m_<i>``);
        ``bins`` the tracers as ``g0``, ``l0``, ....
        """
        with np.load(path) as f:
            names = tuple(str(n) for n in f["param_names"])
            tracers = tuple(str(b).upper() for b in f["bins"])
            bad_tracers = [t for t in tracers if not re.fullmatch(r"[GL]\d+", t)]
            if bad_tracers:
                raise ValueError(
                    f"{path}: invalid n(z) mode bin labels {bad_tracers}; "
                    "expected 'g<i>' or 'l<i>'"
                )
            modes = cls(
                names[: len(f["directions"])],
                tracers,
                f["z"],
                f["directions"],
                f["gauss_grid"] if "gauss_grid" in f else None,
                f["percentiles"] if "percentiles" in f else None,
            )
            prior = (
                GaussianTransform(names, f["prior_mean"], f["prior_cov"])
                if "prior_cov" in f
                else None
            )
        return modes, prior

    def on(self, tracers, z) -> NzModes:
        """The modes that move ``tracers``, as directions of those tracers in order."""
        if len(z) != len(self.z) or not np.allclose(z, self.z, rtol=0, atol=1e-9):
            raise ValueError("the n(z) modes and the n(z) must share one redshift grid")
        out = np.zeros((len(self.names), len(tracers), len(self.z)))
        for i, t in enumerate(tracers):
            if t in self.tracers:
                out[:, i] = self.directions[:, self.tracers.index(t)]
        keep = np.flatnonzero(np.any(out != 0, axis=(1, 2)))
        return NzModes(
            tuple(self.names[k] for k in keep),
            tuple(tracers),
            self.z,
            out[keep],
            self.gauss_grid,
            None if self.percentiles is None else self.percentiles[keep],
        )

    def shift(self, get_param):
        """``sum_k a_k d_k``, shape ``(n_tracer, n_z)``."""
        import jax.numpy as jnp

        a = [get_param(n, 0.0) for n in self.names]
        if self.percentiles is not None:
            a = [jnp.interp(u, self.gauss_grid, p) for u, p in zip(a, self.percentiles)]
        return jnp.tensordot(jnp.stack(a), jnp.asarray(self.directions), axes=1)


class NzShiftModel:
    """n(z) on ``z_limber``: ``modes`` (:class:`NzModes`), then a realized-mean
    ``delta_z`` + ``stretch`` shift, then an Akima regrid. Modes may push the tails
    slightly below zero, which clipping would turn into a shift of the mean; an n(z)
    whose negative part exceeds :attr:`NEGATIVE_LIMIT` of it is refused (infinite
    residual)."""

    #: DES Y6's modes reach 0.008 over their prior.
    NEGATIVE_LIMIT = 0.05

    SHIFT_TOLERANCE = 1e-15

    def __init__(
        self,
        nz_names: list[str],
        nz_dict: dict[str, tuple[np.ndarray, np.ndarray]],
        z_limber: np.ndarray,
        *,
        newton_steps: int = 16,
        shift_bracket: float | None = None,
        modes: NzModes | None = None,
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
        self.modes = None if modes is None else modes.on(self.nz_names, z_n)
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

    def _shifted_copy(self, source, slopes, mean, shift, stretch):
        import jax.numpy as jnp

        z = self.z_n
        stretch = jnp.where(stretch > 0, stretch, 1.0)
        sample = mean + (z - mean - shift) / stretch
        copy = _uniform_akima(sample, self._source_z, source, slopes) / stretch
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
        source = jnp.concatenate([jnp.zeros(1), nz, jnp.zeros(1)])
        slopes = _akima_slopes(self._source_z, source)

        def excess(d, dz_val, st_val):
            _, realized, norm = self._shifted_copy(source, slopes, mean, d, st_val)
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
        copy, realized, norm = self._shifted_copy(source, slopes, mean, d, stretch)
        residual = jnp.abs(realized - (mean + delta_z))
        return copy, jnp.where((norm > 0) & (stretch > 0), residual, jnp.inf)

    def evaluate(self, get_param):
        """Return ``(nz_on_limber_grid, max_shift_residual)``."""
        import jax
        import jax.numpy as jnp

        delta_vals = [get_param(f"delta_z_{t[0]}_{t[1:]}", 0.0) for t in self.nz_names]
        stretch_vals = [
            get_param(f"stretch_{t[0]}_{t[1:]}", 1.0) for t in self.nz_names
        ]
        nz, mean = jnp.asarray(self.nz), jnp.asarray(self.nz_mean)
        physical = True
        if self.modes is not None and self.modes.names:
            nz = nz + self.modes.shift(get_param)
            negative = -jnp.minimum(nz, 0.0) @ self._simpson_n
            physical = negative < self.NEGATIVE_LIMIT * (nz @ self._simpson_n)
            nz = nz / (nz @ self._simpson_n)[:, None]
            mean = nz @ (self._simpson_n * self.z_n)
        traced_shift = any(
            isinstance(v, jax.core.Tracer) for v in (*delta_vals, *stretch_vals)
        )
        identity_shift = (
            not traced_shift
            and all(float(v) == 0.0 for v in delta_vals)
            and all(float(v) == 1.0 for v in stretch_vals)
        )
        if identity_shift:
            norm = nz @ self._simpson_n
            nz = nz / jnp.where(norm > 0, norm, 1.0)[:, None]
            residual = jnp.where(norm > 0, 0.0, jnp.inf)
        else:
            delta = jnp.stack(delta_vals)
            stretch = jnp.stack(stretch_vals)
            nz, residual = jax.vmap(self.shift_one)(nz, mean, delta, stretch)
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
        return (
            jnp.where(self._regrid_inside, value, 0.0),
            jnp.max(jnp.where(physical, residual, jnp.inf)),
        )
