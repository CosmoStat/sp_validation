"""Small-scale galaxy-galaxy lensing shear-ratio likelihood (Sánchez et al. 2022).

Implements the exact small-scale shear-ratio estimator, non-redundant pair selection,
covariance propagation (Monte Carlo and analytic Jacobian), and JAX-differentiable
likelihood of Sánchez et al. (2022, ``arXiv:2105.13542``) and DES Y6
(``arXiv:2601.15175``) on top of :class:`~.theory.CloeTheory`.

For each independent triple ``(lens, num, den)``, the ratio vector across kept angular
bins ``theta_p`` is averaged with fixed minimum-variance GLS weights ``w_a`` derived
from the fiducial theory ``gamma_t^{fid}`` and the full ``gamma_t`` covariance:

    R_a = sum_p w_{a,p} * (gamma_t^{l, num}(theta_p) / gamma_t^{l, den}(theta_p))

The same fixed weights ``w_a`` are applied to the CLOE theory prediction at every
chain step, capturing full lensing + intrinsic alignments (NLA / TATT / per-bin
``A_IA_i`` / free ``b_TA``) + lens magnification + ``n(z)`` shifts or modes +
multiplicative shear bias ``m_i``.

Composes cleanly with any real-space or harmonic-space :class:`~.likelihood.Likelihood`
via :class:`JointLikelihood` (reusing a single CosmoPower-JAX ``Perturbations`` pass
when grids match), and optionally retains the exact real-space cross-covariance with
point-mass marginalization applied consistently.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from cloelib.cosmology.cosmopower_jax_traced import MEAD2020_LOG_T_AGN
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import chi2 as chi2_dist

from .. import sacc_io
from .cosmology import Basis, nu_density_today
from .data import (
    DataVector,
    _lens_chi_bar,
    cut,
    operators,
    point_mass_icov,
    point_mass_templates,
)
from .likelihood import Likelihood, ParameterSpace, reads
from .priors import GaussianTransform
from .theory import (
    CloeTheory,
    default_correction_reference,
    normalize_cosmology,
)

#: Keys recognised inside ``probe.shear_ratio`` when given as a mapping.
SHEAR_RATIO_KEYS = frozenset(
    """sacc r_min r_max theta_min theta_max theta_min_geom geometric_pairs
    theta_bounds lens_bins source_bins ref_source_bin ratios min_ref_snr
    method cov_method n_mc mc_seed modeling_cov boost_frac_err boost_values
    fiducial include_cross_cov point_mass_sr standalone grid""".split()
)

#: Cosmology keys handled by :func:`~.theory.normalize_cosmology`.
_COSMO_KEYS = frozenset(
    """omch2 ombh2 Omega_c Omega_b Omega_m h n_s logA A_s A_s_1e9
    S8 sigma8 sigma_8 m_nu HMCode_logT_AGN logT_AGN w0 wa""".split()
)


@dataclass(frozen=True)
class RatioSpec:
    """One independent shear ratio ``(lens, num, den)`` and its fixed angular weights."""

    lens: int
    num: int
    den: int
    num_pos: np.ndarray
    den_pos: np.ndarray
    theta: np.ndarray
    weights: np.ndarray

    @property
    def label(self) -> str:
        return f"L{self.lens}:S{self.num}/S{self.den}"


def validate_non_redundant(ratios: Sequence[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    """Validate that ``ratios`` contains strictly algebraically independent ratios.

    Each entry is ``(lens, num, den)``. For a fixed lens bin, taking ratios among
    source bins corresponds to differences in log-space; algebraic independence
    therefore requires the undirected graph of ``(num, den)`` edges per lens bin
    to be a forest (acyclic, with no self-loops or duplicate pairs).
    """
    cleaned: list[tuple[int, int, int]] = []
    parent_by_lens: dict[int, dict[int, int]] = {}
    seen_edges: set[tuple[int, int, int]] = set()

    def _find(uf: dict[int, int], x: int) -> int:
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    for raw in ratios:
        if len(raw) != 3:
            raise ValueError(f"each ratio must be (lens, num, den); got {raw!r}")
        lens, num, den = int(raw[0]), int(raw[1]), int(raw[2])
        if num == den:
            raise ValueError(f"self-ratio L{lens}:S{num}/S{den} is trivial")
        edge = (lens, min(num, den), max(num, den))
        if edge in seen_edges:
            raise ValueError(
                f"duplicate or inverse ratio L{lens}:S{num}/S{den} in ratio list"
            )
        seen_edges.add(edge)

        uf = parent_by_lens.setdefault(lens, {})
        uf.setdefault(num, num)
        uf.setdefault(den, den)
        ra, rb = _find(uf, num), _find(uf, den)
        if ra == rb:
            raise ValueError(
                f"algebraically redundant ratio L{lens}:S{num}/S{den}: "
                f"S{num} and S{den} are already connected for lens bin {lens}"
            )
        uf[ra] = rb
        cleaned.append((lens, num, den))

    if not cleaned:
        raise ValueError("shear-ratio specification selected zero ratios")
    return cleaned


def _sacc_point_key(dp) -> tuple:
    """Unique hashable key for any SACC data point (xi, cl, cosebis, or aux)."""
    tags = dp.tags
    if "theta_nom" in tags or "theta" in tags:
        th = float(tags.get("theta_nom", tags["theta"]))
        return (dp.data_type, tuple(dp.tracers), "theta", round(th, 8), tags.get("grid"))
    if "ell" in tags:
        return (
            dp.data_type,
            tuple(dp.tracers),
            "ell",
            round(float(tags["ell"]), 8),
            tags.get("grid"),
        )
    if "n" in tags:
        return (
            dp.data_type,
            tuple(dp.tracers),
            "cosebis",
            int(tags["n"]),
            round(float(tags.get("theta_min", 0.0)), 8),
            round(float(tags.get("theta_max", 0.0)), 8),
            tags.get("grid"),
        )
    return (
        dp.data_type,
        tuple(dp.tracers),
        tuple(sorted((k, str(v)) for k, v in tags.items())),
    )


def _map_dv_rows_to_sacc(s_full, s_sub, dv: DataVector) -> np.ndarray:
    """Indices in ``s_full`` matching each entry of ``dv`` (built from ``s_sub``)."""
    lookup = {_sacc_point_key(dp): i for i, dp in enumerate(s_full.data)}
    return np.array(
        [lookup[_sacc_point_key(s_sub.data[int(r)])] for r in dv.rows], dtype=int
    )


def _apply_cosmo_override(
    native: dict[str, float],
    src: Mapping[str, float],
    *,
    n_massive_nu: int,
    feedback: bool,
) -> None:
    """Merge partial or full cosmology overrides cleanly into native CLOE keys."""
    if "h" in src:
        native["h"] = float(src["h"])
    if "n_s" in src:
        native["n_s"] = float(src["n_s"])
    if "m_nu" in src:
        native["m_nu"] = float(src["m_nu"])
    if "w0" in src:
        native["w0"] = float(src["w0"])
    if "wa" in src:
        native["wa"] = float(src["wa"])
    if feedback:
        if "HMCode_logT_AGN" in src:
            native["HMCode_logT_AGN"] = float(src["HMCode_logT_AGN"])
        elif "logT_AGN" in src:
            native["HMCode_logT_AGN"] = float(src["logT_AGN"])

    h = float(native["h"])
    m_nu = float(native.get("m_nu", 0.06))
    nu_today = float(nu_density_today(m_nu, n_massive_nu if m_nu > 0 else 0))

    if "ombh2" in src:
        native["ombh2"] = float(src["ombh2"])
    elif "Omega_b" in src:
        native["ombh2"] = float(src["Omega_b"]) * h**2

    if "omch2" in src:
        native["omch2"] = float(src["omch2"])
    elif "Omega_c" in src:
        native["omch2"] = float(src["Omega_c"]) * h**2
    elif "Omega_m" in src:
        native["omch2"] = float(src["Omega_m"]) * h**2 - float(native["ombh2"]) - nu_today

    amp_keys = ("logA", "A_s", "A_s_1e9", "S8", "sigma8", "sigma_8")
    if any(k in src for k in amp_keys):
        native.pop("logA", None)
        native.pop("S8", None)
        if "logA" in src:
            native["logA"] = float(src["logA"])
        elif "A_s" in src:
            native["logA"] = float(np.log(1e10 * float(src["A_s"])))
        elif "A_s_1e9" in src:
            native["logA"] = float(np.log(10.0 * float(src["A_s_1e9"])))
        elif "S8" in src:
            native["S8"] = float(src["S8"])
        else:
            s8_sig = float(src.get("sigma_8", src["sigma8"]))
            om = (float(native["omch2"]) + float(native["ombh2"]) + nu_today) / h**2
            native["S8"] = float(s8_sig * np.sqrt(om / 0.3))


def _normalize_fiducial_params(
    reference: Mapping[str, float] | None,
    fixed: Mapping[str, float] | None,
    fiducial: Mapping[str, float] | None,
    *,
    gc_bins: Sequence[int],
    wl_bins: Sequence[int],
    nz_modes=None,
    n_massive_nu: int = 1,
    feedback: bool = True,
) -> dict[str, float]:
    """Assemble a complete CLOE-native parameter dict for fiducial ``gamma_t`` evaluation."""
    ref = dict(default_correction_reference() if reference is None else reference)
    if feedback and "HMCode_logT_AGN" not in ref and "logT_AGN" not in ref:
        ref["HMCode_logT_AGN"] = float(MEAD2020_LOG_T_AGN)
    if "A_s_1e9" in ref and "logA" not in ref and "A_s" not in ref:
        ref["logA"] = float(np.log(10.0 * float(ref.pop("A_s_1e9"))))

    out = normalize_cosmology(ref, feedback=feedback, n_massive_nu=n_massive_nu)
    for layer in (fixed, fiducial):
        if not layer:
            continue
        cosmo_part = {k: float(v) for k, v in layer.items() if k in _COSMO_KEYS}
        if cosmo_part:
            _apply_cosmo_override(
                out, cosmo_part, n_massive_nu=n_massive_nu, feedback=feedback
            )
        for k, v in layer.items():
            if k not in _COSMO_KEYS:
                out[k] = float(v)

    for g in gc_bins:
        out.setdefault(f"bias_{g}", 1.5)
        out.setdefault(f"mag_slope_{g}", 0.4)
        out.setdefault(f"delta_z_G_{g}", 0.0)
    for sb in wl_bins:
        out.setdefault(f"m_{sb}", 0.0)
        out.setdefault(f"delta_z_L_{sb}", 0.0)
    out.setdefault("A_IA", 0.0)
    out.setdefault("eta_IA", 0.0)
    out.setdefault("A2_IA", 0.0)
    out.setdefault("eta2_IA", 0.0)
    out.setdefault("b_TA", 1.0)
    out.setdefault("nbody_spread", 0.0)
    if nz_modes is not None:
        for name in nz_modes.names:
            out.setdefault(name, 0.0)
    return out


def _eval_ratios_numpy(
    gt: np.ndarray, specs: Sequence[RatioSpec], method: str
) -> np.ndarray:
    """Evaluate shear ratios on array ``gt`` (shape ``(..., n_gt)``)."""
    out = []
    for sp in specs:
        gn = gt[..., sp.num_pos]
        gd = gt[..., sp.den_pos]
        if method == "gls":
            r = np.sum((gn / gd) * sp.weights, axis=-1)
        elif method == "amplitude":
            r = np.sum(gn * sp.weights, axis=-1) / np.sum(gd * sp.weights, axis=-1)
        else:
            raise ValueError(f"unknown shear-ratio method {method!r}")
        out.append(r)
    return np.stack(out, axis=-1)


@dataclass
class ShearRatioData:
    """Self-contained small-scale shear-ratio data vector, weights, and covariance."""

    vector: DataVector
    specs: tuple[RatioSpec, ...]
    data: np.ndarray
    fiducial_ratios: np.ndarray
    fiducial_gammat: np.ndarray
    cov: np.ndarray
    icov: np.ndarray
    cov_analytic: np.ndarray
    jacobian: np.ndarray
    sacc_rows: np.ndarray
    method: str
    cov_method: str
    mc_diagnostics: dict[str, Any]

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(sp.label for sp in self.specs)

    @property
    def n_ratios(self) -> int:
        return len(self.specs)


def build_shear_ratio_data(
    s,
    *,
    engine: str = "cosmopower_mead2020_feedback",
    reference: Mapping[str, float] | None = None,
    fiducial: Mapping[str, float] | None = None,
    fixed: Mapping[str, float] | None = None,
    r_min: float = 2.0,
    r_max: float = 6.0,
    theta_min: float | None = None,
    theta_max: float | None = None,
    theta_min_geom: float | None = None,
    geometric_pairs: Sequence[tuple[int, int, int]] = (),
    theta_bounds: Mapping[Any, tuple[float, float]] | None = None,
    lens_bins: Sequence[int] | None = None,
    source_bins: Sequence[int] | None = None,
    ref_source_bin: int | None = None,
    ratios: Sequence[tuple[int, int, int]] | None = None,
    min_ref_snr: float = 5.0,
    method: str = "gls",
    cov_method: str = "mc",
    n_mc: int = 100_000,
    mc_seed: int = 0,
    modeling_cov: np.ndarray | None = None,
    boost_frac_err: float = 0.0,
    boost_values: Mapping[tuple[int, int] | str, np.ndarray] | None = None,
    grid: str | None = "reporting",
    xi_operator: str = "angular",
    xi_lmax: int = operators.DEFAULT_REALSPACE_LMAX,
    ia_model: str = "TATT",
    ia_z_pivot: float = 0.62,
    magnification: bool = True,
    nonlinear_bias: bool = False,
    nlbias_coevolution: bool = False,
    n_massive_nu: int = 1,
    nz_modes=None,
    galaxies_trace: str = "matter",
    nbody_power: bool = False,
) -> ShearRatioData:
    """Extract small-scale ``gamma_t`` from SACC ``s`` and build :class:`ShearRatioData`.

    Selects strictly non-redundant ``(lens, num, den)`` ratios over ``[r_min, r_max)``
    Mpc/h (with optional ``theta_min_geom`` override for geometric non-overlapping pairs
    or explicit ``theta_bounds``), evaluates CLOE theory at the fiducial point to form
    fixed GLS (Sánchez et al. 2022 Eq. 7) or amplitude-ratio weights, and propagates the
    full ``gamma_t`` covariance by Monte Carlo and/or analytic Jacobian.
    """
    if method not in ("gls", "amplitude"):
        raise ValueError(f"method must be 'gls' or 'amplitude'; got {method!r}")
    if cov_method not in ("mc", "analytic"):
        raise ValueError(f"cov_method must be 'mc' or 'analytic'; got {cov_method!r}")
    if s.covariance is None:
        raise ValueError("SACC has no covariance for shear ratios")

    ref = dict(default_correction_reference() if reference is None else reference)
    s_gt_all = cut(s, statistic="xi", families=("GL",), grid=grid)
    if len(s_gt_all.data) == 0:
        raise ValueError("SACC contains no galaxy_shearDensity_xi_t points")

    # Discover available lens and source bins and map (lens, src) -> sorted SACC rows
    pair_rows: dict[tuple[int, int], list[tuple[int, float]]] = {}
    for idx, dp in enumerate(s_gt_all.data):
        a, b = dp.tracers
        g_name, l_name = (a, b) if a.startswith("lens_") else (b, a)
        gi = int(g_name.rsplit("_", 1)[1])
        lj = int(l_name.rsplit("_", 1)[1])
        th = float(dp.tags.get("theta_nom", dp.tags["theta"]))
        pair_rows.setdefault((gi, lj), []).append((idx, th))
    for k in pair_rows:
        pair_rows[k].sort(key=lambda x: x[1])

    avail_lenses = sorted({g for g, _ in pair_rows})
    avail_sources = sorted({sb for _, sb in pair_rows})
    use_lenses = avail_lenses if lens_bins is None else [int(i) for i in lens_bins]
    use_sources = avail_sources if source_bins is None else [int(i) for i in source_bins]
    ref_src = max(use_sources) if ref_source_bin is None else int(ref_source_bin)

    if ratios is None:
        candidate_ratios = [
            (lb, src, ref_src)
            for lb in use_lenses
            for src in use_sources
            if src != ref_src
        ]
    else:
        candidate_ratios = [tuple(int(x) for x in r) for r in ratios]
    candidate_ratios = validate_non_redundant(candidate_ratios)

    # Convert physical [r_min, r_max) Mpc/h to arcmin per lens bin
    chi_bar = _lens_chi_bar(s_gt_all, ref)
    h_ref = float(ref["h"])
    geom_set = {tuple(int(x) for x in p) for p in geometric_pairs}

    def _ratio_bounds(lb: int, sn: int, sd: int) -> tuple[float, float]:
        if theta_bounds is not None:
            for key in ((lb, sn, sd), f"{lb}-{sn}-{sd}", lb, str(lb)):
                if key in theta_bounds:
                    lo, hi = theta_bounds[key]
                    return float(lo), float(hi)
        chi_l = chi_bar[f"G{lb}"]
        lo = (
            float(theta_min)
            if theta_min is not None
            else (float(r_min) / h_ref) / chi_l / operators.ARCMIN
        )
        hi = (
            float(theta_max)
            if theta_max is not None
            else (float(r_max) / h_ref) / chi_l / operators.ARCMIN
        )
        if theta_min_geom is not None and (lb, sn, sd) in geom_set:
            lo = float(theta_min_geom)
        return lo, hi

    # Select exact angular bins in s_gt_all for every candidate ratio
    raw_selections: list[tuple[int, int, int, list[int], list[int], np.ndarray]] = []
    used_gt_rows: set[int] = set()
    for lb, sn, sd in candidate_ratios:
        if (lb, sn) not in pair_rows or (lb, sd) not in pair_rows:
            continue
        lo, hi = _ratio_bounds(lb, sn, sd)
        # Strict upper inequality (< hi) guarantees disjointness from 3x2pt (>= r_max)
        num_pts = [(idx, th) for idx, th in pair_rows[(lb, sn)] if lo <= th < hi]
        den_pts = [(idx, th) for idx, th in pair_rows[(lb, sd)] if lo <= th < hi]
        if not num_pts or not den_pts:
            continue
        # Match on common nominal angles
        den_by_th = {round(th, 8): idx for idx, th in den_pts}
        matched_n, matched_d, matched_th = [], [], []
        for idx_n, th in num_pts:
            k_th = round(th, 8)
            if k_th in den_by_th:
                matched_n.append(idx_n)
                matched_d.append(den_by_th[k_th])
                matched_th.append(th)
        if not matched_n:
            continue
        raw_selections.append(
            (lb, sn, sd, matched_n, matched_d, np.asarray(matched_th, float))
        )
        used_gt_rows.update(matched_n)
        used_gt_rows.update(matched_d)

    if not raw_selections:
        raise ValueError(
            "no small-scale gamma_t points fall inside the requested shear-ratio bounds"
        )

    # Slice s_gt_all down to ONLY the used small-scale gamma_t rows
    s_sr = s_gt_all.copy()
    s_sr.keep_indices(sorted(used_gt_rows))
    sr_vector = DataVector.from_sacc(
        s_sr,
        engine=engine,
        ia_model=ia_model,
        ia_z_pivot=ia_z_pivot,
        magnification=magnification,
        nonlinear_bias=nonlinear_bias,
        nlbias_coevolution=nlbias_coevolution,
        statistic="xi",
        grid=grid,
        xi_operator=xi_operator,
        xi_lmax=xi_lmax,
        point_mass=False,
        n_massive_nu=n_massive_nu,
        nz_modes=nz_modes,
        galaxies_trace=galaxies_trace,
        nbody_power=nbody_power,
    )

    # Map original s_gt_all row indices -> positions inside sr_vector
    sr_key_to_pos = {
        _sacc_point_key(s_sr.data[int(r)]): pos for pos, r in enumerate(sr_vector.rows)
    }
    gt_idx_to_pos = {
        idx: sr_key_to_pos[_sacc_point_key(s_gt_all.data[idx])] for idx in used_gt_rows
    }

    # Evaluate CLOE theory at fiducial parameters for fixed weights and covariance
    feedback = engine == "cosmopower_mead2020_feedback"
    fid_params = _normalize_fiducial_params(
        ref,
        fixed,
        fiducial,
        gc_bins=sr_vector.gc_bins,
        wl_bins=sr_vector.wl_bins,
        nz_modes=nz_modes,
        n_massive_nu=n_massive_nu,
        feedback=feedback,
    )
    fid_theory = CloeTheory(
        sr_vector,
        basis=Basis.from_names(fid_params),
        m_nu=fid_params.get("m_nu"),
        correction_reference=ref,
    )
    gt_fid = np.asarray(
        fid_theory.predict_vector(
            lambda name, default=0.0: jnp.asarray(fid_params.get(name, default), float)
        )[0],
        dtype=float,
    )
    gt_obs = np.asarray(sr_vector.data, dtype=float)
    cov_gt = np.asarray(sr_vector.cov, dtype=float)

    # Optional fractional boost uncertainty coherent across angles per (lens, source) pair
    # (Sánchez et al. 2022 Sec. 3.3).
    if boost_frac_err > 0.0:
        pair_sigma: dict[tuple[int, int], np.ndarray] = {}
        for pos, gi, lj, _ in sr_vector.gammat_meta:
            if boost_values is not None:
                b_raw = boost_values.get((gi, lj), boost_values.get(f"{gi}-{lj}"))
                if b_raw is None:
                    continue
                b_arr = np.asarray(b_raw, float)
                if b_arr.ndim == 0:
                    b_val = float(b_arr)
                elif b_arr.ndim == 2 and b_arr.shape[0] == 2:
                    dp = s_sr.data[int(sr_vector.rows[pos])]
                    th_val = float(dp.tags.get("theta_nom", dp.tags["theta"]))
                    b_val = float(np.interp(th_val, b_arr[0], b_arr[1]))
                else:
                    raise ValueError(
                        f"boost_values[({gi}, {lj})] must be a scalar or shape (2, n_theta) "
                        f"[theta, B] array; got shape {b_arr.shape}"
                    )
                sig_p = abs(float(boost_frac_err) * (b_val - 1.0) * gt_fid[pos])
            else:
                sig_p = abs(float(boost_frac_err) * gt_fid[pos])
            vec = pair_sigma.setdefault((gi, lj), np.zeros(len(gt_fid), dtype=float))
            vec[pos] = sig_p
        for vec in pair_sigma.values():
            cov_gt = cov_gt + np.outer(vec, vec)
        cov_gt = 0.5 * (cov_gt + cov_gt.T)

    # Filter candidate ratios by denominator SNR first, then prune unused gamma_t rows
    # so dropped lens/source bins do not leak dead parameters or SACC rows.
    kept_selections = []
    for sel in raw_selections:
        _, _, _, idx_n_gt, idx_d_gt, _ = sel
        den_pos_raw = np.array([gt_idx_to_pos[i] for i in idx_d_gt], dtype=int)
        gd_raw = gt_fid[den_pos_raw]
        c_den_raw = cov_gt[np.ix_(den_pos_raw, den_pos_raw)]
        snr_den = float(np.sqrt(max(float(gd_raw @ np.linalg.solve(c_den_raw, gd_raw)), 0.0)))
        if snr_den >= float(min_ref_snr):
            kept_selections.append(sel)

    if not kept_selections:
        raise ValueError(
            f"all candidate ratios had denominator SNR < min_ref_snr={min_ref_snr}"
        )

    if len(kept_selections) < len(raw_selections):
        kept_gt_rows = sorted(
            {i for _, _, _, in_g, id_g, _ in kept_selections for i in (*in_g, *id_g)}
        )
        old_pos_keep = np.array([gt_idx_to_pos[i] for i in kept_gt_rows], dtype=int)
        # Map each kept s_gt_all row's key to its old position before rebuilding sr_vector
        old_pos_by_key = {
            _sacc_point_key(s_gt_all.data[idx]): int(pos)
            for idx, pos in zip(kept_gt_rows, old_pos_keep)
        }
        s_sr = s_gt_all.copy()
        s_sr.keep_indices(kept_gt_rows)
        sr_vector = DataVector.from_sacc(
            s_sr,
            engine=engine,
            ia_model=ia_model,
            ia_z_pivot=ia_z_pivot,
            magnification=magnification,
            nonlinear_bias=nonlinear_bias,
            nlbias_coevolution=nlbias_coevolution,
            statistic="xi",
            grid=grid,
            xi_operator=xi_operator,
            xi_lmax=xi_lmax,
            point_mass=False,
            n_massive_nu=n_massive_nu,
            nz_modes=nz_modes,
            galaxies_trace=galaxies_trace,
            nbody_power=nbody_power,
        )
        sr_key_to_pos = {
            _sacc_point_key(s_sr.data[int(r)]): pos for pos, r in enumerate(sr_vector.rows)
        }
        gt_idx_to_pos = {
            idx: sr_key_to_pos[_sacc_point_key(s_gt_all.data[idx])] for idx in kept_gt_rows
        }
        perm = np.array(
            [old_pos_by_key[_sacc_point_key(s_sr.data[int(r)])] for r in sr_vector.rows],
            dtype=int,
        )
        gt_fid = gt_fid[perm]
        gt_obs = np.asarray(sr_vector.data, dtype=float)
        cov_gt = cov_gt[np.ix_(perm, perm)]

    # Build fixed angular weights and analytic Jacobian on the pruned sr_vector
    specs: list[RatioSpec] = []
    jacobian_rows: list[np.ndarray] = []
    n_gt = len(gt_fid)
    min_per_bin_den_snr = float("inf")

    for lb, sn, sd, idx_n_gt, idx_d_gt, th_arr in kept_selections:
        num_pos = np.array([gt_idx_to_pos[i] for i in idx_n_gt], dtype=int)
        den_pos = np.array([gt_idx_to_pos[i] for i in idx_d_gt], dtype=int)
        gn, gd = gt_fid[num_pos], gt_fid[den_pos]
        c_den = cov_gt[np.ix_(den_pos, den_pos)]
        per_bin_snr = float(np.min(np.abs(gd) / np.sqrt(np.diag(c_den))))
        min_per_bin_den_snr = min(min_per_bin_den_snr, per_bin_snr)

        m = len(num_pos)
        if method == "gls":
            rn = gn / gd
            j_loc = np.zeros((m, 2 * m), dtype=float)
            j_loc[np.arange(m), np.arange(m)] = 1.0 / gd
            j_loc[np.arange(m), m + np.arange(m)] = -rn / gd
            sub = np.concatenate([num_pos, den_pos])
            c_r = j_loc @ cov_gt[np.ix_(sub, sub)] @ j_loc.T
            ones = np.ones(m, dtype=float)
            w_ang = np.linalg.solve(c_r, ones)
            w_ang = w_ang / float(ones @ w_ang)
            j_row = np.zeros(n_gt, dtype=float)
            j_row[num_pos] = w_ang / gd
            j_row[den_pos] = -w_ang * rn / gd
        else:
            u = np.linalg.solve(c_den, gd)
            w_ang = u / float(gd @ u)
            a_num = float(w_ang @ gn)
            a_den = float(w_ang @ gd)
            r_amp = a_num / a_den
            j_row = np.zeros(n_gt, dtype=float)
            j_row[num_pos] = w_ang / a_den
            j_row[den_pos] = -r_amp * w_ang / a_den

        specs.append(
            RatioSpec(
                lens=lb,
                num=sn,
                den=sd,
                num_pos=num_pos,
                den_pos=den_pos,
                theta=th_arr,
                weights=w_ang,
            )
        )
        jacobian_rows.append(j_row)

    jacobian = np.asarray(jacobian_rows, dtype=float)
    r_data = _eval_ratios_numpy(gt_obs, specs, method)
    r_fid = _eval_ratios_numpy(gt_fid, specs, method)
    cov_analytic = jacobian @ cov_gt @ jacobian.T
    cov_analytic = 0.5 * (cov_analytic + cov_analytic.T)

    mc_diag: dict[str, Any] = {"min_per_bin_den_snr": min_per_bin_den_snr}
    if cov_method == "mc":
        rng = np.random.default_rng(int(mc_seed))
        draws = rng.multivariate_normal(gt_fid, cov_gt, size=int(n_mc))
        r_mc = _eval_ratios_numpy(draws, specs, method)
        cov_r = np.atleast_2d(np.cov(r_mc, rowvar=False))
        cov_r = 0.5 * (cov_r + cov_r.T)
        sig_mc = np.sqrt(np.diag(cov_r))
        sig_lin = np.sqrt(np.diag(cov_analytic))
        ratio_mc_lin = sig_mc / sig_lin
        if float(np.max(ratio_mc_lin)) > 1.5:
            warnings.warn(
                f"MC shear-ratio std exceeds analytic Jacobian by "
                f"{float(np.max(ratio_mc_lin)):.2f}x (min per-bin den SNR="
                f"{min_per_bin_den_snr:.2f}); denominator zero-crossings may inflate "
                f"GLS covariance — consider method='amplitude' or higher min_ref_snr",
                RuntimeWarning,
                stacklevel=2,
            )
        bias_sigma = (r_mc.mean(axis=0) - r_fid) / sig_mc
        chi2_mc = np.einsum(
            "ni,ij,nj->n", r_mc - r_fid, np.linalg.inv(cov_r), r_mc - r_fid
        )
        mc_diag.update(
            {
                "n_mc": int(n_mc),
                "max_abs_bias_sigma": float(np.max(np.abs(bias_sigma))),
                "bias_sigma": bias_sigma.tolist(),
                "sig_mc_over_lin": ratio_mc_lin.tolist(),
                "mean_chi2": float(np.mean(chi2_mc)),
                "p95_chi2": float(np.percentile(chi2_mc, 95)),
                "cond": float(np.linalg.cond(cov_r)),
            }
        )
    else:
        cov_r = cov_analytic.copy()

    if modeling_cov is not None:
        m_cov = np.asarray(modeling_cov, dtype=float)
        if m_cov.ndim == 1:
            m_cov = np.diag(m_cov)
        if m_cov.shape != cov_r.shape:
            raise ValueError(
                f"modeling_cov shape {m_cov.shape} does not match {cov_r.shape}"
            )
        cov_r = cov_r + m_cov
        cov_r = 0.5 * (cov_r + cov_r.T)

    icov_r = np.linalg.inv(cov_r)
    icov_r = 0.5 * (icov_r + icov_r.T)
    sacc_rows = _map_dv_rows_to_sacc(s, s_sr, sr_vector)

    return ShearRatioData(
        vector=sr_vector,
        specs=tuple(specs),
        data=r_data,
        fiducial_ratios=r_fid,
        fiducial_gammat=gt_fid,
        cov=cov_r,
        icov=icov_r,
        cov_analytic=cov_analytic,
        jacobian=jacobian,
        sacc_rows=sacc_rows,
        method=method,
        cov_method=cov_method,
        mc_diagnostics=mc_diag,
    )


def _ratios_from_gammat_jax(
    gt: jnp.ndarray, specs: Sequence[RatioSpec], method: str
) -> jnp.ndarray:
    """Differentiable JAX map from small-scale ``gamma_t`` vector to shear ratios."""
    vals = []
    for sp in specs:
        gn = gt[sp.num_pos]
        gd = gt[sp.den_pos]
        w = jnp.asarray(sp.weights, dtype=float)
        if method == "gls":
            vals.append(jnp.sum((gn / gd) * w))
        else:
            vals.append(jnp.sum(gn * w) / jnp.sum(gd * w))
    return jnp.stack(vals)


def _sr_point_mass_templates(
    sr_data: ShearRatioData, reference: dict[str, float] | None
) -> tuple[list[int], np.ndarray]:
    """Linearized point-mass response ``J @ U_pm(gamma_t^{sr})`` per lens bin."""
    sr_lenses = sorted({gi for _, gi, _, _ in sr_data.vector.gammat_meta})
    if not sr_lenses:
        return [], np.zeros((sr_data.n_ratios, 0), dtype=float)
    u_gt = point_mass_templates(
        len(sr_data.fiducial_gammat),
        sr_data.vector.gammat_meta,
        mode="geometric",
        nz=sr_data.vector.nz,
        reference=reference,
    )
    return sr_lenses, sr_data.jacobian @ u_gt


def _check_gammat_overlap(base_vector: DataVector, sr_data: ShearRatioData) -> None:
    """Reject any shared real-space ``gamma_t`` point between base 2pt and SR."""
    if not base_vector.gammat_meta:
        return
    base_pts = {
        (int(gi), int(lj), round(float(th), 6))
        for _, gi, lj, th in base_vector.gammat_meta
    }
    sr_pts = {
        (int(gi), int(lj), round(float(th), 6))
        for _, gi, lj, th in sr_data.vector.gammat_meta
    }
    overlap = base_pts & sr_pts
    if overlap:
        raise ValueError(
            f"shear-ratio gamma_t points overlap with base 2pt data vector "
            f"({len(overlap)} shared (lens, source, theta) points); "
            f"tighten r_max below lens_r_min['GL']"
        )


def estimate_modeling_cov(
    sr_data: ShearRatioData,
    variant_ratios: Mapping[str, np.ndarray] | Sequence[np.ndarray],
    *,
    reference_ratios: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate small-scale modeling systematic covariance (Sánchez et al. 2022 Sec. 4).

    Forms ``C_mod = sum_k dR_k dR_k^T`` where ``dR_k = R_{variant, k} - R_ref``
    across independent small-scale systematic variants (e.g. 1-loop nonlinear bias,
    baryonic feedback, enclosed point mass, boost calibration).
    """
    ref = (
        np.asarray(sr_data.fiducial_ratios, dtype=float)
        if reference_ratios is None
        else np.asarray(reference_ratios, dtype=float)
    )
    items = (
        list(variant_ratios.values())
        if isinstance(variant_ratios, Mapping)
        else list(variant_ratios)
    )
    c_mod = np.zeros((sr_data.n_ratios, sr_data.n_ratios), dtype=float)
    for arr in items:
        dr = np.asarray(arr, dtype=float) - ref
        if dr.shape != (sr_data.n_ratios,):
            raise ValueError(
                f"variant ratio vector shape {dr.shape} does not match ({sr_data.n_ratios},)"
            )
        c_mod = c_mod + np.outer(dr, dr)
    return 0.5 * (c_mod + c_mod.T)


def split_consistency(
    sr_data: ShearRatioData,
    model_ratios: np.ndarray,
    subset_a: Sequence[int],
    subset_b: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Blind-safe internal consistency test between two ratio subsets (e.g. geometric
    vs overlapping pairs) and leave-one-lens-out residual pulls.

    Computes ``chi2_A``, ``chi2_B``, and the Schur-complement conditional tension
    ``chi2_{B|A}`` of subset B given subset A under the joint SR covariance.
    """
    r_mod = np.asarray(model_ratios, dtype=float)
    res = np.asarray(sr_data.data, dtype=float) - r_mod
    cov = np.asarray(sr_data.cov, dtype=float)
    n = sr_data.n_ratios
    idx_a = sorted({int(i) for i in subset_a})
    idx_b = (
        sorted(set(range(n)) - set(idx_a))
        if subset_b is None
        else sorted({int(i) for i in subset_b})
    )
    if not idx_a or not idx_b:
        raise ValueError("subset_a and subset_b must both be non-empty")

    c_aa = cov[np.ix_(idx_a, idx_a)]
    c_bb = cov[np.ix_(idx_b, idx_b)]
    c_ba = cov[np.ix_(idx_b, idx_a)]
    ra, rb = res[idx_a], res[idx_b]
    chi2_a = float(ra @ np.linalg.solve(c_aa, ra))
    chi2_b = float(rb @ np.linalg.solve(c_bb, rb))

    # Conditional residual r_{B|A} = r_B - C_BA C_AA^{-1} r_A, cov C_{B|A} = C_BB - C_BA C_AA^{-1} C_AB
    gain = c_ba @ np.linalg.inv(c_aa)
    r_cond = rb - gain @ ra
    c_cond = 0.5 * ((c_bb - gain @ c_ba.T) + (c_bb - gain @ c_ba.T).T)
    chi2_cond = float(r_cond @ np.linalg.solve(c_cond, r_cond))

    # Leave-one-lens-out conditional chi^2 (blind-safe diagnostic per lens bin)
    by_lens: dict[int, list[int]] = {}
    for i, sp in enumerate(sr_data.specs):
        by_lens.setdefault(sp.lens, []).append(i)
    lolo: dict[str, dict[str, float]] = {}
    for lb, l_idx in sorted(by_lens.items()):
        rest = sorted(set(range(n)) - set(l_idx))
        c_ll = cov[np.ix_(l_idx, l_idx)]
        rl = res[l_idx]
        c2_l = float(rl @ np.linalg.solve(c_ll, rl))
        entry = {
            "dof": len(l_idx),
            "chi2": c2_l,
            "pte": float(chi2_dist.sf(c2_l, df=len(l_idx))),
        }
        if rest:
            c_rr = cov[np.ix_(rest, rest)]
            c_lr = cov[np.ix_(l_idx, rest)]
            g_lr = c_lr @ np.linalg.inv(c_rr)
            rc = rl - g_lr @ res[rest]
            cc = 0.5 * ((c_ll - g_lr @ c_lr.T) + (c_ll - g_lr @ c_lr.T).T)
            c2_c = float(rc @ np.linalg.solve(cc, rc))
            entry["chi2_cond"] = c2_c
            entry["pte_cond"] = float(chi2_dist.sf(c2_c, df=len(l_idx)))
        lolo[f"L{lb}"] = entry

    return {
        "subset_a": {
            "labels": [sr_data.specs[i].label for i in idx_a],
            "dof": len(idx_a),
            "chi2": chi2_a,
            "pte": float(chi2_dist.sf(chi2_a, df=len(idx_a))),
        },
        "subset_b": {
            "labels": [sr_data.specs[i].label for i in idx_b],
            "dof": len(idx_b),
            "chi2": chi2_b,
            "pte": float(chi2_dist.sf(chi2_b, df=len(idx_b))),
        },
        "conditional_b_given_a": {
            "dof": len(idx_b),
            "chi2": chi2_cond,
            "pte": float(chi2_dist.sf(chi2_cond, df=len(idx_b))),
        },
        "by_lens": lolo,
    }


class ShearRatioLikelihood:
    """Standalone pure-JAX Gaussian likelihood on small-scale shear ratios."""

    DERIVED = ("sigma8", "S8", "Omega_m")

    def __init__(
        self,
        sr_data: ShearRatioData,
        names: list[str],
        fixed: dict[str, float] | None = None,
        *,
        transforms: tuple[GaussianTransform, ...] = (),
        correction_reference: dict[str, float] | None = None,
        enforce_box: bool | None = None,
        point_mass_sr: bool = False,
        point_mass_sigma: float | np.ndarray | None = None,
        **theory_kw,
    ):
        self.sr_data = sr_data
        self.vector = sr_data.vector
        self.data = np.asarray(sr_data.data, dtype=float)
        self.cov = np.asarray(sr_data.cov, dtype=float)
        self.icov = np.asarray(sr_data.icov, dtype=float)
        if point_mass_sr:
            _, u_pm_sr = _sr_point_mass_templates(sr_data, correction_reference)
            if u_pm_sr.shape[1] > 0:
                self.icov = point_mass_icov(
                    self.icov, u_pm_sr, prior_sigma=point_mass_sigma
                )
        self.enforce_box = True if enforce_box is None else bool(enforce_box)

        fixed = dict(fixed or {})
        transforms = tuple(transforms)
        transformed_targets = {p for t in transforms for p in t.parameters}
        basis = Basis.from_names({*names, *fixed, *transformed_targets})
        required, allowed = CloeTheory.parameter_spec(self.vector, basis)
        self.space = ParameterSpace(
            names,
            fixed,
            required=required,
            allowed=allowed,
            transforms=transforms,
        )
        self.transforms = self.space.transforms
        self.s8_basis = basis.amplitude == "S8"
        self.names = self.space.names
        self.fixed = self.space.fixed
        self.derived_names = self.DERIVED + self.space.transformed_names

        self.theory = CloeTheory(
            self.vector,
            basis=basis,
            m_nu=self.space.fixed.get("m_nu"),
            correction_reference=correction_reference,
            **theory_kw,
        )
        self._jit_chi2 = jax.jit(self._chi2_with_status)
        self._jit_loglike = jax.jit(self._loglike_with_box)

    @property
    def labels(self) -> list[str]:
        return list(self.sr_data.labels)

    def params(self, values: dict[str, float]) -> np.ndarray:
        return self.space.array(values)

    def array(self, values: dict[str, float]) -> np.ndarray:
        return self.space.array(values)

    def cosmology(self, theta) -> dict:
        return self.theory.cosmology(self.space.getter(theta))

    def predict_ratios(self, get_param, *, pert=None):
        """``(ratios, status)`` using ``pert`` directly when supplied."""
        if pert is None:
            gt, status = self.theory.predict_vector(get_param)
        else:
            nz, residual = self.theory.nz_model.evaluate(get_param)
            cls = self.theory._project(get_param, pert, nz)
            bands = jnp.einsum("pbl,pl->pb", self.theory._operators, cls).reshape(-1)
            gt = bands[self.theory._selection]
            status = dict(residual=residual, in_box=pert.in_box())
        ratios = _ratios_from_gammat_jax(gt, self.sr_data.specs, self.sr_data.method)
        return ratios, status

    def model(self, theta):
        return self.predict_ratios(self.space.getter(theta))[0]

    def _chi2_with_status(self, theta):
        ratios, status = self.predict_ratios(self.space.getter(theta))
        delta = ratios - jnp.asarray(self.data, dtype=float)
        chi2 = delta @ (jnp.asarray(self.icov, dtype=float) @ delta)
        valid = (status["residual"] < 1e-9) & jnp.isfinite(chi2)
        if self.enforce_box:
            valid = valid & status["in_box"]
        return chi2, valid, status["in_box"]

    def chi2(self, theta):
        return self._jit_chi2(jnp.asarray(theta, dtype=float))[0]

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
        return _eval(theta)

    def loglike(self, theta):
        return self._jit_loglike(jnp.asarray(theta, dtype=float))[0]

    def derived(self, theta):
        get_param = self.space.getter(theta)
        base = self.theory.derived(get_param)
        if not self.space.transformed_names:
            return base
        extra = jnp.stack([get_param(n, np.nan) for n in self.space.transformed_names])
        return jnp.concatenate([base, extra])

    def fill(self, theta) -> np.ndarray:
        """Set :attr:`data` to the model ratios at ``theta`` (noiseless check)."""
        self.data = np.asarray(jax.jit(self.model)(jnp.asarray(theta, float)))
        self._jit_chi2 = jax.jit(self._chi2_with_status)
        self._jit_loglike = jax.jit(self._loglike_with_box)
        return self.data

    @staticmethod
    def _batched(single, chunk: int | None):
        return Likelihood._batched(single, chunk)

    def batched_loglike(self, *, chunk: int | None = None):
        return self._batched(self._loglike_with_box, chunk)

    def batched_derived(self, *, chunk: int | None = None):
        return self._batched(self.derived, chunk)


class JointLikelihood:
    """Joint pure-JAX likelihood combining a 2pt :class:`DataVector` and small-scale SR.

    Shares a single CosmoPower-JAX ``Perturbations`` evaluation between the main 2pt
    probe and small-scale shear ratios whenever their grids and P(k) settings match.
    Supports both independent addition (``include_cross_cov=False``, Sánchez et al.
    2022 Eq. 3) and exact real-space joint covariance with consistent point-mass and
    constant-offset marginalization (``include_cross_cov=True``).
    """

    DERIVED = ("sigma8", "S8", "Omega_m")

    def __init__(
        self,
        base_vector: DataVector,
        sr_data: ShearRatioData,
        names: list[str],
        fixed: dict[str, float] | None = None,
        *,
        transforms: tuple[GaussianTransform, ...] = (),
        correction_reference: dict[str, float] | None = None,
        enforce_box: bool | None = None,
        scaled_bias: bool = False,
        include_cross_cov: bool = False,
        point_mass_sr: bool = False,
        base_sacc=None,
        base_sacc_rows: np.ndarray | None = None,
        point_mass_sigma: float | np.ndarray | None = None,
        **theory_kw,
    ):
        self.base_vector = base_vector
        self.sr_data = sr_data
        self.vector = base_vector
        self.enforce_box = True if enforce_box is None else bool(enforce_box)
        self.include_cross_cov = bool(include_cross_cov)
        self.point_mass_sr = bool(point_mass_sr)

        _check_gammat_overlap(base_vector, sr_data)

        fixed = dict(fixed or {})
        transforms = tuple(transforms)
        transformed_targets = {p for t in transforms for p in t.parameters}
        basis = Basis.from_names({*names, *fixed, *transformed_targets})
        req_b, all_b = CloeTheory.parameter_spec(base_vector, basis)
        req_s, all_s = CloeTheory.parameter_spec(sr_data.vector, basis)
        self.space = ParameterSpace(
            names,
            fixed,
            required=req_b | req_s,
            allowed=all_b | all_s,
            transforms=transforms,
        )
        self.transforms = self.space.transforms
        self.s8_basis = basis.amplitude == "S8"
        self.names = self.space.names
        self.fixed = self.space.fixed
        self.derived_names = self.DERIVED + self.space.transformed_names

        m_nu = self.space.fixed.get("m_nu")
        self.base_theory = CloeTheory(
            base_vector,
            basis=basis,
            m_nu=m_nu,
            correction_reference=correction_reference,
            **theory_kw,
        )
        self.sr_theory = CloeTheory(
            sr_data.vector,
            basis=basis,
            m_nu=m_nu,
            correction_reference=correction_reference,
            **theory_kw,
        )
        self.theory = self.base_theory

        self._share_pert = (
            np.array_equal(self.base_theory.z, self.sr_theory.z)
            and np.array_equal(self.base_theory.z_tab, self.sr_theory.z_tab)
            and self.base_theory.n_nu == self.sr_theory.n_nu
            and self.base_theory.feedback == self.sr_theory.feedback
            and self.base_theory.nonlinear_model == self.sr_theory.nonlinear_model
            and self.base_theory.vector.nbody_power == self.sr_theory.vector.nbody_power
            and self.base_theory.grid.pk == self.sr_theory.grid.pk
        )

        # scaled_bias volume term applies only to lens biases read by base_vector
        base_biases = {f"bias_{b}" for b in base_vector.gc_bins}
        self.sigma8_power = (
            sum(n in base_biases for n in self.names) if scaled_bias else 0
        )

        self.base_data = np.asarray(base_vector.data, dtype=float)
        self.sr_obs = np.asarray(sr_data.data, dtype=float)
        self.base_icov = np.asarray(base_vector.icov, dtype=float)
        self.sr_icov = np.asarray(sr_data.icov, dtype=float)
        if self.point_mass_sr and not self.include_cross_cov:
            _, u_pm_sr = _sr_point_mass_templates(sr_data, correction_reference)
            if u_pm_sr.shape[1] > 0:
                self.sr_icov = point_mass_icov(
                    self.sr_icov, u_pm_sr, prior_sigma=point_mass_sigma
                )
        self.joint_icov: np.ndarray | None = None

        if base_sacc_rows is not None:
            overlap = set(np.asarray(base_sacc_rows, dtype=int).tolist()) & set(
                sr_data.sacc_rows.tolist()
            )
            if overlap:
                raise ValueError(
                    f"shear-ratio gamma_t points overlap with base 2pt data vector "
                    f"({len(overlap)} shared SACC rows); tighten r_max below lens_r_min['GL']"
                )

        if self.include_cross_cov:
            if base_sacc is None or base_sacc_rows is None:
                raise ValueError(
                    "include_cross_cov=True requires base_sacc and base_sacc_rows"
                )
            cov_full = np.asarray(base_sacc.covariance.dense, dtype=float)
            c_mm = np.asarray(base_vector.cov, dtype=float)
            c_mr = (
                cov_full[np.ix_(base_sacc_rows, sr_data.sacc_rows)]
                @ sr_data.jacobian.T
            )
            c_rr = np.asarray(sr_data.cov, dtype=float)
            c_joint = np.block([[c_mm, c_mr], [c_mr.T, c_rr]])
            c_joint = 0.5 * (c_joint + c_joint.T)
            # Correlation-scaled Cholesky inversion avoids ill-conditioning across
            # xi (~1e-12 variance) and shear ratios (~1e-3 variance).
            diag_j = np.diag(c_joint)
            if not np.all(diag_j > 0.0):
                raise ValueError("joint 2pt+SR covariance diagonal must be strictly positive")
            scale_j = np.sqrt(diag_j)
            corr_j = c_joint / np.outer(scale_j, scale_j)
            try:
                fac_j = cho_factor(corr_j)
            except np.linalg.LinAlgError as exc:
                raise ValueError(
                    "joint 2pt+SR covariance is not symmetric positive definite"
                ) from exc
            ic_joint = cho_solve(fac_j, np.eye(len(diag_j))) / np.outer(scale_j, scale_j)
            ic_joint = 0.5 * (ic_joint + ic_joint.T)
            # Apply base_vector's point-mass / constant-offset marginalization consistently
            if base_vector.point_mass_templates is not None:
                u_base_pm = np.asarray(base_vector.point_mass_templates, dtype=float)
                if self.point_mass_sr and base_vector.point_mass_mode == "geometric":
                    base_lenses = sorted(
                        {int(gi) for _, gi, _, _ in base_vector.gammat_meta}
                    )
                    sr_lenses, u_sr_pm = _sr_point_mass_templates(
                        sr_data, correction_reference
                    )
                    all_lenses = sorted(set(base_lenses) | set(sr_lenses))
                    u_pm = np.zeros(
                        (len(self.base_data) + sr_data.n_ratios, len(all_lenses)),
                        dtype=float,
                    )
                    for k, lb in enumerate(all_lenses):
                        if lb in base_lenses:
                            u_pm[: len(self.base_data), k] = u_base_pm[
                                :, base_lenses.index(lb)
                            ]
                        if lb in sr_lenses:
                            u_pm[len(self.base_data) :, k] = u_sr_pm[
                                :, sr_lenses.index(lb)
                            ]
                else:
                    u_pm = np.vstack(
                        [
                            u_base_pm,
                            np.zeros((sr_data.n_ratios, u_base_pm.shape[1])),
                        ]
                    )
                ic_joint = point_mass_icov(
                    ic_joint, u_pm, prior_sigma=point_mass_sigma
                )
            elif self.point_mass_sr:
                _, u_sr_pm = _sr_point_mass_templates(sr_data, correction_reference)
                if u_sr_pm.shape[1] > 0:
                    u_pm = np.vstack(
                        [np.zeros((len(self.base_data), u_sr_pm.shape[1])), u_sr_pm]
                    )
                    ic_joint = point_mass_icov(
                        ic_joint, u_pm, prior_sigma=point_mass_sigma
                    )
            if base_vector.white_templates is not None:
                u_w = np.vstack(
                    [
                        base_vector.white_templates,
                        np.zeros(
                            (sr_data.n_ratios, base_vector.white_templates.shape[1])
                        ),
                    ]
                )
                ic_joint = point_mass_icov(ic_joint, u_w)
            self.joint_icov = 0.5 * (ic_joint + ic_joint.T)

        self._jit_chi2 = jax.jit(self._chi2_with_status)
        self._jit_loglike = jax.jit(self._loglike_with_box)

    @property
    def labels(self) -> list:
        return list(self.base_vector.labels) + list(self.sr_data.labels)

    def params(self, values: dict[str, float]) -> np.ndarray:
        return self.space.array(values)

    def array(self, values: dict[str, float]) -> np.ndarray:
        return self.space.array(values)

    def cosmology(self, theta) -> dict:
        return self.base_theory.cosmology(self.space.getter(theta))

    def _predict_both(self, get_param):
        if self._share_pert:
            pert = self.base_theory._make_perturbations(
                self.base_theory.cosmology(get_param)
            )
            if self.base_vector.nbody_power:
                pert = pert.with_nbody_power(get_param("nbody_spread", 0.0))
            in_box = pert.in_box()

            nz_b, res_b = self.base_theory.nz_model.evaluate(get_param)
            cls_b = self.base_theory._project(get_param, pert, nz_b)
            bands_b = jnp.einsum("pbl,pl->pb", self.base_theory._operators, cls_b).reshape(-1)
            vec_b = bands_b[self.base_theory._selection]
            for sys in self.base_vector.systematics:
                vec_b = sys.apply(vec_b, get_param, self.base_theory.wl_bins)

            nz_s, res_s = self.sr_theory.nz_model.evaluate(get_param)
            cls_s = self.sr_theory._project(get_param, pert, nz_s)
            bands_s = jnp.einsum("pbl,pl->pb", self.sr_theory._operators, cls_s).reshape(-1)
            gt_s = bands_s[self.sr_theory._selection]
            ratios = _ratios_from_gammat_jax(
                gt_s, self.sr_data.specs, self.sr_data.method
            )
            residual = jnp.maximum(res_b, res_s)
            return vec_b, ratios, dict(residual=residual, in_box=in_box)

        vec_b, st_b = self.base_theory.predict_vector(get_param)
        gt_s, st_s = self.sr_theory.predict_vector(get_param)
        ratios = _ratios_from_gammat_jax(gt_s, self.sr_data.specs, self.sr_data.method)
        status = dict(
            residual=jnp.maximum(st_b["residual"], st_s["residual"]),
            in_box=st_b["in_box"] & st_s["in_box"],
        )
        return vec_b, ratios, status

    def model(self, theta):
        return self._predict_both(self.space.getter(theta))[0]

    def model_sr(self, theta):
        return self._predict_both(self.space.getter(theta))[1]

    def _chi2_with_status(self, theta):
        vec_b, ratios, status = self._predict_both(self.space.getter(theta))
        d_b = vec_b - jnp.asarray(self.base_data, dtype=float)
        d_s = ratios - jnp.asarray(self.sr_obs, dtype=float)
        if self.include_cross_cov and self.joint_icov is not None:
            d_all = jnp.concatenate([d_b, d_s])
            chi2 = d_all @ (jnp.asarray(self.joint_icov, dtype=float) @ d_all)
        else:
            chi2 = d_b @ (jnp.asarray(self.base_icov, dtype=float) @ d_b) + d_s @ (
                jnp.asarray(self.sr_icov, dtype=float) @ d_s
            )
        valid = (status["residual"] < 1e-9) & jnp.isfinite(chi2)
        if self.enforce_box:
            valid = valid & status["in_box"]
        return chi2, valid, status["in_box"]

    def chi2(self, theta):
        return self._jit_chi2(jnp.asarray(theta, dtype=float))[0]

    def chi2_parts(self, theta) -> tuple[float, float]:
        """Individual ``(chi2_base, chi2_sr)`` under block-diagonal covariances."""
        vec_b, ratios, _ = self._predict_both(
            self.space.getter(jnp.asarray(theta, dtype=float))
        )
        d_b = np.asarray(vec_b, float) - self.base_data
        d_s = np.asarray(ratios, float) - self.sr_obs
        return float(d_b @ (self.base_icov @ d_b)), float(d_s @ (self.sr_icov @ d_s))

    def log_volume(self, theta):
        if not self.sigma8_power:
            return 0.0
        return self.sigma8_power * jnp.log(self.derived(theta)[0])

    def _loglike_with_box(self, theta):
        def _ll_raw(t):
            chi2, valid, in_box = self._chi2_with_status(t)
            ll = -0.5 * chi2
            if self.sigma8_power:
                sig8 = self.derived(t)[0]
                valid = valid & jnp.isfinite(sig8) & (sig8 > 0.0)
                ll = ll + self.sigma8_power * jnp.log(jnp.where(valid, sig8, 1.0))
            return ll, (valid, in_box)

        @jax.custom_vjp
        def _eval(t):
            ll, (valid, in_box) = _ll_raw(t)
            return jnp.where(valid, ll, -1e300), in_box

        def _fwd(t):
            ll, vjp_fn, (valid, in_box) = jax.vjp(_ll_raw, t, has_aux=True)
            return (jnp.where(valid, ll, -1e300), in_box), (valid, vjp_fn)

        def _bwd(res, g):
            valid, vjp_fn = res
            g_ll, _ = g
            (g_t,) = vjp_fn(jnp.where(valid, g_ll, 0.0))
            return (jnp.where(valid, g_t, 0.0),)

        _eval.defvjp(_fwd, _bwd)
        return _eval(theta)

    def loglike(self, theta):
        return self._jit_loglike(jnp.asarray(theta, dtype=float))[0]

    def derived(self, theta):
        get_param = self.space.getter(theta)
        base = self.base_theory.derived(get_param)
        if not self.space.transformed_names:
            return base
        extra = jnp.stack([get_param(n, np.nan) for n in self.space.transformed_names])
        return jnp.concatenate([base, extra])

    def fill(self, theta) -> tuple[np.ndarray, np.ndarray]:
        """Set both 2pt and SR data vectors to the model at ``theta`` (noiseless check)."""
        t = jnp.asarray(theta, dtype=float)
        vec_b, ratios = jax.jit(lambda x: self._predict_both(self.space.getter(x))[:2])(t)
        self.base_data = np.asarray(vec_b, dtype=float)
        self.sr_obs = np.asarray(ratios, dtype=float)
        self._jit_chi2 = jax.jit(self._chi2_with_status)
        self._jit_loglike = jax.jit(self._loglike_with_box)
        return self.base_data, self.sr_obs

    @staticmethod
    def _batched(single, chunk: int | None):
        return Likelihood._batched(single, chunk)

    def batched_loglike(self, *, chunk: int | None = None):
        return self._batched(self._loglike_with_box, chunk)

    def batched_derived(self, *, chunk: int | None = None):
        return self._batched(self.derived, chunk)


def reads_any(vectors: Sequence[DataVector], name: str) -> bool:
    """Whether any :class:`DataVector` in ``vectors`` consumes parameter ``name``."""
    return any(reads(v, name) for v in vectors)


def build_probe_shear_ratio(
    probe: Mapping[str, Any],
    s,
    fixed: Mapping[str, float],
    *,
    nz_modes=None,
    config_dir: str | None = None,
    expect_blind: str = "none",
    default_grid: str | None = "reporting",
) -> tuple[ShearRatioData, bool, bool, bool]:
    """Build :class:`ShearRatioData` from a ``probe.shear_ratio`` config section.

    Returns ``(sr_data, include_cross_cov, standalone, point_mass_sr)``.
    """
    raw = probe["shear_ratio"]
    if raw is True:
        sr_cfg: dict[str, Any] = {}
    elif isinstance(raw, Mapping):
        sr_cfg = dict(raw)
    else:
        raise TypeError("probe.shear_ratio must be a boolean or mapping")

    unknown = sorted(set(sr_cfg) - SHEAR_RATIO_KEYS)
    if unknown:
        raise ValueError(f"unknown keys of probe.shear_ratio: {unknown}")

    sr_sacc = s
    same_sacc = True
    if sr_cfg.get("sacc") is not None:
        from pathlib import Path

        ext = sr_cfg["sacc"]
        if isinstance(ext, (str, Path)):
            p = Path(ext)
            if not p.is_absolute() and config_dir is not None:
                p = Path(config_dir) / p
            sr_sacc = sacc_io.load(str(p), blind=expect_blind)
        else:
            sr_sacc = ext
        same_sacc = sr_sacc is s

    include_cross_cov = bool(sr_cfg.get("include_cross_cov", False))
    if include_cross_cov and not same_sacc:
        raise ValueError(
            "include_cross_cov=True requires shear ratios to come from the same SACC"
        )
    standalone = bool(sr_cfg.get("standalone", False))
    point_mass_sr = bool(sr_cfg.get("point_mass_sr", False))

    pass_keys = (
        "r_min",
        "r_max",
        "theta_min",
        "theta_max",
        "theta_min_geom",
        "geometric_pairs",
        "theta_bounds",
        "lens_bins",
        "source_bins",
        "ref_source_bin",
        "ratios",
        "min_ref_snr",
        "method",
        "cov_method",
        "n_mc",
        "mc_seed",
        "modeling_cov",
        "boost_frac_err",
        "boost_values",
        "fiducial",
        "grid",
    )
    sr_kw = {k: sr_cfg[k] for k in pass_keys if k in sr_cfg}
    if "grid" not in sr_kw:
        sr_kw["grid"] = default_grid

    sr_data = build_shear_ratio_data(
        sr_sacc,
        engine=probe["engine"],
        reference=probe.get("reference"),
        fixed=fixed,
        xi_operator=probe.get("xi_operator", "angular"),
        xi_lmax=probe.get("xi_lmax", operators.DEFAULT_REALSPACE_LMAX),
        ia_model=probe.get("ia_model", "NLA"),
        ia_z_pivot=probe.get("ia_z_pivot", 0.62),
        magnification=probe.get("magnification", False),
        nonlinear_bias=probe.get("nonlinear_bias", False),
        nlbias_coevolution=probe.get("nlbias_coevolution", False),
        n_massive_nu=probe.get("n_massive_nu", 1),
        nz_modes=nz_modes,
        galaxies_trace=probe.get("galaxies_trace", "matter"),
        nbody_power=probe.get("nbody_power", False),
        **sr_kw,
    )
    return sr_data, include_cross_cov, standalone, point_mass_sr
