"""Rung 1 — Noiseless theory vector in UNIONS tomographic SACC format.

Writes a UNIONS tomographic SACC containing exact theory predictions (``xi_pm``,
``pseudo-C_ell``, and ``COSEBIs``, plus optional null channels) from
:mod:`sp_validation.theory` (defaulting to ``config/analysis_cosmology.json``),
inheriting the survey's ``n(z)`` tracers, bandpower windows, angular grids, and
covariance blocks without ever reading the template's blinded data values.

Defining property: read back through :func:`chi2_against_theory` at the same
cosmology, ``chi2 == 0`` to machine precision across every retained statistic.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import sacc

from .. import b_modes, theory
from .. import sacc_io as sio

__all__ = [
    "STATISTIC_FAMILIES",
    "RUNG1_DROPPED_EFFECTS",
    "predict_sacc_theory",
    "build_noiseless_sacc",
    "chi2_against_theory",
]

STATISTIC_FAMILIES: dict[str, tuple[str, ...]] = {
    "xi": (sio.XI_PLUS, sio.XI_MINUS),
    "pseudo_cl": (sio.CL_EE, sio.CL_BB, sio.CL_EB),
    "cosebis": (sio.COSEBI_EE, sio.COSEBI_BB),
    "pure_eb": tuple(sio.PURE_TYPES.values()),
    "rho_tau": (
        *(sio.RHO_PLUS.format(k=k) for k in range(6)),
        *(sio.RHO_MINUS.format(k=k) for k in range(6)),
        *(sio.TAU_PLUS.format(k=k) for k in (0, 2, 5)),
        *(sio.TAU_MINUS.format(k=k) for k in (0, 2, 5)),
    ),
}

_SHEAR_DTYPES = frozenset({sio.XI_PLUS, sio.XI_MINUS, sio.CL_EE, sio.CL_BB, sio.CL_EB})

_NULL_DTYPES = frozenset(
    {
        sio.CL_BB,
        sio.CL_EB,
        sio.COSEBI_BB,
        sio.PURE_TYPES["xip_B"],
        sio.PURE_TYPES["xim_B"],
        *STATISTIC_FAMILIES["rho_tau"],
    }
)

RUNG1_DROPPED_EFFECTS: tuple[str, ...] = (
    "shape_noise",
    "cosmic_variance",
    "mask_and_catalogue_sampling_noise",
    "source_clustering",
    "reduced_shear",
    "non_gaussian_covariance",
    "psf_systematics",
)


def _resolve_cosmology(
    cosmology: str | Path | theory.AnalysisCosmology | Mapping[str, Any] | None,
) -> tuple[dict[str, float], str]:
    """Resolve ``cosmology`` through :mod:`sp_validation.theory`."""
    if cosmology is None:
        loaded = theory.load_analysis_cosmology()
        origin = (
            str(theory.DEFAULT_ANALYSIS_COSMOLOGY_PATH.resolve())
            if theory.DEFAULT_ANALYSIS_COSMOLOGY_PATH.exists()
            else loaded.source
        )
        return loaded.to_params(), origin
    if isinstance(cosmology, (str, Path)):
        path = Path(cosmology)
        raw = json.loads(path.read_text())
        return theory.normalize_params(raw), str(path.resolve())
    if isinstance(cosmology, theory.AnalysisCosmology):
        return cosmology.to_params(), cosmology.source
    if isinstance(cosmology, Mapping):
        return theory.normalize_params(cosmology), str(
            cosmology.get("source", "<dict>")
        )
    raise TypeError(f"Unsupported cosmology source: {type(cosmology).__name__}")


def _predict_xi_on_grid(
    params: dict[str, float],
    s: sacc.Sacc,
    tracers: tuple[str, str],
    theta_arcmin: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Theory ``(xi+, xi-)`` for one SACC tracer pair on ``theta_arcmin``."""
    t_a = s.tracers[tracers[0]]
    t_b = s.tracers[tracers[1]]
    if getattr(t_a, "nz", None) is None or getattr(t_b, "nz", None) is None:
        raise ValueError(f"Tracers {tracers} must carry n(z) distributions")
    if np.array_equal(t_a.z, t_b.z):
        xip, xim = theory.xi_pm(params, t_a.z, t_a.nz, theta_arcmin, nz_b=t_b.nz)
        return np.asarray(xip, dtype=float), np.asarray(xim, dtype=float)
    # Distinct z grids: interpolate tracer_b onto the union grid.
    z_grid = np.union1d(np.asarray(t_a.z, dtype=float), np.asarray(t_b.z, dtype=float))
    nz_a = np.interp(z_grid, t_a.z, t_a.nz, left=0.0, right=0.0)
    nz_b = np.interp(z_grid, t_b.z, t_b.nz, left=0.0, right=0.0)
    xip, xim = theory.xi_pm(params, z_grid, nz_a, theta_arcmin, nz_b=nz_b)
    return np.asarray(xip, dtype=float), np.asarray(xim, dtype=float)


def _predict_cosebis_group(
    params: dict[str, float],
    s: sacc.Sacc,
    rows: np.ndarray,
    integration_grid: tuple[float, float, int],
    operator_cache: dict[tuple[float, float, int], np.ndarray],
) -> np.ndarray:
    """Theory COSEBIs E_n (and zero B_n) via the UNIONS quadrature operator."""
    dp0 = s.data[rows[0]]
    theta_min = float(dp0.tags["theta_min"])
    theta_max = float(dp0.tags["theta_max"])
    modes = np.array([int(s.data[i].tags["n"]) for i in rows], dtype=int)
    nmodes = int(modes.max())
    min_sep, max_sep, nbins_int = integration_grid
    left_edges, right_edges = b_modes.log_bin_edges(min_sep, max_sep, nbins_int)
    theta_centres = np.sqrt(left_edges * right_edges)

    cache_key = (theta_min, theta_max, nmodes)
    if cache_key not in operator_cache:
        operator_cache[cache_key] = b_modes.cosebis_operator(
            theta_centres, left_edges, right_edges, (theta_min, theta_max), nmodes
        )
    op = operator_cache[cache_key]
    xip_fine, xim_fine = _predict_xi_on_grid(params, s, dp0.tracers, theta_centres)
    eb = op @ np.concatenate([xip_fine, xim_fine])
    en = eb[:nmodes]
    out = np.zeros(len(rows), dtype=float)
    for k, i in enumerate(rows):
        if s.data[i].data_type == sio.COSEBI_EE:
            out[k] = float(en[int(s.data[i].tags["n"]) - 1])
    return out


def predict_sacc_theory(
    s: sacc.Sacc,
    cosmology: str | Path | theory.AnalysisCosmology | Mapping[str, Any] | None = None,
    *,
    integration_grid: tuple[float, float, int] = (0.08, 300.0, 1000),
) -> np.ndarray:
    """Evaluate the exact noiseless theory vector matching every row of ``s``.

    Delegates ``xi_pm`` and windowed ``pseudo-C_ell`` to
    :func:`sp_validation.theory.shear` and evaluates ``COSEBIs`` via
    :func:`sp_validation.theory.xi_pm` and :func:`sp_validation.b_modes.cosebis_operator`.
    Reads only ``s.tracers``, data types, and point tags; never inspects ``s.mean``.
    """
    params, _ = _resolve_cosmology(cosmology)
    out = np.zeros(len(s.data), dtype=float)

    shear_rows: list[int] = []
    cosebi_groups: dict[tuple[tuple[str, str], float, float], list[int]] = {}

    for i, dp in enumerate(s.data):
        dt = dp.data_type
        if dt in _SHEAR_DTYPES:
            shear_rows.append(i)
        elif dt in (sio.COSEBI_EE, sio.COSEBI_BB):
            key = (
                dp.tracers,
                float(dp.tags["theta_min"]),
                float(dp.tags["theta_max"]),
            )
            cosebi_groups.setdefault(key, []).append(i)
        elif dt in _NULL_DTYPES:
            continue
        elif dt in (
            sio.PURE_TYPES["xip_E"],
            sio.PURE_TYPES["xim_E"],
            sio.PURE_TYPES["xip_amb"],
            sio.PURE_TYPES["xim_amb"],
        ):
            raise ValueError(
                f"Pure-E/B prediction requires an integration-grid weight vector; "
                f"exclude 'pure_eb' from statistics or supply pure_eb externally (got {dt})"
            )
        else:
            raise ValueError(f"No noiseless theory prediction for data_type={dt!r}")

    if shear_rows:
        sub = sacc.Sacc()
        for name, tracer in s.tracers.items():
            sub.tracers[name] = tracer
        for i in shear_rows:
            dp = s.data[i]
            sub.add_data_point(dp.data_type, dp.tracers, 0.0, **dp.tags)
        out[np.asarray(shear_rows, dtype=int)] = theory.shear(params, sub)

    op_cache: dict[tuple[float, float, int], np.ndarray] = {}
    for rows in cosebi_groups.values():
        idx = np.asarray(rows, dtype=int)
        out[idx] = _predict_cosebis_group(params, s, idx, integration_grid, op_cache)

    return out


def _extract_covariance_submatrix(
    cov: sacc.covariance.BaseCovariance, indices: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Slice a SACC covariance cleanly onto ``indices``, preserving block structure."""
    indices = np.asarray(indices, dtype=int)
    pos = {int(old): new for new, old in enumerate(indices)}

    if isinstance(cov, sacc.covariance.BlockDiagonalCovariance):
        new_blocks: list[tuple[np.ndarray, np.ndarray]] = []
        cursor = 0
        for block in cov.blocks:
            block_arr = np.asarray(block, dtype=float)
            n_b = block_arr.shape[0]
            old_idx = np.arange(cursor, cursor + n_b, dtype=int)
            cursor += n_b
            local_keep = [k for k, o in enumerate(old_idx) if int(o) in pos]
            if not local_keep:
                continue
            mapped = np.array([pos[int(old_idx[k])] for k in local_keep], dtype=int)
            sub = block_arr[np.ix_(local_keep, local_keep)]
            order = np.argsort(mapped)
            new_blocks.append((mapped[order], sub[np.ix_(order, order)]))
        new_blocks.sort(key=lambda pair: int(pair[0][0]))
        return new_blocks

    dense = np.asarray(cov.dense, dtype=float)
    return [(np.arange(len(indices), dtype=int), dense[np.ix_(indices, indices)])]


def build_noiseless_sacc(
    template: sacc.Sacc | str | Path,
    cosmology: str | Path | theory.AnalysisCosmology | Mapping[str, Any] | None = None,
    *,
    statistics: Sequence[str] = ("xi", "pseudo_cl", "cosebis"),
    include_nulls: bool = True,
    integration_grid: tuple[float, float, int] = (0.08, 300.0, 1000),
    origin: str | None = None,
) -> sacc.Sacc:
    """Build a Rung-1 noiseless theory SACC from a survey template SACC.

    Parameters
    ----------
    template : sacc.Sacc or path-like
        Template SACC supplying tracers (``n(z)``), bandpower windows, angular
        grids, and covariance. Its blinded data values are never read.
    cosmology : path-like, AnalysisCosmology, mapping, or None
        Cosmology source; ``None`` loads ``config/analysis_cosmology.json`` via
        :func:`sp_validation.theory.load_analysis_cosmology`.
    statistics : sequence of str
        Statistic families to include (subset of ``'xi'``, ``'pseudo_cl'``,
        ``'cosebis'``, ``'rho_tau'``).
    include_nulls : bool
        If ``True`` (default), keep B-mode / EB null channels (set to 0.0) in
        the retained families so the vector layout matches the real data blocks.
    integration_grid : tuple of (min_sep, max_sep, nbins)
        Fine log-spaced θ grid (arcmin) used for the COSEBIs quadrature operator.
    origin : str, optional
        Human-readable provenance string stored in ``s.metadata['origin']``.

    Returns
    -------
    sacc.Sacc
        Unblinded (``blind='none'``) noiseless theory SACC with exact windows
        and covariance.
    """
    src = (
        sacc.Sacc.load_fits(str(template))
        if isinstance(template, (str, Path))
        else template
    )
    unknown = set(statistics) - set(STATISTIC_FAMILIES)
    if unknown:
        raise ValueError(
            f"Unknown statistic families {sorted(unknown)}; "
            f"choose from {sorted(STATISTIC_FAMILIES)}"
        )
    allowed: set[str] = set()
    for fam in statistics:
        allowed.update(STATISTIC_FAMILIES[fam])
    if not include_nulls:
        allowed -= _NULL_DTYPES

    keep_idx = np.array(
        [i for i, dp in enumerate(src.data) if dp.data_type in allowed], dtype=int
    )
    if len(keep_idx) == 0:
        raise ValueError(
            f"Template SACC has no data points matching statistics={list(statistics)}"
        )

    params, cosmo_origin = _resolve_cosmology(cosmology)
    out = sacc.Sacc()
    for name, tracer in src.tracers.items():
        out.tracers[name] = tracer

    for i in keep_idx:
        dp = src.data[int(i)]
        out.add_data_point(dp.data_type, dp.tracers, 0.0, **dp.tags)

    values = predict_sacc_theory(out, params, integration_grid=integration_grid)
    for dp, val in zip(out.data, values, strict=True):
        dp.value = float(val)

    if src.covariance is not None:
        blocks = _extract_covariance_submatrix(src.covariance, keep_idx)
        out = sio.assemble_covariance(out, blocks)

    out.metadata["synthetic_rung"] = "rung1_noiseless"
    out.metadata["cosmology"] = json.dumps(
        {**params, "source": cosmo_origin}, sort_keys=True
    )
    out.metadata["statistics"] = json.dumps(list(statistics))
    out.metadata["dropped_effects"] = json.dumps(list(RUNG1_DROPPED_EFFECTS))
    out.metadata["origin"] = (
        origin or f"Rung-1 noiseless theory vector ({cosmo_origin})"
    )
    if isinstance(template, (str, Path)):
        out.metadata["template_sacc"] = str(Path(template).resolve())
    return out


def chi2_against_theory(
    s: sacc.Sacc,
    cosmology: str | Path | theory.AnalysisCosmology | Mapping[str, Any] | None = None,
    *,
    statistics: Sequence[str] | None = None,
    integration_grid: tuple[float, float, int] = (0.08, 300.0, 1000),
) -> dict[str, Any]:
    """Compute ``chi2 = (d - t)^T C^{-1} (d - t)`` for a SACC against theory.

    Uses the covariance's block-diagonal structure directly when available so
    evaluation is fast and numerically exact.
    """
    if s.covariance is None:
        raise ValueError("SACC has no covariance; cannot evaluate chi2")

    theory_vec = predict_sacc_theory(s, cosmology, integration_grid=integration_grid)
    data = np.asarray(s.mean, dtype=float)
    residual = data - theory_vec

    if statistics is not None:
        allowed: set[str] = set()
        for fam in statistics:
            allowed.update(STATISTIC_FAMILIES[fam])
        keep = np.array(
            [i for i, dp in enumerate(s.data) if dp.data_type in allowed], dtype=int
        )
    else:
        keep = np.arange(len(s.data), dtype=int)

    blocks = _extract_covariance_submatrix(s.covariance, keep)
    r_sub = residual[keep]
    total_chi2 = 0.0
    for idx, block in blocks:
        rb = r_sub[idx]
        total_chi2 += float(rb @ np.linalg.solve(block, rb))

    per_family: dict[str, dict[str, float | int]] = {}
    for fam, dtypes in STATISTIC_FAMILIES.items():
        fam_idx = np.array(
            [i for i in keep if s.data[int(i)].data_type in dtypes], dtype=int
        )
        if len(fam_idx) == 0:
            continue
        fam_blocks = _extract_covariance_submatrix(s.covariance, fam_idx)
        r_fam = residual[fam_idx]
        fam_chi2 = 0.0
        for idx, block in fam_blocks:
            rb = r_fam[idx]
            fam_chi2 += float(rb @ np.linalg.solve(block, rb))
        per_family[fam] = {
            "chi2": fam_chi2,
            "dof": int(len(fam_idx)),
            "max_abs_diff": float(np.max(np.abs(r_fam))),
        }

    return {
        "chi2": total_chi2,
        "dof": int(len(keep)),
        "max_abs_diff": float(np.max(np.abs(r_sub))),
        "per_family": per_family,
    }
