"""Catalogue-painted lightcone mocks backed by ``fwdmodel`` (``cailmdaley/forward-model``).

Thin UNIONS survey-I/O and catalogue-schema adapter over :mod:`fwdmodel`:

1. **Shell spectra & lightcone sky** (:func:`prepare_lensing_spectra`,
   :func:`draw_convergence`, :func:`generate_lensing_maps`):
   - Total-matter CAMB shell spectra via
     :func:`fwdmodel.lensing.camb_matter_shell_cls` (``target="delta_tot"``).
   - Differentiable Gauss-Newton lognormal solver and thin-shell PD
     regularization via :func:`fwdmodel.lognormal.solve_gaussian_spectra` and
     :func:`fwdmodel.lognormal.ensure_positive_definite`.
   - Born convergence projection via :mod:`fwdmodel.lensing` and optional
     Rung-4 Hoffman-Ribak conditioning via :mod:`fwdmodel.condition`.
2. **Off-grid catalogue painting & PSF-leakage injection** (:func:`paint_shear`,
   :func:`paint_catalogue`):
   - Evaluates convergence and shear at exact galaxy ``(RA, Dec)`` via
     :func:`fwdmodel.catalog.paint_sources` (grouping galaxies by ``tomo_bin``
     with ``block_size=None`` so ``ducc0`` synthesizes each bin in a single pass).
   - Injects scalar or per-bin PSF leakage ``alpha_b e_PSF + beta_b de_PSF``
     and additive bias via :func:`fwdmodel.catalog.inject_systematics`.
   - Handles UNIONS FITS/HDF5/HATS streaming, per-bin metacal recalibration
     (``R_k^{-1} R_all`` from ``response.json``), star-binned PSF residual
     maps, allowlisted output schema, and atomic HDF5 output.
"""

from __future__ import annotations

import functools
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from sp_validation.mocks.constrained import _shell_geometry_from_camb
from sp_validation.mocks.glass import (
    build_camb_params,
    build_shells,
    growth_factor,
)

__all__ = [
    "CORRELATION_FLOOR",
    "source_shell_weights",
    "projected_convergence_weights",
    "projected_theory",
    "solve_shell_spectra",
    "check_gaussian_solve",
    "positive_correlations",
    "prepare_lensing_spectra",
    "shear_alm",
    "read_sky",
    "evaluate_alm",
    "draw_convergence",
    "draw_convergence_alms",
    "generate_lensing_maps",
    "draw_b_mode_alm",
    "b_mode_cl",
    "psf_residual_map_from_stars",
    "paint_shear",
    "paint_catalogue",
]

# Largest tolerated scale-relative difference between achieved and requested.
SOLVER_TOLERANCE = 1e-4

# Smallest eigenvalue allowed in the shells' Gaussian correlation matrix.
CORRELATION_FLOOR = 0.01

# Mock shapes are written under the shape columns and these calibrated aliases.
ALIASES = ("e1_leak_corrected", "e2_leak_corrected")
# Optional streaming block size; default None paints one full SHT per bin.
BLOCK_SIZE: int | None = None


def _import_fwdmodel():
    import jax

    jax.config.update("jax_enable_x64", True)
    import fwdmodel

    return jax, fwdmodel


def _to_symmetric_matrix(spectra, nshells: int | None = None) -> np.ndarray:
    """Convert either a ``(S, S, nl)`` array or a GLASS lower-triangular list to ``(S, S, nl)``."""
    if isinstance(spectra, np.ndarray) and spectra.ndim == 3:
        return np.asarray(spectra, dtype=np.float64)
    import glass

    pairs = list(glass.enumerate_spectra(spectra))
    n_s = (1 + max(i for i, _, _ in pairs)) if nshells is None else int(nshells)
    nell = max((len(cl) for _, _, cl in pairs), default=0)
    mat = np.zeros((n_s, n_s, nell), dtype=np.float64)
    for i, j, cl in pairs:
        if len(cl):
            mat[i, j, : len(cl)] = cl
            mat[j, i, : len(cl)] = cl
    return mat


def source_shell_weights(z, nz, shells):
    """Normalized non-negative GLASS partition of a single source n(z)."""
    import glass

    z, nz = np.asarray(z), np.asarray(nz)
    if z.ndim != 1 or nz.shape != z.shape or np.any(np.diff(z) <= 0):
        raise ValueError("n(z) needs matching 1D arrays and increasing redshifts")
    if not np.all(np.isfinite(nz)) or np.any(nz < 0):
        raise ValueError("n(z) must be finite and non-negative")
    norm = np.trapezoid(nz, z)
    if norm <= 0:
        raise ValueError("n(z) has zero integral")
    weights = glass.partition(z, nz / norm, shells)
    return weights / np.sum(weights)


def _nla_shell_prefactors(shells, config):
    """Per-shell NLA intrinsic-alignment prefactor ``-A_ia * rho_c1 * Om0 / D(z_eff)``."""
    if config.ia_bias is None or config.ia_bias == 0.0:
        return np.zeros(len(shells), dtype=float)
    import astropy.constants as const
    import astropy.units as u

    Om0 = config.Om
    c1 = 5e-14 * (u.Mpc**3.0) / u.solMass
    c1_cgs = (c1 * (1.0 / config.h) ** 2.0).cgs
    H0 = (100 * config.h * u.km / u.s / u.Mpc).to(u.s**-1)
    rho_crit = 3 * H0**2 / (8 * np.pi * const.G.cgs)
    rho_c1 = (c1_cgs * rho_crit).to_value(u.dimensionless_unscaled)
    prefactor = -float(config.ia_bias) * rho_c1 * Om0
    z_eff = np.array([float(shell[2]) for shell in shells], dtype=float)
    return prefactor / growth_factor(z_eff, Om0)


def projected_convergence_weights(pars, shells, weights, *, ia_prefactors=None):
    """Linear response of the n(z)-averaged convergence (plus optional NLA) via ``fwdmodel.lensing``."""
    _, fwdmodel = _import_fwdmodel()
    import jax.numpy as jnp

    _, _, z_eff, w_lens, chi, h_over_h0, omega_m0 = _shell_geometry_from_camb(
        pars, shells
    )
    transfer = np.asarray(
        fwdmodel.lensing.born_source_weights(
            jnp.asarray(weights, dtype=jnp.float64),
            jnp.asarray(z_eff),
            jnp.asarray(w_lens),
            jnp.asarray(chi),
            jnp.asarray(h_over_h0),
            omega_m0,
        ),
        dtype=np.float64,
    )
    if ia_prefactors is not None:
        transfer = transfer + np.asarray(weights, dtype=float) * np.asarray(
            ia_prefactors, dtype=float
        )
    return transfer


def projected_theory(cls, transfer, lmax, ncorr=3):
    """Exact shell-ensemble convergence and shear-E spectra.

    ``transfer`` has shape ``(nbins, nshells)`` (1D ``(nshells,)`` is promoted
    to ``(1, nshells)``); ``cl_kk`` and ``cl_ee`` have shape
    ``(nbins, nbins, lmax + 1)``.
    """
    transfer_2d = np.atleast_2d(np.asarray(transfer, dtype=np.float64))
    nbins, nshells = transfer_2d.shape
    mat = _to_symmetric_matrix(cls, nshells=nshells)[:, :, : lmax + 1]
    idx = np.arange(nshells)
    band = np.abs(idx[:, None] - idx[None, :]) <= int(ncorr)
    mat_b = np.where(band[:, :, None], mat, 0.0)
    kk = np.einsum("ai,bj,ijl->abl", transfer_2d, transfer_2d, mat_b)
    ell = np.arange(lmax + 1, dtype=float)
    factor = np.zeros_like(ell)
    factor[2:] = (ell[2:] + 2) * (ell[2:] - 1) / (ell[2:] * (ell[2:] + 1))
    return dict(ell=ell.astype(int), cl_kk=kk, cl_ee=kk * factor)


def solve_shell_spectra(fields, cls, workers=1, *, ncorr=3):
    """Solve lognormal Gaussian shell spectra via ``fwdmodel.lognormal``.

    Accepts either a symmetric ``(S, S, nl)`` array or a GLASS lower-triangular
    list for ``cls``. Returns ``(gaussian, achieved, status)`` in the matching
    container representation.
    """
    _, fwdmodel = _import_fwdmodel()
    import jax.numpy as jnp

    is_array = isinstance(cls, np.ndarray) and cls.ndim == 3
    n_shells = len(fields)
    mat = _to_symmetric_matrix(cls, nshells=n_shells)
    shifts = np.array(
        [float(getattr(f, "lamda", getattr(f, "shift", 1.0))) for f in fields],
        dtype=np.float64,
    )
    gls_j = fwdmodel.lognormal.solve_gaussian_spectra(
        jnp.asarray(mat),
        shifts=jnp.asarray(shifts),
        ncorr=ncorr,
        fix_monopole=bool(np.all(mat[:, :, 0] == 0.0)),
        nthreads=max(1, int(workers)),
    )
    gls_mat = np.asarray(gls_j, dtype=np.float64)

    achieved_mat = np.zeros_like(gls_mat)
    max_lag = (n_shells - 1) if ncorr is None else min(int(ncorr), n_shells - 1)
    for i in range(n_shells):
        for j in range(max(0, i - max_lag), i + 1):
            if np.any(gls_mat[i, j] != 0.0):
                rl = np.asarray(
                    fwdmodel.lognormal.gaussian_to_lognormal_spectrum(
                        jnp.asarray(gls_mat[i, j]),
                        shift1=shifts[i],
                        shift2=shifts[j],
                        nthreads=max(1, int(workers)),
                    ),
                    dtype=np.float64,
                )
                achieved_mat[i, j] = rl
                achieved_mat[j, i] = rl

    if is_array:
        return gls_mat, achieved_mat, np.ones((n_shells, n_shells), dtype=int)

    import glass

    pairs = list(glass.enumerate_spectra(cls))
    gls_list = [
        gls_mat[i, j, : len(c)].copy() if len(c) else c.copy() for i, j, c in pairs
    ]
    ach_list = [
        achieved_mat[i, j, : len(c)].copy() if len(c) else c.copy() for i, j, c in pairs
    ]
    return gls_list, ach_list, np.ones(len(pairs), dtype=int)


def check_gaussian_solve(requested, achieved):
    """Worst residual of the lognormal solve; raises above ``SOLVER_TOLERANCE``.

    Supports both ``(S, S, nl)`` symmetric matrices and GLASS lower-triangular
    lists. Residual per pair is ``max_l |achieved - requested| / sqrt(C_ii C_jj)``.
    """
    if isinstance(requested, np.ndarray) and requested.ndim == 3:
        req = np.asarray(requested, dtype=np.float64)
        ach = np.asarray(achieved, dtype=np.float64)
        n_shells = req.shape[0]
        autos = np.diagonal(req, axis1=0, axis2=1).T  # (S, nl)
        worst = 0.0
        for i in range(n_shells):
            for j in range(i + 1):
                if not np.any(req[i, j] != 0.0):
                    continue
                scale = np.sqrt(np.abs(autos[i] * autos[j]))
                keep = scale > 0
                if np.any(keep):
                    res = np.abs(ach[i, j, keep] - req[i, j, keep]) / scale[keep]
                    worst = max(worst, float(np.max(res, initial=0.0)))
        if worst > SOLVER_TOLERANCE:
            raise ValueError(f"Lognormal solve misses the requested spectra by {worst}")
        return worst

    import glass

    pairs = list(glass.enumerate_spectra(requested))
    autos = {i: np.asarray(cl) for i, j, cl in pairs if i == j}
    worst = 0.0
    for (i, j, wanted), got in zip(pairs, achieved, strict=True):
        if not len(wanted):
            continue
        scale = np.sqrt(np.abs(autos[i] * autos[j]))[: len(wanted)]
        keep = scale > 0
        residual = np.abs(np.asarray(got)[: len(wanted)] - wanted)[keep] / scale[keep]
        worst = max(worst, float(np.max(residual, initial=0.0)))
    if worst > SOLVER_TOLERANCE:
        raise ValueError(f"Lognormal solve misses the requested spectra by {worst}")
    return worst


def positive_correlations(gaussian, *, floor: float = CORRELATION_FLOOR):
    """Shell spectra whose correlation matrix is positive definite at every ell.

    Delegates to :func:`fwdmodel.lognormal.ensure_positive_definite`. Accepts
    either a symmetric ``(S, S, nl)`` array or a GLASS lower-triangular list.
    """
    _, fwdmodel = _import_fwdmodel()
    import jax.numpy as jnp

    if isinstance(gaussian, np.ndarray) and gaussian.ndim == 3:
        gls_pd, factor = fwdmodel.lognormal.ensure_positive_definite(
            jnp.asarray(gaussian, dtype=jnp.float64), floor=floor
        )
        return np.asarray(gls_pd, dtype=np.float64), np.asarray(
            factor, dtype=np.float64
        )

    import glass

    pairs = list(glass.enumerate_spectra(gaussian))
    mat = _to_symmetric_matrix(gaussian)
    gls_pd, factor = fwdmodel.lognormal.ensure_positive_definite(
        jnp.asarray(mat), floor=floor
    )
    gls_pd_np = np.asarray(gls_pd, dtype=np.float64)
    factor_np = np.asarray(factor, dtype=np.float64)
    shrunk = [cl if i == j else gls_pd_np[i, j, : len(cl)].copy() for i, j, cl in pairs]
    return shrunk, factor_np


@functools.lru_cache(maxsize=8)
def _cached_camb_and_shells(
    dx: float,
    zmax: float,
    h: float,
    Om: float,
    Ob: float,
    ns: float,
    sigma8: float,
    mnu: float,
    log_T_AGN: float,
    As_init: float,
    kmax: float,
    lmax: int,
):
    from sp_validation.mocks.glass import GlassMockConfig

    cfg = GlassMockConfig(
        dx=dx,
        zmax=zmax,
        h=h,
        Om=Om,
        Ob=Ob,
        ns=ns,
        sigma8=sigma8,
        mnu=mnu,
        log_T_AGN=log_T_AGN,
        As_init=As_init,
        kmax=kmax,
        harmonic_lmax=lmax,
    )
    pars = build_camb_params(cfg)
    shells = build_shells(cfg, pars)
    return pars, shells


def prepare_lensing_spectra(
    config,
    cache_dir,
    workers=1,
    *,
    shell_transform="lognormal",
    matter_target="delta_tot",
):
    """Cache seed-independent matter/Gaussian spectra and source theory via ``fwdmodel``.

    Uses :func:`fwdmodel.lensing.camb_matter_shell_cls` with
    ``target=matter_target`` (default ``"delta_tot"``, total matter including
    massive neutrinos), :func:`fwdmodel.lognormal.solve_gaussian_spectra`, and
    :func:`fwdmodel.lognormal.ensure_positive_definite`.

    ``weights`` and ``transfer`` have shape ``(nbins, nshells)``, ``cl_kk``
    and ``cl_ee`` have shape ``(nbins, nbins, lmax + 1)``, and
    ``matter_cls`` / ``achieved_cls`` / ``gaussian_cls`` have shape
    ``(nshells, nshells, lmax + 1)``.
    """
    import fcntl
    import hashlib
    import json

    _, fwdmodel = _import_fwdmodel()
    import glass

    if shell_transform not in ("lognormal", "gaussian"):
        raise ValueError("shell_transform must be 'lognormal' or 'gaussian'")
    if matter_target not in ("delta_tot", "delta_nonu", "delta_cdm"):
        raise ValueError(
            "matter_target must be 'delta_tot', 'delta_nonu', or 'delta_cdm'"
        )

    nz_path = Path(config.nz_path)
    physics = {
        key: getattr(config, key)
        for key in (
            "dx",
            "zmax",
            "h",
            "Om",
            "Ob",
            "ns",
            "sigma8",
            "mnu",
            "log_T_AGN",
            "As_init",
            "kmax",
            "limber",
            "ia_bias",
        )
    }
    physics.update(
        lmax=config.lmax,
        ncorr=3,
        engine="fwdmodel",
        shell_transform=shell_transform,
        matter_target=matter_target,
        schema=7,
    )
    digest = hashlib.sha256(
        json.dumps(physics, sort_keys=True).encode() + nz_path.read_bytes()
    ).hexdigest()[:20]
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"cls_{digest}.npz"
    pars, shells = _cached_camb_and_shells(
        float(config.dx),
        float(config.zmax),
        float(config.h),
        float(config.Om),
        float(config.Ob),
        float(config.ns),
        float(config.sigma8),
        float(config.mnu),
        float(config.log_T_AGN),
        float(config.As_init),
        float(config.kmax),
        int(config.lmax),
    )
    with (root / f"cls_{digest}.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            print(f"Computing seed-independent matter spectra: {path}", flush=True)
            matter_key = {
                k: v
                for k, v in physics.items()
                if k not in ("ia_bias", "shell_transform")
            }
            matter_digest = hashlib.sha256(
                json.dumps(matter_key, sort_keys=True).encode()
            ).hexdigest()[:20]
            matter_path = root / f"matter_{matter_digest}.npz"
            if matter_path.exists():
                with np.load(matter_path) as saved:
                    matter_cls = np.asarray(saved["matter_cls"], dtype=np.float64)
            else:
                matter_cls = fwdmodel.lensing.camb_matter_shell_cls(
                    pars,
                    config.lmax,
                    shells,
                    target=matter_target,
                    limber=config.limber,
                    kmax=config.kmax,
                )
                matter_tmp = matter_path.with_suffix(f".tmp.{os.getpid()}.npz")
                np.savez(matter_tmp, matter_cls=matter_cls)
                matter_tmp.replace(matter_path)

            nz = np.loadtxt(nz_path)
            if nz.ndim != 2 or nz.shape[1] < 2:
                raise ValueError("n(z) needs a redshift and one column per source bin")
            if np.any(nz[nz[:, 0] > config.zmax, 1:] > 0):
                raise ValueError("zmax truncates nonzero source n(z)")

            ia_pref = _nla_shell_prefactors(shells, config)
            weights = np.array(
                [source_shell_weights(nz[:, 0], column, shells) for column in nz.T[1:]]
            )
            transfer = np.array(
                [
                    projected_convergence_weights(
                        pars, shells, w, ia_prefactors=ia_pref
                    )
                    for w in weights
                ]
            )
            theory_out = projected_theory(matter_cls, transfer, config.lmax, ncorr=3)

            # Mask beyond ncorr=3 for the Gaussian shell solve
            n_shells = len(shells)
            idx = np.arange(n_shells)
            band = np.abs(idx[:, None] - idx[None, :]) <= 3
            requested = np.where(band[:, :, None], matter_cls, 0.0)
            shifts = np.array(
                [
                    float(getattr(f, "lamda", 1.0))
                    for f in glass.lognormal_fields(shells)
                ],
                dtype=np.float64,
            )

            if shell_transform == "lognormal":
                gls_mat, achieved_mat, solver_info = solve_shell_spectra(
                    glass.lognormal_fields(shells), requested, workers=workers, ncorr=3
                )
            else:
                gls_mat = requested.copy()
                achieved_mat = requested.copy()
                solver_info = np.ones((n_shells, n_shells), dtype=int)

            gls_mat, shrinkage = positive_correlations(gls_mat)
            # Zero beyond ncorr after PD scaling
            gls_mat = np.where(band[:, :, None], gls_mat, 0.0)

            _, _, z_eff, w_lens, chi, h_over_h0, omega_m0 = _shell_geometry_from_camb(
                pars, shells
            )
            arrays = dict(
                matter_cls=matter_cls,
                achieved_cls=achieved_mat,
                gaussian_cls=gls_mat,
                shifts=shifts,
                solver_info=solver_info,
                cross_shrinkage=shrinkage,
                weights=weights,
                transfer=transfer,
                ia_prefactors=ia_pref,
                z_eff=z_eff,
                w_lens=w_lens,
                chi=chi,
                h_over_h0=h_over_h0,
                omega_m0=np.asarray(omega_m0, dtype=np.float64),
                nshells=n_shells,
                nbins=len(weights),
                **theory_out,
            )
            temporary = path.with_suffix(f".tmp.{os.getpid()}.npz")
            np.savez(temporary, **arrays)
            temporary.replace(path)
            path.with_suffix(".json").write_text(json.dumps(physics, indent=2))
    with np.load(path) as cached:
        spectra = {key: cached[key] for key in cached.files}
    print(f"Using spectra cache: {path}", flush=True)
    n_shells = int(spectra["nshells"])
    idx = np.arange(n_shells)
    band = np.abs(idx[:, None] - idx[None, :]) <= 3
    requested = np.where(band[:, :, None], spectra["matter_cls"], 0.0)
    spectra["solver_residual"] = check_gaussian_solve(
        requested, spectra["achieved_cls"]
    )
    return pars, shells, spectra, path


def shear_alm(kappa_alm):
    """Shear E-mode alm of a convergence alm via ``fwdmodel.lensing.kappa_alm_to_shear_alm``."""
    _, fwdmodel = _import_fwdmodel()
    import jax.numpy as jnp

    sh = fwdmodel.lensing.kappa_alm_to_shear_alm(jnp.asarray(kappa_alm))
    return np.asarray(sh[0], dtype=np.complex128)


def read_sky(maps_dir):
    """The convergence alm saved by ``generate_lensing_maps`` in ``maps_dir``."""
    with np.load(Path(maps_dir) / "kappa_alm.npz") as saved:
        return saved["alm"]


def evaluate_alm(alm, ra, dec, *, epsilon=1e-10, nthreads=1):
    """Non-uniform spherical-harmonic synthesis at sky positions (degrees) via ``fwdmodel.sht``."""
    _, fwdmodel = _import_fwdmodel()
    import jax.numpy as jnp

    alm_arr = np.atleast_2d(np.asarray(alm, dtype=np.complex128))
    if alm_arr.shape[0] not in (1, 2):
        raise ValueError("alm needs one scalar or two (E, B) rows")
    ra_a, dec_a = np.asarray(ra, dtype=float), np.asarray(dec, dtype=float)
    if ra_a.shape != dec_a.shape or ra_a.ndim != 1:
        raise ValueError("Positions must be matching 1D arrays")
    if not (np.all(np.isfinite(ra_a)) and np.all(np.isfinite(dec_a))):
        raise ValueError("Galaxy positions must be finite")
    if np.any(np.abs(dec_a) > 90):
        raise ValueError("Declination lies outside [-90, 90]")
    lmax = fwdmodel.sht.alm_size_to_lmax(alm_arr.shape[1])
    spin = 0 if alm_arr.shape[0] == 1 else 2
    vals = fwdmodel.sht.synthesis_points(
        jnp.asarray(alm_arr[0] if spin == 0 else alm_arr),
        jnp.asarray(ra_a),
        jnp.asarray(dec_a),
        lmax=lmax,
        spin=spin,
        epsilon=epsilon,
        nthreads=int(nthreads),
    )
    out = np.asarray(vals, dtype=np.float64)
    return out[None, :] if spin == 0 else out


def draw_convergence(
    config,
    pars,
    shells,
    spectra,
    *,
    shell_transform="lognormal",
    conditioning=None,
    nthreads=None,
):
    """One seeded sky as ``(nbins, npix)`` source-bin convergence maps via ``fwdmodel``.

    Streams synthesized matter maps one shell at a time via
    ``fwdmodel.sht.alm2map`` and accumulates Born convergence using
    ``fwdmodel.lensing.born_recurrence_coeffs``.
    """
    _, fwdmodel = _import_fwdmodel()
    import jax.numpy as jnp

    from .constrained import generate_conditioned_matter_maps

    if shell_transform not in ("lognormal", "gaussian"):
        raise ValueError("shell_transform must be 'lognormal' or 'gaussian'")

    nthreads = default_threads() if nthreads is None else int(nthreads)
    gls_mat = spectra["gaussian_cls"]
    shifts = spectra.get("shifts", 1.0)
    weights = np.atleast_2d(spectra["weights"])
    ia_pref = spectra.get("ia_prefactors", np.zeros(len(shells), dtype=float))
    npix = fwdmodel.sht.nside2npix(config.nside)
    kappa = np.zeros((len(weights), npix), dtype=np.float64)

    if "z_eff" in spectra and "chi" in spectra:
        z_eff = spectra["z_eff"]
        w_lens = spectra["w_lens"]
        chi = spectra["chi"]
        h_over_h0 = spectra["h_over_h0"]
        omega_m0 = float(spectra["omega_m0"])
    else:
        _, _, z_eff, w_lens, chi, h_over_h0, omega_m0 = _shell_geometry_from_camb(
            pars, shells
        )
    t_arr, f_arr = fwdmodel.lensing.born_recurrence_coeffs(
        jnp.asarray(z_eff),
        jnp.asarray(w_lens),
        jnp.asarray(chi),
        jnp.asarray(h_over_h0),
        omega_m0,
    )
    t_np = np.asarray(t_arr, dtype=np.float64)
    f_np = np.asarray(f_arr, dtype=np.float64)

    matter_iter = generate_conditioned_matter_maps(
        gls_mat,
        len(shells),
        config.nside,
        config.seed,
        conditioning,
        lmax=config.lmax,
        shell_transform=shell_transform,
        shifts=shifts,
        ncorr=3,
        nthreads=nthreads,
    )
    kappa2 = np.zeros(npix, dtype=np.float64)
    kappa3 = np.zeros(npix, dtype=np.float64)
    delta3 = np.zeros(npix, dtype=np.float64)
    for i, delta_i in enumerate(matter_iter):
        delta2, delta3 = delta3, delta_i
        kappa_next = (1.0 - t_np[i]) * kappa2 + t_np[i] * kappa3 + f_np[i] * delta2
        kappa2, kappa3 = kappa3, kappa_next
        kappa_i = kappa3
        if ia_pref[i] != 0.0:
            kappa_i = kappa_i + ia_pref[i] * delta_i
        for total, weight in zip(kappa, weights[:, i], strict=True):
            if weight:
                total += weight * kappa_i
        print(f"Matter shell {i + 1}/{len(shells)}", flush=True)
    return kappa


def _real_to_complex_alm_np(realalm: np.ndarray, lmax: int) -> np.ndarray:
    """Unpack isometric real harmonic vector to complex HEALPix-ordered alm."""
    nalm = (len(realalm) + lmax + 1) // 2
    out = np.empty(nalm, dtype=np.complex128)
    out[: lmax + 1] = realalm[: lmax + 1]
    mp = np.ascontiguousarray(realalm[lmax + 1 :]).view(np.complex128)
    out[lmax + 1 :] = mp * np.sqrt(0.5)
    return out


def draw_convergence_alms(
    config,
    pars,
    shells,
    spectra,
    *,
    grid="gl",
    gl_oversample=1.5,
    shell_transform="lognormal",
    ncorr=3,
    niter=3,
    nthreads=None,
):
    """Stream correlated matter shells directly into ``(nbins, nalm)`` convergence alms.

    Keeps only ``ncorr + 1`` white-noise harmonic latents in memory at once
    (instead of all ``S`` shells), reducing peak RAM at UNIONS production scale
    (``lmax = 8192``, 54 shells) from >58 GB to ~15 GB.

    With ``grid="gl"`` (default) and ``gl_oversample=1.5``, synthesizes shells
    on an oversampled Gauss-Legendre grid and analyzes each bin in a single
    exact pass (``ducc0.sht.analysis_2d``), eliminating thin-shell high-ell
    lognormal aliasing (<0.06% at ell=7500-8192 vs +9.5% at 1.0x) while cutting
    SHT wall time by ~15x relative to GLASS HEALPix. ``grid="healpix"`` uses
    HEALPix RING synthesis and ``niter`` Richardson analysis iterations.
    """
    import ducc0
    import jax.numpy as jnp

    _, fwdmodel = _import_fwdmodel()

    if shell_transform not in ("lognormal", "gaussian"):
        raise ValueError("shell_transform must be 'lognormal' or 'gaussian'")
    grid_key = str(grid).lower()
    if grid_key not in ("gl", "healpix"):
        raise ValueError("grid must be 'gl' or 'healpix'")
    if grid_key == "gl" and float(gl_oversample) < 1.0:
        raise ValueError("gl_oversample must be >= 1.0")

    nthreads = default_threads() if nthreads is None else int(nthreads)
    gls_mat = np.asarray(spectra["gaussian_cls"], dtype=np.float64)
    n_shells = len(shells)
    lmax = int(config.lmax)
    gls_use = gls_mat[:, :, : lmax + 1]
    shifts = np.broadcast_to(
        np.asarray(spectra.get("shifts", 1.0), dtype=np.float64), (n_shells,)
    )
    transfer = np.atleast_2d(np.asarray(spectra["transfer"], dtype=np.float64))
    nbins = transfer.shape[0]

    weights_list = [
        np.asarray(w, dtype=np.float64)
        for w in fwdmodel.lognormal.iternorm_weights(jnp.asarray(gls_use), int(ncorr))
    ]
    diag_gls = np.diagonal(gls_use, axis1=0, axis2=1).T
    ell_grid = np.arange(lmax + 1, dtype=np.float64)
    variances = np.sum(((2.0 * ell_grid + 1.0) / (4.0 * np.pi)) * diag_gls, axis=-1)

    ell_idx, _ = fwdmodel.sht.alm_ell_m(lmax)
    nalm_val = fwdmodel.sht.nalm(lmax)
    n_real = 2 * nalm_val - lmax - 1

    if grid_key == "healpix":
        npix = fwdmodel.sht.nside2npix(config.nside)
        sht_info = ducc0.healpix.Healpix_Base(config.nside, "RING").sht_info()
        kappa_acc = np.zeros((nbins, npix), dtype=np.float64)
        delta_buf = np.empty((1, npix), dtype=np.float64)
    else:
        ntheta, nphi = fwdmodel.sht.gl_shape(lmax, oversample=float(gl_oversample))
        kappa_acc = np.zeros((nbins, ntheta, nphi), dtype=np.float64)
        delta_buf = np.empty((1, ntheta, nphi), dtype=np.float64)

    u_ring: dict[int, np.ndarray] = {}
    alm_buf = np.empty((1, nalm_val), dtype=np.complex128)
    shell_seqs = np.random.SeedSequence(int(config.seed)).spawn(n_shells)

    for i in range(n_shells):
        old = i - int(ncorr) - 1
        if old in u_ring:
            del u_ring[old]
        rng_i = np.random.default_rng(shell_seqs[i])
        u_ring[i] = _real_to_complex_alm_np(
            rng_i.standard_normal(n_real, dtype=np.float64), lmax
        )

        w_i = weights_list[i]
        n_used = w_i.shape[-1]
        j0 = i - n_used + 1
        alm_i = alm_buf[0]
        np.multiply(u_ring[j0], w_i[ell_idx, 0], out=alm_i)
        for r in range(1, n_used):
            alm_i += u_ring[j0 + r] * w_i[ell_idx, r]

        w_col = transfer[:, i]
        if not np.any(w_col != 0.0):
            continue

        if grid_key == "healpix":
            ducc0.sht.synthesis(
                alm=alm_buf,
                map=delta_buf,
                lmax=lmax,
                spin=0,
                nthreads=nthreads,
                **sht_info,
            )
        else:
            ducc0.sht.synthesis_2d(
                alm=alm_buf,
                map=delta_buf,
                lmax=lmax,
                spin=0,
                geometry="GL",
                nthreads=nthreads,
            )

        g_map = delta_buf[0]
        if shell_transform == "lognormal":
            g_map -= 0.5 * variances[i]
            np.expm1(g_map, out=g_map)
            if shifts[i] != 1.0:
                g_map *= shifts[i]

        for b in range(nbins):
            if w_col[b] != 0.0:
                kappa_acc[b] += w_col[b] * g_map

    del u_ring, alm_buf, delta_buf

    kappa_alms = np.empty((nbins, nalm_val), dtype=np.complex128)
    if grid_key == "healpix":
        pix_w = 4.0 * np.pi / npix
        work_map = np.empty((1, npix), dtype=np.float64)
        work_alm = np.empty((1, nalm_val), dtype=np.complex128)
        for b in range(nbins):
            np.multiply(kappa_acc[b], pix_w, out=work_map[0])
            ducc0.sht.adjoint_synthesis(
                map=work_map,
                alm=work_alm,
                lmax=lmax,
                spin=0,
                nthreads=nthreads,
                **sht_info,
            )
            alm_b = work_alm[0].copy()
            for _ in range(int(niter)):
                ducc0.sht.synthesis(
                    alm=alm_b[None, :],
                    map=work_map,
                    lmax=lmax,
                    spin=0,
                    nthreads=nthreads,
                    **sht_info,
                )
                np.subtract(kappa_acc[b], work_map[0], out=work_map[0])
                work_map[0] *= pix_w
                ducc0.sht.adjoint_synthesis(
                    map=work_map,
                    alm=work_alm,
                    lmax=lmax,
                    spin=0,
                    nthreads=nthreads,
                    **sht_info,
                )
                alm_b += work_alm[0]
            kappa_alms[b] = alm_b
    else:
        for b in range(nbins):
            kappa_alms[b] = ducc0.sht.analysis_2d(
                map=kappa_acc[b : b + 1],
                lmax=lmax,
                spin=0,
                geometry="GL",
                nthreads=nthreads,
            )[0]
    return kappa_alms


def generate_lensing_maps(
    config,
    output_dir,
    cache_dir,
    workers=1,
    *,
    write_maps=None,
    shell_transform="lognormal",
    matter_target="delta_tot",
    conditioning=None,
    grid="gl",
    gl_oversample=1.5,
):
    """Save projected convergence alm(s), optional maps, and spectra via ``fwdmodel``."""
    import json
    import time

    _, fwdmodel = _import_fwdmodel()
    import healpy as hp
    import jax.numpy as jnp

    start = time.perf_counter()
    if config.lmax > 3 * config.nside - 1 or config.lmax < 2:
        raise ValueError("lmax must be between 2 and 3*nside-1")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pars, shells, spectra, cache = prepare_lensing_spectra(
        config,
        cache_dir,
        workers=workers,
        shell_transform=shell_transform,
        matter_target=matter_target,
    )
    weights = np.atleast_2d(spectra["weights"])
    nbins = len(weights)
    if write_maps is None:
        write_maps = nbins == 1

    if conditioning is None:
        alms_arr = draw_convergence_alms(
            config,
            pars,
            shells,
            spectra,
            grid=grid,
            gl_oversample=gl_oversample,
            shell_transform=shell_transform,
            nthreads=max(1, int(workers)),
        )
        alms = [alms_arr[b] for b in range(nbins)]
        elms = [shear_alm(a) for a in alms]
        effective_grid = str(grid).lower()
        if write_maps:
            for b in range(nbins):
                kap_map = np.asarray(
                    fwdmodel.sht.alm2map(
                        jnp.asarray(alms[b]),
                        config.nside,
                        lmax=config.lmax,
                        spin=0,
                        nthreads=max(1, int(workers)),
                    ),
                    dtype=np.float32,
                )
                sh_alm = np.stack([elms[b], np.zeros_like(elms[b])], axis=0)
                gamma = np.asarray(
                    fwdmodel.sht.alm2map(
                        jnp.asarray(sh_alm),
                        config.nside,
                        lmax=config.lmax,
                        spin=2,
                        nthreads=max(1, int(workers)),
                    ),
                    dtype=np.float32,
                )
                suffix = "" if nbins == 1 else f"_bin{b + 1}"
                for name, values in (
                    ("kappa", kap_map),
                    ("gamma1", gamma[0]),
                    ("gamma2", gamma[1]),
                ):
                    np.save(out / f"{name}{suffix}.npy", values)
                del kap_map, gamma
    else:
        effective_grid = "healpix"
        kappa = draw_convergence(
            config,
            pars,
            shells,
            spectra,
            shell_transform=shell_transform,
            conditioning=conditioning,
            nthreads=max(1, int(workers)),
        )

        alms, elms = [], []
        for b in range(nbins):
            alm = np.asarray(
                fwdmodel.sht.map2alm(
                    jnp.asarray(kappa[b]),
                    config.lmax,
                    spin=0,
                    niter=3,
                    nthreads=max(1, int(workers)),
                ),
                dtype=np.complex128,
            )
            elm = shear_alm(alm)
            alms.append(alm)
            elms.append(elm)
            if write_maps:
                sh_alm = np.stack([elm, np.zeros_like(elm)], axis=0)
                gamma = np.asarray(
                    fwdmodel.sht.alm2map(
                        jnp.asarray(sh_alm),
                        config.nside,
                        lmax=config.lmax,
                        spin=2,
                        nthreads=max(1, int(workers)),
                    ),
                    dtype=np.float32,
                )
                suffix = "" if nbins == 1 else f"_bin{b + 1}"
                for name, values in (
                    ("kappa", kappa[b]),
                    ("gamma1", gamma[0]),
                    ("gamma2", gamma[1]),
                ):
                    np.save(out / f"{name}{suffix}.npy", values.astype(np.float32))
                del gamma
        del kappa

    np.savez(
        out / "kappa_alm.npz",
        alm=alms[0] if nbins == 1 else np.array(alms),
        nside=config.nside,
        bin_ids=np.arange(1, nbins + 1),
    )

    def _cross(first, second):
        vals = np.array([[hp.alm2cl(a, b) for b in second] for a in first])
        return vals[0, 0] if nbins == 1 else vals

    np.savez(
        out / "spectra.npz",
        ell=spectra["ell"],
        cl_kk=spectra["cl_kk"][0, 0] if nbins == 1 else spectra["cl_kk"],
        cl_ee=spectra["cl_ee"][0, 0] if nbins == 1 else spectra["cl_ee"],
        realization_kk=_cross(alms, alms),
        realization_ee=_cross(elms, elms),
        realization_ke=_cross(alms, elms),
        bin_ids=np.arange(1, nbins + 1),
    )
    metadata = dict(
        config=asdict(config),
        engine="fwdmodel",
        grid=effective_grid,
        gl_oversample=float(gl_oversample) if effective_grid == "gl" else None,
        lmax=config.lmax,
        nbins=nbins,
        shell_transform=shell_transform,
        matter_target=matter_target,
        conditioning_mode=None if conditioning is None else conditioning.mode,
        write_maps=write_maps,
        spectra_cache=str(cache),
        source_weights=weights[0].tolist() if nbins == 1 else weights.tolist(),
        pol_factor=1,
        convention="RING HEALPix maps; gamma2 = pol_factor * HEALPix gamma2",
        sky="kappa_alm.npz; gamma E alm = shear_alm(kappa_alm)",
        theory=f"fwdmodel shell ensemble ({matter_target}), {shell_transform}, ncorr=3, spherical spin factor, no pixel window",
        solver_residual=spectra["solver_residual"],
        seconds=time.perf_counter() - start,
    )
    (out / "maps.json").write_text(json.dumps(metadata, indent=2))
    return metadata


def draw_b_mode_alm(cl_bb, seed):
    """Seeded Gaussian B-mode alm with power spectrum ``cl_bb``."""
    import healpy as hp

    cl_bb = np.asarray(cl_bb, dtype=float)
    if np.any(~np.isfinite(cl_bb)) or np.any(cl_bb < 0):
        raise ValueError("C_BB must be finite and non-negative")
    lmax = len(cl_bb) - 1
    if lmax < 2 or np.any(cl_bb[:2] != 0):
        raise ValueError("Spin-2 C_BB needs ell 0,1 zero and lmax >= 2")
    rng = np.random.default_rng(seed)
    ell, emm = hp.Alm.getlm(lmax)
    alm = rng.normal(size=len(ell)) + 1j * rng.normal(size=len(ell))
    alm *= np.sqrt(cl_bb[ell] / 2)
    zero = emm == 0
    alm[zero] = alm[zero].real * np.sqrt(2)
    return alm


def b_mode_cl(lmax, amplitude=0.0, path=None):
    """Injected C_BB on ``ell = 0..lmax``, or ``None`` when nothing is injected."""
    if not (amplitude or path):
        return None
    ell = np.arange(lmax + 1)
    if path:
        supplied = np.loadtxt(path)
        cl = np.interp(ell, supplied[:, 0], supplied[:, 1], left=0, right=0)
    else:
        cl = amplitude * np.exp(-((ell / 2000) ** 2))
    cl[:2] = 0
    return cl


def psf_residual_map_from_stars(
    ra,
    dec,
    de1,
    de2,
    *,
    nside=64,
    weights=None,
):
    """Build a RING HEALPix ``(2, npix)`` PSF-residual map from reserve stars.

    Bins star PSF ellipticity residuals ``(de1, de2) = (e_star - e_PSF)`` in
    catalogue convention onto HEALPix ``nside`` (with optional non-negative
    ``weights``) and fills unoccupied pixels iteratively from their neighbours
    so interpolation at galaxy positions has no boundary artefacts.
    """
    import healpy as hp

    ra_a = np.asarray(ra, dtype=float)
    dec_a = np.asarray(dec, dtype=float)
    d1 = np.asarray(de1, dtype=float)
    d2 = np.asarray(de2, dtype=float)
    if not (ra_a.ndim == 1 and dec_a.shape == ra_a.shape == d1.shape == d2.shape):
        raise ValueError("ra, dec, de1, de2 must be matching 1D arrays")
    if len(ra_a) == 0:
        raise ValueError("Star catalogue is empty")
    if not (
        np.all(np.isfinite(ra_a))
        and np.all(np.isfinite(dec_a))
        and np.all(np.isfinite(d1))
        and np.all(np.isfinite(d2))
    ):
        raise ValueError("Star positions and PSF residuals must be finite")
    if weights is None:
        w = np.ones(len(ra_a), dtype=float)
    else:
        w = np.asarray(weights, dtype=float)
        if w.shape != ra_a.shape or not np.all(np.isfinite(w)) or np.any(w < 0):
            raise ValueError("Star weights must be finite, non-negative, and 1D")

    npix = hp.nside2npix(int(nside))
    pix = hp.ang2pix(
        int(nside), np.radians(90.0 - dec_a), np.radians(np.mod(ra_a, 360.0))
    )
    wsum = np.bincount(pix, weights=w, minlength=npix)
    filled = wsum > 0
    if not np.any(filled):
        raise ValueError("Star weights sum to zero in every pixel")
    maps = np.stack(
        [
            np.bincount(pix, weights=w * d1, minlength=npix),
            np.bincount(pix, weights=w * d2, minlength=npix),
        ]
    ) / np.where(filled, wsum, 1.0)
    maps[:, ~filled] = 0.0

    frontier = np.flatnonzero(filled)
    while len(frontier) > 0 and not filled.all():
        nb_front = hp.get_all_neighbours(int(nside), frontier)
        cand = np.unique(nb_front[(nb_front >= 0) & (~filled[np.maximum(nb_front, 0)])])
        if len(cand) == 0:
            break
        nb = hp.get_all_neighbours(int(nside), cand)
        ok = (nb >= 0) & filled[np.maximum(nb, 0)]
        nb_safe = np.maximum(nb, 0)
        denom = ok.sum(axis=0)
        for m in maps:
            m[cand] = np.where(ok, m[nb_safe], 0.0).sum(axis=0) / denom
        filled[cand] = True
        frontier = cand
    return maps


def _load_psf_residual_map(source: Any) -> np.ndarray:
    """Load or validate a ``(2, npix)`` RING HEALPix PSF-residual map."""
    import healpy as hp

    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.suffix.lower() == ".npz":
            with np.load(path) as saved:
                if "de1" in saved and "de2" in saved:
                    arr = np.stack([saved["de1"], saved["de2"]], axis=0)
                elif "maps" in saved:
                    arr = np.asarray(saved["maps"], dtype=float)
                else:
                    raise KeyError(
                        f"PSF residual map {path} must contain ('de1', 'de2') or 'maps'"
                    )
        else:
            arr = np.asarray(hp.read_map(str(path), field=(0, 1)), dtype=float)
    elif isinstance(source, tuple) and len(source) == 2:
        arr = np.stack(
            [np.asarray(source[0], dtype=float), np.asarray(source[1], dtype=float)],
            axis=0,
        )
    else:
        arr = np.asarray(source, dtype=float)

    if arr.ndim != 2 or arr.shape[0] != 2:
        raise ValueError(f"psf_residual_map must have shape (2, npix), got {arr.shape}")
    if not hp.isnpixok(arr.shape[1]):
        raise ValueError(
            f"psf_residual_map length {arr.shape[1]} is not a valid HEALPix npix"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("psf_residual_map values must be finite")
    return arr


def _resolve_bin_param(
    value: float | Sequence[float] | Mapping[int | str, float],
    nbins: int,
    name: str,
) -> np.ndarray:
    """Resolve a scalar, sequence, or ``{bin_id: val}`` mapping to ``(nbins,)``."""
    if isinstance(value, (int, float, np.integer, np.floating)):
        val = float(value)
        if not np.isfinite(val):
            raise ValueError(f"{name} must be finite, got {value!r}")
        return np.full(nbins, val, dtype=float)
    if isinstance(value, Mapping):
        out = np.empty(nbins, dtype=float)
        seen: set[int] = set()
        for raw_k, raw_v in value.items():
            try:
                b_id = int(raw_k)
            except (TypeError, ValueError) as err:
                raise ValueError(f"Invalid bin key {raw_k!r} in {name}") from err
            if b_id < 1 or b_id > nbins:
                raise ValueError(f"{name} bin key {b_id} out of range 1..{nbins}")
            val = float(raw_v)
            if not np.isfinite(val):
                raise ValueError(f"{name}[{b_id}] must be finite, got {raw_v!r}")
            out[b_id - 1] = val
            seen.add(b_id)
        missing = sorted(set(range(1, nbins + 1)) - seen)
        if missing:
            raise ValueError(f"{name} mapping missing tomographic bins {missing}")
        return out
    arr = np.asarray(value, dtype=float)
    if arr.ndim != 1 or len(arr) != nbins:
        raise ValueError(f"{name} sequence length {arr.shape} != nbins={nbins}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def _serialize_bin_param(arr: np.ndarray, nbins: int) -> float | list[float]:
    if nbins == 1 or np.all(arr == arr[0]):
        return float(arr[0])
    return [float(x) for x in arr]


def _validate_leakage_coeff(coeff: float | np.ndarray, size: int, name: str):
    if np.ndim(coeff) == 0:
        val = float(coeff)
        if not np.isfinite(val):
            raise ValueError(f"{name} must be finite, got {coeff!r}")
        return val, val != 0.0
    arr = np.asarray(coeff, dtype=float)
    if arr.shape != (size,):
        raise ValueError(f"{name} array shape {arr.shape} != ({size},)")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} values must be finite")
    return arr, bool(np.any(arr != 0.0))


def paint_shear(
    e1,
    e2,
    signal,
    rng,
    *,
    psf=None,
    alpha=0.0,
    psf_residual=None,
    beta=0.0,
    additive=(0.0, 0.0),
    b_signal=None,
    shear="gamma",
    pol_factor=-1,
    shape_noise="rotated",
    sigma_e=None,
):
    """Paint one block of rows via ``fwdmodel.catalog`` primitives.

    Composes intrinsic shapes and shear with
    :func:`fwdmodel.catalog.compose_ellipticity` and injects PSF leakage and
    additive systematics via :func:`fwdmodel.catalog.inject_systematics`.
    """
    _, fwdmodel = _import_fwdmodel()
    import jax.numpy as jnp

    kap, gamma1, gamma2 = (np.asarray(v, dtype=float) for v in signal)
    size = len(kap)
    if any(np.shape(v) != (size,) for v in (gamma1, gamma2)):
        raise ValueError("Signal columns must have matching shapes")
    if shear not in ("gamma", "reduced"):
        raise ValueError("shear must be 'gamma' or 'reduced'")
    if shape_noise not in ("rotated", "drawn", "none"):
        raise ValueError("shape_noise must be 'rotated', 'drawn', or 'none'")
    if pol_factor not in (1, -1):
        raise ValueError("pol_factor must be 1 or -1")
    if shear == "reduced" and np.any(np.abs(1 - kap) < 1e-8):
        raise ValueError("Reduced shear is singular at kappa=1")

    g1 = gamma1
    g2 = pol_factor * gamma2
    if shear == "reduced":
        inv = 1.0 / (1.0 - kap)
        g1 = g1 * inv
        g2 = g2 * inv

    if shape_noise == "rotated":
        e1_a, e2_a = np.asarray(e1), np.asarray(e2)
        if np.shape(e1_a) != (size,) or np.shape(e2_a) != (size,):
            raise ValueError("Signal and ellipticity columns must have matching shapes")
        if not (np.all(np.isfinite(e1_a)) and np.all(np.isfinite(e2_a))):
            raise ValueError("Galaxy ellipticities must be finite")
        angle = 2.0 * rng.uniform(0.0, np.pi, size)
        n1_j, n2_j = fwdmodel.catalog.rotate_ellipticity(
            jnp.asarray(np.hypot(e1_a, e2_a)), rotation_angle=jnp.asarray(angle)
        )
        n1, n2 = np.asarray(n1_j, dtype=float), np.asarray(n2_j, dtype=float)
    elif shape_noise == "drawn":
        if sigma_e is None:
            raise ValueError("shape_noise='drawn' requires sigma_e")
        import glass

        noise_c = np.asarray(
            glass.ellipticity_intnorm(size, float(sigma_e), rng=rng, xp=np),
            dtype=complex,
        )
        n1, n2 = noise_c.real, noise_c.imag
    else:
        n1 = np.zeros(size, dtype=float)
        n2 = np.zeros(size, dtype=float)

    m1_j, m2_j = fwdmodel.catalog.compose_ellipticity(
        jnp.asarray(n1), jnp.asarray(n2), jnp.asarray(g1), jnp.asarray(g2)
    )

    alpha_val, has_alpha = _validate_leakage_coeff(alpha, size, "alpha")
    psf_j = None
    if has_alpha:
        if psf is None:
            raise ValueError("PSF leakage needs two PSF ellipticity columns")
        p1, p2 = np.asarray(psf[0], dtype=float), np.asarray(psf[1], dtype=float)
        if p1.shape != (size,) or p2.shape != (size,):
            raise ValueError("PSF ellipticity columns and row counts differ")
        if not (np.all(np.isfinite(p1)) and np.all(np.isfinite(p2))):
            raise ValueError("PSF ellipticities must be finite")
        psf_j = (jnp.asarray(p1), jnp.asarray(p2))

    beta_val, has_beta = _validate_leakage_coeff(beta, size, "beta")
    res_j = None
    if has_beta:
        if psf_residual is None:
            raise ValueError(
                "PSF residual leakage (beta != 0) needs two PSF residual columns or a residual map"
            )
        r1 = np.asarray(psf_residual[0], dtype=float)
        r2 = np.asarray(psf_residual[1], dtype=float)
        if r1.shape != (size,) or r2.shape != (size,):
            raise ValueError("PSF residual arrays and row counts differ")
        if not (np.all(np.isfinite(r1)) and np.all(np.isfinite(r2))):
            raise ValueError("PSF residual values must be finite")
        res_j = (jnp.asarray(r1), jnp.asarray(r2))

    o1_j, o2_j, inj1_j, inj2_j = fwdmodel.catalog.inject_systematics(
        m1_j,
        m2_j,
        psf=psf_j,
        alpha=alpha_val if has_alpha else 0.0,
        psf_residual=res_j,
        beta=beta_val if has_beta else 0.0,
        additive=additive,
    )
    o1, o2 = np.asarray(o1_j, dtype=float), np.asarray(o2_j, dtype=float)
    inj1, inj2 = np.asarray(inj1_j, dtype=float), np.asarray(inj2_j, dtype=float)

    if b_signal is not None:
        if any(np.shape(v) != (size,) for v in b_signal):
            raise ValueError("B-mode signal and row counts differ")
        b1 = np.asarray(b_signal[0], dtype=float)
        b2 = pol_factor * np.asarray(b_signal[1], dtype=float)
        inj1 = inj1 + b1
        inj2 = inj2 + b2
        o1 = o1 + b1
        o2 = o2 + b2

    return dict(
        e1=o1,
        e2=o2,
        e1_noise=n1,
        e2_noise=n2,
        g1_true=g1,
        g2_true=g2,
        kappa_true=kap,
        e1_injected=inj1,
        e2_injected=inj2,
    )


def default_threads():
    """``OMP_NUM_THREADS`` when set, else the CPUs this process may run on."""
    import os

    if os.environ.get("OMP_NUM_THREADS"):
        return int(os.environ["OMP_NUM_THREADS"])
    return len(os.sched_getaffinity(0))


def _load_bin_recalibration(response_path, nbins):
    """Return ``{bin_id: M_k}`` where ``M_k = R_k^{-1} R_all`` (2x2 float matrices)."""
    import json

    rec = json.loads(Path(response_path).read_text())
    r_all = np.asarray(rec["R"], dtype=float)
    bin_records = rec.get("bins", {}).get("records", {})
    mats = {}
    for b in range(1, nbins + 1):
        entry = bin_records.get(str(b))
        if entry is None:
            raise KeyError(f"response.json missing tomographic bin {b}")
        r_k = np.asarray(entry["R"], dtype=float)
        mats[b] = np.linalg.solve(r_k, r_all)
    return mats


def paint_catalogue(
    input_path,
    output_path,
    maps_dir,
    seed,
    *,
    ra_col="RA",
    dec_col="Dec",
    e1_col="e1",
    e2_col="e2",
    w_col="w_des",
    psf_cols=("e1_PSF", "e2_PSF"),
    alpha=0.0,
    beta=0.0,
    psf_residual_cols=None,
    psf_residual_map=None,
    additive=(0.0, 0.0),
    b_cl=None,
    b_seed=None,
    chunk_size=250_000,
    block_size=BLOCK_SIZE,
    nthreads=None,
    epsilon=1e-10,
    column_map=None,
    overwrite=False,
    shear="gamma",
    pol_factor=-1,
    keep=(),
    tomo_bin_col=None,
    shape_noise="rotated",
    sigma_e=None,
    response_path=None,
):
    """Stream a FITS/HDF5/HATS catalogue into an HDF5 mock via ``fwdmodel.catalog``.

    By default (``block_size=None``), passes all retained rows and ``tomo_bin``
    to :func:`fwdmodel.catalog.paint_sources` so ``ducc0`` runs one spherical
    harmonic transform per tomographic bin. Passing an explicit integer
    ``block_size`` enables memory-bounded row-block streaming with identical
    row-order RNG draws.

    PSF leakage ``alpha_b * e_PSF + beta_b * de_PSF`` is applied through
    :func:`fwdmodel.catalog.inject_systematics` and accepts scalar, length-``nbins``
    sequence, or ``{bin_id: value}`` mappings for ``alpha`` and ``beta``.
    """
    import json
    import time

    _, fwdmodel = _import_fwdmodel()
    import h5py
    import healpy as hp
    import jax.numpy as jnp

    from sp_validation.grammar import materialise
    from sp_validation.io import Catalogue

    start = time.perf_counter()
    output = Path(output_path)
    if output.exists() and not overwrite:
        raise FileExistsError(output)
    if Path(input_path).resolve() == output.resolve():
        raise ValueError("Cannot overwrite the input catalogue")
    if chunk_size <= 0 or (block_size is not None and block_size <= 0):
        raise ValueError("chunk_size and block_size must be positive")
    if shape_noise not in ("rotated", "drawn", "none"):
        raise ValueError("shape_noise must be 'rotated', 'drawn', or 'none'")
    if pol_factor not in (1, -1):
        raise ValueError("pol_factor must be 1 or -1")
    spin2 = "IAU" if pol_factor == -1 else "HEALPix"
    nthreads = default_threads() if nthreads is None else int(nthreads)
    output.parent.mkdir(parents=True, exist_ok=True)

    root = Path(maps_dir)
    maps_meta_path = root / "maps.json"
    conditioning_mode = None
    if maps_meta_path.exists():
        conditioning_mode = json.loads(maps_meta_path.read_text()).get(
            "conditioning_mode"
        )
    kappa_alm = read_sky(root)
    kappa_alms = np.atleast_2d(np.asarray(kappa_alm, dtype=np.complex128))
    nbins = len(kappa_alms)
    lmax = fwdmodel.sht.alm_size_to_lmax(kappa_alms.shape[1])
    if nbins > 1 and tomo_bin_col is None:
        raise ValueError("Tomographic painting requires tomo_bin_col")

    alpha_bins = _resolve_bin_param(alpha, nbins, "alpha")
    beta_bins = _resolve_bin_param(beta, nbins, "beta")
    has_alpha = bool(np.any(alpha_bins != 0.0))
    has_beta = bool(np.any(beta_bins != 0.0))

    if has_beta:
        if psf_residual_cols is not None and psf_residual_map is not None:
            raise ValueError(
                "Specify either psf_residual_cols or psf_residual_map, not both"
            )
        if psf_residual_cols is None and psf_residual_map is None:
            raise ValueError(
                "PSF residual leakage (beta != 0) requires psf_residual_cols or psf_residual_map"
            )
    if psf_residual_cols is not None and len(psf_residual_cols) != 2:
        raise ValueError("psf_residual_cols must name two columns (de1, de2)")
    residual_maps = (
        _load_psf_residual_map(psf_residual_map)
        if (has_beta and psf_residual_map is not None)
        else None
    )

    if tomo_bin_col:
        keep = tuple(dict.fromkeys((*keep, tomo_bin_col)))
    bin_recal = (
        _load_bin_recalibration(response_path, nbins)
        if (response_path is not None and tomo_bin_col and shape_noise == "rotated")
        else None
    )

    b_alm_spin2 = None
    if b_cl is not None:
        if b_seed is None:
            raise ValueError("B-mode injection requires an explicit b_seed")
        b_alm = draw_b_mode_alm(b_cl, b_seed)
        b_alm_spin2 = jnp.asarray(np.stack([np.zeros_like(b_alm), b_alm], axis=0))
        b_lmax = fwdmodel.sht.alm_size_to_lmax(len(b_alm))
        b_spectra_path = output.with_suffix(output.suffix + ".bmode_spectra.npz")
        np.savez(
            b_spectra_path,
            ell=np.arange(len(b_cl)),
            target_bb=b_cl,
            realization_bb=hp.alm2cl(b_alm),
            seed=b_seed,
        )

    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
    temporary = output.with_suffix(output.suffix + ".partial")
    extra = (
        "e1_noise",
        "e2_noise",
        "g1_true",
        "g2_true",
        "kappa_true",
        "e1_injected",
        "e2_injected",
    )
    dropped = [
        "source_clustering",
        "non_gaussian_covariance",
    ]
    if shear == "gamma":
        dropped.append("reduced_shear")
    if shape_noise == "none":
        dropped.append("shape_noise")
    elif shape_noise == "drawn":
        dropped.append("empirical_ellipticity_modulus_distribution")
    if conditioning_mode == "realsky":
        dropped.append("unconditional_cosmic_variance_in_constrained_modes")
    if not (has_alpha or has_beta):
        dropped.append("psf_leakage")

    rung_name = (
        f"rung4_constrained_{conditioning_mode}"
        if conditioning_mode is not None
        else "rung3_catalogue_twin"
    )
    metadata = dict(
        synthetic_rung=rung_name,
        engine="fwdmodel",
        conditioning_mode=conditioning_mode,
        source_placement="data",
        shape_noise=shape_noise,
        input=str(input_path),
        maps=str(root),
        painting=f"non-uniform SHT (fwdmodel.catalog.paint_sources / ducc0), epsilon={epsilon}",
        rotation_seed=seed,
        alpha=_serialize_bin_param(alpha_bins, nbins),
        beta=_serialize_bin_param(beta_bins, nbins),
        psf_residual_cols=None
        if psf_residual_cols is None
        else list(psf_residual_cols),
        psf_residual_map=str(psf_residual_map)
        if isinstance(psf_residual_map, (str, Path))
        else ("<array>" if psf_residual_map is not None else None),
        additive=list(additive),
        b_seed=b_seed,
        b_cl=None if b_cl is None else np.asarray(b_cl).tolist(),
        b_realization_spectra=None if b_cl is None else str(b_spectra_path),
        columns=dict(
            ra=ra_col, dec=dec_col, e1=e1_col, e2=e2_col, w=w_col, psf=list(psf_cols)
        ),
        kept=list(keep),
        tomo_bin_col=tomo_bin_col,
        nbins=nbins,
        response_path=None if response_path is None else str(response_path),
        pol_factor=pol_factor,
        spin2=spin2,
        convention="catalogue e2 = pol_factor * HEALPix gamma2",
        shear=shear,
        shape_composition="(g+e_noise)/(1+conj(g)*e_noise)+e_injected",
        dropped_effects=dropped,
    )

    kap_alm_j = jnp.asarray(kappa_alms[0] if nbins == 1 else kappa_alms)

    with (
        Catalogue(input_path, column_map=column_map) as cat,
        h5py.File(temporary, "w") as dst,
    ):
        dtype = cat.dtype()
        required = [ra_col, dec_col, w_col]
        if shape_noise == "rotated":
            required += [e1_col, e2_col]
        if tomo_bin_col:
            required.append(tomo_bin_col)
        if has_alpha:
            required += list(psf_cols)
        if has_beta and psf_residual_cols is not None:
            required += list(psf_residual_cols)
        missing = set(required) - set(dtype.names)
        if missing:
            raise KeyError(f"Missing painting columns: {sorted(missing)}")
        if set(extra) & set(dtype.names):
            raise ValueError("Input already contains mock truth/noise columns")
        kept = [ra_col, dec_col, w_col, *keep]
        kept += [name for name in psf_cols if name in dtype.names]
        if psf_residual_cols is not None:
            kept += [name for name in psf_residual_cols if name in dtype.names]
        kept = [name for name in dtype.names if name in set(kept)]
        if missing := set(keep) - set(dtype.names):
            raise KeyError(f"Missing kept columns: {sorted(missing)}")
        needed = [name for name in dtype.names if name in {*kept, *required}]
        shapes = [e1_col, e2_col, *ALIASES]
        shape_dtype = dtype[e1_col] if e1_col in dtype.names else np.dtype("f4")
        output_dtype = np.dtype(
            [(name, dtype[name]) for name in kept]
            + [(name, shape_dtype) for name in shapes]
            + [(name, "f4") for name in extra]
        )
        table = dst.create_dataset(
            "data",
            shape=(len(cat),),
            maxshape=(None,),
            dtype=output_dtype,
            chunks=(min(chunk_size, max(1, len(cat))),),
        )
        offset = 0

        def _sigma_for_bin(b_idx):
            if sigma_e is None:
                return None
            if isinstance(sigma_e, (list, tuple, np.ndarray)):
                return float(sigma_e[b_idx])
            return float(sigma_e)

        def _eval_psf_residual(rows):
            if not has_beta:
                return None
            if psf_residual_cols is not None:
                return (
                    jnp.asarray(rows[psf_residual_cols[0]], dtype=jnp.float64),
                    jnp.asarray(rows[psf_residual_cols[1]], dtype=jnp.float64),
                )
            theta = np.radians(90.0 - np.asarray(rows[dec_col], dtype=float))
            phi = np.radians(np.mod(np.asarray(rows[ra_col], dtype=float), 360.0))
            return (
                jnp.asarray(hp.get_interp_val(residual_maps[0], theta, phi)),
                jnp.asarray(hp.get_interp_val(residual_maps[1], theta, phi)),
            )

        def paint_block(rows):
            nonlocal offset
            if tomo_bin_col:
                bin_vals = np.asarray(rows[tomo_bin_col])
                too_high = np.unique(bin_vals[bin_vals > nbins])
                if len(too_high):
                    raise ValueError(
                        f"Catalogue contains tomographic bin IDs {too_high.tolist()} "
                        f"exceeding sky nbins={nbins}"
                    )
                rows = rows[np.isin(bin_vals, np.arange(1, nbins + 1))]
            n_rows = len(rows)
            if not n_rows:
                return

            tomo_0 = (
                (np.asarray(rows[tomo_bin_col], dtype=np.int32) - 1)
                if (tomo_bin_col and nbins > 1)
                else None
            )

            # Prepare intrinsic ellipticity moduli and row-order rotation angles.
            if shape_noise == "rotated":
                e1_in = np.asarray(rows[e1_col], dtype=np.float64).copy()
                e2_in = np.asarray(rows[e2_col], dtype=np.float64).copy()
                if not (np.all(np.isfinite(e1_in)) and np.all(np.isfinite(e2_in))):
                    raise ValueError("Galaxy ellipticities must be finite")
                if bin_recal is not None:
                    for b_id, mat in bin_recal.items():
                        sel_b = rows[tomo_bin_col] == b_id
                        if np.any(sel_b):
                            e1_b = e1_in[sel_b]
                            e2_b = e2_in[sel_b]
                            e1_in[sel_b] = mat[0, 0] * e1_b + mat[0, 1] * e2_b
                            e2_in[sel_b] = mat[1, 0] * e1_b + mat[1, 1] * e2_b
                e_mod = np.hypot(e1_in, e2_in)
                angles = 2.0 * rng.uniform(0.0, np.pi, n_rows)
            elif shape_noise == "drawn":
                import glass

                e_mod = np.empty(n_rows, dtype=np.float64)
                angles = np.empty(n_rows, dtype=np.float64)
                if tomo_bin_col and isinstance(sigma_e, (list, tuple, np.ndarray)):
                    for b in range(1, nbins + 1):
                        sel_b = rows[tomo_bin_col] == b
                        n_b = int(np.sum(sel_b))
                        if n_b == 0:
                            continue
                        nc = np.asarray(
                            glass.ellipticity_intnorm(
                                n_b, _sigma_for_bin(b - 1), rng=rng, xp=np
                            ),
                            dtype=complex,
                        )
                        e_mod[sel_b] = np.abs(nc)
                        angles[sel_b] = np.mod(np.angle(nc), 2.0 * np.pi)
                else:
                    if sigma_e is None:
                        raise ValueError("shape_noise='drawn' requires sigma_e")
                    nc = np.asarray(
                        glass.ellipticity_intnorm(
                            n_rows, _sigma_for_bin(0), rng=rng, xp=np
                        ),
                        dtype=complex,
                    )
                    e_mod[:] = np.abs(nc)
                    angles[:] = np.mod(np.angle(nc), 2.0 * np.pi)
            else:
                e_mod = np.zeros(n_rows, dtype=np.float64)
                angles = np.zeros(n_rows, dtype=np.float64)

            ra_arr = np.asarray(rows[ra_col], dtype=np.float64)
            dec_arr = np.asarray(rows[dec_col], dtype=np.float64)
            if not (np.all(np.isfinite(ra_arr)) and np.all(np.isfinite(dec_arr))):
                raise ValueError("Galaxy positions must be finite")
            if np.any(np.abs(dec_arr) > 90.0):
                raise ValueError("Declination lies outside [-90, 90]")

            # Call fwdmodel.catalog.paint_sources once per tomographic bin (block_size=None).
            painted = fwdmodel.catalog.paint_sources(
                ra_arr,
                dec_arr,
                e_mod,
                weight=np.asarray(rows[w_col], dtype=np.float64),
                kappa_alm=kap_alm_j,
                tomo_bin=tomo_0,
                rotation_angle=jnp.asarray(angles),
                reduced_shear=(shear == "reduced"),
                composition="seitz_schneider",
                spin2=spin2,
                lmax=lmax,
                epsilon=epsilon,
                nthreads=nthreads,
                block_size=None,
            )

            psf_j = (
                (
                    jnp.asarray(rows[psf_cols[0]], dtype=jnp.float64),
                    jnp.asarray(rows[psf_cols[1]], dtype=jnp.float64),
                )
                if has_alpha
                else None
            )
            res_j = _eval_psf_residual(rows)
            alpha_arg = (
                jnp.asarray(alpha_bins) if tomo_0 is not None else float(alpha_bins[0])
            )
            beta_arg = (
                jnp.asarray(beta_bins) if tomo_0 is not None else float(beta_bins[0])
            )

            e1_obs_j, e2_obs_j, inj1_j, inj2_j = fwdmodel.catalog.inject_systematics(
                painted.e1,
                painted.e2,
                psf=psf_j,
                alpha=alpha_arg if has_alpha else 0.0,
                psf_residual=res_j,
                beta=beta_arg if has_beta else 0.0,
                additive=additive,
                tomo_bin=tomo_0,
            )
            e1_obs = np.asarray(e1_obs_j, dtype=np.float64)
            e2_obs = np.asarray(e2_obs_j, dtype=np.float64)
            inj1 = np.asarray(inj1_j, dtype=np.float64)
            inj2 = np.asarray(inj2_j, dtype=np.float64)

            if b_alm_spin2 is not None:
                b_vals = np.asarray(
                    fwdmodel.sht.synthesis_points(
                        b_alm_spin2,
                        jnp.asarray(ra_arr),
                        jnp.asarray(dec_arr),
                        lmax=b_lmax,
                        spin=2,
                        epsilon=epsilon,
                        nthreads=nthreads,
                    ),
                    dtype=np.float64,
                )
                b1 = b_vals[0]
                b2 = pol_factor * b_vals[1]
                inj1 = inj1 + b1
                inj2 = inj2 + b2
                e1_obs = e1_obs + b1
                e2_obs = e2_obs + b2

            mock = np.empty(n_rows, dtype=output_dtype)
            for name in kept:
                mock[name] = rows[name]
            mock[e1_col] = e1_obs
            mock[e2_col] = e2_obs
            mock[ALIASES[0]] = e1_obs
            mock[ALIASES[1]] = e2_obs
            mock["e1_noise"] = np.asarray(painted.e1_noise, dtype=np.float32)
            mock["e2_noise"] = np.asarray(painted.e2_noise, dtype=np.float32)
            mock["g1_true"] = np.asarray(painted.g1_true, dtype=np.float32)
            mock["g2_true"] = np.asarray(painted.g2_true, dtype=np.float32)
            mock["kappa_true"] = np.asarray(painted.kappa_true, dtype=np.float32)
            mock["e1_injected"] = inj1.astype(np.float32)
            mock["e2_injected"] = inj2.astype(np.float32)
            del painted
            table[offset : offset + n_rows] = mock
            offset += n_rows
            print(f"Painted {offset}/{len(cat)} rows", flush=True)

        pending, size = [], 0
        for part in cat.chunks.values():
            for lo in range(0, len(part), chunk_size):
                chunk = materialise(part[lo : lo + chunk_size], needed)
                if tomo_bin_col:
                    bin_vals = np.asarray(chunk[tomo_bin_col])
                    too_high = np.unique(bin_vals[bin_vals > nbins])
                    if len(too_high):
                        raise ValueError(
                            f"Catalogue contains tomographic bin IDs {too_high.tolist()} "
                            f"exceeding sky nbins={nbins}"
                        )
                    chunk = chunk[np.isin(bin_vals, np.arange(1, nbins + 1))]
                if not len(chunk):
                    continue
                pending.append(chunk)
                size += len(chunk)
                if block_size is not None and size >= block_size:
                    paint_block(np.concatenate(pending))
                    pending, size = [], 0
        if size:
            paint_block(np.concatenate(pending))
        table.resize((offset,))
        metadata.update(rows=offset, seconds=time.perf_counter() - start)
        dst.attrs["mock_metadata"] = json.dumps(metadata)
        dst.attrs["is_mock"] = True
        dst.attrs["pol_factor"] = pol_factor
    temporary.replace(output)
    output.with_suffix(output.suffix + ".json").write_text(
        json.dumps(metadata, indent=2)
    )
    return metadata
