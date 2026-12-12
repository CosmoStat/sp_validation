"""Rung 4 — Constrained realizations via ``fwdmodel.condition`` (Hoffman-Ribak).

Thin UNIONS adapter over :mod:`fwdmodel.condition`, :mod:`fwdmodel.lensing`,
and :mod:`fwdmodel.cmb` supporting two field-level conditioning modes:

1. **External-field conditioning** (:func:`solve_external_conditioning`):
   Conditions matter shells on an external Gaussian field ``kappa_ext`` (e.g.
   CMB lensing convergence from ACT or SPT) with known auto-spectrum
   ``C_ext(ell)`` and target observable cross-spectra ``t_o(ell)``. Uses
   :func:`fwdmodel.condition.min_norm_cross_cov` and
   :func:`fwdmodel.condition.condition_hr_operators` with realizability capping
   ``f_max``. By Stein's lemma, lognormal cross-spectra ``<delta_s kappa_ext>``
   equal ``cov(G_s, kappa_ext)`` while marginal auto-spectra stay unchanged.

2. **Real-sky conditioning (Wiener-filtered posterior draws)**
   (:func:`solve_realsky_conditioning`):
   Conditions matter shells on a noisy observed field ``d = T_obs @ delta + n``
   with signal covariance ``S(ell) = T C_G T^T`` and noise covariance
   ``N(ell)``. Explicitly tracks :attr:`RealSkyConditioning.posterior_variance_ratio`
   ``Var_post(ell) / Var_prior(ell)`` so posterior draws are never mistaken for
   unconditional survey covariance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

__all__ = [
    "ExternalFieldConditioning",
    "RealSkyConditioning",
    "shell_covariance_matrix",
    "solve_external_conditioning",
    "solve_realsky_conditioning",
    "cmb_lensing_transfer",
    "cmb_lensing_spectra",
    "draw_gaussian_alm",
    "generate_conditioned_shell_alms",
    "generate_conditioned_matter_maps",
]


def _import_fwdmodel():
    import jax

    jax.config.update("jax_enable_x64", True)
    import fwdmodel

    return jax, fwdmodel


def draw_gaussian_alm(cl: np.ndarray, seed: int | np.random.Generator) -> np.ndarray:
    """Draw a scalar healpy-ordered complex128 alm with exact power spectrum ``cl``."""
    jax, fwdmodel = _import_fwdmodel()
    import jax.numpy as jnp

    cl_arr = np.asarray(cl, dtype=np.float64)
    if np.any(cl_arr < -1e-18):
        raise ValueError(f"Negative power spectrum encountered: min={cl_arr.min()}")
    cl_arr = np.clip(cl_arr, 0.0, None)
    lmax = len(cl_arr) - 1
    if isinstance(seed, np.random.Generator):
        seed_int = int(seed.integers(0, 2**31 - 1))
    else:
        seed_int = int(seed)
    key = jax.random.PRNGKey(seed_int)
    alm = fwdmodel.cmb.gaussian_alm(jnp.asarray(cl_arr), key=key, lmax=lmax)
    return np.asarray(alm, dtype=np.complex128)


def shell_covariance_matrix(
    gls: np.ndarray | list[np.ndarray],
    nshells: int,
    lmax: int,
    *,
    ncorr: int = 3,
) -> np.ndarray:
    """Assemble symmetric banded Gaussian shell covariance ``C_G`` of shape ``(S, S, lmax + 1)``.

    Accepts either a symmetric ``(S, S, nl)`` matrix (``fwdmodel`` native form)
    or a GLASS lower-triangular list of spectra.
    """
    if isinstance(gls, np.ndarray) and gls.ndim == 3:
        mat = np.asarray(gls[:, :, : lmax + 1], dtype=np.float64).copy()
        idx = np.arange(nshells)
        band = np.abs(idx[:, None] - idx[None, :]) <= int(ncorr)
        return np.where(band[:, :, None], mat, 0.0)

    import glass

    mat = np.zeros((nshells, nshells, lmax + 1), dtype=np.float64)
    for i in range(nshells):
        for j in range(max(0, i - ncorr), i + 1):
            cl = np.asarray(glass.getcl(gls, i, j, lmax=lmax), dtype=np.float64)
            n = min(len(cl), lmax + 1)
            mat[i, j, :n] = cl[:n]
            mat[j, i, :n] = cl[:n]
    return mat


@dataclass(frozen=True)
class ExternalFieldConditioning:
    """Solved Hoffman-Ribak operators for external-field conditioning."""

    cross_cov: np.ndarray  # (S, 1, nl) scaled C_ad
    cl_ext: np.ndarray  # (nl,)
    cl_residual: np.ndarray  # (nl,)
    f_cond: np.ndarray  # (nl,) raw realizability fraction before cap
    scale: np.ndarray  # (nl,) shrinkage factor <= 1
    target_cross_realized: np.ndarray  # (n_obs, nl)
    ext_alm: np.ndarray  # (nalm,)
    residual_seed: int | None = None
    f_max: float = 0.98
    mode: Literal["external"] = "external"

    @property
    def lmax(self) -> int:
        return self.cl_ext.shape[0] - 1


@dataclass(frozen=True)
class RealSkyConditioning:
    """Solved Wiener / Hoffman-Ribak operators for real-sky posterior draws."""

    gain: np.ndarray  # (nl, S, n_obs)
    transfer_obs: np.ndarray  # (n_obs, S)
    signal_cov: np.ndarray  # (nl, n_obs, n_obs)
    noise_cov: np.ndarray  # (nl, n_obs, n_obs)
    wiener_filter: np.ndarray  # (nl, n_obs, n_obs)
    posterior_cov: np.ndarray  # (nl, n_obs, n_obs)
    posterior_variance_ratio: np.ndarray  # (n_obs, nl)
    obs_alms: np.ndarray  # (n_obs, nalm)
    noise_seed: int | None = None
    mode: Literal["realsky"] = "realsky"

    @property
    def lmax(self) -> int:
        return self.gain.shape[0] - 1


def solve_external_conditioning(
    gls: np.ndarray | list[np.ndarray],
    transfer: np.ndarray,
    cl_ext: np.ndarray,
    cl_obs_ext: np.ndarray,
    ext_alm: np.ndarray,
    *,
    lmax: int,
    ncorr: int = 3,
    f_max: float = 0.98,
    residual_seed: int | None = None,
) -> ExternalFieldConditioning:
    """Solve minimum-norm Hoffman-Ribak conditioning on an external field via ``fwdmodel.condition``."""
    _, fwdmodel = _import_fwdmodel()
    import jax.numpy as jnp

    T = np.atleast_2d(np.asarray(transfer, dtype=np.float64))
    n_obs, nshells = T.shape
    t_raw = np.atleast_2d(np.asarray(cl_obs_ext, dtype=np.float64))[:, : lmax + 1]
    if t_raw.shape != (n_obs, lmax + 1):
        raise ValueError(
            f"cl_obs_ext shape {t_raw.shape} does not match (n_obs={n_obs}, lmax+1={lmax + 1})"
        )
    cl_ext_arr = np.asarray(cl_ext, dtype=np.float64)[: lmax + 1]
    if len(cl_ext_arr) != lmax + 1:
        raise ValueError("cl_ext shorter than lmax + 1")

    ext_lmax = fwdmodel.sht.alm_size_to_lmax(len(ext_alm))
    if ext_lmax < lmax:
        raise ValueError(f"ext_alm lmax={ext_lmax} is below requested lmax={lmax}")

    gls_mat = shell_covariance_matrix(gls, nshells, lmax, ncorr=ncorr)
    cross_cov = np.asarray(
        fwdmodel.condition.min_norm_cross_cov(
            jnp.asarray(gls_mat),
            jnp.asarray(T),
            jnp.asarray(t_raw),
            ncorr=ncorr,
        ),
        dtype=np.float64,
    )  # (S, nl)
    ops = fwdmodel.condition.condition_hr_operators(
        jnp.asarray(gls_mat),
        cross_cov=jnp.asarray(cross_cov[:, None, :]),
        obs_cov=jnp.asarray(cl_ext_arr),
        f_cond_cap=f_max,
        lmin=0,
        lmax_cond=lmax,
        ncorr=ncorr,
    )
    scale = np.asarray(ops.scale, dtype=np.float64)
    f_pre = np.asarray(ops.f_pre, dtype=np.float64)
    cl_res = np.maximum(0.0, np.asarray(ops.residual_cov[0, 0], dtype=np.float64))
    target_realized = t_raw * scale[None, :]
    return ExternalFieldConditioning(
        cross_cov=cross_cov[:, None, :],
        cl_ext=cl_ext_arr.copy(),
        cl_residual=cl_res,
        f_cond=f_pre,
        scale=scale,
        target_cross_realized=target_realized,
        ext_alm=np.asarray(ext_alm, dtype=np.complex128),
        residual_seed=None if residual_seed is None else int(residual_seed),
        f_max=float(f_max),
    )


def solve_realsky_conditioning(
    gls: np.ndarray | list[np.ndarray],
    transfer_obs: np.ndarray,
    nl_obs: np.ndarray,
    obs_alms: np.ndarray,
    *,
    lmax: int,
    ncorr: int = 3,
    noise_seed: int | None = None,
) -> RealSkyConditioning:
    """Solve Wiener / Hoffman-Ribak conditioning on a noisy observed sky via ``fwdmodel.condition``."""
    _, fwdmodel = _import_fwdmodel()
    import jax.numpy as jnp

    T = np.atleast_2d(np.asarray(transfer_obs, dtype=np.float64))
    n_obs, nshells = T.shape
    d_alms = np.atleast_2d(np.asarray(obs_alms, dtype=np.complex128))
    if d_alms.shape[0] != n_obs:
        raise ValueError(
            f"obs_alms first axis {d_alms.shape[0]} does not match n_obs={n_obs}"
        )
    if fwdmodel.sht.alm_size_to_lmax(d_alms.shape[1]) < lmax:
        raise ValueError("obs_alms lmax is below requested lmax")

    nl_arr = np.asarray(nl_obs, dtype=np.float64)
    noise_cov = np.zeros((lmax + 1, n_obs, n_obs), dtype=np.float64)
    if nl_arr.ndim == 1:
        if n_obs != 1:
            raise ValueError("1D nl_obs requires n_obs == 1")
        noise_cov[:, 0, 0] = nl_arr[: lmax + 1]
    elif nl_arr.ndim == 2:
        if nl_arr.shape[0] != n_obs:
            raise ValueError(f"2D nl_obs shape {nl_arr.shape} mismatches n_obs={n_obs}")
        for o in range(n_obs):
            noise_cov[:, o, o] = nl_arr[o, : lmax + 1]
    elif nl_arr.ndim == 3:
        if nl_arr.shape[1:] != (n_obs, n_obs):
            raise ValueError(f"3D nl_obs shape {nl_arr.shape} mismatches n_obs={n_obs}")
        noise_cov[:] = nl_arr[: lmax + 1]
    else:
        raise ValueError(f"nl_obs must be 1D, 2D, or 3D; got {nl_arr.ndim}D")

    gls_mat = shell_covariance_matrix(gls, nshells, lmax, ncorr=ncorr)
    # fwdmodel expects noise_cov in (M, M, nl) order
    noise_cov_mml = np.moveaxis(noise_cov, 0, -1)
    ops = fwdmodel.condition.condition_hr_operators(
        jnp.asarray(gls_mat),
        obs_weights=jnp.asarray(T),
        noise_cov=jnp.asarray(noise_cov_mml),
        lmin=0,
        lmax_cond=lmax,
        ncorr=ncorr,
    )
    gain_l = np.moveaxis(np.asarray(ops.gain, dtype=np.float64), -1, 0)  # (nl, S, M)
    c_l = np.moveaxis(gls_mat, -1, 0)  # (nl, S, S)
    signal_cov = np.einsum("ms,lsr,nr->lmn", T, c_l, T)  # (nl, M, M)
    wiener = np.einsum("ms,lsn->lmn", T, gain_l)  # (nl, M, M) = T K = S (S + N)^-1
    cond_l = np.moveaxis(np.asarray(ops.cond_cov, dtype=np.float64), -1, 0)
    post_cov = np.einsum("ms,lsr,nr->lmn", T, cond_l, T)  # T (C - K C_ad^T) T^T
    post_cov = 0.5 * (post_cov + np.swapaxes(post_cov, -1, -2))

    diag_s = np.diagonal(signal_cov, axis1=-2, axis2=-1)  # (nl, M)
    diag_p = np.clip(np.diagonal(post_cov, axis1=-2, axis2=-1), 0.0, None)
    var_ratio = np.where(
        diag_s > 0.0, diag_p / np.where(diag_s > 0.0, diag_s, 1.0), 1.0
    ).T

    return RealSkyConditioning(
        gain=gain_l,
        transfer_obs=T.copy(),
        signal_cov=signal_cov,
        noise_cov=noise_cov,
        wiener_filter=wiener,
        posterior_cov=post_cov,
        posterior_variance_ratio=var_ratio,
        obs_alms=d_alms,
        noise_seed=None if noise_seed is None else int(noise_seed),
    )


def _shell_geometry_from_camb(pars, shells):
    """Extract ``(z_eff, w_lens, chi, h_over_h0, omega_m0)`` for ``fwdmodel.lensing``."""
    _, fwdmodel = _import_fwdmodel()
    import camb
    import jax.numpy as jnp

    results = camb.get_background(pars)
    c_km_s = 299792.458
    d_h = c_km_s / float(pars.H0)
    z_eff = np.array([float(w.zeff if hasattr(w, "zeff") else w[2]) for w in shells])
    w_lens = np.array(
        [
            float(
                fwdmodel.lensing.shell_lensing_weight(
                    jnp.asarray(w.za if hasattr(w, "za") else w[0], dtype=jnp.float64),
                    jnp.asarray(w.wa if hasattr(w, "wa") else w[1], dtype=jnp.float64),
                    float(w.zeff if hasattr(w, "zeff") else w[2]),
                )
            )
            for w in shells
        ],
        dtype=np.float64,
    )
    chi = np.asarray(results.comoving_radial_distance(z_eff), dtype=np.float64) / d_h
    h_over_h0 = np.asarray(results.hubble_parameter(z_eff), dtype=np.float64) / float(
        pars.H0
    )
    omega_m0 = float(
        results.get_Omega("cdm", 0.0)
        + results.get_Omega("baryon", 0.0)
        + results.get_Omega("nu", 0.0)
    )
    return results, d_h, z_eff, w_lens, chi, h_over_h0, omega_m0


def cmb_lensing_transfer(pars, shells) -> np.ndarray:
    """Linear response of CMB lensing convergence (at z*) to matter shells via ``fwdmodel.lensing``."""
    _, fwdmodel = _import_fwdmodel()
    import jax.numpy as jnp

    results, d_h, z_eff, w_lens, chi, h_over_h0, omega_m0 = _shell_geometry_from_camb(
        pars, shells
    )
    z_star = float(results.get_derived_params()["zstar"])
    chi_cmb = float(results.comoving_radial_distance(z_star)) / d_h
    transfer = np.asarray(
        fwdmodel.lensing.born_cmb_weights(
            jnp.asarray(z_eff),
            jnp.asarray(w_lens),
            jnp.asarray(chi),
            jnp.asarray(h_over_h0),
            chi_cmb,
            omega_m0,
        ),
        dtype=np.float64,
    )
    if not np.all(np.isfinite(transfer)) or np.sum(transfer) <= 0:
        raise RuntimeError("Failed to compute finite CMB lensing shell transfer")
    return transfer


def cmb_lensing_spectra(
    pars,
    shells,
    matter_cls: np.ndarray | list[np.ndarray],
    source_transfer: np.ndarray,
    lmax: int,
    *,
    ncorr: int = 3,
) -> dict[str, np.ndarray]:
    """Compute CAMB CMB lensing auto ``C_kk_cmb`` and UNIONS-CMB cross spectra."""
    _, fwdmodel = _import_fwdmodel()
    import camb
    import jax.numpy as jnp

    T_src = np.atleast_2d(np.asarray(source_transfer, dtype=np.float64))
    T_cmb = cmb_lensing_transfer(pars, shells)
    nshells = len(shells)

    pars_cmb = pars.copy()
    pars_cmb.Want_CMB_lensing = True
    pars_cmb.set_for_lmax(max(lmax + 200, 1000), lens_potential_accuracy=1)
    res = camb.get_results(pars_cmb)
    pp = res.get_lens_potential_cls(lmax=lmax)[:, 0]
    cl_cmb = (np.pi / 2.0) * pp
    cl_cmb[:2] = 0.0

    mat = shell_covariance_matrix(matter_cls, nshells, lmax, ncorr=ncorr)
    cl_cmb_shells = np.einsum("i,j,ijl->l", T_cmb, T_cmb, mat)
    cl_obs_cmb = np.einsum("bi,j,ijl->bl", T_src, T_cmb, mat)
    cl_tail = np.asarray(
        fwdmodel.cmb.tail_power_spectrum(
            jnp.asarray(cl_cmb), jnp.asarray(mat), jnp.asarray(T_cmb)
        ),
        dtype=np.float64,
    )
    cl_obs_cmb[:, :2] = 0.0
    cl_cmb_shells[:2] = 0.0
    cl_tail[:2] = 0.0
    return {
        "ell": np.arange(lmax + 1, dtype=int),
        "cl_cmb": cl_cmb,
        "cl_cmb_shells": cl_cmb_shells,
        "cl_cmb_tail": cl_tail,
        "cl_obs_cmb": cl_obs_cmb,
        "cmb_transfer": T_cmb,
    }


def generate_conditioned_shell_alms(
    gls: np.ndarray | list[np.ndarray],
    nshells: int,
    seed: int,
    conditioning: ExternalFieldConditioning | RealSkyConditioning | None,
    *,
    lmax: int,
    ncorr: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate Gaussian shell alms ``(S, nalm)`` and per-shell variances ``(S,)`` via ``fwdmodel``."""
    jax, fwdmodel = _import_fwdmodel()
    import jax.numpy as jnp

    gls_mat = shell_covariance_matrix(gls, nshells, lmax, ncorr=ncorr)
    gls_j = jnp.asarray(gls_mat)
    diag_gls = jnp.diagonal(gls_j, axis1=0, axis2=1).T  # (S, lmax + 1)
    variances = np.asarray(fwdmodel.lognormal.cl2var(diag_gls), dtype=np.float64)

    key = jax.random.PRNGKey(int(seed))
    latents = fwdmodel.cmb.white_noise_latents(key, lmax, shape=(nshells,))

    if conditioning is None:
        alms = fwdmodel.lognormal.correlate_latents(
            gls_j, latents, lmax=lmax, ncorr=ncorr
        )
        return np.asarray(alms, dtype=np.complex128), variances

    if conditioning.lmax > lmax:
        raise ValueError(
            f"conditioning lmax={conditioning.lmax} exceeds gls lmax={lmax}"
        )

    if isinstance(conditioning, ExternalFieldConditioning):
        res_key = (
            jax.random.fold_in(key, 1)
            if conditioning.residual_seed is None
            else jax.random.PRNGKey(int(conditioning.residual_seed))
        )
        noise_latents = fwdmodel.cmb.white_noise_latents(
            res_key, conditioning.lmax, shape=(1,)
        )
        alms = fwdmodel.condition.condition_hr(
            gls_j,
            jnp.asarray(conditioning.ext_alm),
            latents,
            cross_cov=jnp.asarray(conditioning.cross_cov),
            obs_cov=jnp.asarray(conditioning.cl_ext),
            noise_latents=noise_latents,
            f_cond_cap=conditioning.f_max,
            lmin=0,
            lmax=lmax,
            lmax_cond=conditioning.lmax,
            ncorr=ncorr,
        )
        return np.asarray(alms, dtype=np.complex128), variances

    if isinstance(conditioning, RealSkyConditioning):
        n_obs = conditioning.transfer_obs.shape[0]
        noise_key = (
            jax.random.fold_in(key, 1)
            if conditioning.noise_seed is None
            else jax.random.PRNGKey(int(conditioning.noise_seed))
        )
        noise_latents = fwdmodel.cmb.white_noise_latents(
            noise_key, conditioning.lmax, shape=(n_obs,)
        )
        noise_cov_mml = np.moveaxis(conditioning.noise_cov, 0, -1)
        alms = fwdmodel.condition.condition_hr(
            gls_j,
            jnp.asarray(conditioning.obs_alms),
            latents,
            obs_weights=jnp.asarray(conditioning.transfer_obs),
            noise_cov=jnp.asarray(noise_cov_mml),
            noise_latents=noise_latents,
            lmin=0,
            lmax=lmax,
            lmax_cond=conditioning.lmax,
            ncorr=ncorr,
        )
        return np.asarray(alms, dtype=np.complex128), variances

    raise TypeError(f"Unsupported conditioning object: {type(conditioning).__name__}")


def generate_conditioned_matter_maps(
    gls: np.ndarray | list[np.ndarray],
    nshells: int,
    nside: int,
    seed: int,
    conditioning: ExternalFieldConditioning | RealSkyConditioning | None,
    *,
    lmax: int | None = None,
    shell_transform: Literal["lognormal", "gaussian"] = "lognormal",
    shifts: float | np.ndarray = 1.0,
    ncorr: int = 3,
    nthreads: int = 1,
):
    """Yield matter-shell HEALPix maps one shell at a time via ``fwdmodel.sht``."""
    _, fwdmodel = _import_fwdmodel()
    import jax.numpy as jnp

    if shell_transform not in ("lognormal", "gaussian"):
        raise ValueError("shell_transform must be 'lognormal' or 'gaussian'")

    if lmax is None:
        if isinstance(gls, np.ndarray) and gls.ndim == 3:
            lmax = gls.shape[-1] - 1
        else:
            lmax = max(len(gl) for gl in gls) - 1

    alms, variances = generate_conditioned_shell_alms(
        gls, nshells, seed, conditioning, lmax=lmax, ncorr=ncorr
    )
    shifts_arr = np.broadcast_to(np.asarray(shifts, dtype=np.float64), (nshells,))

    for i in range(nshells):
        g_map = np.asarray(
            fwdmodel.sht.alm2map(
                jnp.asarray(alms[i]),
                int(nside),
                lmax=lmax,
                spin=0,
                nthreads=int(nthreads),
            ),
            dtype=np.float64,
        )
        if shell_transform == "lognormal":
            yield shifts_arr[i] * np.expm1(g_map - 0.5 * variances[i])
        else:
            yield g_map
