"""Narcissus-backed lightcone mock generation core for UNIONS weak-lensing simulations.

Provides the cosmology setup (CAMB with HMCode2020 AGN feedback, normalized by
``sigma8`` or by ``As``), matter shells on comoving-distance or redshift-node
grids, total-matter ``delta_tot`` CAMB shell spectra, lognormal Gaussian
spectrum solving/regularization, and streaming Gauss-Legendre / HEALPix
lightcone synthesis via ``cailmdaley/narcissus`` (CPU ``ducc0`` or NVRTC CUDA
GPU).

This module also holds the reusable two-point, mask, and PSF-leakage helpers
shared by mock post-processing runners in ``scripts/glass_mock/``.

``narcissus``, ``jax``, and ``ducc0`` are imported lazily inside the functions
that use them so that config and CAMB characterization paths resolve in any
CAMB-only environment.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

from ..theory import load_analysis_cosmology

# Cosmology defaults: the analysis cosmology (config/analysis_cosmology.json).
_COSMOLOGY = load_analysis_cosmology()

# Speed of light in km/s for dimensionless comoving distance D_M / D_H.
_C_KMS = 299792.458

# Smallest eigenvalue allowed in the shells' Gaussian correlation matrix.
CORRELATION_FLOOR = 0.01

__all__ = [
    "CORRELATION_FLOOR",
    "MockConfig",
    "build_camb_params",
    "camb_sigma8",
    "camb_shell_geometry",
    "distance_grid",
    "build_shells",
    "build_tophat_shells",
    "shell_weights",
    "matter_shell_cls",
    "born_matrix",
    "solve_gaussian_spectra",
    "realised_spectra",
    "ensure_positive_definite",
    "clip_gaussian_spectra",
    "resolve_device",
    "default_threads",
    "stream_projected_alms",
    "stream_matter_shells",
    "generate_matter",
    "generate_convergence",
    "generate_matter_maps",
    "downgrade_mask",
    "growth_factor",
    "ia_convergence",
    "create_mask_from_catalogue",
    "shape_noise",
    "number_density",
    "validate_shape_noise",
    "validate_number_density",
    "compute_two_point_xi",
    "compute_two_point_cl",
    "compute_two_point_cl_map",
    "get_n_gal_map",
    "compute_leakage_harmony",
    "TREECORR_CONFIG",
]


@dataclass(frozen=True)
class MockConfig:
    """Configuration for a UNIONS narcissus lightcone mock realization.

    Cosmology defaults come from ``config/analysis_cosmology.json``. Amplitude
    is set by ``sigma8`` (``As`` rescaled to reach it) unless ``As`` is given.
    Shells are ``dx`` thick in comoving distance to ``zmax`` unless ``znodes``
    gives explicit redshift nodes.
    """

    # --- resolution / sampling ---
    nside: int = 32
    harmonic_lmax: int | None = None
    seed: int = 42
    # --- shell construction ---
    dx: float = 200.0  # comoving shell thickness [Mpc]
    zmax: float = 3.0
    znodes: tuple | None = None  # redshift nodes of the shells, in place of dx
    # --- cosmology (the analysis cosmology) ---
    h: float = _COSMOLOGY.h
    Om: float = _COSMOLOGY.Omega_m
    Ob: float = _COSMOLOGY.Omega_b
    ns: float = _COSMOLOGY.n_s
    sigma8: float = _COSMOLOGY.sigma_8
    mnu: float = _COSMOLOGY.m_nu
    log_T_AGN: float = _COSMOLOGY.logT_AGN
    As: float | None = None  # the amplitude itself, in place of sigma8
    As_init: float = 2.1e-9  # seed As before sigma8 rescaling
    kmax: float = 20.0
    # --- lightcone / narcissus engine options ---
    target: str = (
        "delta_tot"  # CAMB perturbation variable: delta_tot, delta_nonu, delta_cdm
    )
    grid: str = "gl"  # "gl" (Gauss-Legendre) or "healpix"
    gl_oversample: float = 1.5
    device: str = "auto"  # "auto", "cpu", or "gpu"
    # --- galaxy population (downstream of map generation) ---
    n_arcmin2: float | list = 6.0905
    sigma_e: float | list = 0.2684
    bias: float | list = 1.2  # constant linear galaxy bias b(z)
    phz_sigma_0: float = 0.03
    nbins: int = 1  # number of tomographic bins
    ia_bias: float | None = None
    # --- Runtime options ---
    limber: bool = False
    mask_path: str | None = None
    nz_path: str | None = None
    output_path: str | None = None
    output_prefix: str | None = None

    @classmethod
    def from_yaml(cls, yaml_config, seed=42) -> "MockConfig":
        """Build a mock config from a YAML file, keeping defaults for absent fields."""
        import yaml

        with open(yaml_config) as f:
            data = yaml.safe_load(f)

        overrides = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**{**overrides, "seed": seed})

    @property
    def lmax(self) -> int:
        """Harmonic ceiling; defaults to ``nside`` for the sampled mocks."""
        return self.nside if self.harmonic_lmax is None else self.harmonic_lmax

    @property
    def Oc(self) -> float:
        """Cold dark matter density (CDM = matter - baryons), pre-neutrino."""
        return self.Om - self.Ob

    def check_consistency(self):
        """Check that the configuration in terms of bins is internally consistent."""
        redshift_distributions = np.loadtxt(self.nz_path)
        if redshift_distributions.shape[1] - 1 != self.nbins:
            raise ValueError(
                "The number of tomographic bins is inconsistent with the redshift "
                f"distribution: {redshift_distributions.shape[1] - 1}."
            )

        if isinstance(self.n_arcmin2, list) and len(self.n_arcmin2) != self.nbins:
            raise ValueError(
                f"Number of elements in n_arcmin2 {len(self.n_arcmin2)} "
                f"does not match number of bins {self.nbins}"
            )

        if isinstance(self.sigma_e, list) and len(self.sigma_e) != self.nbins:
            raise ValueError(
                f"Number of elements in sigma_e {len(self.sigma_e)} "
                f"does not match number of bins {self.nbins}"
            )

        if isinstance(self.bias, list) and len(self.bias) != self.nbins:
            raise ValueError(
                f"Number of elements in bias {len(self.bias)} "
                f"does not match number of bins {self.nbins}"
            )

        print("The number of tomographic bins is consistent across inputs...")


def default_threads() -> int:
    """``OMP_NUM_THREADS`` when set, else the CPUs this process may run on."""
    if os.environ.get("OMP_NUM_THREADS"):
        return int(os.environ["OMP_NUM_THREADS"])
    return len(os.sched_getaffinity(0))


def _enable_jax_x64() -> None:
    import jax

    if not jax.config.jax_enable_x64:
        jax.config.update("jax_enable_x64", True)


def resolve_device(device: str = "auto") -> str:
    """Resolve ``device`` into concrete ``'cpu'`` or ``'gpu'``."""
    dev_key = str(device).lower()
    if dev_key not in ("auto", "cpu", "gpu"):
        raise ValueError(f"device must be 'auto', 'cpu', or 'gpu', got {device!r}")

    has_gpu = False
    if dev_key in ("auto", "gpu"):
        try:
            import jax

            has_gpu = len(jax.devices("gpu")) > 0
        except Exception:
            has_gpu = False
        if dev_key == "gpu" and not has_gpu:
            raise RuntimeError("device='gpu' requested, but no JAX GPU device found")

    return "gpu" if (dev_key == "gpu" or (dev_key == "auto" and has_gpu)) else "cpu"


def build_camb_params(config: MockConfig):
    """Build CAMB parameters with ``As`` rescaled to ``sigma8`` (or ``config.As``)."""
    import camb

    pars = camb.CAMBparams()
    pars.set_cosmology(
        H0=100 * config.h,
        omch2=config.Oc * config.h**2,
        ombh2=config.Ob * config.h**2,
        mnu=config.mnu,
    )
    # Neutrino density steals from CDM; re-set with the corrected omch2.
    Oc = config.Oc - pars.omeganu
    pars.set_cosmology(
        H0=100 * config.h,
        omch2=Oc * config.h**2,
        ombh2=config.Ob * config.h**2,
        mnu=config.mnu,
    )

    pars.InitPower.set_params(As=config.As or config.As_init, ns=config.ns)
    pars.WantTransfer = True
    pars.NonLinear = camb.model.NonLinear_both
    pars.NonLinearModel.set_params(
        halofit_version="mead2020_feedback",
        HMCode_logT_AGN=config.log_T_AGN,
    )
    pars.set_matter_power(nonlinear=True, kmax=config.kmax)
    if config.As is not None:
        return pars

    # Rescale As ∝ sigma8^2 so the realized sigma8(z=0) hits the target.
    sigma8_temp = camb.get_results(pars).get_sigma8_0()
    As_scaled = config.As_init * (config.sigma8 / sigma8_temp) ** 2
    init_power = camb.InitialPowerLaw()
    init_power.set_params(As=As_scaled, ns=config.ns)
    pars.InitPower = init_power

    realized = camb_sigma8(pars)
    assert np.isclose(config.sigma8, realized), (
        f"As rescaling missed target sigma8: wanted {config.sigma8}, got {realized}"
    )
    return pars


def camb_sigma8(pars) -> float:
    """Realized ``sigma8(z=0)`` for a CAMB parameter set."""
    import camb

    return float(camb.get_results(pars).get_sigma8_0())


def distance_grid(pars, zmin: float, zmax: float, dx: float) -> np.ndarray:
    """Redshift edges equally spaced in CAMB comoving radial distance by ``dx`` Mpc."""
    import camb

    bg = camb.get_background(pars)
    chi_min = float(bg.comoving_radial_distance(zmin))
    chi_max = float(bg.comoving_radial_distance(zmax))
    n_intervals = max(1, int(math.ceil((chi_max - chi_min) / float(dx))))
    chi_edges = np.linspace(chi_min, chi_max, n_intervals + 1)
    zb = np.asarray(
        bg.redshift_at_comoving_radial_distance(chi_edges), dtype=np.float64
    )
    zb[0] = float(zmin)
    zb[-1] = float(zmax)
    return zb


def build_shells(config: MockConfig, pars=None, *, dz: float = 1e-3):
    """Triangular matter shells via ``narcissus.cosmology.theory.linear_windows``."""
    from narcissus.cosmology.theory import linear_windows

    _enable_jax_x64()
    if config.znodes is not None:
        zb = np.asarray(config.znodes, dtype=np.float64)
    else:
        if pars is None:
            pars = build_camb_params(config)
        zb = distance_grid(pars, 0.0, config.zmax, config.dx)
    return linear_windows(zb, dz=dz)


def build_tophat_shells(znodes, *, n_points: int = 17):
    """Non-overlapping top-hat shells via ``narcissus.cosmology.theory.tophat_windows``."""
    from narcissus.cosmology.theory import tophat_windows

    _enable_jax_x64()
    return tophat_windows(np.asarray(znodes, dtype=np.float64), n_points=n_points)


def camb_shell_geometry(pars, shells):
    """Return ``(z_eff, w_lens, chi, h_over_h0, omega_m0)`` from CAMB background + narcissus."""
    import camb
    from narcissus.fields.lensing import shell_lensing_weight

    _enable_jax_x64()
    bg = camb.get_background(pars)
    z_eff = np.array([float(s.zeff) for s in shells], dtype=np.float64)
    w_lens = np.array(
        [float(shell_lensing_weight(s.za, s.wa, s.zeff)) for s in shells],
        dtype=np.float64,
    )
    d_h = _C_KMS / float(pars.H0)
    chi = np.asarray(bg.comoving_radial_distance(z_eff), dtype=np.float64) / d_h
    h_over_h0 = np.asarray(bg.hubble_parameter(z_eff), dtype=np.float64) / float(
        pars.H0
    )
    omega_m0 = float(pars.omegam)
    return z_eff, w_lens, chi, h_over_h0, omega_m0


def shell_weights(
    z,
    nz,
    shells,
    *,
    method: str = "nnls",
    sumtol: float = 0.01,
    normalize: bool = False,
) -> np.ndarray:
    """Partition ``nz(z)`` onto ``shells`` via ``narcissus.cosmology.theory.partition_nz``.

    Uses ``method="nnls"`` (integral-constrained non-negative least squares onto
    the unit-normalised shell basis) by default so ``int n(z)^2 dz`` is
    preserved on overlapping triangular shells.
    """
    from narcissus.cosmology.theory import partition_nz

    weights = partition_nz(
        np.asarray(z, dtype=np.float64),
        np.asarray(nz, dtype=np.float64),
        shells,
        method=method,
        sumtol=sumtol,
        normalize=normalize,
    )
    return np.asarray(weights, dtype=np.float64)


def matter_shell_cls(
    config: MockConfig,
    pars,
    shells,
    limber: bool | None = None,
    *,
    target: str | None = None,
) -> np.ndarray:
    """Symmetric ``(S, S, lmax + 1)`` CAMB matter shell spectra via ``narcissus``.

    Uses ``target="delta_tot"`` (total matter density contrast, including
    baryons and massive neutrinos) by default.
    """
    from narcissus.fields.lensing import camb_matter_shell_cls

    return camb_matter_shell_cls(
        pars,
        config.lmax,
        shells,
        target=config.target if target is None else target,
        limber=config.limber if limber is None else limber,
        kmax=config.kmax,
    )


def born_matrix(
    pars,
    shells,
    *,
    quadrature: bool = True,
    chi_edges: np.ndarray | None = None,
) -> np.ndarray:
    """``(S, S)`` Born lensing transfer matrix via ``narcissus.fields.lensing.born_weights``.

    Optional ``chi_edges`` ``(S + 1,)`` gives dimensionless comoving cell
    boundaries ``D_M / D_H`` for cell quadrature (defaults to midpoint cells
    between shell centres).
    """
    from narcissus.fields.lensing import born_weights

    z_eff, w_lens, chi, h_over_h0, omega_m0 = camb_shell_geometry(pars, shells)
    w_mat = born_weights(
        chi,
        z_eff,
        w_lens,
        chi,
        h_over_h0,
        omega_m0,
        quadrature=quadrature,
        chi_edges=chi_edges,
    )
    return np.asarray(w_mat, dtype=np.float64)


def solve_gaussian_spectra(
    cls: np.ndarray,
    *,
    shifts: float | np.ndarray = 1.0,
    ncorr: int | None = None,
    ncorr_full_below_ell: int = 0,
    pad: int | None = None,
    cltol: float = 1e-10,
    maxiter: int = 30,
    workers: int = 1,
    device: str = "auto",
) -> np.ndarray:
    """Solve symmetric ``(S, S, nl)`` Gaussian shell spectra via ``narcissus``."""
    import jax.numpy as jnp
    from narcissus.fields import lognormal

    _enable_jax_x64()
    cls_arr = np.asarray(cls, dtype=np.float64)
    gls = lognormal.solve_gaussian_spectra(
        jnp.asarray(cls_arr),
        shifts=shifts,
        ncorr=ncorr,
        ncorr_full_below_ell=ncorr_full_below_ell,
        pad=pad,
        cltol=cltol,
        maxiter=maxiter,
        nthreads=max(1, int(workers)),
        device=device,
    )
    return np.asarray(gls, dtype=np.float64)


def realised_spectra(
    gls: np.ndarray,
    *,
    shifts: float | np.ndarray = 1.0,
    ncorr: int | None = None,
    ncorr_full_below_ell: int = 0,
    pad: int | None = None,
    workers: int = 1,
    device: str = "auto",
) -> np.ndarray:
    """Forward lognormal spectra realised by ``gls`` ``(S, S, nl)`` via ``narcissus``."""
    import jax.numpy as jnp
    from narcissus.fields import lognormal

    _enable_jax_x64()
    out = lognormal.gaussian_to_lognormal_spectra(
        jnp.asarray(gls, dtype=np.float64),
        shifts=shifts,
        ncorr=ncorr,
        ncorr_full_below_ell=ncorr_full_below_ell,
        pad=pad,
        nthreads=max(1, int(workers)),
        device=device,
    )
    return np.asarray(out, dtype=np.float64)


def ensure_positive_definite(
    gls: np.ndarray,
    *,
    floor: float = CORRELATION_FLOOR,
    method: str = "shrink",
    rtol: float | None = None,
    workers: int = 1,
    device: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Regularise ``gls`` ``(S, S, nl)`` to PSD per multipole via ``narcissus``."""
    import jax.numpy as jnp
    from narcissus.fields import lognormal

    _enable_jax_x64()
    gls_pd, factor = lognormal.ensure_positive_definite(
        jnp.asarray(gls, dtype=np.float64),
        floor=float(floor),
        method=method,
        rtol=rtol,
        nthreads=max(1, int(workers)),
        device=device,
    )
    return np.asarray(gls_pd, dtype=np.float64), np.asarray(factor, dtype=np.float64)


def clip_gaussian_spectra(
    gls: np.ndarray,
    *,
    rtol: float | None = None,
    workers: int = 1,
    device: str = "auto",
) -> np.ndarray:
    """Clip negative eigenvalues of ``gls`` ``(S, S, nl)`` per multipole to PSD."""
    gls_pd, _ = ensure_positive_definite(
        gls, method="clip", rtol=rtol, workers=workers, device=device
    )
    return gls_pd


def _prng_key(seed: int):
    import jax

    return jax.random.PRNGKey(int(seed) & 0xFFFFFFFF)


def _ensure_cholesky_safe(gls_use: np.ndarray) -> np.ndarray:
    """Ensure active multipoles of ``gls_use`` ``(S, S, nl)`` pass strict Cholesky.

    Eigenvalue-clipped PSD matrices can have exact zero eigenvalues that cause
    strict ``np.linalg.cholesky`` to raise ``LinAlgError``; at any such
    multipole, add a relative diagonal floor ``1e-11 * max(diag)`` to active
    shells (negligible relative to cosmic variance).
    """
    mat = np.moveaxis(np.asarray(gls_use, dtype=np.float64), -1, 0).copy()
    n_shells = mat.shape[-1]
    eye = np.eye(n_shells, dtype=np.float64)
    changed = False
    for el in range(mat.shape[0]):
        diag = np.diag(mat[el])
        active = diag > 0.0
        if not np.any(active):
            continue
        sub = mat[el][np.ix_(active, active)]
        try:
            np.linalg.cholesky(sub)
        except np.linalg.LinAlgError:
            scale = float(np.max(diag[active]))
            ridge = 1e-11 * scale
            for _ in range(6):
                try:
                    np.linalg.cholesky(
                        sub + ridge * eye[: sub.shape[0], : sub.shape[0]]
                    )
                    break
                except np.linalg.LinAlgError:
                    ridge *= 10.0
            else:
                raise np.linalg.LinAlgError(
                    f"Shell covariance at ell={el} is not Cholesky-factorisable "
                    f"even after relative ridge {ridge / scale:.1e}"
                )
            idx = np.flatnonzero(active)
            mat[el, idx, idx] += ridge
            changed = True
    return np.moveaxis(mat, 0, -1) if changed else gls_use


def stream_projected_alms(
    gls: np.ndarray,
    weights: np.ndarray,
    *,
    seed: int,
    lmax: int,
    nside: int | None = None,
    ncorr: int | None = 3,
    ncorr_full_below_ell: int = 0,
    shifts: float | np.ndarray = 1.0,
    shell_transform: str = "lognormal",
    grid: str = "gl",
    gl_oversample: float = 1.5,
    dtype=np.float64,
    nthreads: int | None = None,
    device: str = "auto",
    return_maps: bool = False,
):
    """Stream correlated matter shells directly into ``(K, nalm)`` projected alms.

    Delegates directly to ``narcissus.fields.lensing.stream_born_convergence_from_key``
    with an ``O(ncorr + 1)`` ring buffer, oversampled Gauss-Legendre SHTs
    (``gl_oversample=1.5`` default), and automatic CPU (multi-threaded ``ducc0``)
    or NVRTC CUDA GPU execution.
    """
    import jax
    import jax.numpy as jnp
    from narcissus.fields import lensing, lognormal, sht

    _enable_jax_x64()
    if shell_transform not in ("lognormal", "gaussian"):
        raise ValueError("shell_transform must be 'lognormal' or 'gaussian'")
    grid_key = str(grid).lower()
    if grid_key not in ("gl", "healpix"):
        raise ValueError("grid must be 'gl' or 'healpix'")
    if grid_key == "gl" and float(gl_oversample) < 1.0:
        raise ValueError("gl_oversample must be >= 1.0")
    if grid_key == "healpix" and nside is None:
        raise ValueError("nside is required when grid='healpix'")

    nthreads = default_threads() if nthreads is None else max(1, int(nthreads))
    resolved_dev = resolve_device(device)
    rdtype = np.dtype(dtype)
    jdtype = jnp.float32 if rdtype == np.float32 else jnp.float64

    gls_arr = np.asarray(gls, dtype=np.float64)
    n_shells = gls_arr.shape[0]
    lmax = int(lmax)
    gls_use = gls_arr[:, :, : lmax + 1]
    if ncorr is None or int(ncorr) >= n_shells - 1 or int(ncorr_full_below_ell) > 0:
        gls_use = _ensure_cholesky_safe(gls_use)
    w_arr = np.asarray(weights, dtype=np.float64)
    single_out = w_arr.ndim == 1
    w_2d = np.atleast_2d(w_arr)
    if w_2d.shape[1] != n_shells:
        raise ValueError(f"weights has {w_2d.shape[1]} shells, expected {n_shells}")

    key = _prng_key(seed)

    if shell_transform == "gaussian":
        # Linear projection of Gaussian shells is exact in harmonic space.
        keys = jax.random.split(key, n_shells)
        latents = jnp.stack(
            [lognormal.white_noise_latents(k, lmax, dtype=jdtype) for k in keys],
            axis=0,
        )
        shell_alms = lognormal.correlate_latents(
            jnp.asarray(gls_use, dtype=jnp.float64),
            latents,
            lmax=lmax,
            ncorr=ncorr,
            ncorr_full_below_ell=ncorr_full_below_ell,
        )
        out_alms = np.asarray(
            jnp.asarray(w_2d, dtype=jdtype) @ shell_alms, dtype=np.complex128
        )
        if not return_maps:
            return out_alms[0] if single_out else out_alms
        import ducc0

        if grid_key == "healpix":
            sht_info = ducc0.healpix.Healpix_Base(int(nside), "RING").sht_info()
            acc_maps = np.stack(
                [
                    ducc0.sht.synthesis(
                        alm=out_alms[k : k + 1],
                        spin=0,
                        lmax=lmax,
                        nthreads=nthreads,
                        **sht_info,
                    )[0].astype(rdtype, copy=False)
                    for k in range(out_alms.shape[0])
                ],
                axis=0,
            )
        else:
            ntheta, nphi = sht.gl_shape(lmax, oversample=float(gl_oversample))
            acc_maps = np.stack(
                [
                    ducc0.sht.synthesis_2d(
                        alm=out_alms[k : k + 1],
                        spin=0,
                        lmax=lmax,
                        mmax=lmax,
                        geometry="GL",
                        ntheta=ntheta,
                        nphi=nphi,
                        nthreads=nthreads,
                    )[0].astype(rdtype, copy=False)
                    for k in range(out_alms.shape[0])
                ],
                axis=0,
            )
        if single_out:
            return out_alms[0], acc_maps[0]
        return out_alms, acc_maps

    grid_arg = "GL" if grid_key == "gl" else "healpix"
    if not return_maps:
        alms_j = lensing.stream_born_convergence_from_key(
            jnp.asarray(gls_use, dtype=jnp.float64),
            key,
            jnp.asarray(w_2d, dtype=jdtype),
            ncorr=ncorr,
            ncorr_full_below_ell=ncorr_full_below_ell,
            nside=nside,
            lmax=lmax,
            shifts=shifts,
            grid=grid_arg,
            gl_oversample=float(gl_oversample),
            dtype=jdtype,
            nthreads=nthreads,
            return_alm=True,
            device=resolved_dev,
        )
        out_alms = np.asarray(alms_j, dtype=np.complex128)
        return out_alms[0] if single_out else out_alms

    maps_j = lensing.stream_born_convergence_from_key(
        jnp.asarray(gls_use, dtype=jnp.float64),
        key,
        jnp.asarray(w_2d, dtype=jdtype),
        ncorr=ncorr,
        ncorr_full_below_ell=ncorr_full_below_ell,
        nside=nside,
        lmax=lmax,
        shifts=shifts,
        grid=grid_arg,
        gl_oversample=float(gl_oversample),
        dtype=jdtype,
        nthreads=nthreads,
        return_alm=False,
        device=resolved_dev,
    )
    acc_maps = np.asarray(maps_j, dtype=rdtype)
    n_out = acc_maps.shape[0]
    if grid_key == "gl":
        out_alms = np.stack(
            [
                np.asarray(
                    sht.map2alm_gl(
                        jnp.asarray(acc_maps[k]), lmax, spin=0, nthreads=nthreads
                    ),
                    dtype=np.complex128,
                )
                for k in range(n_out)
            ],
            axis=0,
        )
    else:
        out_alms = np.stack(
            [
                np.asarray(
                    sht.map2alm(
                        jnp.asarray(acc_maps[k]), lmax, spin=0, nthreads=nthreads
                    ),
                    dtype=np.complex128,
                )
                for k in range(n_out)
            ],
            axis=0,
        )
    if single_out:
        return out_alms[0], acc_maps[0]
    return out_alms, acc_maps


def stream_matter_shells(
    gls: np.ndarray,
    *,
    seed: int,
    lmax: int,
    nside: int | None = None,
    ncorr: int | None = 3,
    shifts: float | np.ndarray = 1.0,
    grid: str = "healpix",
    gl_oversample: float = 1.5,
    dtype=np.float64,
    nthreads: int | None = None,
    device: str = "auto",
):
    """Yield ``delta_i`` shell maps one at a time via ``narcissus.fields.lognormal.iter_lognormal_shells``."""
    import jax.numpy as jnp
    from narcissus.fields import lognormal

    _enable_jax_x64()
    grid_key = str(grid).lower()
    if grid_key not in ("gl", "healpix"):
        raise ValueError("grid must be 'gl' or 'healpix'")
    if grid_key == "healpix" and nside is None:
        raise ValueError("nside is required when grid='healpix'")

    nthreads = default_threads() if nthreads is None else max(1, int(nthreads))
    resolved_dev = resolve_device(device)
    rdtype = np.dtype(dtype)
    jdtype = jnp.float32 if rdtype == np.float32 else jnp.float64
    gls_use = np.asarray(gls, dtype=np.float64)[:, :, : int(lmax) + 1]
    n_shells = gls_use.shape[0]
    if ncorr is None or int(ncorr) >= n_shells - 1:
        gls_use = _ensure_cholesky_safe(gls_use)
    grid_arg = "GL" if grid_key == "gl" else "healpix"

    for _, delta_i in lognormal.iter_lognormal_shells(
        gls_use,
        _prng_key(seed),
        nside=nside,
        lmax=int(lmax),
        shifts=shifts,
        ncorr=ncorr,
        grid=grid_arg,
        gl_oversample=float(gl_oversample),
        dtype=jdtype,
        nthreads=nthreads,
        device=resolved_dev,
    ):
        yield np.asarray(delta_i, dtype=rdtype)


def generate_matter(
    config: MockConfig,
    gls,
    ncorr: int | None = 3,
    *,
    grid: str = "healpix",
    nthreads: int | None = None,
):
    """Yield correlated lognormal matter overdensity maps ``delta_i`` shell by shell."""
    return stream_matter_shells(
        gls,
        seed=config.seed,
        lmax=config.lmax,
        nside=config.nside,
        ncorr=ncorr,
        grid=grid,
        gl_oversample=config.gl_oversample,
        nthreads=nthreads,
        device=config.device,
    )


def _separable_born_coeffs(
    w_born: np.ndarray, chi: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """Factor strictly lower-triangular flat Born weights ``w_born[i, j] = a[j] - b[j] / chi[i]``."""
    n_shells = w_born.shape[0]
    a = np.zeros(n_shells, dtype=np.float64)
    b = np.zeros(n_shells, dtype=np.float64)
    for j in range(n_shells - 1):
        if j == n_shells - 2:
            a[j] = w_born[n_shells - 1, j]
        else:
            inv_next = 1.0 / chi[j + 1]
            inv_last = 1.0 / chi[n_shells - 1]
            b[j] = (w_born[n_shells - 1, j] - w_born[j + 1, j]) / (inv_next - inv_last)
            a[j] = w_born[n_shells - 1, j] + b[j] * inv_last
    recon = np.tril(a[None, :] - b[None, :] / chi[:, None], -1) + np.diag(
        np.diag(w_born)
    )
    if np.allclose(recon, w_born, rtol=1e-11, atol=1e-13):
        return a, b
    return None


def generate_convergence(
    config: MockConfig,
    pars,
    shells,
    gls,
    *,
    ncorr: int | None = 3,
    quadrature: bool = True,
    chi_edges: np.ndarray | None = None,
    nthreads: int | None = None,
):
    """Yield ``(delta_i, kappa_i)`` HEALPix maps shell by shell in O(1) map memory.

    Uses the exact separable flat-Born prefix sums ``kappa_i = A_i - B_i / chi_i + w_ii delta_i``
    (holding two running accumulator maps instead of all ``S`` shells).
    """
    _, _, chi, _, _ = camb_shell_geometry(pars, shells)
    w_born = born_matrix(pars, shells, quadrature=quadrature, chi_edges=chi_edges)
    n_shells = w_born.shape[0]
    coeffs = _separable_born_coeffs(w_born, chi)
    if coeffs is not None:
        a, b = coeffs
        acc_a = None
        acc_b = None
        for i, delta_i in enumerate(
            generate_matter(config, gls, ncorr=ncorr, grid="healpix", nthreads=nthreads)
        ):
            if acc_a is None:
                acc_a = np.zeros_like(delta_i)
                acc_b = np.zeros_like(delta_i)
            kappa_i = acc_a - acc_b / chi[i]
            if w_born[i, i] != 0.0:
                kappa_i = kappa_i + w_born[i, i] * delta_i
            yield delta_i, kappa_i
            if i < n_shells - 1:
                acc_a += a[i] * delta_i
                acc_b += b[i] * delta_i
        return

    deltas = []
    for i, delta_i in enumerate(
        generate_matter(config, gls, ncorr=ncorr, grid="healpix", nthreads=nthreads)
    ):
        deltas.append(delta_i)
        kappa_i = np.zeros_like(delta_i)
        for j in range(i + 1):
            w_ij = w_born[i, j]
            if w_ij != 0.0:
                kappa_i += w_ij * deltas[j]
        yield delta_i, kappa_i


def generate_matter_maps(
    config: MockConfig,
    pars,
    shells,
    cls,
    *,
    ncorr: int | None = 3,
    quadrature: bool = True,
    workers: int | None = None,
):
    """Yield ``(delta, kappa, gamma1, gamma2)`` HEALPix maps shell by shell via narcissus."""
    import jax.numpy as jnp
    from narcissus.fields.lensing import kappa_to_shear

    _enable_jax_x64()
    nthreads = default_threads() if workers is None else max(1, int(workers))
    gls = solve_gaussian_spectra(cls, ncorr=ncorr, workers=nthreads)
    gls, _ = ensure_positive_definite(gls)
    shear_lmax = 3 * config.nside - 1
    for delta_i, kappa_i in generate_convergence(
        config, pars, shells, gls, ncorr=ncorr, quadrature=quadrature, nthreads=nthreads
    ):
        gamma_i = np.asarray(
            kappa_to_shear(
                jnp.asarray(kappa_i),
                lmax=shear_lmax,
                nside=config.nside,
                nthreads=nthreads,
            ),
            dtype=np.float64,
        )
        yield delta_i, kappa_i, gamma_i[0], gamma_i[1]


# --- mask / galaxy-sampling helpers (used by generation & post-processing runners) ---


def downgrade_mask(mask, nside):
    """Downgrade a HEALPix mask to a lower ``nside`` (>=0.75 -> 1, else 0)."""
    import healpy as hp

    nside_mask = hp.get_nside(mask)
    if nside_mask == nside:
        return mask
    print(f"[!] Downgrading mask from Nside {nside_mask} to Nside {nside}.")
    print("[!] Pixels with values <0.75 will be set to 0.0")
    print("[!] Pixels with values >=0.75 will be set to 1.0")
    mask_down = hp.ud_grade(mask, nside)
    mask_down[mask_down < 0.75] = 0.0
    mask_down[mask_down >= 0.75] = 1.0
    print("[!] Done.")
    return mask_down


def _growth_E_sq(z, om0):
    """Flat-LCDM ``E^2(z) = H^2(z)/H0^2``."""
    return om0 * (1 + z) ** 3 + 1 - om0


def _growth_integrand(z, om0):
    """Growth-factor redshift integrand."""
    return (z + 1) / (_growth_E_sq(z, om0)) ** 1.5


def _growth_factor_single(z, om0):
    """Normalised linear growth factor at a single redshift."""
    import scipy as sp

    first = sp.integrate.quad(_growth_integrand, z, np.inf, args=(om0,))[0]
    second = sp.integrate.quad(_growth_integrand, 0, np.inf, args=(om0,))[0]
    return (_growth_E_sq(z, om0) ** 0.5) * first / second


def growth_factor(z, om0):
    """Normalised linear growth factor ``D(z)`` (scalar or array ``z``)."""
    if isinstance(z, (float, int)):
        return _growth_factor_single(z, om0)
    return np.array([_growth_factor_single(zi, om0) for zi in list(z)])


def ia_convergence(delta, shell, config):
    """Intrinsic-alignment contribution to the convergence (NLA model)."""
    import astropy.constants as const
    import astropy.units as u

    Om0 = config.Om
    A_ia = config.ia_bias
    z_eff = float(shell.zeff) if hasattr(shell, "zeff") else float(shell[2])
    c1 = 5e-14 * (u.Mpc**3.0) / u.solMass
    c1_cgs = (c1 * (1.0 / config.h) ** 2.0).cgs
    H0 = (100 * config.h * u.km / u.s / u.Mpc).to(u.s**-1)
    G = const.G.cgs
    rho_crit = 3 * H0**2 / (8 * np.pi * G)
    rho_c1 = (c1_cgs * rho_crit).to_value(u.dimensionless_unscaled)
    prefactor = -A_ia * rho_c1 * Om0
    return prefactor / growth_factor(z_eff, Om0) * delta


def create_mask_from_catalogue(nside, path, output, ra_col="RA", dec_col="DEC"):
    """Write a HEALPix footprint mask from the populated pixels of a catalogue."""
    import healpy as hp

    from sp_validation.io import read_catalogue

    cat_gal = read_catalogue(path, columns=[ra_col, dec_col])
    ra = cat_gal[ra_col]
    dec = cat_gal[dec_col]

    theta = (90.0 - dec) * np.pi / 180.0
    phi = ra * np.pi / 180.0
    pix = hp.ang2pix(nside, theta, phi)

    _unique_pix, _idx, idx_rep = np.unique(pix, return_index=True, return_inverse=True)
    n_gal = np.zeros(hp.nside2npix(nside))
    n_gal[np.unique(pix)] = np.bincount(idx_rep)
    mask = n_gal != 0

    hp.write_map(output, mask, dtype=np.float32, overwrite=True)


# --- shape noise and number density on mock catalogues ----------------------


def shape_noise(e1, e2, w):
    return np.sqrt(
        0.5
        * (np.sum(e1**2 * w**2) / np.sum(w**2) + np.sum(e2**2 * w**2) / np.sum(w**2))
    )


def number_density(w, area):
    return np.sum(w) ** 2 / np.sum(w**2) / area


def validate_shape_noise(cat, tomo=True, e1_col="e1", e2_col="e2", w_col="w"):
    e1 = cat[e1_col]
    e2 = cat[e2_col]
    w = cat[w_col]
    sigma_e = shape_noise(e1, e2, w)
    print(f"Non-tomographic shape noise: {sigma_e}")

    if tomo:
        for b in range(1, cat["TOM_BIN_ID"].max() + 1):
            e1_bin = e1[cat["TOM_BIN_ID"] == b]
            e2_bin = e2[cat["TOM_BIN_ID"] == b]
            w_bin = w[cat["TOM_BIN_ID"] == b]
            sigma_e_bin = shape_noise(e1_bin, e2_bin, w_bin)
            print(f"Tomographic shape noise (bin {b}): {sigma_e_bin}")


def validate_number_density(cat, mask, tomo=True, w_col="w"):
    from cs_util.cat import mask_area_deg2

    w = cat[w_col]
    area = mask_area_deg2(mask) * 60 * 60  # area in arcmin^2
    n_gal = number_density(w, area)
    print(f"Non-tomographic number density: {n_gal}")

    if tomo:
        for b in range(1, cat["TOM_BIN_ID"].max() + 1):
            w_bin = w[cat["TOM_BIN_ID"] == b]
            n_gal_bin = number_density(w_bin, area)
            print(f"Tomographic number density (bin {b}): {n_gal_bin}")


# --- two-point statistics on mock catalogues --------------------------------

TREECORR_CONFIG = {
    "ra_units": "degrees",
    "dec_units": "degrees",
    "min_sep": 1.0,
    "max_sep": 250.0,
    "nbins": 20,
    "sep_units": "arcmin",
    "num_threads": 4,
}


def _mock_powspace_bin(nside, lmin, n_bins):
    """Powspace NaMaster binning for mock harmonic statistics."""
    from sp_validation.pseudo_cl import make_namaster_bin, pseudo_cl_geometry

    _lmin, lmax, b_lmax = pseudo_cl_geometry(nside)
    b = make_namaster_bin(lmin, lmax, b_lmax, "powspace", n_ell_bins=n_bins, power=0.5)
    return b, b.get_effective_ells(), lmax, b_lmax


def compute_two_point_xi(cat, config=None):
    """Configuration-space shear 2PCF (treecorr ``GGCorrelation``) for a mock."""
    import treecorr

    treecorr_config = TREECORR_CONFIG if config is None else config
    treecorr_cat = treecorr.Catalog(
        ra=cat["ra"],
        dec=cat["dec"],
        g1=cat["e1"],
        g2=cat["e2"],
        ra_units="degrees",
        dec_units="degrees",
    )
    gg = treecorr.GGCorrelation(treecorr_config)
    gg.process(treecorr_cat)
    return gg


def get_n_gal_map(nside, ra, dec, unique_pix=None, idx=None, idx_rep=None):
    """Galaxy-count HEALPix map, shape ``(npix,)``."""
    from sp_validation.pseudo_cl import get_n_gal_map as _get_n_gal_map

    return _get_n_gal_map(
        nside, ra, dec, unique_pix=unique_pix, idx=idx, idx_rep=idx_rep
    )


def compute_two_point_cl(cat, nside=1024, lmin=8, n_bins=32):
    """Catalogue-based NaMaster pseudo-Cl for an unweighted mock shear field."""
    import pymaster as nmt

    e1 = cat["e1"]
    e2 = cat["e2"]
    ra = cat["ra"]
    dec = cat["dec"]
    del cat

    ra[ra < 0] += 360

    b, ell_eff, lmax, b_lmax = _mock_powspace_bin(nside, lmin, n_bins)

    factor = -1
    f_all = nmt.NmtFieldCatalog(
        positions=[ra, dec],
        weights=np.ones_like(e1),
        field=[e1, factor * e2],
        lmax=b_lmax,
        lmax_mask=b_lmax,
        spin=2,
        lonlat=True,
    )

    wsp = nmt.NmtWorkspace.from_fields(f_all, f_all, b)
    cl_coupled = nmt.compute_coupled_cell(f_all, f_all)
    cl_all = wsp.decouple_cell(cl_coupled)

    cl_coupled = np.concatenate([np.arange(lmax)[np.newaxis, :], cl_coupled])
    cl_all = np.concatenate([ell_eff[np.newaxis, ...], cl_all])
    return cl_coupled, cl_all


def compute_two_point_cl_map(cat, nside=1024, lmin=8, n_bins=32):
    """Map-based NaMaster pseudo-Cl for an unweighted mock shear field."""
    import healpy as hp
    import pymaster as nmt

    from sp_validation.pseudo_cl import get_pixels

    e1 = cat["e1"]
    e2 = cat["e2"]
    ra = cat["ra"]
    dec = cat["dec"]
    del cat

    ra[ra < 0] += 360

    b, ell_eff, lmax, b_lmax = _mock_powspace_bin(nside, lmin, n_bins)

    factor = -1
    unique_pix, idx, idx_rep = get_pixels(ra, dec, nside)
    n_gal_map = get_n_gal_map(
        nside, ra, dec, unique_pix=unique_pix, idx=idx, idx_rep=idx_rep
    )
    mask = n_gal_map > 0

    shear_map_e1 = np.zeros(hp.nside2npix(nside))
    shear_map_e2 = np.zeros(hp.nside2npix(nside))
    shear_map_e1[unique_pix] += np.bincount(idx_rep, weights=e1)
    shear_map_e2[unique_pix] += np.bincount(idx_rep, weights=e2)
    shear_map_e1[mask] /= n_gal_map[mask]
    shear_map_e2[mask] /= n_gal_map[mask]

    f_all = nmt.NmtField(
        mask=n_gal_map,
        maps=[shear_map_e1, factor * shear_map_e2],
        lmax=b_lmax,
    )

    wsp = nmt.NmtWorkspace.from_fields(f_all, f_all, b)
    cl_coupled = nmt.compute_coupled_cell(f_all, f_all)
    cl_all = wsp.decouple_cell(cl_coupled)

    cl_coupled = np.concatenate([np.arange(lmax)[np.newaxis, :], cl_coupled])
    cl_all = np.concatenate([ell_eff[np.newaxis, ...], cl_all])
    return cl_coupled, cl_all


def compute_leakage_harmony(cat, cat_star, nside=1024, lmin=8, n_bins=32):
    """Harmonic-space PSF-leakage rho_0 / tau_0 from galaxy + star catalogues."""
    import pymaster as nmt

    e1 = cat["e1"]
    e2 = cat["e2"]
    e1_psf = cat_star["HSM_G1_PSF"]
    e2_psf = cat_star["HSM_G2_PSF"]

    ra = cat["ra"]
    dec = cat["dec"]
    ra_star = cat_star["RA"]
    dec_star = cat_star["DEC"]
    del cat

    ra[ra < 0] += 360
    ra_star[ra_star < 0] += 360

    b, ell_eff, _lmax, b_lmax = _mock_powspace_bin(nside, lmin, n_bins)

    factor = -1
    f_psf = nmt.NmtFieldCatalog(
        positions=[ra_star, dec_star],
        weights=np.ones_like(ra_star),
        field=[e1_psf, factor * e2_psf],
        lmax=b_lmax,
        lmax_mask=b_lmax,
        spin=2,
        lonlat=True,
    )
    f_gal = nmt.NmtFieldCatalog(
        positions=[ra, dec],
        weights=np.ones_like(ra),
        field=[e1, factor * e2],
        lmax=b_lmax,
        lmax_mask=b_lmax,
        spin=2,
        lonlat=True,
    )

    wsp = nmt.NmtWorkspace.from_fields(f_psf, f_psf, b)
    rho_cl = wsp.decouple_cell(nmt.compute_coupled_cell(f_psf, f_psf))
    rho_cl = np.concatenate([ell_eff[np.newaxis, ...], rho_cl])

    wsp = nmt.NmtWorkspace.from_fields(f_gal, f_psf, b)
    tau_cl = wsp.decouple_cell(nmt.compute_coupled_cell(f_gal, f_psf))
    tau_cl = np.concatenate([ell_eff[np.newaxis, ...], tau_cl])

    return rho_cl, tau_cl
