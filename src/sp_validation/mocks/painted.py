"""Catalogue-painted narcissus mocks: a known lensing signal on a real catalogue.

A painted mock keeps everything about a real shear catalogue except the
cosmological signal: its galaxy positions, weights, PSF columns and the
modulus of each calibrated ellipticity. Each ellipticity is rotated to a
random angle, which erases the real shear, and a correlated lognormal
``narcissus`` total-matter (``delta_tot``) sky is sheared onto it. Every seed
draws an independent sky and independent rotations; only the geometry is fixed,
as it is for the one real data vector, so the scatter across seeds is the
variance conditional on the survey's geometry.

Two stages, each with its own CLI and workflow rule:

1. ``generate_lensing_maps`` makes one sky per seed: correlated lognormal
   total-matter shells from ``mocks.lightcone``, streamed directly on an
   oversampled Gauss-Legendre grid (``gl_oversample=1.5``) into source
   convergence alms (``kappa_alm.npz``); ``spectra.npz`` holds that alm's
   realised spectra beside the shell-ensemble theory. Seed-independent shell
   spectra are solved once and cached (``prepare_lensing_spectra``).
2. ``paint_catalogue`` streams a catalogue and evaluates convergence and shear
   at each galaxy position with a non-uniform spherical-harmonic transform
   (``evaluate_alm``). No pixel window enters anywhere: the shells are drawn
   from unwindowed spectra and the sky is never read off a pixel grid.
   Optional injections, PSF leakage ``alpha e_PSF``, a constant additive term
   and a pure-B field, are added on top of the same noise, so a catalogue with
   an injection differs from the clean one by exactly the injection.

Skies are kept as alms in npz: they are inputs to painting, not data vectors.
Anything measured on a painted catalogue goes through cosmo_val to SACC.
Maps follow HEALPix. A catalogue is written for cosmo_val's ``pol_factor``
(``-1`` for UNIONS): its map ``(e1, pol_factor * e2)`` is minus the HEALPix
shear, so for UNIONS the catalogue is HEALPix ``(Q, U) = (-e1, e2)``, the
data's convention. Every output records ``pol_factor``.
``narcissus`` and ``ducc0`` are imported inside the functions that use them.
"""

from __future__ import annotations

from dataclasses import asdict

import numpy as np

from sp_validation.mocks.lightcone import (
    CORRELATION_FLOOR,
    born_matrix,
    build_camb_params,
    build_shells,
    default_threads,
    ensure_positive_definite,
    matter_shell_cls,
    realised_spectra,
    shell_weights,
    solve_gaussian_spectra,
    stream_projected_alms,
)

__all__ = [
    "CORRELATION_FLOOR",
    "SOLVER_TOLERANCE",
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
    "rotate_positions",
    "evaluate_rotated",
    "draw_convergence_alms",
    "generate_lensing_maps",
    "draw_b_mode_alm",
    "b_mode_cl",
    "paint_shear",
    "paint_catalogue",
    "default_threads",
]


def source_shell_weights(z, nz, shells) -> np.ndarray:
    """Normalized non-negative partition of a single source n(z) onto shells."""
    z, nz = np.asarray(z, dtype=np.float64), np.asarray(nz, dtype=np.float64)
    if z.ndim != 1 or nz.shape != z.shape or np.any(np.diff(z) <= 0):
        raise ValueError("n(z) needs matching 1D arrays and increasing redshifts")
    if not np.all(np.isfinite(nz)) or np.any(nz < 0):
        raise ValueError("n(z) must be finite and non-negative")
    norm = float(np.trapezoid(nz, z))
    if norm <= 0:
        raise ValueError("n(z) has zero integral")
    weights = shell_weights(z, nz / norm, shells)
    total = float(np.sum(weights))
    if total <= 0:
        raise ValueError("n(z) has zero overlap with the matter shells")
    return weights / total


def projected_convergence_weights(
    pars,
    shells,
    weights,
    *,
    quadrature: bool = True,
) -> np.ndarray:
    """Linear response ``(S,)`` of the n(z)-averaged convergence to matter shells.

    Uses ``narcissus`` 16-node Gauss-Legendre Born cell quadrature by default;
    pass ``quadrature=False`` for point-sampled multi-plane weights.
    """
    w_mat = born_matrix(pars, shells, quadrature=quadrature)
    w_src = np.asarray(weights, dtype=np.float64)
    return w_src @ w_mat


def projected_theory(cls, transfer, lmax, ncorr=3) -> dict[str, np.ndarray]:
    """Exact shell-ensemble convergence and shear-E spectra.

    ``cls`` is symmetric ``(S, S, nl)``; ``transfer`` is ``(nbins, nshells)``;
    ``cl_kk`` and ``cl_ee`` are ``(nbins, nbins, lmax + 1)``.
    The source partition and the finite ``ncorr`` covariance match the map
    generator. The spin-2 / convergence conversion is spherical, including its
    low-ell factor.
    """
    cls_arr = np.asarray(cls, dtype=np.float64)[:, :, : lmax + 1]
    tr = np.atleast_2d(np.asarray(transfer, dtype=np.float64))
    nbins, nshells = tr.shape
    kk = np.zeros((nbins, nbins, lmax + 1), dtype=np.float64)
    max_lag = nshells - 1 if ncorr is None else int(ncorr)
    for i in range(nshells):
        for j in range(max(0, i - max_lag), i + 1):
            pair = np.outer(tr[:, i], tr[:, j])
            if i != j:
                pair = pair + pair.T
            kk += pair[..., None] * cls_arr[i, j]
    ell = np.arange(lmax + 1, dtype=float)
    factor = np.zeros_like(ell)
    factor[2:] = (ell[2:] + 2) * (ell[2:] - 1) / (ell[2:] * (ell[2:] + 1))
    return dict(ell=ell.astype(int), cl_kk=kk, cl_ee=kk * factor)


def _band_mask(n_shells: int, ncorr: int | None) -> np.ndarray:
    idx = np.arange(n_shells)
    if ncorr is None:
        return np.ones((n_shells, n_shells), dtype=bool)
    return np.abs(idx[:, None] - idx[None, :]) <= int(ncorr)


def solve_shell_spectra(
    cls: np.ndarray,
    *,
    ncorr: int | None = 3,
    shifts: float | np.ndarray = 1.0,
    workers: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve symmetric ``(S, S, nl)`` lognormal Gaussian spectra via ``narcissus``.

    Returns ``(gaussian_cls, achieved_cls)``, both symmetric ``(S, S, nl)`` arrays.
    """
    cls_arr = np.asarray(cls, dtype=np.float64)
    gls = solve_gaussian_spectra(cls_arr, shifts=shifts, ncorr=ncorr, workers=workers)
    achieved = realised_spectra(gls, shifts=shifts, ncorr=ncorr, workers=workers)
    return gls, achieved


# Largest tolerated scale-relative difference between achieved and requested.
SOLVER_TOLERANCE = 1e-4


def check_gaussian_solve(
    requested: np.ndarray,
    achieved: np.ndarray,
    *,
    ncorr: int | None = 3,
) -> float:
    """Worst scale-relative residual of the lognormal solve; raises above ``SOLVER_TOLERANCE``."""
    req = np.asarray(requested, dtype=np.float64)
    got = np.asarray(achieved, dtype=np.float64)
    n_shells = req.shape[0]
    nl = min(req.shape[-1], got.shape[-1])
    autos = np.diagonal(req[:, :, :nl], axis1=0, axis2=1).T  # (S, nl)
    mask = _band_mask(n_shells, ncorr)
    worst = 0.0
    for i in range(n_shells):
        for j in range(i + 1):
            if not mask[i, j]:
                continue
            wanted = req[i, j, :nl]
            if not np.any(wanted != 0.0):
                continue
            scale = np.sqrt(np.abs(autos[i] * autos[j]))
            keep = scale > 0
            residual = np.abs(got[i, j, :nl] - wanted)[keep] / scale[keep]
            worst = max(worst, float(np.max(residual, initial=0.0)))
    if worst > SOLVER_TOLERANCE:
        raise ValueError(f"Lognormal solve misses the requested spectra by {worst}")
    return worst


def positive_correlations(
    gaussian: np.ndarray,
    *,
    floor: float = CORRELATION_FLOOR,
) -> tuple[np.ndarray, np.ndarray]:
    """Ensure the shells' Gaussian correlation matrix is positive definite at every ell."""
    return ensure_positive_definite(gaussian, floor=floor)


def prepare_lensing_spectra(
    config,
    cache_dir,
    workers: int = 1,
    *,
    ncorr: int = 3,
    quadrature: bool = True,
):
    """Cache seed-independent matter/Gaussian spectra and source theory via ``narcissus``.

    The n(z) file holds redshifts and one column per source bin. ``weights``
    and ``transfer`` are ``(nbins, nshells)``, ``cl_kk`` and ``cl_ee``
    ``(nbins, nbins, lmax + 1)``, and ``matter_cls`` / ``gaussian_cls`` /
    ``achieved_cls`` are symmetric ``(nshells, nshells, lmax + 1)``.
    """
    import fcntl
    import hashlib
    import json
    from pathlib import Path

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
            "target",
        )
    }
    physics.update(
        lmax=config.lmax,
        ncorr=int(ncorr),
        quadrature=bool(quadrature),
        engine="narcissus",
        schema=6,
    )
    digest = hashlib.sha256(
        json.dumps(physics, sort_keys=True).encode() + nz_path.read_bytes()
    ).hexdigest()[:20]
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"cls_{digest}.npz"

    pars = build_camb_params(config)
    shells = build_shells(config, pars)
    with (root / f"cls_{digest}.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            print(f"Computing seed-independent matter spectra: {path}", flush=True)
            matter_path = path.with_suffix(".matter.npz")
            if matter_path.exists():
                with np.load(matter_path) as saved:
                    cls = np.asarray(saved["matter_cls"], dtype=np.float64)
            else:
                cls = matter_shell_cls(
                    config, pars, shells, limber=config.limber, target=config.target
                )
                matter_tmp = matter_path.with_suffix(".tmp.npz")
                np.savez(matter_tmp, matter_cls=cls)
                matter_tmp.replace(matter_path)
            nz = np.loadtxt(nz_path)
            if nz.ndim != 2 or nz.shape[1] < 2:
                raise ValueError("n(z) needs a redshift and one column per source bin")
            if np.any(nz[nz[:, 0] > config.zmax, 1:] > 0):
                raise ValueError("zmax truncates nonzero source n(z)")
            weights = np.array(
                [source_shell_weights(nz[:, 0], column, shells) for column in nz.T[1:]]
            )
            transfer = np.array(
                [
                    projected_convergence_weights(
                        pars, shells, w, quadrature=quadrature
                    )
                    for w in weights
                ]
            )
            theory = projected_theory(cls, transfer, config.lmax, ncorr=ncorr)
            gls, achieved = solve_shell_spectra(
                cls[:, :, : config.lmax + 1], ncorr=ncorr, workers=workers
            )
            gls, shrinkage = positive_correlations(gls)
            arrays = dict(
                matter_cls=cls[:, :, : config.lmax + 1],
                achieved_cls=achieved,
                gaussian_cls=gls,
                cross_shrinkage=shrinkage,
                weights=weights,
                transfer=transfer,
                **theory,
            )
            temporary = path.with_suffix(".tmp.npz")
            np.savez(temporary, **arrays)
            temporary.replace(path)
            path.with_suffix(".json").write_text(json.dumps(physics, indent=2))
    with np.load(path) as cached:
        spectra = {key: cached[key] for key in cached.files}
    print(f"Using spectra cache: {path}", flush=True)
    spectra["solver_residual"] = check_gaussian_solve(
        spectra["matter_cls"], spectra["achieved_cls"], ncorr=ncorr
    )
    return pars, shells, spectra, path


def shear_alm(kappa_alm):
    """Shear E-mode alm of a convergence alm, in healpy's (E, B) convention.

    The spherical spin factor ``+sqrt((l+2)(l-1)/(l(l+1)))``: through
    ``healpy.alm2map_spin`` or :func:`evaluate_alm` the shear around a peak of
    convergence is tangential (HEALPix ``Q < 0`` at the pole), and
    :func:`paint_shear` maps it to the catalogue convention ``(-Q, U)``.
    """
    import healpy as hp

    lmax = hp.Alm.getlmax(len(kappa_alm))
    ell = np.arange(lmax + 1, dtype=float)
    factor = np.zeros_like(ell)
    factor[2:] = np.sqrt((ell[2:] + 2) * (ell[2:] - 1) / (ell[2:] * (ell[2:] + 1)))
    return hp.almxfl(kappa_alm, factor)


def read_sky(maps_dir):
    """The convergence alm saved by ``generate_lensing_maps`` in ``maps_dir``."""
    from pathlib import Path

    with np.load(Path(maps_dir) / "kappa_alm.npz") as saved:
        return saved["alm"]


def evaluate_alm(alm, ra, dec, *, epsilon=1e-10, nthreads=1):
    """Non-uniform spherical-harmonic synthesis at sky positions (degrees).

    ``alm`` has shape ``(1, nalm)`` for a scalar field or ``(2, nalm)`` for the
    ``(E, B)`` pair of a spin-2 field, in healpy ordering. Returns ``(1, N)``
    or HEALPix-convention ``(Q, U)`` = ``(gamma1, gamma2)`` of shape ``(2, N)``.
    This is ``ducc0.sht.experimental.synthesis_general``: the band-limited sum
    at each position to relative accuracy ``epsilon``, with no pixel window
    (a nearest-pixel lookup of a map would add one). Each call
    has a fixed setup of about one full-sky synthesis (~4 s at lmax 8192 on 28
    threads, ~75 s on one) and a negligible per-point cost (16M points in
    under 5 s on 28 threads), so callers pass millions of positions at a time.
    """
    import ducc0
    import healpy as hp

    alm = np.atleast_2d(alm)
    if alm.shape[0] not in (1, 2):
        raise ValueError("alm needs one scalar or two (E, B) rows")
    ra, dec = np.asarray(ra, dtype=float), np.asarray(dec, dtype=float)
    if ra.shape != dec.shape or ra.ndim != 1:
        raise ValueError("Positions must be matching 1D arrays")
    if not (np.all(np.isfinite(ra)) and np.all(np.isfinite(dec))):
        raise ValueError("Galaxy positions must be finite")
    if np.any(np.abs(dec) > 90):
        raise ValueError("Declination lies outside [-90, 90]")
    loc = np.empty((len(ra), 2))
    loc[:, 0] = np.radians(90 - dec)
    loc[:, 1] = np.radians(np.mod(ra, 360))
    return ducc0.sht.experimental.synthesis_general(
        alm=np.ascontiguousarray(alm, dtype=complex),
        spin=0 if alm.shape[0] == 1 else 2,
        lmax=hp.Alm.getlmax(alm.shape[1]),
        loc=loc,
        epsilon=epsilon,
        nthreads=nthreads,
    )


def _unit_vectors(ra, dec):
    """Unit vectors and the local (e_theta, e_phi) basis at sky positions (degrees)."""
    theta, phi = np.radians(90 - np.asarray(dec)), np.radians(np.asarray(ra))
    st, ct, sp, cp = np.sin(theta), np.cos(theta), np.sin(phi), np.cos(phi)
    vec = np.stack([st * cp, st * sp, ct], -1)
    e_theta = np.stack([ct * cp, ct * sp, -st], -1)
    e_phi = np.stack([-sp, cp, np.zeros_like(sp)], -1)
    return vec, e_theta, e_phi


def rotate_positions(ra, dec, rotation):
    """Where a rotation carries sky positions, and how it turns their frames.

    ``rotation`` is a 3x3 rotation matrix ``R``. Returns ``(ra', dec', psi)``
    with ``(ra', dec')`` the position ``R p`` and ``psi`` the angle from
    ``e_theta(R p)`` to ``R e_theta(p)``, towards ``e_phi(R p)``. A spin-2 field
    read at ``R p`` and multiplied by ``exp(-2i psi)`` (``evaluate_rotated``) is,
    at ``p``, the field of the sky rotated by ``R^-1``: one sky gives as many
    independent footprints as fit on the sphere far enough apart.
    """
    vec, e_theta, _ = _unit_vectors(ra, dec)
    rotation = np.asarray(rotation, dtype=float)
    moved = vec @ rotation.T
    ra_r = np.degrees(np.arctan2(moved[:, 1], moved[:, 0])) % 360
    dec_r = np.degrees(np.arcsin(np.clip(moved[:, 2], -1, 1)))
    _, e_theta_r, e_phi_r = _unit_vectors(ra_r, dec_r)
    carried = e_theta @ rotation.T
    psi = np.arctan2(
        np.sum(carried * e_phi_r, axis=1), np.sum(carried * e_theta_r, axis=1)
    )
    return ra_r, dec_r, psi


def evaluate_rotated(alm, ra, dec, rotation, **kwargs):
    """``evaluate_alm`` of the sky rotated by ``rotation^-1``, at ``(ra, dec)``.

    Equal to rotating ``alm`` and evaluating at the given positions, without the
    cost of rotating an alm: the sky is read at the rotated positions and a
    spin-2 field is turned back into each position's own frame. Returns what
    ``evaluate_alm`` returns.
    """
    ra_r, dec_r, psi = rotate_positions(ra, dec, rotation)
    values = evaluate_alm(alm, ra_r, dec_r, **kwargs)
    if values.shape[0] == 1:
        return values
    turned = (values[0] + 1j * values[1]) * np.exp(-2j * psi)
    return np.stack([turned.real, turned.imag])


def draw_convergence_alms(
    config,
    spectra,
    *,
    grid: str | None = None,
    gl_oversample: float | None = None,
    shell_transform: str = "lognormal",
    ncorr: int = 3,
    dtype=np.float64,
    nthreads: int | None = None,
    device: str | None = None,
):
    """Stream correlated matter shells directly into ``(nbins, nalm)`` convergence alms.

    Every bin is projected from the same matter shells, so the bins carry their
    mutual correlations. Keeps ``ncorr + 1`` white-noise harmonic latents live
    at once and synthesizes on an oversampled Gauss-Legendre grid
    (``gl_oversample=1.5`` default) with exact single-pass harmonic analysis.
    """
    return stream_projected_alms(
        spectra["gaussian_cls"],
        spectra["transfer"],
        seed=config.seed,
        lmax=config.lmax,
        nside=config.nside,
        ncorr=ncorr,
        shell_transform=shell_transform,
        grid=config.grid if grid is None else grid,
        gl_oversample=(
            config.gl_oversample if gl_oversample is None else gl_oversample
        ),
        dtype=dtype,
        nthreads=nthreads,
        device=config.device if device is None else device,
    )


def generate_lensing_maps(
    config,
    output_dir,
    cache_dir,
    workers: int = 1,
    *,
    grid: str | None = None,
    gl_oversample: float | None = None,
    nthreads: int | None = None,
    device: str | None = None,
):
    """Save the projected convergence alm, its HEALPix maps, and its spectra.

    For one source n(z). Matter shells are lognormal, with three neighbouring
    cross-correlations. Source-plane convergence is accumulated in real space
    before the single harmonic analysis and linear shear transform.
    ``kappa_alm.npz`` (complex128 healpy-ordered ``alm`` of the convergence
    field up to ``lmax``, and ``nside``) is the sky that ``paint_catalogue``
    evaluates. The float32 ``kappa``, ``gamma1`` and ``gamma2`` maps are
    synthesised on the HEALPix grid from ``kappa_alm`` and ``shear_alm``. The
    ``realization_*`` spectra are the alm's own full-sky power (KK, EE, KE;
    gamma has no B mode), what a catalogue painted with ``shear='gamma'``
    carries; ``cl_kk``/``cl_ee`` are the shell-ensemble theory they scatter
    around, with no pixel window. A statistic measured on a footprint scatters
    around the realisation by that footprint's sample variance; the same
    statistic of the noise-free ``g*_true`` columns is the exact answer for one
    footprint. Reduced shear adds its own EE and BB.
    """
    import json
    import time
    from pathlib import Path

    import healpy as hp

    start = time.perf_counter()
    if config.lmax > 3 * config.nside - 1 or config.lmax < 2:
        raise ValueError("lmax must be between 2 and 3*nside-1")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    eff_threads = default_threads() if nthreads is None else int(nthreads)
    _, _, spectra, cache = prepare_lensing_spectra(config, cache_dir, workers=workers)
    (kappa_alm,) = draw_convergence_alms(
        config,
        spectra,
        grid=grid,
        gl_oversample=gl_oversample,
        nthreads=eff_threads,
        device=device,
    )
    elm = shear_alm(kappa_alm)
    kappa = hp.alm2map(kappa_alm, config.nside, lmax=config.lmax)
    gamma1, gamma2 = hp.alm2map_spin(
        [elm, np.zeros_like(elm)], config.nside, 2, config.lmax
    )
    np.savez(out / "kappa_alm.npz", alm=kappa_alm, nside=config.nside)
    for name, values in (("kappa", kappa), ("gamma1", gamma1), ("gamma2", gamma2)):
        np.save(out / f"{name}.npy", values.astype(np.float32))
    del kappa, gamma1, gamma2
    np.savez(
        out / "spectra.npz",
        ell=spectra["ell"],
        cl_kk=spectra["cl_kk"][0, 0],
        cl_ee=spectra["cl_ee"][0, 0],
        realization_kk=hp.alm2cl(kappa_alm),
        realization_ee=hp.alm2cl(elm),
        realization_ke=hp.alm2cl(kappa_alm, elm),
    )
    eff_grid = config.grid if grid is None else grid
    eff_over = config.gl_oversample if gl_oversample is None else gl_oversample
    metadata = dict(
        config=asdict(config),
        lmax=config.lmax,
        spectra_cache=str(cache),
        source_weights=spectra["weights"][0].tolist(),
        pol_factor=1,
        convention="RING HEALPix maps; gamma2 = pol_factor * HEALPix gamma2",
        sky="kappa_alm.npz; gamma E alm = shear_alm(kappa_alm)",
        theory=(
            f"narcissus {config.target} shell ensemble, ncorr=3, "
            f"grid={eff_grid} (gl_oversample={eff_over}), spherical spin factor, no pixel window"
        ),
        solver_residual=spectra["solver_residual"],
        seconds=time.perf_counter() - start,
    )
    (out / "maps.json").write_text(json.dumps(metadata, indent=2))
    return metadata


def draw_b_mode_alm(cl_bb, seed):
    """Seeded Gaussian B-mode alm with power spectrum ``cl_bb``.

    Painting evaluates the alm at each galaxy, so ``cl_bb`` is the injected
    spectrum with no pixel window.
    This uses a local Generator, not healpy's process-global RNG.
    """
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
    """Injected C_BB on ``ell = 0..lmax``, or ``None`` when nothing is injected.

    ``amplitude`` gives ``A exp[-(ell/2000)^2]``; ``path`` names a two-column
    ``ell C_BB`` text file, interpolated linearly and zero outside its range.
    """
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
    psf_size_residual=None,
    eta=0.0,
    additive=(0.0, 0.0),
    b_signal=None,
    shear="gamma",
    pol_factor=-1,
):
    """Paint one block of rows, with all returned components in catalogue convention.

    ``signal=(kappa, gamma1, gamma2)`` and ``b_signal=(b1, b2)`` are the
    HEALPix-convention fields at the rows' positions (``evaluate_alm``).
    The calibrated input |e| is preserved by the uniform spin-2 rotation, one
    ``rng.uniform`` draw per row in row order.
    ``shear='gamma'`` applies gamma directly for pure-E unit-test skies;
    ``shear='reduced'`` applies gamma/(1-kappa). The selected signal is stored
    as ``g1_true/g2_true`` in either case.
    ``e_noise`` is the intrinsic rotated epsilon, not e_mock minus g, because
    ellipticity composition is nonlinear. ``e_injected`` is added afterwards,
    supporting scalar or per-row ``alpha``, ``beta`` and ``eta`` PSF leakage.
    The catalogue is ``-(gamma1 + i pol_factor gamma2)``: cosmo_val's map
    ``(e1, pol_factor * e2)`` of it is minus the HEALPix shear, and for
    ``pol_factor=-1`` HEALPix ``(Q, U) = (-e1, e2)``, the data's convention.
    """
    kap, gamma1, gamma2 = (np.asarray(v, dtype=float) for v in signal)
    e1, e2 = np.asarray(e1), np.asarray(e2)
    size = len(kap)
    if any(np.shape(v) != (size,) for v in (gamma1, gamma2, e1, e2)):
        raise ValueError("Signal and ellipticity columns must have matching shapes")
    if not (np.all(np.isfinite(e1)) and np.all(np.isfinite(e2))):
        raise ValueError("Galaxy ellipticities must be finite")
    if shear not in ("gamma", "reduced"):
        raise ValueError("shear must be 'gamma' or 'reduced'")
    if pol_factor not in (1, -1):
        raise ValueError("pol_factor must be 1 or -1")
    if shear == "reduced" and np.any(np.abs(1 - kap) < 1e-8):
        raise ValueError("Reduced shear is singular at kappa=1")
    g = -(gamma1 + 1j * pol_factor * gamma2)
    if shear == "reduced":
        g /= 1 - kap
    noise = np.hypot(e1, e2) * np.exp(2j * rng.uniform(0, np.pi, size))
    mock = (g + noise) / (1 + np.conj(g) * noise)
    injection = np.full(size, complex(*additive), dtype=complex)
    for coeff, field, label in (
        (alpha, psf, "PSF ellipticity"),
        (beta, psf_residual, "PSF residual"),
        (eta, psf_size_residual, "PSF size residual"),
    ):
        c_arr = np.asarray(coeff, dtype=float)
        if np.any(c_arr != 0):
            if field is None:
                raise ValueError(f"PSF leakage needs two {label} columns")
            if c_arr.ndim > 0 and c_arr.shape != (size,):
                raise ValueError(f"Per-row {label} coefficient shape mismatch")
            injection += c_arr * (np.asarray(field[0]) + 1j * np.asarray(field[1]))
    if b_signal is not None:
        if any(np.shape(v) != (size,) for v in b_signal):
            raise ValueError("B-mode signal and row counts differ")
        injection -= b_signal[0] + 1j * pol_factor * np.asarray(b_signal[1])
    mock += injection
    return dict(
        e1=mock.real,
        e2=mock.imag,
        e1_noise=noise.real,
        e2_noise=noise.imag,
        g1_true=g.real,
        g2_true=g.imag,
        kappa_true=kap,
        e1_injected=injection.real,
        e2_injected=injection.imag,
    )


# Mock shapes are written under the shape columns and these calibrated aliases.
ALIASES = ("e1_leak_corrected", "e2_leak_corrected")
# Rows evaluated per synthesis_general call: amortises its ~one-SHT setup.
BLOCK_SIZE = 8_000_000


def _nonzero_leakage(coeff):
    if isinstance(coeff, dict):
        return any(float(v) != 0.0 for v in coeff.values())
    return float(coeff) != 0.0


def _resolve_bin_coeff(coeff, rows, bin_col):
    if not isinstance(coeff, dict):
        return float(coeff)
    bins = np.asarray(rows[bin_col])
    out = np.zeros(len(bins), dtype=float)
    for k, v in coeff.items():
        out[bins == int(k)] = float(v)
    return out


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
    psf_residual_cols=None,
    psf_size_residual_cols=None,
    bin_col="TOM_BIN_ID",
    alpha=0.0,
    beta=0.0,
    eta=0.0,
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
):
    """Stream a FITS/HDF5 catalogue into an HDF5 mock (root ``data`` table).

    Uses the same lazy ``Catalogue`` reader as ``read_catalogue`` with bounded
    row slices, including single-dataset 138M-row HDF5 catalogues.
    The sky is the convergence alm in ``maps_dir`` (``kappa_alm.npz``). Its
    convergence, shear E mode (``shear_alm``) and any injected B mode are
    evaluated at each galaxy position (``evaluate_alm``), so the sky's
    ``realization_*`` spectra and the B alm's power are what the catalogue
    carries (see ``generate_lensing_maps``).
    Rotation angles come from ``SeedSequence(seed, spawn_key=(1,))``, a stream
    independent of the sky's PRNG seed, one uniform per row in row
    order, so a seed gives the same noise whatever the chunk and block sizes.
    Rows are read in ``chunk_size`` slices of the needed columns and evaluated
    in blocks of ``block_size`` rows on ``nthreads`` threads (default
    ``default_threads()``): each evaluation pays a fixed setup of about one
    full-sky synthesis (~4 s at lmax 8192 on 28 threads) and almost nothing
    per row; memory grows by a few hundred bytes per block row on top of an
    lmax-dependent constant (~7 GB at lmax 8192).
    The mock carries an allowlist of input columns, in the reader's canonical
    grammar: position, weight, PSF ellipticities and any ``keep`` names. Every
    other column is dropped. A mock is measured under its own throwaway blind,
    so a measured shape passed through (``e*_uncal``, say) would reach
    cosmo_val outside the data blind; the allowlist is what prevents that, and
    it gives the mock a fixed schema. ``e1_col/e2_col`` and ``e*_leak_corrected`` hold the
    mock shapes, in the data's convention for ``pol_factor=-1``
    (:func:`paint_shear`). Output is atomic; the HDF5 attributes and a JSON sidecar
    record the injection and ``pol_factor``.
    """
    import json
    import time
    from pathlib import Path

    import h5py
    import healpy as hp

    from sp_validation.grammar import materialise
    from sp_validation.io import Catalogue

    start = time.perf_counter()
    output = Path(output_path)
    if output.exists() and not overwrite:
        raise FileExistsError(output)
    if Path(input_path).resolve() == output.resolve():
        raise ValueError("Cannot overwrite the input catalogue")
    if chunk_size <= 0 or block_size <= 0:
        raise ValueError("chunk_size and block_size must be positive")
    nthreads = default_threads() if nthreads is None else int(nthreads)
    output.parent.mkdir(parents=True, exist_ok=True)
    root = Path(maps_dir)
    kappa_alm = read_sky(root)
    sky = dict(
        kappa=kappa_alm[None],
        gamma=np.stack([shear_alm(kappa_alm), np.zeros_like(kappa_alm)]),
    )
    if b_cl is not None:
        if b_seed is None:
            raise ValueError("B-mode injection requires an explicit b_seed")
        b_alm = draw_b_mode_alm(b_cl, b_seed)
        sky["b"] = np.stack([np.zeros_like(b_alm), b_alm])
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
    use_alpha = _nonzero_leakage(alpha)
    use_beta = _nonzero_leakage(beta)
    use_eta = _nonzero_leakage(eta)
    use_bins = any(isinstance(c, dict) for c in (alpha, beta, eta))
    metadata = dict(
        input=str(input_path),
        maps=str(root),
        painting=f"non-uniform SHT (ducc0 synthesis_general), epsilon={epsilon}",
        rotation_seed=seed,
        alpha=alpha,
        beta=beta,
        eta=eta,
        additive=list(additive),
        b_seed=b_seed,
        b_cl=None if b_cl is None else np.asarray(b_cl).tolist(),
        b_realization_spectra=None if b_cl is None else str(b_spectra_path),
        columns=dict(
            ra=ra_col, dec=dec_col, e1=e1_col, e2=e2_col, w=w_col, psf=list(psf_cols)
        ),
        kept=list(keep),
        pol_factor=pol_factor,
        convention="cosmo_val map (e1, pol_factor * e2) = -HEALPix shear",
        shear=shear,
        shape_composition="(g+e_noise)/(1+conj(g)*e_noise)+e_injected",
    )
    with (
        Catalogue(input_path, column_map=column_map) as cat,
        h5py.File(temporary, "w") as dst,
    ):
        dtype = cat.dtype()
        required = [ra_col, dec_col, e1_col, e2_col, w_col]
        if use_alpha:
            required += list(psf_cols)
        if use_beta:
            if not psf_residual_cols:
                raise ValueError("Non-zero beta requires psf_residual_cols")
            required += list(psf_residual_cols)
        if use_eta:
            if not psf_size_residual_cols:
                raise ValueError("Non-zero eta requires psf_size_residual_cols")
            required += list(psf_size_residual_cols)
        if use_bins:
            required.append(bin_col)
        missing = set(required) - set(dtype.names)
        if missing:
            raise KeyError(f"Missing painting columns: {sorted(missing)}")
        if set(extra) & set(dtype.names):
            raise ValueError("Input already contains mock truth/noise columns")
        kept = [ra_col, dec_col, w_col, *keep]
        kept += [name for name in psf_cols if name in dtype.names]
        if use_bins and bin_col not in kept:
            kept.append(bin_col)
        kept = [name for name in dtype.names if name in set(kept)]
        if missing := set(keep) - set(dtype.names):
            raise KeyError(f"Missing kept columns: {sorted(missing)}")
        needed = [name for name in dtype.names if name in {*kept, *required}]
        shapes = [e1_col, e2_col, *ALIASES]
        output_dtype = np.dtype(
            [(name, dtype[name]) for name in kept]
            + [(name, dtype[e1_col]) for name in shapes]
            + [(name, "f4") for name in extra]
        )
        table = dst.create_dataset(
            "data",
            shape=(len(cat),),
            dtype=output_dtype,
            chunks=(min(chunk_size, max(1, len(cat))),),
        )
        offset = 0

        def paint_block(rows):
            nonlocal offset
            fields = {
                key: evaluate_alm(
                    alm, rows[ra_col], rows[dec_col], epsilon=epsilon, nthreads=nthreads
                )
                for key, alm in sky.items()
            }
            painted = paint_shear(
                rows[e1_col],
                rows[e2_col],
                (fields["kappa"][0], *fields["gamma"]),
                rng,
                psf=(rows[psf_cols[0]], rows[psf_cols[1]]) if use_alpha else None,
                alpha=_resolve_bin_coeff(alpha, rows, bin_col),
                psf_residual=(
                    (rows[psf_residual_cols[0]], rows[psf_residual_cols[1]])
                    if use_beta
                    else None
                ),
                beta=_resolve_bin_coeff(beta, rows, bin_col),
                psf_size_residual=(
                    (rows[psf_size_residual_cols[0]], rows[psf_size_residual_cols[1]])
                    if use_eta
                    else None
                ),
                eta=_resolve_bin_coeff(eta, rows, bin_col),
                additive=additive,
                b_signal=fields.get("b"),
                shear=shear,
                pol_factor=pol_factor,
            )
            del fields
            mock = np.empty(len(rows), dtype=output_dtype)
            for name in kept:
                mock[name] = rows[name]
            for name, component in zip(shapes, ("e1", "e2") * 2, strict=True):
                mock[name] = painted[component]
            for name in extra:
                mock[name] = painted[name]
            del painted
            table[offset : offset + len(rows)] = mock
            offset += len(rows)
            print(f"Painted {offset}/{len(cat)} rows", flush=True)

        pending, size = [], 0
        for part in cat.chunks.values():
            for lo in range(0, len(part), chunk_size):
                pending.append(materialise(part[lo : lo + chunk_size], needed))
                size += len(pending[-1])
                if size >= block_size:
                    paint_block(np.concatenate(pending))
                    pending, size = [], 0
        if size:
            paint_block(np.concatenate(pending))
        metadata.update(rows=offset, seconds=time.perf_counter() - start)
        dst.attrs["mock_metadata"] = json.dumps(metadata)
        dst.attrs["is_mock"] = True
        dst.attrs["pol_factor"] = pol_factor
    temporary.replace(output)
    output.with_suffix(output.suffix + ".json").write_text(
        json.dumps(metadata, indent=2)
    )
    return metadata
