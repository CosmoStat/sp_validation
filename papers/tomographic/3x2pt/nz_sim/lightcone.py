"""Correlated narcissus dark-matter lightcone preparation and streaming shell generator."""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path

import ducc0
import healpy as hp
import numpy as np

from sp_validation.mocks.lightcone import (
    MockConfig,
    born_matrix,
    build_camb_params,
    default_threads,
    stream_matter_shells,
)
from sp_validation.mocks.lightcone import (
    build_tophat_shells as _build_tophat_shells,
)
from sp_validation.mocks.threextwopt import (
    gaussian_spectra,
    shell_spectra,
    spin_factor,
)

from .config import ZNODES, SimConfig

# Speed of light in km/s for dimensionless comoving distance D_M / D_H.
_C_KMS = 299792.458

# Cache format version for prepare_lightcone_cache (guards against older layouts).
LIGHTCONE_CACHE_SCHEMA = 2


def build_lightcone_config(cfg: SimConfig, seed: int = 0) -> MockConfig:
    """Build a MockConfig matching SimConfig's cosmology, shells, and lmax."""
    import camb

    c = cfg.cosmology
    h = c["h"]
    neutrinos = camb.set_params(
        H0=100 * h, ombh2=c["ombh2"], omch2=c["omch2"], mnu=c["m_nu"]
    ).omeganu
    return MockConfig(
        nside=cfg.nside_sim,
        harmonic_lmax=cfg.lmax,
        seed=seed,
        znodes=tuple(ZNODES),
        h=h,
        Om=(c["omch2"] + c["ombh2"]) / h**2 + neutrinos,
        Ob=c["ombh2"] / h**2,
        ns=c["n_s"],
        As=1e-10 * np.exp(c["logA"]),
        mnu=c["m_nu"],
        log_T_AGN=c["HMCode_logT_AGN"],
        kmax=50.0,
        target="delta_tot",
        grid="gl",
        gl_oversample=1.5,
        limber=True,
    )


def build_tophat_shells(znodes: tuple[float, ...] | np.ndarray = ZNODES):
    """Build non-overlapping top-hat shells spanning ``[znodes[s], znodes[s+1]]``.

    Top-hat shells map 1-to-1 onto DESI clustering-z slices so thin-slice
    autocorrelations ``w_rr`` and cross-correlations ``w_ur`` share the exact
    Limber variance ``1 / dz`` with zero inter-shell overlap suppression.
    """
    return _build_tophat_shells(znodes)


def prepare_lightcone_cache(
    cfg: SimConfig,
    out_path: str | Path,
    *,
    processes: int = 32,
) -> dict[str, np.ndarray]:
    """Compute and cache seed-independent CAMB total-matter shell spectra,
    narcissus lognormal Gaussian spectra, Born lensing matrix, and NLA IA prefactors.

    Reused unchanged across all seeds and all systematic injections.
    """
    import camb

    from sp_validation.cloe.theory import C1_RHO_CRIT

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        with np.load(out_path) as d:
            if "schema" in d.files and int(d["schema"]) == LIGHTCONE_CACHE_SCHEMA:
                return {k: d[k] for k in d.files}

    t0 = time.time()
    mcfg = build_lightcone_config(cfg, seed=0)
    params = build_camb_params(mcfg)
    znodes = np.asarray(ZNODES, dtype=np.float64)
    windows = build_tophat_shells(znodes)
    zeff = np.array([float(w.zeff) for w in windows], dtype=np.float64)
    z_lo = np.array([float(w.za[0]) for w in windows], dtype=np.float64)
    z_hi = np.array([float(w.za[-1]) for w in windows], dtype=np.float64)

    # Exact total-matter delta_tot CAMB shell spectra via narcissus
    cls = shell_spectra(mcfg, params, windows, zeff)
    # Solve lognormal Gaussian spectra & clip negative eigenvalues per ell
    gls, realised = gaussian_spectra(cls, processes=processes)

    # Exact Born lensing matrix W[s_src, s_lens] via narcissus 16-node quadrature
    # integrated over the exact top-hat comoving shell edges (handling the dz step at z=1).
    bg = camb.get_background(params)
    d_h = _C_KMS / float(params.H0)
    chi_edges = np.asarray(bg.comoving_radial_distance(znodes), dtype=np.float64) / d_h
    lensing_matrix = born_matrix(params, windows, quadrature=True, chi_edges=chi_edges)

    # Exact NLA intrinsic alignment factor per shell
    lin = camb.get_matter_power_interpolator(
        params, nonlinear=False, hubble_units=False, k_hunit=False, zmax=3.0, kmax=10.0
    )
    p0 = float(lin.P([0.0], [1e-4]).ravel()[0])
    growth = np.sqrt(lin.P(zeff, [1e-4]).ravel() / p0)
    c = cfg.cosmology
    pivot = 0.62
    nla = (
        -c["A_IA"]
        * C1_RHO_CRIT
        * float(params.omegam)
        / growth
        * ((1.0 + zeff) / (1.0 + pivot)) ** c["eta_IA"]
    )
    chi_mpch = bg.comoving_radial_distance(zeff) * c["h"]

    payload = dict(
        schema=np.array(LIGHTCONE_CACHE_SCHEMA, dtype=np.int32),
        znodes=znodes,
        zeff=zeff,
        z_lo=z_lo,
        z_hi=z_hi,
        chi_mpch=chi_mpch,
        cls=cls.astype(np.float64),
        gls=gls.astype(np.float64),
        realised=realised.astype(np.float64),
        lensing_matrix=lensing_matrix,
        nla=nla.astype(np.float64),
        lmax=np.array(cfg.lmax, dtype=np.int32),
        wall=np.array(time.time() - t0, dtype=np.float64),
    )
    tmp = out_path.with_suffix(".tmp.npz")
    np.savez(tmp, **payload)
    tmp.replace(out_path)
    return payload


def stein_raw_bias(delta_map: np.ndarray, b_target: float) -> float:
    """Invert Stein's lemma on a lognormal shell map so clipped 1 + b_raw * delta
    realizes target linear-scale bias b_target with correlation r_gm ~ 1.000.

    For b_target <= 1.0, 1 + b * delta > 0 everywhere (no clipping), so b_raw == b_target.
    """
    if b_target <= 1.0:
        return float(b_target)
    # Subsample map evenly for <2 ms evaluation
    step = max(1, len(delta_map) // 250_000)
    d = delta_map[::step].astype(np.float64)

    def b_lin(br: float) -> float:
        x = 1.0 + br * d
        pos = x > 0.0
        den = float(np.mean(np.where(pos, x, 0.0)))
        if den <= 0.0:
            return br
        # Mild 0.85 damping accounts for the small O(1%) quadratic term at ell ~ 100-250
        raw_lin = br * float(np.mean((1.0 + d) * pos)) / den
        return br + 0.85 * (raw_lin - br)

    lo, hi = float(b_target), float(b_target) * 2.5
    while b_lin(hi) < b_target and hi < 12.0:
        hi *= 1.5
    if b_lin(hi) < b_target:
        return hi
    for _ in range(20):
        mid = 0.5 * (lo + hi)
        if b_lin(mid) < b_target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def iter_lightcone_shells(
    cfg: SimConfig,
    cache: dict[str, np.ndarray],
    seed: int,
    *,
    grid: str = "gl",
    gl_oversample: float = 1.5,
    nthreads: int | None = None,
    device: str = "auto",
) -> Iterator[
    tuple[int, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
]:
    """Stream correlated shells ``(s, z_eff, delta_map, delta_alm, kappa_alm, shear_lens_alm, shear_ia_alm)``.

    Every shell is drawn from narcissus's correlated lognormal generator using
    seed ``seed`` on an oversampled Gauss-Legendre grid (``gl_oversample=1.5``
    default), analyzed in a single exact pass to ``delta_alm`` (zero pixel
    window), and synthesized to HEALPix ``delta_map`` at ``cfg.nside_sim`` for
    thinning envelopes. Multi-plane convergence and spin-2 shear E-mode alms
    are accumulated in harmonic space; lensing and NLA IA spin-2 alms are
    yielded separately so clustered source catalogues can de-weight IA by local
    source density to realise linear NLA (``b_TA = 0``).
    """
    gls = np.asarray(cache["gls"], dtype=np.float64)
    W = cache["lensing_matrix"]  # (N_shell, N_shell)
    nla = cache["nla"]
    zeff = cache["zeff"]
    lmax = int(cfg.lmax)
    nside = int(cfg.nside_sim)
    s_fac = spin_factor(lmax)
    eff_threads = default_threads() if nthreads is None else max(1, int(nthreads))
    grid_key = str(grid).lower()
    sht_info = (
        ducc0.healpix.Healpix_Base(nside, "RING").sht_info()
        if grid_key == "gl"
        else None
    )

    matter = stream_matter_shells(
        gls,
        seed=seed,
        lmax=lmax,
        nside=nside,
        ncorr=None,
        grid=grid_key,
        gl_oversample=gl_oversample,
        nthreads=eff_threads,
        device=device,
    )

    delta_alms: list[np.ndarray] = []
    for s, delta_raw in enumerate(matter):
        if grid_key == "gl":
            delta_alm = ducc0.sht.analysis_2d(
                map=delta_raw[None, :, :],
                spin=0,
                lmax=lmax,
                mmax=lmax,
                geometry="GL",
                nthreads=eff_threads,
            )[0]
            delta_s = ducc0.sht.synthesis(
                alm=delta_alm[None, :],
                spin=0,
                lmax=lmax,
                nthreads=eff_threads,
                **sht_info,
            )[0]
        else:
            delta_s = delta_raw
            delta_alm = hp.map2alm(delta_s, lmax=lmax, iter=1)
        delta_alms.append(delta_alm)

        # Multi-plane convergence at shell s from foreground shells s' <= s
        kappa_alm = np.zeros_like(delta_alm)
        for sp in range(s + 1):
            w_sp = W[s, sp]
            if w_sp != 0.0:
                kappa_alm += w_sp * delta_alms[sp]

        shear_lens_alm = hp.almxfl(kappa_alm, s_fac)
        shear_ia_alm = hp.almxfl(nla[s] * delta_alm, s_fac)
        yield (
            s,
            float(zeff[s]),
            delta_s,
            delta_alm,
            kappa_alm,
            shear_lens_alm,
            shear_ia_alm,
        )
