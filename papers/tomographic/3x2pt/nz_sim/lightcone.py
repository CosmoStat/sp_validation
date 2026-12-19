"""Correlated GLASS dark-matter lightcone preparation and streaming shell generator."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Iterator

import healpy as hp
import numpy as np

from sp_validation.mocks.glass import (
    Cosmology_from_camb,
    GlassMockConfig,
    build_camb_params,
    generate_matter,
)
from sp_validation.mocks.glass_3x2pt import (
    gaussian_spectra,
    shell_spectra,
    spin_factor,
)

from .config import ZNODES, SimConfig


def build_glass_config(cfg: SimConfig, seed: int = 0) -> GlassMockConfig:
    """Build a GlassMockConfig matching SimConfig's cosmology, shells, and lmax."""
    import camb

    c = cfg.cosmology
    h = c["h"]
    neutrinos = camb.set_params(
        H0=100 * h, ombh2=c["ombh2"], omch2=c["omch2"], mnu=c["m_nu"]
    ).omeganu
    return GlassMockConfig(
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
        limber=True,
    )


def build_tophat_shells(znodes: tuple[float, ...] | np.ndarray = ZNODES):
    """Build non-overlapping top-hat GLASS shells spanning ``[znodes[s], znodes[s+1]]``.

    Top-hat shells map 1-to-1 onto DESI clustering-z slices so thin-slice
    autocorrelations ``w_rr`` and cross-correlations ``w_ur`` share the exact
    Limber variance ``1 / dz`` with zero inter-shell overlap suppression.
    """
    import glass

    return glass.tophat_windows(np.asarray(znodes, dtype=np.float64))


def prepare_lightcone_cache(
    cfg: SimConfig,
    out_path: str | Path,
    *,
    processes: int = 32,
) -> dict[str, np.ndarray]:
    """Compute and cache seed-independent CAMB shell spectra, lognormal Gaussian spectra,
    multi-plane lensing matrix, and NLA IA prefactors.

    Reused unchanged across all seeds and all systematic injections.
    """
    import camb
    import glass

    from sp_validation.cloe.theory import C1_RHO_CRIT

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        with np.load(out_path) as d:
            return {k: d[k] for k in d.files}

    t0 = time.time()
    gcfg = build_glass_config(cfg, seed=0)
    params = build_camb_params(gcfg)
    windows = build_tophat_shells(ZNODES)
    cosmo = Cosmology_from_camb(params)
    zeff = np.array([w.zeff for w in windows], dtype=np.float64)
    z_lo = np.array([w.za[0] for w in windows], dtype=np.float64)
    z_hi = np.array([w.za[-1] for w in windows], dtype=np.float64)

    # Exact total-matter rescaled CAMB shell spectra (glass_3x2pt convention)
    cls = shell_spectra(gcfg, params, windows, zeff)
    # Solve lognormal Gaussian spectra & clip negative eigenvalues per ell
    gls, realised = gaussian_spectra(cls, processes=processes)

    # Exact multi-plane lensing matrix W[s_src, s_lens]
    lensing_matrix = np.asarray(glass.multi_plane_matrix(windows, cosmo), dtype=np.float64)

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
        * float(cosmo.Omega_m0)
        / growth
        * ((1.0 + zeff) / (1.0 + pivot)) ** c["eta_IA"]
    )
    bg = camb.get_background(params)
    chi_mpch = bg.comoving_radial_distance(zeff) * c["h"]

    payload = dict(
        znodes=np.asarray(ZNODES, dtype=np.float64),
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
) -> Iterator[
    tuple[int, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
]:
    """Stream correlated shells ``(s, z_eff, delta_map, delta_alm, kappa_alm, shear_lens_alm, shear_ia_alm)``.

    Every shell is drawn from GLASS's correlated lognormal generator using seed ``seed``
    (independent of any downstream photometry/injection RNG so paired seeds share the
    exact same dark-matter lightcone). Multi-plane convergence and spin-2 shear E-mode
    alms are accumulated in harmonic space with zero pixel window; lensing and NLA IA
    spin-2 alms are yielded separately so clustered source catalogues can de-weight IA
    by local source density to realise linear NLA (``b_TA = 0``).
    """
    gcfg = build_glass_config(cfg, seed=seed)
    windows = build_tophat_shells(cache["znodes"])
    gls = list(cache["gls"])
    W = cache["lensing_matrix"]  # (N_shell, N_shell)
    nla = cache["nla"]
    zeff = cache["zeff"]
    lmax = int(cfg.lmax)
    s_fac = spin_factor(lmax)

    rng = np.random.default_rng(seed)
    matter = generate_matter(gcfg, windows, gls, ncorr=None, rng=rng)

    # Keep delta_alms in complex128 for exact multi-plane projection (71 shells * 3.4M * 16B ~ 3.8 GB at lmax=2600)
    delta_alms: list[np.ndarray] = []
    for s, delta_s in enumerate(matter):
        delta_alm = hp.map2alm(delta_s, lmax=lmax, iter=1)
        delta_alms.append(delta_alm)

        # Multi-plane convergence at shell s from all foreground shells s' <= s
        kappa_alm = np.zeros_like(delta_alm)
        for sp in range(s + 1):
            w_sp = W[s, sp]
            if w_sp != 0.0:
                kappa_alm += w_sp * delta_alms[sp]

        # Separate spin-2 lensing and NLA IA E-mode alms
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
