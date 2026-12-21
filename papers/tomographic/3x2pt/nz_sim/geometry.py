"""Self-contained UNIONS x LSx-like survey footprint, imaging regions, and survey-property maps."""

from __future__ import annotations

from dataclasses import dataclass

import healpy as hp
import numpy as np

from .config import InjectionSpec, SimConfig


@dataclass
class SurveyGeometry:
    """Footprint mask, imaging regions, and spatially varying survey properties."""

    nside_mask: int
    nside_prop: int
    footprint: np.ndarray  # float32 (12 * nside_mask^2), binary 0/1 coverage
    regions_prop: np.ndarray  # int8 (12 * nside_prop^2): 0=DR9N, 1=DR10S, -1=outside
    area_deg2: float
    area_sr: float
    # Spatially varying 5-sigma depths (5, npix_prop) for [u, g, r, i, z]
    depth_5sig: np.ndarray
    # Spatially varying seeing FWHM in arcsec (npix_prop,)
    seeing_fwhm: np.ndarray
    # Spatially varying photometric zero-point shifts (5, npix_prop) in mag
    zp_offset: np.ndarray
    # Smooth normalized spatial gradient field g(n) in [-1, 1] (npix_prop,)
    gradient_field: np.ndarray

    def eval_props(
        self, ra: np.ndarray, dec: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (depth_5sig [N,5], seeing [N], zp_offset [N,5], region [N]) at sky positions."""
        pix = hp.ang2pix(self.nside_prop, ra, dec, lonlat=True)
        return (
            self.depth_5sig[:, pix].T,
            self.seeing_fwhm[pix],
            self.zp_offset[:, pix].T,
            self.regions_prop[pix],
        )


def _smooth_grf(nside: int, ell_corr: float, seed: int) -> np.ndarray:
    """Unit-variance smooth Gaussian random field on the sphere with correlation scale ell_corr."""
    lmax = min(3 * nside - 1, int(5 * ell_corr))
    ell = np.arange(lmax + 1, dtype=float)
    cl = np.exp(-((ell / ell_corr) ** 2))
    cl[:2] = 0.0
    rng = np.random.default_rng(seed)
    ell_m, emm = hp.Alm.getlm(lmax)
    alm = (rng.standard_normal(len(ell_m)) + 1j * rng.standard_normal(len(ell_m))) * np.sqrt(
        cl[ell_m] / 2.0
    )
    alm[emm == 0] = alm[emm == 0].real * np.sqrt(2.0)
    m = hp.alm2map(alm, nside, lmax=lmax)
    std = np.std(m)
    return (m / std if std > 0 else m).astype(np.float32)


def build_geometry(
    cfg: SimConfig,
    inj: InjectionSpec,
    *,
    prop_seed: int = 202601,
) -> SurveyGeometry:
    """Construct a deterministic ~4,100 deg^2 Northern UNIONS x LSx-like footprint and maps.

    - Binary footprint: Dec in [dec_min, dec_max] and Galactic |b| > gal_b_min,
      giving ~4,100 deg^2 matching the UNIONS v2 x LSx v0.92 overlap.
    - Imaging regions: DR9N (region 0, Dec > dr10s_dec_split, ~88% of area) and
      DR10S (region 1, Dec <= dr10s_dec_split, ~12% of area).
    - Survey properties: realistic u,g,r,i,z 5-sigma depths, seeing FWHM, and optional
      North-South + large-scale colour zero-point gradients (Injection 2).
    """
    nside = cfg.nside_mask
    npix = hp.nside2npix(nside)
    theta, phi = hp.pix2ang(nside, np.arange(npix))
    dec = 90.0 - np.degrees(theta)
    ra = np.degrees(phi)
    theta_g, _ = hp.Rotator(coord=["C", "G"])(theta, phi)
    gal_b = 90.0 - np.degrees(theta_g)

    inside = (
        (dec >= cfg.dec_min)
        & (dec <= cfg.dec_max)
        & (np.abs(gal_b) >= cfg.gal_b_min)
        & ((ra <= 265.0) | (ra >= 340.0))
    )
    footprint = inside.astype(np.float32)
    pix_area_deg2 = hp.nside2pixarea(nside, degrees=True)
    area_deg2 = float(np.sum(footprint) * pix_area_deg2)
    area_sr = float(np.sum(footprint) * hp.nside2pixarea(nside))

    # Property maps at nside_prop
    npix_p = hp.nside2npix(cfg.nside_prop)
    th_p, ph_p = hp.pix2ang(cfg.nside_prop, np.arange(npix_p))
    dec_p = 90.0 - np.degrees(th_p)
    ra_p = np.degrees(ph_p)
    th_gp, _ = hp.Rotator(coord=["C", "G"])(th_p, ph_p)
    gal_bp = 90.0 - np.degrees(th_gp)
    in_p = (
        (dec_p >= cfg.dec_min)
        & (dec_p <= cfg.dec_max)
        & (np.abs(gal_bp) >= cfg.gal_b_min)
        & ((ra_p <= 265.0) | (ra_p >= 340.0))
    )
    regions_prop = np.full(npix_p, -1, dtype=np.int8)
    regions_prop[in_p & (dec_p > cfg.dr10s_dec_split)] = 0  # DR9N
    regions_prop[in_p & (dec_p <= cfg.dr10s_dec_split)] = 1  # DR10S

    # Nominal UNIONS 5-sigma depths for [u, g, r, i, z]
    nom_depth = np.array([23.8, 24.7, 24.4, 24.0, 23.4], dtype=np.float32)
    # Correlated spatial depth field + galactic latitude dust/airmass gradient
    base_field = _smooth_grf(cfg.nside_prop, ell_corr=25.0, seed=prop_seed)
    # Normalized galactic-latitude / declination gradient in roughly [-1, 1] inside footprint
    b_norm = (np.abs(gal_bp) - np.mean(np.abs(gal_bp[in_p]))) / max(
        np.std(np.abs(gal_bp[in_p])), 1e-3
    )
    grad_field = np.clip(0.6 * b_norm + 0.5 * base_field, -2.5, 2.5).astype(np.float32)

    depth_5sig = np.empty((5, npix_p), dtype=np.float32)
    for b_idx in range(5):
        band_grf = _smooth_grf(cfg.nside_prop, ell_corr=35.0, seed=prop_seed + 10 + b_idx)
        comb = 0.65 * base_field + 0.35 * band_grf
        depth_5sig[b_idx] = nom_depth[b_idx] + inj.depth_variation_sigma * comb
        if inj.zp_gradient_enabled:
            # DR10S slightly shallower in u/g, deeper in i/z like real DECam vs MegaCam/HSC
            depth_5sig[b_idx, regions_prop == 1] += (-0.25 if b_idx < 2 else 0.15)

    seeing_grf = _smooth_grf(cfg.nside_prop, ell_corr=30.0, seed=prop_seed + 99)
    seeing_fwhm = np.clip(0.66 + 0.10 * seeing_grf, 0.45, 1.05).astype(np.float32)

    zp_offset = np.zeros((5, npix_p), dtype=np.float32)
    if inj.zp_gradient_enabled:
        for b_idx in range(5):
            zp_offset[b_idx] = inj.zp_grad_amp[b_idx] * grad_field
            zp_offset[b_idx, regions_prop == 1] += inj.zp_ns_step[b_idx]

    return SurveyGeometry(
        nside_mask=nside,
        nside_prop=cfg.nside_prop,
        footprint=footprint,
        regions_prop=regions_prop,
        area_deg2=area_deg2,
        area_sr=area_sr,
        depth_5sig=depth_5sig,
        seeing_fwhm=seeing_fwhm,
        zp_offset=zp_offset,
        gradient_field=grad_field,
    )


def write_survey_footprint_and_randoms(
    geom: SurveyGeometry,
    footprint_path,
    randoms_path,
    *,
    per_pix_cov: int = 2,
    seed: int = 777,
) -> dict[str, float]:
    """Write HEALPix footprint FITS and stratified LSx-style randoms NPZ compatible with Survey.load.

    Stratifying ``per_pix_cov`` randoms inside every occupied footprint pixel at nside_cov
    guarantees zero Poisson holes in Survey.lens_footprint() and exact region mapping.
    """
    hp.write_map(
        str(footprint_path), geom.footprint.astype(np.float32), overwrite=True
    )
    rng = np.random.default_rng(seed)
    inside = np.flatnonzero(geom.footprint > 0)
    # Stratified draws inside every footprint pixel at nside_mask
    parent = np.repeat(hp.ring2nest(geom.nside_mask, inside), per_pix_cov)
    n_randoms = len(parent)
    depth = 4
    sub = parent.astype(np.int64) * (4**depth) + rng.integers(0, 4**depth, n_randoms)
    ra, dec = hp.pix2ang(geom.nside_mask * (2**depth), sub, nest=True, lonlat=True)
    pix_p = hp.ang2pix(geom.nside_prop, ra, dec, lonlat=True)
    region = np.maximum(geom.regions_prop[pix_p], 0).astype(np.int8)
    density = float(n_randoms / geom.area_deg2)
    np.savez(
        str(randoms_path),
        ra=ra.astype(np.float64),
        dec=dec.astype(np.float64),
        region=region,
        density=np.array(density, dtype=np.float64),
    )
    return {
        "area_deg2": geom.area_deg2,
        "dr9n_frac": float(np.mean(region == 0)),
        "dr10s_frac": float(np.mean(region == 1)),
    }
