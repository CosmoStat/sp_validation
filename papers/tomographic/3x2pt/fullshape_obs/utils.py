"""Shared cosmology, geometry, and I/O utilities for fullshape_obs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.integrate import cumulative_trapezoid

from fullshape_obs import FIDUCIAL_COSMO

C_LIGHT_KM_S = 299792.458


class FlatLCDMBackground:
    """Fast flat-LCDM comoving distance chi(z) in Mpc/h and H(z) in h km/s/Mpc."""

    def __init__(self, omega_m: float = FIDUCIAL_COSMO["Omega_m"], z_max: float = 3.0, n_grid: int = 30001):
        self.omega_m = float(omega_m)
        self.z_grid = np.linspace(0.0, z_max, n_grid)
        ez = np.sqrt(self.omega_m * (1.0 + self.z_grid) ** 3 + (1.0 - self.omega_m))
        # d(chi)/dz = (c / H0) / E(z) in Mpc/h, with c / (100 km/s/Mpc) = 2997.92458 Mpc/h
        dchi_dz = (C_LIGHT_KM_S / 100.0) / ez
        self.chi_grid = np.concatenate([[0.0], cumulative_trapezoid(dchi_dz, self.z_grid)])
        self.ez_grid = ez

    def chi(self, z: np.ndarray) -> np.ndarray:
        """Comoving distance in Mpc/h."""
        return np.interp(np.asarray(z, dtype=np.float64), self.z_grid, self.chi_grid)

    def ez(self, z: np.ndarray) -> np.ndarray:
        """Dimensionless Hubble parameter E(z) = H(z) / H0."""
        return np.interp(np.asarray(z, dtype=np.float64), self.z_grid, self.ez_grid)

    def dchi_dz(self, z: np.ndarray) -> np.ndarray:
        """d(chi)/dz in Mpc/h."""
        return (C_LIGHT_KM_S / 100.0) / self.ez(z)

    def growth_rate_approx(self, z: np.ndarray) -> np.ndarray:
        """Approximate linear growth rate f(z) ~ Omega_m(z)^0.55 (for fiducial diagnostics only)."""
        z_arr = np.asarray(z, dtype=np.float64)
        om_z = self.omega_m * (1.0 + z_arr) ** 3 / (self.ez(z_arr) ** 2)
        return om_z ** 0.55


def radec_z_to_cartesian(
    ra_deg: np.ndarray, dec_deg: np.ndarray, z: np.ndarray, bg: FlatLCDMBackground
) -> np.ndarray:
    """Convert (ra, dec [deg], z) to Cartesian comoving coordinates (N, 3) in Mpc/h."""
    ra = np.radians(ra_deg)
    dec = np.radians(dec_deg)
    chi = bg.chi(z)
    cos_dec = np.cos(dec)
    return np.column_stack([chi * cos_dec * np.cos(ra), chi * cos_dec * np.sin(ra), chi * np.sin(dec)])


def compute_region_areas_sr(
    ran_region: np.ndarray,
    ran_pix256: np.ndarray | None = None,
    maps_fits: Path | None = None,
) -> dict[int, float]:
    """Compute effective footprint area in steradians per region.

    If `maps_fits` is provided, integrates `fracA * amask * pixel_area` from the exact
    NSIDE-256 footprint maps. Otherwise estimates area from unique NSIDE-256 pixels
    occupied by randoms.
    """
    from fullshape_obs import REGION_MAP_PREFIX

    areas: dict[int, float] = {}
    nside = 256
    pix_area_sr = 4.0 * np.pi / (12 * nside * nside)

    if maps_fits is not None and Path(maps_fits).exists():
        from astropy.io import fits

        with fits.open(maps_fits) as hdul:
            data = hdul[1].data
            for reg, prefix in REGION_MAP_PREFIX.items():
                frac_col = f"{prefix}_fracA"
                mask_col = f"{prefix}_amask"
                if frac_col in data.names and mask_col in data.names:
                    frac = np.asarray(data[frac_col], dtype=np.float64).ravel()
                    amask = np.asarray(data[mask_col], dtype=np.float64).ravel()
                    ok = np.isfinite(frac) & np.isfinite(amask) & (amask > 0)
                    areas[reg] = float(np.sum(frac[ok]) * pix_area_sr)
        if areas:
            return areas

    if ran_pix256 is not None:
        for reg in np.unique(ran_region):
            n_pix = np.unique(ran_pix256[ran_region == reg]).size
            areas[int(reg)] = float(n_pix * pix_area_sr)
    return areas


def compute_nbar_and_fkp(
    z_gal: np.ndarray,
    w_gal: np.ndarray,
    reg_gal: np.ndarray,
    z_lo: float,
    z_hi: float,
    area_sr: dict[int, float],
    bg: FlatLCDMBackground,
    p_fkp: float = 1e4,
    dz: float = 0.005,
) -> tuple[np.ndarray, dict[int, tuple[np.ndarray, np.ndarray]]]:
    """Compute per-region radial number density nbar(z) [(h/Mpc)^3] and FKP weights.

    Returns (nbar_gal, nbar_tables) where nbar_tables[reg] = (z_mid, nbar_reg).
    """
    edges = np.linspace(z_lo, z_hi, max(4, int(round((z_hi - z_lo) / dz)) + 1))
    z_mid = 0.5 * (edges[:-1] + edges[1:])
    chi_edges = bg.chi(edges)
    dvol_per_sr = (chi_edges[1:] ** 3 - chi_edges[:-1] ** 3) / 3.0

    nbar_gal = np.zeros(z_gal.size, dtype=np.float64)
    tables: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for reg in np.unique(reg_gal):
        reg_i = int(reg)
        m = reg_gal == reg_i
        if not np.any(m):
            continue
        hist, _ = np.histogram(z_gal[m], bins=edges, weights=w_gal[m])
        vol = area_sr[reg_i] * dvol_per_sr
        nbar = np.maximum(hist / vol, 1e-12)
        tables[reg_i] = (z_mid, nbar)
        nbar_gal[m] = np.interp(z_gal[m], z_mid, nbar)
    return nbar_gal, tables


def assign_random_redshifts(
    z_gal: np.ndarray,
    w_gal: np.ndarray,
    reg_gal: np.ndarray,
    reg_ran: np.ndarray,
    nbar_tables: dict[int, tuple[np.ndarray, np.ndarray]],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw random redshifts per region from the weighted galaxy z distribution.

    Returns (z_ran, nbar_ran).
    """
    z_ran = np.empty(reg_ran.size, dtype=np.float64)
    nbar_ran = np.empty(reg_ran.size, dtype=np.float64)
    for reg, (z_mid, nbar_tab) in nbar_tables.items():
        mr = reg_ran == reg
        mg = reg_gal == reg
        if not np.any(mr):
            continue
        wg = np.asarray(w_gal[mg], dtype=np.float64)
        zg = np.asarray(z_gal[mg], dtype=np.float64)
        cdf = np.cumsum(wg)
        u = rng.random(int(np.sum(mr))) * cdf[-1]
        idx = np.searchsorted(cdf, u)
        idx = np.clip(idx, 0, zg.size - 1)
        zr = zg[idx]
        z_ran[mr] = zr
        nbar_ran[mr] = np.interp(zr, z_mid, nbar_tab)
    return z_ran, nbar_ran


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON cleanly with parent directory creation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2, sort_keys=False)
