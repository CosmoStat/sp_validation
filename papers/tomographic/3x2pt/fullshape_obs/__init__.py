"""Observational 3D full-shape galaxy clustering pipeline for LSx v0.92 and high-z frostz samples.

All cosmological inference is strictly blinded; this package produces validated 3D data
vectors (P_l(k), xi_l(s), w_p(r_p)), exact survey window multipoles Q_l(s) and
narcissus.fullshape window matrices, systematics weights & null tests, and radial
photo-z smearing diagnostics.
"""

from __future__ import annotations

__all__ = [
    "FIDUCIAL_COSMO",
    "DEFAULT_SLICES",
    "REGION_NAMES",
    "SYSTEMATIC_TEMPLATES",
]

# Fiducial flat LCDM used solely for redshift -> comoving distance conversion (Mpc/h).
FIDUCIAL_COSMO: dict[str, float] = {
    "Omega_m": 0.31,
    "Omega_b": 0.049,
    "h": 0.676,
    "n_s": 0.965,
    "sigma8": 0.81,
}

# Default LSx v0.92 redshift slices:
# - z0_lowz targets the 0.05-0.15 regime (known low-z DESI plume/shelf & SPHEREx depth trends)
# - z1_mid and z2_high are the primary science slices matching lsx3d lo/hi.
DEFAULT_SLICES: dict[str, tuple[float, float]] = {
    "z0_lowz": (0.05, 0.15),
    "z1_mid": (0.15, 0.35),
    "z2_high": (0.35, 0.55),
}

REGION_NAMES: dict[int, str] = {
    0: "DR9N",
    1: "DR10S",
    2: "DR11S",
}

# Mapping from region id -> prefix in LSx_v0.92_maps_n256.fits
REGION_MAP_PREFIX: dict[int, str] = {
    0: "legacy_dr9n",
    1: "legacy_dr10s",
    2: "dr11d",
}

# Systematics templates present in all three regions
SYSTEMATIC_TEMPLATES: tuple[str, ...] = (
    "galdepth_g",
    "galdepth_r",
    "galdepth_z",
    "psfsize_r",
    "ebv",
    "stardens",
    "spx_nobs",
    "spx_zodi",
)
