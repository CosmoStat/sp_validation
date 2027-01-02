"""Sky circles on a list, and the catalogue positions that fall inside them.

A circle list is a CSV with columns ``ra``, ``dec`` (ICRS degrees) and
``radius_arcmin``, and any others that say why each row is there;
``config/calibration/bright_stars_dr6.csv`` lists bright stars left out of DR6
``MASK_4_Stars``, the unmasked outer halo of NGC 2419 and nearby galaxies left
out of ``MASK_8_Manual``.

A mask config names a list under ``circles`` to cut on it
(:class:`sp_validation.masks.CircleColumns`).
"""

import csv
import functools
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
BRIGHT_STARS_DR6 = "config/calibration/bright_stars_dr6.csv"

_GRID_PER_DEG = 4  # 0.25 deg cells -> 720 x 1440 = ~1 MB mask
_GRID_N_DEC = 180 * _GRID_PER_DEG
_GRID_N_RA = 360 * _GRID_PER_DEG


@dataclass(frozen=True)
class SkyCircles:
    """Unit-sphere circle centers, chord radii, and KD-tree for exact queries."""

    xyz: np.ndarray
    chord: np.ndarray
    max_chord: float
    tree: cKDTree
    _grid_mask: np.ndarray | None = None
    _dec_lo: np.ndarray | None = None
    _dec_hi: np.ndarray | None = None

    def __len__(self):
        return len(self.chord)


def _unit_xyz(ra_deg, dec_deg):
    ra = np.radians(np.asarray(ra_deg, dtype=np.float64))
    dec = np.radians(np.asarray(dec_deg, dtype=np.float64))
    cos_dec = np.cos(dec)
    return np.column_stack([cos_dec * np.cos(ra), cos_dec * np.sin(ra), np.sin(dec)])


def _build_grid(ra_deg, dec_deg, rad_deg):
    """Build a 0.25 deg (dec, ra) occupancy superset mask for fast candidate prefiltering."""
    mask = np.zeros((_GRID_N_DEC, _GRID_N_RA), dtype=bool)
    pad = 1e-5
    dec_lo = np.maximum(-90.0, dec_deg - rad_deg - pad)
    dec_hi = np.minimum(90.0, dec_deg + rad_deg + pad)
    sin_r = np.sin(np.radians(rad_deg))
    cos_d = np.cos(np.radians(dec_deg))

    for k in range(len(ra_deg)):
        dlo = float(dec_lo[k])
        dhi = float(dec_hi[k])
        i0 = max(0, int(np.floor((dlo + 90.0) * _GRID_PER_DEG)))
        i1 = min(_GRID_N_DEC - 1, int(np.floor((dhi + 90.0) * _GRID_PER_DEG)))
        r_k = float(rad_deg[k])
        if abs(float(dec_deg[k])) + r_k >= 89.999 or r_k >= 89.999:
            mask[i0 : i1 + 1, :] = True
            continue
        ratio = float(sin_r[k] / cos_d[k])
        if ratio >= 1.0:
            mask[i0 : i1 + 1, :] = True
            continue
        dra = float(np.degrees(np.arcsin(ratio))) + pad
        if dra >= 180.0:
            mask[i0 : i1 + 1, :] = True
            continue
        ra_c = float(ra_deg[k])
        ra_lo = (ra_c - dra) % 360.0
        ra_hi = (ra_c + dra) % 360.0
        j0 = min(_GRID_N_RA - 1, int(np.floor(ra_lo * _GRID_PER_DEG)))
        j1 = min(_GRID_N_RA - 1, int(np.floor(ra_hi * _GRID_PER_DEG)))
        if ra_lo <= ra_hi:
            mask[i0 : i1 + 1, j0 : j1 + 1] = True
        else:
            mask[i0 : i1 + 1, j0:] = True
            mask[i0 : i1 + 1, : j1 + 1] = True
    return mask, dec_lo, dec_hi


@functools.lru_cache(maxsize=8)
def read(path):
    """The :class:`SkyCircles` of the list at ``path`` (relative to the
    repository root, or absolute), for :func:`inside`."""
    ra_list, dec_list, rad_list = [], [], []
    with open(ROOT / path, newline="") as handle:
        lines = (
            line
            for line in handle
            if line.strip() and not line.lstrip().startswith("#")
        )
        for row in csv.DictReader(lines):
            ra_list.append(float(row["ra"]))
            dec_list.append(float(row["dec"]))
            rad_list.append(float(row["radius_arcmin"]))
    if not ra_list:
        empty = np.empty((0, 3), dtype=np.float64)
        empty1 = np.empty(0, dtype=np.float64)
        return SkyCircles(empty, empty1, 0.0, cKDTree(empty))
    ra_arr = np.asarray(ra_list, dtype=np.float64)
    dec_arr = np.asarray(dec_list, dtype=np.float64)
    rad_deg = np.asarray(rad_list, dtype=np.float64) / 60.0
    xyz = _unit_xyz(ra_arr, dec_arr)
    chord = 2.0 * np.sin(np.radians(rad_deg) / 2.0)
    grid_mask, dec_lo, dec_hi = _build_grid(ra_arr, dec_arr, rad_deg)
    return SkyCircles(
        xyz, chord, float(np.max(chord)), cKDTree(xyz), grid_mask, dec_lo, dec_hi
    )


def inside(ra, dec, circles):
    """True for each ``(ra, dec)`` position (degrees) inside any circle of
    ``circles``."""
    ra = np.asarray(ra, dtype=np.float64)
    dec = np.asarray(dec, dtype=np.float64)
    hit = np.zeros(len(ra), dtype=bool)
    if not len(ra) or not len(circles):
        return hit
    if circles._grid_mask is not None:
        finite = np.isfinite(ra) & np.isfinite(dec)
        dec_safe = np.where(finite, dec, 0.0)
        ra_safe = np.where(finite, ra, 0.0)
        dec_i = np.clip(
            np.floor((dec_safe + 90.0) * _GRID_PER_DEG).astype(np.intp),
            0,
            _GRID_N_DEC - 1,
        )
        ra_i = np.clip(
            np.floor(np.mod(ra_safe, 360.0) * _GRID_PER_DEG).astype(np.intp),
            0,
            _GRID_N_RA - 1,
        )
        cand = np.flatnonzero(finite & circles._grid_mask[dec_i, ra_i])
        if not len(cand):
            return hit
        dec_c = dec[cand]
        dmin = float(dec_c.min())
        dmax = float(dec_c.max())
        c_act = np.flatnonzero((circles._dec_hi >= dmin) & (circles._dec_lo <= dmax))
        if not len(c_act):
            return hit
        xyz_c = _unit_xyz(ra[cand], dec_c)
        matched = cKDTree(xyz_c).query_ball_point(
            circles.xyz[c_act], r=circles.chord[c_act]
        )
        idx = [j for hits in matched for j in hits]
        if idx:
            hit[cand[np.unique(idx)]] = True
        return hit

    xyz = _unit_xyz(ra, dec)
    dist, _ = circles.tree.query(xyz, distance_upper_bound=circles.max_chord)
    near = np.flatnonzero(np.isfinite(dist))
    if not len(near):
        return hit
    matched = cKDTree(xyz[near]).query_ball_point(circles.xyz, r=circles.chord)
    idx = [j for hits in matched for j in hits]
    if idx:
        hit[near[np.unique(idx)]] = True
    return hit
