"""Sky circles on a list, and the catalogue positions that fall inside them.

A circle list is a CSV with columns ``ra``, ``dec`` (ICRS degrees) and
``radius_arcmin``, and any others that say why each row is there;
``config/calibration/bright_stars_dr6.csv`` lists bright stars left out of DR6
``MASK_4_Stars``, the unmasked outer halo of NGC 2419 and nearby galaxies left
out of ``MASK_8_Manual``.

A mask config names a list under ``circles`` to cut on it
(:class:`sp_validation.masks.CircleColumns`).
"""

import functools
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
BRIGHT_STARS_DR6 = "config/calibration/bright_stars_dr6.csv"


@dataclass(frozen=True)
class SkyCircles:
    """Unit-sphere circle centers, chord radii, and KD-tree for exact queries."""

    xyz: np.ndarray
    chord: np.ndarray
    max_chord: float
    tree: cKDTree

    def __len__(self):
        return len(self.chord)


def _unit_xyz(ra_deg, dec_deg):
    ra = np.radians(np.asarray(ra_deg, dtype=np.float64))
    dec = np.radians(np.asarray(dec_deg, dtype=np.float64))
    cos_dec = np.cos(dec)
    return np.column_stack([cos_dec * np.cos(ra), cos_dec * np.sin(ra), np.sin(dec)])


@functools.lru_cache(maxsize=8)
def read(path):
    """The :class:`SkyCircles` of the list at ``path`` (relative to the
    repository root, or absolute), for :func:`inside`."""
    table = pd.read_csv(
        ROOT / path, comment="#", usecols=["ra", "dec", "radius_arcmin"]
    )
    if not len(table):
        empty = np.empty((0, 3), dtype=np.float64)
        return SkyCircles(empty, np.empty(0, dtype=np.float64), 0.0, cKDTree(empty))
    xyz = _unit_xyz(table["ra"], table["dec"])
    rad = np.radians(np.asarray(table["radius_arcmin"], dtype=np.float64) / 60.0)
    chord = 2.0 * np.sin(rad / 2.0)
    return SkyCircles(xyz, chord, float(np.max(chord)), cKDTree(xyz))


def inside(ra, dec, circles):
    """True for each ``(ra, dec)`` position (degrees) inside any circle of
    ``circles``."""
    ra = np.asarray(ra, dtype=np.float64)
    dec = np.asarray(dec, dtype=np.float64)
    hit = np.zeros(len(ra), dtype=bool)
    if not len(ra) or not len(circles):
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
