"""Sky polygons on a list, and the catalogue positions that fall inside them.

A polygon list is a CSV with four corner columns ``ra0,dec0,ra1,dec1,ra2,dec2,ra3,dec3``
(ICRS degrees, ordered around the quad perimeter) and any others that say why
each row is there; ``config/calibration/misplaced_subaru_chips.csv`` lists
Subaru *g* and *z* chips whose astrometric solution lies more than 0.2″ from
the camera model within 48′ of the field center.

A mask config names a list under ``polygons`` to cut on it
(:class:`sp_validation.masks.PolygonColumns`).
"""

import functools
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
MISPLACED_SUBARU_CHIPS = "config/calibration/misplaced_subaru_chips.csv"
CORNER_COLS = ["ra0", "dec0", "ra1", "dec1", "ra2", "dec2", "ra3", "dec3"]


@dataclass(frozen=True)
class SkyPolygons:
    """Unit-sphere bounding spheres, KD-tree, and local tangent-plane quads."""

    xyz: np.ndarray
    chord: np.ndarray
    max_chord: float
    tree: cKDTree
    ra0: np.ndarray
    dec0: np.ndarray
    cos_dec0: np.ndarray
    vx: np.ndarray
    vy: np.ndarray

    def __len__(self):
        return len(self.chord)


def _unit_xyz(ra_deg, dec_deg):
    ra = np.radians(np.asarray(ra_deg, dtype=np.float64))
    dec = np.radians(np.asarray(dec_deg, dtype=np.float64))
    cos_dec = np.cos(dec)
    return np.column_stack([cos_dec * np.cos(ra), cos_dec * np.sin(ra), np.sin(dec)])


def _points_in_quad(px, py, vx, vy):
    """Vectorized ray-casting point-in-polygon for one 4-vertex polygon."""
    inside = np.zeros(len(px), dtype=bool)
    j = 3
    for i in range(4):
        yi, yj = vy[i], vy[j]
        cross = (yi > py) != (yj > py)
        if np.any(cross):
            x_int = vx[i] + (py[cross] - yi) * (vx[j] - vx[i]) / (yj - yi)
            inside[cross] ^= px[cross] < x_int
        j = i
    return inside


@functools.lru_cache(maxsize=8)
def read(path):
    """The :class:`SkyPolygons` of the list at ``path`` (relative to the
    repository root, or absolute), for :func:`inside`."""
    table = pd.read_csv(ROOT / path, comment="#", usecols=CORNER_COLS)
    n = len(table)
    if not n:
        empty3 = np.empty((0, 3), dtype=np.float64)
        empty0 = np.empty(0, dtype=np.float64)
        empty4 = np.empty((0, 4), dtype=np.float64)
        return SkyPolygons(
            empty3, empty0, 0.0, cKDTree(empty3), empty0, empty0, empty0, empty4, empty4
        )
    ras = np.column_stack([table[f"ra{k}"].to_numpy(np.float64) for k in range(4)])
    decs = np.column_stack([table[f"dec{k}"].to_numpy(np.float64) for k in range(4)])
    corners_xyz = np.stack(
        [_unit_xyz(ras[:, k], decs[:, k]) for k in range(4)], axis=1
    )  # (n, 4, 3)
    center = corners_xyz.mean(axis=1)
    center /= np.linalg.norm(center, axis=1, keepdims=True)
    chord = np.linalg.norm(corners_xyz - center[:, None, :], axis=2).max(axis=1) + 1e-9
    ra0 = np.degrees(np.arctan2(center[:, 1], center[:, 0])) % 360.0
    dec0 = np.degrees(np.arcsin(np.clip(center[:, 2], -1.0, 1.0)))
    cos_dec0 = np.cos(np.radians(dec0))
    dra = (ras - ra0[:, None] + 180.0) % 360.0 - 180.0
    vx = dra * cos_dec0[:, None]
    vy = decs - dec0[:, None]
    return SkyPolygons(
        center, chord, float(np.max(chord)), cKDTree(center), ra0, dec0, cos_dec0, vx, vy
    )


def inside(ra, dec, polygons):
    """True for each ``(ra, dec)`` position (degrees) inside any polygon of
    ``polygons``."""
    ra = np.asarray(ra, dtype=np.float64)
    dec = np.asarray(dec, dtype=np.float64)
    hit = np.zeros(len(ra), dtype=bool)
    if not len(ra) or not len(polygons):
        return hit
    xyz = _unit_xyz(ra, dec)
    dist, _ = polygons.tree.query(xyz, distance_upper_bound=polygons.max_chord)
    near = np.flatnonzero(np.isfinite(dist))
    if not len(near):
        return hit
    matched = cKDTree(xyz[near]).query_ball_point(polygons.xyz, r=polygons.chord)
    ra_near = ra[near]
    dec_near = dec[near]
    for p_idx, hits in enumerate(matched):
        if not hits:
            continue
        cand = np.asarray(hits, dtype=np.intp)
        px = ((ra_near[cand] - polygons.ra0[p_idx] + 180.0) % 360.0 - 180.0) * polygons.cos_dec0[p_idx]
        py = dec_near[cand] - polygons.dec0[p_idx]
        in_poly = _points_in_quad(px, py, polygons.vx[p_idx], polygons.vy[p_idx])
        if np.any(in_poly):
            hit[near[cand[in_poly]]] = True
    return hit
