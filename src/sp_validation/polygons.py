"""Sky polygons on a list, and the catalogue positions that fall inside them.

A polygon list is a CSV with a ``vertices`` column of space-separated
``ra dec`` pairs (ICRS degrees, ordered around the polygon perimeter) — or four
corner columns ``ra0,dec0,...,ra3,dec3`` — and any others that say why each row
is there; ``config/calibration/misplaced_subaru_chips.csv`` lists misplaced
Subaru *g* and *z* chip polygons clipped to their CFIS coadd tiles and
whole-tile rows for coadds whose per-tile astrometry failed.

A mask config names a list under ``polygons`` to cut on it
(:class:`sp_validation.masks.PolygonColumns`).
"""

import csv
import functools
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
MISPLACED_SUBARU_CHIPS = "config/calibration/misplaced_subaru_chips.csv"


@dataclass(frozen=True)
class SkyPolygons:
    """Unit-sphere bounding spheres, KD-tree, and gnomonic tangent-plane polygons."""

    xyz: np.ndarray
    chord: np.ndarray
    max_chord: float
    tree: cKDTree
    ra0: np.ndarray
    dec0: np.ndarray
    vx: tuple
    vy: tuple

    def __len__(self):
        return len(self.chord)


def _unit_xyz(ra_deg, dec_deg):
    ra = np.radians(np.asarray(ra_deg, dtype=np.float64))
    dec = np.radians(np.asarray(dec_deg, dtype=np.float64))
    cos_dec = np.cos(dec)
    return np.column_stack([cos_dec * np.cos(ra), cos_dec * np.sin(ra), np.sin(dec)])


def _gnomonic_deg(ra_deg, dec_deg, ra0_deg, dec0_deg):
    """Gnomonic tangent-plane coordinates ``(xi, eta)`` [deg] around ``(ra0, dec0)``."""
    ra = np.radians(ra_deg)
    dec = np.radians(dec_deg)
    ra0 = np.radians(ra0_deg)
    dec0 = np.radians(dec0_deg)
    dra = ra - ra0
    sin_d, cos_d = np.sin(dec), np.cos(dec)
    sin_d0, cos_d0 = np.sin(dec0), np.cos(dec0)
    cos_c = sin_d0 * sin_d + cos_d0 * cos_d * np.cos(dra)
    x = np.degrees(cos_d * np.sin(dra) / cos_c)
    y = np.degrees((cos_d0 * sin_d - sin_d0 * cos_d * np.cos(dra)) / cos_c)
    return x, y


def _points_in_poly(px, py, vx, vy):
    """Vectorized ray-casting point-in-polygon for one N-vertex polygon."""
    inside = np.zeros(len(px), dtype=bool)
    nv = len(vx)
    j = nv - 1
    for i in range(nv):
        yi, yj = vy[i], vy[j]
        cross = (yi > py) != (yj > py)
        if np.any(cross):
            x_int = vx[i] + (py[cross] - yi) * (vx[j] - vx[i]) / (yj - yi)
            inside[cross] ^= px[cross] < x_int
        j = i
    return inside


def _row_vertices(row):
    if "vertices" in row and row["vertices"].strip():
        vals = np.fromstring(row["vertices"], sep=" ", dtype=np.float64)
        pts = vals.reshape(-1, 2)
        return pts[:, 0].copy(), pts[:, 1].copy()
    ra = np.array([float(row[f"ra{k}"]) for k in range(4)], dtype=np.float64)
    dec = np.array([float(row[f"dec{k}"]) for k in range(4)], dtype=np.float64)
    return ra, dec


@functools.lru_cache(maxsize=8)
def read(path):
    """The :class:`SkyPolygons` of the list at ``path`` (relative to the
    repository root, or absolute), for :func:`inside`."""
    full = ROOT / path
    with full.open("r", newline="") as stream:
        lines = [ln for ln in stream if ln.strip() and not ln.lstrip().startswith("#")]
    rows = list(csv.DictReader(lines)) if lines else []
    n = len(rows)
    if not n:
        empty3 = np.empty((0, 3), dtype=np.float64)
        empty0 = np.empty(0, dtype=np.float64)
        return SkyPolygons(
            empty3, empty0, 0.0, cKDTree(empty3), empty0, empty0, (), ()
        )
    center = np.empty((n, 3), dtype=np.float64)
    chord = np.empty(n, dtype=np.float64)
    ra0 = np.empty(n, dtype=np.float64)
    dec0 = np.empty(n, dtype=np.float64)
    vx_list = []
    vy_list = []
    for k, row in enumerate(rows):
        ras, decs = _row_vertices(row)
        c_xyz = _unit_xyz(ras, decs)
        ctr = c_xyz.mean(axis=0)
        ctr /= np.linalg.norm(ctr)
        center[k] = ctr
        chord[k] = float(np.linalg.norm(c_xyz - ctr[None, :], axis=1).max()) + 1e-9
        a0 = float(np.degrees(np.arctan2(ctr[1], ctr[0])) % 360.0)
        d0 = float(np.degrees(np.arcsin(np.clip(ctr[2], -1.0, 1.0))))
        ra0[k] = a0
        dec0[k] = d0
        vx, vy = _gnomonic_deg(ras, decs, a0, d0)
        vx_list.append(vx)
        vy_list.append(vy)
    return SkyPolygons(
        center,
        chord,
        float(np.max(chord)),
        cKDTree(center),
        ra0,
        dec0,
        tuple(vx_list),
        tuple(vy_list),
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
        px, py = _gnomonic_deg(
            ra_near[cand], dec_near[cand], polygons.ra0[p_idx], polygons.dec0[p_idx]
        )
        in_poly = _points_in_poly(px, py, polygons.vx[p_idx], polygons.vy[p_idx])
        if np.any(in_poly):
            hit[near[cand[in_poly]]] = True
    return hit
