"""Delta Burst 5b Gaia DR3 bright-star diffraction-spike & 6.5' optical ghost-ring masks.

Provides both:
1. Fast full-footprint NSIDE=4096 RING HEALPix bitmask lookup from Delta Burst 5b's
   precomputed mask (`delta_burst5_spike_ghost_mask_nside4096.npz`).
2. Exact analytic star-by-star oriented N-S/E-W spike + radial ghost-ring masking
   matching the Pareto recipes in `burst5b_spike_mask_streaks_results.json`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import healpy as hp
import numpy as np
from scipy.spatial import cKDTree

# Delta Burst 5b bitmask definitions (NSIDE=4096 RING):
#   bit 0 (1): tier2_spikes_only  (G < 11 magnitude-scaled N-S/E-W crosses; df_sky = 2.78%)
#   bit 1 (2): ghost_ring         (G < 8, 5.5'-7.5' radial annulus;        df_sky = 2.39%)
#   bit 2 (4): tier3_extra_spikes (additional spikes down to G < 12)
BIT_TIER2_SPIKES = 1 << 0
BIT_GHOST_RING_G8 = 1 << 1
BIT_TIER3_EXTRA = 1 << 2
BIT_TIER2_RECOMMENDED = BIT_TIER2_SPIKES | BIT_GHOST_RING_G8

# Exact Delta Burst 5b Pareto recipes:
# Each spike tuple is (g_min, g_max, w_ns_arcmin, l_ns_arcmin, w_ew_arcmin, l_ew_arcmin)
# where |dx| < w_ns & |dy| < l_ns masks the N-S spike, and |dy| < w_ew & |dx| < l_ew masks E-W.
# ghost_ring is (g_max, r_in_arcmin, r_out_arcmin) or None.
BURST5B_RECIPES: dict[str, dict] = {
    "tier1_conservative": {
        "spikes": [
            (0.0, 8.0, 0.45, 8.5, 0.35, 5.5),
            (8.0, 10.0, 0.30, 3.8, 0.25, 2.8),
        ],
        "ghost_ring": None,
        "bitmask": None,
    },
    "tier2_spikes_only": {
        "spikes": [
            (0.0, 7.0, 0.70, 11.0, 0.50, 7.5),
            (7.0, 8.5, 0.50, 8.0, 0.38, 5.5),
            (8.5, 10.0, 0.35, 4.5, 0.28, 3.2),
            (10.0, 11.0, 0.22, 2.2, 0.18, 1.8),
        ],
        "ghost_ring": None,
        "bitmask": BIT_TIER2_SPIKES,
    },
    "tier2_recommended": {
        "spikes": [
            (0.0, 7.0, 0.70, 11.0, 0.50, 7.5),
            (7.0, 8.5, 0.50, 8.0, 0.38, 5.5),
            (8.5, 10.0, 0.35, 4.5, 0.28, 3.2),
            (10.0, 11.0, 0.22, 2.2, 0.18, 1.8),
        ],
        "ghost_ring": (8.0, 5.5, 7.5),
        "bitmask": BIT_TIER2_RECOMMENDED,
    },
    "tier3_aggressive": {
        "spikes": [
            (0.0, 7.0, 0.85, 12.0, 0.65, 9.0),
            (7.0, 8.5, 0.65, 9.5, 0.50, 6.5),
            (8.5, 10.0, 0.45, 5.5, 0.35, 4.0),
            (10.0, 11.0, 0.30, 3.0, 0.25, 2.5),
            (11.0, 12.0, 0.20, 1.8, 0.16, 1.5),
        ],
        "ghost_ring": (9.0, 5.25, 7.75),
        "bitmask": BIT_TIER2_SPIKES | BIT_GHOST_RING_G8 | BIT_TIER3_EXTRA,
    },
}


def load_burst5b_healpix_bitmask(
    npz_path: str | Path = "/project/6001537/cmurray/holiday_watershed/data/delta_burst5_spike_ghost_mask_nside4096.npz",
) -> tuple[int, np.ndarray, np.ndarray]:
    """Load sorted (nside, masked_pix_ring, bitmask_uint8) from Delta Burst 5b NPZ."""
    z = np.load(Path(npz_path))
    nside = int(z["nside"])
    pix = np.asarray(z["pix"], dtype=np.int64)
    bitmask = np.asarray(z["bitmask"], dtype=np.uint8)
    if pix.size > 1 and np.any(pix[1:] < pix[:-1]):
        order = np.argsort(pix)
        pix = pix[order]
        bitmask = bitmask[order]
    return nside, pix, bitmask


def apply_burst5b_healpix_mask(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    nside: int,
    masked_pix: np.ndarray,
    bitmask: np.ndarray,
    bits: int = BIT_TIER2_RECOMMENDED,
) -> np.ndarray:
    """Return boolean mask (True = KEEP, False = MASKED) using Delta Burst 5b RING bitmask."""
    ra = np.asarray(ra_deg, dtype=np.float64)
    dec = np.asarray(dec_deg, dtype=np.float64)
    n = len(ra)
    if n == 0 or masked_pix.size == 0 or bits == 0:
        return np.ones(n, dtype=bool)

    sel_pix = masked_pix[(bitmask & np.uint8(bits)) != 0]
    if sel_pix.size == 0:
        return np.ones(n, dtype=bool)

    keep = np.ones(n, dtype=bool)
    chunk = 4_000_000
    n_sel = sel_pix.size
    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        p = hp.ang2pix(nside, ra[i0:i1], dec[i0:i1], nest=False, lonlat=True)
        idx = np.searchsorted(sel_pix, p)
        hit = (idx < n_sel) & (sel_pix[np.minimum(idx, n_sel - 1)] == p)
        keep[i0:i1] = ~hit
    return keep


def apply_burst5b_analytic_mask(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    s_ra: np.ndarray,
    s_dec: np.ndarray,
    s_gmag: np.ndarray,
    recipe: str = "tier2_recommended",
    spikes: Iterable[tuple[float, float, float, float, float, float]] | None = None,
    ghost_ring: tuple[float, float, float] | None = None,
    workers: int = 1,
    k_nearest: int = 4,
) -> np.ndarray:
    """Return boolean mask (True = KEEP, False = MASKED) from exact Gaia star positions."""
    if spikes is None:
        if recipe not in BURST5B_RECIPES:
            raise ValueError(f"Unknown Burst 5b recipe: {recipe}")
        spec = BURST5B_RECIPES[recipe]
        spike_list = list(spec["spikes"])
        if ghost_ring is None:
            ghost_ring = spec["ghost_ring"]
    else:
        spike_list = list(spikes)

    n = len(ra_deg)
    if n == 0 or len(s_ra) == 0:
        return np.ones(n, dtype=bool)

    max_r_arcmin = 0.0
    for _, _, w_ns, l_ns, w_ew, l_ew in spike_list:
        max_r_arcmin = max(max_r_arcmin, float(np.hypot(w_ns, l_ns)), float(np.hypot(l_ew, w_ew)))
    if ghost_ring is not None:
        max_r_arcmin = max(max_r_arcmin, float(ghost_ring[2]))
    if max_r_arcmin <= 0.0:
        return np.ones(n, dtype=bool)

    ra_s = np.deg2rad(np.asarray(s_ra, dtype=np.float64))
    dec_s = np.deg2rad(np.asarray(s_dec, dtype=np.float64))
    gmag_s = np.asarray(s_gmag, dtype=np.float64)
    s_xyz = np.column_stack([np.cos(dec_s) * np.cos(ra_s), np.cos(dec_s) * np.sin(ra_s), np.sin(dec_s)])
    tree = cKDTree(s_xyz)
    d_max = 2.0 * np.sin(0.5 * np.deg2rad((max_r_arcmin + 0.5) / 60.0))

    k_q = min(int(k_nearest), len(s_ra))
    keep = np.ones(n, dtype=bool)
    chunk = 2_000_000
    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        r_deg = np.asarray(ra_deg[i0:i1], dtype=np.float64)
        d_deg = np.asarray(dec_deg[i0:i1], dtype=np.float64)
        r_rad = np.deg2rad(r_deg)
        d_rad = np.deg2rad(d_deg)
        g_xyz = np.column_stack([np.cos(d_rad) * np.cos(r_rad), np.cos(d_rad) * np.sin(r_rad), np.sin(d_rad)])
        dists, j_idx = tree.query(g_xyz, k=k_q, distance_upper_bound=d_max, workers=workers)
        if k_q == 1:
            dists = dists[:, None]
            j_idx = j_idx[:, None]
        bad = np.zeros(i1 - i0, dtype=bool)
        for kk in range(k_q):
            hit = np.isfinite(dists[:, kk]) & (j_idx[:, kk] < len(s_ra))
            if not np.any(hit):
                continue
            hi = np.flatnonzero(hit)
            js = j_idx[hi, kk]
            dra = (r_deg[hi] - s_ra[js] + 180.0) % 360.0 - 180.0
            dx = dra * np.cos(np.deg2rad(s_dec[js])) * 60.0
            dy = (d_deg[hi] - s_dec[js]) * 60.0
            gm = gmag_s[js]
            m_hit = np.zeros(len(hi), dtype=bool)
            for g_lo, g_hi, w_ns, l_ns, w_ew, l_ew in spike_list:
                in_g = (gm >= g_lo) & (gm < g_hi)
                if np.any(in_g):
                    m_hit |= in_g & (
                        ((np.abs(dx) < w_ns) & (np.abs(dy) < l_ns))
                        | ((np.abs(dy) < w_ew) & (np.abs(dx) < l_ew))
                    )
            if ghost_ring is not None:
                g_cut, r_in, r_out = ghost_ring
                rad = np.hypot(dx, dy)
                m_hit |= (gm < g_cut) & (rad >= r_in) & (rad <= r_out)
            bad[hi] |= m_hit
        keep[i0:i1] = ~bad
    return keep
