"""Flags for detections in the CLAUDS + HSC catalogs that pass the catalogs' masks but are probably not clean galaxies."""

import numpy as np
from scipy.spatial import cKDTree

ARCSEC = np.radians(1 / 3600)


def unit_vectors(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.c_[np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]


def flags(cat, use):
    """Boolean flags for the rows `use` of one field's whole catalog `cat`."""
    xyz, r = unit_vectors(cat["RA"], cat["DEC"]), cat["r"]
    radius = cat["FLUX_RADIUS_0.5_HSC_I"]
    stars = (cat["COMPACT"] == 1) & (r > 19) & (r < 21) & (radius > 0)
    size = np.median(radius[stars])
    scatter = 1.4826 * np.median(np.abs(radius[stars] - size))
    point_like = (radius[use] > 0) & (radius[use] < size + 3 * scatter)
    chi_star, chi_galaxy = cat["CHI_STAR"][use], cat["CHI_BEST"][use]
    star_like = point_like & (chi_star > 0) & (chi_star < chi_galaxy)

    measured = (r > 10) & (r < 30)
    dist, near = cKDTree(xyz[measured]).query(
        xyz[use], k=6, distance_upper_bound=3 * ARCSEC
    )
    r_near = np.append(r[measured], 99.0)[near]
    brighter = ((r_near < r[use][:, None]) & (dist > 0.05 * ARCSEC)).any(1)

    masked = cKDTree(xyz[cat["MASK"] != 0]).query(xyz[use])[0]
    return dict(
        star_like=star_like,
        near_brighter=brighter,
        mask_edge=masked < 10 * ARCSEC,
    )


def odd_colors(distance, fraction=0.03):
    """Galaxies farthest from any COSMOS galaxy in magnitude and color. Pass all fields together."""
    return distance > np.quantile(distance, 1 - fraction)
