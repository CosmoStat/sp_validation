"""Colors of deep-field galaxies, the offset between two fields from galaxies with spectra, and neighbor redshifts."""

import numpy as np
from scipy.spatial import cKDTree

BANDS = "ugrizy"
SOFTENING = dict(u=27.6, g=27.6, r=27.6, i=27.4, z=27.0, y=26.2)
SCALE = np.array([0.12, 0.07, 0.06, 0.06, 0.08, 0.3])  # u-g, g-r, r-i, i-z, z-y, r


def asinh_magnitude(flux, band):
    s = 10 ** (0.4 * (23.9 - SOFTENING[band]))
    return 23.9 - 2.5 * np.log10(s) - 1.0857 * np.arcsinh(flux / (2 * s))


def features(flux):
    """Five colors and r from a dict of fluxes in uJy."""
    m = [asinh_magnitude(np.asarray(flux[b], float), b) for b in BANDS]
    return np.column_stack([m[a] - m[a + 1] for a in range(5)] + [m[2]])


def color_offsets(x, z, x_ref, z_ref, iterations=25, k=5):
    """Offset of each color, field minus reference, from galaxies matched in redshift, r and color."""
    scale = np.r_[SCALE[:5] * 2, 0.4]
    tree = cKDTree(np.c_[x_ref / scale, z_ref / 0.015])
    d = np.zeros(6)
    for _ in range(iterations):
        q, j = tree.query(np.c_[(x - d) / scale, z / 0.015], k=k)
        ok = q[:, -1] < 4
        step = np.median((x - d)[ok, None, :] - x_ref[j[ok]], axis=(0, 1))
        step[5] = 0
        d += step
    return d


def neighbor_redshifts(x, x_ref, z_ref, k=10):
    return z_ref[cKDTree(x_ref / SCALE).query(x / SCALE, k=k, workers=2)[1]]
