"""Extra freedom for the lens n(z), at the size of the misses on simulated skies."""

import numpy as np

#: Scatter of each lens bin's mean redshift and relative width beyond the calibration's
#: own errors. On a sky with photo-z as good as LSx's the calibration misses the means by
#: up to 0.005 and the widths by up to 8%, where it claims 0.0014 and 3%.
MEAN = 0.003
WIDTH = 0.04


def widen_lenses(z, lenses, mean=MEAN, width=WIDTH, seed=0):
    """Lens realizations ``(n_draw, n_bin, n_z)``, each shifted and stretched at random."""
    rng = np.random.default_rng(seed)
    centers = np.trapezoid(lenses * z, z) / np.trapezoid(lenses, z)
    shift = mean * rng.standard_normal(centers.shape)
    stretch = np.exp(width * rng.standard_normal(centers.shape))
    out = np.empty_like(lenses)
    for i in np.ndindex(centers.shape):
        at = centers[i] + (z - centers[i] - shift[i]) / stretch[i]
        out[i] = np.interp(at, z, lenses[i], left=0, right=0)
    return out / np.trapezoid(out, z)[..., None]
