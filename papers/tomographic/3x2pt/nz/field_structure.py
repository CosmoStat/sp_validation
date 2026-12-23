"""Structure of the calibrating field, as freedom in every source bin's n(z).

The calibrating spectra come from one narrow field, whose walls and voids are not the
survey's. The color map reweights each group of galaxies of similar color to the survey,
which cancels that structure only between groups. Inside a group, which spans 0.1 to 0.2
in redshift, it stays.
"""

import numpy as np

from sp_validation.nz.ensemble import density_covariance


def with_field_structure(z, draws, mean, cosmo, *, field, bias, seed=0):
    """Draws ``(n_draw, n_bin, n_z)`` times a lognormal density field that all bins share.

    ``field`` is the calibrating field in degrees and ``bias`` its galaxies' bias. The
    draws keep the mean ``mean``.
    """
    grid = np.arange(0.0, z[-1] + 0.02, 0.02)
    log_cov = np.log1p(density_covariance(grid, field, bias, cosmo))
    lam, vec = np.linalg.eigh(log_cov)
    root = vec * np.sqrt(np.clip(lam, 0, None))
    normal = np.random.default_rng(seed).standard_normal((len(draws), len(lam)))
    density = np.exp(normal @ root.T - 0.5 * np.diag(log_cov))
    out = draws * np.array([np.interp(z, grid, d) for d in density])[:, None]
    out /= np.trapezoid(out, z)[..., None]
    out = np.clip(out - out.mean(axis=0) + mean, 0, None)
    return out / np.trapezoid(out, z)[..., None]
