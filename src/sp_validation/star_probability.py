"""Probability that a detection is a star, from its size, magnitude and colors.

Boosted trees trained on Euclid's stars and galaxies read the size over the PSF
area of the joint fit, the error of that size, S/N, and aperture magnitudes and
colors. Every metacalibrated image has its own probability, from what was measured
on that image, so that a cut on it is part of the selection response. The function
is the same for every row of the survey.
"""

from functools import lru_cache
from pathlib import Path

import numba
import numpy as np

MODEL = Path(__file__).resolve().parents[2] / "config/calibration/star_trees.npz"
#: Aperture bands: ``z`` is Subaru's, ``z2`` Pan-STARRS's, read where ``z`` is missing.
BANDS = ("u", "g", "r", "i", "z", "z2")
#: The trees know no labels beyond this *r* magnitude.
MAG_MAX = 24.5
MICROJANSKY = 23.9
N_FEATURES = 14


@lru_cache(maxsize=2)
def read_model(path=MODEL):
    """The trees, one row a tree, padded: ``value`` of the leaves is in log odds."""
    with np.load(path) as f:
        return {name: f[name] for name in f.files}


def photometry_columns(suffix):
    """The columns of one metacal image that the shear selection does not read."""
    return [
        *(f"EXTINCTION_{q}" for q in BANDS),
        *(f"{k}_{q}_{suffix}" for k in ("FLUX_AP", "FLUXERR_AP") for q in BANDS),
        f"NGMIX_T_ERR_{suffix}",
    ]


def features(size, size_err, snr, flux, flux_err, extinction):
    """What the trees read, ``[n, 14]``; a row beyond :data:`MAG_MAX` is all NaN.

    ``size`` and ``size_err`` are over the PSF area; ``flux``, ``flux_err``
    [microjansky] and ``extinction`` [mag] have one row for each of :data:`BANDS`.
    A flux of 0 or NaN is a missing band.
    """
    with np.errstate(all="ignore"):
        missing = (flux == 0) | ~np.isfinite(flux) | ~(flux_err > 0) | np.isinf(flux_err)
        dust = 10 ** (0.4 * extinction)
        f = np.where(missing, np.nan, flux * dust)
        sn = np.where(missing, np.nan, flux / flux_err)
        r = f[2]
        color = -2.5 / np.log(10) * np.arcsinh(f / (0.1 * np.abs(r)))
        subaru = np.isfinite(f[4])
        x = np.stack(
            [
                size,
                size_err,
                size / size_err,
                snr,
                MICROJANSKY - 2.5 * np.log10(np.maximum(r, 1e-3)),
                color[0],
                color[1],
                color[3],
                np.where(subaru, color[4], color[5]),
                *sn[:4],
                np.where(subaru, sn[4], sn[5]),
            ],
            axis=1,
        ).astype(np.float32)
        x[~(MICROJANSKY - 2.5 * np.log10(flux[2]) < MAG_MAX)] = np.nan
    return x


@numba.njit
def _log_odds(x, baseline, feature, threshold, left, right, nan_left, value):
    out = np.full(len(x), baseline)
    for i in range(len(x)):
        for t in range(len(feature)):
            node = 0
            while left[t, node] != node:  # a leaf is its own child
                v = x[i, feature[t, node]]
                go = nan_left[t, node] if np.isnan(v) else v <= threshold[t, node]
                node = left[t, node] if go else right[t, node]
            out[i] += value[t, node]
    return out


def probability(x):
    """Probability of a star for each row of :func:`features`, NaN beyond
    :data:`MAG_MAX`."""
    m = read_model()
    names = ("feature", "threshold", "left", "right", "nan_left", "value")
    odds = _log_odds(np.asarray(x), float(m["baseline"]), *(m[k] for k in names))
    return np.where(np.isnan(x[:, 4]), np.nan, 1 / (1 + np.exp(-odds)))
