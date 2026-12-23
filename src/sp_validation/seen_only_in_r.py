"""Rows of the shape catalogue that are seen in r and not in g or i.

An asteroid moves on between the bands' exposures, so its light is in r alone.
A row counts as seen only in r when it was observed in g and in i, is fainter
in both by more than 1.5 magnitudes (dereddened), and has an r flux above
three times its flux error in both, so that a galaxy too faint for g or i is
not taken for one.

A mask config cuts on it as the column ``SEEN_ONLY_IN_R``
(:class:`sp_validation.masks.OnlyInRColumn`). The photometry is the tile's:
one value per object, the same for the five metacal images, so shear cannot
move a row across the cut.
"""

import numpy as np

COLUMN = "SEEN_ONLY_IN_R"
COLOR, SIGMAS = 1.5, 3.0
BANDS = ("g", "r", "i")
#: Zero points of PhotoPipe's GAaP fluxes.
ZEROPOINT = dict(g=27.0, r=30.0, i=30.0)
PHOTOPIPE = [
    f"{name}_{band}"
    for band in BANDS
    for name in ("FLUX_GAAP", "FLUXERR_GAAP", "FLAG_GAAP", "EXTINCTION")
]
#: ShapePipe's own photometry, dereddened and in one unit.
OWN = [f"{name}_{band}" for band in BANDS for name in ("FLUX_SW", "FLUXERR_SW", "OK")]


def columns(available):
    """The photometry :func:`flag` reads: ShapePipe's own where the catalogue's
    columns ``available`` hold it, else PhotoPipe's."""
    return OWN if OWN[0] in available else PHOTOPIPE


def _fluxes(data, band, own):
    """Dereddened flux and error in ``band``, NaN where it was not observed."""
    if own:
        names, observed = ("FLUX_SW", "FLUXERR_SW"), np.asarray(data[f"OK_{band}"]) == 1
        scale = 1.0
    else:
        names = ("FLUX_GAAP", "FLUXERR_GAAP")
        observed = np.asarray(data[f"FLAG_GAAP_{band}"]) == 0
        extinction = np.asarray(data[f"EXTINCTION_{band}"], dtype=np.float64)
        scale = 10 ** (-0.4 * (ZEROPOINT[band] - extinction))
    return (
        np.where(observed, np.asarray(data[f"{n}_{band}"], np.float64) * scale, np.nan)
        for n in names
    )


def flag(data):
    """True for each row of ``data`` that is seen only in r."""
    names = data.dtype.names if hasattr(data, "dtype") else data
    own = columns(names) is OWN
    r, _ = _fluxes(data, "r", own)
    only = r > 0
    for band in ("g", "i"):
        flux, error = _fluxes(data, band, own)
        only &= (flux < 10 ** (-0.4 * COLOR) * r) & (r > SIGMAS * error)
    return only
