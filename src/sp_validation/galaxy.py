"""GALAXY.

:Name: galaxy.py

:Description: This script contains methods to deal with
    galaxy and star images.

:Author: Martin Kilbinger <martin.kilbinger@cea.fr>
         Axel Guinot

"""

import warnings

import numpy as np
from cs_util import cfis
from cs_util.size import T_to_fwhm, sigma_to_fwhm  # noqa: F401  re-exported;

from sp_validation.grammar import mask_column

#: All mask columns written by ShapePipe v2 (bool, ``True`` = masked), one per
#: bit of the UNIONS healsparse mask product (``grammar.MASK_LABELS``; v2 does
#: not write bit 512). Post-processed v1 comprehensive catalogues carry the same
#: columns, presented under these names by ``sp_validation.grammar``.
#:
#: The default external-mask cut uses bits 4 (star bodies), 8 (manual galaxy
#: mask), 64 (r-band coverage) and 1024 (MaxiMask); star-halo bits 1 and 2 are
#: deliberately excluded. The per-band coverage flags are 16 (u), 32 (g), 64 (r),
#: 128 (i) and 256 (HSC z); 2048 is ``True`` where Pan-STARRS z-band (z2)
#: coverage is absent.
MASK_COLUMNS = tuple(
    mask_column(bit) for bit in (1, 2, 4, 8, 16, 32, 64, 128, 256, 1024, 2048)
)

#: Mask columns OR'd together for the default galaxy selection: star bodies,
#: manual masks, r-band coverage and MaxiMask. Star-halo bits are excluded.
#: Deliberately not a blanket OR over MASK_COLUMNS: the other coverage flags
#: (bits 16, 32, 128, 256) and bit 2048 would mask essentially the whole
#: catalogue.
DEFAULT_MASK_COLUMNS = tuple(mask_column(bit) for bit in (4, 8, 64, 1024))


def _column_names(dd):
    """Return the column names of a structured array or mapping."""
    dtype = getattr(dd, "dtype", None)
    if dtype is not None and dtype.names is not None:
        return tuple(dtype.names)
    return tuple(dd.keys())


def mask_cut(dd, mask_columns=None):
    """Mask Cut.

    Return a boolean mask that is ``True`` for objects *not* flagged by any
    of the requested ShapePipe mask columns.

    Parameters
    ----------
    dd : numpy.ndarray or dict
        input catalogue
    mask_columns : list of str, optional
        mask columns to OR together; default is ``DEFAULT_MASK_COLUMNS``

    Returns
    -------
    numpy.ndarray
        boolean mask, ``True`` = keep

    Raises
    ------
    KeyError
        if any requested mask column is absent from the catalogue

    """
    columns = list(DEFAULT_MASK_COLUMNS if mask_columns is None else mask_columns)
    if not columns:
        # No masking requested (e.g. the image simulations, which run no
        # imaging-flag masking stage and carry no mask columns).
        return np.ones(len(dd[_column_names(dd)[0]]), dtype=bool)

    available = _column_names(dd)
    missing = [col for col in columns if col not in available]
    if missing:
        raise KeyError(
            f"Mask column(s) {missing} not found in catalogue."
            + " ShapePipe v2 catalogues carry the boolean columns"
            + f" {list(MASK_COLUMNS)}, as do comprehensive catalogues whose"
            + " data_ext holds the healsparse mask bits (read through"
            + " sp_validation.grammar). Available columns:"
            + f" {sorted(available)}"
        )

    masked = np.zeros(len(dd[columns[0]]), dtype=bool)
    n_undefined = 0
    for col in columns:
        values = np.asarray(dd[col])
        if values.dtype == bool:
            flagged = values
        else:
            # ShapePipe's writer can emit the mask columns as float64
            # {0, 1} rather than bool, so decide on the value (threshold at
            # 0.5, so integer, float and bool columns behave identically),
            # and count NaNs rather than let them pass unremarked.
            values = values.astype(float)
            undefined = np.isnan(values)
            n_undefined += int(undefined.sum())
            flagged = undefined | (values > 0.5)
        masked |= flagged

    if n_undefined:
        # NaN means the masking stage recorded no verdict for this object.
        # Treat it as masked, as the config-driven cuts (``kind: equal,
        # value: False``) do, and say so: a nonzero count means the input
        # product is defective.
        warnings.warn(
            f"{n_undefined} NaN value(s) in mask column(s) {columns};"
            + " treated as masked. The mask columns of a complete"
            + " ShapePipe product hold only 0 and 1.",
            RuntimeWarning,
            stacklevel=2,
        )

    return ~masked


def classification_galaxy_overlap_ra_dec(
    dd, ra_key="XWIN_WORLD", dec_key="YWIN_WORLD", tiles=None
):
    """Classification Galaxy Overlap Ra Dec.

    Return mask corresponding to non-overlapping tile areas using
    simple cuts in RA and Dec: an object is kept inside its tile's Dec
    range, and on its tile's side of the RA midpoint to each neighbouring
    tile of the same row.

    Parameters
    ----------
    dd : FITS.record
        input data
    ra_key : str, optional
        key name for right ascension column, default is 'XWIN_WORLD'
    dec_key : str, optional
        key name for declination column, default is 'YWIN_WORLD'
    tiles : iterable of str, optional
        IDs (``"194.248"``) of every tile of the survey, which decide whether
        a tile has a neighbour. Give them whenever ``dd`` is part of a
        catalogue: with the default, the tiles present in ``dd``, an object
        in the strip shared with a tile outside ``dd`` is kept in both.

    Returns
    -------
    array of bool
        mask where `True` indicates galaxy to retain, and
        `False` being in overlapping region, to remove

    """
    unique, inverse = np.unique(dd["TILE_ID"], return_inverse=True)
    ids = [f"{tile:07.3f}" for tile in unique]
    tiles = set(ids if tiles is None else tiles)

    def centre(nix, niy):
        ra, dec = cfis.get_tile_coord_from_nixy([f"{nix:03d}"], [f"{niy:03d}"])
        return ra[0].value, dec[0].value

    def offset(ra, ra_cen):
        """RA from a tile's centre, in (-180, 180] across 0 h."""
        return (ra - ra_cen + 180) % 360 - 180

    half = (cfis.Cfis().size["tile"] / 2).value
    ra_cen, ra_lower, ra_upper, dec_cen = (np.empty(len(ids)) for _ in range(4))
    for i, tile in enumerate(ids):
        nix, niy = (int(n) for n in cfis.get_tile_number(tile))
        ra_cen[i], dec_cen[i] = centre(nix, niy)
        # A row counts its tiles from 0 h; the last one before 24 h borders the first
        in_row = int(np.ceil(720 * np.cos(np.radians(dec_cen[i]))))
        # Without a neighbour there is no cut on that side
        ra_lower[i], ra_upper[i] = -180, 180
        for bound, step in ((ra_lower, -1), (ra_upper, 1)):
            neighbour = (nix + step) % in_row
            if f"{neighbour:03d}.{niy:03d}" in tiles:
                bound[i] = offset(centre(neighbour, niy)[0], ra_cen[i]) / 2
    ra, dec = offset(np.asarray(dd[ra_key]), ra_cen[inverse]), dd[dec_key]
    return (
        (ra >= ra_lower[inverse])
        & (ra < ra_upper[inverse])
        & (dec >= dec_cen[inverse] - half)
        & (dec < dec_cen[inverse] + half)
    )


def classification_galaxy_ngmix(dd, cut_common):
    """Return boolean mask for ngmix-classified galaxies passing ``cut_common``."""
    # NGMIX_N_EPOCH == 0 marks objects ngmix never fit: ShapePipe's make_cat
    # pre-fills every NGMIX_* column with sentinels (G1/G2 = -10, T/FLUX = 0)
    # and only overwrites them for objects present in the ngmix output, so a
    # never-fit object keeps NGMIX_MCAL_FLAGS == 0 and passes a flag-only cut.
    return (
        cut_common
        & (dd["NGMIX_N_EPOCH"] > 0)
        & (dd["NGMIX_MCAL_FLAGS"] == 0)
        & (dd["NGMIX_G1_PSF_ORIG_NOSHEAR"] != -10)
        & (dd["NGMIX_MCAL_TYPES_FAIL"] == 0)
    )
