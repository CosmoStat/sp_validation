"""CATALOG.

:Name: catalog.py

:Description: Catalogue data layer — the read/write, column-access, and
    object-matching free functions that operate directly on shape catalogues.
    These are the low-level primitives; the catalogue *construction pipeline*
    (runner classes that orchestrate them) lives in ``catalog_builders``.

:Author: Martin Kilbinger

"""

import numpy as np
from astropy import coordinates as coords
from astropy import units as u

from sp_validation import format, io


def print_mean_ellipticity(
    dd,
    ell_col_name,
    ell_n_comp,
    n_tot,
    stats_file,
    invalid=-10,
    verbose=False,
):
    """Print Mean Ellipticity.

    Output mean ellipticity from a catalogue.

    Parameters
    ----------
    dd : dict
        galaxy catalog
    ell_col_name : array of string
        ellipticity column name(s)
    ell_n_comp : int
        dimension (= number of components) of ellipticity column.
        Should be 1 or 2.
    n_tot : int
        number of total objects
    stats_file : file handler
        summary statistics output file handler
    invalid : float, optional, default -10
        flag objects with ellipticity value = invalid
    verbose : bool, optional, default=False
        verbose output if True
    """
    # Get ellipticity columns
    all_ell = []
    ell_str = ""
    if ell_n_comp == 1:
        for i in (0, 1):
            all_ell.append(dd[ell_col_name[i]])
            ell_str = f"{ell_str}{ell_col_name[i]} "
    elif ell_n_comp == 2:
        for i in (0, 1):
            all_ell.append(dd[ell_col_name][:, i])
        ell_str = ell_col_name

    # Tolerance around invalid value
    EPS = 0.0001

    # Index list of valid objects
    ind_val = np.zeros(shape=(2, n_tot), dtype=bool)
    for i in (0, 1):
        ind_val[i] = np.abs(all_ell[i] - invalid) > EPS
    # Valid objects = those for which both ellipticity
    # are valid
    ind_v = ind_val[0] & ind_val[1]

    n_tot_val = len(np.where(ind_v)[0])
    n_tot_mil = format.millify(n_tot_val)
    msg = (
        f"Total number of valid objects ({ell_col_name}0,1 != {invalid})"
        + f" = {n_tot_val} = {n_tot_mil}"
    )
    io.print_stats(msg, stats_file, verbose=verbose)

    msg = (
        f"Fraction of invalid objects = {n_tot - n_tot_val}/{n_tot}"
        + f" = {(n_tot - n_tot_val) / n_tot:.3%}"
    )
    io.print_stats(msg, stats_file, verbose=verbose)

    # Select valid objects
    for i in (0, 1):
        all_ell[i] = all_ell[i][ind_v]

    # Mean ellipticity
    ell = np.zeros(2)
    for i in (0, 1):
        ell[i] = all_ell[i].mean()

    io.print_stats(
        f"Mean ellipticity of valid objects ({ell_str}):",
        stats_file,
        verbose=verbose,
    )
    for i in (0, 1):
        msg = "<e_{}> = {:.3g}".format(i + 1, ell[i])
        io.print_stats(msg, stats_file, verbose=verbose)


def print_some_quantities(dd, stats_file, verbose=False):
    """Print some quantities.

    Output some summary statistics from a catalogue.

    Parameters
    ----------
    dd : dict
        galaxy catalog
    stats_file : file handler
        summary statistics output file handler
    verbose : bool, optional, default=False
        verbose output if True

    Returns
    -------
    n_tot : int
        number of objects
    """
    # Print all column names
    if verbose:
        print("Column names:")
        print(dd.dtype.names)
        print("")

    n_tot = len(dd)
    n_mil = format.millify(n_tot)
    msg = f"Total number of objects = {n_tot} = {n_mil}"
    io.print_stats(msg, stats_file, verbose=verbose)

    return n_tot


def check_matching(
    d1,
    d2,
    keys_1,
    keys_2,
    thresh,
    stats_file,
    verbose=False,
):
    """Check matching.

    Check matching between two catalogues.

    Parameters
    ----------
    d1, d2 : dict
        catalogs
    keys_1, keys_2 : list
        column keys for d1, d2, corresponding to x, y
    thres : float
        threshold for matching, in deg
    stats_file : file handler
        summary statistics output file handler
    verbose : bool, optional, default=False
        verbose output if True

    Returns
    -------
    ind : array of int
        index list of d2 of objects that were matched to d1
    n_tot : int
        number of objects in d1

    """
    # Match stars from exposure (PSF) catalogue to total catalogue
    ind = match_stars2(
        d2[keys_2[0]],
        d2[keys_2[1]],
        d1[keys_1[0]],
        d1[keys_1[1]],
        thresh=thresh,
    )

    n_tot = len(d1[keys_1[0]])
    msg = (
        "Number of matched stars from exposures to total catalogue = "
        + f"{len(ind)}/{n_tot} = {len(ind) / n_tot:.1%}"
    )
    io.print_stats(msg, stats_file, verbose=verbose)

    # Remove stars matched to more than one target object
    ind = np.array(list(set(ind)))

    msg = (
        "Number of matched stars after removing multiple matches = "
        + f"{len(ind)}/{n_tot} = {len(ind) / n_tot:.1%}"
    )
    io.print_stats(msg, stats_file, verbose=verbose)

    return ind, n_tot


def check_invalid(dd, key, val, stats_file, name=None, verbose=False):
    """Check invalid objects.

    Check whether objects have invalid values.

    Parameters
    ----------
    dd : dict
        catalog
    key : list
        key names of (scalar) columns to check
    val : array of float
        values for above columns indicating invalid entries
    stats_file : file handler
        summary statistics output file handler
    name : list, optional, default=None
        for output message. If None, key strings are used
    verbose : bool, optional, default=False
        verbose output if True
    """
    if name is None:
        name = key

    n_all = len(dd)

    for i in range(len(key)):
        w = dd[key[i]] == val[i]
        n_inv_psf = len(np.where(w)[0])
        msg = (
            f"Invalid {name[i]} found for {n_inv_psf}/{n_all}"
            f" = {n_inv_psf / n_all:.3%} objects"
        )
        io.print_stats(msg, stats_file, verbose=verbose)


def match_subsample(
    dd,
    ind,
    mask,
    pos_key,
    g1_key,
    g2_key,
    n_ref,
    stats_file,
    verbose=False,
):
    """Match subsample.

    Match subsamples of catalogues.

    Parameters
    ----------
    dd : dict
        catalog
    ind : array of int
        index list of d2 of objects that were matched to d1
    mask : array of bool
        boolean mask
    pos_key : list
        key names for position columns
    g1_key, g2_key : str
        key names for the two scalar ellipticity components
    n_ref : int
        reference number of objects
    stats_file : file handler
        summary statistics output file handler
    verbose : bool, optional, default=False
        verbose output if True

    Returns
    -------
    ra, dec : array of float
        positions
    g : array(2) of float
        ellipticities
    """
    msg = (
        "Number of stars matched to valid sample = "
        + f"{len(dd[pos_key[0]][ind][mask])}/{n_ref} = "
        + f"{len(dd[pos_key[0]][ind][mask]) / n_ref * 100:.1f}%"
    )
    io.print_stats(msg, stats_file, verbose=verbose)

    ra = dd[pos_key[0]][ind][mask]
    dec = dd[pos_key[1]][ind][mask]
    g1 = dd[g1_key][ind][mask]
    g2 = dd[g2_key][ind][mask]
    g = np.array([g1, g2])

    return ra, dec, g


def match_catalogs_radec(ra1, dec1, ra2, dec2, thresh_deg=0.0002):
    """Match two catalogues by RA/Dec.

    Match each object in catalogue 2 to the nearest in catalogue 1
    within a threshold.

    Parameters
    ----------
    ra1, dec1 : array_like
        coordinates of reference catalogue [deg]
    ra2, dec2 : array_like
        coordinates of catalogue to match [deg]
    thresh_deg : float, optional
        maximum separation [deg], default 0.0002

    Returns
    -------
    idx1 : ndarray of int
        indices into catalogue 1 of matched objects
    idx2 : ndarray of int
        indices into catalogue 2 of matched objects
    """
    coord1 = coords.SkyCoord(ra=ra1 * u.degree, dec=dec1 * u.degree)
    coord2 = coords.SkyCoord(ra=ra2 * u.degree, dec=dec2 * u.degree)
    idx1, sep, _ = coord2.match_to_catalog_sky(coord1)
    mask = sep.deg < thresh_deg
    return idx1[mask], np.where(mask)[0]


def match_stars2(ra_gal, dec_gal, ra_star, dec_star, thresh=0.0002):
    """Add docstring.

    ...

    """
    gal_coord = coords.SkyCoord(ra=ra_gal * u.degree, dec=dec_gal * u.degree)
    star_coord = coords.SkyCoord(
        ra=ra_star * u.degree,
        dec=dec_star * u.degree,
    )

    res_coord = coords.match_coordinates_sky(star_coord, gal_coord)

    ind_stars = res_coord[0][np.where(res_coord[1].value < thresh)]

    return ind_stars


def read_param_file(path, verbose=False):
    """Read Param File.
    MKDEBUG TODO: Move to cs_util. Also used in sp/create_final_cat.

    Return parameter list read from file.

    Parameters
    ----------
    path: str
        input file name
    verbose: bool, optional, default=False
        verbose output if True

    Returns
    -------
    list of str
        parameter names

    """
    param_list = []

    if path:
        if verbose:
            print(f"Reading parameter file: {path}")

        with open(path) as f:
            for line in f:
                if line.startswith("#"):
                    continue
                entry = line.rstrip()
                if not entry or entry == "":
                    continue
                param_list.append(entry)

    if verbose:
        if len(param_list) > 0:
            print(f"Read {len(param_list)} columns", end="")
        else:
            print("No parameters read", end="")
        print(" into merged catalogue")

    param_list_unique = list(set(param_list))

    if verbose:
        n = len(param_list) - len(param_list_unique)
        if n > 1:
            print("Removed {n} duplicate entries")

    return param_list_unique


def get_maked_col(dat, col, mask):
    """Get Masked Col.

    Retrieve a specific column from the data with a mask.

    Parameters
    ----------
    dat: dict
        Input data
    col: str
        Key of the column to be returned
    mask: array-like
        Boolean mask used for selection

    Returns
    -------
    array-like
        Requested column from the data, filtered by the mask.

    """

    return dat[col][mask]


def get_col(dat, col, m_sel=None, m_flg=None):
    """Get Col.

    Retrieve a specific column from the data with optional selection and flag masks.

    Parameters
    ----------
    dat: dict
        Input data
    col: str
        Key of the column to be returned
    m_sel: array-like, optional
        Boolean mask used for selection. If specified, m_flg must also be specified;
        default is ``None``
    m_flg: array-like, optional
        Boolean mask used as a flag. If specified, m_sel must also be specified.
        default is ``None``

    Returns
    -------
    array-like
        Requested column from the data, optionally filtered by the selection and flag masks.

    See Also
    --------
        get_maked_col : More efficient if masks have been combined beforehand.

    Raises
    ------
    ValueError
        If only one of m_sel or m_flg is specified without the other.
    """

    if bool(m_sel is None) != bool(m_flg is None):
        raise ValueError("Specify both or none of selection and flag masks")

    if m_sel is None and m_flg is None:
        return dat[col][:]
    else:
        return dat[col][m_sel][m_flg]
        # The following does not work
        # return get_maked_col(dat, col, mask_combined)


def get_snr(sh, dat, m_sel, m_flg):
    """Get SNR.

    Return signal-to-noise ratio.

    Parameters
    ----------
    sh: str
        shape method identified, e.g. "ngmix"
    dat: dict
        Input data
    m_sel: array-like, optional
        Boolean mask used for selection. If specified, m_flg must also be specified;
        default is ``None``
    m_flg: array-like, optional
        Boolean mask used as a flag. If specified, m_sel must also be specified.
        default is ``None``

    Returns
    -------
    array-like
        signal-to-noise ratios

    """
    if sh == "ngmix":
        my_snr = get_col(dat, "NGMIX_FLUX_NOSHEAR", m_sel, m_flg) / get_col(
            dat, "NGMIX_FLUX_ERR_NOSHEAR", m_sel, m_flg
        )
    else:
        raise ValueError(f"Unsupported shape method '{sh}'; only 'ngmix' is supported")

    return my_snr
