"""Pseudo-Cl / harmonic-space estimator primitives for cosmology validation.

Stateless shared primitives for the pseudo-Cl (harmonic-space) estimator,
mirroring ``b_modes.py`` and ``rho_tau.py``: the orchestrator mixin in
``sp_validation.cosmo_val.pseudo_cl`` (and analysis scripts directly) call these
free functions. Everything here is pure computation -- NaMaster binning,
weighted galaxy number-density maps, random-rotation noise debiasing, and the
map-/catalog-based pseudo-Cl estimators. Depends on pymaster (NaMaster) and
healpy.

The harmonic geometry the estimators use is fixed by ``nside``: ``lmin = 8``,
``lmax = 2 * nside``, ``b_lmax = lmax - 1``. ``pseudo_cl_geometry`` returns that
triple so the binning and the fields stay in lockstep.
"""

import healpy as hp
import numpy as np
import pymaster as nmt
from scipy.spatial import cKDTree

from . import theory

# Lowest multipole retained by the pseudo-Cl estimators.
LMIN = 8


def _eb_leakage_shape(lmax, cl_ee=None):
    """Reference E-mode spectrum on ``ell = 0..lmax`` for E->B leakage weighting.

    Uses the caller's per-sample ``cl_ee`` when provided, falling back to
    ``(ell + 30)^-1.2`` only when ``cl_ee`` is omitted.
    """
    n_ell = int(lmax) + 1
    if cl_ee is None:
        shape = (np.arange(n_ell, dtype=np.float64) + 30.0) ** -1.2
    else:
        arr = np.asarray(cl_ee, dtype=np.float64)
        if arr.ndim != 1 or len(arr) < n_ell:
            raise ValueError(
                f"cl_ee must be 1D with length >= {n_ell}, got shape {arr.shape}"
            )
        shape = arr[:n_ell].copy()
    shape[:2] = 0.0
    return shape


def harmonic_eb_leakage(coupling_matrix, binning, cl_ee=None):
    """Bandpower E->B mask-leakage ratio ``(B @ M_BE @ C_EE) / (B @ M_EE @ C_EE)``.

    Parameters
    ----------
    coupling_matrix : np.ndarray
        Full NaMaster spin-2×spin-2 mode-coupling matrix from
        ``ws.get_coupling_matrix()``, shape ``(4 * (lmax + 1), 4 * (lmax + 1))``.
    binning : np.ndarray
        Bandpower binning matrix ``B``, shape ``(n_bands, lmax + 1)``.
    cl_ee : array-like or None, optional
        Sample's own E-mode theory spectrum ``C_ell^EE`` on ``0..lmax``. When
        ``None``, falls back to ``(ell + 30)^-1.2``.

    Returns
    -------
    leak : np.ndarray
        Per-band E->B leakage fraction, shape ``(n_bands,)``.
    """
    B = np.asarray(binning, dtype=np.float64)
    lmax = B.shape[1] - 1
    m = np.asarray(coupling_matrix, dtype=np.float64)
    n_comp = m.shape[0] // (lmax + 1)
    if n_comp < 4:
        raise ValueError(
            f"spin-2 coupling matrix expected >= 4 components per ell, got {n_comp}"
        )
    shape = _eb_leakage_shape(lmax, cl_ee)
    kept = B @ m[0::n_comp, 0::n_comp]
    leaked = B @ m[3::n_comp, 0::n_comp] @ shape
    return leaked / (kept @ shape)


def close_pair_white_noise(catalogs, radius_arcsec=5.0):
    """Coupled white-noise power from close galaxy pairs within ``radius_arcsec``.

    A pair closer than ``radius_arcsec`` contributes ``w_i w_j (e1_i e1_j +
    e2_i e2_j) / (8 pi)`` per ordered pair to both coupled ``EE`` and coupled
    ``BB`` across all multipoles (matching NaMaster's catalog shot-noise
    normalization, where each self-pair adds ``w_i^2 |e_i|^2 / (8 pi)``).

    Parameters
    ----------
    catalogs : sequence of (ra, dec, w, e1, e2)
        One 5-tuple per tomographic bin (positions in degrees). A single
        5-tuple of 1D arrays is also accepted and treated as one bin.
    radius_arcsec : float, default=5.0
        Angular pair threshold in arcseconds. Non-positive values return zeros.

    Returns
    -------
    power : np.ndarray
        Symmetric ``(n_bins, n_bins)`` coupled white-noise power matrix.
    """
    if isinstance(catalogs, tuple) and len(catalogs) == 5 and np.ndim(catalogs[0]) == 1:
        bins = [catalogs]
    else:
        bins = list(catalogs)
    n_bins = len(bins)
    if n_bins == 0 or not radius_arcsec or radius_arcsec <= 0:
        return np.zeros((n_bins, n_bins), dtype=np.float64)

    counts = [len(b[0]) for b in bins]
    if sum(counts) < 2:
        return np.zeros((n_bins, n_bins), dtype=np.float64)

    ra, dec, w, e1, e2 = (
        np.concatenate([np.asarray(b[k], dtype=np.float64) for b in bins])
        for k in range(5)
    )
    bin_of = np.repeat(np.arange(n_bins, dtype=np.int64), counts)
    ra_rad = np.radians(ra)
    dec_rad = np.radians(dec)
    cosd = np.cos(dec_rad)
    xyz = np.c_[cosd * np.cos(ra_rad), cosd * np.sin(ra_rad), np.sin(dec_rad)]
    tree = cKDTree(xyz, balanced_tree=False, compact_nodes=False)
    reach = 2.0 * np.sin(np.radians(float(radius_arcsec) / 3600.0) / 2.0)
    pairs = tree.query_pairs(reach, output_type="ndarray")
    if len(pairs) == 0:
        return np.zeros((n_bins, n_bins), dtype=np.float64)
    ii, jj = pairs.T
    prod = w[ii] * w[jj] * (e1[ii] * e1[jj] + e2[ii] * e2[jj])
    total = np.bincount(
        bin_of[ii] * n_bins + bin_of[jj], prod, minlength=n_bins * n_bins
    ).reshape(n_bins, n_bins)
    return (total + total.T) / (8.0 * np.pi)


# ---------------------- Binning utility functions ----------------------
def pseudo_cl_geometry(nside):
    """Return ``(lmin, lmax, b_lmax)`` for the pseudo-Cl estimator at ``nside``.

    ``lmax = 2 * nside`` is the NaMaster band-power ceiling; ``b_lmax = lmax - 1``
    is the field/binning ``lmax``. ``lmin`` is the fixed low-ell floor.
    """
    lmax = 2 * nside
    return LMIN, lmax, lmax - 1


def make_namaster_bin(
    lmin, lmax, b_lmax, binning, *, ell_step=10, n_ell_bins=32, power=0.5
):
    """Build a NaMaster binning object for one of the supported schemes.

    Parameters
    ----------
    lmin, lmax : int
        Multipole range.
    b_lmax : int
        Maximum multipole for the ``NmtBin`` object.
    binning : {'linear', 'logspace', 'powspace'}
        Binning scheme.
    ell_step : int, optional
        Bin width in ell for ``'linear'`` binning.
    n_ell_bins : int, optional
        Number of ell bins for ``'logspace'`` / ``'powspace'`` binning.
    power : float, optional
        Exponent for ``'powspace'`` binning.

    Returns
    -------
    nmt.NmtBin
    """
    ells = np.arange(lmin, lmax + 1)

    if binning == "linear":
        if ell_step is None:
            bins_ell = np.linspace(lmin, lmax + 1, n_ell_bins + 1)
            bpws = np.digitize(ells.astype(float), bins_ell) - 1
            bpws = np.clip(bpws, 0, n_ell_bins - 1)
        else:
            bpws = (ells - lmin) // ell_step
            bpws = np.minimum(bpws, bpws[-1])
        b = nmt.NmtBin(ells=ells, bpws=bpws, lmax=b_lmax)
    elif binning == "logspace":
        # Start geomspace at ell_min_log (>= lmin) to avoid
        # sub-multipole bins at low ell that destabilize the MCM.
        # All ell below ell_min_log go into bin 0 as padding.
        ell_min_log = max(lmin, 50)
        bins_ell = np.geomspace(ell_min_log, lmax, n_ell_bins + 1)
        bpws = np.digitize(ells.astype(float), bins_ell) - 1
        bpws = np.clip(bpws, 0, n_ell_bins - 1)
        b = nmt.NmtBin(ells=ells, bpws=bpws, lmax=b_lmax)
    elif binning == "powspace":
        start = np.power(lmin, power)
        end = np.power(lmax, power)
        bins_ell = np.power(np.linspace(start, end, n_ell_bins + 1), 1 / power)
        bpws = np.digitize(ells.astype(float), bins_ell) - 1
        bpws[0] = 0
        bpws[-1] = n_ell_bins - 1
        b = nmt.NmtBin(ells=ells, bpws=bpws, lmax=b_lmax)
    else:
        raise ValueError(
            f"Unknown binning '{binning}'. "
            "Choose from 'linear', 'logspace', 'powspace'."
        )

    return b


# ---------------------- Map computation utility functions ----------------------
def get_pixels(ra, dec, nside):
    """
    Get the HEALPix pixel indices for given RA and Dec.

    Parameters
    ----------
    ra : np.ndarray
        Right ascension in degrees.
    dec : np.ndarray
        Declination in degrees.
    nside : int
        HEALPix nside parameter.

    Returns
    -------
    unique_pix : np.ndarray
        Sorted unique pixel indices.
    idx : np.ndarray
        First-occurrence indices into the input from ``np.unique``.
    idx_rep : np.ndarray
        Inverse map: pixel-group index for each input object.
    """
    pixels = hp.ang2pix(nside, ra, dec, lonlat=True)

    unique_pix, idx, idx_rep = np.unique(pixels, return_index=True, return_inverse=True)
    return unique_pix, idx, idx_rep


def get_n_gal_map(
    nside, ra, dec, weights=None, unique_pix=None, idx=None, idx_rep=None
):
    """Weighted galaxy number-density HEALPix map plus pixel bookkeeping.

    Bins ``(ra, dec)`` (degrees) onto an ``nside`` HEALPix grid. With
    ``weights=None`` each object counts as 1 (galaxy counts); pass per-object
    ``weights`` for a weight-summed occupancy map.

    Returns
    -------
    n_gal : np.ndarray
        Map of summed weights (or counts) per pixel, shape ``(npix,)``.
    """
    npix = hp.nside2npix(nside)
    if unique_pix is None or idx_rep is None:
        pixels = hp.ang2pix(nside, ra, dec, lonlat=True)
        return np.bincount(pixels, weights=weights, minlength=npix).astype(
            np.float64, copy=False
        )

    n_gal = np.zeros(npix, dtype=np.float64)
    n_gal[unique_pix] = np.bincount(idx_rep, weights=weights)
    return n_gal


def get_shear_map(
    ra, dec, e1, e2, w, nside, unique_pix=None, idx=None, idx_rep=None, n_gal_map=None
):
    """Weighted shear HEALPix maps plus pixel bookkeeping.

    Bins ``(ra, dec)`` (degrees) onto an ``nside`` HEALPix grid. The shear
    components ``(e1, e2)`` are weighted by ``w`` and summed per pixel. If
    ``unique_pix``, ``idx``, and ``idx_rep`` are provided, they are used to
    avoid recomputing the pixel indices.
    If ``n_gal_map`` is provided, it is used to normalize the shear maps by the galaxy density.

    Returns
    -------
    e1_map : np.ndarray
        Weighted sum of E1 per pixel, shape ``(npix,)``.
    e2_map : np.ndarray
        Weighted sum of E2 per pixel, shape ``(npix,)``.
    """
    npix = hp.nside2npix(nside)
    if unique_pix is None or idx_rep is None:
        pixels = hp.ang2pix(nside, ra, dec, lonlat=True)
        if n_gal_map is None:
            n_gal_map = np.bincount(pixels, weights=w, minlength=npix).astype(
                np.float64, copy=False
            )
        e1_map = np.bincount(pixels, weights=e1 * w, minlength=npix)
        e2_map = np.bincount(pixels, weights=e2 * w, minlength=npix)
    else:
        if n_gal_map is None:
            n_gal_map = get_n_gal_map(
                nside,
                ra,
                dec,
                weights=w,
                unique_pix=unique_pix,
                idx=idx,
                idx_rep=idx_rep,
            )
        e1_map = np.zeros(npix, dtype=np.float64)
        e2_map = np.zeros(npix, dtype=np.float64)
        e1_map[unique_pix] = np.bincount(idx_rep, weights=e1 * w)
        e2_map[unique_pix] = np.bincount(idx_rep, weights=e2 * w)

    non_zero = n_gal_map > 0
    e1_map[non_zero] /= n_gal_map[non_zero]
    e2_map[non_zero] /= n_gal_map[non_zero]

    return e1_map, e2_map


def get_variance_map(
    nside, ra, dec, e1, e2, w, unique_pix=None, idx=None, idx_rep=None
):
    """Compute the variance map of the shear components.

    The variance is computed as the weighted variance of the shear components in each pixel.

    Returns
    -------
    variance_map : np.ndarray
        Variance map of the shear components, shape ``(npix,)``.
    """
    npix = hp.nside2npix(nside)
    weights = 0.5 * (e1**2 + e2**2) * w**2
    if unique_pix is None or idx_rep is None:
        pixels = hp.ang2pix(nside, ra, dec, lonlat=True)
        return np.bincount(pixels, weights=weights, minlength=npix)

    variance_map = np.zeros(npix, dtype=np.float64)
    variance_map[unique_pix] = np.bincount(idx_rep, weights=weights)
    return variance_map


def get_noise_bias_analytical(
    ra, dec, e1, e2, w, lmax, nside=1024, unique_pix=None, idx=None, idx_rep=None
):
    """
    Compute the analytical noise bias for shear power spectrum.
    """
    variance_map = get_variance_map(
        nside=nside,
        ra=ra,
        dec=dec,
        e1=e1,
        e2=e2,
        w=w,
        unique_pix=unique_pix,
        idx=idx,
        idx_rep=idx_rep,
    )

    noise_bias = hp.nside2pixarea(nside) * np.mean(variance_map)

    noise_bias_cl = np.zeros((4, lmax))

    noise_bias_cl[0, :] = noise_bias  # EE
    noise_bias_cl[3, :] = noise_bias  # BB

    return noise_bias_cl


def apply_random_rotation(e1, e2, rng=None):
    """Apply a uniform random rotation to ellipticity components.

    Parameters
    ----------
    e1, e2 : np.ndarray
        Ellipticity components.
    rng : np.random.Generator, optional
        Random generator for the rotation angles. Pass a seeded generator
        (e.g. ``np.random.default_rng(seed)``) for reproducible draws; when
        ``None`` a fresh entropy-seeded generator is used (non-reproducible).

    Returns
    -------
    e1_out, e2_out : np.ndarray
        Rotated ellipticity components.
    """
    if rng is None:
        rng = np.random.default_rng()
    dtype = np.result_type(e1, e2, np.float32)
    rot_angle = rng.random(len(e1), dtype=dtype)
    rot_angle *= np.asarray(2.0 * np.pi, dtype=dtype)
    cos_a = np.cos(rot_angle)
    sin_a = np.sin(rot_angle)
    del rot_angle
    e1_out = e1 * cos_a
    e1_out += e2 * sin_a
    e2_out = e2 * cos_a
    e2_out -= e1 * sin_a
    return e1_out, e2_out


def get_noise_realisation(
    ra,
    dec,
    e1,
    e2,
    w,
    nside,
    unique_pix=None,
    idx=None,
    idx_rep=None,
    n_gal_map=None,
    rng=None,
):
    """
    Generate a random noise realisation of the shear maps by applying a random rotation to the ellipticity components.

    Parameters
    ----------
    ra, dec : np.ndarray
        Right ascension and declination of the sources.
    e1, e2 : np.ndarray
        Ellipticity components.
    w : np.ndarray
        Weights of the sources.
    nside : int
        HEALPix resolution.
    unique_pix, idx, idx_rep : np.ndarray, optional
        Pixel indices and bookkeeping arrays. If not provided, they will be computed.
    n_gal_map : np.ndarray, optional
        Galaxy number density map. If not provided, it will be computed.

    Returns
    -------
    noise_map_e1, noise_map_e2 : np.ndarray
        Noise map for ellipticity components.
    """
    # Apply random rotation to the ellipticity components
    e1_rot, e2_rot = apply_random_rotation(e1, e2, rng=rng)

    # Compute the noise maps using the rotated ellipticity components
    noise_map_e1, noise_map_e2 = get_shear_map(
        ra=ra,
        dec=dec,
        e1=e1_rot,
        e2=e2_rot,
        w=w,
        nside=nside,
        unique_pix=unique_pix,
        idx=idx,
        idx_rep=idx_rep,
        n_gal_map=n_gal_map,
    )

    return noise_map_e1, noise_map_e2


def get_noise_bias_from_gaussian_real(
    ra,
    dec,
    e1,
    e2,
    w,
    nside,
    nrandom_cell,
    binning,
    ell_step=10,
    n_ell_bins=32,
    power=0.5,
    unique_pix=None,
    idx=None,
    idx_rep=None,
    n_gal_map=None,
    wsp=None,
    seed=42,
):
    """
    Compute the power spectrum of the noise bias from random realisations.

    Parameters
    ----------
    ra, dec : np.ndarray
        Right ascension and declination of the sources.
    e1, e2 : np.ndarray
        Ellipticity components.
    w : np.ndarray
        Weights of the sources.
    nside : int
        HEALPix resolution.
    nrandom_cell : int
        Number of random cells to use for the noise estimation.
    binning, ell_step, n_ell_bins, power : str, int, int, float
        Binning scheme and parameters.
    unique_pix, idx, idx_rep : np.ndarray, optional
        Pixel indices and bookkeeping arrays. If not provided, they will be computed.
    n_gal_map : np.ndarray, optional
        Galaxy number density map. If not provided, it will be computed.

    Returns
    -------
    noise_bias_cl : np.ndarray
        Power spectrum of the noise bias.
    """
    lmin, lmax, b_lmax = pseudo_cl_geometry(nside)

    b = make_namaster_bin(
        lmin,
        lmax,
        b_lmax,
        binning,
        ell_step=ell_step,
        n_ell_bins=n_ell_bins,
        power=power,
    )

    ell_eff = b.get_effective_ells()
    noise_bias_cl = np.zeros((4, ell_eff.size))

    rng = np.random.default_rng(seed)

    npix = hp.nside2npix(nside)
    use_direct = unique_pix is None or idx_rep is None
    if use_direct:
        pixels = hp.ang2pix(nside, ra, dec, lonlat=True)
        if n_gal_map is None:
            n_gal_map = np.bincount(pixels, weights=w, minlength=npix).astype(
                np.float64, copy=False
            )
    elif n_gal_map is None:
        n_gal_map = get_n_gal_map(
            nside, ra, dec, weights=w, unique_pix=unique_pix, idx=idx, idx_rep=idx_rep
        )

    if wsp is None:
        _, _, wsp = get_field_and_workspace_from_map(b, mask_a=n_gal_map)

    we1 = e1 * w
    we2 = e2 * w
    non_zero = n_gal_map > 0
    inv_n_gal = np.empty(int(np.count_nonzero(non_zero)), dtype=np.float64)
    inv_n_gal[...] = 1.0 / n_gal_map[non_zero]

    for _ in range(nrandom_cell):
        we1_rot, we2_rot = apply_random_rotation(we1, we2, rng=rng)
        if use_direct:
            noise_map_e1 = np.bincount(pixels, weights=we1_rot, minlength=npix)
            noise_map_e2 = np.bincount(pixels, weights=we2_rot, minlength=npix)
        else:
            noise_map_e1 = np.zeros(npix, dtype=np.float64)
            noise_map_e2 = np.zeros(npix, dtype=np.float64)
            noise_map_e1[unique_pix] = np.bincount(idx_rep, weights=we1_rot)
            noise_map_e2[unique_pix] = np.bincount(idx_rep, weights=we2_rot)
        del we1_rot, we2_rot
        noise_map_e1[non_zero] *= inv_n_gal
        noise_map_e2[non_zero] *= inv_n_gal

        field_a, field_b, _ = get_field_and_workspace_from_map(
            b,
            n_gal_map,
            e1_map_a=noise_map_e1,
            e2_map_a=noise_map_e2,
            return_wsp=False,
        )
        del noise_map_e1, noise_map_e2
        _, cl_noise_ = compute_cl_from_field_and_workspace(field_a, field_b, wsp, b)
        noise_bias_cl += cl_noise_

    noise_bias_cl /= nrandom_cell

    return noise_bias_cl


def get_noise_bias(
    ra,
    dec,
    e1,
    e2,
    w,
    nside,
    noise_bias_method,
    binning,
    *,
    ell_step=10,
    n_ell_bins=32,
    power=0.5,
    nrandom_cell=100,
    seed=42,
):
    """
    Compute the noise bias from object positions and ellipticities.

    Parameters
    ----------
    ra, dec : np.ndarray
        Right ascension and declination of the sources.
    e1, e2 : np.ndarray
        Ellipticity components.
    w : np.ndarray
        Weights of the sources.
    nside : int
        HEALPix resolution.
    noise_bias_method : {'randoms', 'analytic'}
        Method used to estimate the noise bias.
    binning : {'linear', 'logspace', 'powspace'}
        Binning scheme.
    ell_step : int, optional
        Bin width in ell for ``'linear'`` binning.
    n_ell_bins : int, optional
        Number of ell bins for ``'logspace'`` / ``'powspace'`` binning.
    power : float, optional
        Exponent for ``'powspace'`` binning.
    nrandom_cell : int, optional
        Number of random cells to use for the noise estimation. (only for the `randoms` method)
    seed : int, optional
        Random seed for reproducibility. (only for the `randoms` method)

    Returns
    -------
    noise_bias_cl : np.ndarray
        Power spectrum of the noise bias.
    """
    if noise_bias_method not in ["randoms", "analytic"]:
        raise ValueError("noise_bias_method must be 'randoms' or 'analytic'")

    lmin, lmax, b_lmax = pseudo_cl_geometry(nside)

    b = make_namaster_bin(
        lmin,
        lmax,
        b_lmax,
        binning,
        ell_step=ell_step,
        n_ell_bins=n_ell_bins,
        power=power,
    )

    if noise_bias_method == "analytic":
        noise_bias_cl = get_noise_bias_analytical(
            ra,
            dec,
            e1,
            e2,
            w,
            lmax,
            nside,
        )

    elif noise_bias_method == "randoms":
        noise_bias_cl = get_noise_bias_from_gaussian_real(
            ra,
            dec,
            e1,
            e2,
            w,
            nside,
            nrandom_cell,
            binning,
            ell_step=ell_step,
            n_ell_bins=n_ell_bins,
            power=power,
            seed=seed,
        )

        noise_bias_cl = b.unbin_cell(noise_bias_cl)
    else:
        raise ValueError(
            f"Invalid noise bias method `{noise_bias_method}`. Must be 'analytic' or 'randoms'."
        )

    return noise_bias_cl


# ---------------------- Cl computation functions ----------------------
def get_field_and_workspace_from_map(
    b,
    mask_a,
    e1_map_a=None,
    e2_map_a=None,
    mask_b=None,
    e1_map_b=None,
    e2_map_b=None,
    pol_factor=-1,
    return_wsp=True,
):
    """Compute a NaMaster field and workspace object from the input maps.

    If the shear maps are None, returns field objects but only the workspace objects is relevant and contains the mixing matrix.
    If the second mask and shear maps (indexed b) are provided, the mixing matrix is computed between the two fields.

    Parameters
    ----------
    b : nmt.NmtBin
        NaMaster binning object.
    mask_a : np.ndarray
        Field mask for the first map.
    e1_map_a : np.ndarray, optional
        E1 map for the first field.
    e2_map_a : np.ndarray, optional
        E2 map for the first field.
    mask_b : np.ndarray, optional
        Field mask for the second map.
    e1_map_b : np.ndarray, optional
        E1 map for the second field.
    e2_map_b : np.ndarray, optional
        E2 map for the second field.
    pol_factor : float, optional
        Polarization factor to apply to the E2 map.
    return_wsp : bool, optional
        If True, return the NaMaster workspace object containing the mixing matrix.

    Returns
    -------
    field_a : nmt.NmtField
        NaMaster field object for the first map.
    field_b : nmt.NmtField
        NaMaster field object for the second map (if provided, same than the first map otherwise).
    wsp : nmt.NmtWorkspace
        NaMaster workspace object containing the mixing matrix.

    """
    nside = hp.npix2nside(len(mask_a))
    lmax = b.lmax
    if e1_map_a is None or e2_map_a is None:
        e1_map_a = np.zeros(hp.nside2npix(nside))
        e2_map_a = np.zeros(hp.nside2npix(nside))

    # Create NaMaster field
    field_a = nmt.NmtField(
        mask=mask_a, maps=[e1_map_a, pol_factor * e2_map_a], lmax=lmax
    )

    if mask_b is not None:
        if e1_map_b is None or e2_map_b is None:
            e1_map_b = np.zeros(hp.nside2npix(nside))
            e2_map_b = np.zeros(hp.nside2npix(nside))

        field_b = nmt.NmtField(
            mask=mask_b, maps=[e1_map_b, pol_factor * e2_map_b], lmax=lmax
        )
    else:
        field_b = field_a

    if return_wsp:
        # Create NaMaster workspace
        wsp = nmt.NmtWorkspace.from_fields(field_a, field_b, b)

        return field_a, field_b, wsp
    else:
        return field_a, field_b, None


def get_field_and_workspace_from_catalog(
    b,
    ra_a,
    dec_a,
    e1_a,
    e2_a,
    w_a,
    ra_b=None,
    dec_b=None,
    e1_b=None,
    e2_b=None,
    w_b=None,
    pol_factor=-1,
    return_wsp=True,
    same_bin=False,
    retain_catalog=False,
):
    """Create a NaMaster field and workspace from the input catalog.

    If the second catalog is provided, the mixing matrix is computed between the two fields.

    Parameters
    ----------
    b : nmt.NmtBin
        NaMaster binning object.
    ra_a : np.ndarray
        Right ascension of sources in the first catalog.
    dec_a : np.ndarray
        Declination of sources in the first catalog.
    e1_a : np.ndarray
        E1 shear component of sources in the first catalog.
    e2_a : np.ndarray
        E2 shear component of sources in the first catalog.
    w_a : np.ndarray
        Weights of sources in the first catalog.
    ra_b : np.ndarray, optional
        Right ascension of sources in the second catalog.
    dec_b : np.ndarray, optional
        Declination of sources in the second catalog.
    e1_b : np.ndarray, optional
        E1 shear component of sources in the second catalog.
    e2_b : np.ndarray, optional
        E2 shear component of sources in the second catalog.
    w_b : np.ndarray, optional
        Weights of sources in the second catalog.
    pol_factor : float, optional
        Polarization factor to apply to the E2 component.
    return_wsp : bool, optional
        If True, return the NaMaster workspace object containing the mixing matrix.

    Returns
    -------
    field_a : nmt.NmtFieldCatalog
        NaMaster field object for the first catalog.
    field_b : nmt.NmtFieldCatalog
        NaMaster field object for the second catalog (if provided, same as the first catalog otherwise).
    wsp : nmt.NmtWorkspace
        NaMaster workspace object containing the mixing matrix.

    """
    lmax = b.lmax
    # Get field for input catalog a
    field_a = nmt.NmtFieldCatalog(
        positions=[ra_a, dec_a],
        weights=w_a,
        field=[e1_a, pol_factor * e2_a],
        lmax=lmax,
        lmax_mask=lmax,
        spin=2,
        lonlat=True,
        retain_catalog=retain_catalog,
    )

    if (
        ra_b is not None
        and dec_b is not None
        and e1_b is not None
        and e2_b is not None
        and w_b is not None
        and not same_bin
    ):
        field_b = nmt.NmtFieldCatalog(
            positions=[ra_b, dec_b],
            weights=w_b,
            field=[e1_b, pol_factor * e2_b],
            lmax=lmax,
            lmax_mask=lmax,
            spin=2,
            lonlat=True,
            retain_catalog=retain_catalog,
        )
    else:
        field_b = field_a

    if return_wsp:
        wsp = nmt.NmtWorkspace.from_fields(field_a, field_b, b)
        return field_a, field_b, wsp
    else:
        return field_a, field_b, None


def compute_cl_from_field_and_workspace(field_a, field_b, wsp, b):
    """Compute the angular power spectrum from the input NaMaster field and workspace

    Parameters
    ----------
    field_a : nmt.NmtField
        NaMaster field object for the first catalog.
    field_b : nmt.NmtField
        NaMaster field object for the second catalog.
    wsp : nmt.NmtWorkspace
        NaMaster workspace object containing the mixing matrix.
    b : nmt.NmtBin
        NaMaster binning object.

    Returns
    -------
    cl_coupled : np.ndarray
        Coupled angular power spectrum.
    cl_decoupled : np.ndarray
        Decoupled angular power spectrum.
    """
    cl_coupled = nmt.compute_coupled_cell(field_a, field_b)
    cl_decoupled = wsp.decouple_cell(cl_coupled)

    return cl_coupled, cl_decoupled


def get_pseudo_cls_map(
    shear_map_a,
    mask_a,
    nside,
    binning,
    *,
    shear_map_b=None,
    mask_b=None,
    pol_factor=-1,
    wsp=None,
    ell_step=10,
    n_ell_bins=32,
    power=0.5,
):
    """Map-based pseudo-Cl for a complex shear map.

    Parameters
    ----------
    shear_map_a : np.ndarray
        Complex shear map (``e1 + 1j * e2``).
    mask_a : np.ndarray
        Field mask (the galaxy number-density map).
    nside : int
        HEALPix resolution; fixes the harmonic geometry.
    binning : str
        Binning scheme passed to :func:`make_namaster_bin`.
    shear_map_b : np.ndarray, optional
        Complex shear map for the second field (``e1 + 1j * e2``).
    mask_b : np.ndarray, optional
        Field mask for the second field (the galaxy number-density map).
    pol_factor : float, optional
        Polarization factor to apply to the E2 component.
    wsp : nmt.NmtWorkspace, optional
        Reuse a coupling workspace; built from the field if ``None``.
    ell_step, n_ell_bins, power : optional
        Binning-scheme parameters forwarded to :func:`make_namaster_bin`.

    Returns
    -------
    ell_eff : np.ndarray
        Effective multipoles of the bandpowers.
    cl_all : np.ndarray
        Decoupled EE/EB/BE/BB spectra, shape ``(4, n_bands)``.
    wsp : nmt.NmtWorkspace
        The coupling workspace (newly built or the one passed in).
    """
    # First do some assertion checks
    if shear_map_b is not None:
        assert mask_b is not None, "mask_b must be provided if shear_map_b is provided"
        assert shear_map_a.shape == shear_map_b.shape, (
            "shear_map_a and shear_map_b must have the same shape"
        )
        assert mask_a.shape == mask_b.shape, (
            "mask_a and mask_b must have the same shape"
        )

    if mask_b is not None:
        assert shear_map_b is not None, (
            "shear_map_b must be provided if mask_b is provided"
        )
        assert shear_map_a.shape == shear_map_b.shape, (
            "shear_map_a and shear_map_b must have the same shape"
        )
        assert mask_a.shape == mask_b.shape, (
            "mask_a and mask_b must have the same shape"
        )

    lmin, lmax, b_lmax = pseudo_cl_geometry(nside)

    b = make_namaster_bin(
        lmin,
        lmax,
        b_lmax,
        binning,
        ell_step=ell_step,
        n_ell_bins=n_ell_bins,
        power=power,
    )
    ell_eff = b.get_effective_ells()

    if wsp is None:
        field_a, field_b, wsp = get_field_and_workspace_from_map(
            b,
            mask_a,
            e1_map_a=shear_map_a.real,
            e2_map_a=shear_map_a.imag,
            mask_b=mask_b,
            e1_map_b=shear_map_b.real if shear_map_b is not None else None,
            e2_map_b=shear_map_b.imag if shear_map_b is not None else None,
            pol_factor=pol_factor,
            return_wsp=True,
        )
    else:
        field_a, field_b, _ = get_field_and_workspace_from_map(
            b,
            mask_a,
            e1_map_a=shear_map_a.real,
            e2_map_a=shear_map_a.imag,
            mask_b=mask_b,
            e1_map_b=shear_map_b.real if shear_map_b is not None else None,
            e2_map_b=shear_map_b.imag if shear_map_b is not None else None,
            pol_factor=pol_factor,
            return_wsp=False,
        )

    cl_coupled, cl_decoupled = compute_cl_from_field_and_workspace(
        field_a, field_b, wsp, b
    )

    return ell_eff, cl_decoupled, wsp


def get_pseudo_cls_catalog(
    catalog,
    params,
    nside,
    binning,
    *,
    tomo_bin_a="all",
    tomo_bin_b="all",
    pol_factor=-1,
    wsp=None,
    ell_step=10,
    n_ell_bins=32,
    power=0.5,
    close_pair_arcsec=None,
):
    """Catalog-based pseudo-Cl via NaMaster's ``NmtFieldCatalog``.

    Parameters
    ----------
    catalog : np.ndarray
        Structured catalog array with the columns named in ``params``.
    params : dict
        Column-name mapping (``ra_col``, ``dec_col``, ``w_col``, ``e1_col``,
        ``e2_col``).
    nside : int
        HEALPix resolution; fixes the harmonic geometry.
    binning : str
        Binning scheme passed to :func:`make_namaster_bin`.
    tomo_bin_a, tomo_bin_b : str or int or None, optional
        Tomographic bin IDs for the two fields.
    pol_factor : int, optional
        Polarization factor to apply to the E2 component.
    wsp : nmt.NmtWorkspace, optional
        Reuse a coupling workspace; built from the field if ``None``.
    ell_step, n_ell_bins, power : optional
        Binning-scheme parameters forwarded to :func:`make_namaster_bin`.
    close_pair_arcsec : float or None, optional
        If positive, subtract the white-noise power of close galaxy pairs within
        this angular separation (arcseconds) from coupled EE and BB before
        decoupling (:func:`close_pair_white_noise`).

    Returns
    -------
    ell_eff : np.ndarray
        Effective multipoles of the bandpowers.
    cl_all : np.ndarray
        Decoupled EE/EB/BE/BB spectra, shape ``(4, n_bands)``.
    wsp : nmt.NmtWorkspace
        The coupling workspace (newly built or the one passed in).
    """
    # First make some assertion checks reagarding the run mode
    assert (tomo_bin_a == "all" and tomo_bin_b == "all") or (
        tomo_bin_a != "all" and tomo_bin_b != "all"
    ), "Both tomo_bin_a and tomo_bin_b must be provided or both must be 'all'"

    lmin, lmax, b_lmax = pseudo_cl_geometry(nside)

    b = make_namaster_bin(
        lmin,
        lmax,
        b_lmax,
        binning,
        ell_step=ell_step,
        n_ell_bins=n_ell_bins,
        power=power,
    )
    ell_eff = b.get_effective_ells()

    is_tomography = tomo_bin_a != "all" and tomo_bin_b != "all"
    if is_tomography:
        assert params["tomo_bin_col"] is not None, (
            "The column of tomographic bin ids is not specified."
        )
        mask_tomo_a = catalog[params["tomo_bin_col"]] == tomo_bin_a
        mask_tomo_b = catalog[params["tomo_bin_col"]] == tomo_bin_b
        catalog_a = catalog[mask_tomo_a]
        catalog_b = catalog[mask_tomo_b]
        same_bin = tomo_bin_a == tomo_bin_b
    else:
        catalog_a = catalog
        catalog_b = catalog
        same_bin = True

    if wsp is None:
        field_a, field_b, wsp = get_field_and_workspace_from_catalog(
            b,
            ra_a=catalog_a[params["ra_col"]],
            dec_a=catalog_a[params["dec_col"]],
            e1_a=catalog_a[params["e1_col"]],
            e2_a=catalog_a[params["e2_col"]],
            w_a=catalog_a[params["w_col"]],
            ra_b=catalog_b[params["ra_col"]],
            dec_b=catalog_b[params["dec_col"]],
            e1_b=catalog_b[params["e1_col"]],
            e2_b=catalog_b[params["e2_col"]],
            w_b=catalog_b[params["w_col"]],
            pol_factor=pol_factor,
            return_wsp=True,
            same_bin=same_bin,
        )
    else:
        field_a, field_b, _ = get_field_and_workspace_from_catalog(
            b,
            ra_a=catalog_a[params["ra_col"]],
            dec_a=catalog_a[params["dec_col"]],
            e1_a=catalog_a[params["e1_col"]],
            e2_a=catalog_a[params["e2_col"]],
            w_a=catalog_a[params["w_col"]],
            ra_b=catalog_b[params["ra_col"]],
            dec_b=catalog_b[params["dec_col"]],
            e1_b=catalog_b[params["e1_col"]],
            e2_b=catalog_b[params["e2_col"]],
            w_b=catalog_b[params["w_col"]],
            pol_factor=pol_factor,
            return_wsp=False,
            same_bin=same_bin,
        )

    cl_coupled = nmt.compute_coupled_cell(field_a, field_b)
    if close_pair_arcsec is not None and close_pair_arcsec > 0:
        cat_a = (
            catalog_a[params["ra_col"]],
            catalog_a[params["dec_col"]],
            catalog_a[params["w_col"]],
            catalog_a[params["e1_col"]],
            catalog_a[params["e2_col"]],
        )
        if same_bin:
            close_power = float(
                close_pair_white_noise([cat_a], radius_arcsec=close_pair_arcsec)[0, 0]
            )
        else:
            cat_b = (
                catalog_b[params["ra_col"]],
                catalog_b[params["dec_col"]],
                catalog_b[params["w_col"]],
                catalog_b[params["e1_col"]],
                catalog_b[params["e2_col"]],
            )
            close_power = float(
                close_pair_white_noise([cat_a, cat_b], radius_arcsec=close_pair_arcsec)[
                    0, 1
                ]
            )
        cl_coupled = cl_coupled.copy()
        cl_coupled[[0, 3], 2:] -= close_power
    cl_decoupled = wsp.decouple_cell(cl_coupled)

    return ell_eff, cl_decoupled, wsp


# ---------------------- Covariance computation functions ----------------------
def get_fiducial_cl(z, dndz, lmax, params=None, backend="camb"):
    """Compute fiducial weak-lensing C_ell from plain cosmology parameters.

    Parameters
    ----------
    z : array-like
        1D redshift grid.
    dndz : array-like
        Redshift distributions of shape ``(n_z,)`` or ``(n_z, n_bins)``.
    lmax : int
        Maximum multipole (computes ``ell = 1..lmax``).
    params : theory.AnalysisCosmology, mapping, or None
        Plain cosmology parameters (defaults to
        :func:`sp_validation.theory.load_analysis_cosmology`).
    backend : {"camb", "ccl"}, default="camb"
        Theory engine forwarded to :func:`sp_validation.theory.c_ell`.
    """
    ell = np.arange(1, lmax + 1)
    return theory.c_ell(params, z, dndz, ell, backend=backend)


def get_pseudo_cl_iNKA_covariance(
    input_cl_a1_b1,
    input_cl_a1_b2,
    input_cl_a2_b1,
    input_cl_a2_b2,
    field_a1,
    field_a2,
    field_b1,
    field_b2,
    wsp_a,
    wsp_b,
    b,
):
    """Compute the iNKA covariance for pseudo-Cl.

    Input spectra include noise for map fields, but signal only for catalogue
    fields: NaMaster constructs the latter's noise and mixed terms directly
    from the retained weighted ellipticities (``retain_catalog=True``).

    Parameters
    ----------
    input_cl_a1_b1 : np.ndarray
        Input Cl for field a1 and b1.
    input_cl_a1_b2 : np.ndarray
        Input Cl for field a1 and b2.
    input_cl_a2_b1 : np.ndarray
        Input Cl for field a2 and b1.
    input_cl_a2_b2 : np.ndarray
        Input Cl for field a2 and b2.
    field_a1 : nmt.NmtField
        NaMaster field object for the first catalog (a1).
    field_a2 : nmt.NmtField
        NaMaster field object for the second catalog (a2).
    field_b1 : nmt.NmtField
        NaMaster field object for the first catalog (b1).
    field_b2 : nmt.NmtField
        NaMaster field object for the second catalog (b2).
    wsp_a : nmt.NmtWorkspace
        NaMaster workspace object containing the mixing matrix for fields a.
    wsp_b : nmt.NmtWorkspace
        NaMaster workspace object containing the mixing matrix for fields b.
    b : nmt.NmtBin
        NaMaster binning object.

    Returns
    -------
    cov_matrix : np.ndarray
        Covariance matrix of the pseudo-Cl, shape ``(n_bins, n_bins)``.
    """
    # Compute the coupling coefficients for the covariance
    cw = nmt.NmtCovarianceWorkspace.from_fields(field_a1, field_a2, field_b1, field_b2)

    # Get actual number of ell bins from binning scheme
    n_ell_actual = b.get_n_bands()

    # Compute the covariance using NaMaster's built-in function
    cov_matrix = nmt.gaussian_covariance(
        cw,
        2,
        2,
        2,
        2,
        input_cl_a1_b1,
        input_cl_a1_b2,
        input_cl_a2_b1,
        input_cl_a2_b2,
        wsp_a,
        wb=wsp_b,
    ).reshape([n_ell_actual, 4, n_ell_actual, 4])

    return cov_matrix


# NaMaster spin-2 × spin-2 spectrum order: EE, EB, BE, BB.
_NMT_EE = 0


def bandpower_window_from_workspace(wsp, nside=None):
    """Bandpower windows of a spin-2×spin-2 workspace, up to its own band limit.

    For HEALPix-map spectra, supply ``nside`` to include the pixel window
    ``pw²(ℓ)`` in the measured spectrum. These windows leave out the power the
    mask brings down from above the band limit; for catalogue spectra,
    :func:`bandpower_window_from_catalog` includes it.

    NaMaster's ``get_bandpower_windows()`` returns a four-index array
    ``(n_cl_out, n_bpw, n_cl_in, n_ell)`` describing how each output bandpower
    is built from the input multipoles across the EE/EB/BE/BB spectra. SACC's
    ``BandpowerWindow`` model (one window per bandpower, shared across the
    stored spectra) needs the per-spectrum *decoupling* window, i.e. the
    diagonal EE←EE block (equal to BB←BB and EB←EB, verified identical).

    Returns
    -------
    window_ells : np.ndarray
        Multipoles the window spans, ``arange(n_ell)`` — the ``ell`` axis of
        ``compute_coupled_cell``.
    window_weights : np.ndarray
        ``W`` of shape ``(n_ell, n_bpw)`` — one column per bandpower, the layout
        :func:`sp_validation.sacc_io.add_pseudo_cl` expects. If ``nside`` is
        given, this includes ``pw²(ℓ)`` on the window's multipole grid.
    """
    bpw = wsp.get_bandpower_windows()  # (n_cl_out, n_bpw, n_cl_in, n_ell)
    diagonal = bpw[_NMT_EE, :, _NMT_EE, :]  # (n_bpw, n_ell)
    window_ells = np.arange(diagonal.shape[1], dtype=float)
    if nside is not None:
        pixwin = hp.pixwin(nside, lmax=diagonal.shape[1] - 1)
        diagonal = diagonal * pixwin**2
    return window_ells, diagonal.T


def bandpower_window_from_catalog(wsp, catalog_a, catalog_b=None):
    """Bandpower windows of catalogue spectra, up to four times their band limit.

    The mask moves shear power between multipoles, so a catalogue's pseudo-Cℓ
    below the band limit of ``wsp`` hold power from above it. The windows are
    the bandpowers ``wsp`` decouples from the pseudo-Cℓ of a unit EE power at
    each multipole, coupled with every mask multipole that links the two. At
    ``nside = 1024`` the two copies of the coupling matrix take 17 GB.

    Parameters
    ----------
    wsp : nmt.NmtWorkspace
        The spin-2×spin-2 workspace that decouples the measured spectra.
    catalog_a, catalog_b : tuple of np.ndarray
        Right ascension and declination in degrees, and weight, of the sources
        in each field. Leave ``catalog_b`` unset for an auto-spectrum.

    Returns
    -------
    window_ells, window_weights : np.ndarray
        As :func:`bandpower_window_from_workspace`.
    """
    n_ell = wsp.wsp.lmax + 1
    lmax = 4 * n_ell - 1

    def mask(ra, dec, w):
        return nmt.NmtFieldCatalog(
            [ra, dec], w, None, lmax=lmax, lmax_mask=lmax + n_ell, spin=2, lonlat=True
        )

    mask_a = mask(*catalog_a)
    mask_b = mask_a if catalog_b is None else mask(*catalog_b)
    # NaMaster needs bandpowers up to lmax here; only the coupling is used.
    bins = nmt.NmtBin.from_lmax_linear(lmax, n_ell)
    wide = nmt.NmtWorkspace.from_fields(mask_a, mask_b, bins)
    coupling = wide.get_coupling_matrix().reshape(lmax + 1, 4, lmax + 1, 4)
    from_ee = coupling[:n_ell, :, :, _NMT_EE].transpose(2, 1, 0)
    weights = np.array([wsp.decouple_cell(cl)[_NMT_EE] for cl in from_ee])
    return np.arange(lmax + 1, dtype=float), weights
