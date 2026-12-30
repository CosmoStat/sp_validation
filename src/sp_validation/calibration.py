"""CALIBRATION.

:Name: calibration.py

:Description: Per-object PSF leakage of calibrated shapes. The metacal
    response, weights and additive bias are in :mod:`sp_validation.response`.

:Author: Martin Kilbinger

"""

import numpy as np
import pandas as pd

from . import response


def leakage_trend_basis(snr, size_ratio):
    """Basis of the leakage trend: 1, SNR⁻², SNR⁻³, R and R SNR⁻² as columns."""
    snr = np.asarray(snr, dtype=np.float64)
    size_ratio = np.asarray(size_ratio, dtype=np.float64)
    inv_snr2 = snr**-2
    return np.column_stack(
        [np.ones_like(snr), inv_snr2, inv_snr2 / snr, size_ratio, size_ratio * inv_snr2]
    )


def fit_leakage_trend(snr, size_ratio, alpha, alpha_err):
    """Inverse-variance weighted least-squares fit of ``alpha`` to the trend basis.

    Rows are scaled by ``1 / alpha_err``, so the minimised residuals carry
    weights ``1 / alpha_err**2``. Returns the five basis coefficients.
    """
    scale = 1.0 / np.asarray(alpha_err, dtype=np.float64)
    design = leakage_trend_basis(snr, size_ratio) * scale[:, None]
    target = np.asarray(alpha, dtype=np.float64) * scale
    return np.linalg.lstsq(design, target, rcond=None)[0]


def _eval_leakage_trend(snr, size_ratio, coeffs):
    """Evaluate the 5-term trend polynomial without materialising an (N, 5) matrix."""
    c0, c1, c2, c3, c4 = (float(c) for c in coeffs)
    inv_snr2 = np.asarray(snr, dtype=np.float64) ** -2
    out = inv_snr2 * (c1 + c2 / snr + c4 * size_ratio)
    out += c0
    out += c3 * size_ratio
    return out


def _binned_wls_slope(codes, n_groups, x, y, w, w_sum, n_bin):
    """Closed-form weighted linear regression slope and standard error per bin.

    Matches ``statsmodels.api.WLS(y, add_constant(x), weights=w).fit()`` in
    slope and ``sqrt(cov_params()[1, 1])`` using two-pass centered sums via
    ``np.bincount`` over all bins simultaneously.
    """
    x_bar = np.bincount(codes, weights=w * x, minlength=n_groups) / w_sum
    y_bar = np.bincount(codes, weights=w * y, minlength=n_groups) / w_sum
    dx = x - x_bar[codes]
    dy = y - y_bar[codes]
    w_dx = w * dx
    sxx = np.bincount(codes, weights=w_dx * dx, minlength=n_groups)
    sxy = np.bincount(codes, weights=w_dx * dy, minlength=n_groups)
    del w_dx
    if not np.all(sxx > 0):
        raise RuntimeError("Linear regression fit for PSF leakage failed")
    slope = sxy / sxx
    resid = dy - slope[codes] * dx
    del dx, dy
    rss = np.bincount(codes, weights=w * resid * resid, minlength=n_groups)
    del resid
    dof = n_bin - 2
    if not np.all(dof > 0):
        raise RuntimeError("Linear regression fit for PSF leakage failed")
    slope_err = np.sqrt((rss / dof) / sxx)
    return slope, slope_err


def get_alpha_leakage_per_object(cat_gal, num_bins, weight_type="des"):
    """
    Compute the leakage per object (Li et al. 2024)
    Return an array of leakage coefficients obtained by binning in
    SNR and size.

    Parameters
    ----------
    cat_gal : dict
        A catalog of galaxies containing galaxy ellipticity, PSF ellipticity,
        SNR and size of the galaxy and the PSF.
    num_bins : int
        Number of quantile bins along each of size ratio and SNR.
    weight_type : {'des', 'iv'}, optional
        Weight column prefix (``w_<weight_type>``).

    Returns
    -------
    alpha_1 : np.ndarray
        Per-object PSF leakage coefficient for the first ellipticity component.
    alpha_2 : np.ndarray
        Per-object PSF leakage coefficient for the second ellipticity component.
    """
    assert weight_type in ["des", "iv"], "weight_type must be either 'des' or 'iv'"
    t_psf = response.psf_area(cat_gal, "ns")
    t_gal = np.asarray(cat_gal["NGMIX_T_NOSHEAR"])
    size_ratio = np.asarray(t_psf / (t_gal + t_psf), dtype=np.float64)
    snr = np.asarray(cat_gal["snr"], dtype=np.float64)
    w = np.asarray(cat_gal[f"w_{weight_type}"], dtype=np.float64)
    e1 = np.asarray(cat_gal["e1"], dtype=np.float64)
    e2 = np.asarray(cat_gal["e2"], dtype=np.float64)
    e1_psf = np.asarray(cat_gal["e1_PSF"], dtype=np.float64)
    e2_psf = np.asarray(cat_gal["e2_PSF"], dtype=np.float64)

    if not (np.isfinite(size_ratio).all() and np.isfinite(snr).all()):
        raise ValueError("Non-finite size_ratio or snr in PSF leakage calibration")

    n = len(size_ratio)
    bin_r = np.asarray(
        pd.qcut(size_ratio, num_bins, labels=False, retbins=False), dtype=np.intp
    )
    codes = np.empty(n, dtype=np.intp)
    group_offset = 0
    for ibin_r in range(num_bins):
        idx = np.flatnonzero(bin_r == ibin_r)
        if not len(idx):
            continue
        bin_snr = np.asarray(
            pd.qcut(snr[idx], num_bins, labels=False, retbins=False), dtype=np.intp
        )
        n_sub = int(bin_snr.max()) + 1
        codes[idx] = group_offset + bin_snr
        group_offset += n_sub
    del bin_r

    n_groups = group_offset
    n_bin = np.bincount(codes, minlength=n_groups)
    w_sum = np.bincount(codes, weights=w, minlength=n_groups)
    r_mean = np.bincount(codes, weights=w * size_ratio, minlength=n_groups) / w_sum
    snr_mean = np.bincount(codes, weights=w * snr, minlength=n_groups) / w_sum

    # First-round per-bin WLS leakage fits
    alpha_1_bin, alpha_1_err = _binned_wls_slope(
        codes, n_groups, e1_psf, e1, w, w_sum, n_bin
    )
    alpha_2_bin, alpha_2_err = _binned_wls_slope(
        codes, n_groups, e2_psf, e2, w, w_sum, n_bin
    )

    # Remove the general alpha(SNR, R) trend
    poly1 = fit_leakage_trend(snr_mean, r_mean, alpha_1_bin, alpha_1_err)
    poly2 = fit_leakage_trend(snr_mean, r_mean, alpha_2_bin, alpha_2_err)
    alpha_1 = _eval_leakage_trend(snr, size_ratio, poly1)
    alpha_2 = _eval_leakage_trend(snr, size_ratio, poly2)
    del size_ratio, snr

    # Second-round residual per-bin WLS leakage fits
    e1_cor = e1 - alpha_1 * e1_psf
    alpha_1_corr, _ = _binned_wls_slope(
        codes, n_groups, e1_psf, e1_cor, w, w_sum, n_bin
    )
    del e1_cor
    alpha_1 += alpha_1_corr[codes]

    e2_cor = e2 - alpha_2 * e2_psf
    alpha_2_corr, _ = _binned_wls_slope(
        codes, n_groups, e2_psf, e2_cor, w, w_sum, n_bin
    )
    del e2_cor
    alpha_2 += alpha_2_corr[codes]

    return alpha_1, alpha_2
