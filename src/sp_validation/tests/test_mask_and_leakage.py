"""Invariants of mask degrading, NEST mask saving and the PSF-leakage fit.

Each test draws its inputs from a seeded random stream and checks the defining
property of the quantity, so it holds for any valid input, not one example.
"""

import importlib.util
from pathlib import Path

import healpy as hp
import healsparse as hsp
import numpy as np
import pytest

from sp_validation import calibration, catalog_builders

REPO = Path(__file__).resolve().parents[3]
SEEDS = range(5)

_spec = importlib.util.spec_from_file_location(
    "_process_mask", REPO / "workflow" / "scripts" / "process_mask.py"
)
process_mask = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(process_mask)


def _random_coverage(rng, nside_sparse, target_nside):
    """NEST pixels at ``nside_sparse`` partially covering random parent pixels."""
    n_child = (nside_sparse // target_nside) ** 2
    parents = rng.choice(hp.nside2npix(target_nside), size=40, replace=False)
    children = parents[:, None] * n_child + np.arange(n_child)
    keep = rng.random(children.shape) < rng.random((len(parents), 1))
    return children[keep]


def _boolean_map(pixels, nside_sparse):
    mask = hsp.HealSparseMap.make_empty(
        nside_coverage=8, nside_sparse=nside_sparse, dtype=bool
    )
    mask[pixels] = True
    return mask


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize(
    "nside_sparse, target_nside", [(64, 32), (128, 32), (256, 32), (256, 128)]
)
def test_degrade_mask_is_covered_fraction(seed, nside_sparse, target_nside):
    """Each degraded pixel holds its covered-children fraction; area is conserved."""
    rng = np.random.default_rng(seed)
    pixels = _random_coverage(rng, nside_sparse, target_nside)

    degraded = process_mask.degrade_mask(
        _boolean_map(pixels, nside_sparse), target_nside, verbose=False
    )

    n_child = (nside_sparse // target_nside) ** 2
    expected = np.bincount(pixels // n_child, minlength=degraded.size) / n_child
    np.testing.assert_allclose(degraded, expected, atol=1e-7)
    np.testing.assert_allclose(
        process_mask.calculate_effective_area(degraded, target_nside),
        pixels.size * hp.nside2pixarea(nside_sparse, degrees=True),
        rtol=1e-6,
    )


def _centroid_offset_deg(ring_map, lon, lat):
    """Angle between a RING map's weighted centroid and the point (lon, lat)."""
    vec = np.array(hp.pix2vec(hp.get_nside(ring_map), np.arange(ring_map.size)))
    centroid = vec @ ring_map
    return np.degrees(hp.rotator.angdist(centroid, hp.ang2vec(lon, lat, lonlat=True)))


@pytest.mark.parametrize("seed", SEEDS)
def test_saved_mask_reads_back_in_place(tmp_path, seed):
    """A degraded mask saved with defaults reads back right in RING and NEST.

    A random cap is built in NEST, degraded and saved; a default (RING) read
    is the NEST array reordered, and its centroid stays on the cap centre.
    """
    rng = np.random.default_rng(seed)
    lon, lat = rng.uniform(0, 360), np.degrees(np.arcsin(rng.uniform(-1, 1)))
    radius = np.radians(rng.uniform(5, 40))
    nside_sparse, nside = 128, 64
    cap = hp.query_disc(
        nside_sparse, hp.ang2vec(lon, lat, lonlat=True), radius, nest=True
    )
    degraded = process_mask.degrade_mask(
        _boolean_map(cap, nside_sparse), nside, verbose=False
    )

    path = str(tmp_path / "mask.fits")
    process_mask.save_healpix_mask(degraded, path, nside, verbose=False)
    ring = hp.read_map(path)

    np.testing.assert_array_equal(ring, hp.reorder(degraded, n2r=True))
    np.testing.assert_array_equal(hp.read_map(path, nest=True), degraded)
    assert _centroid_offset_deg(ring, lon, lat) < 0.5
    # A NEST array read as RING scatters the cap; the centroid check sees it.
    assert _centroid_offset_deg(degraded, lon, lat) > 0.5


def _trend_problem(rng, n_bins=16):
    snr = rng.uniform(8, 300, n_bins)
    size_ratio = rng.uniform(0.2, 0.8, n_bins)
    alpha_err = 10 ** rng.uniform(-3, -1, n_bins)
    beta = rng.normal(0, [0.02, 50, 500, 0.1, 50])
    alpha = (
        calibration.leakage_trend_basis(snr, size_ratio) @ beta
        + 0.05 * size_ratio**2
        + rng.normal(0, alpha_err)
    )
    return snr, size_ratio, alpha, alpha_err


def _weighted_residual_cosines(snr, size_ratio, alpha, alpha_err, coeffs):
    """Cosine between the residual and each basis column, both scaled by 1/err."""
    basis = calibration.leakage_trend_basis(snr, size_ratio) / alpha_err[:, None]
    resid = alpha / alpha_err - basis @ coeffs
    return (basis.T @ resid) / (np.linalg.norm(basis, axis=0) * np.linalg.norm(resid))


@pytest.mark.parametrize("seed", range(20))
def test_leakage_trend_is_inverse_variance_least_squares(seed):
    """The trend fit solves the 1/err² normal equations, and only those.

    Its 1/err-scaled residual is orthogonal to every scaled basis column; the
    fit is unchanged by rescaling all errors; 1/err⁴ weights fail the test.
    """
    snr, size_ratio, alpha, alpha_err = _trend_problem(np.random.default_rng(seed))
    coeffs = calibration.fit_leakage_trend(snr, size_ratio, alpha, alpha_err)

    cosines = _weighted_residual_cosines(snr, size_ratio, alpha, alpha_err, coeffs)
    assert np.max(np.abs(cosines)) < 1e-8

    rescaled = calibration.fit_leakage_trend(snr, size_ratio, alpha, 7.3 * alpha_err)
    basis = calibration.leakage_trend_basis(snr, size_ratio)
    np.testing.assert_allclose(basis @ rescaled, basis @ coeffs, rtol=1e-9)

    over_weighted = calibration.fit_leakage_trend(snr, size_ratio, alpha, alpha_err**2)
    cosines = _weighted_residual_cosines(
        snr, size_ratio, alpha, alpha_err, over_weighted
    )
    assert np.max(np.abs(cosines)) > 1e-4


def _leaky_catalogue(rng, alpha_1, alpha_2, n=4800):
    e_psf = rng.normal(0, 0.03, (2, n))
    cat_gal = {
        "w_des": rng.uniform(0.5, 1.5, n),
        "snr": rng.uniform(10, 100, n),
        "NGMIX_T_NOSHEAR": rng.uniform(0.1, 2.0, n),
        "NGMIX_T_PSF_RECONV_NOSHEAR": np.full(n, 0.3),
    }
    e = (
        alpha_1 * e_psf[0] + rng.normal(0, 5e-4, n),
        alpha_2 * e_psf[1] + rng.normal(0, 5e-4, n),
    )
    return cat_gal, e, {"e1_PSF": e_psf[0], "e2_PSF": e_psf[1]}


@pytest.mark.parametrize("seed", range(3))
def test_compute_psf_leakage_recovers_injected_alpha(seed):
    """A constant leakage injected into the shapes comes back on average.

    Single objects scatter more, most at the low-SNR edge of the lowest bin,
    where the SNR⁻² and SNR⁻³ trend terms extrapolate.
    """
    rng = np.random.default_rng(seed)
    alpha_true = rng.uniform(-0.05, 0.05, 2)
    cat_gal, e, dat = _leaky_catalogue(rng, *alpha_true)

    alphas = catalog_builders.compute_PSF_leakage(
        cat_gal, e, dat, np.arange(len(e[0])), num_bins=4
    )

    for alpha, truth in zip(alphas, alpha_true):
        assert np.all(np.isfinite(alpha))
        assert abs(np.mean(alpha) - truth) < 1e-3
        assert np.median(np.abs(alpha - truth)) < 2e-3


@pytest.mark.parametrize("tied", ["snr", "NGMIX_T_NOSHEAR"])
def test_compute_psf_leakage_raises_on_unbinnable_catalogue(tied):
    """A catalogue that cannot be binned raises instead of returning a sentinel."""
    cat_gal, e, dat = _leaky_catalogue(np.random.default_rng(0), 0.01, 0.01, n=400)
    cat_gal[tied] = np.full(400, cat_gal[tied][0])

    with pytest.raises(ValueError, match="Bin edges must be unique"):
        catalog_builders.compute_PSF_leakage(cat_gal, e, dat, np.arange(400))


def test_binned_wls_slope_matches_statsmodels_exactly():
    """Vectorized closed-form WLS matches statsmodels.WLS in slope and std err."""
    import statsmodels.api as sm

    rng = np.random.default_rng(7)
    n = 6000
    n_groups = 12
    codes = rng.integers(0, n_groups, size=n)
    x = rng.normal(0.0, 0.04, size=n)
    w = rng.uniform(0.5, 5.0, size=n)
    true_slopes = rng.uniform(-0.1, 0.1, size=n_groups)
    y = rng.normal(0.0, 0.01, size=n) + true_slopes[codes] * x + 0.005 * codes

    n_bin = np.bincount(codes, minlength=n_groups)
    w_sum = np.bincount(codes, weights=w, minlength=n_groups)
    slopes, errs = calibration._binned_wls_slope(codes, n_groups, x, y, w, w_sum, n_bin)

    for g in range(n_groups):
        m = codes == g
        res = sm.WLS(y[m], sm.add_constant(x[m]), weights=w[m]).fit()
        np.testing.assert_allclose(slopes[g], res.params[1], rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(
            errs[g], np.sqrt(res.cov_params()[1, 1]), rtol=1e-12, atol=1e-14
        )


def test_get_alpha_leakage_rejects_nonfinite_inputs():
    """Non-finite SNR or size_ratio raises instead of silently returning NaN."""
    cat_gal, e, dat = _leaky_catalogue(np.random.default_rng(1), 0.02, -0.01, n=800)
    cat = {**cat_gal, "e1": e[0], "e2": e[1], **dat}
    cat["snr"] = cat["snr"].copy()
    cat["snr"][5] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        calibration.get_alpha_leakage_per_object(cat, num_bins=4)
