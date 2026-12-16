"""Known answers of the PSF-fit-noise template, without ShapePipe (PSFEx's raw fits)."""

import numpy as np
import pytest

from sp_validation import psf_fit_noise as pfn


def _places(rng, n, ccds):
    return {
        "ccd": rng.choice(ccds, n),
        "x": rng.uniform(1, 2048, n),
        "y": rng.uniform(1, 4612, n),
    }


@pytest.fixture
def exposure():
    rng = np.random.default_rng(1)
    stars = _places(rng, 240, [3, 4, 12, 13])
    stars |= {"snr": rng.uniform(40, 400, 240), "sky": rng.uniform(0, 1, 240)}
    return pfn.Exposure(stars, model_map=None)


def test_covariance_is_that_of_the_drawn_errors(exposure):
    rng = np.random.default_rng(2)
    at = _places(rng, 40, [3, 4])
    cov, _ = exposure.covariance(**at)
    drawn = exposure.draw(**at, rng=rng, size=4000)
    measured = np.einsum("pric,prjc->pij", drawn, drawn) / (2 * 4000)
    scale = np.sqrt(np.einsum("pii,pjj->pij", cov, cov))
    assert np.abs((measured - cov) / scale).max() < 0.06


def test_fit_absorbs_a_smooth_psf():
    """A field much wider than the CCD is a constant on it, which the fit removes."""
    rng = np.random.default_rng(3)
    stars = _places(rng, 60, [4]) | {"snr": np.full(60, 100.0), "sky": np.ones(60)}
    at = _places(rng, 30, [4])
    truth = {"floor": 0.0, "field": {1e6: 1e-4}, "modes": np.ones(6)}
    cov, _ = pfn.Exposure(stars, None, truth).covariance(**at)
    assert np.abs(cov[3]).max() < 1e-8


def test_error_at_the_mean_is_the_noise_over_root_n():
    """Equal stars on a regular grid: the variance averaged over the CCD is six
    modes' worth of one star's, over the number of stars."""
    u = (np.arange(40) + 0.5) / 40
    x, y = (g.ravel() for g in np.meshgrid(u * 2048 + 0.5, u * 4612 + 0.5))
    stars = {"ccd": np.full(1600, 4), "x": x, "y": y, "snr": np.full(1600, 50.0)}
    truth = {"floor": 0.0, "field": {16.0: 0.0}, "modes": np.zeros(6)}
    cov, _ = pfn.Exposure(stars | {"sky": np.ones(1600)}, None, truth).covariance(
        stars["ccd"], x, y
    )
    expected = 6 * (pfn.STAR_NOISE[0] / 50) ** 2 / 1600
    assert np.trace(cov[0]) / 1600 == pytest.approx(expected, rel=1e-6)


def test_pair_sums_over_a_sample_and_by_hand(exposure):
    rng = np.random.default_rng(4)
    n = 1500
    galaxies = _places(rng, n, [3, 4, 12, 20])
    galaxies |= {"w": rng.uniform(0.5, 1, n), "size": rng.uniform(0.3, 3, n)}
    galaxies["bin"] = rng.integers(-1, 2, n)
    edges, kernel = np.array([0.5, 2.0, 8.0]), pfn.Kernel()
    every = pfn.exposure_pairs(exposure, galaxies, edges, 2, kernel, rng, sample=n)

    keep = np.flatnonzero((galaxies["bin"] >= 0) & (galaxies["ccd"] != 20))
    g = {k: v[keep] for k, v in galaxies.items()}
    cov, r = exposure.covariance(g["ccd"], g["x"], g["y"])
    size = kernel.index(g["size"])
    pick = (r > 0.5) & (r < 2.0) & (g["ccd"][:, None] == g["ccd"])
    pick &= (g["bin"][:, None] == 0) & (g["bin"] == 1)
    w = np.outer(g["w"], g["w"])
    assert every[0, 0, 1, 0, 0] == pytest.approx(w[pick].sum())
    by_hand = 2 * (w * cov[3] * kernel("field", size, size))[pick].sum()
    assert every[0, 0, 1, 0, 4] == pytest.approx(by_hand)
    assert not every[:, 1, 0].any()

    some = np.mean(
        [
            pfn.exposure_pairs(exposure, galaxies, edges, 2, kernel, rng, sample=400)
            for _ in range(60)
        ],
        0,
    )
    assert some[0].sum((0, 1)) == pytest.approx(every[0].sum((0, 1)), rel=0.08)


def test_sky_share_recovers_the_noise_budget():
    rng = np.random.default_rng(5)
    mag = rng.uniform(17, 22, 300)
    flux = 10 ** (-0.4 * (mag - 20))
    photons, sky = 1e-4 / flux, 3e-4 / flux**2
    share = pfn.sky_share(mag, 1 / np.sqrt(photons + sky))
    assert share == pytest.approx(sky / (photons + sky), abs=1e-6)
