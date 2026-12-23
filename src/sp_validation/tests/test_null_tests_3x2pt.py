"""The 3x2pt null tests: calibrated where there is nothing, alarmed where a
systematic is planted."""

import json

import numpy as np
import pytest

from sp_validation import null_tests_3x2pt as nt
from sp_validation.cloe.survey import Survey


def _skies(rng, n=60, rows=4, points=12):
    """Correlated noise about a mean that is not zero, as mask leakage leaves."""
    x = rng.standard_normal((n, rows, points))
    return np.cumsum(x, axis=2) * np.geomspace(1, 1e-3, points) + np.arange(points)


def test_p_values_of_correlated_noise_are_uniform():
    rng = np.random.default_rng(1)
    p, *overall = nt.score({"a": _skies(rng), "b": _skies(rng)})
    n = 60
    for q in overall:
        np.testing.assert_allclose(np.sort(q), np.arange(1, n + 1) / n)
    for v in p.values():
        for q in v.values():
            assert q.shape == (n, 5)
            np.testing.assert_allclose(np.sort(q, 0)[:, 0], np.arange(1, n + 1) / n)


@pytest.mark.parametrize("statistic", ["chi2", "mean"])
def test_each_statistic_finds_its_own_failure(statistic):
    """One wild point raises chi2; a small offset of every point, the mean."""
    rng = np.random.default_rng(2)
    x = rng.standard_normal((100, 3, 40))
    if statistic == "chi2":
        x[0, 1, 5] += 15
    else:
        x[0, 1] += 1
    quiet = {f"quiet{i}": rng.standard_normal((100, 3, 40)) for i in range(9)}
    p, _, worst = nt.score({"a": x, **quiet})
    assert p["a"][statistic][0, 1] == pytest.approx(0.01)
    assert p["a"][statistic][0, 0] > 0.015
    assert worst[0] == pytest.approx(0.01)


def _survey(tmp_path):
    record = tmp_path / "survey.json"
    record.write_text(json.dumps({"samples": {"bin1": {}}}))
    return Survey(
        dict(
            sources=dict(survey=str(record)),
            lenses=dict(bias=[1.0]),
            theta=dict(min_arcmin=5.0, max_arcmin=100.0, nbins=4),
        )
    )


def test_planted_systematics_show_in_their_own_test(tmp_path):
    """Lens density and shear that follow a property map, and shears that carry a
    tenth of the PSF's, come back with the planted size."""
    hp = pytest.importorskip("healpy")
    pytest.importorskip("treecorr")
    rng = np.random.default_rng(3)
    nside, n = 128, 400_000
    prop = rng.random(hp.nside2npix(nside))

    def cap(n):
        """Uniform over 10 degrees about the pole's opposite."""
        z = np.cos(np.radians(10))
        return 360 * rng.random(n), np.degrees(np.arcsin(z + (1 - z) * rng.random(n)))

    mask = np.zeros(hp.nside2npix(64))
    mask[hp.query_disc(64, [0, 0, 1], np.radians(10))] = 1

    def at(ra, dec):
        return prop[hp.ang2pix(nside, ra, dec, lonlat=True)]

    def psf(ra, dec):
        return 0.05 * np.cos(np.radians(40 * dec)), 0.05 * np.sin(np.radians(40 * dec))

    ra, dec = cap(n)
    keep = rng.random(n) < 0.5 + 0.5 * at(ra, dec)
    lenses = dict(ra=ra[keep], dec=dec[keep])
    lenses |= dict(w=np.ones(keep.sum()), bin=np.zeros(keep.sum(), np.int8))
    ra, dec = cap(n)
    e1, e2 = 0.1 * np.array(psf(ra, dec))
    sources = dict(ra=ra, dec=dec, e1=e1 + 0.01 * at(ra, dec), e2=e2, w=np.ones(n))
    sources |= dict(bin=np.zeros(n, np.int8), blind="none")
    ra, dec = cap(20_000)
    p1, p2 = psf(ra, dec)
    noise = 0.01 * rng.standard_normal((2, len(ra)))
    stars = dict(ra=ra, dec=dec, e1=p1, e2=p2, de1=noise[0], de2=noise[1])

    out = nt.catalogue(
        _survey(tmp_path), sources, lenses, mask, stars, dict(depth=prop), num_threads=4
    )
    density = out["density_against_depth"][0]
    assert np.all(np.diff(density) > 0)
    # density goes as 1 + p, p uniform: the outer tenths have p = 0.05 and 0.95
    np.testing.assert_allclose(density[[0, -1]], [1.05 / 1.5, 1.95 / 1.5], rtol=0.06)
    shear = out["shear_against_depth"]
    np.testing.assert_allclose(shear[0][-1] - shear[0][0], 0.009, rtol=0.1)
    xi = out["shear_x_psf"][0]
    np.testing.assert_allclose(xi[0], 0.1 * 0.05**2, rtol=0.15)
    assert np.all(np.abs(out["shear_x_psf_residual"][0]) < 0.05 * xi[0])
    # the stars' weights enter through their shapes and not through their places
    weighted = dict(stars, w=at(ra, dec) ** 4)
    again = nt.star_tests(_survey(tmp_path), sources, lenses, mask, weighted, 4)
    around = "shear_around_stars"
    np.testing.assert_allclose(again[around], out[around])
    assert not np.allclose(again["shear_x_psf"], out["shear_x_psf"])


def test_halves_matched_in_color_see_the_same_signal(tmp_path):
    """Two color cells at two redshifts, so two shears, and a property that
    prefers one of them: the halves differ until they are matched, and a shear
    bias of one half survives the matching."""
    pytest.importorskip("treecorr")
    rng = np.random.default_rng(6)
    n = 200_000
    ra, dec = 180 + 6 * rng.random(n), 6 * rng.random(n)
    cell = rng.integers(0, 2, n)
    prop = rng.random(n) + 0.5 * cell
    g = (0.01 + 0.02 * cell) * np.array([np.cos(ra * 4), np.sin(ra * 4)])
    lenses = dict(ra=ra[:2000], dec=dec[:2000], w=np.ones(2000))
    lenses["bin"] = np.zeros(2000, np.int8)
    randoms = dict(ra=180 + 6 * rng.random(9000), dec=6 * rng.random(9000))
    survey = _survey(tmp_path)

    def split(cells, bias=0.0):
        high = 1 + bias * (prop > np.median(prop))
        sources = dict(ra=ra, dec=dec, e1=g[0] * high, e2=g[1] * high, w=np.ones(n))
        sources |= dict(bin=np.zeros(n, np.int8), blind="none")
        table = dict(size=prop, **cells)
        out = nt.split_tests(survey, sources, lenses, randoms, None, table, 4)
        assert out["split_by_size_lensing"].shape == (1, 4)
        return out["split_by_size_shear"][0, 0]

    with pytest.raises(ValueError, match="color cells"):
        split({})
    with pytest.raises(ValueError, match="size_calibration"):
        named = dict(bin=np.zeros(n, np.int8), blind="A", w=np.ones(n))
        nt.split_tests(
            survey, named, lenses, randoms, None, dict(size=prop, cell=cell), 4, "A"
        )
    alone, matched = split(dict(cell=0 * cell)), split(dict(cell=cell))
    assert abs(alone) > 1e-4 and abs(matched) < 0.05 * abs(alone)
    signal = 0.02**2  # both halves hold the two cells equally
    np.testing.assert_allclose(split(dict(cell=cell), 0.1) , -0.21 * signal, rtol=0.1)


def _metacal(rng, g=(0.0, 0.0), n=400_000):
    """Toy galaxies under a true shear ``g``, on the five metacal images: a
    response that rises with size, a signal to noise that shear changes, cuts and
    weights on it, and two colors that prefer different sizes."""
    e = 0.25 * rng.standard_normal((2, n))
    size, flux = rng.random(n), 20 * np.exp(0.6 * rng.standard_normal(n))
    cell = (rng.random(n) < 0.3 + 0.4 * size).astype(int)
    out = {k: [] for k in ("g1", "g2", "snr", "w")}
    for d1, d2 in ((0, 0), (0.01, 0), (-0.01, 0), (0, 0.01), (0, -0.01)):
        shape = [(0.5 + 0.4 * size) * (x + y + d) for x, y, d in zip(e, g, (d1, d2))]
        snr = flux * (1 - 0.8 * (shape[0] ** 2 + shape[1] ** 2))
        for k, v in zip(out, (*shape, snr, np.where(snr > 10, 1 + snr / 40, 0))):
            out[k].append(v)
    rows = {k: np.array(v) for k, v in out.items()}
    return dict(rows, cell=cell, bin=np.zeros(n, np.int8), size=size)


@pytest.mark.parametrize("name", ["snr", "size"])
def test_calibrated_halves_return_the_shear(name):
    """The same galaxies under +g and -g: each half's mean shape over its response
    is the shear, though shear moves galaxies between the halves."""
    g, seen, response = 0.02, [], []
    for sign in (1, -1):
        rows = _metacal(np.random.default_rng(7), (sign * g, 0))
        kept = rows["w"][0] > 0
        column = (rows[name][0] if name == "snr" else rows[name])[kept]
        sources = {k: rows[k][kept] for k in ("bin", "cell")} | dict(w=rows["w"][0][kept])
        half, factor = nt.halves(column, sources["w"], sources["bin"], sources["cell"])
        weight = sources["w"] * factor
        shape = rows["g1"][0][kept]
        seen.append([np.average(shape[half == s], weights=weight[half == s]) for s in (0, 1)])
        sums = nt.halves_response(rows, rows[name], sources, column)
        response.append(nt.mean_response(sums)[:, 0])
    shear = np.subtract(*seen) / 2 / np.mean(response, 0)
    np.testing.assert_allclose(shear, g, rtol=0.01)
    selection = np.mean(response, 0) - np.sum(sums["rg"][:, 0, :1] / sums["weight"][:, 0, :1], 1)
    if name == "snr":  # without the selection part the halves would miss
        assert np.abs(selection).max() > 0.02


def test_the_calibration_of_a_half_leaves_a_mocks_shear_alone(tmp_path):
    pytest.importorskip("treecorr")
    rng = np.random.default_rng(8)
    n = 50_000
    ra, dec, prop = 180 + 6 * rng.random(n), 6 * rng.random(n), rng.random(n)
    g = np.float64(0.02) * np.array([np.cos(ra * 4), np.sin(ra * 4)])
    lenses = dict(ra=ra[:2000], dec=dec[:2000], w=np.ones(2000), bin=np.zeros(2000, np.int8))
    randoms = dict(ra=180 + 6 * rng.random(9000), dec=6 * rng.random(9000))
    scale = np.where(prop > np.median(prop), 1.2, 0.9)

    def split(e, **true):
        sources = dict(ra=ra, dec=dec, e1=e[0], e2=e[1], w=np.ones(n), **true)
        sources |= dict(bin=np.zeros(n, np.int8), blind="none")
        table = dict(size=prop, size_calibration=scale, cell=np.zeros(n, int))
        out = nt.split_tests(_survey(tmp_path), sources, lenses, randoms, None, table, 4)
        return out["split_by_size_shear"][0, 0]

    data, mock = split(g / scale), split(g, g1=g[0], g2=g[1])
    assert abs(data) < 0.05 * 0.02**2 and abs(mock) < 0.05 * 0.02**2
    assert abs(split(g)) > 0.4 * 0.02**2
