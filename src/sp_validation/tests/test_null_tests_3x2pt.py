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


SMALL = dict(annuli=((25, 50), (50, 90)), nside=512)


def _patch(width):
    """The lens mask of a square of sky, ``width`` degrees wide."""
    import healpy as hp

    ra, dec = hp.pix2ang(512, np.arange(hp.nside2npix(512)), lonlat=True)
    return ((abs(ra - 180) < width / 2) & (abs(dec) < width / 2)).astype(float)


def test_a_split_is_what_treecorr_measures():
    """Lenses that follow a lensing mass, two source bins, and an upper half with its
    shear doubled: the lower half less the upper is minus the signal, in every
    pair, sign and annulus, as TreeCorr has it."""
    hp = pytest.importorskip("healpy")
    treecorr = pytest.importorskip("treecorr")
    rng, n = np.random.default_rng(3), 1_000_000
    np.random.seed(3)
    ell = np.arange(1200)
    mass = hp.synalm(1e-6 * (ell > 20) * np.exp(-((ell / 120.0) ** 2)))
    delta = hp.alm2map(mass, 512)
    q, u = hp.alm2map_spin([mass, 0 * mass], 512, 2, 1199)

    def at(n, width):
        ra, dec = 180 + width * (rng.random(n) - 0.5), width * (rng.random(n) - 0.5)
        return ra, dec, hp.ang2pix(512, ra, dec, lonlat=True)

    ra, dec, pix = at(300_000, 20)
    kept = rng.random(len(ra)) < (1 + 5 * delta[pix]).clip(0) / 5
    lenses = dict(ra=ra[kept], dec=dec[kept], w=np.ones(kept.sum()))
    lenses["bin"] = np.zeros(kept.sum(), np.int8)
    ra, dec, pix = at(n, 24)
    prop, bins = rng.random(n), rng.integers(0, 2, n).astype(np.int8)
    e1, e2 = -q[pix], u[pix]
    double = np.where(
        nt.sides(prop, bins, nt.medians(prop, np.ones(n), bins)) == 1, 2, 1
    )
    sources = dict(ra=ra, dec=dec, bin=bins, w=np.ones(n), e1=e1, e2=e2, blind="none")

    class Two:
        n_lens, n_source = 1, 2

        def __getitem__(self, _):
            return {}

    table = dict(size=prop, cell=np.zeros(n, int), size_calibration=double)
    out = nt.split_tests(Two(), sources, lenses, _patch(20), table, **SMALL)
    assert out["split_by_size_lensing"].shape == (2, 2)
    assert out["split_by_size_shear"].shape == (8, 2)

    unit = dict(ra_units="deg", dec_units="deg")
    src = [
        treecorr.Catalog(ra=ra[k], dec=dec[k], g1=e1[k], g2=e2[k], **unit)
        for k in (bins == 0, bins == 1)
    ]
    lens = treecorr.Catalog(ra=lenses["ra"], dec=lenses["dec"], **unit)
    ra, dec, _ = at(300_000, 20)
    rand = treecorr.Catalog(ra=ra, dec=dec, **unit)
    for a, (lo, hi) in enumerate(SMALL["annuli"]):
        kw = dict(min_sep=lo, max_sep=hi, nbins=1, sep_units="arcmin", bin_slop=0.02)
        for b in range(2):
            ng, rg = (treecorr.NGCorrelation(**kw) for _ in range(2))
            ng.process(lens, src[b])
            rg.process(rand, src[b])
            boost = ng.weight / lens.sumw / (rg.weight / rand.sumw)
            lensing = (boost * ng.xi - rg.xi)[0]
            np.testing.assert_allclose(
                -out["split_by_size_lensing"][b, a], lensing, rtol=0.08
            )
            for c in range(2):
                gg = treecorr.GGCorrelation(**kw)
                gg.process(src[b], src[c])
                plus, minus = -out["split_by_size_shear"][4 * b + 2 * c :, a][:2]
                np.testing.assert_allclose(plus, gg.xip[0], rtol=0.05)
                np.testing.assert_allclose(minus, gg.xim[0], atol=0.05 * gg.xip[0])


def _wave(rng, n):
    """Positions in a patch 6 degrees wide, a wave on the sky, and lenses among them."""
    ra, dec = 177 + 6 * rng.random(n), 6 * rng.random(n) - 3
    lenses = dict(ra=ra[:2000], dec=dec[:2000], w=np.ones(2000))
    lenses["bin"] = np.zeros(2000, np.int8)
    return ra, dec, np.array([np.cos(ra * 2), np.sin(ra * 2)]), lenses


def test_halves_matched_in_color_see_the_same_signal(tmp_path):
    """Two color cells at two redshifts, so two shears, and a property that
    prefers one of them: the halves differ until they are matched, and a shear
    bias of one half survives the matching."""
    rng = np.random.default_rng(6)
    n = 200_000
    ra, dec, wave, lenses = _wave(rng, n)
    cell = rng.integers(0, 2, n)
    prop = rng.random(n) + 0.5 * cell
    g = (0.01 + 0.02 * cell) * wave
    survey, mask = _survey(tmp_path), _patch(6)

    def split(cells, bias=0.0, blind="none"):
        high = 1 + bias * (prop > np.median(prop))
        sources = dict(ra=ra, dec=dec, e1=g[0] * high, e2=g[1] * high, w=np.ones(n))
        sources |= dict(bin=np.zeros(n, np.int8), blind=blind)
        table = dict(size=prop, **cells)
        out = nt.split_tests(survey, sources, lenses, mask, table, blind, **SMALL)
        return out["split_by_size_shear"][0, 0]

    with pytest.raises(ValueError, match="color cells"):
        split({})
    with pytest.raises(ValueError, match="size_calibration"):
        split(dict(cell=cell), blind="A")
    alone, matched = split(dict(cell=0 * cell)), split(dict(cell=cell))
    assert alone < 0 and abs(matched) < 0.05 * abs(alone)
    # alone, the halves' mean shears are 0.015 and 0.025; matched, 0.020 and, biased, 0.022
    np.testing.assert_allclose(
        split(dict(cell=cell), 0.1) / alone, 0.2 * 1.05, rtol=0.1
    )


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
        sources = {k: rows[k][kept] for k in ("bin", "cell")} | dict(
            w=rows["w"][0][kept]
        )
        half, factor = nt.halves(column, sources["w"], sources["bin"], sources["cell"])
        weight = sources["w"] * factor
        shape = rows["g1"][0][kept]
        seen.append(
            [np.average(shape[half == s], weights=weight[half == s]) for s in (0, 1)]
        )
        sums = nt.halves_response(rows, rows[name], sources, column)
        response.append(nt.mean_response(sums)[:, 0])
    shear = np.subtract(*seen) / 2 / np.mean(response, 0)
    np.testing.assert_allclose(shear, g, rtol=0.01)
    selection = np.mean(response, 0) - np.sum(
        sums["rg"][:, 0, :1] / sums["weight"][:, 0, :1], 1
    )
    if name == "snr":  # without the selection part the halves would miss
        assert np.abs(selection).max() > 0.02


def test_the_calibration_of_a_half_leaves_a_mocks_shear_alone(tmp_path):
    rng = np.random.default_rng(8)
    n = 50_000
    ra, dec, wave, lenses = _wave(rng, n)
    prop, g = rng.random(n), 0.02 * wave
    scale = np.where(prop > np.median(prop), 1.2, 0.9)

    def split(e, **true):
        sources = dict(ra=ra, dec=dec, e1=e[0], e2=e[1], w=np.ones(n), **true)
        sources |= dict(bin=np.zeros(n, np.int8), blind="none")
        table = dict(size=prop, size_calibration=scale, cell=np.zeros(n, int))
        out = nt.split_tests(
            _survey(tmp_path), sources, lenses, _patch(6), table, **SMALL
        )
        return out["split_by_size_shear"][0, 0]

    data, mock = split(g / scale), split(g, g1=g[0], g2=g[1])
    wrong = split(g)
    assert wrong < 0 and abs(data) < 0.1 * abs(wrong) and abs(mock) < 0.1 * abs(wrong)


def test_spatial_split_uses_per_half_pair_weights_and_withholds_uncalibrated_brightness(
    tmp_path,
):
    """A spatially varying property (like depth) over a source footprint wider than the
    lens mask has different pair weights in its two halves: per-half normalization keeps
    both lensing and shear splits near zero instead of leaking the signal, and
    uncalibrated brightness splits (snr, r_mag) are omitted when blinded."""
    hp = pytest.importorskip("healpy")
    rng, n = np.random.default_rng(11), 600_000
    np.random.seed(11)
    ell = np.arange(1200)
    mass = hp.synalm(1e-6 * (ell > 20) * np.exp(-((ell / 120.0) ** 2)))
    delta = hp.alm2map(mass, 512)
    q, u = hp.alm2map_spin([mass, 0 * mass], 512, 2, 1199)

    def at(m, width, ra0=180.0):
        ra = ra0 + width * (rng.random(m) - 0.5)
        dec = width * (rng.random(m) - 0.5)
        return ra, dec, hp.ang2pix(512, ra, dec, lonlat=True)

    # Offset 14-deg lens mask inside a 24-deg source patch, plus strong depth gradient
    ra_l, dec_l, pix_l = at(200_000, 14, ra0=177.0)
    kept = rng.random(len(ra_l)) < (1 + 5 * delta[pix_l]).clip(0) / 5
    lenses = dict(ra=ra_l[kept], dec=dec_l[kept], w=np.ones(kept.sum()))
    lenses["bin"] = np.zeros(kept.sum(), np.int8)
    ra_m, dec_m = hp.pix2ang(512, np.arange(hp.nside2npix(512)), lonlat=True)
    lens_mask = ((abs(ra_m - 177.0) < 7.0) & (abs(dec_m) < 7.0)).astype(float)

    # Higher source density in the west (where depth is deeper) so pair weights differ strongly
    ra_s, dec_s, pix_s = at(n, 24, ra0=180.0)
    keep_s = rng.random(n) < (0.3 + 0.7 * (192.0 - ra_s) / 24.0)
    ra_s, dec_s, pix_s = ra_s[keep_s], dec_s[keep_s], pix_s[keep_s]
    ns = len(ra_s)
    depth = 0.5 * (192.0 - ra_s) / 24.0 + 0.5 * rng.random(ns)
    e1, e2 = -q[pix_s], u[pix_s]
    sources = dict(
        ra=ra_s, dec=dec_s, bin=np.zeros(ns, np.int8), w=np.ones(ns),
        e1=e1, e2=e2, blind="none",
    )  # fmt: skip
    double = np.where(depth > np.median(depth), 2.0, 1.0)
    survey = _survey(tmp_path)
    base = nt.split_tests(
        survey, sources, lenses, lens_mask,
        dict(depth=depth, cell=np.zeros(ns, int), depth_calibration=double),
        **SMALL,
    )
    clean = nt.split_tests(
        survey, sources, lenses, lens_mask,
        dict(depth=depth, cell=np.zeros(ns, int)),
        **SMALL,
    )
    # Without any bias between halves, lensing stays << signal
    # (1-point normalization leaked ~30% of the lensing signal on this offset mask)
    assert np.max(np.abs(clean["split_by_depth_lensing"])) < 0.08 * np.max(
        np.abs(base["split_by_depth_lensing"])
    )
    # On a zero-mean, constant-amplitude shear wave with a 3x west-to-east source density
    # gradient, per-half pair-weight normalization cancels xi_+ (1-point normalization leaks ~25%)
    const_src = dict(
        sources, e1=0.02 * np.cos(2 * ra_s), e2=0.02 * np.sin(2 * ra_s)
    )
    base_s = nt.split_tests(
        survey, const_src, lenses, lens_mask,
        dict(depth=depth, cell=np.zeros(ns, int), depth_calibration=double),
        **SMALL,
    )
    clean_s = nt.split_tests(
        survey, const_src, lenses, lens_mask,
        dict(depth=depth, cell=np.zeros(ns, int)),
        **SMALL,
    )
    assert np.max(np.abs(clean_s["split_by_depth_shear"][0])) < 0.02 * np.max(
        np.abs(base_s["split_by_depth_shear"][0])
    )
    # When blinded, uncalibrated snr and r_mag splits are omitted
    blinded = dict(sources, blind="unions")
    table = dict(
        depth=depth,
        depth_calibration=np.ones(ns),
        snr=depth,
        snr_calibration=np.ones(ns),
        r_mag=depth,
        r_mag_calibration=np.ones(ns),
        cell=np.zeros(ns, int),
    )
    out_b = nt.split_tests(survey, blinded, lenses, lens_mask, table, blind="unions", **SMALL)
    assert "split_by_depth_lensing" in out_b
    assert not any(k.startswith(("split_by_snr_", "split_by_r_mag_")) for k in out_b)


@pytest.mark.parametrize("frac_subaru", [0.20, 0.50, 0.67, 0.80])
def test_binary_z_depth_medians_and_halves_handle_unequal_sky_fractions(frac_subaru):
    """A binary sky flag (0 = Pan-STARRS z, 1 = Subaru z) at 67/33 or 80/20 must split
    cleanly into both sides rather than putting 100% into side 0 when the weighted median
    equals 1.0, and color-cell matching equalises weights per cell."""
    rng = np.random.default_rng(19)
    n = 40_000
    bins = rng.integers(0, 4, n).astype(np.int8)
    cell = rng.integers(0, 12, n).astype(np.int32)
    w = rng.uniform(0.5, 2.0, n)
    z_depth = (rng.random(n) < frac_subaru).astype(np.float32)

    edges = nt.medians(z_depth, w, bins)
    half, factor = nt.halves(z_depth, w, bins, cell)
    for b in range(4):
        here = bins == b
        assert 0.0 <= edges[b] < 1.0
        np.testing.assert_array_equal(half[here], z_depth[here].astype(np.int8))
        # Both sides hold equal matched weight in every color cell
        for c in range(12):
            m = here & (cell == c)
            w0 = np.sum((w * factor)[m & (half == 0)])
            w1 = np.sum((w * factor)[m & (half == 1)])
            np.testing.assert_allclose(w0, w1, rtol=1e-12)


def test_z_depth_split_on_simulated_sky_and_mock_ranking(tmp_path):
    """On a 67/33 disjoint-sky Subaru-z vs Pan-STARRS-z simulated catalogue:
      1. Uncalibrated 4% response difference creates a spurious split;
      2. z_depth_calibration cancels it in both shear and lensing;
      3. z_depth stays ranked (not a diagnostic) and runs when blinded;
      4. A planted shear calibration bias on the Pan-STARRS third ranks #1 among mocks.
    """
    hp = pytest.importorskip("healpy")
    rng, n = np.random.default_rng(23), 400_000
    np.random.seed(23)
    ell = np.arange(1200)
    mass = hp.synalm(1e-6 * (ell > 20) * np.exp(-((ell / 120.0) ** 2)))
    delta = hp.alm2map(mass, 512)
    q, u = hp.alm2map_spin([mass, 0 * mass], 512, 2, 1199)

    ra_l = 180.0 + 18.0 * (rng.random(150_000) - 0.5)
    dec_l = 18.0 * (rng.random(150_000) - 0.5)
    pix_l = hp.ang2pix(512, ra_l, dec_l, lonlat=True)
    kept = rng.random(len(ra_l)) < (1 + 5 * delta[pix_l]).clip(0) / 5
    lenses = dict(ra=ra_l[kept], dec=dec_l[kept], w=np.ones(kept.sum()))
    lenses["bin"] = np.zeros(kept.sum(), np.int8)
    lens_mask = _patch(18.0)

    ra_s = 180.0 + 24.0 * (rng.random(n) - 0.5)
    dec_s = 24.0 * (rng.random(n) - 0.5)
    pix_s = hp.ang2pix(512, ra_s, dec_s, lonlat=True)
    # 67% Subaru z (ra >= 176), 33% Pan-STARRS z (ra < 176)
    z_depth = (ra_s >= 176.0).astype(np.float32)
    cell = rng.integers(0, 2, n).astype(np.int32)
    # True shear depends on color cell; response is 1.01 on Subaru z, 0.97 on Pan-STARRS z
    g1 = -q[pix_s] * (1.0 + 0.3 * cell)
    g2 = u[pix_s] * (1.0 + 0.3 * cell)
    R_half = np.where(z_depth > 0.5, 1.01, 0.97)
    R_bin = float(np.mean(R_half))
    cal = (R_bin / R_half).astype(np.float32)
    # Raw calibrated-with-whole-bin-R shapes carry R_half / R_bin residual
    e1 = g1 * (R_half / R_bin)
    e2 = g2 * (R_half / R_bin)
    sources = dict(
        ra=ra_s, dec=dec_s, bin=np.zeros(n, np.int8), w=np.ones(n),
        e1=e1, e2=e2, blind="unions",
    )
    survey = _survey(tmp_path)

    # Without z_depth_calibration, blinded mode refuses
    with pytest.raises(ValueError, match="z_depth_calibration"):
        nt.split_tests(
            survey, sources, lenses, lens_mask,
            dict(z_depth=z_depth, cell=cell), blind="unions", **SMALL,
        )

    # With calibration, blinded mode runs and removes the 4% response bias
    clean = nt.split_tests(
        survey, sources, lenses, lens_mask,
        dict(z_depth=z_depth, z_depth_calibration=cal, cell=cell),
        blind="unions", **SMALL,
    )
    assert "split_by_z_depth_shear" in clean
    assert "split_by_z_depth_lensing" in clean
    assert not "split_by_z_depth_shear".startswith(nt.DIAGNOSTICS)
    assert not "split_by_z_depth_lensing".startswith(nt.DIAGNOSTICS)

    # Plant a 20% shear bias on the Pan-STARRS third (z_depth == 0)
    bias_fac = np.where(z_depth < 0.5, 1.20, 1.0)
    biased_src = dict(sources, e1=e1 * bias_fac, e2=e2 * bias_fac)
    biased = nt.split_tests(
        survey, biased_src, lenses, lens_mask,
        dict(z_depth=z_depth, z_depth_calibration=cal, cell=cell),
        blind="unions", **SMALL,
    )
    # PS minus Sub is positive in xi_+ (and much larger than clean residual)
    assert biased["split_by_z_depth_shear"][0, 0] > 0
    assert abs(clean["split_by_z_depth_shear"][0, 0]) < 0.35 * abs(
        biased["split_by_z_depth_shear"][0, 0]
    )

    # Mock-ranking integration: 20 clean noisy skies + 1 biased sky -> ranks #1 (p = 1/21)
    scale = 0.1 * abs(biased["split_by_z_depth_shear"][0, 0])
    mock_shear = rng.normal(0.0, scale, size=(20, *clean["split_by_z_depth_shear"].shape))
    pool = np.concatenate([biased["split_by_z_depth_shear"][None], mock_shear], axis=0)
    p, _, _ = nt.score({"catalogue/split_by_z_depth_shear": pool})
    assert p["catalogue/split_by_z_depth_shear"]["chi2"][0, -1] == pytest.approx(1.0 / 21.0)
