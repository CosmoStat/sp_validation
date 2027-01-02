"""Known answers of the real-space 3x2pt estimator on planted catalogues."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("treecorr")

from sp_validation import measure_3x2pt as m3  # noqa: E402
from sp_validation.cloe.survey import Survey  # noqa: E402


def _survey(tmp_path, n_lens=1, n_source=1, **measurement):
    record = tmp_path / "survey.json"
    record.write_text(
        json.dumps({"samples": {f"bin{i + 1}": {} for i in range(n_source)}})
    )
    return Survey(
        dict(
            sources=dict(survey=str(record)),
            lenses=dict(bias=[1.0] * n_lens),
            theta=dict(min_arcmin=2.0, max_arcmin=40.0, nbins=5),
            measurement=measurement,
        )
    )


def _uniform(n, side, rng):
    s = np.sin(np.radians(side / 2))
    ra = 180 + side * (rng.random(n) - 0.5)
    return ra, np.degrees(np.arcsin(s * (2 * rng.random(n) - 1)))


def _planted(rng, side=6.0, amplitude=0.05):
    """Isolated lenses with gamma_t = amplitude / theta[arcmin] around each, a
    background that carries it, and galaxies tied to the lenses that do not."""
    grid = np.linspace(-side / 2 + 0.75, side / 2 - 0.75, 4)
    lra, ldec = (x.ravel() for x in np.meshgrid(180 + grid, grid))
    sra, sdec = _uniform(200_000, side, rng)
    near = rng.integers(0, len(lra), 6_000)
    r, phi = 0.3 * rng.random(len(near)), 2 * np.pi * rng.random(len(near))
    tra = lra[near] + r * np.cos(phi) / np.cos(np.radians(ldec[near]))
    tdec = ldec[near] + r * np.sin(phi)
    e = np.zeros((2, len(sra)))
    for a, d in zip(lra, ldec):
        x, y = (sra - a) * np.cos(np.radians(sdec)), sdec - d
        rad = np.hypot(x, y) * 60
        phi = np.arctan2(y, x)
        shear = np.where((rad > 1) & (rad < 42), amplitude / np.maximum(rad, 1), 0)
        e -= shear * np.array([np.cos(2 * phi), -np.sin(2 * phi)])
    ra, dec = np.r_[sra, tra], np.r_[sdec, tdec]
    e = np.c_[e, np.zeros((2, len(near)))]
    n = len(ra)
    sources = dict(
        ra=ra,
        dec=dec,
        e1=e[0],
        e2=e[1],
        w=np.ones(n),
        bin=np.zeros(n, np.int8),
        blind="none",
    )
    k = len(lra)
    lenses = dict(ra=lra, dec=ldec, w=np.ones(k), bin=np.zeros(k, np.int8))
    return sources, lenses


def test_boost_undoes_the_dilution_by_galaxies_tied_to_the_lenses(tmp_path):
    rng = np.random.default_rng(3)
    sources, lenses = _planted(rng)
    ra, dec = _uniform(20_000, 4.5, rng)
    randoms = dict(ra=ra, dec=dec)
    on = m3.measure_real(_survey(tmp_path, boost=True), sources, lenses, randoms)
    off = m3.measure_real(_survey(tmp_path, boost=False), sources, lenses, randoms)
    row = 2  # xi+, xi-, gamma_t, w
    truth = 0.05 / on["theta"][row]
    inner = on["theta"][row] < 15
    assert np.all(on["boost"][0][inner] > 1.15)
    np.testing.assert_allclose(on["values"][row][inner], truth[inner], rtol=0.05)
    assert np.all(off["values"][row][inner] < 0.9 * truth[inner])
    assert np.all(np.abs(on["gammax"][0]) < 0.1 * truth)


def test_mean_shear_of_each_bin_is_removed(tmp_path):
    rng = np.random.default_rng(4)
    ra, dec = _uniform(20_000, 3.0, rng)
    n = len(ra)
    sources = dict(
        ra=ra, dec=dec, e1=np.full(n, 0.01), e2=np.full(n, -0.02),
        w=rng.random(n), bin=np.zeros(n, np.int8), blind="none",
    )  # fmt: skip
    lenses = dict(ra=ra[:0], dec=dec[:0], w=ra[:0], bin=np.zeros(0, np.int8))
    for on, level in ((True, 0.0), (False, 0.01**2 + 0.02**2)):
        sv = _survey(tmp_path, subtract_mean_shear=on)
        out = m3.measure_real(sv, sources, lenses, blocks=[0])
        np.testing.assert_allclose(out["values"][0], level, atol=1e-12)


def test_blocks_and_per_bin_randoms(tmp_path):
    """Rows measured on their own equal the full vector's, and randoms with a
    ``bin`` column serve only their own lens bin."""
    rng = np.random.default_rng(5)
    sv = _survey(tmp_path, n_lens=2, n_source=2)

    def catalogue(n, bins, **extra):
        ra, dec = _uniform(n, 3.0, rng)
        return dict(ra=ra, dec=dec, bin=rng.integers(0, bins, n), **extra)

    n = 8_000
    sources = catalogue(
        n, 2, e1=0.2 * rng.standard_normal(n), e2=0.2 * rng.standard_normal(n),
        w=rng.random(n), blind="none",
    )  # fmt: skip
    lenses = catalogue(1_000, 2, w=rng.random(1_000))
    randoms = catalogue(9_000, 2)
    full = m3.measure_real(sv, sources, lenses, randoms)
    assert np.all(np.isfinite(full["values"]))
    parts = [
        m3.measure_real(sv, sources, lenses, randoms, blocks=[r])["values"]
        for r in range(len(sv.real_blocks))
    ]
    np.testing.assert_allclose(np.nanmax(parts, axis=0), full["values"], rtol=1e-10)
    own = {k: v[randoms["bin"] == 1] for k, v in randoms.items() if k != "bin"}
    last = len(sv.real_blocks) - 1
    alone = m3.measure_real(sv, sources, lenses, own, blocks=[last])["values"][last]
    np.testing.assert_allclose(alone, full["values"][last], rtol=1e-10)


def test_an_unknown_setting_is_refused():
    survey = SimpleNamespace(recipe=dict(measurement=dict(bin_slp=0.1)))
    with pytest.raises(ValueError, match="bin_slp"):
        m3.settings(survey)


def test_jackknife_errors_are_those_of_the_noise(tmp_path):
    """Pure noise, where the pair counts give the errors, and the same vector
    with patches as without."""
    rng = np.random.default_rng(8)
    sv = _survey(tmp_path)

    def catalogue(n, **extra):
        ra, dec = _uniform(n, 8.0, rng)
        return dict(ra=ra, dec=dec, bin=np.zeros(n, np.int8), **extra)

    n = 60_000
    e = 0.2 * rng.standard_normal((2, n))
    sources = catalogue(n, e1=e[0], e2=e[1], w=np.ones(n), blind="none")
    lenses, randoms = catalogue(6_000, w=np.ones(6_000)), catalogue(30_000)
    plain = m3.measure_real(sv, sources, lenses, randoms)
    out = m3.measure_real(sv, sources, lenses, randoms, jackknife=60)
    np.testing.assert_allclose(
        out["values"],
        plain["values"],
        atol=0.5 * np.sqrt(plain["var_noise"].max(1)).max(),
    )
    cov = out["jackknife"]
    assert cov.shape == (4 * 5, 4 * 5)
    ratio = np.diag(cov).reshape(4, 5) / out["var_noise"]
    # w's pair-count variance leaves out the randoms' own noise
    np.testing.assert_allclose(ratio[:3].mean(1), 1, atol=0.25)
    assert 0.7 < ratio[3].mean() < 1.5


def test_close_pairs_leave_no_power(tmp_path):
    """Neighbors with one shape, in one bin and across two, some at the same place,
    add white power to E and B; without them nothing is left."""
    pytest.importorskip("pymaster")
    rng = np.random.default_rng(5)
    record = tmp_path / "survey.json"
    record.write_text(json.dumps({"samples": {"bin1": {}, "bin2": {}}}))
    recipe = dict(
        lmax=600,
        bands=dict(ell_min=50, ell_max=600, n=12),
        sources=dict(survey=str(record)),
        lenses=dict(bias=[]),
    )
    n = 40_000
    ra, dec = _uniform(n, 50.0, rng)
    e = 0.2 * rng.standard_normal((2, n))
    step = np.where(np.arange(n) % 4 == 0, 0, 2 / 3600)
    first, second = rng.integers(0, 2, (2, n))
    sources = dict(
        ra=np.r_[ra, ra],
        dec=np.r_[dec, dec + step],
        e1=np.r_[e[0], e[0]],
        e2=np.r_[e[1], e[1]],
        w=rng.uniform(0.5, 1.5, 2 * n),
        bin=np.r_[first, second],
    )
    out = {}
    for radius in (0, 5):
        sv = Survey(dict(recipe, measurement=dict(close_pair_arcsec=radius)))
        f = {b: m3.source_field(sv, sources, int(b[1]), 1535) for b in ("l0", "l1")}
        norm = [m3.norms(sv, f)[p] for p in sv.pairs]
        close = m3.close_pairs(sv, sources)
        ee = m3.bands(sv, f, norm, close)
        bb = m3.nulls_harmonic(sv, f, norm, np.zeros((3, 12)), close)["BB"]
        noise = [np.sqrt(f[a].Nf * f[b].Nf) / k for (a, b), k in zip(sv.pairs, norm)]
        out[radius] = np.array([ee, bb]).mean(-1) / np.array(noise)
    # half of the pairs fall in one bin or the other: a share <w w'> / <w^2>
    np.testing.assert_allclose(out[0], 0.5 * 12 / 13, atol=0.08)
    np.testing.assert_allclose(out[5], 0, atol=0.08)


def test_unblinding_needs_the_vector_that_was_hidden(monkeypatch):
    """The blind's shift must take the new measurement to the sealed vector: a point
    that moved by more than a thousandth of its error, or is not finite, stops it."""
    import sacc

    from sp_validation import blinding, sacc_io

    def vector(values):
        s = sacc.Sacc()
        s.add_tracer("Misc", "source_0")
        for v in values:
            s.add_data_point("galaxy_shear_cl_ee", ("source_0",) * 2, v, ell=10)
        s.add_covariance(np.eye(len(values)))
        return s

    monkeypatch.setattr(blinding, "conceal", lambda s, _: vector(s.mean + 0.5))
    monkeypatch.setattr(sacc_io, "expect", lambda *_: None)
    toy, sealed = blinding.Blind("toy"), vector([1.5, 2.5])
    m3.expect_sealed(vector([1.0, 2.0]), sealed, toy)
    for values in ([1.0, 2.01], [1.0, np.nan]):
        with pytest.raises(ValueError, match="1 of 2 points"):
            m3.expect_sealed(vector(values), sealed, toy)
    with pytest.raises(ValueError, match="other rows"):
        m3.expect_sealed(vector([1.0]), sealed, toy)
    with pytest.raises(ValueError, match="nothing to unblind"):
        m3.expect_sealed(vector([1.0, 2.0]), sealed, blinding.NONE)


def test_bb_holds_no_signal_that_the_mask_leaks(tmp_path):
    """Pure E shears on a patch with holes: most of the BB that the mask makes of
    them is gone from the null statistics, which are saved in the open."""
    pytest.importorskip("pymaster")
    import healpy as hp

    rng = np.random.default_rng(6)
    record = tmp_path / "survey.json"
    record.write_text(json.dumps({"samples": {"bin1": {}}}))
    sv = Survey(
        dict(
            lmax=500,
            bands=dict(ell_min=20, ell_max=500, n=12),
            sources=dict(survey=str(record)),
            lenses=dict(bias=[]),
        )
    )
    ra, dec = _uniform(300_000, 40.0, rng)
    kept = np.hypot((ra + 1) % 3 - 1.5, (dec + 1) % 3 - 1.5) > 0.6
    ra, dec = ra[kept], dec[kept]
    ell = np.arange(501)
    cl = 1e-4 * (ell + 30.0) ** -1.2 * (ell > 1)
    raw, left = [], []
    for seed in range(6):
        np.random.seed(seed)
        e = hp.synalm(cl, lmax=500)
        q, u = hp.alm2map_spin([e, 0 * e], 1024, 2, 500)
        q, u = (hp.get_interp_val(m, ra, dec, lonlat=True) for m in (q, u))
        sources = dict(ra=ra, dec=dec, e1=-q, e2=u, w=np.ones(len(ra)))
        sources["bin"] = np.zeros(len(ra), np.int8)
        f = {"l0": m3.source_field(sv, sources, 0, 3071)}
        _, norm, leak = m3.windows(sv, f)
        for out, r in ((raw, 0 * leak), (left, leak)):
            out.append(m3.nulls_harmonic(sv, f, norm, r, {})["BB"][0])
    raw, left = np.mean(raw, 0), np.mean(left, 0)
    assert np.all(raw[:6] > 0)
    assert np.abs(left[:6]).sum() < 0.2 * raw[:6].sum()


def test_w_gets_back_what_its_mean_density_takes_out():
    """Weights that set the mean of each half of a cap apart remove the variance of
    each half's mean from w; many skies of a known spectrum say how much."""
    hp = pytest.importorskip("healpy")
    nside, lmax = 64, 128
    ell = np.arange(lmax + 1)
    cl = np.where(ell > 0, 1e-3 / (ell + 5.0), 0)
    ra, dec = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)), lonlat=True)
    mask = ((dec > 40) & (ra < 200)).astype(float)
    half = (dec > 55).astype(int)
    survey = SimpleNamespace(pairs=[("g0", "g0")], lens_regions=half)
    np.random.seed(3)
    skies = [hp.synfast(cl, nside, lmax=lmax) for _ in range(600)]
    for by_region, parts in (
        (False, [mask > 0]),
        (True, [mask * half > 0, mask * (1 - half) > 0]),
    ):
        survey_ = type(
            "S",
            (),
            dict(vars(survey), __getitem__=lambda s, k: dict(region_weights=by_region)),
        )()
        lost = m3.integral_constraint(survey_, mask, cl[None], nside=nside)[0]
        area = sum(p.sum() for p in parts)
        seen = np.mean(
            [sum(p.sum() * x[p].mean() ** 2 for p in parts) / area for x in skies]
        )
        assert lost == pytest.approx(seen, rel=0.15)


def test_lensing_noise_counts_the_lens_weights(tmp_path):
    """The noise variance of gamma_t is the scatter over shape noise when the lenses'
    weights differ, here to 1.9 times what equal weights would give."""
    rng = np.random.default_rng(5)
    survey = _survey(tmp_path)
    (ra, dec), (lra, ldec) = _uniform(20_000, 4.0, rng), _uniform(400, 4.0, rng)
    n, k = len(ra), len(lra)
    lenses = dict(ra=lra, dec=ldec, w=rng.choice([0.1, 3.0], k), bin=np.zeros(k, int))
    randoms = dict(zip(("ra", "dec"), _uniform(4_000, 4.0, rng)))
    row = [i for i, b in enumerate(survey.real_blocks) if b[1] == "gammat"]
    seen, said = [], []
    for _ in range(60):
        e1, e2 = 0.3 * rng.standard_normal((2, n))
        sources = dict(ra=ra, dec=dec, e1=e1, e2=e2, w=np.ones(n))
        sources.update(bin=np.zeros(n, int), blind="none")
        m = m3.measure_real(survey, sources, lenses, randoms, blocks=row)
        seen.append(m["values"][row[0]])
        said.append(m["var_noise"][row[0]])
    # the widest bins, where many lenses share a source, have noise pairs do not count
    ratio = np.var(seen, axis=0) / np.mean(said, axis=0)
    assert np.mean(ratio[:3]) == pytest.approx(1, abs=0.3)


def test_region_weights_handles_unassigned_and_missing_regions():
    """Galaxies in unassigned pixels (region == -1) get weight 1.0 instead of
    indexing the last region, and sub-footprints missing a region stay finite."""
    hp = pytest.importorskip("healpy")
    k, nside = 16, 32
    npix_k, npix = hp.nside2npix(k), hp.nside2npix(nside)
    ra_k, dec_k = hp.pix2ang(k, np.arange(npix_k), lonlat=True)
    # Three regions (0, 1, 2) plus unassigned pixels (-1) at dec < -30
    regions = np.full(npix_k, -1, dtype=int)
    regions[(dec_k >= -30) & (dec_k < 0)] = 0
    regions[(dec_k >= 0) & (dec_k < 30)] = 1
    regions[dec_k >= 30] = 2
    survey = SimpleNamespace(lens_regions=regions)

    # Full mask covering regions 0, 1, 2, plus one galaxy at dec = -60 (region -1)
    ra_n, dec_n = hp.pix2ang(nside, np.arange(npix), lonlat=True)
    mask_full = (dec_n >= -30).astype(float)
    pix0 = np.flatnonzero(regions == 0)
    pix1 = np.flatnonzero(regions == 1)
    pix2 = np.flatnonzero(regions == 2)
    pix_un = np.flatnonzero(regions == -1)
    # Deliberately give region 2 half the density of region 0 so indexing density[-1] would give ~1.5
    sel_pix = np.r_[pix0, pix1, pix2[: len(pix2) // 2], pix_un[:2]]
    ra, dec = hp.pix2ang(k, sel_pix, lonlat=True)
    w = np.ones(len(sel_pix))

    gal, density = m3.region_densities(survey, ra, dec, w, mask_full)
    rw = m3.region_weights(survey, ra, dec, w, mask_full)
    assert np.all(np.isfinite(density))
    assert np.all(np.isfinite(rw))
    assert density[-1] < 0.7  # confirms region 2 differs from 1.0
    np.testing.assert_allclose(rw[gal == -1], 1.0)
    np.testing.assert_allclose(rw[gal >= 0], 1.0 / density[gal[gal >= 0]])

    # Sub-footprint mask missing region 2 entirely (area[2] == 0): no NaN/Inf
    mask_sub = ((dec_n >= -30) & (dec_n < 30)).astype(float)
    sub_pix = np.r_[pix0, pix1[: len(pix1) // 2], pix_un[:2]]
    ra_s, dec_s = hp.pix2ang(k, sub_pix, lonlat=True)
    w_s = np.ones(len(sub_pix))
    gal_s, density_s = m3.region_densities(survey, ra_s, dec_s, w_s, mask_sub)
    rw_s = m3.region_weights(survey, ra_s, dec_s, w_s, mask_sub)
    assert np.all(np.isfinite(density_s))
    assert density_s[2] == pytest.approx(1.0)
    assert np.all(np.isfinite(rw_s))
    np.testing.assert_allclose(rw_s[gal_s == -1], 1.0)
    np.testing.assert_allclose(rw_s[gal_s >= 0], 1.0 / density_s[gal_s[gal_s >= 0]])


def test_real_slop_resolution_and_monotone_floor(tmp_path):
    """NG and RG use their relaxed defaults unless set explicitly, and never run
    tighter than bin_slop / angle_slop on coarse mock recipes."""
    sv_tight = _survey(tmp_path, bin_slop=0.005, angle_slop=0.01)
    _, gg, ng, rg, nn = m3._real_slops(sv_tight)
    assert gg == dict(bin_slop=0.005, angle_slop=0.01)
    assert ng == dict(bin_slop=0.005, angle_slop=0.02)
    assert rg == dict(bin_slop=0.01, angle_slop=0.03)
    assert nn == dict(bin_slop=0.0)

    sv_coarse = _survey(tmp_path, bin_slop=0.1, angle_slop=0.03)
    _, gg, ng, rg, _ = m3._real_slops(sv_coarse)
    assert gg == dict(bin_slop=0.1, angle_slop=0.03)
    assert ng == dict(bin_slop=0.1, angle_slop=0.03)
    assert rg == dict(bin_slop=0.1, angle_slop=0.03)

    sv_explicit = _survey(
        tmp_path,
        bin_slop=0.005,
        angle_slop=0.01,
        bin_slop_rg=0.005,
        angle_slop_ng=0.01,
        angle_slop_rg=0.01,
    )
    _, gg, ng, rg, _ = m3._real_slops(sv_explicit)
    assert gg == ng == rg == dict(bin_slop=0.005, angle_slop=0.01)
    # Coarser caller override relaxes RG too rather than leaving it pinned tighter than NG.
    _, _, ng_ov, rg_ov, _ = m3._real_slops(
        sv_explicit, bin_slop_gg=0.1, bin_slop_ng=0.1
    )
    assert ng_ov["bin_slop"] == 0.1
    assert rg_ov["bin_slop"] == 0.1


def test_cached_fields_and_corr_only_match_uncached_reference(tmp_path):
    """Stage-scoped field caching and corr_only on RG match an uncached
    corr_only=False TreeCorr pass to machine precision across all 3x2pt blocks,
    and caller-provided rand_cat/rr_cache stay reusable across repeated skies."""
    import treecorr

    rng = np.random.default_rng(11)
    sv = _survey(
        tmp_path,
        n_lens=2,
        n_source=2,
        bin_slop=0.005,
        angle_slop=0.01,
        bin_slop_rg=0.005,
        angle_slop_ng=0.01,
        angle_slop_rg=0.01,
    )

    def catalogue(n, bins, **extra):
        ra, dec = _uniform(n, 3.0, rng)
        return dict(ra=ra, dec=dec, bin=rng.integers(0, bins, n), **extra)

    n = 6_000
    sources = catalogue(
        n,
        2,
        e1=0.2 * rng.standard_normal(n),
        e2=0.2 * rng.standard_normal(n),
        w=rng.uniform(0.5, 1.5, n),
        blind="none",
    )
    lenses = catalogue(800, 2, w=rng.uniform(0.5, 1.5, 800))
    r_ra, r_dec = _uniform(5_000, 3.0, rng)
    randoms = dict(ra=r_ra, dec=r_dec, w=rng.uniform(0.5, 1.5, 5_000))

    got = m3.measure_real(sv, sources, lenses, randoms, num_threads=2)

    # Caller-provided rand_cat/rr_cache reused across two consecutive skies
    rand_cat, rr_cache = m3.prepare_real_randoms(sv, randoms, num_threads=2)
    r1 = m3.measure_real(
        sv, sources, lenses, rand_cat=rand_cat, rr_cache=rr_cache, num_threads=2
    )
    r2 = m3.measure_real(
        sv, sources, lenses, rand_cat=rand_cat, rr_cache=rr_cache, num_threads=2
    )
    for k in (
        "values",
        "theta",
        "npairs",
        "weight",
        "var_noise",
        "boost",
        "gammat_random",
    ):
        np.testing.assert_allclose(r1[k], got[k], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(r2[k], got[k], rtol=1e-12, atol=1e-12)

    # Explicit uncached corr_only=False reference for w(theta) and gamma_t(g0, l0)
    kw_nn = m3._binning(sv, 2, bin_slop=0.0)
    kw_ng = m3._binning(sv, 2, bin_slop=0.005, angle_slop=0.01)
    rcat = m3._positions(randoms["ra"], randoms["dec"], randoms["w"])
    l0 = m3._positions(*m3.lens_bin(sv, lenses, 0, None))
    ra, dec, w, g1, g2 = m3.source_bin(sv, sources, 0)
    s0 = treecorr.Catalog(
        ra=ra, dec=dec, g1=g1, g2=g2, w=w, ra_units="deg", dec_units="deg"
    )
    rr = treecorr.NNCorrelation(**kw_nn)
    rr.process(rcat, low_mem=True, corr_only=False)
    dd = treecorr.NNCorrelation(**kw_nn)
    dd.process(l0, low_mem=True, corr_only=False)
    dr = treecorr.NNCorrelation(**kw_nn)
    dr.process(l0, rcat, low_mem=True, corr_only=False)
    w_ref, var_w_ref = dd.calculateXi(rr=rr, dr=dr)
    w_row = next(k for k, b in enumerate(sv.real_blocks) if b[1:] == ("w", "g0", "g0"))
    np.testing.assert_allclose(got["values"][w_row], w_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        got["var_noise"][w_row], var_w_ref, rtol=1e-12, atol=1e-12
    )

    ng = treecorr.NGCorrelation(**kw_ng)
    ng.process(l0, s0, low_mem=True, corr_only=False)
    rg = treecorr.NGCorrelation(**kw_ng)
    rg.process(rcat, s0, low_mem=True, corr_only=False)
    boost_ref = (ng.weight * (rcat.sumw / l0.sumw)) / rg.weight
    gt_ref = boost_ref * ng.xi - rg.xi
    lens_n = np.sum(l0.w**2) / l0.sumw
    rand_n = np.sum(rcat.w**2) / rcat.sumw
    var_gt_ref = boost_ref**2 * lens_n * ng.varxi + rand_n * rg.varxi
    gt_row = next(
        k for k, b in enumerate(sv.real_blocks) if b[1:] == ("gammat", "g0", "l0")
    )
    np.testing.assert_allclose(got["values"][gt_row], gt_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        got["var_noise"][gt_row], var_gt_ref, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(got["gammat_random"][0], rg.xi, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(got["boost"][0], boost_ref, rtol=1e-12, atol=1e-12)
