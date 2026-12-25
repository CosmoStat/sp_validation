"""Known answer of the 3x2pt catalogue mocks: catalogues drawn from a known sky
and measured by the data's estimator give the windows times the sky's spectra.

A Gaussian sky with known spectra (one lens bin, one source bin, correlated)
is sampled as catalogues by :mod:`sp_validation.mocks.threextwopt` (lenses by
thinning, sources painted on fixed galaxies with random-angle shapes) and
measured by :mod:`sp_validation.measure_3x2pt`, the lenses against a coverage
that is not binary and a density step between two imaging regions that
the estimator's region weights take out. The mean over seeds of each
spectrum's bands must agree with ``op @ C_ell`` within its error, which pins the
sampling, the shear sign and spin factor, the noise bias, the normalisation and
the windows together.
"""

import numpy as np
import pytest

pytest.importorskip("pymaster")
pytest.importorskip("ducc0")

from sp_validation.cloe.survey import Survey  # noqa: E402

NSIDE, LMAX = 32, 64
#: Lens density in the two imaging regions over the mean: a step the mock
#: lenses carry and the estimator's region weights take out.
REGIONS = [0.9, 1.5]


def _survey(tmp_path):
    import healpy as hp

    theta, _ = hp.pix2ang(64, np.arange(hp.nside2npix(64)))
    footprint = (theta < 1.3).astype(float)
    path = tmp_path / "footprint.fits"
    hp.write_map(path, footprint, dtype=np.float32)
    # the lens randoms cover the source footprint at RA < 180, half of it beyond
    rng = np.random.default_rng(2)
    ra = rng.uniform(0, 360, 4_000_000)
    dec = np.degrees(np.arcsin(rng.uniform(-1, 1, ra.size)))
    keep = footprint[hp.ang2pix(64, ra, dec, lonlat=True)] > 0
    keep &= (ra < 180) | (rng.uniform(size=ra.size) < 0.5)
    density = ra.size / (4 * np.pi * (180 / np.pi) ** 2)
    region = (ra[keep] > 270).astype(np.int64)
    np.savez(
        tmp_path / "randoms.npz",
        ra=ra[keep],
        dec=dec[keep],
        region=region,
        density=density,
    )
    sv = Survey(
        dict(
            nside=NSIDE,
            lmax=LMAX,
            bands=dict(ell_min=8, ell_max=60, n=4),
            sources=dict(footprint=str(path)),
            lenses=dict(
                count=4e5,
                area_deg2=41253.0,
                randoms=str(tmp_path / "randoms.npz"),
                coverage=[64, 8],
                bias=[1.0],
                fractions=[1.0],
                regions=[REGIONS],
                region_weights=True,
            ),
            mock=dict(nside=64),
        )
    )
    sv.__dict__["source_survey"] = [dict(n_eff=1.0, sigma_e_per_component=0.25)]
    return sv


def _spectra():
    """C_gg, C_gk, C_kk of a correlated pair, in healpy's row ordering."""
    ell = np.arange(LMAX + 1.0)
    gg = 2e-4 * 30 / (ell + 30)
    kk = 2e-6 * 30 / (ell + 30)
    gk = 0.5 * np.sqrt(gg * kk)
    for c in (gg, gk, kk):
        c[:2] = 0
    return gg, gk, kk


def _check_pair_noise(sv, sources, masks, geometry, noise):
    """The shape noise of xi_+ is that of the galaxies' own pairs: twice the sum of
    v v' over the squared sum of w w', v = w^2 (e1^2 + e2^2) / 2."""
    import treecorr

    from sp_validation.cloe import covariance as cv

    sv = Survey(dict(sv.recipe, theta=dict(min_arcmin=120, max_arcmin=900, nbins=4)))
    sv.__dict__["source_survey"] = [dict(n_eff=1.0, sigma_e_per_component=0.25)]
    w = sources["w"].astype(float)
    v = w**2 * (sources["e1"].astype(float) ** 2 + sources["e2"] ** 2) / 2
    pairs = []
    for x in (v, w):
        nn = treecorr.NNCorrelation(
            min_sep=120, max_sep=900, nbins=4, sep_units="arcmin", bin_slop=0.1
        )
        position = dict(ra_units="deg", dec_units="deg", w=x)
        nn.process(treecorr.Catalog(ra=sources["ra"], dec=sources["dec"], **position))
        pairs.append(nn.weight)
    row = [st for _, st, _, _ in sv.real_blocks].index("xip")
    mine = cv.pair_noise(sv, masks, geometry, noise)[row]
    np.testing.assert_allclose(mine, 2 * pairs[0] / pairs[1] ** 2, rtol=0.01)


def test_catalogue_mock_recovers_its_sky(tmp_path):
    import healpy as hp

    from sp_validation import measure_3x2pt as m3
    from sp_validation.cloe import covariance as cv
    from sp_validation.mocks import threextwopt as g3

    sv = _survey(tmp_path)
    footprint = sv.lens_footprint()
    lens_mask = hp.ud_grade(footprint, sv["mock"]["nside"]).astype(float)
    rng = np.random.default_rng(0)
    ra, dec = g3.uniform_points(hp.read_map(sv["sources"]["footprint"]), 200_000, rng)
    e = 0.25 * rng.standard_normal((2, len(ra)))
    galaxies = dict(
        ra=ra,
        dec=dec,
        e1=e[0].astype(np.float32),
        e2=e[1].astype(np.float32),
        w=rng.uniform(0.5, 1.5, len(ra)).astype(np.float32),
        bin=np.zeros(len(ra), np.int8),
    )
    gg, gk, kk = _spectra()
    nmt_fields = None
    bands = []
    for seed in range(1, 41):
        np.random.seed(seed)
        alms = np.array(hp.synalm([gg, gk, kk], lmax=LMAX, new=False))
        lens, over = g3.lenses(sv, alms, footprint, seed)
        assert over.sum() == 0
        if seed == 1:
            ones = np.ones(len(lens["ra"]))
            _, step = m3.region_densities(sv, lens["ra"], lens["dec"], ones, lens_mask)
            np.testing.assert_allclose(step, REGIONS, rtol=0.05)
        src = g3.sources(sv, alms, galaxies, seed)
        nmt_fields = m3.fields(sv, src, lens, lens_mask)
        if seed == 1:
            op, norm, _ = m3.windows(sv, nmt_fields)
            # the covariance's windows are the estimator's, clustered galaxies or not
            half = rng.uniform(size=len(ra)) < 0.5
            east = half | (np.sin(np.radians(40 * ra)) > 0)
            for keep in (np.ones(len(ra), bool), east):
                part = {k: v[keep] for k, v in src.items() if k != "blind"}
                part["blind"] = src["blind"]
                f = m3.fields(sv, part, lens, lens_mask)
                # maps this coarse miss the clustering, so the positions must hold it
                masks, noise, n, spectra = cv.catalogue_masks(
                    sv, part, lens_mask, coarse=4
                )
                geometry = cv.Geometry(masks, LMAX, spectra)
                measured, expect, _ = m3.windows(sv, f)
                np.testing.assert_allclose([n[p] for p in sv.pairs], expect, rtol=1e-6)
                mine = cv.operators(sv, masks, geometry, n)
                np.testing.assert_allclose(mine, measured, atol=2e-3 * measured.max())
                _check_pair_noise(sv, part, masks, geometry, noise)
        bands.append(m3.bands(sv, nmt_fields, norm, m3.close_pairs(sv, src)))
    bands = np.array(bands)
    spin = g3.spin_factor(LMAX)
    truth = {("g0", "g0"): gg, ("g0", "l0"): spin * gk, ("l0", "l0"): spin**2 * kk}
    for p, pair in enumerate(sv.pairs):
        model = op[p] @ truth[pair]
        mean = bands[:, p].mean(0)
        err = bands[:, p].std(0, ddof=1) / np.sqrt(len(bands))
        pull = (mean - model) / err
        assert np.all(np.abs(pull) < 4), (pair, pull)
        assert np.all(model > 5 * err), (pair, model / err)


def test_shear_is_tangential_around_a_convergence_peak():
    """Painted shear points along e_phi around a peak at the pole (Q < 0)."""
    import healpy as hp

    from sp_validation.mocks.painted import evaluate_alm, shear_alm

    theta, phi = hp.pix2ang(64, np.arange(hp.nside2npix(64)))
    alm = hp.map2alm(np.exp(-(theta**2) / (2 * 0.05**2)), lmax=128)
    ring = (theta > 0.08) & (theta < 0.12)
    e = shear_alm(alm)
    g1, g2 = evaluate_alm(
        np.stack([e, 0 * e]), np.degrees(phi[ring]), 90 - np.degrees(theta[ring])
    )
    assert np.all(g1 < 0)
    assert np.abs(g2).max() < 1e-3 * np.abs(g1).max()


def test_catalogue_shear_is_in_the_data_convention():
    """Around a convergence peak at the pole, painted catalogue shears are
    tangential in the data's convention: e1 > 0 (along RA) on a ring about the
    pole, and e1 = -Q, e2 = U of the HEALPix shear everywhere."""
    import healpy as hp

    from sp_validation import measure_3x2pt as m3
    from sp_validation.mocks import threextwopt as g3
    from sp_validation.mocks.painted import evaluate_alm, shear_alm

    theta, phi = hp.pix2ang(64, np.arange(hp.nside2npix(64)))
    kappa = hp.map2alm(np.exp(-(theta**2) / (2 * 0.05**2)), lmax=128)
    rng = np.random.default_rng(1)
    n = 2000
    ra = rng.uniform(0, 360, n)
    dec = 90 - np.degrees(rng.uniform(0.08, 0.12, n))
    zero = np.zeros(n, np.float32)
    galaxies = dict(
        ra=ra, dec=dec, e1=zero, e2=zero, w=zero + 1, bin=zero.astype(np.int8)
    )
    sv = type("S", (), {"n_source": 1, "fields": ["l0"]})()
    src = g3.sources(sv, kappa[None], galaxies, seed=1)
    assert np.all(src["e1"] > 0)
    e = shear_alm(kappa)
    q, u = evaluate_alm(np.stack([e, 0 * e]), ra, dec)
    np.testing.assert_allclose(
        m3.healpix_shear(src["e1"], src["e2"]), (q, u), atol=1e-6
    )


def _nz_survey(tmp_path):
    """Minimal self-contained Survey (2 lens bins, 2 source bins) for parameter tests."""
    import json

    z = np.linspace(0.01, 2.0, 200)
    lens_nz = np.column_stack(
        [z, np.exp(-((z - 0.35) ** 2) / 0.008), np.exp(-((z - 0.65) ** 2) / 0.010)]
    )
    src_nz = np.column_stack(
        [z, np.exp(-((z - 0.55) ** 2) / 0.015), np.exp(-((z - 0.95) ** 2) / 0.020)]
    )
    lens_path = tmp_path / "lens_nz.txt"
    src_path = tmp_path / "src_nz.txt"
    survey_path = tmp_path / "survey.json"
    np.savetxt(lens_path, lens_nz)
    np.savetxt(src_path, src_nz)
    survey_path.write_text(
        json.dumps(
            {
                "samples": {
                    "bin1": {"n_eff": 1.0, "sigma_e_per_component": 0.25},
                    "bin2": {"n_eff": 1.0, "sigma_e_per_component": 0.25},
                }
            }
        )
    )
    return Survey(
        dict(
            nside=NSIDE,
            lmax=LMAX,
            z_grid=[0.01, 2.0, 0.01],
            cosmology=dict(
                h=0.67,
                omch2=0.12,
                ombh2=0.022,
                n_s=0.965,
                logA=3.044,
                m_nu=0.06,
                HMCode_logT_AGN=7.7,
                A_IA=0.5,
                eta_IA=0.0,
            ),
            probe=dict(ia_z_pivot=0.3),
            sources=dict(nz=str(src_path), survey=str(survey_path)),
            lenses=dict(nz=str(lens_path), bias=[1.2, 1.5], mag_slope=0.4),
        )
    )


def test_survey_at_updates_input_point(tmp_path):
    """Survey.at moves cosmology and per-bin nuisances without mutating the base."""
    sv = _nz_survey(tmp_path)
    base = dict(sv.truth)
    assert base["delta_z_G_0"] == 0.0 and base["m_1"] == 0.0
    assert base["mag_slope_0"] == 0.4 and base["mag_slope_1"] == 0.4

    updates = {
        "h": 0.72,
        "bias_1": 1.8,
        "mag_slope_0": 0.6,
        "delta_z_G_0": 0.03,
        "delta_z_L_1": -0.04,
        "m_0": 0.05,
    }
    moved = sv.at(updates)
    for key, val in updates.items():
        assert moved.truth[key] == pytest.approx(val)
    assert moved.truth["bias_0"] == pytest.approx(base["bias_0"])
    assert moved.truth["mag_slope_1"] == pytest.approx(base["mag_slope_1"])
    assert moved.truth["m_1"] == 0.0
    assert sv.truth == base

    with pytest.raises(ValueError, match="not input parameters"):
        sv.at({"unknown_param": 1.0})


def test_mixing_applies_shifts_and_nuisances(tmp_path):
    """threextwopt.mixing propagates m, bias, mag_slope and NzShiftModel delta_z."""
    pytest.importorskip("camb")

    from dataclasses import replace

    from sp_validation.cloe.systematics import NzShiftModel
    from sp_validation.mocks import threextwopt as g3
    from sp_validation.mocks.lightcone import build_camb_params, build_shells

    sv = _nz_survey(tmp_path)
    cfg = replace(g3.config(sv), znodes=tuple(np.linspace(0.0, 2.05, 22)))
    params = build_camb_params(cfg)
    windows = build_shells(cfg)
    base, zeff = g3.mixing(sv, params, windows)

    # multiplicative shear bias scales source rows by (1 + m) and leaves lenses alone
    m_vals = {"m_0": 0.1, "m_1": -0.05}
    w_m, _ = g3.mixing(sv.at(m_vals), params, windows)
    np.testing.assert_allclose(w_m[:2], base[:2], atol=1e-12)
    np.testing.assert_allclose(w_m[2], 1.1 * base[2], rtol=1e-12)
    np.testing.assert_allclose(w_m[3], 0.95 * base[3], rtol=1e-12)

    # with mag_slope = 0.4 (5s - 2 = 0), lens rows scale purely with bias;
    # raising mag_slope adds positive foreground lensing weight
    w_b, _ = g3.mixing(sv.at({"bias_0": 2.4}), params, windows)
    np.testing.assert_allclose(w_b[0], 2.0 * base[0], rtol=1e-12)
    w_mag, _ = g3.mixing(sv.at({"mag_slope_1": 0.8}), params, windows)
    assert np.all(w_mag[1, zeff < 0.35] > base[1, zeff < 0.35])

    # delta_z shifts each bin's n(z) identically to NzShiftModel and moves mean z
    dz = {"delta_z_G_0": 0.08, "delta_z_L_1": -0.08}
    sv_dz = sv.at(dz)
    w_dz, _ = g3.mixing(sv_dz, params, windows)

    def mean_z(row):
        return float((row @ zeff) / row.sum())

    assert mean_z(w_dz[0]) - mean_z(base[0]) == pytest.approx(0.08, abs=0.015)

    # compare against manually pre-shifted n(z) with delta_z = 0
    shifts = NzShiftModel(sv.fields, {f: (sv.z, n) for f, n in sv.nz.items()}, sv.z)
    manual = sv.at({})
    manual_nz = dict(manual.nz)
    for f, d in (("g0", 0.08), ("l1", -0.08)):
        i = sv.fields.index(f)
        manual_nz[f] = np.asarray(
            shifts.shift_one(shifts.nz[i], shifts.nz_mean[i], d, 1.0)[0]
        )
    manual.__dict__["nz"] = manual_nz
    w_manual, _ = g3.mixing(manual, params, windows)
    np.testing.assert_allclose(w_dz, w_manual, rtol=1e-12, atol=1e-12)


def test_real_space_catalogue_mock_recovers_its_sky(tmp_path):
    """Real-space 3x2pt TreeCorr estimator on catalogue mocks (with a 67% lens
    density step removed by region weights) recovers the annulus-averaged Wigner
    transform of the sky's known spectra in xi_+, xi_-, gamma_t, and w(theta)."""
    pytest.importorskip("treecorr")
    import healpy as hp

    from sp_validation import measure_3x2pt as m3
    from sp_validation.cloe import covariance as cv
    from sp_validation.mocks import threextwopt as g3

    sv = _survey(tmp_path)
    sv.recipe["lenses"]["count"] = 4e4
    sv.recipe["theta"] = dict(min_arcmin=120.0, max_arcmin=600.0, nbins=4)
    sv.recipe["mock"]["randoms_per_lens"] = 4
    footprint = sv.lens_footprint()
    lens_mask = hp.ud_grade(footprint, sv["mock"]["nside"]).astype(float)
    rng = np.random.default_rng(7)
    ra, dec = g3.uniform_points(hp.read_map(sv["sources"]["footprint"]), 25_000, rng)
    e = 0.08 * rng.standard_normal((2, len(ra)))
    galaxies = dict(
        ra=ra,
        dec=dec,
        e1=e[0].astype(np.float32),
        e2=e[1].astype(np.float32),
        w=rng.uniform(0.5, 1.5, len(ra)).astype(np.float32),
        bin=np.zeros(len(ra), np.int8),
    )
    rand = g3.randoms(sv, footprint, seed=0)
    rand_cat, rr_cache = m3.prepare_real_randoms(sv, rand, bin_slop=0.0, num_threads=4)
    gg, gk, kk = _spectra()
    vals = []
    for seed in range(1, 13):
        np.random.seed(seed)
        alms = np.array(hp.synalm([gg, gk, kk], lmax=LMAX, new=False))
        lens, over = g3.lenses(sv, alms, footprint, seed)
        assert over.sum() == 0
        src = g3.sources(sv, alms, galaxies, seed)
        meas = m3.measure_real(
            sv,
            src,
            lens,
            lens_mask=lens_mask,
            bin_slop_gg=0.15,
            bin_slop_ng=0.15,
            bin_slop_nn=0.0,
            num_threads=4,
            rand_cat=rand_cat,
            rr_cache=rr_cache,
        )
        vals.append(meas["values"])
    vals = np.array(vals)  # (12, 4, 4): [xip, xim, gammat, w]
    real_ops = cv.real_space_operators(sv, lmax=LMAX)
    spin = g3.spin_factor(LMAX)
    truth = {("g0", "g0"): gg, ("g0", "l0"): spin * gk, ("l0", "l0"): spin**2 * kk}
    for b_idx, (_, st, a, b) in enumerate(sv.real_blocks):
        model = real_ops[st] @ truth[(a, b)]
        mean = vals[:, b_idx].mean(0)
        err = vals[:, b_idx].std(0, ddof=1) / np.sqrt(len(vals))
        pull = (mean - model) / err
        assert np.all(np.abs(pull) < 4.5), (st, (a, b), pull, mean, model)
        if st in ("xip", "gammat", "w"):
            assert model[0] > 0 and mean[0] > 0, (st, mean, model)


def test_narcissus_3x2pt_sky_recovers_field_spectra(tmp_path):
    """End-to-end narcissus shell_spectra -> gaussian_spectra -> GL sky recovers field_spectra."""
    pytest.importorskip("camb")
    from dataclasses import replace

    import healpy as hp

    from sp_validation.mocks import threextwopt as m3x
    from sp_validation.mocks.lightcone import build_camb_params, build_shells

    sv = _nz_survey(tmp_path)
    sv.recipe["nside"] = 16
    sv.recipe["lmax"] = 32
    sv.recipe["mock"] = dict(nside=16)
    cfg = replace(m3x.config(sv), znodes=tuple(np.linspace(0.0, 2.05, 9)))
    params = build_camb_params(cfg)
    windows = build_shells(cfg)
    mix, zeff = m3x.mixing(sv, params, windows)
    cls = m3x.shell_spectra(cfg, params, windows, zeff)
    gls, realised = m3x.gaussian_spectra(cls, processes=2)
    expected = m3x.field_spectra(sv, realised, mix)

    # Seed determinism
    a1 = m3x.sky(sv, gls, mix, seed=11, gl_oversample=1.5, nthreads=1)
    a2 = m3x.sky(sv, gls, mix, seed=11, gl_oversample=1.5, nthreads=1)
    np.testing.assert_array_equal(a1, a2)

    # Ensemble mean of gg and kk auto spectra matches realised field_spectra
    spin = m3x.spin_factor(sv["lmax"])
    autos = []
    for seed in range(1, 25):
        alms = m3x.sky(sv, gls, mix, seed=seed, gl_oversample=1.5, nthreads=1)
        row = []
        for idx, f in enumerate(sv.fields):
            cl = hp.alm2cl(alms[idx])
            if f[0] == "l":
                cl = cl * spin**2
            row.append(cl)
        autos.append(row)
    mean_auto = np.mean(autos, axis=0)
    sl = slice(10, 33)
    for idx in range(len(sv.fields)):
        ratio = mean_auto[idx, sl].sum() / expected[idx, idx, sl].sum()
        assert abs(ratio - 1.0) < 0.12, (sv.fields[idx], ratio)


def test_clipping_the_lens_density_is_measured(monkeypatch, tmp_path):
    """The ratio is one where no density is negative, and that of the lenses' own
    clipped field where many are."""
    import healpy as hp

    from sp_validation.mocks import threextwopt as m3x

    sv = _nz_survey(tmp_path)
    sv.recipe["lmax"] = 32
    sv.recipe["mock"] = dict(nside=32)
    ell = np.arange(33.0)
    np.random.seed(3)
    cl = np.where(ell > 1, 1 / (ell + 1) ** 2, 0)
    alm = hp.synalm(cl, lmax=32)
    for amplitude in (1e-3, 3.0):
        alms = np.array([amplitude * alm for _ in sv.fields])
        monkeypatch.setattr(m3x, "sky", lambda *a, **k: alms)
        ratio = m3x.clip_ratio(sv, None, None)
        assert set(ratio) == {f"g{i}_g{i}" for i in range(sv.n_lens)}
        x = ratio["g0_g0"][2:]
        if amplitude < 1:
            np.testing.assert_allclose(x, 1, rtol=1e-6)
        else:
            assert np.all(np.isfinite(x)) and abs(np.median(x) - 1) > 0.05


def test_lens_coverage_ignores_randoms_outside_the_footprint(tmp_path):
    """Randoms made for a wider footprint give the coverage of those inside it."""
    sv = _survey(tmp_path)
    inside = sv.lens_footprint()
    assert inside.max() < 1.2
    r = dict(np.load(tmp_path / "randoms.npz"))
    dec = np.degrees(np.arcsin(np.random.default_rng(3).uniform(-1, 0.2, 500_000)))
    r["ra"] = np.append(r["ra"], np.full(dec.size, 10.0))
    r["dec"] = np.append(r["dec"], dec)
    r["region"] = np.append(r["region"], np.zeros(dec.size, np.int64))
    np.savez(tmp_path / "randoms.npz", **r)
    np.testing.assert_array_equal(sv.lens_footprint(), inside)


def test_shells_reach_the_redshift_the_recipe_asks_for():
    from types import SimpleNamespace

    from sp_validation.mocks import threextwopt as x3

    default, far = (
        x3.shell_nodes(SimpleNamespace(recipe=dict(mock=mock)))
        for mock in ({}, dict(z_max=4.0))
    )
    np.testing.assert_array_equal(default, x3.ZNODES)
    np.testing.assert_array_equal(far[: len(default)], default)
    assert far[-1] == pytest.approx(4.0) and np.all(np.diff(far) > 0)
    for nodes in (default, far):
        z = x3.fine_redshifts(nodes[-1])
        assert z[-1] == nodes[-1] and np.diff(z).max() < 1e-3
