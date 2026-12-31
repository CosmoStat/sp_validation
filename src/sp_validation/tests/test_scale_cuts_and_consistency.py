"""The linearised posterior, the PPD and the scale-cut search on small models whose
answers are known."""

import numpy as np
import numpy.testing as npt
import pytest

from sp_validation.consistency import (
    calibrate,
    clean_tests,
    linear_tests,
    ppd,
    prior_pulls,
    splits,
)
from sp_validation.linear_posterior import (
    LinearModel,
    LinearPosterior,
    precision,
    truncated_gaussian,
)
from sp_validation.scale_cuts import angular_cuts, choose, contour_sigma, shifts


def toy(n=60, d=4, lo=-np.inf, hi=np.inf, seed=0):
    rng = np.random.default_rng(seed)
    jac = rng.standard_normal((n, d))
    flat = np.full(d, np.inf)
    a = rng.standard_normal((n, n))
    model = LinearModel(
        tuple(f"p{i}" for i in range(d)),
        np.zeros(d),
        rng.standard_normal(n),
        jac,
        np.broadcast_to(lo, d).astype(float),
        np.broadcast_to(hi, d).astype(float),
        np.zeros(d),
        flat,
        ("Omega_m", "S8"),
        np.zeros(2),
        np.eye(2, d),
    )
    return model, a @ a.T / n + np.eye(n), rng


def test_truncated_gaussian_matches_scipy():
    from scipy.stats import truncnorm

    x = truncated_gaussian(
        [0.0, 0.0],
        np.diag([1.0, 4.0]),
        [0.5, -np.inf],
        [2.0, 1.0],
        40000,
        np.random.default_rng(1),
    )
    assert x[:, 0].min() >= 0.5 and x[:, 0].max() <= 2 and x[:, 1].max() <= 1
    npt.assert_allclose(x[:, 0].mean(), truncnorm.mean(0.5, 2.0), atol=0.01)
    npt.assert_allclose(x[:, 0].std(), truncnorm.std(0.5, 2.0), atol=0.01)
    npt.assert_allclose(x[:, 1].mean(), 2 * truncnorm.mean(-np.inf, 0.5), atol=0.05)


def test_truncated_gaussian_in_a_correlated_corner():
    """A box that holds under 1% of a correlated Gaussian, against rejection."""
    cov = np.array([[1.0, 0.9], [0.9, 1.0]])
    rng = np.random.default_rng(2)
    y = rng.multivariate_normal([0, 0], cov, 4_000_000)
    y = y[(y[:, 0] > 1) & (y[:, 1] < 0.6)]
    x = truncated_gaussian([0, 0], cov, [1, -np.inf], [np.inf, 0.6], 40000, rng)
    npt.assert_allclose(x.mean(0), y.mean(0), atol=0.02)
    npt.assert_allclose(np.cov(x.T), np.cov(y.T), atol=0.02)


def test_open_box_sampling_is_the_closed_form():
    model, cov, rng = toy()
    post = LinearPosterior(model, cov)
    data = model.model0 + model.jacobian @ [1.0, -2.0, 0.5, 0.0]
    x = post.sample(data, 40000, 3)
    npt.assert_allclose(post.mean(data), [1.0, -2.0, 0.5, 0.0], atol=1e-10)
    npt.assert_allclose(x.mean(0), post.mean(data), atol=0.01)
    npt.assert_allclose(np.cov(x.T), post.param_cov, atol=2e-3)
    theta, chi2 = post.best_fit(data)
    npt.assert_allclose(theta, post.mean(data), atol=1e-8)
    assert chi2 < 1e-12


def test_templates_make_a_direction_free():
    model, cov, rng = toy()
    u = rng.standard_normal((60, 1))
    p = precision(cov, u)
    npt.assert_allclose(p @ u, 0, atol=1e-9)
    wide = np.linalg.inv(cov + 1e8 * u @ u.T)
    npt.assert_allclose(p, wide, atol=1e-6)
    post = LinearPosterior(model, cov, templates=u)
    npt.assert_allclose(post.mean(model.model0 + 50 * u[:, 0]), 0, atol=1e-8)


def test_profile_ignores_the_volume_the_mean_does_not():
    """A wall on p2, degenerate with S8, moves the noiseless marginal mean but not
    the best fit."""
    model, cov, _ = toy()
    jac = model.jacobian.copy()
    jac[:, 2] = jac[:, 1] + 0.05 * jac[:, 2]
    model = LinearModel(
        **{
            **model.__dict__,
            "jacobian": jac,
            "lo": np.array([-9, -9, -0.2, -9.0]),
            "hi": np.full(4, 9.0),
        }
    )
    post = LinearPosterior(model, cov)
    s8 = model.derived(post.sample(model.model0, 40000, 4))[:, 1]
    prof = post.profile(model.model0, "S8")
    assert s8.mean() < -s8.std()
    assert abs(prof["best"]) < 1e-6
    assert prof["interval"][0] < 0 < prof["interval"][1]


def test_ppd_is_flat_on_clean_data_and_catches_a_bad_block():
    model, cov, _ = toy()
    post = LinearPosterior(model, cov)
    chol = np.linalg.cholesky(cov)
    rng = np.random.default_rng(5)
    test = np.arange(60) < 10
    rest = LinearPosterior(model, cov, ~test)
    clean = []
    for i in range(150):
        d = model.model0 + chol @ rng.standard_normal(60)
        th = model.predict(rest.sample(d, 400, rng))
        clean.append(ppd(th, d, cov, test, n_draw=1000, rng=i)["delta_ppd"])
    clean = np.array(clean)
    npt.assert_allclose(clean.mean(), 0.5, atol=0.08)
    npt.assert_allclose(np.mean(clean < 0.1), 0.1, atol=0.07)
    d[test] += 6 * np.sqrt(np.diag(cov))[test]
    th = model.predict(rest.sample(d, 400, rng))
    assert ppd(th, d, cov, test, rng=0)["delta_ppd"] < 0.01
    th = model.predict(post.sample(d, 400, rng))
    assert ppd(th, d, cov, rng=0)["delta_ppd"] < 0.01


def test_ppd_does_not_see_a_marginalised_template():
    model, cov, rng = toy()
    u = np.zeros((60, 1))
    u[:20, 0] = rng.standard_normal(20)
    post = LinearPosterior(model, cov, templates=u)
    d = model.model0 + np.linalg.cholesky(cov) @ rng.standard_normal(60)
    th = model.predict(post.sample(d, 400, 6))
    for test in (None, np.arange(60) < 20, np.arange(60) < 10):
        kw = dict(templates=u, rng=0)
        a = ppd(th, d, cov, test, **kw)["delta_ppd"]
        b = ppd(th, d + 100 * u[:, 0], cov, test, **kw)["delta_ppd"]
        assert a == pytest.approx(b, abs=1e-3)


def test_ppd_is_unchanged_by_a_shift_of_data_and_theory():
    """An additive blind moves the data and the posterior's theory together."""
    model, cov, rng = toy()
    post = LinearPosterior(model, cov)
    d = model.model0 + np.linalg.cholesky(cov) @ rng.standard_normal(60)
    hidden = model.jacobian @ [2.0, -1.0, 0.3, 0.7]
    test = np.arange(60) < 15
    for t in (None, test):
        a, b = (
            ppd(model.predict(post.sample(v, 400, 7)), v, cov, t, rng=0)["delta_ppd"]
            for v in (d, d + hidden)
        )
        assert a == pytest.approx(b, abs=1e-3)


def test_calibration_undoes_a_prior_box_that_fails_clean_data():
    """A box that shuts out the truth makes clean data fail too often; read against
    clean vectors the same scores are ordinary, and a bad block still is not."""
    model, cov, _ = toy(lo=0.5, hi=4.0)
    tests = {"first": np.arange(60) < 10}
    kw = dict(n=200, n_draw=500)
    truths = np.zeros((200, 4))
    clean = clean_tests(model, cov, truths, tests, processes=2, **kw)
    again = clean_tests(model, cov, truths[:3], tests, **kw)
    # equal seeds; the sampler's reflections amplify round-off, so not to the last digit
    npt.assert_allclose(clean["first"]["depth"][:3], again["first"]["depth"], rtol=0.05)
    assert set(clean) == {"all", "first"}
    good = model.model0 + np.linalg.cholesky(cov) @ np.random.default_rng(
        99
    ).standard_normal(60)
    bad = good.copy()
    bad[:10] += 8 * np.sqrt(np.diag(cov))[:10]
    level = 0.05
    good, bad = (
        calibrate(linear_tests(model, cov, d, tests, **kw), clean, level)
        for d in (good, bad)
    )
    assert good["all"]["false_alarm"] > 2 * level
    assert good["any"]["false_alarm_calibrated"] <= 2 * level + 0.02
    assert good["any"]["p"] > level
    assert bad["first"]["p"] < 0.02 and bad["any"]["p"] < level


def test_splits_and_pulls():
    fam = ["LL", "LL", "GL", "GL", "GG", "GG"]
    tr = [("L0", "L0")] * 2 + [("G0", "L0")] * 2 + [("G0", "G0")] * 2
    s = splits(fam, tr, [1, 2, 1, 2, 1, 2])
    npt.assert_array_equal(s["bin G0"], [0, 0, 1, 1, 1, 1])
    npt.assert_array_equal(s["bin L0"], [1, 1, 1, 1, 0, 0])
    npt.assert_array_equal(s["small scales GL"], [0, 0, 1, 0, 0, 0])
    rng = np.random.default_rng(8)
    x = np.c_[rng.normal(size=5000), rng.uniform(0, 1, 5000) ** 8]
    r = prior_pulls(x, ["ok", "piled"], [-5, 0], [5, 1], [0, 0], [1, np.inf])
    assert not r["ok"]["fires"] and r["piled"]["fires"]


def test_splits_small_scales_harmonic_picks_high_ell():
    fam = ["LL"] * 4 + ["GL"] * 3 + ["GG"] * 4
    tr = [("L0", "L0")] * 4 + [("G0", "L0")] * 3 + [("G0", "G0")] * 4
    ell = np.array([30, 80, 160, 320, 50, 120, 250, 40, 90, 180, 360], float)

    s_harm = splits(fam, tr, ell, space="harmonic")
    npt.assert_array_equal(
        s_harm["small scales LL"], [0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0]
    )
    npt.assert_array_equal(
        s_harm["small scales GL"], [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0]
    )
    npt.assert_array_equal(
        s_harm["small scales GG"], [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1]
    )
    # Harmonic space must match real-space split on 1 / ell identically
    s_inv = splits(fam, tr, 1.0 / ell, space="real")
    for k in ("small scales LL", "small scales GL", "small scales GG"):
        npt.assert_array_equal(s_harm[k], s_inv[k])

    # Default space="real" still selects small theta (lower half)
    s_real = splits(fam, tr, ell)
    npt.assert_array_equal(
        s_real["small scales LL"], [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    )
    with pytest.raises(ValueError, match="space"):
        splits(fam, tr, ell, space="fourier")


def test_shifts_and_choice():
    model, cov, _ = toy()
    full, half = (LinearPosterior(model, cov, r) for r in (None, np.arange(60) < 30))
    small = np.zeros(60)
    small[40:] = 0.3 * np.sqrt(np.diag(cov))[40:] * np.sign(model.jacobian[40:, 1])
    res = {
        k: shifts(p, {"baryons": small}, n=20000)
        for k, p in {"wide": full, "tight": half}.items()
    }
    r = res["wide"]["shifts"]["baryons"]
    npt.assert_allclose(r["marginal"]["S8"], r["box_free"]["S8"], atol=0.03)
    npt.assert_allclose(r["best_fit"]["S8"], r["box_free"]["S8"], atol=1e-6)
    assert res["tight"]["shifts"]["baryons"]["chi2"] == 0
    assert abs(res["tight"]["shifts"]["baryons"]["chi2_refit"]) < 1e-9
    assert 0 < r["chi2_refit"] < r["chi2"]
    limit = {"baryons": 0.3}
    assert abs(r["box_free"]["S8"]) > 0.3
    assert choose(res, limit) == "tight"
    assert choose(res, {"baryons": 99.0}) == "wide"
    left = {k: r["shifts"]["baryons"]["chi2_refit"] for k, r in res.items()}
    assert left["tight"] < left["wide"]
    assert choose(res, {"baryons": 99.0}, chi2=left["wide"]) == "tight"
    npt.assert_allclose(contour_sigma(1.5151729), 1, atol=1e-3)
    cut = angular_cuts([3.0, 1.0, 0.1, 0.1], np.eye(4), ["a"] * 4, [1, 2, 3, 4], 0.5)
    assert cut == {"a": 3.0}


def test_priors_read_one_way():
    from scipy.stats import truncnorm

    from sp_validation.cloe.priors import (
        BARYON_PRIOR_PRESETS,
        prior_box,
        prior_gaussian,
        prior_moments,
    )

    flat, cut = (BARYON_PRIOR_PRESETS[k] for k in ("uninformative", "lsx_ggl_ksz_tsz"))
    npt.assert_allclose(prior_box(flat), prior_box(cut))
    assert prior_gaussian(cut) == (7.7, 0.12)
    assert np.isinf(prior_gaussian(flat)[1])
    npt.assert_allclose(prior_moments(flat), (7.9, 1.2 / 12**0.5))
    d = truncnorm(cut["a"], cut["b"], loc=cut["loc"], scale=cut["scale"])
    npt.assert_allclose(prior_moments(cut), (d.mean(), d.std()))
    assert prior_moments(dict(dist="norm", loc=1.0, scale=2.0)) == (1.0, 2.0)
    with pytest.raises(ValueError):
        prior_box(dict(dist="beta"))


def test_bmode_template_and_projection():
    from types import SimpleNamespace

    from sp_validation.scale_cuts import (
        BMODE_TEMPLATE_AMP,
        bmode_contaminations,
        bmode_data_vector,
        bmode_template,
    )

    ells = np.array([0.0, 1000.0, 2000.0])
    npt.assert_allclose(
        bmode_template(ells, 0.79),
        0.79 * BMODE_TEMPLATE_AMP * np.exp(-((ells / 2000.0) ** 2)),
    )

    # Mock a likelihood with GG, GL, LL (xi+, xi-), and LL (cl) slots
    ops = np.eye(3)[None, :, :].repeat(4, axis=0)
    theory = SimpleNamespace(
        ells=ells,
        _slots=[("GG", 0, 0), ("GL", 0, 0), ("LL", 0, 0), ("LL", 0, 0)],
        _bb_sign=[0.0, 0.0, 1.0, -1.0],
        _operators=ops,
        _selection=np.arange(12),
    )
    like = SimpleNamespace(theory=theory)
    contams = bmode_contaminations(
        like, ("bmode_E", "bmode_E_h1", "bmode_EB", "bmode_B")
    )
    t079 = bmode_template(ells, 0.79)
    t116 = bmode_template(ells, 1.16)
    # GG and GL are always zero
    npt.assert_allclose(contams["bmode_E"][:6], 0.0)
    # bmode_E puts E into both xi+ and xi- identically
    npt.assert_allclose(contams["bmode_E"][6:9], t079)
    npt.assert_allclose(contams["bmode_E"][9:12], t079)
    npt.assert_allclose(contams["bmode_E_h1"][6:9], t116)
    # bmode_EB doubles xi+ (E+B) and cancels xi- (E-B = 0)
    npt.assert_allclose(contams["bmode_EB"][6:9], 2.0 * t079)
    npt.assert_allclose(contams["bmode_EB"][9:12], 0.0, atol=1e-25)
    # bmode_B puts +B into xi+ and -B into xi-
    npt.assert_allclose(contams["bmode_B"][6:9], t079)
    npt.assert_allclose(contams["bmode_B"][9:12], -t079)
    npt.assert_allclose(bmode_data_vector(like, ee=0.0, bb=0.0), 0.0)
    with pytest.raises(ValueError):
        bmode_contaminations(like, ("unknown_bmode",))


def test_multipole_and_per_bin_scale_cuts():
    from sp_validation.scale_cuts import (
        angular_cuts,
        chain_shifts,
        multipole_cuts,
        per_bin_lens_cuts,
        per_bin_shear_cuts,
    )

    # Harmonic multipole cuts: drops high-ell points until Delta chi^2 < limit
    ells = np.array([100.0, 200.0, 500.0, 1000.0, 100.0, 200.0, 500.0, 1000.0])
    groups = ["0-0"] * 4 + ["1-1"] * 4
    extra = np.array([0.05, 0.1, 1.5, 4.0, 0.02, 0.05, 0.1, 2.0])
    cuts = multipole_cuts(extra, np.eye(8), groups, ells, limit=0.5)
    assert cuts == {"0-0": 200.0, "1-1": 500.0}
    cuts_mid = multipole_cuts(extra, np.eye(8), groups, ells, limit=0.5, midpoint=True)
    assert cuts_mid == {"0-0": 350.0, "1-1": 750.0}

    # Multi-contaminant stack takes the worst case per group
    extra2 = np.array([0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 2.0, 3.0])
    cuts_env = multipole_cuts(np.vstack([extra, extra2]), np.eye(8), groups, ells, 0.5)
    assert cuts_env == {"0-0": 200.0, "1-1": 200.0}

    # Marginalized templates project out pure template contamination
    theta = np.array([2.0, 4.0, 8.0, 16.0, 2.0, 4.0, 8.0, 16.0])
    pm_template = np.zeros((8, 1))
    pm_template[:, 0] = 1.0 / theta**2
    pure_pm = 500.0 * pm_template[:, 0]
    lens_grp = np.zeros(8, dtype=int)
    assert angular_cuts(pure_pm, np.eye(8), lens_grp, theta, 0.5)[0] == np.inf
    assert (
        angular_cuts(pure_pm, np.eye(8), lens_grp, theta, 0.5, templates=pm_template)[0]
        == 2.0
    )

    # per_bin_shear_cuts formats ready-to-use cloe.cut dicts
    harm_cut = per_bin_shear_cuts(
        extra, np.eye(8), groups, ells, 1.0, space="harmonic", lo=20.0, hi=2000.0
    )
    assert harm_cut["shear"] == {"0-0": [20.0, 350.0], "1-1": [20.0, 750.0]}

    real_groups = [("xi_plus", "0-0")] * 4 + [("xi_minus", "0-0")] * 4
    real_th = np.array([2.0, 4.0, 8.0, 16.0, 2.0, 4.0, 8.0, 16.0])
    real_ex = np.array([3.0, 1.0, 0.1, 0.05, 5.0, 3.0, 1.0, 0.1])
    real_cut = per_bin_shear_cuts(
        real_ex, np.eye(8), real_groups, real_th, 1.0, space="real", lo=2.0, hi=250.0
    )
    npt.assert_allclose(
        real_cut["xi_plus"]["0-0"], [round(np.sqrt(4.0 * 8.0), 3), 250.0]
    )
    npt.assert_allclose(
        real_cut["xi_minus"]["0-0"], [round(np.sqrt(8.0 * 16.0), 3), 250.0]
    )

    # per_bin_lens_cuts converts to physical R_min / k_max per lens bin
    lens_harm = per_bin_lens_cuts(
        extra,
        np.eye(8),
        [0, 0, 0, 0, 1, 1, 1, 1],
        ells,
        1.0,
        chi_h={0: 1000.0, 1: 2000.0},
        space="harmonic",
    )
    npt.assert_allclose(lens_harm["physical"], [0.35, 0.375])
    npt.assert_allclose(lens_harm["angular"], [350.0, 750.0])

    # chain_shifts computes exact 1D/2D shifts and projection offset
    rng = np.random.default_rng(12)
    z0 = rng.multivariate_normal([0.30, 0.80], np.diag([0.02**2, 0.01**2]), 50000)
    z1 = z0 + np.array([0.006, -0.004])  # +0.3 sigma Om, -0.4 sigma S8
    cs = chain_shifts(
        {"Omega_m": z0[:, 0], "S8": z0[:, 1]},
        {"Omega_m": z1[:, 0], "S8": z1[:, 1]},
        truth={"Omega_m": 0.30, "S8": 0.80},
    )
    npt.assert_allclose(cs["marginal"]["Omega_m"], 0.3, atol=0.02)
    npt.assert_allclose(cs["marginal"]["S8"], -0.4, atol=0.02)
    npt.assert_allclose(cs["marginal"]["2d"], contour_sigma(0.5), atol=0.02)


def test_per_lens_bin_select_rows_in_cloe_data(monkeypatch):
    from sp_validation import cloe
    from sp_validation.cloe.data import camb_background
    from sp_validation.cloe.operators import ARCMIN
    from sp_validation.cloe.survey import Survey

    z = np.arange(0.005, 2.0, 0.01)
    nz = {
        "g0": np.exp(-(((z - 0.2) / 0.04) ** 2)),
        "g1": np.exp(-(((z - 0.5) / 0.05) ** 2)),
        "l0": np.exp(-(((z - 1.0) / 0.2) ** 2)),
    }
    monkeypatch.setattr(Survey, "nz", nz)
    monkeypatch.setattr(Survey, "n_source", 1)
    cosmology = dict(logA=3.044, omch2=0.12, ombh2=0.022, h=0.67, n_s=0.96, m_nu=0.06)
    survey = Survey(
        dict(
            z_grid=[0.005, 1.995, 0.01],
            lmax=1000,
            bands=dict(ell_min=20, ell_max=1000, n=10),
            theta=dict(min_arcmin=4.0, max_arcmin=200.0, nbins=8),
            lenses=dict(bias=[1.2, 1.5]),
            cosmology=cosmology,
        )
    )
    ref = survey.reference
    bg = camb_background(ref)
    chi = [float(bg.comoving_distance(z0)) for z0 in (0.2, 0.5)]

    # Real space: per-lens-bin R_min list
    rows_r = np.arange(len(survey.real_blocks) * 8, dtype=float).reshape(-1, 8)
    s_real = survey.sacc_real(rows_r)
    r_cut = cloe.cut(
        s_real,
        statistic="xi",
        families=("GG", "GL"),
        lens_autos_only=True,
        lens_source_pairs=[[0, 0], [1, 0]],
        lens_r_min={"GG": [12.0, 6.0], "GL": {0: 8.0, 1: 4.0}},
        reference=ref,
    )
    for pt in r_cut.data:
        li = int(next(t for t in pt.tracers if t.startswith("lens_")).split("_")[1])
        r_min = (
            (12.0 if li == 0 else 6.0)
            if pt.data_type.endswith("_xi")
            else (8.0 if li == 0 else 4.0)
        )
        assert pt.tags["theta"] >= (r_min / ref["h"]) / chi[li] / ARCMIN
    # Check bin 1 keeps strictly smaller physical scales than a uniform 12 Mpc/h cut
    r_uniform = cloe.cut(
        s_real,
        statistic="xi",
        families=("GG", "GL"),
        lens_autos_only=True,
        lens_source_pairs=[[0, 0], [1, 0]],
        lens_r_min={"GG": 12.0, "GL": 8.0},
        reference=ref,
    )
    assert len(r_cut.data) > len(r_uniform.data)

    # Harmonic space: per-lens-bin k_max list & dict
    zeros = np.zeros((len(survey.pairs), len(survey.binning)))
    windows = np.broadcast_to(survey.binning, (len(zeros), *survey.binning.shape))
    s_cl = survey.sacc(zeros, windows)
    h_cut = cloe.cut(
        s_cl,
        statistic="cl",
        families=("GG", "GL"),
        lens_ell_min=20,
        lens_k_max={"GG": [0.15, 0.35], "GL": {"0-0": 0.12, "1-0": 0.30}},
        lens_source_pairs=[[0, 0], [1, 0]],
        reference=ref,
    )
    h_uniform = cloe.cut(
        s_cl,
        statistic="cl",
        families=("GG", "GL"),
        lens_ell_min=20,
        lens_k_max={"GG": 0.15, "GL": 0.12},
        lens_source_pairs=[[0, 0], [1, 0]],
        reference=ref,
    )
    assert len(h_cut.data) > len(h_uniform.data)
    for pt in h_cut.data:
        li = int(next(t for t in pt.tracers if t.startswith("lens_")).split("_")[1])
        is_gg = pt.data_type == "galaxy_density_cl"
        kmax = (0.15 if li == 0 else 0.35) if is_gg else (0.12 if li == 0 else 0.30)
        assert 20.0 < pt.tags["ell"] < kmax * ref["h"] * chi[li]


def test_unions_recipe_per_bin_presets_and_flamingo_table(monkeypatch):
    """Verify the 14-model baryon response table and all named per-bin scale-cut
    presets in unions_v2_lsx.yaml and unions_full_area_lsx.yaml."""
    from pathlib import Path

    import sp_validation
    from sp_validation.cloe.survey import Survey

    monkeypatch.setattr("sp_validation.cloe.survey.localise", lambda p: p)
    root = Path(sp_validation.__file__).parents[2]
    cfg_dir = root / "papers/tomographic/3x2pt/config"
    resp_path = root / "papers/tomographic/3x2pt/scale_cuts/flamingo_response.npz"
    if not cfg_dir.is_dir() or not resp_path.is_file():
        pytest.skip("papers/tomographic/3x2pt directory is not installed")

    resp = np.load(resp_path)
    names = set(map(str, resp["model_names"]))
    expected_models = {
        "fiducial",
        "strong",
        "weak",
        "flamingo_fgas_m4sigma",
        "flamingo_jet",
        "flamingo_jet_fgas_m4sigma",
        "flamingo_mstar_m1sigma",
        "owls_agn",
        "bahamas_7p8",
        "bahamas_8p0",
        "cowls_agn_8p5",
        "schneider26_ksz",
        "schneider26_xray",
        "schneider26_const_bfc",
    }
    assert expected_models <= names
    for m in expected_models:
        arr = resp[m]
        assert arr.shape == (len(resp["z"]), len(resp["k"]))
        assert np.all(np.isfinite(arr)) and np.all(arr > 0)

    v2 = Survey.load(cfg_dir / "unions_v2_lsx.yaml")
    fa = Survey.load(cfg_dir / "unions_full_area_lsx.yaml")
    pairs = {f"{i}-{j}" for i in range(4) for j in range(i, 4)}
    for sv, h_names, r_names in (
        (
            v2,
            ("per_bin", "per_bin_marginal", "per_bin_lsx", "per_bin_dmo"),
            ("per_bin", "per_bin_lsx", "per_bin_dmo"),
        ),
        (
            fa,
            ("per_bin", "per_bin_marginal", "per_bin_lsx", "per_bin_dmo"),
            ("per_bin", "per_bin_marginal", "per_bin_lsx", "per_bin_dmo"),
        ),
    ):
        for name in h_names:
            c = sv["cuts"][name]
            assert set(c["shear"]) == pairs
            assert "lens_source_pairs" in c and "lens_k_max" in c
        for name in r_names:
            c = sv["real_cuts"][name]
            assert set(c["xi_plus"]) == pairs and set(c["xi_minus"]) == pairs
            assert "lens_source_pairs" in c and "lens_r_min" in c
    # Full-area cuts tighten relative to v2.0.1 on the highest-SNR pair 3-3.
    assert (
        fa["cuts"]["per_bin"]["shear"]["3-3"][1]
        < v2["cuts"]["per_bin"]["shear"]["3-3"][1]
    )
    assert (
        fa["real_cuts"]["per_bin"]["xi_minus"]["3-3"][0]
        > v2["real_cuts"]["per_bin"]["xi_minus"]["3-3"][0]
    )
