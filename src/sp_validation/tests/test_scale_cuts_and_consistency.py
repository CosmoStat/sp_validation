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
    contams = bmode_contaminations(like, ("bmode_E", "bmode_E_h1", "bmode_EB", "bmode_B"))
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
