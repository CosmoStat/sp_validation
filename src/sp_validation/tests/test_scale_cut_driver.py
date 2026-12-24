"""The UNIONS scale-cut driver (``papers/tomographic/3x2pt/scale_cuts/unions.py``) on
the small-sky survey: it reads the vector, the recipe and the band limit as the
likelihood and the workflow do."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from sp_validation import blinding, pipeline_3x2pt, sacc_io
from sp_validation.cloe.survey import Survey
from sp_validation.cloe.theory import CloeTheory
from sp_validation.tests.test_3x2pt_small_sky import _recipe

DRIVER = (
    Path(__file__).resolve().parents[3]
    / "papers/tomographic/3x2pt/scale_cuts/unions.py"
)

pytestmark = pytest.mark.skipif(
    not DRIVER.is_file(), reason="the papers directory is not installed"
)


@pytest.fixture(scope="module")
def driver():
    spec = importlib.util.spec_from_file_location("unions_scale_cuts", DRIVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def survey(tmp_path):
    """The small-sky survey with two models of the real sky, as the UNIONS recipe has."""
    survey = Survey.load(_recipe(tmp_path))
    flat = dict(dist="flat", min=-3.0, max=3.0)
    sky = dict(exact=["GG"], rsd=True, ia_model="TATT", point_mass="geometric")
    loop = dict(nonlinear_bias=True, nlbias_coevolution=True)
    data = dict(fixed=dict(b_TA=1.0), probe=sky)
    data["priors"] = dict(cosmology=dict(A2_IA=flat))
    one_loop = dict(data, probe=sky | loop)
    one_loop["priors"] = dict(data["priors"], lenses={"db2_{i}": flat})
    survey.recipe["models"] = dict(data=data, data_one_loop=one_loop)
    return survey


def _numbered(survey, space):
    """A SACC of ``survey`` in ``space`` whose every value is its row number."""
    if space == "real":
        zeros = np.zeros((len(survey.real_blocks), len(survey.theta_nom)))
        s = survey.sacc_real(zeros, cov=np.eye(zeros.size))
    else:
        zeros = np.zeros((len(survey.pairs), len(survey.binning)))
        windows = np.broadcast_to(survey.binning, (len(zeros), *survey.binning.shape))
        s = survey.sacc(zeros, windows, np.eye(zeros.size))
    for row, point in enumerate(s.data):
        point.value = float(row)
    return s


@pytest.mark.parametrize("space", ["harmonic", "real"])
def test_the_blinds_shift_lands_on_its_own_rows(space, driver, survey, monkeypatch):
    """A SACC runs pair by pair and a likelihood statistic by statistic, so a shift in
    the file's order moves each point by another's. Here a row's value, and its shift
    for a unit of S8, are its number."""
    s = _numbered(survey, space)
    model = driver.Model(survey, s, space, kind="mocks")
    cut = survey["real_cuts" if space == "real" else "cuts"]["first"]
    like = model.likelihood(scales=cut)
    assert np.any(np.diff(like.data) < 0)  # the two orders differ
    np.testing.assert_array_equal(model.rows(like, cut), like.data)
    monkeypatch.setattr(blinding, "joint", lambda point, s: point["S8"] * s.mean)
    shift = driver.Shift(model, like, cut)
    np.testing.assert_allclose(shift(0.5, 0.0), 0.5 * like.data)


@pytest.mark.parametrize("kind", ["data", "data_one_loop"])
def test_a_fit_of_the_real_sky_has_the_recipes_model(kind, driver, survey):
    """``--model`` names one of the recipe's models, and the likelihood has its theory,
    its parameters and what it holds fixed."""
    s = _numbered(survey, "real")
    like = driver.Model(survey, s, "real", xi_lmax=200, kind=kind).likelihood()
    vector, one_loop = like.vector, kind == "data_one_loop"
    assert (vector.rsd, vector.ia_model) == (True, "TATT")
    assert vector.point_mass_mode == "geometric"
    assert vector.include_nl_bias == one_loop == ("db2_0" in like.names)
    assert like.fixed["b_TA"] == 1.0


def test_the_model_stops_at_the_band_limit_of_what_it_fits(
    driver, survey, tmp_path, monkeypatch
):
    """The mocks hold no power above the recipe's band limit, nor does the vector that
    ``sacc-real`` makes for them: a model that goes on to higher multipoles misses it.
    One smooth spectrum stands for the theory of every pair, on both sides. The sky has
    power beyond that limit, and so has its model."""

    def power(pairs, ell):
        return np.tile((ell + 30.0) ** -1.2 * (ell > 1), (len(pairs), 1))

    monkeypatch.setattr(
        CloeTheory, "spectra", lambda t, *_, **__: (power(t.vector.pairs, t.ells), None)
    )
    lmax, n = survey.real_lmax, len(survey.real_blocks) * len(survey.theta_nom)
    np.savez(tmp_path / "cl.npz", cl=power(survey.pairs, np.arange(lmax + 1)))
    np.savez(tmp_path / "cov.npz", gauss=np.eye(n), lmax_cov=lmax)
    recipe, cl, cov, out = (
        str(tmp_path / f)
        for f in ("recipe.yaml", "cl.npz", "cov.npz", "noiseless.sacc")
    )
    pipeline_3x2pt.main(
        ["sacc-real", recipe, "--spectra", cl, "--covariance", cov, "--out", out]
    )
    s = sacc_io.load(out, blind="none")
    model = driver.Model(survey, s, "real", kind="mocks")
    rows = model.rows(model.likelihood())
    np.testing.assert_allclose(model.predict(), s.mean[rows], rtol=1e-3)
    sky = driver.Model(survey, s, "real", kind="data")
    assert sky.probe()["xi_lmax"] >= 25000


def test_read_catches_raised_lensing_and_passes_clean_vector(
    driver, survey, tmp_path, monkeypatch
):
    """``read`` judges a measured vector: on the model's own vector the lensing
    consistency test passes; raising galaxy-galaxy lensing by 20% makes it fail."""
    # Keep the core 3x2pt parameters (logA, omch2, lens biases) free and fix the rest
    # at the input point so Gauss-Newton converges in seconds without finite-differencing
    # redshift shifts.
    kept = {"logA", "omch2", "bias_0", "bias_1"}
    survey.recipe["fixed"] = dict(survey.fixed) | {
        k: v for k, v in survey.point.items() if k not in kept
    }
    survey.recipe["priors"] = dict(
        cosmology={
            k: survey.recipe["priors"]["cosmology"][k] for k in ("logA", "omch2")
        },
        lenses={"bias_{i}": survey.recipe["priors"]["lenses"]["bias_{i}"]},
        sources={},
    )
    monkeypatch.setattr(
        driver,
        "scoring",
        lambda like: dict(
            templates=driver.marginalised(like.vector), n=500, n_draw=1000
        ),
    )

    base = _numbered(survey, "harmonic")
    model = driver.Model(survey, base, "harmonic", kind="mocks")
    like = model.likelihood()
    signal = model.predict()
    rows = model.rows(like)

    def make_sacc(lensing_scale):
        values = np.zeros(len(base.mean))
        values[rows] = signal
        s = base.copy()
        for point, val in zip(s.data, values):
            is_gl = point.data_type == sacc_io.CL_GE
            point.value = float(val * (lensing_scale if is_gl else 1.0))
        sigma = np.maximum(0.03 * np.abs(values), 1e-12)
        s.add_covariance(np.diag(sigma**2), overwrite=True)
        return s

    cut = survey["cuts"]["first"]
    clean_out = tmp_path / "clean.json"
    clean = driver.read(
        driver.Model(survey, make_sacc(1.0), "harmonic", kind="mocks"), cut, clean_out
    )
    assert clean_out.is_file() and clean_out.with_suffix(".npz").is_file()
    assert clean["chi2"] < 1e-3
    assert clean["tests"]["probe GL"]["delta_ppd"] > 0.1

    raised_out = tmp_path / "raised.json"
    raised = driver.read(
        driver.Model(survey, make_sacc(1.2), "harmonic", kind="mocks"), cut, raised_out
    )
    assert raised["tests"]["probe GL"]["delta_ppd"] < 0.01
    assert raised["chi2 data"] > 10.0
