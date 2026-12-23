"""The UNIONS scale-cut driver (``papers/tomographic/3x2pt/scale_cuts/unions.py``) on
the small-sky survey: it reads the vector, the recipe and the band limit as the
likelihood and the workflow do."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from sp_validation import blinding
from sp_validation.cloe.survey import Survey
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
    return Survey.load(_recipe(tmp_path))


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
