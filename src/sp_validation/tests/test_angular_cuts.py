"""Angular cuts keep the same points of a measured vector and of its forecast."""

import numpy as np
import numpy.testing as npt

from sp_validation import cloe
from sp_validation.cloe.data import camb_background
from sp_validation.cloe.operators import ARCMIN
from sp_validation.cloe.survey import Survey


def test_a_cut_keeps_the_same_points_of_data_and_forecast(monkeypatch):
    """A measured vector is at the mean separations of its pairs, some 2% above the
    nominal centers where the forecast is. Each limit here lies between a center and its
    mean separation: of every statistic, and of the lenses' smallest distance."""
    z = np.arange(0.005, 2.0, 0.01)
    nz = {
        "g0": np.exp(-(((z - 0.4) / 0.05) ** 2)),
        "l0": np.exp(-(((z - 0.9) / 0.2) ** 2)),
    }
    monkeypatch.setattr(Survey, "nz", nz)
    monkeypatch.setattr(Survey, "n_source", 1)
    cosmology = dict(logA=3.044, omch2=0.12, ombh2=0.022, h=0.67, n_s=0.96, m_nu=0.06)
    survey = Survey(
        dict(
            z_grid=[0.005, 1.995, 0.01],
            theta=dict(min_arcmin=4.0, max_arcmin=250.0, nbins=6),
            lenses=dict(bias=[1.5]),
            cosmology=cosmology,
        )
    )
    # Each value is the number of its row, so a cut vector says which rows it kept.
    rows = np.arange(24).reshape(len(survey.real_blocks), 6)
    center, reference = survey.theta_nom, survey.reference
    distance = camb_background(reference).comoving_distance(0.4)
    r_min = 1.01 * center[1] * ARCMIN * distance * reference["h"]
    cut = dict(
        theta=[1.01 * center[0], 1.01 * center[4]],
        lens_r_min=dict(GG=r_min, GL=r_min),
        reference=reference,
    )
    forecast, data = (
        cloe.cut(survey.sacc_real(rows, theta), statistic="xi", **cut).mean
        for theta in (center, 1.02 * center)
    )
    npt.assert_array_equal(forecast, np.r_[1:5, 7:11, 14:17, 20:23])
    npt.assert_array_equal(data, forecast)
