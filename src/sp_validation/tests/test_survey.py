"""Unit tests for sp_validation.survey."""

import numpy as np
import numpy.testing as npt

from sp_validation import survey


def test_effective_survey_stats_matches_components():
    e1 = np.array([0.1, -0.2, 0.3, -0.1])
    e2 = np.array([-0.15, 0.25, -0.05, 0.2])
    w = np.array([1.0, 2.0, 1.5, 0.5])
    area_deg2 = 2.0

    stats = survey.effective_survey_stats(e1, e2, w, area_deg2)

    npt.assert_allclose(stats["n_eff"], survey.n_eff_density(w, area_deg2), rtol=1e-12)
    npt.assert_allclose(
        stats["sigma_e"], survey.ellipticity_dispersion(e1, e2, w), rtol=1e-12
    )
    npt.assert_allclose(stats["sum_w"], np.sum(w), rtol=1e-12)
    npt.assert_allclose(stats["sum_w2"], np.sum(w**2), rtol=1e-12)
    assert survey.n_eff_density(np.zeros(3), area_deg2) == 0.0
