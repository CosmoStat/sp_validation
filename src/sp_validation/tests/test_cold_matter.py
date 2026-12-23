"""Galaxies trace cold matter and baryons, not the neutrinos."""

import jax
import numpy as np
import numpy.testing as npt
import pytest

from sp_validation import cloe
from sp_validation.pipeline_3x2pt import model_options
from sp_validation.tests.test_3x2pt_runs import PAPER
from sp_validation.tests.test_lens_nz_widths import unions_clustering

INPUT = dict(
    Omega_m=0.31,
    Omega_b=0.049,
    h=0.67,
    n_s=0.96,
    A_s_1e9=2.1,
    m_nu=0.06,
    HMCode_logT_AGN=7.7,
)
#: The neutrinos' share of matter.
F_NU = INPUT["m_nu"] / 93.14 / INPUT["h"] ** 2 / INPUT["Omega_m"]


def _terms(galaxies_trace):
    """Three terms of a lens bin's spectrum at multipoles 80 and 300: the density
    squared, the distortions squared and the second-order density squared."""
    z = np.arange(0.005, 1.0, 0.01)
    vector = cloe.DataVector(
        [cloe.Block("cl", [("G0", "G0")], np.eye(301)[[80, 300]])],
        {"G0": (z, np.exp(-0.5 * ((z - 0.3) / 0.035) ** 2))},
        exact=("GG",),
        exact_ell_max=100,
        rsd=True,
        nonlinear_bias=True,
        galaxies_trace=galaxies_trace,
    )
    model = cloe.Likelihood(vector, ["bias_0", "b2_0"], fixed=INPUT)
    spectrum = jax.jit(model.model)
    unbiased, plus, minus, second = (
        np.asarray(spectrum(np.array(biases)))
        for biases in ([0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0])
    )
    return (plus + minus) / 2 - unbiased, unbiased, second - unbiased


def test_every_term_of_the_clustering_follows_cold_matter():
    """Neutrinos stream out of structures this small, so the density of cold matter is
    1 / (1 - f) times that of all matter, where f is the neutrinos' share. The spectrum
    of the density has two such factors and that of second-order bias four. The
    velocities that make the distortions are the same for both, so their spectrum over
    the density's has (1 - f)^2."""
    (density, distortions, second), (density_m, distortions_m, second_m) = map(
        _terms, ("cb", "matter")
    )
    ratios = [
        (density / density_m)[1],
        (second / second_m)[1],
        # the distortions are in the exact projection, which ends at multipole 100
        (distortions / density / (distortions_m / density_m))[0],
    ]
    expected = (1 - F_NU) ** np.array([-2, -4, 2])
    npt.assert_allclose(np.array(ratios) - 1, expected - 1, rtol=0.2)


@pytest.mark.skipif(not PAPER.is_dir(), reason="the papers directory is not installed")
def test_galaxies_of_the_unions_run_trace_cold_matter(monkeypatch):
    """In the likelihood of its chains, and in the spectra of its covariance."""
    survey, model = unions_clustering(monkeypatch)
    assert model.vector.galaxies_trace == "cb"
    assert model_options(survey)["galaxies_trace"] == "cb"
