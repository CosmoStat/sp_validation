"""The width of each lens bin's n(z), which sets the amplitude of its clustering, is
free in the model that the UNIONS run fits."""

import jax
import numpy as np
import numpy.testing as npt
import pytest

from sp_validation import sacc_io
from sp_validation.cloe.priors import prior_moments
from sp_validation.cloe.probe import build_model
from sp_validation.cloe.survey import Survey
from sp_validation.tests.test_3x2pt_runs import PAPER, REPO, _unions

pytestmark = pytest.mark.skipif(
    not PAPER.is_dir(), reason="the papers directory is not installed"
)


def unions_clustering(monkeypatch, **probe):
    """The UNIONS run's survey, and the likelihood its chain builds from the lens bins'
    own spectra at two multipoles; ``probe`` holds options that replace the recipe's."""
    # The n(z) and its modes are in the repository; the release's products are not.
    monkeypatch.setattr("sp_validation.cloe.survey.localise", lambda recipe: recipe)
    monkeypatch.setattr(Survey, "n_source", 4)
    run = _unions()
    survey = Survey.load(REPO / run["survey"], run["model"])
    nz = [(survey.z, survey.nz[f]) for f in survey.fields]
    s = sacc_io.new_sacc(nz[survey.n_lens :], lens_nz=nz[: survey.n_lens])
    bands = dict(
        window_ells=np.arange(301.0), window_weights=np.eye(301)[:, [100, 200]]
    )
    for i in range(survey.n_lens):
        pair = (sacc_io.lens_name(i),) * 2
        sacc_io.add_cl(s, sacc_io.CL_GG, pair, [100, 200], [0, 0], **bands)
    s.add_covariance(np.eye(len(s.mean)))
    cuts = dict(lens_ell_min=0, lens_k_max=dict(GG=9.0))
    probe = survey.probe(**probe)
    return survey, build_model(probe, cuts, s, list(survey.priors), survey.fixed)


def test_each_lens_width_is_free_and_sets_the_clustering(monkeypatch):
    """One sigma of the sampled parameters, in the direction that keeps a lens bin's
    mean redshift, widens it by more than 0.3% and lowers its clustering by as much. The
    width is 1 / int n^2 dz, which sets the clustering whatever the shape of the n(z)."""
    # Limber and linear bias, which compile fast, on the run's own n(z).
    fast = dict(exact=[], rsd=False, nonlinear_bias=False)
    survey, model = unions_clustering(monkeypatch, **fast)
    z = model.theory.z
    redshifts = jax.jit(lambda t: model.theory.nz_model.evaluate(model.space.getter(t)))
    spectra = jax.jit(model.model)

    def mean_and_width(theta):
        n = np.asarray(redshifts(theta)[0])[: survey.n_lens]
        n = n / n.sum(1, keepdims=True)
        return np.array([n @ z, 1 / (n**2).sum(1)])

    def clustering(theta):
        return np.asarray(spectra(theta)).reshape(survey.n_lens, -1)

    start = model.params({name: survey.point[name] for name in model.names})
    steps = np.diag([prior_moments(survey.priors[name])[1] for name in model.names])

    def change(of):
        """The logarithmic change of a function by one sigma of each parameter."""
        return np.array([np.log(of(start + s) / of(start - s)) / 2 for s in steps])

    moments, amplitudes = change(mean_and_width), change(clustering)
    for i in range(survey.n_lens):
        mean, width = moments[:, :, i].T
        direction = width - mean * np.linalg.lstsq(mean[:, None], width)[0]
        wider = np.linalg.norm(direction)
        assert wider > 0.003
        npt.assert_allclose(direction @ amplitudes[:, i] / wider, -wider, rtol=0.15)
