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


def test_shifting_a_narrow_lens_nz_preserves_its_width():
    """Shifting a lens bin by half a grid step (0.005 on a 0.01 grid) preserves
    its normalized clustering width int n(z)^2 dz / (int n(z) dz)^2 on the
    Limber grid to <0.1% (linear interpolation widened LSx bins by 1.0-1.6%),
    hits the requested mean to <1e-12, and differentiates smoothly."""
    import jax.numpy as jnp

    from sp_validation.cloe.systematics import NzShiftModel

    table = np.loadtxt(PAPER / "inputs/nz_v2.0.1_elais_n1/nz_lenses.txt")
    z_n = table[:, 0]
    z_limber = np.arange(0.002, 4.0, 0.002)
    nz_dict = {f"G{i}": (z_n, table[:, i + 1]) for i in range(table.shape[1] - 1)}
    names = list(nz_dict)
    model = NzShiftModel(names, nz_dict, z_limber)

    def eval_shifted(dz):
        def gp(name, default):
            return dz if name.startswith("delta_z_") else jnp.asarray(default, float)

        return model.evaluate(gp)

    base, res0 = eval_shifted(jnp.asarray(0.0))
    shifted, res1 = eval_shifted(jnp.asarray(0.005))
    assert float(res0) < 1e-12 and float(res1) < 1e-12

    base_np = np.asarray(base)
    shifted_np = np.asarray(shifted)
    base_np = base_np / np.trapezoid(base_np, z_limber, axis=1)[:, None]
    shifted_np = shifted_np / np.trapezoid(shifted_np, z_limber, axis=1)[:, None]
    w0 = np.trapezoid(base_np**2, z_limber, axis=1)
    w1 = np.trapezoid(shifted_np**2, z_limber, axis=1)
    rel_width_err = np.abs(w1 / w0 - 1.0)
    assert np.max(rel_width_err) < 1e-3, (
        f"n(z) widened on half-step shift: {rel_width_err}"
    )

    # Verify realized mean and analytic gradient on the n(z) grid.
    model_grid = NzShiftModel(names, nz_dict, z_n)

    def eval_grid(dz):
        def gp(name, default):
            return dz if name.startswith("delta_z_") else jnp.asarray(default, float)

        return model_grid.evaluate(gp)

    g0, _ = eval_grid(jnp.asarray(0.0))
    g1, _ = eval_grid(jnp.asarray(0.005))
    w_s = model_grid._simpson_n
    m0 = (np.asarray(g0) @ (w_s * z_n)) / (np.asarray(g0) @ w_s)
    m1 = (np.asarray(g1) @ (w_s * z_n)) / (np.asarray(g1) @ w_s)
    npt.assert_allclose(m1 - m0, 0.005, atol=1e-10)

    def mean_bin0(d):
        arr, _ = eval_grid(d)
        return jnp.dot(arr[0], w_s * z_n) / jnp.dot(arr[0], w_s)

    grad_ad = float(jax.grad(mean_bin0)(jnp.asarray(0.005)))
    eps = 1e-6
    grad_fd = (float(mean_bin0(0.005 + eps)) - float(mean_bin0(0.005 - eps))) / (
        2 * eps
    )
    npt.assert_allclose(grad_ad, 1.0, atol=1e-6)
    npt.assert_allclose(grad_ad, grad_fd, rtol=1e-4)
