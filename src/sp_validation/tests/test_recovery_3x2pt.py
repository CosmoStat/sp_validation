"""The noiseless vectors and the chain readers against the likelihood that
samples: the same physics, and every parameter it samples."""

import numpy as np
import pytest
import yaml

from sp_validation import pipeline_3x2pt, recovery_3x2pt, sacc_io
from sp_validation.cloe.survey import Survey
from sp_validation.tests.test_3x2pt_small_sky import _recipe


def _survey(tmp_path, **probe):
    """The small-sky survey with correlated shear biases and probe options."""
    path = _recipe(tmp_path)
    recipe = yaml.safe_load(path.read_text())
    recipe["probe"].update(probe)
    del recipe["priors"]["sources"]["m_{i}"]
    recipe["priors"]["correlated"] = [
        dict(parameters=["m_{i}"], mean=0.0, scale=0.008, correlation=0.7)
    ]
    path.write_text(yaml.safe_dump(recipe))
    return path, Survey.load(path)


@pytest.mark.parametrize("beyond", (False, True))
def test_real_noiseless_vector_is_the_likelihoods_model(tmp_path, beyond):
    """``sacc-real`` predicts with every option of the recipe's probe, up to the
    covariance's multipole as for the mocks or, as for data, to the ``--lmax`` a
    chain's correlation functions sum to."""
    path, survey = _survey(
        tmp_path,
        exact=["GG"],
        rsd=True,
        ia_model="TATT",
        nonlinear_bias=True,
        nlbias_coevolution=True,
    )
    lmax = survey["lmax"]
    n = len(survey.real_blocks) * len(survey.theta_nom)
    np.savez(tmp_path / "cov.npz", gauss=1e-12 * np.eye(n), lmax_cov=lmax)
    np.savez(tmp_path / "cl.npz", cl=np.zeros((len(survey.pairs), lmax + 1)))
    out = tmp_path / "real.sacc"
    pipeline_3x2pt.main(
        ["sacc-real", str(path), "--spectra", str(tmp_path / "cl.npz")]
        + ["--covariance", str(tmp_path / "cov.npz"), "--out", str(out)]
        + (["--lmax", "25000"] if beyond else [])
    )
    from sp_validation.cloe.probe import build_model

    model = build_model(
        pipeline_3x2pt._probe_config(survey, "real", xi_lmax=None if beyond else lmax),
        pipeline_3x2pt._cut_config(survey, "first", ["GG", "GL", "LL"], "real"),
        sacc_io.load(out, blind="none"),
        list(survey.priors),
        survey.fixed,
    )
    theta = np.array([survey.point[name] for name in model.names])
    predicted = np.asarray(model.model(theta))
    np.testing.assert_allclose(predicted, model.data, rtol=1e-4, atol=1e-9)


def test_chain_readers_see_the_correlated_parameters(tmp_path):
    """A chain samples the shear biases through unit Gaussians; ``draw`` and
    ``reduce`` return the biases themselves."""
    _, survey = _survey(tmp_path)
    (t,) = survey.correlated
    rng = np.random.default_rng(3)
    names = [n for n in survey.priors if n not in t.latent]
    columns = ["logweight", "loglikelihood", *names, *t.latent]
    samples = rng.standard_normal((4000, len(columns)))
    samples[:, 0] = 0
    for k, n in enumerate(names):
        samples[:, k + 2] = survey.truth[n] + 1e-3 * samples[:, k + 2]
    chain = dict(columns=np.array(columns), samples=samples, wall=1.0)

    point, there = recovery_3x2pt.draw(survey, chain, 1)
    biases = [point[n] for n in t.parameters]
    assert np.all(np.array(biases) != 0)
    assert [there.truth[n] for n in t.parameters] == biases

    np.savez(tmp_path / "chain.npz", **chain)
    row = recovery_3x2pt.reduce(survey, tmp_path / "chain.npz", survey.truth)
    at = [row["names"].index(n) for n in t.parameters]
    assert row["sd"][at] == pytest.approx(0.008, rel=0.05)


def test_real_prediction_of_unbiased_mocks_has_no_shift(tmp_path):
    """Mocks whose fields hold the input spectra move no parameter in real space."""
    _, survey = _survey(tmp_path)
    cl = pipeline_3x2pt.spectra(survey)[0]
    n = len(survey.fields)
    held = np.zeros((n, n, cl.shape[1]))
    for x, (a, b) in zip(cl, survey.pairs):
        i, j = survey.fields.index(a), survey.fields.index(b)
        held[i, j] = held[j, i] = x
    clip = {f"g{i}_g{i}": np.ones(cl.shape[1]) for i in range(survey.n_lens)}
    x = recovery_3x2pt.expectation(survey, None, held, clip, "real")
    cov = np.diag((0.1 * np.abs(x).ravel() + 1e-7) ** 2)
    out = recovery_3x2pt.predict(
        survey,
        survey.sacc_real(x, cov=cov),
        "first",
        ["GG", "GL", "LL"],
        dict(full=cov),
        x,
        space="real",
        xi_lmax=survey["lmax"],
    )
    rows = out["parameters"].values()
    assert max(abs(r["shift"]) for r in rows) < 0.01
    assert all(0 <= r["scatter_full"] < 1 for r in rows)


def test_summary_of_a_chain_names_its_blind():
    columns = ["logweight", "loglikelihood", *pipeline_3x2pt.DERIVED]
    samples = np.random.default_rng(1).normal(0.8, 0.02, (2000, len(columns)))
    samples[:, 0] = 0
    summary = pipeline_3x2pt.summarise(columns, samples, "toy")
    assert summary["blind"] == "toy"
    for name in pipeline_3x2pt.DERIVED:
        assert summary[name] == pytest.approx([0.8, 0.02], abs=0.002)
