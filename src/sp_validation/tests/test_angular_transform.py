"""The transform from spectra to angles that the library takes when none is named."""

from types import SimpleNamespace

import numpy as np
import numpy.testing as npt
import pytest
import yaml

from sp_validation import blinding, cloe, pipeline_3x2pt, sacc_io
from sp_validation.cloe.probe import build_model
from sp_validation.cloe.survey import Survey

LOGA = 3.044
FIXED = dict(omch2=0.12, ombh2=0.022, h=0.67, n_s=0.96, m_nu=0.06, HMCode_logT_AGN=7.7)
RECIPE = dict(
    cosmology=dict(FIXED, logA=LOGA),
    probe=dict(engine="cosmopower_mead2020_feedback"),
    lenses=dict(bias=[]),
    sources={},
    priors=dict(
        cosmology=dict(logA=dict(dist="flat", min=2.5, max=3.5)), lenses={}, sources={}
    ),
    fixed=FIXED,
    real_cuts=dict(all={}),
)


@pytest.fixture(scope="module")
def vector():
    """The shear correlation functions of one source bin at five angles."""
    z = np.arange(0.005, 2.0, 0.01)
    theta = np.geomspace(10.0, 100.0, 5)
    s = sacc_io.new_sacc([(z, np.exp(-0.5 * ((z - 0.8) / 0.2) ** 2))])
    zero = np.zeros(5)
    sacc_io.add_xi(s, (0, 0), theta, zero, zero, grid="reporting", theta_nom=theta)
    s.add_covariance(np.eye(10))
    return s


@pytest.fixture(scope="module")
def chain(vector, tmp_path_factory):
    """The likelihood of the chain that the pipeline's command starts in real space."""
    tmp, built = tmp_path_factory.mktemp("chain"), []

    def run_chain(config):
        given = config.probe, config.scale_cuts, vector, ["logA"]
        built.append(build_model(*given, config.fixed_parameters))
        columns = ["logweight", "loglike", *pipeline_3x2pt.DERIVED]
        return SimpleNamespace(columns=columns, samples=np.zeros((1, 5)))

    (tmp / "recipe.yaml").write_text(yaml.safe_dump(RECIPE))
    sacc_io.save(vector, tmp / "vector.sacc", blind=blinding.NONE)
    command = "chain {0}/recipe.yaml --sacc {0}/vector.sacc --blind none"
    command += " --space real --cut all --out {0}/chain.npz"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("cloerun.chain.run_chain", run_chain)
        patch.setattr(Survey, "n_source", 1)
        pipeline_3x2pt.main(command.format(tmp).split())
    return built[0]


def _vector(s, **transform):
    return cloe.DataVector.from_sacc(s, **transform)


def _likelihood(s, probe=RECIPE["probe"]):
    return build_model(probe, dict(statistic="xi"), s, ["logA"], FIXED).vector


def _step_of_the_pipeline(s):
    return _likelihood(s, pipeline_3x2pt._probe_config(Survey(RECIPE), "real"))


@pytest.mark.parametrize("library", [_vector, _likelihood, _step_of_the_pipeline])
def test_the_library_transforms_as_the_chain_does(library, vector, chain):
    """A vector or a likelihood made without naming a transform is compared with a
    chain, so its operators are the chain's."""
    npt.assert_allclose(library(vector).operators, chain.vector.operators, atol=1e-6)


def test_a_prediction_transforms_as_the_chain_does(vector, chain):
    """A prediction made without naming a transform is the chain's model."""
    prediction = cloe.predict(dict(FIXED, logA=LOGA), vector)
    npt.assert_allclose(prediction, chain.fill([LOGA]), rtol=1e-5)


@pytest.mark.parametrize("other", ["points", "hankel"])
def test_a_chain_averages_the_full_sky_over_each_bin(other, vector, chain):
    """The full or the flat sky at one angle per bin is another model."""
    at_one_angle = _vector(vector, xi_operator=other).operators
    assert not np.allclose(chain.vector.operators, at_one_angle, 0.01, 0)
