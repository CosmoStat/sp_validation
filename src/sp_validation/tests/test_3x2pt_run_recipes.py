"""Each 3x2pt run file names a recipe, the variation of it that the run's steps use,
and for each chain a scale cut and perhaps a variation of its own. Every step loads its
variation, and every chain can be built from it."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from sp_validation import data_roots, measure_3x2pt, pipeline_3x2pt
from sp_validation.cloe.probe import build_model
from sp_validation.cloe.survey import Survey

REPO = Path(__file__).resolve().parents[3]
RUNS = REPO / "papers/tomographic/3x2pt/config/runs"

pytestmark = pytest.mark.skipif(
    not RUNS.is_dir(), reason="the papers directory is not installed"
)


def _runs(name):
    return yaml.safe_load((RUNS / f"{name}.yaml").read_text())["threextwopt"]["runs"]


@pytest.fixture
def load(tmp_path, monkeypatch):
    """The survey of a run in one variation of its recipe, from the repository alone:
    what a recipe names under a data root is not looked for, and toy n(z) and four
    source bins stand for it. Few bands and angles keep it quick."""

    def nz(survey):
        return {f: np.exp(-0.5 * ((survey.z - 0.6) / 0.1) ** 2) for f in survey.fields}

    nowhere = dict(declared=set(), resolved={})
    monkeypatch.setattr(data_roots, "roots", lambda _: nowhere)  # each stays ${...}
    monkeypatch.setattr(Survey, "nz", property(nz))
    numbers = tmp_path / "survey.json"
    numbers.write_text(json.dumps(dict(samples={f"bin{i}": {} for i in (1, 2, 3, 4)})))

    def load(run, model):
        survey = Survey.load(REPO / run["survey"], model, survey=str(numbers))
        if "${" in survey["probe"].get("nz_modes", ""):
            del survey.recipe["probe"]["nz_modes"]
        survey.recipe["bands"]["n"], survey.recipe["theta"]["nbins"] = 10, 6
        return survey

    return load


def _likelihood(survey, chain, xi_lmax):
    """What the step ``chain`` samples, for an empty vector of the survey's layout."""
    space, families = chain["space"], chain.get("families", "GG,GL,LL").split(",")
    if space == "real":
        shape = len(survey.real_blocks), len(survey.theta_nom)
        s = survey.sacc_real(np.zeros(shape), cov=np.eye(np.prod(shape)))
    else:
        shape = len(survey.pairs), len(survey.binning)
        windows = np.broadcast_to(survey.binning, (shape[0], *survey.binning.shape))
        s = survey.sacc(np.zeros(shape), windows, np.eye(np.prod(shape)))
    like = build_model(
        pipeline_3x2pt._probe_config(survey, space, xi_lmax=xi_lmax),
        pipeline_3x2pt._cut_config(survey, chain.get("cut", "first"), families, space),
        s,
        list(survey.priors),
        survey.fixed,
    )
    fitted = {"".join(sorted(a[0] + b[0])) for a, b in like.vector.pairs}
    assert fitted == set(families)  # the cut leaves points of each
    return like


@pytest.mark.parametrize("name", sorted(path.stem for path in RUNS.glob("*.yaml")))
def test_every_chain_of_a_run_can_start(name, load):
    """A block that the code does not know stops every step of a run at once; an option
    that the measurement or the likelihood refuses stops it hours later, at that step."""
    for run in _runs(name).values():
        measure_3x2pt.settings(load(run, run.get("model")))
        for chain in run["chains"].values():
            survey = load(run, chain.get("model", run.get("model")))
            _likelihood(survey, chain, xi_lmax=200)


def test_the_unions_chains_predict_xi_to_multipole_25000(load):
    """The mocks hold no power above multipole 2600 and their chains stop there. The sky
    does, and a chain that stops as early misfits its small scales, whether the run, the
    recipe it shares with the mocks or a default sets the limit."""
    run = _runs("unions")["unions"]
    chains = [c for c in run["chains"].values() if c["space"] == "real"]
    assert chains
    for chain in chains:
        survey = load(run, chain.get("model", run.get("model")))
        clustering = dict(chain, families="GG")  # one family shows the limit of all
        like = _likelihood(survey, clustering, chain.get("xi_lmax"))
        assert like.vector.ells[-1] >= 25000
