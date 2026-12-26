"""Each 3x2pt run file names a recipe, the variation of it that the run's steps use,
and for each chain a scale cut and perhaps a variation of its own. Every step loads its
variation, and every chain can be built from it."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from sp_validation import data_roots, measure_3x2pt, null_tests_3x2pt, pipeline_3x2pt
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


def _vector(survey, space):
    """An empty vector of the survey's layout."""
    if space == "real":
        shape = len(survey.real_blocks), len(survey.theta_nom)
        return survey.sacc_real(np.zeros(shape), cov=np.eye(np.prod(shape)))
    shape = len(survey.pairs), len(survey.binning)
    windows = np.broadcast_to(survey.binning, (shape[0], *survey.binning.shape))
    return survey.sacc(np.zeros(shape), windows, np.eye(np.prod(shape)))


def _likelihood(survey, chain, xi_lmax):
    """What the step ``chain`` samples, for an empty vector."""
    space, families = chain["space"], chain.get("families", "GG,GL,LL").split(",")
    s = _vector(survey, space)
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


@pytest.mark.parametrize("name", sorted(path.stem for path in RUNS.glob("*.yaml")))
def test_the_scales_a_run_cuts_give_its_shear_ratios(name, load):
    """The measurement takes them before it saves its vector, hours in, at the cut of
    the first real chain that fits the lensing."""
    for run in _runs(name).values():
        cuts = [
            c.get("cut", "first")
            for c in run["chains"].values()
            if c["space"] == "real" and "GL" in c.get("families", "GG,GL,LL")
        ]
        if cuts:
            survey = load(run, run.get("model"))
            rows = null_tests_3x2pt.ratio_rows(survey, _vector(survey, "real"), cuts[0])
            assert rows


@pytest.mark.parametrize(
    "model", ["rehearsal_50t", "rehearsal_1000t", "full_area_data"]
)
def test_the_full_area_is_fitted_with_the_model_for_the_real_sky(model, load):
    run = dict(survey="papers/tomographic/3x2pt/config/unions_full_area_lsx.yaml")
    unions = _runs("unions")["unions"]
    ours, theirs = load(run, model), load(unions, unions["model"])
    release = ours.recipe["sources"].pop("release")
    assert release in ours.recipe["releases"]
    del theirs.recipe["sources"]["release"], ours.recipe["releases"]
    del theirs.recipe["releases"]
    # Full-area five-band per-bin scale cuts tighten relative to v2.0.1; all other
    # cuts (first, conservative, aggressive) and model settings stay identical.
    for cut_group in ("cuts", "real_cuts"):
        for r in (ours.recipe, theirs.recipe):
            for key in [k for k in r.get(cut_group, {}) if k.startswith("per_bin")]:
                del r[cut_group][key]
    assert ours.recipe == theirs.recipe
    for path in ("survey", "footprint"):
        recipe = yaml.safe_load((REPO / run["survey"]).read_text())
        assert recipe["releases"][release][path].startswith("${unions_products}/")


@pytest.mark.parametrize("name", sorted(path.stem for path in RUNS.glob("*.yaml")))
def test_recipe_3x2pt_matches_survey_load_for_every_run(name, monkeypatch):
    """Host DAG planning (``recipe_3x2pt``) and container ``Survey.load`` resolve
    identical n(z), mode, correction, and clustering-weight dependencies."""
    from sp_validation import recipe_3x2pt

    nowhere = dict(declared=set(), resolved={})
    monkeypatch.setattr(data_roots, "roots", lambda _: nowhere)
    monkeypatch.setattr("sp_validation.cloe.survey.localise", lambda r: r)

    for run in _runs(name).values():
        path = REPO / run["survey"]
        models = {run.get("model")} | {
            c.get("model", run.get("model")) for c in run["chains"].values()
        }
        for model in models:
            loaded = recipe_3x2pt.load_recipe(
                path, model, load_yaml=data_roots.load_yaml
            )
            survey = Survey.load(path, model)
            assert loaded == survey.recipe
            assert recipe_3x2pt.resolve_sources(loaded) == survey["sources"]
            expected_nz = [
                p
                for p in (survey["lenses"].get("nz"), survey["sources"].get("nz"))
                if p
            ]
            assert recipe_3x2pt.nz_tables(loaded) == expected_nz
            expected_modes = (
                [survey["probe"]["nz_modes"]] if survey["probe"].get("nz_modes") else []
            )
            assert recipe_3x2pt.nz_mode_tables(loaded) == expected_modes


def test_recipe_3x2pt_checks_misspelled_models_and_null_blocks(tmp_path):
    """Non-strict loading ignores a model name only on recipes without a
    ``models:`` block, still raising on misspelled models in real recipes, and
    tolerates explicit ``null`` blocks."""
    from sp_validation import recipe_3x2pt

    minimal = tmp_path / "minimal.yaml"
    minimal.write_text("lenses: null\nsources: null\nmodels: null\n")
    loaded = recipe_3x2pt.load_recipe(
        minimal, "data", load_yaml=data_roots.load_yaml, strict_model=False
    )
    assert recipe_3x2pt.nz_tables(loaded) == []
    assert recipe_3x2pt.nz_mode_tables(loaded) == []
    assert recipe_3x2pt.correction_tables(loaded, "real") == []
    assert recipe_3x2pt.clustering_weight_tables(loaded) == []

    real = tmp_path / "real.yaml"
    real.write_text("models:\n  data: {}\n")
    with pytest.raises(KeyError):
        recipe_3x2pt.load_recipe(
            real, "typo", load_yaml=data_roots.load_yaml, strict_model=False
        )
