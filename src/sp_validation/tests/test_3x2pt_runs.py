"""The 3x2pt run files and the workflow's plan for them, without running a step."""

import itertools
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
PAPER = REPO / "papers/tomographic/3x2pt"
SNAKEMAKE = os.environ.get("SPV_TEST_SNAKEMAKE") or shutil.which("snakemake")

pytestmark = pytest.mark.skipif(
    not PAPER.is_dir(), reason="the papers directory is not installed"
)
planned = pytest.mark.skipif(not SNAKEMAKE, reason="needs snakemake")


def _unions():
    path = PAPER / "config/runs/unions.yaml"
    return yaml.safe_load(path.read_text())["threextwopt"]["runs"]["unions"]


def test_unions_run_fits_the_real_sky_under_the_shear_analysis_blind():
    from sp_validation.cloe.survey import Survey

    run = _unions()
    assert run["blind"] == "unions"
    for chain in run["chains"].values():
        # the mocks hold no power above their band limit; the sky does
        assert chain.get("xi_lmax", 25000) >= 25000
    recipe = yaml.safe_load((REPO / run["survey"]).read_text())
    survey = Survey(recipe).model(run["model"])
    assert survey["probe"]["exact"] == ["GG"] and survey["probe"]["rsd"]
    assert survey["sources"]["release"] == "v2.0.1"


def test_unions_priors_hold_every_point_the_blind_can_hide():
    """A hidden point outside the prior box is one the blinded chains cannot reach: they
    pile up on the box's walls and miss the hidden S8."""
    import jax.numpy as jnp

    from sp_validation import blinding
    from sp_validation.cloe.cosmology import Basis
    from sp_validation.cloe.theory import normalize_cosmology

    recipe = yaml.safe_load((PAPER / "config/unions_v2_lsx.yaml").read_text())
    priors = recipe["models"]["data"]["priors"]["cosmology"]
    for ds8, dom in itertools.product((-0.075, 0.075), (-0.1, 0.1)):
        point = blinding.fiducial()
        point["S8"] += ds8
        point["Omega_m"] += dom
        names = normalize_cosmology(point)
        at = Basis.from_names(names).resolve(
            lambda name, default: jnp.asarray(names.get(name, default), float),
            log_t=jnp.asarray(names["HMCode_logT_AGN"], float),
            n_nu=1,
            nonlinear_model="mead2020_feedback",
        )
        for name in ("logA", "omch2"):
            assert priors[name]["min"] < float(at[name]) < priors[name]["max"], name


def test_unions_source_nz_holds_the_calibrated_tail():
    """The source n(z) is found from the recipe, whatever the working directory, and
    2 to 3% of each bin is above z 1.5."""
    recipe = yaml.safe_load((PAPER / "config/unions_v2_lsx.yaml").read_text())
    table = PAPER / "config" / recipe["releases"]["v2.0.1"]["nz"]
    modes = PAPER / "config" / recipe["models"]["data"]["probe"]["nz_modes"]
    lenses = PAPER / "config" / recipe["models"]["data"]["lenses"]["nz"]
    # the modes are deviations about the two tables
    assert table.parent == modes.parent == lenses.parent
    z, *bins = np.loadtxt(table).T
    assert len(bins) == 4
    for n in bins:
        tail = np.trapezoid(n * (z > 1.5), z) / np.trapezoid(n, z)
        assert 0.015 < tail < 0.04


def test_every_recorded_chain_declares_its_blind():
    outputs = yaml.safe_load((PAPER / "astra.yaml").read_text())["outputs"]
    chains = [
        step
        for o in outputs.values()
        for step in o.get("recipe", {}).get("command", "").split("&&")
        if "pipeline_3x2pt chain" in step
    ]
    assert chains and all("--blind " in step for step in chains)


def test_release_and_lsx_files_become_the_pipelines_catalogues(tmp_path):
    ten = np.arange(10)
    np.savez(tmp_path / "galaxies.npz", ra=ten, bin=ten % 4)
    np.savez(tmp_path / "lens.npz", ra=ten, dec=ten, w=ten, shell=ten)
    command = [sys.executable, str(PAPER / "unions/convert.py")]
    command += ["--galaxies", str(tmp_path / "galaxies.npz")]
    command += ["--lsx", str(tmp_path / "lens.npz"), "--out", str(tmp_path / "out")]
    subprocess.run([*command, "--blind", "toy"], check=True)
    sources = np.load(tmp_path / "out/sources.npz")
    assert str(sources["blind"]) == "toy"
    np.testing.assert_array_equal(sources["bin"], ten % 4)
    lenses = np.load(tmp_path / "out/lenses.npz")
    np.testing.assert_array_equal(lenses["bin"], ten // 2)
    refused = subprocess.run([*command, "--blind", "none"], capture_output=True)
    assert refused.returncode != 0


def _plan(tmp, runs):
    """Snakemake's dry run of ``runs``: (exit code, what it printed)."""
    (tmp / "lens.txt").write_text("0 1\n1 1\n")
    (tmp / "source.txt").write_text("0 1\n1 1\n")
    recipe = dict(
        lenses=dict(nz="lens.txt"),
        sources=dict(release="r"),
        releases=dict(r=dict(nz="source.txt")),
    )
    (tmp / "recipe.yaml").write_text(yaml.safe_dump(recipe))
    for run in runs.values():
        run.update(
            survey=str(tmp / "recipe.yaml"), chains=dict(real=dict(space="real"))
        )
    config = tmp / "config.yaml"
    block = dict(output_dir=str(tmp / "out"), runs=runs)
    config.write_text(yaml.safe_dump(dict(threextwopt=block)))
    done = subprocess.run(
        [SNAKEMAKE, "--dry-run", "--printshellcmds", "--cores", "1"]
        + ["--workflow-profile", "none", "--configfile", str(config)]
        + ["-s", str(REPO / "workflow/threextwopt/Snakefile"), "threextwopt"],
        cwd=tmp,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    return done.returncode, done.stdout


@planned
def test_drawn_skies_are_scored_against_what_their_fields_hold(tmp_path):
    seeds = dict(narcissus=dict(seeds="1:2"))
    code, plan = _plan(tmp_path, dict(sky=dict(blind="none", catalogues=seeds)))
    assert code == 0, plan
    assert "rule x3_vectors" in plan and "--clip " in plan
    (measure, *_) = [p for p in plan.split("rule ") if p.startswith("x3_measure")]
    assert "source.txt" in measure and "lens.txt" in measure
    # the finite randoms add noise to the real-space estimator alone
    (gaussian,) = [p for p in plan.splitlines() if "covariance-real" in p]
    assert "--randoms" in gaussian


@planned
def test_a_blinded_rehearsal_on_several_skies_is_planned_without_scores(tmp_path):
    record = tmp_path / "toy.blind.json"
    run = dict(blind=str(record), catalogues=dict(narcissus=dict(seeds="1:2")))
    code, plan = _plan(tmp_path, dict(sky=run))
    assert code != 0 and "no record of the blind" in plan
    record.touch()
    code, plan = _plan(tmp_path, dict(sky=run))
    assert code == 0, plan
    assert "rule x3_chain" in plan
    assert "rule x3_vectors" not in plan and "rule x3_recovery" not in plan
