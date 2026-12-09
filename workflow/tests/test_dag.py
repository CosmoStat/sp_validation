"""DAG properties, checked through the host launcher (see conftest.py)."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from conftest import (
    REPO,
    SEEDED,
    UNDECLARED,
    VERSIONS,
    _load_module,
    on_candide,
    parse_jobs,
)


@pytest.fixture(scope="module")
def forced(toy):
    """``snakemake -F -n all`` on the toy: its output and every job it schedules."""
    result = toy.snakemake("-F", "-n", "all")
    assert result.returncode == 0, result.stdout
    return result.stdout, parse_jobs(result.stdout)


@pytest.fixture(scope="module")
def grids(toy):
    return toy.common.xi_grids(toy.config, toy.config["fiducial"])


def test_assemble_resolves(toy):
    """Each terminal file gathers every part and the analytic covariances.

    The ξ± block takes the OneCovariance covariance on the reporting grid, and the
    harmonic block is the part on the fiducial harmonic binning with the
    NaMaster covariance of that same binning.
    """
    result = toy.snakemake("-n", "assemble_sacc_all")
    assert result.returncode == 0, result.stdout
    jobs = [j for j in parse_jobs(result.stdout) if j.rule == "assemble_sacc"]
    grids = toy.common.xi_grids(toy.config, toy.config["fiducial"])
    reporting = toy.common.grid_binning(grids["reporting"])
    harmonic = toy.common.pseudo_cl_tag(toy.config)
    assert sorted(j.wildcards["version"] for j in jobs) == sorted(VERSIONS)
    for job in jobs:
        version = job.wildcards["version"]
        assert [Path(o).name for o in job.output] == [f"{version}.sacc"]
        assert {Path(f).name for f in job.input} == {
            f"{version}_xi_{reporting}.sacc",
            toy.covariances[version, "ng"].name,
            f"pseudo_cl_{version}_{harmonic}.sacc",
            f"pseudo_cl_cov_{version}_{harmonic}.fits",
            f"{version}_cosebis.sacc",
            f"{version}_pure_eb.sacc",
            f"rho_tau_{version}_tomo_bin_all_{reporting}.sacc",
        }, job.input


def test_tomographic_assembly_resolves(toy, grids):
    version = VERSIONS[0]
    target = toy.cosmo_val / f"{version}_tomo.sacc"
    # The toy supplies precomputed OneCovariance inputs, as for the non-tomo DAG.
    mask = "_masked" if toy.config["covariance"].get("default_masked") else ""
    for gaussian, grid in (("ng", grids["reporting"]), ("g", grids["integration"])):
        path = Path(
            toy.common.covariance_path(
                version,
                gaussian,
                grid["min_sep"],
                grid["max_sep"],
                grid["nbins"],
                mask,
                "_tomo",
            )
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    result = toy.snakemake("-n", str(target))
    assert result.returncode == 0, result.stdout
    jobs = parse_jobs(result.stdout)
    (assembly,) = [j for j in jobs if j.rule == "assemble_sacc"]
    reporting = toy.common.grid_binning(grids["reporting"])
    integration = toy.common.grid_binning(grids["integration"])
    harmonic = toy.common.pseudo_cl_tag(toy.config)
    names = {Path(f).name for f in assembly.input}
    assert {
        f"{version}_xi_{reporting}_tomo.sacc",
        f"pseudo_cl_{version}_{harmonic}_tomo.sacc",
        f"pseudo_cl_cov_{version}_{harmonic}_tomo.fits",
        f"{version}_cosebis_tomo.sacc",
        f"{version}_pure_eb_tomo.sacc",
        f"rho_tau_{version}_tomo_bin_all_{reporting}_tomo.sacc",
    } <= names
    assert any(name.endswith("_tomo.dat") for name in names)
    for rule in ("cv_cosebis", "cv_pure_eb"):
        (job,) = [j for j in jobs if j.rule == rule]
        inputs = {Path(f).name for f in job.input}
        assert f"{version}_xi_{integration}_tomo.sacc" in inputs
        assert any(name.endswith("_tomo.dat") for name in inputs)

    named = toy.snakemake(
        "-n", "assemble_sacc_tomo", config=[f'versions=["{version}"]']
    )
    assert named.returncode == 0, named.stdout
    (named_assembly,) = [
        j for j in parse_jobs(named.stdout) if j.rule == "assemble_sacc"
    ]
    assert [Path(o).name for o in named_assembly.output] == [f"{version}_tomo.sacc"]


def test_xi_leaves_a_measurement_only_as_a_part(toy, forced, grids):
    """No job reads or writes a ξ± text dump; the ξ± figures draw the parts."""
    jobs = forced[1]
    dumps = [
        f for j in jobs for f in j.input + j.output if re.search(r"_xi_.*\.txt$", f)
    ]
    assert not dumps, dumps
    reporting = toy.common.grid_binning(grids["reporting"])
    for rule in ("cv_plot_2pcf", "cv_ratio_xi_sys_xi"):
        (job,) = [j for j in jobs if j.rule == rule]
        assert {Path(f).name for f in job.input if "_xi_" in Path(f).name} == {
            f"{v}_xi_{reporting}.sacc" for v in VERSIONS
        }, job.input


def test_one_integration_grid(toy, forced, grids):
    """COSEBIs and pure-E/B share the integration-grid part and its covariance."""
    jobs = forced[1]
    tag = toy.common.grid_binning(grids["integration"])
    for version in VERSIONS:
        by_rule = {
            j.rule: set(j.input) for j in jobs if j.wildcards.get("version") == version
        }
        part = str(toy.cosmo_val / f"{version}_xi_{tag}.sacc")
        covariance = str(toy.covariances[version, "g"])
        assert by_rule["cv_cosebis"] == {part, covariance}, by_rule["cv_cosebis"]
        assert by_rule["cv_pure_eb"] == {part, covariance}, by_rule["cv_pure_eb"]


def test_a_blind_flip_reruns_the_catalogues_parts(toy, grids, tmp_path):
    """A part's params carry its catalogue's blind, so declaring the catalogue
    public reruns the part and nothing else does."""
    env = toy.env | {"COSMO_VAL": str(tmp_path / "cosmo_val")}
    reporting = toy.common.grid_binning(grids["reporting"])
    part = tmp_path / "cosmo_val" / f"{VERSIONS[0]}_xi_{reporting}.sacc"
    # Records the job's params; the output itself must exist to be touched.
    touched = toy.snakemake("--touch", str(part), env=env)
    assert touched.returncode == 0, touched.stdout
    part.parent.mkdir(exist_ok=True)
    part.touch()

    def scheduled():
        result = toy.snakemake("-n", str(part), env=env)
        assert result.returncode == 0, result.stdout
        return [j.rule for j in parse_jobs(result.stdout)], result.stdout

    rules, output = scheduled()
    assert rules == [], output
    cat_config = toy.root / "cosmo_val" / "cat_config.yaml"
    declared = cat_config.read_text()
    flipped = yaml.safe_load(declared)
    flipped[VERSIONS[0]]["blind"] = "none"
    cat_config.write_text(yaml.safe_dump(flipped))
    try:
        rules, output = scheduled()
    finally:
        cat_config.write_text(declared)
    assert rules == ["xi"], output
    assert "params have changed" in output.lower(), output


def test_a_seed_variant_reads_its_entrys_template(toy, grids):
    """``<entry>_seed<N>`` measures the catalogue its entry's template names for
    seed N."""
    reporting = toy.common.grid_binning(grids["reporting"])
    part = toy.cosmo_val / f"{SEEDED}_seed3_xi_{reporting}.sacc"
    catalogue = toy.rundir / "painted" / "seed_00003" / "calibrated_none.h5"
    catalogue.parent.mkdir(parents=True)
    catalogue.touch()
    try:
        result = toy.snakemake("-n", str(part))
    finally:
        catalogue.unlink()
    assert result.returncode == 0, result.stdout
    (job,) = parse_jobs(result.stdout)
    assert job.rule == "xi"
    assert job.input == ["painted/seed_00003/calibrated_none.h5"], job.input


def test_a_launch_stops_on_a_catalogue_declaring_no_blind(toy):
    result = toy.snakemake(
        "-n", "assemble_sacc_all", config=[f'versions=["{UNDECLARED}"]']
    )
    assert result.returncode != 0, result.stdout
    assert "declares no `blind:`" in result.stdout, result.stdout
    assert "rule assemble_sacc" not in result.stdout


@pytest.mark.parametrize("named", [True, False], ids=["named", "unnamed"])
def test_outputs_stay_in_the_output_roots(toy, named):
    """Nothing the suite declares lands outside the configured output roots.

    A launch that names no COSMO_VAL writes into its own checkout's
    cosmo_val/output.
    """
    env = toy.env if named else {k: v for k, v in toy.env.items() if k != "COSMO_VAL"}
    cosmo_val = toy.cosmo_val if named else toy.root / "cosmo_val" / "output"
    result = toy.snakemake("-n", "all", env=env)
    assert result.returncode == 0, result.stdout
    roots = [
        r.resolve() for r in (cosmo_val, toy.cosmo_inference, toy.rundir / "results")
    ]
    outputs = [Path(o) for j in parse_jobs(result.stdout) for o in j.output]
    assert outputs, result.stdout
    strays = [
        o
        for o in outputs
        if not any((toy.rundir / o).resolve().is_relative_to(r) for r in roots)
    ]
    assert not strays, strays


@pytest.mark.parametrize("root", ["COSMO_VAL", "COSMO_INFERENCE"])
def test_every_spelling_of_an_output_root_declares_the_same_paths(toy, tmp_path, root):
    """Snakemake keys its persistence records by path string, so a symlinked
    spelling of an output root declares the tree's resolved paths."""
    tree = Path(toy.env[root]).resolve()
    link = tmp_path / "link"
    link.symlink_to(tree, target_is_directory=True)
    result = toy.snakemake("-n", "all", env={**toy.env, root: str(link)})
    assert result.returncode == 0, result.stdout
    declared = [f for j in parse_jobs(result.stdout) for f in j.input + j.output]
    assert any(f.startswith(f"{tree}/") for f in declared), declared
    assert not [f for f in declared if f.startswith(f"{link}/")], declared


def test_output_roots_take_the_plain_spelling(toy):
    """A root given as /automnt/<disk>/... is declared as /<disk>/..., the one
    spelling every node has, on any host: a job step re-derives the launch's
    paths on its own node, and the node that owns a disk has neither
    /automnt/<disk> nor a /<disk> link to it, like the disk no host has here.
    A file target named in the plain spelling resolves, and no declared path
    lies under /automnt."""
    tree = Path("/n00data0/spv-dag-toy")  # a dry-run creates nothing
    env = {
        **toy.env,
        "COSMO_VAL": f"/automnt{tree}/val",
        "COSMO_INFERENCE": f"/automnt{tree}/inference",
    }
    common = _load_module(toy.root / "workflow" / "common.py", "plain_common", env)
    assert (common.COSMO_VAL, common.COSMO_INFERENCE) == (
        tree / "val",
        tree / "inference",
    )
    grids = toy.common.xi_grids(toy.config, toy.config["fiducial"])
    reporting = toy.common.grid_binning(grids["reporting"])
    target = tree / "val" / f"{VERSIONS[0]}_xi_{reporting}.sacc"
    result = toy.snakemake("-n", str(target), env=env)
    assert result.returncode == 0, result.stdout
    declared = [f for j in parse_jobs(result.stdout) for f in j.input + j.output]
    assert str(target) in declared, declared
    assert not [f for f in declared if f.startswith("/automnt/")], declared


def _apptainer_stub(tmp_path):
    """A PATH entry that answers where apptainer is not installed.

    The candide profile deploys with apptainer, whose version Snakemake reads
    even when it runs no job.
    """
    apptainer = tmp_path / "bin" / "apptainer"
    apptainer.parent.mkdir()
    apptainer.write_text("#!/bin/sh\necho apptainer version 1.3.4\n")
    apptainer.chmod(0o755)
    return apptainer.parent


def test_a_job_needs_no_launch_cache(toy, tmp_path):
    """A job starts on a node where the launch's XDG cache cannot exist.

    Jobs inherit the launching shell's environment, whose XDG_CACHE_HOME may be
    node-local. Under the candide profile, a Snakemake that cannot create that
    cache still starts, and a job's environment carries no XDG_CACHE_HOME for
    the Snakemake its job step starts.
    """
    blocker = tmp_path / "a-file"
    blocker.touch()
    candide = toy.root / "workflow" / "profiles" / "candide"
    result = toy.snakemake(
        "-n",
        "--profile",
        str(candide),
        "assemble_sacc_all",
        env=toy.env
        | {
            "XDG_CACHE_HOME": str(blocker / "cache"),
            "PATH": f"{_apptainer_stub(tmp_path)}{os.pathsep}{toy.env['PATH']}",
        },
    )
    assert result.returncode == 0, result.stdout

    snakefile = tmp_path / "Snakefile"
    snakefile.write_text(
        f"import sys\nsys.path.insert(0, {str(toy.root / 'workflow')!r})\n"
        "import common\n\n"
        'rule job:\n    output: "env.txt"\n'
        '    shell: "printenv XDG_CACHE_HOME > {output} || true"\n'
    )
    result = toy.snakemake(
        "-s",
        str(snakefile),
        "--directory",
        str(tmp_path),
        env=toy.env | {"XDG_CACHE_HOME": str(tmp_path / "launch-cache")},
    )
    assert result.returncode == 0, result.stdout
    assert (tmp_path / "env.txt").read_text() == ""


def _real_dry_run(rundir, targets):
    env = {k: v for k, v in os.environ.items() if k != "SNAKEMAKE_PROFILE"}
    env.update(PYTHONUNBUFFERED="1", PYTHONNOUSERSITE="1")
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "snakemake",
            "-n",
            "--profile",
            str(REPO / "workflow" / "profiles" / "candide"),
            *targets,
        ],
        cwd=REPO / rundir,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=600,
        check=False,
    )


@pytest.mark.candide
@on_candide
@pytest.mark.parametrize(
    "rundir, targets",
    [
        ("cosmo_val", ["assemble_sacc_all"]),
        ("papers/non_tomographic/bmodes", ["paper"]),
    ],
    ids=["cosmo_val", "bmodes"],
)
def test_papers_resolve_on_candide(rundir, targets):
    """The real paper DAGs resolve against the real catalogues and your image."""
    result = _real_dry_run(rundir, targets)
    assert result.returncode == 0, result.stdout


def test_the_assemble_stage_builds_the_recipes_collection(toy, tmp_path):
    """The collection rule reads the recipe's inputs and declares only
    ``collection.properties``, which a build writes last."""
    recipe = tmp_path / "recipe.yaml"
    inputs = dict(
        shapes=tmp_path / "shapes",
        photopipe_extract=tmp_path / "extract",
        specz_matches=tmp_path / "specz.cat",
        specz_compilation=tmp_path / "asc",
        collection=tmp_path / "collection",
    )
    for path in (
        inputs["shapes"],
        inputs["photopipe_extract"],
        inputs["specz_compilation"],
    ):
        path.mkdir()
    (inputs["shapes"] / "hats.properties").touch()
    (inputs["photopipe_extract"] / "COMPLETE").touch()
    inputs["specz_matches"].touch()
    recipe.write_text(yaml.safe_dump({key: str(path) for key, path in inputs.items()}))

    result = toy.snakemake(
        "-n",
        "-s",
        str(toy.root / "workflow" / "assemble" / "Snakefile"),
        config=[f"assemble={{recipe: {recipe}}}"],
        cwd=toy.root,
    )
    assert result.returncode == 0, result.stdout
    (job,) = [j for j in parse_jobs(result.stdout) if j.rule == "collection"]
    assert job.output == [str(inputs["collection"] / "collection.properties")]
    assert str(inputs["photopipe_extract"] / "COMPLETE") in job.input


def test_the_bin_responses_follow_the_sample_and_its_bins(toy, tmp_path):
    """The bin rule reads the built sample's header and the n(z) stage's
    products, and writes the bin records into the same header (no sidecar
    output)."""
    out = tmp_path / "release"
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "MANIFEST.json").touch()
    (toy.root / "config" / "selection.yaml").touch()
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(
        yaml.safe_dump(
            dict(snapshot=str(snap), selection="config/selection.yaml", output=str(out))
        )
    )
    inputs = [
        out / "catalogs" / "calibrated" / "hats.properties",
        out / "nz" / "tom_bin.parquet",
        out / "provenance" / "nz_som_model.npz",
        out / "provenance" / "nz_calibration_arrays.npz",
        out / "provenance" / "nz_recipe.yaml",
    ]
    for path in inputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    result = toy.snakemake(
        "-n",
        "bin_responses",
        "-s",
        str(toy.root / "workflow" / "calibrate" / "Snakefile"),
        config=[f"calibrate={{recipe: {recipe}}}"],
        cwd=toy.root,
    )
    assert result.returncode == 0, result.stdout
    (job,) = [j for j in parse_jobs(result.stdout) if j.rule == "bin_responses"]
    assert job.output == []
    assert set(map(str, inputs)) <= set(job.input), job.input
