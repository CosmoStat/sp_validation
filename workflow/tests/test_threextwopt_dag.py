"""A 3x2pt run is one chain of steps, whatever its catalogues are."""

from pathlib import Path

import yaml
from conftest import REPO, parse_jobs


def _plain(path):
    """Canonical path without a leading ``/automnt`` prefix, matching ``workflow/common.py``."""
    resolved = Path(path).resolve()
    if len(resolved.parts) > 2 and resolved.parts[1] == "automnt":
        return Path("/", *resolved.parts[2:])
    return resolved


STEPS = {
    "x3_spectra",
    "x3_masks",
    "x3_gaussian",
    "x3_super_sample",
    "x3_measure",
    "x3_chain",
    "x3_summary",
}
CHAINS = {k: dict(space=k) for k in ("harmonic", "real")}
DRAWING = {
    "x3_galaxies",
    "x3_lens_mask",
    "x3_randoms",
    "x3_shells",
    "x3_gaussian_spectra",
    "x3_sky",
}


def _recipe(tmp_path):
    """A recipe with the one entry the rules read, its table of the sources' n(z)."""
    (tmp_path / "nz_sources.txt").touch()
    path = tmp_path / "survey.yaml"
    path.write_text("sources: {nz: nz_sources.txt}\n")
    return path


def _dry_run(toy, tmp_path, **run):
    survey = _recipe(tmp_path)
    run = dict(dict(survey=str(survey), chains=CHAINS), **run)
    config = tmp_path / "run.yaml"
    block = dict(output_dir=str(tmp_path / "out"), runs=dict(toy=run))
    config.write_text(yaml.safe_dump(dict(threextwopt=block)))
    return toy.snakemake(
        "-n",
        "-p",
        "-s",
        str(toy.root / "workflow/threextwopt/Snakefile"),
        "threextwopt",
        "--configfile",
        str(config),
    )


def _files(tmp_path):
    files = {
        k: str(tmp_path / k) for k in ("sources", "lenses", "randoms", "lens_mask")
    }
    for path in files.values():
        open(path, "w").close()
    return files


def test_mocks_and_catalogues_share_every_step(toy, tmp_path):
    mock = _dry_run(
        toy, tmp_path, blind="none", catalogues=dict(narcissus=dict(seeds="1:2"))
    )
    assert mock.returncode == 0, mock.stdout
    assert {j.rule for j in parse_jobs(mock.stdout)} == STEPS | DRAWING | {
        "x3_recovery",
        "x3_clip",
        "x3_vectors",
        "x3_null_tests",
        "threextwopt",
    }
    files = _files(tmp_path)
    record = tmp_path / "toy.blind.json"  # planning a measurement looks for it
    record.touch()
    data = _dry_run(toy, tmp_path, blind=str(record), catalogues=dict(files=files))
    assert data.returncode == 0, data.stdout
    jobs = parse_jobs(data.stdout)
    assert {j.rule for j in jobs} == STEPS | {"threextwopt"}
    nz = str(_plain(tmp_path / "nz_sources.txt"))  # an edited table remakes both
    for job in jobs:
        if job.rule == "x3_measure":
            assert {nz, *files.values()} <= set(job.input)
        if job.rule == "x3_chain":
            assert nz in job.input
    # the random points' noise is in the real-space estimator alone
    (real,) = (x for x in data.stdout.splitlines() if " covariance-real " in x)
    (harmonic,) = (x for x in data.stdout.splitlines() if " covariance --band" in x)
    assert f"--randoms {files['randoms']} --lens-mask {files['lens_mask']}" in real
    assert "--randoms" not in harmonic


def test_drawn_skies_are_scored_against_what_their_fields_hold(toy, tmp_path):
    mocks = dict(narcissus=dict(seeds="1:2"))
    plan = _dry_run(toy, tmp_path, blind="none", catalogues=mocks)
    assert plan.returncode == 0, plan.stdout
    (scored,) = (
        x
        for x in plan.stdout.splitlines()
        if "recovery_3x2pt vectors" in x and "--space real" in x
    )
    assert "--clip " in scored


def test_a_blinded_rehearsal_on_several_skies_is_planned_without_scores(toy, tmp_path):
    record = tmp_path / "toy.blind.json"
    run = dict(blind=str(record), catalogues=dict(narcissus=dict(seeds="1:2")))
    plan = _dry_run(toy, tmp_path, **run)
    assert plan.returncode != 0
    assert "no record of the blind" in plan.stdout + (plan.stderr or "")
    record.touch()
    plan = _dry_run(toy, tmp_path, **run)
    assert plan.returncode == 0, plan.stdout
    rules = {j.rule for j in parse_jobs(plan.stdout)}
    assert "x3_chain" in rules and not rules & {"x3_vectors", "x3_recovery"}


def test_each_chain_is_scored_in_its_own_model(toy, tmp_path):
    """The parameters and the points of a chain are those of its model and families."""
    chains = dict(
        own=dict(space="real", model="data", cut="wide", families="GG,GL"),
        plain=dict(space="real"),
    )
    mocks = dict(narcissus=dict(seeds="1:2"))
    plan = _dry_run(toy, tmp_path, blind="none", catalogues=mocks, chains=chains)
    assert plan.returncode == 0, plan.stdout
    lines = plan.stdout.splitlines()
    for step in ("collect", "score", "vectors"):
        found = [x for x in lines if f"recovery_3x2pt {step} " in x]
        assert len(found) == 2
        # the shell line of collect holds the score step too
        assert sum("--model data" in x for x in found) == 1
    (own,) = (x for x in lines if "recovery_3x2pt vectors" in x and "--model" in x)
    assert "--cut wide --families GG,GL" in own


def test_an_unknown_chain_option_stops_the_launch(toy, tmp_path):
    chains = dict(real=dict(space="real", xi_lmx=2600))
    files = dict(files=_files(tmp_path))
    plan = _dry_run(toy, tmp_path, blind="none", catalogues=files, chains=chains)
    assert plan.returncode != 0
    assert "unknown options ['xi_lmx']" in plan.stdout + (plan.stderr or "")
    chains = dict(real=dict(space="real", xi_lmax=2600, point_mass="geometric"))
    plan = _dry_run(toy, tmp_path, blind="none", catalogues=files, chains=chains)
    (chain,) = (x for x in plan.stdout.splitlines() if "pipeline_3x2pt chain" in x)
    assert "--lmax 2600" in chain and "--point-mass geometric" in chain


def test_nbody_skies_are_drawn_once_and_cut_into_footprints(toy, tmp_path):
    """Two footprints of each of two N-body skies: four realisations of the same steps."""
    nbody = dict(skies=[0, 4], copies=2)
    result = _dry_run(toy, tmp_path, blind="none", catalogues=dict(nbody=nbody))
    assert result.returncode == 0, result.stdout
    jobs = parse_jobs(result.stdout)
    rules = [j.rule for j in jobs]
    full_sky = {"x3_nbody_occupation", "x3_nbody_shears", "x3_nbody_lenses"}
    drawing = DRAWING - {"x3_shells", "x3_gaussian_spectra"} | full_sky
    assert set(rules) == STEPS | drawing | {
        "x3_recovery",
        "x3_null_tests",
        "threextwopt",
    }
    assert rules.count("x3_nbody_shears") == 2 and rules.count("x3_sky") == 4
    skies = [i for j in jobs if j.rule == "x3_sky" for i in j.input if "shears" in i]
    assert sorted(i.split("_")[-1] for i in skies) == ["0.npz"] * 2 + ["4.npz"] * 2


def test_a_blind_named_by_the_registry_reaches_its_job_as_a_path(
    toy, tmp_path, monkeypatch
):
    """A job runs with its working directory as home, where ``~`` finds no record."""
    record = tmp_path / "home/.sp_validation/blinds/toy.blind.json"
    record.parent.mkdir(parents=True)
    record.touch()
    monkeypatch.setattr(toy, "env", dict(toy.env, HOME=str(tmp_path / "home")))
    config = toy.root / "cosmo_val/cat_config.yaml"
    kept = config.read_text()
    catalogues = yaml.safe_load(kept)
    catalogues["paths"] = dict(
        catalogues.get("paths") or {}, blinds="~/.sp_validation/blinds"
    )
    files = dict(files=_files(tmp_path))
    try:
        config.write_text(yaml.safe_dump(catalogues))
        result = _dry_run(toy, tmp_path, blind="toy", catalogues=files)
    finally:
        config.write_text(kept)
    assert result.returncode == 0, result.stdout
    measures = [x for x in result.stdout.splitlines() if ".measure_3x2pt " in x]
    assert measures
    for command in measures:
        assert f"--blind {record} " in command
        assert "data-toy/" in command


def test_a_run_without_a_blind_stops_the_launch(toy, tmp_path):
    result = _dry_run(toy, tmp_path, catalogues=dict(files=_files(tmp_path)))
    assert result.returncode != 0
    assert "declares no `blind:`" in result.stdout + (result.stderr or "")


def test_one_vector_feeds_several_chains(toy, tmp_path):
    """Fits that differ in cut, model or families share one measured vector, and a
    run may start from a finished one."""
    chains = dict(
        shear=dict(space="real", families="LL"),
        bias=dict(space="real", model="nonlinear", cut="wide"),
    )
    files = dict(files=_files(tmp_path))
    measured = _dry_run(toy, tmp_path, blind="none", catalogues=files, chains=chains)
    assert measured.returncode == 0, measured.stdout
    rules = [j.rule for j in parse_jobs(measured.stdout)]
    assert rules.count("x3_measure") == 1 and rules.count("x3_chain") == 2

    vector = tmp_path / "v.sacc"
    vector.touch()
    given = dict(vectors=dict(real=str(vector)))
    fit = _dry_run(toy, tmp_path, blind="none", catalogues=given, chains=chains)
    assert fit.returncode == 0, fit.stdout
    jobs = parse_jobs(fit.stdout)
    assert {j.rule for j in jobs} == {"x3_chain", "x3_summary", "threextwopt"}
    assert all(str(vector) in j.input for j in jobs if j.rule == "x3_chain")


def test_a_run_can_rebuild_its_covariance_at_its_lens_biases(toy, tmp_path):
    """Chains then fit the vector with the matrix at its own biases, made by the same
    steps as the first one; a finished vector has no masks to make it from."""
    files = dict(files=_files(tmp_path))
    run = dict(blind="none", covariance_biases="first")
    result = _dry_run(toy, tmp_path, catalogues=files, **run)
    assert result.returncode == 0, result.stdout
    jobs = parse_jobs(result.stdout)
    assert {j.rule for j in jobs} == STEPS | {
        "x3_lens_biases",
        "x3_gaussian_at_biases",
        "x3_super_sample_at_biases",
        "x3_new_covariance",
        "threextwopt",
    }
    masks = str(_plain(tmp_path / "out/toy/masks.npz"))
    for job in jobs:
        if job.rule == "x3_chain":
            assert any(str(p).endswith("vector_new_covariance.sacc") for p in job.input)
        if job.rule.endswith("_at_biases"):
            assert masks in job.input
            assert any(str(p).endswith("lens_biases.json") for p in job.input)

    # a blind moves the clustering the biases would come from
    record = tmp_path / "toy.blind.json"
    record.touch()
    result = _dry_run(toy, tmp_path, catalogues=files, **dict(run, blind=str(record)))
    assert result.returncode == 0, result.stdout
    assert {j.rule for j in parse_jobs(result.stdout)} == STEPS | {"threextwopt"}

    vector = tmp_path / "v.sacc"
    vector.touch()
    given = dict(vectors=dict(real=str(vector)))
    result = _dry_run(toy, tmp_path, catalogues=given, **run)
    assert result.returncode != 0
    assert "needs the catalogues" in result.stdout + (result.stderr or "")


def test_null_tests_rank_a_run_among_the_skies_of_its_reference(toy, tmp_path):
    """Data alone has nothing to be ranked with; naming a mock run draws and
    measures its skies, and stars or maps add the tests on the catalogues."""
    survey = _recipe(tmp_path)
    for name in ("stars", "depth"):
        (tmp_path / name).touch()
    given = dict(
        stars=str(tmp_path / "stars"), maps=dict(depth=str(tmp_path / "depth"))
    )
    common = dict(survey=str(survey), blind="none", chains=CHAINS)
    mocks = dict(common, catalogues=dict(narcissus=dict(seeds="1:3")), nulls=given)
    data = dict(
        common,
        catalogues=dict(files=_files(tmp_path)),
        nulls=dict(given, reference="mocks"),
    )
    out = tmp_path / "out"
    config = tmp_path / "nulls.yaml"
    block = dict(output_dir=str(out), runs=dict(mocks=mocks, data=data))
    config.write_text(yaml.safe_dump(dict(threextwopt=block)))
    result = toy.snakemake(
        "-n",
        "-s",
        str(toy.root / "workflow/threextwopt/Snakefile"),
        str(_plain(out / "data/nulls.json")),
        "--configfile",
        str(config),
    )
    assert result.returncode == 0, result.stdout
    jobs = parse_jobs(result.stdout)
    rules = [j.rule for j in jobs]
    assert rules.count("x3_catalogue_nulls") == 4 and rules.count("x3_measure") == 8
    assert "x3_chain" not in rules
    (test,) = (j for j in jobs if j.rule == "x3_null_tests")
    assert str(_plain(out / "mocks/3/real/nulls.npz")) in test.input


def test_the_unions_run_is_ranked_among_skies_with_its_tests(toy, tmp_path):
    """The run file as it is, on empty stand-ins of the products: the skies that rank the
    data are measured in the spaces of its chains, on its galaxies, and split by its
    properties, which go row by row with them."""
    run = yaml.safe_load(
        (REPO / "papers/tomographic/3x2pt/config/runs/unions.yaml").read_text()
    )
    products = tmp_path / "products"
    catalogues = products / "3x2pt-catalogues/v2.0.1-lsx-v0.92"
    catalogues.mkdir(parents=True)
    for name in ("sources", "lenses", "properties"):
        (catalogues / f"{name}.npz").touch()
    record = tmp_path / "unions.blind.json"
    record.touch()
    block = run["threextwopt"]
    block["output_dir"] = str(tmp_path / "out")
    block["runs"]["unions"]["blind"] = str(record)
    for r in block["runs"].values():
        r["survey"] = str(REPO / r["survey"])
    block["runs"]["unions_skies"]["catalogues"]["narcissus"]["seeds"] = "1:2"
    config = tmp_path / "unions.yaml"
    config.write_text(yaml.safe_dump(run))
    env = dict(toy.env, SPV_ROOT_UNIONS_PRODUCTS=str(products))
    result = toy.snakemake(
        "-n",
        "-p",
        "-s",
        str(toy.root / "workflow/threextwopt/Snakefile"),
        "threextwopt",
        "--configfile",
        str(config),
        env=env,
    )
    assert result.returncode == 0, result.stdout
    jobs = parse_jobs(result.stdout)
    of = lambda rule: [j for j in jobs if j.rule == rule]  # noqa: E731
    skies = {j.wildcards["run"] for j in of("x3_chain")}
    assert skies == {"unions"}  # the skies only rank
    (test,) = of("x3_null_tests")
    for space in ("harmonic", "real", "catalogue"):
        for sky in ("unions_skies/2", "unions/data-unions"):
            assert str(_plain(tmp_path / f"out/{sky}/{space}/nulls.npz")) in test.input
    for job in of("x3_catalogue_nulls"):
        assert str(catalogues / "properties.npz") in job.input
    for job in of("x3_sky"):
        assert str(catalogues / "sources.npz") in job.input
    commands = [x for x in result.stdout.splitlines() if ".measure_3x2pt " in x]
    assert len(commands) == 6 and all("--model data" in x for x in commands)
    assert sum("--model data_skies" in x for x in commands) == 4


def test_recipe_dependencies_follow_base_extends_releases_and_null(toy, tmp_path):
    """Host Snakemake (``x3_nz``, ``x3_nz_modes``) resolves ``base`` inheritance,
    ``models``/``extends`` overrides, ``releases``, and ``null`` removals via the
    shared ``recipe_3x2pt`` module, matching ``Survey.load``."""
    sub = tmp_path / "base_dir"
    sub.mkdir()
    for path in (
        sub / "lens_base.txt",
        sub / "src_base.txt",
        tmp_path / "src_child.txt",
        tmp_path / "modes.npz",
    ):
        path.touch()
    (sub / "base.yaml").write_text(
        yaml.safe_dump(
            dict(
                lenses=dict(nz="lens_base.txt"),
                sources=dict(release="r0"),
                releases=dict(r0=dict(nz="src_base.txt")),
                probe=dict(nz_modes="../modes.npz"),
                models=dict(m0=dict(sources=dict(release="r0"))),
            )
        )
    )
    child = tmp_path / "child.yaml"
    child.write_text(
        yaml.safe_dump(
            dict(
                base="base_dir/base.yaml",
                releases=dict(r1=dict(nz="src_child.txt")),
                models=dict(
                    m1=dict(
                        extends="m0",
                        sources=dict(release="r1"),
                        lenses=dict(nz=None),
                    )
                ),
            )
        )
    )
    files = _files(tmp_path)
    config = tmp_path / "run.yaml"
    block = dict(
        output_dir=str(tmp_path / "out"),
        runs=dict(
            toy=dict(
                survey=str(child),
                model="m1",
                blind="none",
                catalogues=dict(files=files),
                chains=dict(real=dict(space="real")),
            )
        ),
    )
    config.write_text(yaml.safe_dump(dict(threextwopt=block)))
    result = toy.snakemake(
        "-n",
        "-s",
        str(toy.root / "workflow/threextwopt/Snakefile"),
        "threextwopt",
        "--configfile",
        str(config),
    )
    assert result.returncode == 0, result.stdout
    jobs = parse_jobs(result.stdout)
    (measure,) = (j for j in jobs if j.rule == "x3_measure")
    (chain,) = (j for j in jobs if j.rule == "x3_chain")
    assert str(_plain(tmp_path / "src_child.txt")) in measure.input
    assert str(_plain(sub / "lens_base.txt")) not in measure.input
    assert str(_plain(tmp_path / "modes.npz")) in chain.input
    assert str(_plain(tmp_path / "modes.npz")) not in measure.input
