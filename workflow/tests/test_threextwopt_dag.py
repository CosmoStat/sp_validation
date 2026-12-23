"""A 3x2pt run is one chain of steps, whatever its catalogues are."""

import yaml
from conftest import parse_jobs

STEPS = {
    "x3_spectra",
    "x3_masks",
    "x3_gaussian",
    "x3_super_sample",
    "x3_measure",
    "x3_chain",
    "x3_summary",
}
DRAWING = {
    "x3_galaxies",
    "x3_lens_mask",
    "x3_randoms",
    "x3_shells",
    "x3_gaussian_spectra",
    "x3_sky",
}


def _dry_run(toy, tmp_path, **run):
    survey = tmp_path / "survey.yaml"
    survey.touch()
    run = dict(survey=str(survey), spaces=dict(harmonic={}, real={}), **run)
    config = tmp_path / "run.yaml"
    block = dict(output_dir=str(tmp_path / "out"), runs=dict(toy=run))
    config.write_text(yaml.safe_dump(dict(threextwopt=block)))
    return toy.snakemake(
        "-n",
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
        "threextwopt",
    }
    files = _files(tmp_path)
    data = _dry_run(toy, tmp_path, blind="toy", catalogues=dict(files=files))
    assert data.returncode == 0, data.stdout
    jobs = parse_jobs(data.stdout)
    assert {j.rule for j in jobs} == STEPS | {"threextwopt"}
    for job in jobs:
        if job.rule == "x3_measure":
            assert set(files.values()) <= set(job.input)


def test_a_run_without_a_blind_stops_the_launch(toy, tmp_path):
    result = _dry_run(toy, tmp_path, catalogues=dict(files=_files(tmp_path)))
    assert result.returncode != 0
    assert "declares no `blind:`" in result.stdout + (result.stderr or "")
