"""OneCovariance takes its shape noise from measured pair counts."""

import json
from pathlib import Path

from conftest import VERSIONS, parse_jobs
from test_onecov_inputs import UNMASKED, _ini, _two_bin_catalogue

PAIRS = [[1, 1], [1, 2], [2, 2]]


def _dry_run(toy, target, *args, **kwargs):
    result = toy.snakemake("-n", "-F", target, *args, **kwargs)
    assert result.returncode == 0, result.stdout
    jobs = {}
    for job in parse_jobs(result.stdout):
        jobs.setdefault(job.rule, []).append(job)
    return jobs


def test_whole_sample_counts_the_catalogue(toy):
    (toy.root / "data" / "nz_SP_v0.1_A.txt").touch()
    jobs = _dry_run(toy, _ini(toy), config=['covariance={"default_masked":false}'])
    (counts,), (ini,) = jobs["covariance_pair_counts"], jobs["covariance_ini"]
    assert counts.input == [str(toy.root / "data" / f"{VERSIONS[0]}.fits")]
    assert counts.output[0] in ini.input


def test_analytic_noise_counts_nothing(toy):
    (toy.root / "data" / "nz_SP_v0.1_A.txt").touch()
    jobs = _dry_run(toy, _ini(toy), config=UNMASKED)
    assert "covariance_pair_counts" not in jobs


def test_a_paired_mock_uses_its_references_counts(toy):
    (toy.root / "data" / "nz_SP_v0.1_A.txt").touch()
    covariance = {
        "default_masked": False,
        "pair_counts_reference": {VERSIONS[0]: VERSIONS[1]},
    }
    jobs = _dry_run(toy, _ini(toy), config=[f"covariance={json.dumps(covariance)}"])
    (counts,) = jobs["covariance_pair_counts"]
    assert counts.wildcards["version"] == VERSIONS[1]


def test_tomographic_ini_tabulates_every_bin_pair(toy):
    with _two_bin_catalogue(toy):
        target = _ini(toy, "_tomo")
        (job,) = _dry_run(toy, target)["covariance_pair_counts"]
        counts = Path(job.output[0])
        counts.parent.mkdir(parents=True, exist_ok=True)
        entries = [{"bins": b, "effective": [10.0 * k]} for k, b in enumerate(PAIRS, 1)]
        counts.write_text(json.dumps({"theta": [1.5], "pairs": entries}))
        result = toy.snakemake(target, "--allowed-rules", "covariance_ini")
        assert result.returncode == 0, result.stdout
    run = Path(target).parent
    assert (
        "[tabulated inputs files]\n"
        f"npair_directory = {run}\n"
        "npair_mm_file = pairs_1-1.dat, pairs_1-2.dat, pairs_2-2.dat\n"
    ) in Path(target).read_text()
    for k, (i, j) in enumerate(PAIRS, 1):
        table = (run / f"pairs_{i}-{j}.dat").read_text()
        assert table == f"# theta_arcmin npair\n1.5 {10.0 * k}\n"
