"""Every package module a paper recipe runs with ``python -m`` is a program.

A module that only defines ``main`` imports and exits 0 under ``python -m``,
so its recipe reports success and writes nothing.
"""

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SOURCES = {
    match.replace(".", "/") + ".py"
    for spec in (REPO / "papers").rglob("astra.yaml")
    for match in re.findall(r"python -m (sp_validation(?:\.\w+)+)", spec.read_text())
}
#: Modules a recipe already runs that have no program yet, and why.
NOT_YET = {
    "sp_validation/psf_fit_noise.py": "psf_systematics.psf_fit_noise_template "
    "runs it; the library has the template's parts but no driver from the star "
    "and galaxy catalogues",
    "sp_validation/score_weight.py": "catalogue.score_weight_columns runs it; the "
    "library fits and evaluates the table but has no catalogue driver",
}


def program(source):
    return 'if __name__ == "__main__":' in (REPO / "src" / source).read_text()


@pytest.mark.parametrize(
    "source",
    sorted(s for s in SOURCES if (REPO / "src" / s).exists() and s not in NOT_YET),
)
def test_recipe_module_runs_as_a_program(source):
    assert program(source)


@pytest.mark.parametrize("source", NOT_YET)
def test_a_waiting_module_still_waits(source):
    """An entry of ``NOT_YET`` goes once its module is a program."""
    assert source in SOURCES and not program(source)
