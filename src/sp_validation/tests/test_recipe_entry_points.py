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


@pytest.mark.parametrize(
    "source", sorted(s for s in SOURCES if (REPO / "src" / s).exists())
)
def test_recipe_module_runs_as_a_program(source):
    assert 'if __name__ == "__main__":' in (REPO / "src" / source).read_text()
