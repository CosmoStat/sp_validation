"""Record integrity of the calibrated sample's decisions in the catalogue ASTRA spec.

Every ``@sc`` decision citation outside ``redshifts`` (checked by
``test_nz_record``) and ``catalogue.catalogue_match_tile_selection`` (checked by
``test_catalogue_match``) names a decision defined in
``papers/tomographic/catalog/``, every calibrated-sample decision has a tagged
site, every ``v2_0_0`` choice (top-level ``astra.yaml``) is a valid option, and every ``Values:``
pin equals the committed value. A pin is ``mask_v2.0.yaml#path`` (the selection
config; ``dat.<column>.<key>`` reads that column's cut), ``v2.yaml#path`` (the
sample recipe), ``module.CONSTANT`` (under ``sp_validation``) or
``module.function#key``, the default of ``<config>.get("key", default)`` in that
function.
"""

import ast
import copy
import importlib
import inspect
import re
import textwrap
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
RECORD = ROOT / "papers/tomographic/catalog"
PREFIX = "catalog."
FILES = {
    "mask_v2.0.yaml": "config/calibration/mask_v2.0.yaml",
    "v2.yaml": "config/calibration/sample/v2.yaml",
}
ELSEWHERE = {"catalogue.catalogue_match_tile_selection"}
CROSS_SECTION_REQUIRED = {
    "footprint.footprint_definition",
    "shear_calibration.simulation_shear_bias",
    "shear_calibration.simulation_weight_table",
}
TAG = re.compile(r"@sc \[([^\]]*)\]")


def read_record():
    """Load the catalogue analysis's decisions and its ``v2_0_0`` choices.

    Universes are at the top of the repository and address the catalogue
    analysis's decisions as ``catalog.<section>.<decision>``.
    """
    project = yaml.safe_load((RECORD / "astra.yaml").read_text())
    decisions = dict(project.get("decisions", {}))
    for analysis_id, entry in project["analyses"].items():
        if not entry["path"].startswith("analyses/"):
            continue
        spec = yaml.safe_load((RECORD / entry["path"] / "astra.yaml").read_text())
        for name, decision in spec.get("decisions", {}).items():
            decisions[f"{analysis_id}.{name}"] = decision
    top = yaml.safe_load((ROOT / "astra.yaml").read_text())
    universe = top["universes"]["v2_0_0"]["decisions"]
    return {
        "decisions": decisions,
        "v2_0_0": {
            key.removeprefix(PREFIX): choice
            for key, choice in universe.items()
            if key.startswith(PREFIX)
        },
    }


def read_cited():
    """All ``@sc [decision:...]`` targets in the repository outside ``redshifts``."""
    cited = set()
    tests_dir = ROOT / "src/sp_validation/tests"
    for directory in ("src", "scripts", "config", "workflow"):
        for path in (ROOT / directory).rglob("*"):
            if path.suffix in (
                ".py",
                ".yaml",
                ".yml",
                ".smk",
            ) and not path.is_relative_to(tests_dir):
                for meta in TAG.findall(path.read_text()):
                    for item in meta.split(","):
                        key, _, value = item.strip().partition(":")
                        if key == "decision" and not value.startswith("redshifts."):
                            cited.add(value)
    return cited


def read_configs():
    return {
        name: yaml.safe_load((ROOT / path).read_text()) for name, path in FILES.items()
    }


def pins(decision):
    rationale = decision["rationale"]
    assert rationale.count("Values:") == 1
    values = rationale.split("Values:", 1)[1].strip().removesuffix(".")
    if values == "none":
        return {}
    entries = (entry.split("=", 1) for entry in values.split(";"))
    return {name.strip(): ast.literal_eval(value.strip()) for name, value in entries}


def committed(name, configs):
    if "#" not in name:
        module, constant = name.rsplit(".", 1)
        return getattr(importlib.import_module(f"sp_validation.{module}"), constant)
    file, path = name.split("#")
    if file not in configs:
        module, function = file.rsplit(".", 1)
        source = inspect.getsource(
            getattr(importlib.import_module(f"sp_validation.{module}"), function)
        )
        (default,) = [
            node.args[1]
            for node in ast.walk(ast.parse(textwrap.dedent(source)))
            if isinstance(node, ast.Call)
            and getattr(node.func, "attr", None) == "get"
            and len(node.args) == 2
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == path
        ]
        return ast.literal_eval(default)
    value = configs[file]
    for key in path.split("."):
        if isinstance(value, list):
            (value,) = [cut for cut in value if cut["col_name"] == key]
        else:
            value = value[key]
    return value


def check(record, cited, configs):
    decisions = record["decisions"]
    universe = record["v2_0_0"]
    catalogue_required = {
        k for k in decisions if k.startswith("catalogue.")
    } - ELSEWHERE
    required = catalogue_required | CROSS_SECTION_REQUIRED
    checked = cited - ELSEWHERE
    assert not checked - set(decisions), f"undefined: {checked - set(decisions)}"
    assert not required - checked, f"untagged: {required - checked}"
    for key, choice in universe.items():
        assert key in decisions, f"v2_0_0 references unknown decision: {key}"
        assert choice in decisions[key]["options"], key
    for key in sorted(required | checked):
        decision = decisions[key]
        assert key in universe, f"missing from v2_0_0: {key}"
        for pin, value in pins(decision).items():
            assert committed(pin, configs) == value, f"{pin} drifted"


def test_record_matches_code():
    check(read_record(), read_cited(), read_configs())


def test_detects_selection_drift():
    configs = read_configs()
    configs["mask_v2.0.yaml"]["metacal"]["gal_rel_size_max"] = 3
    with pytest.raises(AssertionError, match="gal_rel_size_max drifted"):
        check(read_record(), read_cited(), configs)
    configs = read_configs()
    flags = configs["mask_v2.0.yaml"]["dat"][0]
    assert flags["col_name"] == "FLAGS"
    del flags["ignore_bits"]
    with pytest.raises(KeyError):
        check(read_record(), read_cited(), configs)


def test_detects_record_drift():
    record = copy.deepcopy(read_record())
    decision = record["decisions"]["footprint.footprint_definition"]
    decision["rationale"] = decision["rationale"].replace("= 4096", "= 2048")
    with pytest.raises(AssertionError, match="footprint_nside drifted"):
        check(record, read_cited(), read_configs())


def test_detects_an_untagged_and_an_undefined_decision():
    with pytest.raises(AssertionError, match="untagged: {'catalogue.overlap_cut'}"):
        check(read_record(), read_cited() - {"catalogue.overlap_cut"}, read_configs())
    with pytest.raises(AssertionError, match="undefined: {'catalogue.unrecorded'}"):
        check(read_record(), read_cited() | {"catalogue.unrecorded"}, read_configs())
