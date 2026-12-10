"""One analysis cosmology: every consumer reads ``config/analysis_cosmology.yaml``.

Each consumer is checked against the file, and the code, configs and workflow
are scanned for a cosmological value written a second time. A drawn blind
keeps the reference point in its record, whatever the file says.
"""

import configparser
import json
import math
import re
from pathlib import Path

import pytest
import yaml

from sp_validation import analysis_cosmology as ac
from sp_validation import blinding

REPO = Path(__file__).resolve().parents[3]


def test_load_reads_every_key_and_derives_s8():
    p = ac.load()
    assert set(p) == {*ac.KEYS, "S8"}
    assert p["S8"] == pytest.approx(p["sigma_8"] * math.sqrt(p["Omega_m"] / 0.3))


def test_load_refuses_a_file_with_missing_or_unknown_keys(tmp_path):
    raw = yaml.safe_load(ac.PATH.read_text())
    path = tmp_path / "point.json"
    path.write_text(json.dumps({**raw, "sigma8": 0.8}))
    with pytest.raises(ValueError, match="sigma8"):
        ac.load(path)
    del raw["logT_AGN"]
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="logT_AGN"):
        ac.load(path)


def test_a_new_blind_is_drawn_at_the_analysis_cosmology(tmp_path):
    blind = blinding.init("t", {"paths": {"blinds": str(tmp_path)}})
    p = ac.load()
    assert blind.record()["fiducial"] == {
        k: p[k] for k in (*blinding._COSMOLOGY, "A_IA")
    }


def test_a_drawn_blind_is_shifted_from_its_own_record(tmp_path, monkeypatch):
    """The reference point comes from the record, not from the file."""
    import smokescreen.datavector

    seen = {}

    def fake(fiducial, envelope, seed, theory_fn):
        seen["fiducial"] = fiducial
        return [0.0]

    monkeypatch.setattr(smokescreen.datavector, "concealing_factor", fake)
    reference = {**blinding.fiducial(), "logT_AGN": 7.5}
    path = tmp_path / "old.blind.json"
    path.write_text(
        json.dumps({"seed": "s", "envelope": {"S8": 0.1}, "fiducial": reference})
    )
    s = type("S", (), {"mean": [0.0], "data": [], "copy": lambda self: self})()
    blinding.conceal(s, blinding.Blind("old", path), theory=lambda p, s: [0.0])
    assert seen["fiducial"] == reference
    assert ac.load()["logT_AGN"] != 7.5


def test_glass_mock_defaults_are_the_analysis_cosmology():
    from sp_validation.mocks.glass import GlassMockConfig

    config = GlassMockConfig()
    for key, value in ac.glass(ac.load()).items():
        assert getattr(config, key) == value, key


def test_onecovariance_ini_takes_every_cosmology_key_from_the_source():
    """covariance.smk binds each key to the source; cosmo_val writes the same."""
    template = (REPO / "workflow/rules/covariance.smk").read_text()
    for section, values in ac.onecovariance(ac.load()).items():
        for key in values:
            assert f"{key} = {{params.cosmo[{section}][{key}]}}" in template, key

    from sp_validation.cosmo_val.pseudo_cl import PseudoClMixin

    config = configparser.ConfigParser()
    config.optionxform = str
    cv = type("CV", (), {"cosmology": ac.load()})()
    PseudoClMixin._update_onecov_cosmo_params(cv, config)
    expected = ac.onecovariance(ac.load())
    assert {s: dict(config[s]) for s in expected} == {
        s: {k: str(v) for k, v in values.items()} for s, values in expected.items()
    }


@pytest.mark.parametrize("which", ["default", "file"])
def test_cosmology_validation_evaluates_theory_at_the_point(
    tmp_path, monkeypatch, which
):
    from sp_validation.cosmo_val import core

    seen = {}
    monkeypatch.setattr(core.blinding, "cosmology", lambda p: seen.setdefault("p", p))
    point = None
    if which == "file":
        raw = {**yaml.safe_load(ac.PATH.read_text()), "logT_AGN": 7.3}
        point = tmp_path / "best_fit.json"
        point.write_text(json.dumps(raw))
    cat = tmp_path / "cat.yaml"
    cat.write_text(
        yaml.safe_dump(
            {
                "paths": {"output": str(tmp_path)},
                "v": {"blind": "none", "subdir": str(tmp_path), "shear": {}},
            }
        )
    )
    core.CosmologyValidation(
        versions=["v"], catalog_config=str(cat), output_dir=str(tmp_path),
        cosmology=point,
    )
    assert seen["p"] == ac.load(point)


# A parameter written as a number outside the source: its name, then a number.
_PARAMETER = (
    r"(?:Omega_m|Omega_b|Om|Ob|omega_m|omega_b|sigma_?8|sig8|n_s|ns|h|"
    r"m_nu|mnu|log_?T_AGN|HMCode_logT_AGN|A_IA|eta_IA|z_pivot_IA)"
)
_LITERAL = re.compile(r"(?<![\w.])" + _PARAMETER + r"""["']?\s*[:=]\s*-?\d""")
_SCANNED = ("src", "workflow", "config", "scripts", "cosmo_val")


def test_no_cosmological_value_is_written_twice():
    """Every cosmological number lives in config/analysis_cosmology.yaml."""
    hits = []
    for root in _SCANNED:
        for path in (REPO / root).rglob("*"):
            if path.suffix not in {".py", ".yaml", ".yml", ".smk", ".ini", ".json"}:
                continue
            if "tests" in path.parts or path == ac.PATH.resolve():
                continue
            for n, line in enumerate(path.read_text(errors="ignore").splitlines()):
                code = line.split("#")[0]
                # The blind's envelope is a width around the point, not a point.
                if _LITERAL.search(code) and "ENVELOPE" not in code:
                    hits.append(f"{path.relative_to(REPO)}:{n + 1}: {line.strip()}")
    assert not hits, "\n".join(hits)
