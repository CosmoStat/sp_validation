"""Regression tests for the per-component shape-noise convention."""

import ast
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from sp_validation import survey_record
from sp_validation.survey import effective_survey_stats, ellipticity_dispersion

ROOT = Path(__file__).resolve().parents[3]


def _get_onecov_cat_params(entry, version, tomo_suffix=""):
    """Exercise the actual Snakemake parameter function without importing Snakemake."""
    source = (ROOT / "workflow/rules/covariance.smk").read_text()
    function = source[source.index("def get_onecov_cat_params(") :]
    function = function[: function.index("\n\ndef ")]
    namespace = {
        "catalogue_entry": lambda _: entry,
        "read_survey_params": lambda ver, tomo=False: survey_record.read_survey(
            entry, tomo=tomo, version=ver
        ),
    }
    exec(compile(ast.parse(function), "covariance.smk", "exec"), namespace)
    return namespace["get_onecov_cat_params"](version, tomo_suffix)


@pytest.mark.parametrize(
    ("version", "old_sigma"),
    [("SP_v1.4.6.3", 0.3783979556382064), ("DES", 0.29), ("SP_axel_v0.0", 0.3)],
)
def test_config_preserves_covariance_inputs(version, old_sigma):
    config = yaml.safe_load((ROOT / "cosmo_val/cat_config.yaml").read_text())
    entry = config[version]
    sigma, density, _ = _get_onecov_cat_params(entry, version)
    sigma, density = float(sigma), float(density)
    assert sigma == pytest.approx(old_sigma / np.sqrt(2))
    assert sigma**2 / density == pytest.approx(old_sigma**2 / (2 * density))
    # CosmoCov's summed-component input, when constructed from this value.
    assert sigma * np.sqrt(2) == pytest.approx(old_sigma)


def test_v2_config_reads_covariance_inputs_from_tree(tmp_path):
    config = yaml.safe_load((ROOT / "cosmo_val/cat_config.yaml").read_text())
    entry = config["SP_v2.0.0"]
    # v2.0.0 reads area, n_eff and sigma_e from the release tree, never copied.
    assert "sigma_e" not in entry["cov_th"]
    assert "n_e" not in entry["cov_th"]

    catalogs = tmp_path / "catalogs"
    (catalogs / "calibrated").mkdir(parents=True)
    (catalogs / "survey.json").write_text(
        json.dumps(
            {
                "area_deg2": 5223.409980599079,
                "samples": {
                    "all": {
                        "n_eff": 6.913058645076713,
                        "sigma_e": 0.28898648795041854,
                    }
                },
            }
        )
    )
    (catalogs / "survey_tomo.json").write_text(
        json.dumps(
            {
                "area_deg2": 4582.166071505111,
                "full_area_deg2": 5223.409980599079,
                "samples": {
                    "bin1": {
                        "n_eff": 0.8247835886133618,
                        "sigma_e": 0.2651812480509175,
                    },
                    "bin2": {"n_eff": 0.865604157670605, "sigma_e": 0.2617909431457377},
                },
            }
        )
    )
    entry["subdir"] = str(catalogs)

    sigma, density, area = _get_onecov_cat_params(entry, "SP_v2.0.0")
    assert float(sigma) == pytest.approx(0.28898648795041854)
    assert float(density) == pytest.approx(6.913058645076713)
    assert area == pytest.approx(5223.409980599079)

    sigma_t, density_t, area_t = _get_onecov_cat_params(entry, "SP_v2.0.0", "_tomo")
    assert [float(v) for v in sigma_t.split(",")] == pytest.approx(
        [0.2651812480509175, 0.2617909431457377]
    )
    assert [float(v) for v in density_t.split(",")] == pytest.approx(
        [0.8247835886133618, 0.865604157670605]
    )
    assert area_t == pytest.approx(4582.166071505111)


def test_survey_stats_per_component():
    e1 = np.array([0.1, 0.4, -0.3])
    e2 = np.array([0.2, -0.1, 0.5])
    weights = np.array([1.0, 2.0, 3.0])
    stats = effective_survey_stats(e1, e2, weights, 1.0)
    assert stats["sigma_e"] == pytest.approx(ellipticity_dispersion(e1, e2, weights))
