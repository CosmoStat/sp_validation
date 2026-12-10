"""Tests for ``sp_validation.survey_record``."""

import json
from pathlib import Path

import pytest
import yaml

from sp_validation import survey_record

ROOT = Path(__file__).resolve().parents[3]


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def test_reads_sibling_survey_json_whole_and_tomo(tmp_path):
    cat = tmp_path / "catalogs" / "calibrated"
    cat.mkdir(parents=True)
    _write_json(
        tmp_path / "catalogs" / "survey.json",
        {
            "area_deg2": 5223.4,
            "samples": {"all": {"n_eff": 6.91, "sigma_e": 0.289}},
        },
    )
    _write_json(
        tmp_path / "catalogs" / "survey_tomo.json",
        {
            "area_deg2": 4582.2,
            "full_area_deg2": 5223.4,
            "samples": {
                "bin2": {"n_eff": 0.87, "sigma_e": 0.262},
                "bin1": {"n_eff": 0.82, "sigma_e": 0.265},
            },
        },
    )
    entry = {
        "subdir": str(tmp_path / "catalogs"),
        "shear": {"path": "calibrated", "tomo_bin_col": "TOM_BIN_ID"},
        "cov_th": {"tomo": {"mask": str(tmp_path / "masks" / "tomo.fits")}},
    }

    unbinned = {**entry, "shear": {"path": "calibrated"}}
    whole = survey_record.read_survey(unbinned, tomo=False)
    assert whole["A"] == pytest.approx(5223.4)
    assert whole["n_e"] == pytest.approx(6.91)
    assert whole["sigma_e"] == pytest.approx(0.289)
    assert whole["source"] == str(tmp_path / "catalogs" / "survey.json")
    assert survey_record.survey_source(unbinned, tomo=False) == whole["source"]

    tomo = survey_record.read_survey(entry, tomo=True)
    assert tomo["A"] == pytest.approx(4582.2)
    # Bins sorted numerically, not by JSON key order.
    assert tomo["n_e"] == [0.82, 0.87]
    assert tomo["sigma_e"] == [0.265, 0.262]
    assert tomo["source"] == str(tmp_path / "catalogs" / "survey_tomo.json")
    assert survey_record.survey_source(entry, tomo=True) == tomo["source"]


def test_reads_survey_from_hats_calibration_header(tmp_path):
    cat = tmp_path / "catalogs" / "calibrated"
    cat.mkdir(parents=True)
    record = {
        "survey": {
            "area_deg2": 5000.0,
            "samples": {"all": {"n_eff": 7.0, "sigma_e": 0.28}},
        },
        "survey_tomo": {
            "area_deg2": 4500.0,
            "full_area_deg2": 5000.0,
            "samples": {
                "bin1": {"n_eff": 1.0, "sigma_e": 0.26},
                "bin2": {"n_eff": 1.2, "sigma_e": 0.27},
            },
        },
    }
    props = cat / "hats.properties"
    props.write_text(f"obs_collection=calibrated\ncalibration={json.dumps(record)}\n")
    entry = {
        "subdir": str(tmp_path / "catalogs"),
        "shear": {"path": "calibrated", "tomo_bin_col": "TOM_BIN_ID"},
        "cov_th": {"tomo": {"mask": str(tmp_path / "masks" / "tomo.fits")}},
    }

    whole = survey_record.read_survey({**entry, "shear": {"path": "calibrated"}})
    assert whole["A"] == 5000.0
    assert whole["n_e"] == 7.0
    assert whole["sigma_e"] == 0.28
    assert whole["source"] == str(props)

    tomo = survey_record.read_survey(entry, tomo=True)
    assert tomo["A"] == 4500.0
    assert tomo["n_e"] == [1.0, 1.2]
    assert tomo["sigma_e"] == [0.26, 0.27]
    assert tomo["source"] == str(props)


def test_binned_entry_full_sample_is_the_union_of_its_bins(tmp_path):
    """The non-tomographic numbers of a binned entry are those of its bins'
    rows taken together, over the tomographic area."""
    import numpy as np

    from sp_validation.survey import effective_survey_stats

    rng = np.random.default_rng(1)
    area = 2.0
    bins = {
        k: (rng.normal(0, s, (2, n)), rng.uniform(0.1, 2, n))
        for k, s, n in ((1, 0.25, 4000), (2, 0.3, 6000))
    }
    _write_json(
        tmp_path / "catalogs" / "survey_tomo.json",
        {
            "area_deg2": area,
            "samples": {
                f"bin{k}": effective_survey_stats(*g, w, area)
                for k, (g, w) in bins.items()
            },
        },
    )
    entry = {
        "subdir": str(tmp_path / "catalogs"),
        "shear": {"path": "calibrated", "tomo_bin_col": "TOM_BIN_ID"},
    }
    union = effective_survey_stats(
        *np.concatenate([g for g, _ in bins.values()], axis=1),
        np.concatenate([w for _, w in bins.values()]),
        area,
    )
    res = survey_record.read_survey(entry)
    assert res["A"] == area
    assert res["n_e"] == pytest.approx(union["n_eff"], rel=1e-12)
    assert res["sigma_e"] == pytest.approx(union["sigma_e"], rel=1e-12)
    assert res["source"] == str(tmp_path / "catalogs" / "survey_tomo.json")
    assert survey_record.survey_source(entry) == res["source"]


def test_explicit_survey_path_in_cov_th(tmp_path):
    survey_file = tmp_path / "release" / "survey.json"
    _write_json(
        survey_file,
        {
            "area_deg2": 5223.4,
            "samples": {"all": {"n_eff": 6.91, "sigma_e": 0.289}},
        },
    )
    entry = {
        "subdir": str(tmp_path / "painted"),
        "shear": {"path_template": "seed_{seed:05d}/calibrated_none.h5"},
        "cov_th": {"survey": str(survey_file)},
    }
    res = survey_record.read_survey(entry, tomo=False)
    assert res["A"] == pytest.approx(5223.4)
    assert res["n_e"] == pytest.approx(6.91)
    assert res["sigma_e"] == pytest.approx(0.289)
    assert res["source"] == str(survey_file)


def test_tomo_survey_with_smaller_area_requires_mask(tmp_path):
    cat = tmp_path / "catalogs" / "calibrated"
    cat.mkdir(parents=True)
    _write_json(
        tmp_path / "catalogs" / "survey_tomo.json",
        {
            "area_deg2": 4582.2,
            "full_area_deg2": 5223.4,
            "samples": {"bin1": {"n_eff": 0.82, "sigma_e": 0.265}},
        },
    )
    entry = {
        "subdir": str(tmp_path / "catalogs"),
        "shear": {"path": "calibrated", "tomo_bin_col": "TOM_BIN_ID"},
        "cov_th": {},
    }
    with pytest.raises(ValueError, match="sets A and mask together"):
        survey_record.read_survey(entry, tomo=True, version="SP_test")


def test_v2_entries_do_not_copy_survey_numbers():
    cat_config = yaml.safe_load((ROOT / "cosmo_val/cat_config.yaml").read_text())
    for name in ("SP_v2.0.0", "SP_v2.0.0_glass_painted"):
        cov_th = cat_config[name]["cov_th"]
        for copied in ("A", "n_e", "sigma_e", "n_psf"):
            assert copied not in cov_th, f"{name}.cov_th should not copy {copied}"
        tomo = cov_th.get("tomo", {})
        for copied in ("A", "n_e", "sigma_e"):
            assert copied not in tomo, f"{name}.cov_th.tomo should not copy {copied}"
