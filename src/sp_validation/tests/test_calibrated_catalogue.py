"""cosmo_val reads a catalogue's calibration record through the catalogue reader
(from the HATS header, or a sibling response.json) without naming a record path
in cat_config.yaml, and calibrates scalar-R entries directly."""

import json
from contextlib import nullcontext
from types import SimpleNamespace

import lsdb
import numpy as np
import pandas as pd
import yaml

from sp_validation import io, response
from sp_validation.cosmo_val.core import CosmologyValidation
from sp_validation.hats import write_hats
from sp_validation.sample.pipeline import calibration_property
from sp_validation.tests.test_response import metacal_block, synthetic


def _make_config(tmp_path, subdir, path):
    (tmp_path / "dndz.txt").write_text("0.1 1.0\n")
    config = {
        "nz": {"subdir": str(tmp_path), "dndz": {"path": "dndz.txt"}},
        "paths": {"output": str(tmp_path / "out")},
        "release": {
            "blind": "none",
            "subdir": str(subdir),
            "pipeline": "SP",
            "shear": {
                "path": path,
                "e1_col": "e1",
                "e2_col": "e2",
            },
        },
    }
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump(config))
    return cfg


def test_header_record_names_the_weight_and_exposes_record_on_catalogue(tmp_path):
    cal = response.calibrate_catalogue(
        synthetic(2000), metacal_block(weight_scheme="iv")
    )
    target = tmp_path / "catalogs" / "calibrated"
    n = len(cal["w"])
    frame = pd.DataFrame(
        dict(
            RA=np.linspace(10.0, 11.0, n),
            Dec=np.linspace(20.0, 21.0, n),
            e1=cal["e"][0],
            e2=cal["e"][1],
            w_iv=cal["w"],
        )
    )
    rec = response.record(cal["result"], "iv")
    write_hats(
        lsdb.from_dataframe(frame, ra_column="RA", dec_column="Dec"),
        target,
        properties={io.CALIBRATION_PROPERTY: calibration_property(rec)},
    )

    cfg = _make_config(tmp_path, tmp_path / "catalogs", "calibrated")
    cv = CosmologyValidation(
        versions=["release"],
        catalog_config=str(cfg),
        npatch=1,
        theta_min=1.0,
        theta_max=250.0,
        nbins=20,
    )
    assert cv.cc["release"]["shear"]["w_col"] == "w_iv"

    cat = io.open_catalogue(target)
    assert cat.record == rec
    cv._results = {
        "release": SimpleNamespace(
            dat_shear=cat, temporarily_read_data=lambda **_: nullcontext()
        )
    }
    g = cv._calibrated_g("release", cat)
    e = np.array([cat["e1"], cat["e2"]])
    w = np.asarray(cat["w_iv"])
    expected = e - (e @ w / w.sum())[:, None]
    np.testing.assert_allclose(g, expected, atol=1e-14)


def test_sibling_response_json_fallback_works_without_config_path(tmp_path):
    cal = response.calibrate_catalogue(
        synthetic(2000), metacal_block(weight_scheme="iv")
    )
    catalogue = tmp_path / "catalog"
    catalogue.mkdir()
    (catalogue / "calibrated.fits").touch()
    rec = response.record(cal["result"], "iv")
    (catalogue / "response.json").write_text(json.dumps(rec))

    cfg = _make_config(tmp_path, catalogue, "calibrated.fits")
    cv = CosmologyValidation(
        versions=["release"],
        catalog_config=str(cfg),
        npatch=1,
        theta_min=1.0,
        theta_max=250.0,
        nbins=20,
    )
    assert cv.cc["release"]["shear"]["w_col"] == "w_iv"
    assert io.read_record(catalogue / "calibrated.fits") == rec


def test_scalar_response_entry_is_calibrated_as_one_sample():
    cv = object.__new__(CosmologyValidation)
    cv.versions = ["external"]
    cv.cc = {"external": {"shear": dict(e1_col="e1", e2_col="e2", w_col="w", R=0.8)}}
    e = np.array([[0.12, -0.04, 0.03], [0.08, 0.16, -0.02]])
    w = np.array([1.0, 2.0, 0.5])
    cat = dict(e1=e[0], e2=e[1], w=w)
    cv._results = {
        "external": SimpleNamespace(
            dat_shear=cat, temporarily_read_data=lambda **_: nullcontext()
        )
    }
    cv.print_start = cv.print_done = cv.print_magenta = lambda *args: None
    g = np.array(cv._calibrated_g("external", cat))
    expected = (e - (e @ w / w.sum())[:, None]) / 0.8
    np.testing.assert_allclose(g, expected)


def test_additive_bias_uses_record_covariance_and_falls_back_to_patches(tmp_path):
    rng = np.random.default_rng(11)
    rows = synthetic(2000)
    groups = rng.integers(0, 8, len(rows["NGMIX_G1_NOSHEAR"]))
    cal = response.calibrate_catalogue(
        rows, metacal_block(weight_scheme="iv"), groups=groups
    )
    _, _, cov = cal["jackknife"]
    rec = response.record(cal["result"], "iv", cov)

    target = tmp_path / "catalogs" / "calibrated"
    n = len(cal["w"])
    frame = pd.DataFrame(
        dict(
            RA=rng.uniform(10.0, 20.0, n),
            Dec=rng.uniform(20.0, 30.0, n),
            e1=cal["e"][0],
            e2=cal["e"][1],
            w_iv=cal["w"],
        )
    )
    write_hats(
        lsdb.from_dataframe(frame, ra_column="RA", dec_column="Dec"),
        target,
        properties={io.CALIBRATION_PROPERTY: calibration_property(rec)},
    )

    cfg = _make_config(tmp_path, tmp_path / "catalogs", "calibrated")
    cv = CosmologyValidation(
        versions=["release"],
        catalog_config=str(cfg),
        npatch=5,
        theta_min=1.0,
        theta_max=250.0,
        nbins=20,
    )
    cat = io.open_catalogue(target)
    cv._results = {
        "release": SimpleNamespace(
            dat_shear=cat, temporarily_read_data=lambda **_: nullcontext()
        )
    }
    res = cv.calculate_additive_bias()
    entry = res["release"]
    assert entry["source"] == "record"
    np.testing.assert_allclose([entry["c1"], entry["c2"]], rec["c_g"])
    np.testing.assert_allclose(entry["covariance"], np.asarray(cov)[18:20, 18:20])
    np.testing.assert_allclose(
        [entry["c1_err_jk"], entry["c2_err_jk"]],
        np.sqrt(np.diag(np.asarray(cov)[18:20, 18:20])),
    )
    assert entry["c1_err_sn"] > 0 and entry["c2_err_sn"] > 0

    # Without a calibration record, calculate_additive_bias uses 2PCF patches.
    plain = dict(
        RA=frame["RA"].to_numpy(),
        Dec=frame["Dec"].to_numpy(),
        e1=cal["e"][0] + 0.002,
        e2=cal["e"][1] - 0.001,
        w_iv=cal["w"],
    )
    cv._results = {
        "release": SimpleNamespace(
            dat_shear=plain, temporarily_read_data=lambda **_: nullcontext()
        )
    }
    cv.cc["release"]["shear"]["R"] = 1.0
    patch_res = cv.calculate_additive_bias()["release"]
    assert patch_res["source"] == "patches"
    assert patch_res["c1_err_jk"] > 0 and patch_res["c2_err_jk"] > 0
    assert np.asarray(patch_res["covariance"]).shape == (2, 2)
