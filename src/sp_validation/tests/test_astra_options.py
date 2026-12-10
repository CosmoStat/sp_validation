"""A universe's decisions become settings through a section's options.yaml."""

import importlib.util
from pathlib import Path

import pytest
import yaml

from sp_validation import astra_options

REPO = Path(__file__).resolve().parents[3]
DATA_VECTORS = REPO / "papers/tomographic/catalog/analyses/data_vectors/options.yaml"
SHEAR_CAL_OPTIONS = (
    REPO
    / "papers"
    / "tomographic"
    / "catalog"
    / "analyses"
    / "shear_calibration"
    / "options.yaml"
)


def test_v2_0_0_grids_come_from_the_data_vectors_options():
    settings, selected = astra_options.resolve_section(
        "catalog.data_vectors", DATA_VECTORS, universe="v2_0_0"
    )
    assert selected["reporting_grid"] == "log_20_bins_1_250"
    cv = settings["cosmo_val"]
    assert (cv["theta_min"], cv["theta_max"], cv["nbins"], cv["npatch"]) == (
        1.0,
        250.0,
        20,
        100,
    )
    assert cv["integration"] == {"min_sep": 0.08, "max_sep": 300.0, "nbins": 1000}


def test_an_unlisted_option_is_refused(tmp_path):
    options = tmp_path / "options.yaml"
    options.write_text(yaml.safe_dump({"grid": {"a": {"n": 1}}}))
    assert astra_options.settings(options, {"grid": "a"}) == {"n": 1}
    with pytest.raises(ValueError, match="unknown option"):
        astra_options.settings(options, {"grid": "b"})


def test_the_workflow_overlays_the_universe_on_its_config():
    spec = importlib.util.spec_from_file_location(
        "workflow_common", REPO / "workflow" / "common.py"
    )
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    config = yaml.safe_load((REPO / "cosmo_val/config/v2.0.0.yaml").read_text())
    common.apply_astra(config)
    assert config["cosmo_val"]["npatch"] == 100
    assert config["cosmo_val"]["b_target"] == 0.01
    grids = common.xi_grids(config, config["fiducial"])
    assert grids["integration"] == {
        "min_sep": 0.08,
        "max_sep": 300.0,
        "nbins": 1000,
        "npatch": 1,
    }


def test_resolve_v2_0_0_shear_calibration():
    resolved, selected = astra_options.resolve_section(
        "catalog.shear_calibration", SHEAR_CAL_OPTIONS, universe="v2_0_0"
    )
    assert selected["field"] == "fir_b0269"
    assert selected["galaxy_layout"] == "lattice_10arcsec"
    assert selected["psf_model"] == "psfex_stamps_centre"
    assert resolved["layout"] == "grid"
    assert resolved["psf_model"] == "fake"
    assert resolved["psf"]["model"] == "psfex"
    assert resolved["psf"]["vary"] is False
    assert resolved["grid_spacing_arcsec"] == 10.0
    assert resolved["mag_range"] == [18.5, 26.0]
    assert resolved["weight_table"].endswith("des_weights.fits")


def test_resolve_blended_overrides():
    resolved, selected = astra_options.resolve_section(
        "catalog.shear_calibration",
        SHEAR_CAL_OPTIONS,
        universe="v2_0_0",
        overrides={
            "galaxy_layout": "skills_positions",
            "magnitude_range": "r15p0_27p0",
            "psf_model": "psfex_stamps",
            "simulation_weight_table": "self_fitted",
        },
    )
    assert selected["psf_model"] == "psfex_stamps"
    assert resolved["layout"] == "skills"
    assert resolved["psf_model"] == "psfex"
    assert resolved["psf"]["vary"] is True
    assert resolved["mag_range"] == [15.0, 27.0]
    assert "star_population" in resolved
    assert "grid_spacing_arcsec" not in resolved
    assert resolved["weight_table"] == "self"


@pytest.mark.parametrize(
    "layout_opt,expected_layout",
    [("skills_positions", "skills"), ("lattice_10arcsec", "grid")],
)
@pytest.mark.parametrize(
    "psf_opt,expected_sp_psf,expected_vary,has_stars",
    [
        ("psfex_stamps", "psfex", True, True),
        ("psfex_stamps_centre", "fake", False, False),
    ],
)
def test_layout_and_psf_stars_are_orthogonal(
    layout_opt, expected_layout, psf_opt, expected_sp_psf, expected_vary, has_stars
):
    resolved, _ = astra_options.resolve_section(
        "catalog.shear_calibration",
        SHEAR_CAL_OPTIONS,
        universe="v2_0_0",
        overrides={"galaxy_layout": layout_opt, "psf_model": psf_opt},
    )
    assert resolved["layout"] == expected_layout
    assert resolved["psf_model"] == expected_sp_psf
    assert resolved["psf"]["vary"] is expected_vary
    assert ("star_population" in resolved) is has_stars
    assert ("grid_spacing_arcsec" in resolved) is (expected_layout == "grid")


def test_resolve_rejects_unknown_universe_decision_or_retired_option():
    with pytest.raises(ValueError, match="unknown ASTRA universe"):
        astra_options.resolve_section(
            "catalog.shear_calibration", SHEAR_CAL_OPTIONS, universe="nonexistent"
        )
    with pytest.raises(ValueError, match="unknown decision"):
        astra_options.resolve_section(
            "catalog.shear_calibration",
            SHEAR_CAL_OPTIONS,
            overrides={"bogus": "x"},
        )
    with pytest.raises(ValueError, match="unknown option"):
        astra_options.resolve_section(
            "catalog.shear_calibration",
            SHEAR_CAL_OPTIONS,
            overrides={"psf_model": "moffat_ccd_stars"},
        )
