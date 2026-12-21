"""A universe's decisions become settings through a section's options.yaml."""

import importlib.util
from pathlib import Path

import pytest
import yaml

from sp_validation import astra_options

REPO = Path(__file__).resolve().parents[3]
PAPER = REPO / "papers/tomographic/catalog/options.yaml"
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


def test_v2_0_0_grids_come_from_the_papers_options():
    paper, chosen = astra_options.resolve_section("catalog", PAPER)
    section, selected = astra_options.resolve_section(
        "catalog.data_vectors", DATA_VECTORS, universe="v2_0_0"
    )
    assert chosen["reporting_grid"] == "log_20_bins_1_250"
    both = astra_options.settings([PAPER, DATA_VECTORS], {**chosen, **selected})
    assert both == astra_options.deep_merge(paper, section)
    cv = both["cosmo_val"]
    assert (cv["theta_min"], cv["theta_max"], cv["nbins"], cv["npatch"]) == (
        1.0,
        250.0,
        20,
        100,
    )
    assert cv["integration"] == {"min_sep": 0.08, "max_sep": 300.0, "nbins": 1000}


def test_a_derived_universe_inherits_its_parents_decisions():
    universes = {
        "a": {"decisions": {"grid": "fine", "cut": "none"}},
        "b": {"derived_from": "a", "decisions": {"cut": "ccds"}},
    }
    assert astra_options.decisions(universes, "b") == {"grid": "fine", "cut": "ccds"}
    v2_0_0, v2_0_1 = (
        astra_options.resolve_section("catalog.data_vectors", DATA_VECTORS, universe=u)
        for u in ("v2_0_0", "v2_0_1")
    )
    assert v2_0_0[1]["full_sample"] == "every_calibrated_galaxy"
    assert v2_0_1[1]["full_sample"] == "union_of_bins"
    assert {k: v for k, v in v2_0_1[1].items() if k != "full_sample"} == {
        k: v for k, v in v2_0_0[1].items() if k != "full_sample"
    }


def test_an_unlisted_option_is_refused(tmp_path):
    options = tmp_path / "options.yaml"
    options.write_text(yaml.safe_dump({"grid": {"a": {"n": 1}}}))
    assert astra_options.settings(options, {"grid": "a"}) == {"n": 1}
    with pytest.raises(ValueError, match="unknown option"):
        astra_options.settings(options, {"grid": "b"})


@pytest.mark.parametrize("version", ["v2.0.0", "v2.0.1"])
def test_the_workflow_overlays_the_universe_on_its_config(version):
    spec = importlib.util.spec_from_file_location(
        "workflow_common", REPO / "workflow" / "common.py"
    )
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    config = yaml.safe_load((REPO / f"cosmo_val/config/{version}.yaml").read_text())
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
    assert selected["galaxy_layout"] == "skills_positions"
    assert selected["psf_model"] == "psfex_stamps"
    assert resolved["layout"] == "skills"
    assert resolved["psf_model"] == "psfex"
    assert resolved["psf"]["model"] == "psfex"
    assert resolved["psf"]["vary"] is True
    assert "star_population" in resolved
    assert "grid_spacing_arcsec" not in resolved
    assert resolved["mag_range"] == [15.0, 27.0]
    assert resolved["weight_table"].endswith("des_weights.fits")


def test_resolve_grid_and_self_weight_overrides():
    resolved, selected = astra_options.resolve_section(
        "catalog.shear_calibration",
        SHEAR_CAL_OPTIONS,
        universe="v2_0_0",
        overrides={
            "galaxy_layout": "lattice_10arcsec",
            "magnitude_range": "r18p5_26p0",
            "simulation_weight_table": "self_fitted",
        },
    )
    assert selected["psf_model"] == "psfex_stamps"
    assert resolved["layout"] == "grid"
    assert resolved["psf_model"] == "psfex"
    assert resolved["psf"]["vary"] is True
    assert resolved["mag_range"] == [18.5, 26.0]
    assert "star_population" in resolved
    assert resolved["grid_spacing_arcsec"] == 10.0
    assert resolved["weight_table"] == "self"


@pytest.mark.parametrize(
    "layout_opt,expected_layout",
    [("skills_positions", "skills"), ("lattice_10arcsec", "grid")],
)
def test_both_layouts_use_identical_realistic_psf_and_stars(
    layout_opt, expected_layout
):
    resolved, _ = astra_options.resolve_section(
        "catalog.shear_calibration",
        SHEAR_CAL_OPTIONS,
        universe="v2_0_0",
        overrides={"galaxy_layout": layout_opt},
    )
    assert resolved["layout"] == expected_layout
    assert resolved["psf_model"] == "psfex"
    assert resolved["psf"]["vary"] is True
    assert "star_population" in resolved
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


@pytest.mark.parametrize(
    "universe, entry", [("v2_0_0", "SP_v2.0.0"), ("v2_0_1", "SP_v2.0.1")]
)
def test_a_universes_star_cuts_reach_the_catalogue_entry(universe, entry, tmp_path):
    """ρ/τ's recipe runs entry SP_v2.0.0 for every universe; the psf_systematics
    options it selects give that entry the star cuts of the universe's own
    catalogue-config entry."""
    from argparse import Namespace

    from sp_validation import blinding
    from sp_validation.cosmo_val import recipe

    psf = REPO / "papers/tomographic/catalog/analyses/psf_systematics"
    spec = yaml.safe_load((REPO / "astra.yaml").read_text())
    chosen = astra_options.decisions(spec["universes"], universe)
    select = [
        f"{name}={chosen[f'catalog.psf_systematics.{name}']}"
        for name in ("star_size_residual_cut", "rho_sky_weighting")
    ]
    blind = tmp_path / "unions.blind.json"
    blind.write_text("{}")
    args = Namespace(
        version="SP_v2.0.0",
        catalogue=str(tmp_path),
        nz=str(blind),
        blind=str(blind),
        cat_config=str(blinding.REPO_CAT_CONFIG),
        options=[str(psf / "options.yaml")],
        select=select,
    )
    with recipe.catalogue_entry(args) as (path, _):
        got = yaml.safe_load(path.read_text())["SP_v2.0.0"]["psf"]
    want = yaml.safe_load(blinding.REPO_CAT_CONFIG.read_text())[entry]["psf"]
    assert got.get("max_size_residual") == want.get("max_size_residual")
    assert got["match_rho_sky"] == want.get("match_rho_sky", False)
