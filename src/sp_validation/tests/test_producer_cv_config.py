"""Tests for wiring pseudo-Cl and rho/tau producers to cv_init_params(config) (#381)."""

import builtins
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = REPO_ROOT / "workflow" / "scripts"


def _load_script(name):
    path = SCRIPTS_DIR / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_generate_pseudo_cl_forwards_cv_params(monkeypatch, tmp_path):
    """Config-derived cv_params reach CosmologyValidation with explicit overrides winning."""
    from sp_validation.cosmo_val import cl as mod

    captured = {}

    class _FakeCV:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self._pseudo_cls = {
                kwargs["versions"][0]: {
                    "tomo_bin_all": {"pseudo_cl": {"ELL": np.array([10.0, 20.0])}}
                }
            }

        def calculate_pseudo_cl(self, *, compute_tomography, out_path):
            captured["_compute_tomography"] = compute_tomography
            captured["_out_path"] = out_path

    monkeypatch.setattr(mod, "CosmologyValidation", _FakeCV)
    out = tmp_path / "pseudo_cl.sacc"
    cv_params = {
        "cell_method": "map",
        "nrandom_cell": 7,
        "noise_bias_method": "random",
        "fiducial_input_inka": "decoupled",
        "cell_seed": 42,
        "pol_factor": 1,
        "nside": 256,
    }
    mod.measure(
        version="SP_toy",
        out_path=str(out),
        cat_config="/tmp/cat.yaml",
        nside=512,
        npatch=1,
        binning="powspace",
        nbins=16,
        power=0.75,
        cv_params=cv_params,
    )

    assert captured["cell_method"] == "map"
    assert captured["nrandom_cell"] == 7
    assert captured["noise_bias_method"] == "random"
    assert captured["fiducial_input_inka"] == "decoupled"
    assert captured["cell_seed"] == 42
    assert captured["pol_factor"] == 1
    # Explicit rule arguments override cv_params defaults.
    assert captured["nside"] == 512
    assert captured["n_ell_bins"] == 16
    assert captured["power"] == 0.75


def test_generate_pseudo_cl_cov_forwards_cv_params(monkeypatch, tmp_path):
    """Config-derived cv_params reach CosmologyValidation in the covariance producer."""
    mod = _load_script("generate_pseudo_cl_cov.py")
    captured = {}

    class _FakeCV:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def calculate_pseudo_cl_inka_cov(self, *, compute_tomography):
            captured["_compute_tomography"] = compute_tomography

        def _output_path_pseudo_cl_cov(self, version, method, tomography=False):
            return str(tmp_path / "missing_cov.fits")

    monkeypatch.setattr(mod, "CosmologyValidation", _FakeCV)
    cv_params = {
        "cell_method": "map",
        "nrandom_cell": 3,
        "noise_bias_method": "random",
        "fiducial_input_inka": "decoupled",
        "cell_seed": 99,
        "pol_factor": 1,
    }
    mod.generate_pseudo_cl_cov(
        version="SP_toy",
        output_dir=str(tmp_path),
        cat_config="/tmp/cat.yaml",
        nside=64,
        npatch=1,
        binning="powspace",
        nbins=8,
        power=0.25,
        cv_params=cv_params,
    )

    assert captured["cell_method"] == "map"
    assert captured["nrandom_cell"] == 3
    assert captured["noise_bias_method"] == "random"
    assert captured["fiducial_input_inka"] == "decoupled"
    assert captured["cell_seed"] == 99
    assert captured["pol_factor"] == 1
    assert captured["nside"] == 64
    assert captured["power"] == 0.25


def test_run_rho_tau_forwards_cv_params(monkeypatch, tmp_path):
    """run_rho_tau.py forwards cv_params keys (e.g. compute_cov_rho, pol_factor)."""
    captured = {}

    class _FakeCV:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def calculate_rho_tau_stats(self, *, tomography):
            captured["_tomography"] = tomography

    fake_cv_runner = SimpleNamespace(
        _unbuffer_streams=lambda: None,
        verify_outputs=lambda smk: None,
    )
    fake_cosmo_val = SimpleNamespace(CosmologyValidation=_FakeCV)
    fake_smk = SimpleNamespace(
        params={
            "ver": "SP_toy",
            "min_sep": "1.0",
            "max_sep": "250.0",
            "nbins": "20",
            "npatch": "100",
            "cat_config": "/tmp/cat.yaml",
            "output_dir": str(tmp_path),
            "cov_estimate_method": "jk",
            "b_target": 0.02,
            "cv_params": {
                "compute_cov_rho": False,
                "pol_factor": 1,
                "rho_tau_method": "lsq",
                "cov_estimate_method": "th",
            },
        }
    )

    monkeypatch.setitem(sys.modules, "cv_runner", fake_cv_runner)
    monkeypatch.setitem(sys.modules, "sp_validation.cosmo_val", fake_cosmo_val)
    monkeypatch.setattr(builtins, "snakemake", fake_smk, raising=False)

    path = SCRIPTS_DIR / "run_rho_tau.py"
    spec = importlib.util.spec_from_file_location("run_rho_tau_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert captured["compute_cov_rho"] is False
    assert captured["pol_factor"] == 1
    assert captured["rho_tau_method"] == "lsq"
    assert captured["cov_estimate_method"] == "jk"
    assert captured["b_target"] == 0.02
    assert captured["_tomography"] is False


def test_v2_config_uses_ccl_hmcode_logt_agn_key():
    """v2.0.0.yaml uses CCL's HMCode_logT_AGN spelling (not HMCode_log_T_AGN)."""
    cfg = yaml.safe_load((REPO_ROOT / "cosmo_val/config/v2.0.0.yaml").read_text())
    camb = cfg["cosmo_val"]["cosmo_params"]["extra_params"]["camb"]
    assert "HMCode_logT_AGN" in camb
    assert "HMCode_log_T_AGN" not in camb


def test_v2_pseudo_cl_settings_come_from_the_universe():
    """Universe v2_0_0's harmonic options give v2.0.0's pseudo-Cl settings,
    which the workflow config no longer carries itself."""
    from sp_validation import astra_options
    from sp_validation.cosmo_val.cl import suite_settings

    config = REPO_ROOT / "cosmo_val" / "config" / "v2.0.0.yaml"
    options = (
        REPO_ROOT / "papers/tomographic/catalog/analyses/data_vectors/options.yaml"
    )
    raw = yaml.safe_load(config.read_text())
    assert "binning" not in raw["cosmo_val"] and "harmonic" not in raw
    _, selected = astra_options.resolve_section("catalog.data_vectors", options)
    suite = suite_settings(config, options, selected)
    assert (suite["cell_method"], suite["binning"]) == ("catalog", "powspace")
    assert (suite["n_ell_bins"], suite["power"], suite["nside"]) == (32, 0.5, 1024)
