"""Unified smoke and invariant tests for UNIONS 3x2pt Theory Wave 1 modules.

Verifies that all six Wave 1 theory suites import cleanly without hardcoded
machine-local paths, load bundled forecast inputs, and satisfy basic physical
and mathematical invariants.
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

THEORY_DIR = Path(__file__).resolve().parent
COV_DIR = THEORY_DIR / "covariance_budget"
JOINT_DIR = THEORY_DIR / "joint_3d_fullshape"

for p in (THEORY_DIR, COV_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


@pytest.mark.parametrize(
    "module_name",
    [
        "ia_3x2pt_engine",
        "run_ia_misspecification",
        "run_ia_self_calibration",
        "nonlimber_rsd_mag_lib",
        "audit_nonlimber_rsd_mag",
        "photoz_tomo_core",
        "photoz_nuisance_stress_test",
        "tomography_design_study",
        "scale_cuts_baryons",
        "plot_scale_cuts_baryons",
        "unions_setup",
        "masks_and_coupling",
        "cov_budget_harmonic",
        "mock_noise_and_hybrid",
        "point_mass_marginalization",
        "joint_3d_fullshape.config",
        "joint_3d_fullshape.cosmology_backend",
        "joint_3d_fullshape.model_2d_3x2pt",
        "joint_3d_fullshape.model_3d_fullshape",
        "joint_3d_fullshape.fisher_and_likelihood",
        "joint_3d_fullshape.run_all_forecasts",
        "joint_3d_fullshape.plot_figures",
    ],
)
def test_all_wave1_modules_import(module_name: str) -> None:
    """Every Wave 1 theory module must import cleanly."""
    if module_name == "masks_and_coupling":
        pytest.importorskip("healpy")
    mod = importlib.import_module(module_name)
    assert mod is not None


def test_bundled_results_json_parse() -> None:
    """Distilled Wave 1 summary JSONs must exist and parse cleanly."""
    results_dir = THEORY_DIR / "results"
    expected = [
        "ia_misspecification_matrix.json",
        "ia_self_calibration.json",
        "photoz_nuisance_stress_test.json",
        "tomography_design_summary.json",
    ]
    for name in expected:
        path = results_dir / name
        assert path.exists(), f"Missing {path}"
        data = json.loads(path.read_text())
        assert isinstance(data, (dict, list)) and len(data) > 0


def test_covariance_budget_smoke() -> None:
    """Covariance budget survey loader, bandpowers, and mock-noise monotonicity."""
    import mock_noise_and_hybrid as mnh
    import unions_setup as us

    survey = us.load_survey()
    assert survey.n_lens == 5
    assert survey.n_source == 4
    assert len(survey.pairs) == 27
    for field in ("g0", "g4", "l0", "l3"):
        assert survey.noise_power(field) > 0.0

    # Mock-noise variance inflation must decrease monotonically with N_mocks
    f_small = mnh.analytic_mock_factors(n_mocks=250, n_d=100, n_p=10)
    f_large = mnh.analytic_mock_factors(n_mocks=2000, n_d=100, n_p=10)
    assert f_small["sqrt_M_DS"] > f_large["sqrt_M_DS"] > 1.0


def test_ia_engine_smoke() -> None:
    """IA engine loads bundled n(z) tables and builds valid survey/layout."""
    import ia_3x2pt_engine as ia

    sources = ia.load_unions_sources()
    lenses = ia.load_lsx_lenses()
    assert len(sources) == 4
    assert len(lenses) == 5
    for b in sources + lenses:
        norm = float(np.trapezoid(b.nz, b.z))
        assert np.isclose(norm, 1.0, atol=1e-3)
        assert 0.0 < b.z_mean < 2.0

    survey = ia.build_default_survey()
    cosmo_fid = ia.build_cosmology(ia.FIDUCIAL_COSMO)
    layout = ia.build_layout(survey, cosmo_fid)
    assert layout.n_data > 0


def test_photoz_tomo_core_smoke() -> None:
    """Photo-z tomography core loads sources and shift/stretch preserves normalization."""
    import photoz_tomo_core as core

    z_grid, nz_sources, cov_dz = core.load_unions_sources()
    assert len(nz_sources) == 4
    assert cov_dz.shape == (4, 4)
    assert np.allclose(cov_dz, cov_dz.T)
    assert np.all(np.linalg.eigvalsh(cov_dz) > 0.0)

    nz0 = nz_sources[0]
    z0_mean = float(np.trapezoid(z_grid * nz0, z_grid))
    shifted = core.transform_nz(z_grid, nz0, dz=0.02, stretch=1.0)
    assert np.isclose(float(np.trapezoid(shifted, z_grid)), 1.0, atol=1e-3)
    z_shifted_mean = float(np.trapezoid(z_grid * shifted, z_grid))
    assert np.isclose(z_shifted_mean - z0_mean, 0.02, atol=5e-3)


def test_scale_cuts_baryons_smoke() -> None:
    """Scale-cuts/baryons builds survey and verifies baryon suppression at small scales."""
    import scale_cuts_baryons as scb

    survey = scb.build_survey("lsx")
    assert len(survey.nz_l) == 5
    assert len(survey.nz_s) == 4

    # Baryonic feedback (FLAMINGO strong) must suppress P(k) at k ~ 1 h/Mpc
    h = 0.67
    k_mpc = np.array([0.05, 1.0, 3.0]) * h
    z_arr = np.array([0.3])
    supp_fid = scb.flamingo_suppression(k_mpc, z_arr, h, variant="fiducial")[0]
    supp_str = scb.flamingo_suppression(k_mpc, z_arr, h, variant="strong")[0]
    assert np.isclose(supp_fid[0], 1.0, atol=0.02)
    assert 0.5 < supp_str[1] < supp_fid[1] < 1.0


def test_joint_3d_fullshape_smoke() -> None:
    """Joint 3D full-shape config and cosmology backend produce finite background/P(k)."""
    from joint_3d_fullshape.config import (
        ForecastConfig,
        build_lens_nz,
        build_source_nz,
        default_lsx_lens_bins,
        default_unions_source_bins,
    )
    from joint_3d_fullshape.cosmology_backend import compute_cosmology

    cfg = ForecastConfig()
    source_bins = default_unions_source_bins()
    lsx_bins = default_lsx_lens_bins()
    assert len(source_bins) == 4
    assert len(lsx_bins) == 5
    z = np.linspace(0.001, 2.5, 400)
    nz_s = build_source_nz(z, source_bins[0])
    nz_l = build_lens_nz(z, lsx_bins[0])
    assert np.isclose(float(np.trapezoid(nz_s, z)), 1.0, atol=1e-2)
    assert np.isclose(float(np.trapezoid(nz_l, z)), 1.0, atol=1e-2)

    cosmo = compute_cosmology(cfg.cosmo.as_dict())
    assert np.all(np.isfinite(cosmo.P_cb_lin))
    assert np.all(cosmo.P_cb_lin > 0.0)
    assert np.all(cosmo.H_kms_mpc > 0.0)
