"""Unit tests for sp_validation.theory and analysis_cosmology.json."""

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from sp_validation import blinding, pseudo_cl, theory
from sp_validation import sacc_io as sio


def test_default_analysis_cosmology_and_separation_from_blind_reference():
    cosmo = theory.load_analysis_cosmology()
    assert cosmo.schema_version == 1
    assert cosmo.kind == "initial_reference"
    assert cosmo.blind is None
    assert cosmo.iteration == 0
    assert cosmo.converged is False
    assert cosmo.Omega_m == pytest.approx(0.30966)
    assert cosmo.sigma_8 == pytest.approx(0.8102)
    assert cosmo.logT_AGN == 7.8
    assert cosmo.A_IA == 0.0
    assert cosmo.S8 == pytest.approx(0.8102 * math.sqrt(0.30966 / 0.3))

    # Frozen blind reference remains strictly separate (logT_AGN = 7.5).
    blind_ref = blinding.fiducial()
    assert blind_ref["logT_AGN"] == 7.5
    assert blind_ref["logT_AGN"] != cosmo.logT_AGN


def test_analysis_cosmology_json_round_trip(tmp_path):
    bestfit = theory.AnalysisCosmology(
        Omega_m=0.295,
        Omega_b=0.0485,
        h=0.68,
        n_s=0.965,
        sigma_8=0.79,
        m_nu=0.06,
        w0=-1.0,
        wa=0.0,
        logT_AGN=7.75,
        A_IA=0.45,
        eta_IA=-0.5,
        z_pivot_IA=0.62,
        kind="blinded_bestfit",
        blind="unions",
        iteration=2,
        converged=True,
        source="MAP iteration 2",
        source_sacc_sha256="deadbeef",
        max_shift_sigma=0.04,
    )
    out = bestfit.save(tmp_path / "analysis_cosmology.json")
    loaded = theory.load_analysis_cosmology(out)
    assert loaded == bestfit

    raw = json.loads(out.read_text())
    assert theory.normalize_params(raw) == bestfit.to_params()


def test_analysis_cosmology_validation_rejects_bad_inputs():
    with pytest.raises(ValueError, match="kind"):
        theory.AnalysisCosmology(kind="unknown")
    with pytest.raises(ValueError, match="schema_version"):
        theory.AnalysisCosmology(schema_version=2)
    with pytest.raises(ValueError, match="Inconsistent S8"):
        theory.normalize_params({"Omega_m": 0.3, "S8": 0.85, "sigma_8": 0.70})


def test_normalize_params_handles_legacy_aliases_and_rejects_ccl_object():
    normalized = theory.normalize_params(
        {
            "Omega_m": 0.31,
            "Omega_b": 0.049,
            "h": 0.68,
            "sig8": 0.81,
            "ns": 0.96,
            "mnu": 0.06,
            "extra_params": {"camb": {"HMCode_logT_AGN": 7.75}},
        }
    )
    assert normalized["Omega_m"] == 0.31
    assert normalized["n_s"] == 0.96
    assert normalized["m_nu"] == 0.06
    assert normalized["logT_AGN"] == 7.75
    assert normalized["S8"] == pytest.approx(0.81 * math.sqrt(0.31 / 0.3))
    # Safe to override S8 without colliding with a stale sigma_8 key.
    shifted = {**normalized, "S8": 0.85}
    assert theory.normalize_params(shifted)["S8"] == 0.85

    with pytest.raises(TypeError, match="plain cosmology parameters"):
        theory.normalize_params(object())


def test_theory_and_blinding_are_stdlib_only_at_import():
    src = Path(theory.__file__).resolve().parents[1]
    code = (
        "import importlib.util, sys\n"
        f"sys.path.insert(0, {str(src)!r})\n"
        "import sp_validation.theory\n"
        "spec = importlib.util.spec_from_file_location('blinding_standalone', "
        f"{str(Path(blinding.__file__).resolve())!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "assert mod.fiducial()['logT_AGN'] == 7.5\n"
        "for heavy in ('pyccl', 'camb', 'cs_util', 'numpy'):\n"
        "    assert heavy not in sys.modules, f'unexpected import: {heavy}'\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_xi_pm_matches_sacc_shear_and_responds_to_ia():
    z = np.linspace(0.0, 3.0, 151)
    nz0 = np.exp(-0.5 * ((z - 0.5) / 0.15) ** 2)
    nz1 = np.exp(-0.5 * ((z - 1.0) / 0.20) ** 2)
    theta = np.array([2.0, 15.0, 100.0])

    params = theory.load_analysis_cosmology().to_params()
    s = sio.new_sacc({0: (z, nz0), 1: (z, nz1)})
    sio.add_xi(s, (0, 0), theta, 0 * theta, 0 * theta, grid="reporting")
    sio.add_xi(s, (0, 1), theta, 0 * theta, 0 * theta, grid="reporting")

    vec = theory.shear(params, s)
    xip_00, xim_00 = theory.xi_pm(params, z, nz0, theta)
    xip_01, xim_01 = theory.xi_pm(params, z, nz0, theta, nz_b=nz1)

    np.testing.assert_allclose(
        vec[s.indices(sio.XI_PLUS, tracers=("source_0", "source_0"))],
        xip_00,
        rtol=1e-13,
        atol=0.0,
    )
    np.testing.assert_allclose(
        vec[s.indices(sio.XI_MINUS, tracers=("source_0", "source_0"))],
        xim_00,
        rtol=1e-13,
        atol=0.0,
    )
    np.testing.assert_allclose(
        vec[s.indices(sio.XI_PLUS, tracers=("source_0", "source_1"))],
        xip_01,
        rtol=1e-13,
        atol=0.0,
    )

    xip_ia, _ = theory.xi_pm({**params, "A_IA": 1.0, "eta_IA": 1.5}, z, nz0, theta)
    assert not np.allclose(xip_ia, xip_00)


def test_c_ell_camb_preserves_neutrino_mass_and_matches_ccl():
    z = np.linspace(0.0, 3.0, 150)
    nz = np.column_stack(
        [
            np.exp(-0.5 * ((z - 0.5) / 0.15) ** 2),
            np.exp(-0.5 * ((z - 1.0) / 0.20) ** 2),
        ]
    )
    ell = np.arange(1, 1001)

    base = theory.load_analysis_cosmology().to_params()
    cl_camb_006 = theory.c_ell(base, z, nz, ell, backend="camb")
    cl_ccl_006 = theory.c_ell(base, z, nz, ell, backend="ccl")
    assert set(cl_camb_006) == {"W1xW1", "W1xW2", "W2xW2"}
    for key in cl_camb_006:
        rel = abs(cl_camb_006[key][-1] - cl_ccl_006[key][-1]) / cl_ccl_006[key][-1]
        assert rel < 5e-3, f"{key}: CAMB vs CCL rel={rel:.4%}"

    # Neutrino mass enters CAMB directly (no CCL->CAMB bridge dropping m_nu).
    heavy_nu = {**base, "m_nu": 0.30}
    cl_camb_030 = theory.c_ell(heavy_nu, z, nz[:, 0], ell, backend="camb")["W1xW1"]
    cl_ccl_030 = theory.c_ell(heavy_nu, z, nz[:, 0], ell, backend="ccl")["W1xW1"]
    rel_030 = abs(cl_camb_030[-1] - cl_ccl_030[-1]) / cl_ccl_030[-1]
    assert rel_030 < 5e-3
    assert not np.allclose(
        cl_camb_030[-1], cl_camb_006["W1xW1"][-1], rtol=5e-3, atol=0.0
    )

    # Zero neutrino mass works cleanly.
    cl_zero = theory.c_ell({**base, "m_nu": 0.0}, z, nz[:, 0], ell, backend="camb")
    assert np.all(np.isfinite(cl_zero["W1xW1"]))

    # CAMB backend refuses silent dropping of non-zero IA.
    with pytest.raises(ValueError, match="intrinsic alignments"):
        theory.c_ell({**base, "A_IA": 0.5}, z, nz[:, 0], ell, backend="camb")


def test_pseudo_cl_get_fiducial_cl_uses_plain_params_not_ccl_object():
    z = np.linspace(0.0, 2.5, 100)
    nz = np.exp(-0.5 * ((z - 0.7) / 0.2) ** 2)
    cl = pseudo_cl.get_fiducial_cl(z, nz, lmax=64, params=None, backend="ccl")
    assert list(cl) == ["W1xW1"]
    assert cl["W1xW1"].shape == (64,)

    with pytest.raises(TypeError, match="plain cosmology parameters"):
        pseudo_cl.get_fiducial_cl(z, nz, lmax=64, params=theory.cosmology())
