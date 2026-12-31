"""Tests for lens/source n(z) table termination and Survey.nz interpolation."""

from pathlib import Path

import numpy as np
import pytest

from sp_validation.cloe.survey import Survey

REPO_ROOT = Path(__file__).resolve().parents[3]
THREEXTWOPT = REPO_ROOT / "papers" / "tomographic" / "3x2pt"


def test_all_3x2pt_nz_tables_end_at_zero():
    """Every tabulated n(z) under papers/tomographic/3x2pt/ ending below z=3.995 must end at zero."""
    tables = sorted(THREEXTWOPT.rglob("*nz*.txt"))
    assert tables, "expected tabulated n(z) files under papers/tomographic/3x2pt/"
    for path in tables:
        data = np.loadtxt(path)
        assert data.ndim == 2 and data.shape[1] >= 2, path
        if data[-1, 0] < 3.995:
            assert np.all(data[-1, 1:] == 0.0), (
                f"{path} has nonzero final row at z={data[-1, 0]}: {data[-1, 1:]}"
            )
    lsx = np.loadtxt(THREEXTWOPT / "magnification" / "results_nz" / "lsx_lens_nz.txt")
    assert np.all(lsx[-1, 1:] == 0.0)


def test_survey_nz_rejects_nonzero_truncated_and_zero_pads_terminated(tmp_path):
    """Survey.nz rejects tables with nonzero boundary outside z_grid and zero-pads terminated ones."""
    z_tab = np.linspace(0.05, 1.0, 20)
    nz_trunc = np.full_like(z_tab, 1.0)
    lens_trunc = tmp_path / "lens_trunc.txt"
    np.savetxt(lens_trunc, np.column_stack([z_tab, nz_trunc]))

    z_src = np.linspace(0.05, 1.5, 30)
    nz_src = np.ones_like(z_src)
    nz_src[0] = 0.0
    nz_src[-1] = 0.0
    src_path = tmp_path / "src_term.txt"
    np.savetxt(src_path, np.column_stack([z_src, nz_src]))

    recipe_bad = {
        "z_grid": [0.005, 3.995, 0.01],
        "lenses": {"nz": str(lens_trunc), "bias": [1.0]},
        "sources": {"nz": str(src_path)},
    }
    sv_bad = Survey(recipe_bad)
    sv_bad.__dict__["source_survey"] = [{"n_eff": 1.0, "sigma_e_per_component": 0.27}]
    with pytest.raises(ValueError, match="nonzero boundary value"):
        _ = sv_bad.nz

    nz_lens_term = np.ones_like(z_tab)
    nz_lens_term[0] = 0.0
    nz_lens_term[-1] = 0.0
    lens_term = tmp_path / "lens_term.txt"
    np.savetxt(lens_term, np.column_stack([z_tab, nz_lens_term]))

    recipe_ok = {
        "z_grid": [0.005, 3.995, 0.01],
        "lenses": {"nz": str(lens_term), "bias": [1.0]},
        "sources": {"nz": str(src_path)},
    }
    sv = Survey(recipe_ok)
    sv.__dict__["source_survey"] = [{"n_eff": 1.0, "sigma_e_per_component": 0.27}]
    nz = sv.nz
    assert np.all(nz["g0"][sv.z > 1.0] == 0.0)
    assert np.all(nz["g0"][sv.z < 0.05] == 0.0)
    assert np.all(nz["l0"][sv.z > 1.5] == 0.0)
    assert np.isclose(np.trapezoid(nz["g0"], sv.z), 1.0)
    assert np.isclose(np.trapezoid(nz["l0"], sv.z), 1.0)
