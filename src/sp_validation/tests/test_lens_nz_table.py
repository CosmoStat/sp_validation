"""Tests for lens/source n(z) table termination and Survey.nz interpolation."""

from pathlib import Path

import numpy as np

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


def test_survey_nz_zero_pads_truncated_table(tmp_path):
    """Survey.nz must zero-pad outside a table's redshift range rather than flat-clamp."""
    z_tab = np.linspace(0.05, 1.0, 20)
    nz_lens = np.full_like(z_tab, 1.0)
    lens_path = tmp_path / "lens_trunc.txt"
    np.savetxt(lens_path, np.column_stack([z_tab, nz_lens]))

    z_src = np.linspace(0.05, 1.5, 30)
    nz_src = np.full_like(z_src, 1.0)
    src_path = tmp_path / "src_trunc.txt"
    np.savetxt(src_path, np.column_stack([z_src, nz_src]))

    recipe = {
        "z_grid": [0.005, 3.995, 0.01],
        "lenses": {"nz": str(lens_path), "bias": [1.0]},
        "sources": {"nz": str(src_path)},
    }
    sv = Survey(recipe)
    sv.__dict__["source_survey"] = [{"n_eff": 1.0, "sigma_e_per_component": 0.27}]
    nz = sv.nz
    assert np.all(nz["g0"][sv.z > 1.0] == 0.0)
    assert np.all(nz["g0"][sv.z < 0.05] == 0.0)
    assert np.all(nz["l0"][sv.z > 1.5] == 0.0)
    assert np.isclose(np.trapezoid(nz["g0"], sv.z), 1.0)
    assert np.isclose(np.trapezoid(nz["l0"], sv.z), 1.0)
