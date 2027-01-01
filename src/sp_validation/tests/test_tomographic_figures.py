"""The B-mode PTE table and every tomographic figure, from one synthetic SACC."""

import json

import numpy as np
import pytest
from scipy import stats

from sp_validation import blinding, sacc_io
from sp_validation.cosmo_val import bmode_ptes
from sp_validation.dashboard import tomography

REPORTING = (1.0, 250.0, 20)


@pytest.fixture(scope="module")
def data_vector():
    """Two bins; every point is drawn from its own unit-scaled Gaussian."""
    rng = np.random.default_rng(3)
    edges = np.geomspace(1.0, 250.0, 21)
    theta = np.sqrt(edges[1:] * edges[:-1])
    z = np.linspace(0.01, 2, 20)
    s = sacc_io.new_sacc({i: (z, np.exp(-((z - 0.5 - 0.3 * i) ** 2))) for i in (0, 1)})
    ell = np.linspace(20, 1900, 8)
    for pair in ((0, 0), (0, 1), (1, 1)):
        draw = lambda n: 1e-6 * rng.normal(size=n)  # noqa: E731
        sacc_io.add_xi(s, pair, theta, draw(20), draw(20), grid="reporting")
        sacc_io.add_pseudo_cl(
            s,
            pair,
            ell,
            *(draw(8) for _ in range(3)),
            window_ells=np.arange(2000),
            window_weights=np.full((2000, 8), 1 / 2000),
        )
        sacc_io.add_cosebis(s, pair, draw(5), (12, 83), Bn=draw(5))
        modes = {key: draw(20) for key in sacc_io.PURE_KEYS}
        sacc_io.add_pure_eb(s, pair, theta, **modes)
    for k in range(6):
        sacc_io.add_rho(s, k, theta, draw(20), draw(20))
    for i in (0, 1):
        for k in (0, 2, 5):
            sacc_io.add_tau(s, (i, i), k, theta, draw(20), draw(20))
    s.add_covariance(np.diag(np.full(len(s.mean), 1e-12)))
    return s


def test_ptes_are_the_data_vectors_own(data_vector):
    """With a diagonal covariance each χ² is the sum of squared pulls; the
    pure-mode tests keep the 7 reporting bins nearest 12–83 arcmin."""
    table = bmode_ptes.ptes(data_vector, REPORTING, (12, 83), (300, 1600))
    assert set(table["pairs"]) == {"1x1", "1x2", "2x2"}
    rows = data_vector.indices(sacc_io.CL_BB, ("source_0", "source_1"))
    chi2 = np.sum((data_vector.mean[rows] / 1e-6) ** 2)
    found = table["pairs"]["1x2"]["cl_bb"]
    assert found["chi2"] == pytest.approx(chi2)
    assert found["pte"] == pytest.approx(stats.chi2.sf(chi2, 8))
    dof = {name: test["dof"] for name, test in table["joint"].items()}
    assert dof == dict(cl_bb=24, cl_eb=24, cosebis_b=15, xip_b=21, xim_b=21, xi_b=42)
    parts = [table["pairs"][p]["xi_b"]["chi2"] for p in table["pairs"]]
    assert table["joint"]["xi_b"]["chi2"] == pytest.approx(sum(parts))


def test_an_offset_shared_by_one_group_shows_in_its_amplitude(data_vector):
    """An offset of 0.8σ in every BB point is found by the amplitude of the low
    bins; the mocks give its distribution without it."""
    s = data_vector.copy()
    rng = np.random.default_rng(4)
    mocks = 1e-6 * rng.normal(size=(400, len(s.mean)))
    rows = [
        i
        for pair in s.get_tracer_combinations(sacc_io.CL_BB)
        for i in s.indices(sacc_io.CL_BB, pair)
    ]
    for i in rows:
        s.data[i].value = 0.8e-6
    table = bmode_ptes.amplitudes(s, (300, 1600), mocks)
    assert set(table) == {"all", "auto", "low"}  # two bins: no high pair
    found = table["low"]["cl_bb"]
    used = 4 * 3  # bandpowers with 300 < ℓ < 1600, in three pairs
    assert found["value"] == pytest.approx(0.8e-6)
    assert found["sigma"] == pytest.approx(1e-6 / np.sqrt(used))
    assert found["pte"] == pytest.approx(2 * stats.norm.sf(0.8 * np.sqrt(used)))
    assert found["mocks"]["scatter"] == pytest.approx(found["sigma"], rel=0.1)
    assert found["mocks"]["at_or_above"] <= 3
    assert abs(table["low"]["cl_eb"]["value"]) < 4 * found["sigma"]


@pytest.mark.parametrize("figure", tomography.FIGURES)
def test_every_figure_draws_from_the_files(data_vector, tmp_path, figure):
    path, ptes, out = (tmp_path / n for n in ("dv.sacc", "ptes.json", "figure.png"))
    sacc_io.save(data_vector, path, blind=blinding.NONE)
    ptes.write_text(
        json.dumps(bmode_ptes.ptes(data_vector, REPORTING, (12, 83), (300, 1600)))
    )
    tomography.main([figure, str(path), "--ptes", str(ptes), "--out", str(out)])
    assert out.stat().st_size > 5000
