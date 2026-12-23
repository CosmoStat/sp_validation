"""The N-body skies' catalogues: their file format, source planes and occupations."""

import numpy as np
import pytest

from sp_validation.mocks import nbody


def test_files_read_back(tmp_path):
    nside, rng = 4, np.random.default_rng(0)
    npix = 12 * nside**2
    maps = rng.normal(size=(4, npix)).astype("<f4")
    path = tmp_path / "map"
    with open(path, "wb") as f:
        np.array([0, nside], "<i4").tofile(f)
        np.array([npix], "<i8").tofile(f)
        np.array([0, 0], "<u4").tofile(f)
        for m in maps:
            m.tofile(f)
            np.array([0, 0], "<u4").tofile(f)
    for name, m in zip(("kappa", "gamma1", "gamma2", "omega"), maps):
        np.testing.assert_array_equal(nbody.plane_map(path, name), m)

    table = {k: rng.integers(0, 90, 7).astype(t) for k, t in nbody.COLUMNS}
    path = tmp_path / "halos"
    with open(path, "wb") as f:
        np.array([7], "<i4").tofile(f)
        for x in table.values():
            x.tofile(f)
    got = nbody.halo_columns(path, ("pid", "phi_s", "ipix", "snapshot"), stop=5)
    for k, x in got.items():
        np.testing.assert_array_equal(x, table[k][:5])


def test_planes_give_the_lensing_kernel():
    z = np.arange(0.005, 3, 0.01)
    for mean in (0.3, 0.6, 1.0):
        nz = z**2 * np.exp(-0.5 * ((z - mean) / 0.15) ** 2)
        w, error = nbody.plane_weights(z, nz, 34)
        assert np.all(w >= 0)
        assert w.sum() == pytest.approx(1, abs=0.03)
        assert np.abs(error).max() < 0.01


def test_occupation_has_the_density_and_bias():
    x = (nbody.LOG_MASS[1:] + nbody.LOG_MASS[:-1]) / 2
    density = np.where(x > 11.5, 1e-3 * 10 ** (-0.9 * (x - 12)), 0) * np.exp(
        -(10 ** (x - 14))
    )
    bias = 0.8 + 0.5 * 10 ** (0.4 * (x - 13))
    for need, target in ((8e-3, 1.35), (1e-3, 1.35), (3e-2, 1.2)):
        o = nbody.occupation(density, bias, need, target)
        assert o["density"] >= need * (1 - 1e-9)
        assert o["bias"] == pytest.approx(target, abs=0.02)
        assert 0 <= o["satellites"] < 1
