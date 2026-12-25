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


def test_planes_give_the_shear_power():
    """Limber power of the weighted planes, as the simulation projects matter,
    against the one of n(z), for a power law P(k)."""
    z = np.arange(0.005, 3, 0.01)
    edges = nbody.SHELL * np.arange(35)
    x = np.linspace(0.5, edges[-1] - 0.5, int(edges[-1]))  # 1 Mpc/h steps
    shell = np.digitize(x, edges) - 1
    middle = nbody.shell_distance(shell + 1)
    volume = np.diff(edges**3) / 3 / nbody.SHELL
    limber = x ** (-2 - nbody.SLOPE)
    for mean in (0.3, 0.6, 1.0):
        nz = z**2 * np.exp(-0.5 * ((z - mean) / 0.15) ** 2)
        w = nbody.plane_weights(z, nz, 34)
        planes = nbody.SHELL * np.arange(1, 35)
        eff = np.where(planes >= middle[:, None], 1 - middle[:, None] / planes, 0) @ w
        got = middle * (1 + nbody.redshift(middle)) * eff * x**2 / volume[shell]
        real = np.clip(1 - x[:, None] / nbody.distance(z), 0, None) @ nz / nz.sum()
        real = x * (1 + nbody.redshift(x)) * real
        assert limber @ got**2 == pytest.approx(limber @ real**2, rel=0.01)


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


def test_halos_are_spread_in_their_pixels():
    hp = pytest.importorskip("healpy")
    pixel = np.repeat([5, 1000, 3071], 4000)
    theta, phi = nbody.spread_in_pixels(
        *hp.pix2ang(16, pixel), 16, np.random.default_rng(1)
    )
    np.testing.assert_array_equal(hp.ang2pix(16, theta, phi), pixel)
    quarter = hp.ang2pix(32, theta, phi, nest=True) % 4
    assert np.bincount(quarter).min() > 2800


def test_sources_carry_the_shear_they_were_given():
    """The null tests calibrate only a mock's shape noise, so they need its shear apart.
    Round galaxies are sheared into it."""
    from types import SimpleNamespace

    from sp_validation.mocks import nbody

    rng = np.random.default_rng(2)
    lmax, n = 32, 500
    e = 1e-3 * (rng.standard_normal(561) + 1j * rng.standard_normal(561))
    e[: lmax + 1] = e[: lmax + 1].real
    e[[0, 1, lmax + 1]] = 0  # no spin-2 modes below multipole 2
    galaxies = dict(
        ra=rng.uniform(0, 360, n),
        dec=rng.uniform(-60, 60, n),
        w=np.ones(n),
        bin=np.zeros(n, int),
        e1=np.zeros(n),
        e2=np.zeros(n),
    )
    alm = np.array([[e, 0 * e]])
    out = nbody.sources(SimpleNamespace(n_source=1), alm, galaxies, np.eye(3), 1, 1)
    assert np.std(out["g1"]) > 1e-4
    np.testing.assert_allclose(out["e1"], out["g1"], atol=1e-7)
    np.testing.assert_allclose(out["e2"], out["g2"], atol=1e-7)
