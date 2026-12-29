"""The mean-shear mocks and regressions of ``sp_validation.dashboard.mean_shear``."""

import healpy as hp
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from sp_validation.dashboard import mean_shear as ms


def test_regress_matches_refits_without_each_patch():
    rng = np.random.default_rng(1)
    n, npatch = 400, 8
    x = rng.normal(size=(2, n))
    y = rng.normal(size=(3, n)) + 0.4 * x[0]
    w = rng.uniform(0.5, 2, n)
    patch = rng.integers(0, npatch - 1, n)  # the last patch is empty

    def refit(keep):
        design = np.vstack([np.ones(n), x])[:, keep] * np.sqrt(w[keep])
        rhs = (y[:, keep] * np.sqrt(w[keep])).T
        return np.linalg.lstsq(design.T, rhs, rcond=None)[0][1:]

    slope, err = ms.regress(x, y, w, patch, npatch)
    left = np.array([refit(patch != p) for p in range(npatch - 1)])
    k = npatch - 1
    np.testing.assert_allclose(slope, refit(np.full(n, True)), rtol=1e-9)
    np.testing.assert_allclose(err, np.sqrt((k - 1) * left.var(axis=0)), rtol=1e-9)


@pytest.fixture
def small_sky(monkeypatch):
    """The module on nside-64 skies: four sky pixels per partition and map pixel."""
    for name, value in dict(NSIDE=64, NSIDE_MAP=32, BLOCK=4, PER_MAP=4).items():
        monkeypatch.setattr(ms, name, value)


def test_sky_worker_averages_the_shear_over_the_galaxies(
    tmp_path, monkeypatch, small_sky
):
    """A mock's mean shears are the galaxies' own weighted averages."""
    from sp_validation.mocks import painted
    from sp_validation.mocks.lightcone import MockConfig

    rng = np.random.default_rng(2)
    partition, n = 700, 800
    children = partition * 4**10 + rng.integers(0, 4**10, n)
    ra, dec = hp.pix2ang(32 * 2**10, children, nest=True, lonlat=True)
    w = rng.uniform(1, 5, n)
    tom = rng.integers(0, 5, n)
    mag_i = rng.uniform(20, 23, n)
    mag_i[:50] = 99.0  # no r - i
    t_psf = rng.uniform(0.1, 0.2, n)
    x = {
        "e1_psf": rng.normal(size=n),
        "e2_psf": rng.normal(size=n),
        "r_minus_i": np.where(mag_i < 30, 22 - mag_i, np.nan),
        "snr": rng.uniform(10, 100, n),
        "T_psf": t_psf.copy(),
        "size_ratio": rng.uniform(1, 4, n),
    }
    e = rng.normal(scale=0.3, size=(2, n))
    # Two galaxies share each tile object, as in a catalogue detected per image.
    number, slot = np.divmod(np.arange(n), 2)
    key = {"TILE_ID": np.full(n, 200.25), "NUMBER": number, "NGMIX_SLOT": slot}
    lost = {name: column.copy() for name, column in key.items()}
    lost["TILE_ID"][-2:], lost["NUMBER"][-2:] = np.nan, -1  # no tile identity
    x["r_minus_i"][-2:] = x["T_psf"][-2:] = np.nan
    cal = {"RA": ra, "Dec": dec, "e1": e[0], "e2": e[1], "w_score": w}
    cal |= {"TOM_BIN_ID": tom, "SNR": x["snr"], "SIZE_RATIO": x["size_ratio"]}
    cal |= {"e1_PSF": x["e1_psf"], "e2_PSF": x["e2_psf"]}
    comp = {"NGMIX_T_PSF_ORIG_NOSHEAR": t_psf, "MAG_GAAP_i": mag_i}
    comp["MAG_GAAP_r"] = np.full(n, 22.0)
    shuffle = rng.permutation(n)
    paths = []
    for name, columns, order in (
        ("cal", lost | cal, slice(None)),
        ("comp", key | comp, shuffle),
    ):
        (tmp_path / name).mkdir()
        paths.append(tmp_path / name / f"Npix={partition}.parquet")
        pq.write_table(pa.table({k: v[order] for k, v in columns.items()}), paths[-1])
    edges = [np.nanquantile(x[q], np.linspace(0, 1, 21)[1:-1]) for q in ms.QUANTITIES]

    part, per_pixel, binned, noise = ms._weights_worker((*paths, edges, "w_score"))
    assert part == partition
    np.save(tmp_path / "binned.npy", binned.reshape(5, -1, ms.BLOCK))
    response = rng.uniform(0.7, 0.9, (5, 2))
    config = MockConfig(nside=ms.NSIDE, harmonic_lmax=96)
    kappa = rng.normal(size=(5, hp.nside2npix(ms.NSIDE)))
    kappa_alm = np.array([hp.map2alm(k, lmax=96, pol=False, iter=3) for k in kappa])
    monkeypatch.setattr(painted, "draw_convergence_alms", lambda *a, **k: kappa_alm)
    pixels = partition * ms.BLOCK + np.arange(ms.BLOCK)
    monkeypatch.setattr(
        ms,
        "_SKY",
        dict(
            spectra={},
            config=config,
            ring=hp.nest2ring(ms.NSIDE, pixels),
            per_pixel=per_pixel,
            binned=np.load(tmp_path / "binned.npy"),
            response=response,
        ),
    )
    pixel_shear, property_shear, _ = ms._sky_worker(3)

    pix = hp.ang2pix(ms.NSIDE, ra, dec, lonlat=True)
    gamma = np.empty((5, 2, n))
    for s in range(5):
        elm = painted.shear_alm(kappa_alm[s])
        g1, g2 = hp.alm2map_spin([elm, 0 * elm], ms.NSIDE, 2, 96)
        gamma[s] = g1[pix], -g2[pix]
    own = gamma[tom, :, np.arange(n)].T
    tail = np.where(tom == 0, gamma[4], own)
    for s, (shear, use) in enumerate(
        [(own, tom == b) for b in range(5)] + [(tail, tom == 0)]
    ):
        expected = np.average(shear[:, use], axis=1, weights=w[use])
        np.testing.assert_allclose(pixel_shear[s, :, 0], expected, rtol=1e-4)
    for q, name in enumerate(ms.QUANTITIES):
        b = np.searchsorted(edges[q], x[name], side="right")
        for cell in (0, 7, 19):
            use = (b == cell) & np.isfinite(x[name])
            for v, shear in enumerate((own, tail)):
                expected = (w * shear * response[tom].T)[:, use].sum(axis=1)
                np.testing.assert_allclose(
                    property_shear[v, q, cell], expected, rtol=1e-4
                )
            np.testing.assert_allclose(
                noise[q, cell], np.sum((w**2 * (e**2).sum(axis=0))[use])
            )
