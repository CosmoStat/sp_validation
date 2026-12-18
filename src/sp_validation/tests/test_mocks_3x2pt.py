"""Known answer of the 3x2pt catalogue mocks: catalogues drawn from a known sky
and measured by the data's estimator give the windows times the sky's spectra.

A Gaussian sky with known spectra (one lens bin, one source bin, correlated)
is sampled as catalogues by :mod:`sp_validation.mocks.glass_3x2pt` (lenses by
thinning, sources painted on fixed galaxies with random-angle shapes) and
measured by :mod:`sp_validation.measure_3x2pt`, the lenses against a coverage
that is not binary and a density step between two imaging regions that
the estimator's region weights take out. The mean over seeds of each
spectrum's bands must agree with ``op @ C_ell`` within its error, which pins the
sampling, the shear sign and spin factor, the noise bias, the normalisation and
the windows together.
"""

import numpy as np
import pytest

pytest.importorskip("pymaster")
pytest.importorskip("ducc0")

from sp_validation.cloe.survey import Survey  # noqa: E402

NSIDE, LMAX = 32, 64
#: Lens density in the two imaging regions over the mean: a step the mock
#: lenses carry and the estimator's region weights take out.
REGIONS = [0.9, 1.5]


def _survey(tmp_path):
    import healpy as hp

    theta, _ = hp.pix2ang(64, np.arange(hp.nside2npix(64)))
    footprint = (theta < 1.3).astype(float)
    path = tmp_path / "footprint.fits"
    hp.write_map(path, footprint, dtype=np.float32)
    # the lens randoms cover the source footprint at RA < 180, half of it beyond
    rng = np.random.default_rng(2)
    ra = rng.uniform(0, 360, 4_000_000)
    dec = np.degrees(np.arcsin(rng.uniform(-1, 1, ra.size)))
    keep = footprint[hp.ang2pix(64, ra, dec, lonlat=True)] > 0
    keep &= (ra < 180) | (rng.uniform(size=ra.size) < 0.5)
    density = ra.size / (4 * np.pi * (180 / np.pi) ** 2)
    region = (ra[keep] > 270).astype(np.int64)
    np.savez(
        tmp_path / "randoms.npz",
        ra=ra[keep],
        dec=dec[keep],
        region=region,
        density=density,
    )
    sv = Survey(
        dict(
            nside=NSIDE,
            lmax=LMAX,
            bands=dict(ell_min=8, ell_max=60, n=4),
            sources=dict(footprint=str(path)),
            lenses=dict(
                count=4e5,
                area_deg2=41253.0,
                randoms=str(tmp_path / "randoms.npz"),
                coverage=[64, 8],
                bias=[1.0],
                fractions=[1.0],
                regions=[REGIONS],
                region_weights=True,
            ),
            mock=dict(nside=64),
        )
    )
    sv.__dict__["source_survey"] = [{}]
    return sv


def _spectra():
    """C_gg, C_gk, C_kk of a correlated pair, in healpy's row ordering."""
    ell = np.arange(LMAX + 1.0)
    gg = 2e-4 * 30 / (ell + 30)
    kk = 2e-6 * 30 / (ell + 30)
    gk = 0.5 * np.sqrt(gg * kk)
    for c in (gg, gk, kk):
        c[:2] = 0
    return gg, gk, kk


def test_catalogue_mock_recovers_its_sky(tmp_path):
    import healpy as hp

    from sp_validation import measure_3x2pt as m3
    from sp_validation.mocks import glass_3x2pt as g3

    sv = _survey(tmp_path)
    footprint = sv.lens_footprint()
    lens_mask = hp.ud_grade(footprint, sv["mock"]["nside"]).astype(float)
    rng = np.random.default_rng(0)
    ra, dec = g3.uniform_points(hp.read_map(sv["sources"]["footprint"]), 200_000, rng)
    e = 0.25 * rng.standard_normal((2, len(ra)))
    galaxies = dict(
        ra=ra,
        dec=dec,
        e1=e[0].astype(np.float32),
        e2=e[1].astype(np.float32),
        w=rng.uniform(0.5, 1.5, len(ra)).astype(np.float32),
        bin=np.zeros(len(ra), np.int8),
    )
    gg, gk, kk = _spectra()
    nmt_fields = None
    bands = []
    for seed in range(1, 41):
        np.random.seed(seed)
        alms = np.array(hp.synalm([gg, gk, kk], lmax=LMAX, new=False))
        lens, over = g3.lenses(sv, alms, footprint, seed)
        assert over.sum() == 0
        if seed == 1:
            ones = np.ones(len(lens["ra"]))
            _, step = m3.region_densities(sv, lens["ra"], lens["dec"], ones, lens_mask)
            np.testing.assert_allclose(step, REGIONS, rtol=0.05)
        src = g3.sources(sv, alms, galaxies, seed)
        nmt_fields = m3.fields(sv, src, lens, lens_mask)
        if seed == 1:
            op, norm = m3.windows(sv, nmt_fields)
        bands.append(m3.bands(sv, nmt_fields, norm))
    bands = np.array(bands)
    spin = g3.spin_factor(LMAX)
    truth = {("g0", "g0"): gg, ("g0", "l0"): spin * gk, ("l0", "l0"): spin**2 * kk}
    for p, pair in enumerate(sv.pairs):
        model = op[p] @ truth[pair]
        mean = bands[:, p].mean(0)
        err = bands[:, p].std(0, ddof=1) / np.sqrt(len(bands))
        pull = (mean - model) / err
        assert np.all(np.abs(pull) < 4), (pair, pull)
        assert np.all(model > 5 * err), (pair, model / err)


def test_shear_is_tangential_around_a_convergence_peak():
    """Painted shear points along e_phi around a peak at the pole (Q < 0)."""
    import healpy as hp

    from sp_validation.mocks.painted import evaluate_alm, shear_alm

    theta, phi = hp.pix2ang(64, np.arange(hp.nside2npix(64)))
    alm = hp.map2alm(np.exp(-(theta**2) / (2 * 0.05**2)), lmax=128)
    ring = (theta > 0.08) & (theta < 0.12)
    e = shear_alm(alm)
    g1, g2 = evaluate_alm(
        np.stack([e, 0 * e]), np.degrees(phi[ring]), 90 - np.degrees(theta[ring])
    )
    assert np.all(g1 < 0)
    assert np.abs(g2).max() < 1e-3 * np.abs(g1).max()


def test_catalogue_shear_is_in_the_data_convention():
    """Around a convergence peak at the pole, painted catalogue shears are
    tangential in the data's convention: e1 > 0 (along RA) on a ring about the
    pole, and e1 = -Q, e2 = U of the HEALPix shear everywhere."""
    import healpy as hp

    from sp_validation import measure_3x2pt as m3
    from sp_validation.mocks import glass_3x2pt as g3
    from sp_validation.mocks.painted import evaluate_alm, shear_alm

    theta, phi = hp.pix2ang(64, np.arange(hp.nside2npix(64)))
    kappa = hp.map2alm(np.exp(-(theta**2) / (2 * 0.05**2)), lmax=128)
    rng = np.random.default_rng(1)
    n = 2000
    ra = rng.uniform(0, 360, n)
    dec = 90 - np.degrees(rng.uniform(0.08, 0.12, n))
    zero = np.zeros(n, np.float32)
    galaxies = dict(
        ra=ra, dec=dec, e1=zero, e2=zero, w=zero + 1, bin=zero.astype(np.int8)
    )
    sv = type("S", (), {"n_source": 1, "fields": ["l0"]})()
    src = g3.sources(sv, kappa[None], galaxies, seed=1)
    assert np.all(src["e1"] > 0)
    e = shear_alm(kappa)
    q, u = evaluate_alm(np.stack([e, 0 * e]), ra, dec)
    np.testing.assert_allclose(
        m3.healpix_shear(src["e1"], src["e2"]), (q, u), atol=1e-6
    )
