"""Known answers of the scorecard's leakage estimators and its blind check."""

import numpy as np
import pandas as pd
import pytest

from sp_validation.galaxy import classification_galaxy_overlap_ra_dec
from sp_validation.scorecard import catalogues, hscz, measure


def test_one_point_alpha_recovers_injected_slope():
    rng = np.random.default_rng(1)
    n = 20000
    p = rng.normal(0, 0.02, (2, n))
    e = rng.normal(0, 0.3, (2, n)) + 0.05 * p
    tile = rng.integers(0, 30, n)
    w = rng.uniform(0.5, 1.5, n)
    exact = measure.one_point_alpha(0.05 * p, p, w, tile)
    assert exact["alpha"] == pytest.approx(0.05)
    assert exact["sigma_alpha"] == pytest.approx(0, abs=1e-12)
    noisy = measure.one_point_alpha(e, p, w, tile)
    assert abs(noisy["alpha"] - 0.05) < 4 * noisy["sigma_alpha"]


def test_corrected_alpha_removes_star_side_terms():
    sl = dict(s_de_p=-0.006, sigma_s_de_p=0.0, s_q_p=-0.006, sigma_s_q_p=0.0)
    a, s = measure.corrected_alpha(0.02 - 0.006 - 0.006, 0.001, sl, 1.0, 1.0)
    assert a == pytest.approx(0.02)
    assert s == pytest.approx(0.001)


def test_assert_blind_exempts_star_statistics_only():
    measure.assert_blind(
        {
            "old": {
                "stars": {"rho": {"rho0": {"xip": [1]}}},
                "leakage": {"all": {"tau": {"tau0": {"xip": [1]}}}},
            }
        }
    )
    for bad in (
        {"old": {"bmodes": {"all": {"xi": {"xip": [1]}}}}},
        {"new": {"bmodes": {"all": {"cosebis": {"1_250": {"En": [1]}}}}}},
    ):
        with pytest.raises(AssertionError):
            measure.assert_blind(bad)


def test_sample_reads_bin_calibrated_shear():
    gal = pd.DataFrame(
        {
            c: np.arange(4.0)
            for c in ("RA", "Dec", "w", "e1_PSF", "e2_PSF", "SIZE_RATIO", "SNR")
        }
    )
    gal["e1"], gal["e2"] = 1.0, 2.0
    gal["g1"], gal["g2"] = 3.0, 4.0
    gal["TOM_BIN_ID"] = [0, 1, 1, 2]
    gal["TILE_KEY"] = 7
    assert measure.sample(gal, "all")["e1"].tolist() == [1.0] * 4
    b1 = measure.sample(gal, "bin1")
    assert b1["e1"].tolist() == [3.0, 3.0] and b1["RA"].tolist() == [1.0, 2.0]


def test_hscz_fit_separates_r_and_z_leakage():
    rng = np.random.default_rng(2)
    n = 40000
    pr, pz = rng.normal(0, 0.02, (2, 2, n))
    dg = 0.03 * pr - (-0.01) * pz + np.array([[0.001], [-0.002]])
    tile = rng.integers(0, 30, n)
    w = rng.uniform(0.5, 1.5, n)
    ar, sr, az, sz = hscz._fit(dg, pr, pz, w, tile)
    assert (ar, az) == pytest.approx((0.03, -0.01))
    assert (sr, sz) == pytest.approx((0, 0), abs=1e-10)
    ar, sr, az, sz = hscz._fit(dg + rng.normal(0, 0.2, (2, n)), pr, pz, w, tile)
    assert abs(ar - 0.03) < 4 * sr and abs(az + 0.01) < 4 * sz


def test_raw_shear_undoes_additive_correction():
    from sp_validation.scorecard import score

    rng = np.random.default_rng(3)
    raw = rng.normal(0, 0.3, (2, 1000)) + np.array([[0.002], [-0.001]])
    R = np.array([[0.8, 0.01], [0.0, 0.78]])
    Rb = np.array([[0.7, 0.0], [0.02, 0.72]])
    c = np.array([0.002, -0.001])
    e = np.linalg.solve(R, raw - c[:, None])
    gal = pd.DataFrame(dict(e1=e[0], e2=e[1]))
    rec = dict(
        R=R.tolist(), c_e=c.tolist(), bins=dict(records={"2": dict(R=Rb.tolist())})
    )
    assert score.raw_shear(gal, rec, "all") == pytest.approx(np.linalg.solve(R, raw))
    assert score.raw_shear(gal, rec, "bin2") == pytest.approx(np.linalg.solve(Rb, raw))


def test_cl_bands_flat_spectrum():
    """A flat bandpower vector returns its value in every band, with the
    inverse-variance error of the bins inside."""
    lo = np.array(measure.CL_EDGES[:-1], float)
    out = measure.bands(lo, np.full(len(lo), 2e-11), np.full(len(lo), 1e-11))
    assert out["1000_2048"]["value"] == pytest.approx(2e-11)
    assert out["1000_2048"]["sigma"] == pytest.approx(
        1e-11 / 2
    )  # 1000, 1250, 1500, 1750
    assert out["2700_4096"]["sigma"] == pytest.approx(1e-11 / np.sqrt(3))


def test_intra_ccd_paired_difference():
    """``delta_A`` is A of the field minus A of the reference on the same
    rows, and a quadratic intra-CCD pattern removed from the reference
    shows as positive power."""
    from sp_validation.scorecard import single_epoch

    rng = np.random.default_rng(3)
    n = 40_000
    exp = rng.integers(0, 40, n)
    ccd = rng.integers(0, 10, n)
    x, y = rng.uniform(0, 2048, n), rng.uniform(0, 4612, n)
    w = np.ones(n)
    noise = rng.normal(0, 0.05, (2, n))
    amp = rng.normal(0, 0.02, (2, 400))[:, exp * 10 + ccd]
    xs = (x - 1024) / 590
    field = noise + amp * (xs**2 - 1)
    a = single_epoch.amplitude(
        exp, ccd, x, y, w, *field, "poly", [2, 3, 4], nrot=5, ref=tuple(noise)
    )
    b = single_epoch.amplitude(exp, ccd, x, y, w, *noise, "poly", [2, 3, 4], nrot=5)
    assert a["delta_A"] == pytest.approx(a["A"] - b["A"])
    assert a["delta_A"] > 5 * a["se_delta"]


def test_paired_removal_error_includes_overlap_with_shape_noise():
    """new = old less a coherent B field: the removal's scatter over shape
    noise is ``sigma``, several times the joint rotations' error."""
    import healpy as hp

    rng = np.random.default_rng(1)
    n, nside, lmax = 20000, 512, 1000
    ra, dec, w = rng.uniform(150, 160, n), rng.uniform(30, 38, n), np.ones(n)
    cl = np.zeros((4, lmax + 1))
    cl[2, 2:] = 1e-9
    np.random.seed(2)
    _, q, u = hp.synfast(cl, nside, new=True, pol=True, lmax=lmax)
    pix = hp.ang2pix(nside, ra, dec, lonlat=True)
    f = np.array([q[pix], -u[pix]])
    runs = []
    for _ in range(40):
        noise = rng.normal(0, 0.2, (2, n))
        runs.append(
            measure.paired_pseudo_cl(
                ra, dec, w, noise + f, noise, lmax, 2 if runs else 40
            )
        )
    d = runs[0]["delta"]
    scatter = np.std([r["delta"]["cl"] for r in runs], axis=0, ddof=1)
    assert 0.8 < np.mean(d["sigma"] / scatter) < 1.25
    assert np.mean(np.array(d["sigma_noise_only"]) / scatter) < 0.6


def test_single_exposure_weights_ignore_a_fits_own_variance():
    """Variances that follow the fitted shapes must not select them: the weighted
    shear of one exposure stays zero, and a deeper exposure still weighs more."""
    from sp_validation.scorecard.single_epoch import calibrated

    rng = np.random.default_rng(3)
    n, nexp = 20_000, 3
    gal = pd.DataFrame(
        dict(
            OBJECT_ID=np.arange(n),
            SNR=rng.uniform(10, 50, n),
            SIZE_RATIO=rng.uniform(0.5, 2, n),
            w=1.0,
        )
    )
    g1 = rng.normal(0, 0.3, (n, nexp))
    depth = np.array([2.0, 1.0, 1.0])
    ep = pd.DataFrame(
        dict(
            OBJECT_ID=np.repeat(np.arange(n), nexp),
            EXPOSURE=np.tile(np.arange(nexp), n),
            CCD=1,
            G1=g1.ravel(),
            G2=rng.normal(0, 0.3, n * nexp),
            R=1.0,
            VAR=(np.exp(g1 * [1, 1, -1]) / depth).ravel(),
        )
    )
    c = calibrated(gal, ep)
    np.testing.assert_allclose(np.bincount(c["galaxy"], c["w"]), 1)
    W = np.bincount(c["exposure"], c["w"])
    assert W[0] == pytest.approx(2 * W[1], rel=0.1)
    mean = np.bincount(c["exposure"], c["w"] * c["g1"]) / W
    assert np.all(np.abs(mean) < 4 * 0.3 / np.sqrt(n))


def test_bin_pair_bb_finds_a_b_mode_in_the_pairs_that_carry_it():
    """A pure-B field on bins 1 and 2 shows in their three pairs and no other."""
    hp = pytest.importorskip("healpy")
    pytest.importorskip("pymaster")
    rng = np.random.default_rng(3)
    n = 200_000
    ra, dec = rng.uniform(150, 157, n), rng.uniform(30, 36, n)
    tom = rng.integers(1, 5, n)
    nside, power = 1024, 2e-9
    ell = np.arange(2049)
    cl = np.where(ell >= 2, power, 0.0)
    b = hp.synalm(cl, lmax=2048)
    q, u = hp.alm2map_spin([0 * b, b], nside, 2, 2048)
    pix = hp.ang2pix(nside, ra, dec, lonlat=True)
    g = rng.normal(0, 0.02, (2, n))
    g += np.where(tom <= 2, [q[pix], -u[pix]], 0.0)
    r = measure.bin_pair_bb(ra, dec, np.ones(n), tom, {"x": g}, nrot=8)["x"]
    bb, sigma = np.array(r["bb"]["value"]), np.array(r["bb"]["sigma"])
    low = np.array([p[1] <= 2 for p in measure.BIN_PAIRS])
    assert np.all(
        np.abs(bb[low] / power - 0.85) < 0.2
    )  # nside 1024 pixels smooth the field
    assert np.all(np.abs(bb[~low]) < 5 * sigma[~low] + 0.05 * power)
    assert np.all(np.abs(r["eb"]["value"]) < 0.1 * power)


def test_bins_on_a_few_tiles_are_not_measured():
    tiles = np.repeat(np.arange(20), 3)
    tom = np.tile(np.array([0, 1, 2], np.int16), 20)
    tom[(tom == 2) & (tiles > 0)] = 0
    out = catalogues.measurable_bins(tom, tiles)
    assert set(out) == {0, 1}
    np.testing.assert_array_equal(out == 1, tom == 1)


@pytest.mark.parametrize("y", [227, 228, 248, 255, 337])
def test_a_tile_at_right_ascension_0_owns_both_sides_of_it(y):
    """tile_key gives each position the tile whose overlap cut keeps it."""
    row = 720 * np.cos(np.radians(y / 2 - 90))
    last = int(np.ceil(row)) - 1
    tiles = [f"{x:03d}.{y:03d}" for x in (last - 1, last, 0, 1)]
    ra = np.linspace(-0.95, 0.45, 57) * 360 / row % 360
    dec = np.full(len(ra), y / 2 - 90)
    key = catalogues.tile_key(ra, dec)
    for tile in tiles[1:3]:
        rows = dict(TILE_ID=np.full(len(ra), float(tile)), RA=ra, DEC=dec)
        owned = classification_galaxy_overlap_ra_dec(rows, "RA", "DEC", tiles=tiles)
        assert owned.any()
        np.testing.assert_array_equal(key == round(float(tile) * 1000), owned)
