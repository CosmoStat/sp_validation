"""Two-pass measurement contracts, including tolerance and cache settings."""

import json

import numpy as np
import pytest
import treecorr

from sp_validation.correlation import (
    SingleExposureShapes,
    measure_with_patches,
    measurement_matches,
    process_gg,
    write_measurement_metadata,
)


def test_unpatched_measurement_is_one_pass():
    cat = treecorr.Catalog(x=[0, 1, 2], y=[0, 0, 1], g1=[0.1] * 3, g2=[0.2] * 3)
    config = {"bin_slop": 0.04}
    calls = []

    def measure(catalogs, measurement_config):
        calls.append((catalogs, measurement_config))
        return object()

    means, covariance = measure_with_patches(measure, {"a": cat}, config)
    assert len(calls) == 1
    assert means is covariance
    assert calls[0][1] == config


def test_covariance_draws_reuse_means_and_preserve_catalog_aliases():
    cat = treecorr.Catalog(
        x=[0, 1, 2, 3],
        y=[0, 0, 1, 1],
        g1=[0.1] * 4,
        g2=[0.2] * 4,
        npatch=2,
        rng=np.random.default_rng(1),
    )
    config = {"bin_slop": 0.05}
    calls = []

    def measure(catalogs, measurement_config):
        assert catalogs["a"] is catalogs["b"]
        calls.append((catalogs["a"].npatch, dict(measurement_config)))
        return object()

    catalogs = {"a": cat, "b": cat}
    means, _ = measure_with_patches(measure, catalogs, config)
    reused, _ = measure_with_patches(measure, catalogs, config, means=means)
    assert [npatch for npatch, _ in calls] == [2, 1, 2]
    assert "bin_slop" not in calls[0][1]
    assert calls[1][1]["bin_slop"] == config["bin_slop"]
    assert "bin_slop" not in calls[2][1]
    assert reused is means


def test_patched_gg_uses_default_slop_and_means_use_policy(monkeypatch):
    rng = np.random.default_rng(2)
    cat = treecorr.Catalog(
        x=rng.random(100),
        y=rng.random(100),
        g1=rng.normal(size=100),
        g2=rng.normal(size=100),
        npatch=2,
        rng=np.random.default_rng(1),
    )
    config = dict(
        min_sep=0.01,
        max_sep=1,
        nbins=8,
        min_top=3,
        num_threads=1,
        bin_slop=0.04,
        var_method="jackknife",
    )
    original = treecorr.GGCorrelation
    default_config = {key: value for key, value in config.items() if key != "bin_slop"}
    default_slop = original(default_config).bin_slop
    observed = []

    def recording_correlation(measurement_config):
        gg = original(measurement_config)
        observed.append((dict(measurement_config), gg.bin_slop))
        return gg

    monkeypatch.setattr(treecorr, "GGCorrelation", recording_correlation)
    process_gg(config, cat)

    assert len(observed) == 2
    assert observed[0][1] == default_slop
    assert observed[1][1] == config["bin_slop"]
    assert observed[0][1] != observed[1][1]


def test_measurement_metadata_records_both_tolerance_settings(tmp_path):
    path = tmp_path / "measurement.txt"
    path.write_text("cached columns\n")
    config = dict(
        min_sep=0.01,
        max_sep=1,
        nbins=8,
        min_top=6,
        num_threads=8,
        bin_slop=0.04,
    )

    write_measurement_metadata(path, config)
    metadata_path = tmp_path / "measurement.txt.json"
    metadata = json.loads(metadata_path.read_text())
    assert metadata["configs"]["means"]["bin_slop"] == config["bin_slop"]
    assert "bin_slop" not in metadata["configs"]["patched"]
    assert measurement_matches(path, {**config, "num_threads": 12})

    metadata_path.write_text(json.dumps({"means": "unpatched", "config": config}))
    assert not measurement_matches(path, config)


def test_unpatched_gg_matches_direct_measurement():
    rng = np.random.default_rng(1)
    cat = treecorr.Catalog(
        x=rng.random(500),
        y=rng.random(500),
        g1=rng.normal(size=500),
        g2=rng.normal(size=500),
    )
    config = dict(
        min_sep=0.01,
        max_sep=1,
        nbins=8,
        min_top=6,
        num_threads=1,
        bin_slop=0.1,
        var_method="shot",
    )
    direct = treecorr.GGCorrelation(config)
    direct.process(cat)
    measured = process_gg(config, cat)
    for name in ("xip", "xim", "meanr", "meanlogr", "weight", "npairs", "cov"):
        np.testing.assert_array_equal(getattr(measured, name), getattr(direct, name))


def _shapes(rng, ngal=400, nexp=6, size=1.0):
    """Galaxies in a ``size`` degree box on 2-4 of ``nexp`` exposures each."""
    ra, dec = 150 + rng.random(ngal) * size, 30 + rng.random(ngal) * size
    rows = [
        (i, a) for i in range(ngal) for a in rng.choice(nexp, rng.integers(2, 5), False)
    ]
    galaxy, exposure = np.array(rows).T
    return ra, dec, galaxy, exposure


EXACT = dict(
    min_sep=2, max_sep=40, nbins=5, sep_units="arcmin", bin_slop=0, angle_slop=0
)


@pytest.mark.parametrize("cross", [False, True])
@pytest.mark.parametrize("npatch", [1, 4])
def test_different_exposure_pairs_match_direct_sum(cross, npatch):
    """ξ±, its weights and its jackknife equal a sum over every pair of shapes."""
    rng = np.random.default_rng(3)
    ra, dec, galaxy, exposure = _shapes(rng)
    w, g1, g2 = rng.random(len(galaxy)), *rng.normal(size=(2, len(galaxy)))
    label = np.arange(len(ra)) % 2 if cross else np.zeros(len(ra), int)
    centres = treecorr.Catalog(
        ra=ra, dec=dec, ra_units="deg", dec_units="deg", npatch=npatch, rng=rng
    ).patch_centers
    regions = {} if npatch == 1 else dict(patch_centers=centres)

    def sample(k):
        m = label[galaxy] == k
        return SingleExposureShapes(
            ra, dec, galaxy[m], exposure[m], w[m], g1[m], g2[m], **regions
        )

    var = "shot" if npatch == 1 else "jackknife"
    config = dict(EXACT, var_method=var)
    gg = process_gg(config, *([sample(0), sample(1)] if cross else [sample(0)]))

    one = treecorr.Catalog(ra=ra, dec=dec, ra_units="deg", dec_units="deg", **regions)
    patch = np.zeros(len(ra), int) if npatch == 1 else one.patch

    def direct(use):
        """Sum over pairs of different exposures, cross-correlated one by one."""
        total = treecorr.GGCorrelation(EXACT)

        def part(a, k):
            m = use & (exposure == a) & (label[galaxy] == k)
            return treecorr.Catalog(
                ra=ra[galaxy[m]],
                dec=dec[galaxy[m]],
                ra_units="deg",
                dec_units="deg",
                w=w[m],
                g1=g1[m],
                g2=g2[m],
            )

        for a in range(6):
            for b in range(6) if cross else range(a):
                if a != b:
                    total.process_cross(part(a, 0), part(b, 1 if cross else 0))
        total.finalize(1.0, 1.0)
        return total

    truth = direct(np.ones(len(galaxy), bool))
    for name in ("xip", "xim", "weight", "meanr"):
        np.testing.assert_allclose(
            getattr(gg, name), getattr(truth, name), rtol=1e-6, atol=1e-8
        )
    if npatch > 1:
        draws = [direct(patch[galaxy] != k) for k in range(npatch)]
        draws = np.array([np.r_[g.xip, g.xim] for g in draws])
        d = draws - draws.mean(0)
        cov = (npatch - 1) / npatch * d.T @ d
        np.testing.assert_allclose(gg.cov, cov, rtol=1e-5, atol=1e-10)


def test_different_exposures_drop_an_exposure_error_and_keep_the_sky():
    """A shear new on each exposure leaves ξ₊; a shear of the sky does not."""
    rng = np.random.default_rng(4)
    ra, dec, galaxy, exposure = _shapes(rng, ngal=3000)
    error, sky = rng.normal(0, 0.05, (2, 6)), 0.03
    g1, g2 = sky + error[0][exposure], error[1][exposure]
    w = np.ones(len(galaxy))
    shapes = SingleExposureShapes(ra, dec, galaxy, exposure, w, g1, g2)
    config = dict(EXACT, bin_slop=0.1)
    different = process_gg(config, shapes)
    everything = process_gg(config, shapes.coadd)
    e = error[0] + sky + 1j * error[1]
    truth = (abs(e.sum()) ** 2 - (abs(e) ** 2).sum()) / 30
    np.testing.assert_allclose(different.xip, truth, atol=2e-4)
    same = everything.xip - different.xip
    assert np.all(same * np.sign((abs(e) ** 2).mean() - truth) > 0)


def test_cross_bins_match_exposures_by_name():
    """Two samples seen on partly different exposures: a pair is left out when
    its shapes share the exposure, whatever else each sample holds."""
    rng = np.random.default_rng(6)
    n = 300
    ra, dec = 150 + rng.random((2, n)) * 0.5, 30 + rng.random((2, n)) * 0.5
    one = np.arange(n)
    ones, g = np.ones(n), np.full(n, 0.1)
    first = SingleExposureShapes(ra[0], dec[0], one, np.where(one % 2, 11, 12), ones, g, g)
    for exposure, shared in ((12, 12), (13, None)):
        second = SingleExposureShapes(
            ra[1], dec[1], one, np.full(n, exposure), ones, g, g
        )
        config = dict(EXACT, var_method="shot")
        kept = process_gg(config, first, second).weight
        every = process_gg(config, first.coadd, second.coadd).weight
        use = np.where(one % 2, 11, 12) != shared
        left = treecorr.Catalog(
            ra=ra[0][use], dec=dec[0][use], ra_units="deg", dec_units="deg", g1=g[use], g2=g[use]
        )
        truth = process_gg(config, left, second.coadd).weight
        np.testing.assert_allclose(kept, truth, atol=1e-8)
        assert (kept < every).any() == (shared is not None)


def test_one_shape_per_galaxy_and_exposure():
    with pytest.raises(ValueError, match="two shapes on one exposure"):
        SingleExposureShapes([1.0], [2.0], [0, 0], [7, 7], [1, 1], [0, 0], [0, 0])


def test_scorecard_calibration_shares_the_galaxy_weight():
    """Each galaxy's shapes are calibrated by its cell's mean response and
    their weights sum to its own; one-shape galaxies drop out."""
    import pandas as pd

    from sp_validation.scorecard.single_epoch import calibrated

    rng = np.random.default_rng(5)
    n, response = 2000, 0.7
    gal = pd.DataFrame(
        dict(
            OBJECT_ID=np.arange(n) + 10**12,
            SNR=rng.uniform(10, 100, n),
            SIZE_RATIO=rng.uniform(0.5, 2, n),
            w=rng.uniform(1, 2, n),
        )
    )
    row = np.r_[np.repeat(np.arange(n - 1), 3), n - 1]
    shear = rng.normal(0, 0.1, (2, n))
    ep = pd.DataFrame(
        dict(
            OBJECT_ID=gal["OBJECT_ID"].to_numpy()[row],
            EXPOSURE=np.r_[np.tile([1, 2, 3], n - 1), 1],
            CCD=1,
            G1=response * shear[0][row],
            G2=response * shear[1][row],
            R=response,
            VAR=rng.uniform(0.01, 0.02, len(row)),
        )
    )
    out = calibrated(gal, ep)
    assert set(out["galaxy"]) == set(range(n - 1))
    total = np.bincount(out["galaxy"], out["w"])
    np.testing.assert_allclose(total, gal["w"][: n - 1])
    for name, g in zip(("g1", "g2"), shear):
        truth = g[out["galaxy"]] - np.average(g[out["galaxy"]], weights=out["w"])
        np.testing.assert_allclose(out[name], truth, atol=1e-12)
