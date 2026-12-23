"""The covariance describes the lenses, sources and random points as the estimator
uses them.

:mod:`sp_validation.measure_3x2pt` weighs, pairs and subtracts the objects of the
catalogues; the covariance takes their noise and their clustering from the same
catalogues and from the recipe. One small survey, with two bins of lenses and two of
sources, holds the covariance of the workflow's steps against the estimator, bin by bin
and between bins.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import healpy as hp
import numpy as np
import pytest
import yaml

from sp_validation import measure_3x2pt as m3
from sp_validation import pipeline_3x2pt
from sp_validation.cloe.survey import SR_TO_DEG2, Survey


@pytest.fixture(scope="module")
def whole_sky(tmp_path_factory):
    """Catalogues over the whole sky, the estimator's fields and windows, and what the
    workflow's steps make of them for the covariance, without signal. ``step`` runs
    one of those steps again.

    The lenses of the first bin have unequal weights. The two bins of sources lie in the
    same clumps, a degree wide, which the covariance's maps are too coarse to show."""
    path = tmp_path_factory.mktemp("whole_sky")
    rng = np.random.default_rng(1)

    def directions(n):
        x = rng.standard_normal((n, 3))
        return x / np.linalg.norm(x, axis=1)[:, None]

    def catalogue(x, **columns):
        ra, dec = hp.vec2ang(x, lonlat=True)
        return dict(ra=ra, dec=dec, bin=np.arange(len(x)) % 2, **columns)

    n = 8_000
    lenses = catalogue(directions(n))
    lenses["w"] = np.where(lenses["bin"] == 0, rng.choice([1.0, 5.0], n), 2.0)
    weights = [lenses["w"][lenses["bin"] == i] for i in range(2)]
    n = 40_000
    clumps = np.repeat(directions(n // 20), 20, axis=0)
    angle = rng.uniform(0, 2 * np.pi, n)
    sources = catalogue(
        clumps + 0.02 * rng.standard_normal((n, 3)),
        e1=0.3 * np.cos(angle),
        e2=0.3 * np.sin(angle),
        w=rng.uniform(0.5, 1.5, n),
        blind="none",
    )
    lens_mask = np.ones(12 * 64**2)

    np.savez(path / "sources.npz", **sources)
    np.savez(path / "spectra.npz", cl=np.zeros((10, 65)))
    hp.write_map(path / "mask.fits", lens_mask)
    sample = dict(n_eff=1.0, sigma_e_per_component=0.2)
    record = dict(samples=dict(bin1=sample, bin2=sample))
    (path / "survey.json").write_text(json.dumps(record))
    footprint = str(path / "mask.fits")
    recipe = dict(
        nside=4,
        lmax=64,
        bands=dict(ell_min=8, ell_max=60, n=4),
        theta=dict(min_arcmin=120, max_arcmin=600, nbins=4),
        sources=dict(footprint=footprint, survey=str(path / "survey.json")),
        lenses=dict(
            footprint=footprint,
            count=len(lenses["w"]),
            fractions=[1, 1],
            area_deg2=4 * np.pi * SR_TO_DEG2,
            bias=[1.0, 1.0],
        ),
        covariance=dict(
            lens_noise=[float(len(w) * w @ w / w.sum() ** 2) for w in weights]
        ),
    )
    (path / "recipe.yaml").write_text(yaml.safe_dump(recipe))

    def step(name, *options, **files):
        files = [f"--{k.replace('_', '-')}={path / v}" for k, v in files.items()]
        files += [f"--out={path / name}.npz"]
        pipeline_3x2pt.main([name, str(path / "recipe.yaml"), *options, *files])
        return m3.load(path / f"{name}.npz")

    step("masks", sources="sources.npz", lens_mask="mask.fits")
    made = dict(masks="masks.npz", spectra="spectra.npz")
    survey = Survey.load(path / "recipe.yaml")
    fields = m3.fields(survey, sources, lenses, lens_mask)
    windows, norm, _ = m3.windows(survey, fields)
    return SimpleNamespace(
        survey=survey,
        sources=sources,
        fields=fields,
        windows=windows,
        norm=dict(zip(survey.pairs, norm)),
        harmonic=step("covariance", "--bandpowers=coupled", **made),
        real=step("covariance-real", **made),
        path=path,
        step=step,
    )


def test_each_lens_bin_has_the_noise_of_its_own_weights(whole_sky):
    """Unequal weights add noise to the lenses' spectrum. The covariance takes
    N sum w^2 / (sum w)^2 of each bin from the recipe, which makes its shot noise the
    one NaMaster removes from that bin. Without signal the variance of the bin's
    clustering is the square of it, in both spaces."""
    sv, harmonic, real = whole_sky.survey, whole_sky.harmonic, whole_sky.real
    removed = [x.Nf / whole_sky.norm[f, f] for f, x in whole_sky.fields.items()]
    np.testing.assert_allclose(harmonic["noise"], removed, rtol=1e-3)
    ratio = (removed[0] / removed[1]) ** 2
    real_pairs = [b[2:] for b in sv.real_blocks]
    for matrix, pairs in ((harmonic, sv.pairs), (real, real_pairs)):
        variance = np.diag(matrix["gauss"]).reshape(len(pairs), -1)
        weighted, even = (variance[pairs.index((f, f))] for f in ("g0", "g1"))
        np.testing.assert_allclose(weighted / even, ratio, rtol=1e-3)


def test_lens_weights_add_noise_to_the_data_and_none_to_the_drawn_skies():
    """LSx's weights scatter, by what the model of the real sky that the UNIONS run
    names states for each bin; the lenses of the drawn skies do not."""
    repo = Path(__file__).parents[3]
    path = repo / "papers/tomographic/3x2pt/config/runs/unions.yaml"
    run = yaml.safe_load(path.read_text())["threextwopt"]["runs"]["unions"]
    drawn = Survey(yaml.safe_load((repo / run["survey"]).read_text()))
    data = drawn.model(run["model"])
    for i in range(drawn.n_lens):
        assert data.variance(f"g{i}") > drawn.variance(f"g{i}")


def test_windows_hold_the_clustering_of_the_sources(whole_sky):
    """The mask of a source bin is its galaxies, whose clustering is a fifth of its
    power in UNIONS. The covariance's bandpower windows hold it as the estimator's do,
    in a bin and across two."""
    windows = whole_sky.windows
    np.testing.assert_allclose(
        whole_sky.harmonic["op"], windows, atol=1e-3 * windows.max()
    )


def test_bandpowers_of_clustered_sources_scatter_by_their_covariance(whole_sky):
    """Turning each galaxy at random draws the shape noise of the same sources again.
    The estimator's shear bandpowers then scatter by the harmonic covariance, which is
    over the estimator's normalization, in a bin and across two."""
    sv, sources = whole_sky.survey, whole_sky.sources
    rng = np.random.default_rng(3)
    fields, drawn = dict(whole_sky.fields), []
    for _ in range(200):
        turn = np.exp(1j * rng.uniform(0, 2 * np.pi, len(sources["w"])))
        shape = (sources["e1"] + 1j * sources["e2"]) * turn
        turned = dict(sources, e1=shape.real, e2=shape.imag)
        for i in range(2):
            fields[f"l{i}"] = m3.source_field(sv, turned, i, lmax_mask=3 * 64 - 1)
        drawn.append(m3.bands(sv, fields, whole_sky.norm.values(), {}))
    variance = np.diag(whole_sky.harmonic["gauss"]).reshape(len(sv.pairs), -1)
    ratio = dict(zip(sv.pairs, np.mean(np.var(drawn, axis=0) / variance, axis=1)))
    for pair in (("l0", "l0"), ("l0", "l1"), ("l1", "l1")):
        assert ratio[pair] == pytest.approx(1, abs=0.2)


def test_clustered_sources_have_the_shape_noise_of_their_pairs(whole_sky):
    """Clustered sources have more pairs at small separations, and less shape noise
    there. The covariance counts those pairs as TreeCorr does, in a bin and across
    two."""
    sv = whole_sky.survey
    shear = [r for r, b in enumerate(sv.real_blocks) if b[1] in ("xip", "xim")]
    measured = m3.measure_real(sv, whole_sky.sources, None, blocks=shear)["var_noise"]
    covariance = np.diag(whole_sky.real["gauss"]).reshape(measured.shape)
    np.testing.assert_allclose(covariance[shear], measured[shear], rtol=0.02)


@pytest.mark.parametrize("own", [False, True])
def test_random_points_add_noise_to_the_lens_bins_they_are_subtracted_from(
    whole_sky, own
):
    """The matrix holds the noise of the random points the estimator subtracts from a
    lens bin, those inside the lens mask, as it holds the lenses' own. Two bins have it
    in common where one set is subtracted from both."""
    sv, path = whole_sky.survey, whole_sky.path
    rng = np.random.default_rng(2)
    n = 400
    randoms = dict(ra=rng.uniform(0, 360, n), dec=rng.uniform(-80, 80, n))
    randoms["w"] = rng.uniform(0.5, 1.5, n)
    if own:
        randoms["bin"] = (np.arange(n) % 4 == 0).astype(int)
    north = (hp.pix2vec(16, np.arange(12 * 16**2))[2] > 0).astype(float)
    points, _ = m3.prepare_real_randoms(sv, randoms, lens_mask=north, count=False)
    np.savez(path / "randoms.npz", **randoms)
    np.savez(path / "signal.npz", cl=np.full((10, 65), 1e-3))
    hp.write_map(path / "north.fits", north, overwrite=True)

    # gamma_t of the two lens bins around the first bin of sources
    rows = [r for r, b in enumerate(sv.real_blocks) if b[1] == "gammat"][:: sv.n_source]

    def lensing(**files):
        files.update(masks="masks.npz", spectra="signal.npz")
        gauss = whole_sky.step("covariance-real", **files)["gauss"]
        shape = (len(sv.real_blocks), len(sv.theta_nom)) * 2
        return gauss.reshape(shape)[rows][:, :, rows]

    alone = lensing()
    added = lensing(randoms="randoms.npz", lens_mask="north.fits") - alone
    # the two bins differ in the noise of their lenses alone: what a unit of noise adds
    noise = whole_sky.harmonic["noise"]
    unit = (alone[0, :, 0] - alone[1, :, 1]) / (noise[0] - noise[1])
    for i, j in ((0, 0), (0, 1), (1, 1)):
        common = 0
        if points[i] is points[j]:
            w = points[i].w
            common = 4 * np.pi * north.mean() * w @ w / w.sum() ** 2
        np.testing.assert_allclose(
            added[i, :, j], common * unit, atol=1e-4 * unit.max()
        )
