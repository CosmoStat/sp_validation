"""Pair counts: their values, what they read, and the noise OneCovariance makes
of them."""

import configparser
import itertools
import json
import os
from pathlib import Path

import h5py
import numpy as np
import pytest
from astropy.io import fits

from sp_validation import onecovariance, theory
from sp_validation.pair_counts import measure

GRID = dict(min_sep=0.1, max_sep=10.0, nbins=1)
WEIGHTS = np.array([100.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 100.0])
# Labels that are zero or negative are in no bin; the others need not be 1, 2, …
LABELS = np.array([0, 2, 2, 2, 4, 4, 4, -1])


@pytest.fixture
def catalogue(tmp_path):
    """Eight galaxies on the equator, all pairs within one θ bin."""
    path = tmp_path / "positions.fits"
    fits.BinTableHDU.from_columns(
        [
            fits.Column(name="RA", format="D", array=np.arange(8) * 0.01),
            fits.Column(name="Dec", format="D", array=np.zeros(8)),
            fits.Column(name="w", format="D", array=WEIGHTS),
            fits.Column(name="bin", format="J", array=LABELS),
        ]
    ).writeto(path)
    return path


def _products(bins):
    """wᵢwⱼ of every pair of galaxies between two labels (``None``: any)."""
    return np.array(
        [
            WEIGHTS[a] * WEIGHTS[b]
            for a, b in itertools.combinations(range(8), 2)
            if bins is None or (LABELS[a], LABELS[b]) == bins
        ]
    )


def _check(entry, products, contractions):
    W, Q = products.sum(), (products**2).sum()
    assert entry["npairs"] == [len(products)]
    np.testing.assert_allclose(entry["weight"], W)
    np.testing.assert_allclose(entry["weight_squared"], Q)
    np.testing.assert_allclose(entry["effective"], contractions * W**2 / Q)


def test_tomographic_pairs(catalogue, tmp_path):
    measure(catalogue, tmp_path / "p.json", w_col="w", tomo_bin_col="bin", **GRID)
    counts = json.loads((tmp_path / "p.json").read_text())
    np.testing.assert_allclose(counts["theta"], [1.0])
    assert [p["bins"] for p in counts["pairs"]] == [[1, 1], [1, 2], [2, 2]]
    for entry, labels, contractions in zip(
        counts["pairs"], [(2, 2), (2, 4), (4, 4)], [2, 1, 2]
    ):
        _check(entry, _products(labels), contractions)


def test_whole_catalogue_is_one_bin(catalogue, tmp_path):
    measure(catalogue, tmp_path / "p.json", w_col="w", **GRID)
    (entry,) = json.loads((tmp_path / "p.json").read_text())["pairs"]
    assert entry["bins"] == [1, 1]
    _check(entry, _products(None), 2)


def test_shapes_are_never_read(tmp_path, monkeypatch):
    names = ("RA", "Dec", "w", "bin", "e1", "e2")
    data = np.zeros(4, dtype=[(n, "f8") for n in names])
    data["RA"] = [0.0, 0.01, 0.03, 0.07]
    data["w"] = data["bin"] = 1
    with h5py.File(tmp_path / "cat.hdf5", "w") as f:
        f.create_dataset("data", data=data)
    read, getitem = set(), h5py.Dataset.__getitem__

    def spy(dataset, key, new_dtype=None):
        if not (isinstance(key, slice) and key.start == key.stop == 0):
            names = (
                [key] if isinstance(key, str) else (new_dtype or dataset.dtype).names
            )
            read.update(names)
        return getitem(dataset, key, new_dtype=new_dtype)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", spy)
    measure(
        tmp_path / "cat.hdf5",
        tmp_path / "p.json",
        w_col="w",
        tomo_bin_col="bin",
        **GRID,
    )
    assert read == {"RA", "Dec", "w", "bin"}


ONECOV = Path(os.environ.get("ONECOV_DIR", "/opt/OneCovariance"))


@pytest.mark.skipif(not ONECOV.is_dir(), reason="no OneCovariance checkout")
def test_onecovariance_noise_is_the_weighted_pairs(catalogue, tmp_path, monkeypatch):
    """OneCovariance reads the counts ``prepare`` hands it and makes
    2 s₁² s₂² Q/W² of them. Its signal terms are stubbed to zero."""
    monkeypatch.syspath_prepend(str(ONECOV))
    from onecov.cov_input import FileInput
    from onecov.cov_theta_space import CovTHETASpace

    measure(catalogue, tmp_path / "p.json", w_col="w", tomo_bin_col="bin", **GRID)
    s = np.array([0.23, 0.37])
    onecovariance.prepare(
        tmp_path / "run" / "cov.ini",
        filename="cov.dat",
        non_gaussian=False,
        **GRID,
        n_e=[1.0, 1.0],
        sigma_e=s,
        area=1.0,
        nz=tmp_path / "nz.txt",
        cosmology=theory.onecovariance(),
        pair_counts=tmp_path / "p.json",
    )
    config = configparser.ConfigParser()
    config.read(tmp_path / "run" / "cov.ini")
    reader = FileInput({})
    reader.clustering, reader.ggl, reader.cosmicshear = False, False, True
    reader.n_tomo_lens = 2
    reader.bias_dict = {"logmass_bins": [0, 1]}
    reader._FileInput__get_npair_tabs(config)

    cov = CovTHETASpace.__new__(CovTHETASpace)
    cov.cov_dict = {"gauss": True, "split_gauss": True, "sn_only": True}
    cov.csmf, cov.gg, cov.gm, cov.mm = False, False, False, True
    cov.n_tomo_lens = 2
    cov.sample_dim = 1
    cov.xi_pp, cov.xi_pm, cov.xi_mm = True, True, True
    cov.theta_bins_lensing = np.array([1.0])
    cov.ellrange = np.array([10.0])
    cov.npair_mm = reader.npair_mm.transpose(0, 3, 1, 2)
    zero = np.zeros((1, 1, 1, 1, 2, 2, 2, 2))
    cov.covELL_gaussian = lambda *args: [zero] * 18
    parts = cov._CovTHETASpace__covTHETA_split_gaussian(
        {}, {"ellipticity_dispersion": s}, False
    )
    expected = np.zeros((3, 3))
    for k, (i, j) in enumerate([(0, 0), (0, 1), (1, 1)]):
        products = _products((2 * i + 2, 2 * j + 2))
        expected[k, k] = (
            2 * s[i] ** 2 * s[j] ** 2 * (products**2).sum() / products.sum() ** 2
        )
    pairs = (np.array([0, 0, 1]), np.array([0, 1, 1]))
    for xi in (23, 29):  # ξ₊ξ₊ and ξ₋ξ₋
        noise = parts[xi][0, 0, 0, 0]
        np.testing.assert_allclose(noise[pairs][:, *pairs], expected, rtol=1e-12)
    assert parts[26] == 0  # ξ₊ξ₋
