"""Weighted-pair normalization, selection, and shape-free I/O."""

import h5py
import numpy as np
import pytest
from astropy.io import fits

from sp_validation.pair_counts import measure_pair_counts, ordered_effective_pairs


def test_uniform_limit_and_dispersion_convention():
    # Exact expectation for a uniform Poisson field, far from boundaries.
    # All unordered pairs have the same product weight, which must cancel.
    edges = np.geomspace(1, 83, 31)
    area, density, s, pair_weight = 2000 * 3600, 5.0, 0.33, 7.0**2
    unordered = area * density**2 * np.pi * np.diff(edges**2) / 2
    W = unordered * pair_weight
    Q = unordered * pair_weight**2
    ordered = ordered_effective_pairs(W, Q)
    np.testing.assert_allclose(ordered, 2 * unordered)
    np.testing.assert_allclose(4 * s**4 / ordered, 2 * s**4 * Q / W**2)
    sigma_total = np.sqrt(2) * s
    np.testing.assert_allclose(sigma_total**4 / (2 * unordered), 4 * s**4 / ordered)


@pytest.mark.parametrize(
    "W,Q",
    [
        ([0], [1]),
        ([1], [0]),
        ([1], [-1]),
        ([np.nan], [1]),
        ([1], [np.inf]),
        ([1, 2], [1]),
    ],
)
def test_invalid_counts_fail_closed(W, Q):
    with pytest.raises(ValueError):
        ordered_effective_pairs(W, Q)


def test_positions_weights_only_and_unordered_treecorr(tmp_path):
    # There are deliberately no shape or blind columns/records in this FITS.
    ra = np.array([0.0, 0.01, 0.03, 0.07])
    weights = np.array([1.0, 2.0, 3.0, 4.0])
    cat = tmp_path / "positions.fits"
    fits.BinTableHDU.from_columns(
        [
            fits.Column(name="RA", format="D", array=ra),
            fits.Column(name="Dec", format="D", array=np.zeros(4)),
            fits.Column(name="w", format="D", array=weights),
        ]
    ).writeto(cat)
    out = tmp_path / "pairs.npz"
    measure_pair_counts(cat, out, min_sep=0.1, max_sep=10.0, nbins=1)
    products = np.array(
        [weights[i] * weights[j] for i in range(4) for j in range(i + 1, 4)]
    )
    with np.load(out) as z:
        np.testing.assert_allclose(z["weight"], products.sum())
        np.testing.assert_allclose(z["weight_squared"], (products**2).sum())
        np.testing.assert_allclose(z["npairs"], 6)
        np.testing.assert_allclose(z["theta"], [1.0])
        np.testing.assert_allclose(
            np.loadtxt(out.with_suffix(".txt"))[1],
            2 * products.sum() ** 2 / (products**2).sum(),
        )


@pytest.mark.parametrize("weight", [1.0, 2.0, 0.7])
def test_constant_weights_use_one_tree_traversal(tmp_path, monkeypatch, weight):
    import treecorr

    calls = []
    process = treecorr.NNCorrelation.process

    def record(self, *args, **kwargs):
        calls.append(1)
        return process(self, *args, **kwargs)

    monkeypatch.setattr(treecorr.NNCorrelation, "process", record)
    cat = tmp_path / "constant.fits"
    fits.BinTableHDU.from_columns(
        [
            fits.Column(name="RA", format="D", array=[0.0, 0.01, 0.03, 0.07]),
            fits.Column(name="Dec", format="D", array=np.zeros(4)),
            fits.Column(name="w", format="D", array=np.full(4, weight)),
        ]
    ).writeto(cat)
    out = tmp_path / "pairs.npz"
    measure_pair_counts(cat, out, min_sep=0.1, max_sep=10.0, nbins=1)
    assert len(calls) == 1
    with np.load(out) as z:
        np.testing.assert_allclose(z["weight"], 6 * weight**2)
        np.testing.assert_allclose(z["weight_squared"], 6 * weight**4)
        np.testing.assert_allclose(z["ordered_effective_pairs"], 12)


@pytest.mark.parametrize("layout", ["single", "chunked", "joined"])
@pytest.mark.parametrize("tomographic", [False, True])
def test_hdf5_never_materialises_shapes(tmp_path, monkeypatch, layout, tomographic):
    cat = tmp_path / "catalogue.fits"  # Detection is by content, not extension.
    data = np.zeros(4, dtype=[(n, "f8") for n in ("RA", "Dec", "w", "e1", "e2", "bin")])
    data["RA"] = [0.0, 0.01, 0.03, 0.07]
    data["w"] = [1.0, 2.0, 3.0, 4.0]
    data["bin"] = [1, 1, 2, 2]
    allowed = {"RA", "Dec", "w"} | ({"bin"} if tomographic else set())
    with h5py.File(cat, "w") as f:
        if layout == "single":
            f.create_dataset("data", data=data)
        elif layout == "chunked":
            group = f.create_group("tiles")
            group.create_dataset("0001", data=data[:2])
            group.create_dataset("0002", data=data[2:])
            f.attrs["n_tiles"] = 2
        else:
            f.create_dataset("data", data=data[["RA", "Dec", "e1", "e2", "bin"]])
            f.create_dataset("data_ext", data=data[["w"]])
    original = h5py.Dataset.__getitem__
    reads = []

    def only_pair_fields(dataset, key, *args, **kwargs):
        # Grammar may inspect zero-row slices to discover field dtypes.
        if isinstance(key, slice) and key.start == key.stop == 0:
            return original(dataset, key, *args, **kwargs)
        # h5py field projection (dataset.fields(names)[start:end]) passes new_dtype.
        projected = kwargs.get("new_dtype")
        if projected is not None:
            assert set(projected.names) <= allowed
            reads.extend(projected.names)
            return original(dataset, key, *args, **kwargs)
        # Unprojected whole-dataset or shape-field reads remain forbidden.
        assert isinstance(key, str) and key in allowed, key
        reads.append(key)
        return original(dataset, key, *args, **kwargs)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", only_pair_fields)
    out = tmp_path / "pairs.npz"
    measure_pair_counts(
        cat,
        out,
        min_sep=0.1,
        max_sep=10.0,
        nbins=1,
        **({"tomo_bin_col": "bin", "bin_pair": (1, 2)} if tomographic else {}),
    )
    assert set(reads) == allowed
    with np.load(out) as z:
        np.testing.assert_allclose(z["weight"], 21.0 if tomographic else 35.0)
        np.testing.assert_allclose(z["weight_squared"], 125.0 if tomographic else 273.0)


@pytest.mark.parametrize(
    "pair, indices, factor",
    [
        ((1, 1), [(1, 2)], 2),
        ((1, 2), [(1, 3), (1, 4), (2, 3), (2, 4)], 1),
        ((2, 2), [(3, 4)], 2),
    ],
)
def test_tomographic_pairs_known_answer(tmp_path, pair, indices, factor):
    # Negative and zero IDs are excluded; sorted positive IDs needn't be consecutive.
    weights = np.array([100.0, 1.0, 2.0, 3.0, 4.0, 100.0])
    cat = tmp_path / "tomo.fits"
    fits.BinTableHDU.from_columns(
        [
            fits.Column(name="RA", format="D", array=np.arange(6) * 0.01),
            fits.Column(name="Dec", format="D", array=np.zeros(6)),
            fits.Column(name="w", format="D", array=weights),
            fits.Column(name="TOM_BIN_ID", format="J", array=[0, 2, 2, 4, 4, -1]),
        ]
    ).writeto(cat)
    output = tmp_path / "counts.npz"
    measure_pair_counts(
        cat,
        output,
        min_sep=0.1,
        max_sep=10,
        nbins=1,
        tomo_bin_col="TOM_BIN_ID",
        bin_pair=pair,
    )
    products = np.array([weights[i] * weights[j] for i, j in indices])
    with np.load(output) as z:
        np.testing.assert_allclose(z["weight"], products.sum())
        np.testing.assert_allclose(z["weight_squared"], (products**2).sum())
        np.testing.assert_allclose(z["npairs"], len(indices))
        np.testing.assert_allclose(
            z[
                "ordered_effective_pairs"
                if pair[0] == pair[1]
                else "effective_cross_pairs"
            ],
            factor * products.sum() ** 2 / (products**2).sum(),
        )
