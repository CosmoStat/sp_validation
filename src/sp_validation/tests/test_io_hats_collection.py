"""A HATS collection with extensions reads as one table.

The reader takes each column from the catalogue that holds it and joins each
extension to the primary on the join column, within the pixel: a dense
extension holds every primary row (here in the same order), a sparse one only
some, on some pixels.
"""

import shutil
from pathlib import Path

import lsdb
import numpy as np
import numpy.testing as npt
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hats.catalog import CollectionProperties, ExtensionProperties

from sp_validation import io
from sp_validation.hats import write_hats

N = 2000


def _sparse_frame(primary):
    """Spec-z-like columns for every fifth row of one primary partition, shuffled."""
    ids = primary["OBJECT_ID"].to_numpy()
    rows = np.flatnonzero(ids % 5 == 0)[::-1]
    out = pd.DataFrame(
        dict(
            OBJECT_ID=pd.Series(ids[rows], dtype=pd.ArrowDtype(pa.int64())),
            Z_SPEC=pd.Series(ids[rows] / N, dtype=pd.ArrowDtype(pa.float64())),
            N_SPEC=pd.Series(
                (ids[rows] % 4).astype(np.int16), dtype=pd.ArrowDtype(pa.int16())
            ),
            SURVEY=pd.Series(
                [f"s{i}" for i in ids[rows]], dtype=pd.ArrowDtype(pa.string())
            ),
        )
    )
    out.index = primary.index[rows]
    return out


def _extension_frame(primary):
    """PhotoPipe-like columns for the rows of one primary partition."""
    ids = primary["OBJECT_ID"].to_numpy()
    matched = ids % 3 != 0
    out = pd.DataFrame(
        dict(
            OBJECT_ID=primary["OBJECT_ID"].to_numpy(),
            Z_B=pd.Series(
                pa.array(ids / N, mask=~matched), dtype=pd.ArrowDtype(pa.float64())
            ),
            FLAG=pd.Series(
                pa.array((ids % 7).astype(np.int16), mask=~matched),
                dtype=pd.ArrowDtype(pa.int16()),
            ),
            STATUS=pd.Series(
                np.where(matched, 0, 1).astype(np.int8), dtype=pd.ArrowDtype(pa.int8())
            ),
            NAME=pd.Series(
                pa.array([f"t{i}" for i in ids], mask=~matched),
                dtype=pd.ArrowDtype(pa.string()),
            ),
        )
    )
    out.index = primary.index
    return out


def _write_extension(path, name, mapper, columns, *, skip_first=False):
    """Write ``mapper`` over primary partitions through LSDB, and its extension properties."""
    primary = path / CollectionProperties.read_from_dir(path).hats_primary_table_url
    cat = lsdb.open_catalog(primary, columns="all")
    if skip_first:
        cat = cat.partitions[1:]
    meta = mapper(cat.meta)
    write_hats(cat.map_partitions(mapper, meta=meta), path / name, name=name)
    ExtensionProperties(
        name=name,
        primary_catalog=path.name,
        primary_column="OBJECT_ID",
        join_catalog=name,
        join_column="OBJECT_ID",
        extension_columns=columns,
    ).to_properties_file(path)


@pytest.fixture(scope="module")
def collection(tmp_path_factory):
    root = tmp_path_factory.mktemp("collection")
    rng = np.random.default_rng(3)
    frame = pd.DataFrame(
        dict(
            RA=rng.uniform(0, 360, N),
            Dec=np.degrees(np.arcsin(rng.uniform(-1, 1, N))),
            OBJECT_ID=np.arange(N),
            G1=rng.normal(0, 0.3, N),
        )
    )
    lsdb.from_dataframe(
        frame, ra_column="RA", dec_column="Dec", partition_rows=300
    ).write_catalog(root / "coll", catalog_name="shapes", progress_bar=False)
    path = root / "coll"
    _write_extension(path, "photo", _extension_frame, ["Z_B", "FLAG", "STATUS", "NAME"])
    # The sparse extension has no file for the first pixel.
    _write_extension(
        path,
        "specz",
        _sparse_frame,
        ["Z_SPEC", "N_SPEC", "SURVEY"],
        skip_first=True,
    )
    properties = CollectionProperties.read_from_dir(path)
    properties.model_copy(
        update=dict(
            all_extensions={
                "photo": "photo.properties",
                "specz": "specz.properties",
            }
        )
    ).to_properties_file(path)
    return path, frame


def test_columns_come_from_either_catalogue(collection):
    path, frame = collection
    out = io.read_catalogue(path, columns=["OBJECT_ID", "G1", "Z_B", "FLAG", "NAME"])
    out = out[np.argsort(out["OBJECT_ID"])]
    ids = frame["OBJECT_ID"].to_numpy()
    matched = ids % 3 != 0

    npt.assert_array_equal(out["G1"], frame["G1"].to_numpy())
    npt.assert_array_equal(out["Z_B"], np.where(matched, ids / N, np.nan))
    # An integer column holding nulls reads as float64, NaN where null.
    assert out.dtype["FLAG"] == np.float64
    npt.assert_array_equal(out["FLAG"], np.where(matched, ids % 7, np.nan))
    assert list(out["NAME"]) == [f"t{i}" if m else None for i, m in zip(ids, matched)]


def test_integer_column_without_nulls_keeps_its_dtype(collection):
    path, _ = collection
    out = io.read_catalogue(path, columns=["STATUS"])
    assert out.dtype["STATUS"] == np.int8


def test_sparse_extension_leaves_rows_without_a_match_null(collection):
    path, frame = collection
    primary = path / "shapes"
    first = sorted((primary / "dataset").rglob("Npix=*.parquet"))[0]
    absent = pq.read_table(first, columns=["OBJECT_ID"])["OBJECT_ID"].to_numpy()
    out = io.read_catalogue(path, columns=["OBJECT_ID", "Z_SPEC", "N_SPEC", "SURVEY"])
    ids = out["OBJECT_ID"]
    has = (ids % 5 == 0) & ~np.isin(ids, absent)

    npt.assert_array_equal(out["Z_SPEC"], np.where(has, ids / N, np.nan))
    # An integer column of an extension that lacks rows reads as float64.
    assert out.dtype["N_SPEC"] == np.float64
    npt.assert_array_equal(out["N_SPEC"], np.where(has, ids % 4, np.nan))
    assert list(out["SURVEY"]) == [f"s{i}" if h else None for i, h in zip(ids, has)]


def test_some_rows_read_as_the_same_rows_of_the_whole(collection):
    path, _ = collection
    columns = ["OBJECT_ID", "G1", "Z_B", "STATUS", "Z_SPEC", "SURVEY"]
    whole = io.read_catalogue(path, columns=columns)
    rows = np.arange(len(whole))[3::7]
    some = io.open_catalogue(path)[rows]
    for name in columns:
        npt.assert_array_equal(some[name], whole[name][rows])


def test_extension_rows_join_on_the_key_in_any_order(collection, tmp_path):
    path, _ = collection
    copy = Path(shutil.copytree(path, tmp_path / "coll"))
    file = next(iter(sorted((copy / "photo" / "dataset").rglob("Npix=*.parquet"))))
    table = pq.read_table(file)
    pq.write_table(table.take(np.arange(table.num_rows)[::-1]), file)
    columns = ["OBJECT_ID", "Z_B", "STATUS"]
    reordered = io.read_catalogue(copy, columns=columns)
    original = io.read_catalogue(path, columns=columns)
    for name in columns:
        npt.assert_array_equal(reordered[name], original[name])


def test_dense_extension_without_a_key_cannot_null_an_integer(collection, tmp_path):
    path, _ = collection
    copy = Path(shutil.copytree(path, tmp_path / "coll"))
    file = next(iter(sorted((copy / "photo" / "dataset").rglob("Npix=*.parquet"))))
    table = pq.read_table(file)
    ids = table["OBJECT_ID"].to_numpy().copy()
    ids[0] = -1
    table = table.set_column(
        table.schema.get_field_index("OBJECT_ID"), "OBJECT_ID", pa.array(ids)
    )
    pq.write_table(table, file)
    with pytest.raises(ValueError, match="cannot hold null"):
        io.read_catalogue(copy, columns=["G1", "STATUS"])
