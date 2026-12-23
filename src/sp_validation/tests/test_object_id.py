import lsdb
import numpy as np
import pandas as pd
import pytest
from hats.io.validation import is_valid_catalog

from sp_validation import io
from sp_validation.assembly.object_id import (
    NUMBER_LIMIT,
    object_id,
    object_ids,
    write_shapes,
)


def test_every_tile_id_converts_to_its_integer():
    xxx, yyy = np.meshgrid(np.arange(361), np.arange(1000), indexing="ij")
    tile_id = np.array([float(f"{x}.{y:03d}") for x, y in zip(xxx.flat, yyy.flat)])
    ids = object_id(tile_id, np.zeros(tile_id.size, np.int32)).to_numpy()
    np.testing.assert_array_equal(
        ids, (xxx.ravel() * 1000 + yyy.ravel()) * NUMBER_LIMIT
    )


def test_object_id_packs_tile_and_number():
    ids = object_id([194.248, 24.237, 24.237], np.array([32402, 1, -1], np.int32))
    assert ids.to_pylist() == [194248032402, 24237000001, None]


def test_number_beyond_six_digits_raises():
    with pytest.raises(ValueError, match="NUMBER"):
        object_id([194.248], [NUMBER_LIMIT])


def test_a_catalogue_s_own_object_id_is_taken_as_it_is():
    data = dict(TILE_ID=[24.237] * 3, NUMBER=np.array([7, 7, -1], np.int32))
    assert object_ids(data).to_pylist() == [24237000007, 24237000007, None]
    # A ShapePipe catalogue of its own detections offsets its IDs by 10**12; one
    # holding nulls reads as float64.
    own = 10**12 + 24237000007
    data["OBJECT_ID"] = np.array([own, own, np.nan])
    rows = np.rec.fromarrays(list(data.values()), names=list(data))
    for given in (data, rows.view(np.ndarray)):
        assert object_ids(given).to_pylist() == [own, own, None]


def test_write_shapes_keeps_the_object_id_a_catalogue_has(tmp_path):
    ids = 10**12 + np.array([24237000003, 24237000003, 24237000001])
    frame = pd.DataFrame(
        dict(
            ra=np.full(3, 10.0),
            dec=np.zeros(3),
            TILE_ID=np.full(3, 24.237),
            NUMBER=np.array([3, 3, 1], np.int32),
            OBJECT_ID=ids,
        )
    )
    lsdb.from_dataframe(frame, ra_column="ra", dec_column="dec").write_catalog(
        tmp_path / "source",
        catalog_name="source",
        as_collection=False,
        progress_bar=False,
    )
    write_shapes(tmp_path / "source", tmp_path)
    rows = io.read_catalogue(tmp_path / "shapes", columns=["OBJECT_ID"])
    np.testing.assert_array_equal(np.sort(rows["OBJECT_ID"]), np.sort(ids))


def test_write_shapes_writes_a_valid_hats_catalogue(tmp_path):
    source = tmp_path / "source"
    frame = pd.DataFrame(
        dict(
            ra=np.full(4, 10.0),
            dec=np.full(4, 0.0),
            TILE_ID=np.full(4, 24.237),
            NUMBER=np.array([3, 1, 2, -1], np.int32),
            G1=np.linspace(0, 1, 4),
        )
    )
    lsdb.from_dataframe(frame, ra_column="ra", dec_column="dec").write_catalog(
        source,
        catalog_name="source",
        default_columns=["ra", "dec"],
        as_collection=False,
        progress_bar=False,
    )

    write_shapes(source, tmp_path)

    output = tmp_path / "shapes"
    assert is_valid_catalog(output, strict=True)
    catalogue = lsdb.open_catalog(output, columns="all")
    assert catalogue.hc_structure.catalog_name == "shapes"
    assert catalogue.hc_structure.catalog_info.default_columns == [
        "ra",
        "dec",
        "OBJECT_ID",
    ]
    assert list(catalogue.all_columns) == [
        "ra",
        "dec",
        "TILE_ID",
        "NUMBER",
        "OBJECT_ID",
        "G1",
    ]
    rows = catalogue.compute()
    assert rows["OBJECT_ID"].to_list()[:3] == [24237000003, 24237000001, 24237000002]
    assert pd.isna(rows["OBJECT_ID"].iloc[3])
    # sp_validation.io reads the LSDB-written shapes cleanly.
    read = io.read_catalogue(output, columns=["NUMBER", "G1"])
    assert len(read) == 4
