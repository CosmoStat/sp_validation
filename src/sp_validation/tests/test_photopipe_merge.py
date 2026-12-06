import json

import lsdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from hats.io.validation import is_valid_catalog

from sp_validation.assembly import photopipe_merge as pm


def write_extract(directory):
    table = pa.table(
        dict(
            SeqNr=np.array([1, 2], np.int32),
            ALPHA_J2000=np.array([10.0, 10.01]),
            DELTA_J2000=np.array([20.0, 20.0]),
            MAG_GAAP_r=np.array([21.0, 22.0], np.float32),
            MAG_AUTO=np.array([20.0, 21.0], np.float32),
            MASK=pa.nulls(2, pa.int32()),
        )
    )
    pq.write_table(table, directory / "ra=024.parquet")
    record = dict(
        status="ok",
        rows=2,
        row_group=0,
        read_at=0.0,
        sources=dict(ext=None, finalmask=None),
    )
    (directory / "ra=024.json").write_text(json.dumps(dict(tiles={"024.237": record})))


def write_shapes(collection, *, swap_ra=False):
    ra = (
        np.array([10.0, 10.01, 10.0, 10.0])
        if swap_ra
        else np.array([10.01, 10.0, 10.01, 10.0])
    )
    frame = pd.DataFrame(
        dict(
            OBJECT_ID=np.array([24237000002, 24237000001, 24237000009, 300250000001]),
            XWIN_WORLD=ra,
            YWIN_WORLD=np.array([20.0, 20.0 + 0.2 / 3600, 20.0, 20.0]),
            TILE_ID=np.array([24.237, 24.237, 24.237, 300.25]),
            NUMBER=np.array([2, 1, 9, 1], np.int32),
            MAG_AUTO=np.full(4, 19.0, np.float32),
        )
    )
    lsdb.from_dataframe(
        frame, ra_column="XWIN_WORLD", dec_column="YWIN_WORLD"
    ).write_catalog(
        collection / "shapes",
        catalog_name="shapes",
        as_collection=False,
        progress_bar=False,
    )


def test_merge_joins_on_id_and_marks_no_match(tmp_path):
    extract = tmp_path / "extract"
    extract.mkdir()
    write_extract(extract)
    collection = tmp_path / "coll"
    write_shapes(collection)

    build = pm.merge(collection, extract, workers=2)

    catalogue = collection / "photopipe" / "photopipe"
    assert is_valid_catalog(catalogue, strict=True)
    merged = pq.read_table(catalogue / "dataset")
    assert merged.column_names[:5] == [
        "OBJECT_ID",
        "XWIN_WORLD",
        "YWIN_WORLD",
        "PHOTOPIPE_STATUS",
        "MATCH_SEP_ARCSEC",
    ]
    assert "_healpix_29" in merged.column_names
    by_id = merged.to_pandas().set_index("OBJECT_ID")
    order = [24237000002, 24237000001, 24237000009, 300250000001]
    by_id = by_id.loc[order]
    assert by_id["PHOTOPIPE_STATUS"].tolist() == [
        pm.MATCHED,
        pm.MATCHED,
        pm.NO_COUNTERPART,
        pm.NO_TILE,
    ]
    assert by_id["PHOTOPIPE_SEQNR"].iloc[:2].tolist() == [2, 1]
    assert by_id["PHOTOPIPE_SEQNR"].iloc[2:].isna().all()
    assert by_id["MAG_GAAP_r"].iloc[:2].tolist() == [22.0, 21.0]
    assert by_id["MAG_GAAP_r"].iloc[2:].isna().all()
    assert by_id["MATCH_SEP_ARCSEC"].iloc[2:].isna().all()
    assert abs(by_id["MATCH_SEP_ARCSEC"].iloc[1] - 0.2) < 1e-3
    assert by_id["ALPHA_J2000"].iloc[:2].tolist() == [10.01, 10.0]
    assert by_id["PHOTOPIPE_MAG_AUTO"].iloc[:2].tolist() == [21.0, 20.0]
    assert "TILE_ID" not in merged.column_names

    counts = pq.read_table(
        collection / "photopipe" / "match_by_tile.parquet"
    ).to_pylist()
    assert sorted((c["tile"], c["n_matched"]) for c in counts) == [
        ("024.237", 2),
        ("300.250", 0),
    ]
    assert build["n_shape"] == 4 and build["n_matched"] == 2 and build["n_far"] == 0


def test_merge_counts_pairs_whose_positions_disagree(tmp_path):
    extract = tmp_path / "extract"
    extract.mkdir()
    write_extract(extract)
    collection = tmp_path / "coll"
    write_shapes(collection, swap_ra=True)

    build = pm.merge(collection, extract, workers=2)

    counts = pq.read_table(
        collection / "photopipe" / "match_by_tile.parquet"
    ).to_pylist()
    assert [c["n_far"] for c in counts if c["tile"] == "024.237"] == [2]
    assert build["n_far"] == 2
