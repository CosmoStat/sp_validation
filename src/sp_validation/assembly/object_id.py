"""The object ID as one column, and the collection's shapes that carry it.

Stephen Gwyn's DR6 numbers objects within a tile: ``TILE_ID`` (a double such as
194.248, the tile ``194.248``) and ``NUMBER``. ``OBJECT_ID`` packs the pair into
one int64, ``10**6 * 194248 + NUMBER``, so a HATS index can be built on it. Rows
with no DR6 number (``NUMBER`` < 0) have a null ``OBJECT_ID``.

A ShapePipe catalogue of its own detections carries an ``OBJECT_ID`` already,
the same packing plus 10**12, which its photometry shares; :func:`object_ids`
takes it as it is. It names an object of the tile's detection image. A
catalogue detected on each metacal image can hold several galaxies of one
object, so the ID can repeat there.

``write_shapes`` writes the shape catalogue into the collection as
``COLLECTION/shapes`` through LSDB, each pixel file with ``OBJECT_ID``, after
``NUMBER`` where the source lacks it.
"""

from pathlib import Path

import numpy as np

NAME = "shapes"
OBJECT_ID = "OBJECT_ID"
SLOT = "NGMIX_SLOT"
NUMBER_LIMIT = 10**6
SLOT_STEP = 10**13  # above every OBJECT_ID


def object_id(tile_id, number):
    """Return the ``OBJECT_ID`` array of ``TILE_ID`` and ``NUMBER`` arrays.

    The tile is ``TILE_ID`` times 1000 rounded to the nearest integer, so a
    tile such as 24.237, stored as 24.236999..., gives 24237.
    """
    import pyarrow as pa

    tile = np.rint(np.asarray(tile_id, np.float64) * 1000).astype(np.int64)
    number = np.asarray(number, np.int64)
    if number.size and number.max() >= NUMBER_LIMIT:
        raise ValueError(
            f"NUMBER reaches {number.max()}, OBJECT_ID holds < {NUMBER_LIMIT}"
        )
    return pa.array(tile * NUMBER_LIMIT + number, mask=number < 0)


def object_ids(data):
    """Return the ``OBJECT_ID`` array of the rows of ``data`` (a structured
    array or a dict of columns): its own column where it has one, else packed
    from ``TILE_ID`` and ``NUMBER``; null where ``NUMBER`` < 0."""
    import pyarrow as pa

    if OBJECT_ID not in (data.dtype.names if hasattr(data, "dtype") else data):
        return object_id(data["TILE_ID"], data["NUMBER"])
    missing = np.asarray(data["NUMBER"]) < 0
    return pa.array(np.where(missing, 0, data[OBJECT_ID]).astype("i8"), mask=missing)


def row_ids(ids, data):
    """Return ``ids``, the ``OBJECT_ID`` of the rows of ``data`` (-1 for none),
    made unique for a catalogue detected on each metacal image: the rows of one
    object differ in ``NGMIX_SLOT``. Without that column an ID is a row's own."""
    ids = np.asarray(ids)
    if SLOT not in (data.dtype.names if hasattr(data, "dtype") else data):
        return ids
    return np.where(ids < 0, -1, ids + SLOT_STEP * np.asarray(data[SLOT], "i8"))


def _add_object_id(frame):
    """Insert ``OBJECT_ID`` after ``NUMBER`` in one partition DataFrame that
    lacks it."""
    import pandas as pd
    import pyarrow as pa

    if OBJECT_ID in frame:
        return frame
    ids = object_id(frame["TILE_ID"].to_numpy(), frame["NUMBER"].to_numpy())
    out = frame.copy()
    out.insert(
        out.columns.get_loc("NUMBER") + 1,
        OBJECT_ID,
        pd.Series(ids, index=out.index, dtype=pd.ArrowDtype(pa.int64())),
    )
    return out


def write_shapes(source, collection, workers=1):
    """Write the shape HATS catalogue ``source`` as ``COLLECTION/shapes``.

    Each pixel file has ``OBJECT_ID`` and keeps its rows in order. The
    partitioning, sky maps and properties are written by LSDB as ``shapes``,
    with ``OBJECT_ID`` among the default columns, which ``lsdb``'s
    ``id_search`` needs.
    """
    import lsdb

    from sp_validation.hats import dask_client, write_hats

    source, output = Path(source), Path(collection) / NAME
    catalog = lsdb.open_catalog(source, columns="all")
    defaults = catalog.hc_structure.catalog_info.default_columns or []
    defaults = list(dict.fromkeys([*defaults, OBJECT_ID]))
    meta = _add_object_id(catalog.meta)
    with dask_client(workers):
        write_hats(
            catalog.map_partitions(_add_object_id, meta=meta),
            output,
            name=NAME,
            builder="sp_validation.assembly.object_id",
            default_columns=defaults,
            overwrite=True,
        )
