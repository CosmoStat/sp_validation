"""The DR6 object ID as one column, and the collection's shapes that carry it.

Stephen Gwyn's DR6 numbers objects within a tile: ``TILE_ID`` (a double such as
194.248, the tile ``194.248``) and ``NUMBER``. ``OBJECT_ID`` packs the pair into
one int64, ``10**6 * 194248 + NUMBER``, so a HATS index can be built on it. Rows
with no DR6 number (``NUMBER`` < 0) have a null ``OBJECT_ID``.

``write_shapes`` writes the shape catalogue into the collection as
``COLLECTION/shapes`` through LSDB, each pixel file with ``OBJECT_ID`` after
``NUMBER``.
"""

from pathlib import Path

import lsdb
import numpy as np
import pandas as pd
import pyarrow as pa

from sp_validation.hats import dask_client, write_hats

NAME = "shapes"
OBJECT_ID = "OBJECT_ID"
NUMBER_LIMIT = 10**6


def object_id(tile_id, number):
    """Return the ``OBJECT_ID`` array of ``TILE_ID`` and ``NUMBER`` arrays.

    The tile is ``TILE_ID`` times 1000 rounded to the nearest integer, so a
    tile such as 24.237, stored as 24.236999..., gives 24237.
    """
    tile = np.rint(np.asarray(tile_id, np.float64) * 1000).astype(np.int64)
    number = np.asarray(number, np.int64)
    if number.size and number.max() >= NUMBER_LIMIT:
        raise ValueError(
            f"NUMBER reaches {number.max()}, OBJECT_ID holds < {NUMBER_LIMIT}"
        )
    return pa.array(tile * NUMBER_LIMIT + number, mask=number < 0)


def _add_object_id(frame):
    """Insert ``OBJECT_ID`` after ``NUMBER`` in one partition DataFrame."""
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

    Each pixel file gains ``OBJECT_ID`` and keeps its rows in order. The
    partitioning, sky maps and properties are written by LSDB as ``shapes``,
    with ``OBJECT_ID`` among the default columns, which ``lsdb``'s
    ``id_search`` needs.
    """
    source, output = Path(source), Path(collection) / NAME
    catalog = lsdb.open_catalog(source, columns="all")
    defaults = [*(catalog.hc_structure.catalog_info.default_columns or []), OBJECT_ID]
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
