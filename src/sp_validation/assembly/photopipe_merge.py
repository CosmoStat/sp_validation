"""Give every shape object its PhotoPipe row: the PhotoPipe extension of the v2 collection.

The inputs are the collection's shapes, ``COLLECTION/shapes``
(``sp_validation.assembly.object_id``), and the column extract written by
``scripts/assembly/extract_photopipe.py``. The output,
``COLLECTION/photopipe/photopipe``, is a HATS catalogue written by LSDB with
one row for each shape row, holding ``_healpix_29``, ``OBJECT_ID``, the shape
coordinates and every PhotoPipe column, with its provenance beside it in
``COLLECTION/photopipe``. It is the data of the collection's ``photopipe``
extension, joined to the shapes on ``OBJECT_ID``; a PhotoPipe rerun replaces
it and leaves the shapes alone. Each pixel file holds the rows of the shape
file in the same order, so a reader finds a row at the same position
(``sp_validation.tables.JoinedFile``) instead of joining on the key: an
optimisation of the write, not a contract the reader relies on.

PhotoPipe columns are null where ``PHOTOPIPE_STATUS`` is not ``MATCHED``.
``SeqNr`` becomes ``PHOTOPIPE_SEQNR``, and a PhotoPipe column whose name the
shapes already use takes the prefix ``PHOTOPIPE_`` (``MAG_AUTO``,
``MAGERR_AUTO``, ``FLUX_RADIUS``), so the two catalogues' column names are
disjoint apart from the keys.

Both catalogues number objects with Stephen Gwyn's DR6 IDs, so the join is exact
on (tile, ``NUMBER`` = ``SeqNr``). Position plays no part in it:
``MATCH_SEP_ARCSEC`` records the separation of each joined pair, and per-tile
counts of pairs beyond ``SANITY_RADIUS_ARCSEC`` expose a tile whose IDs disagree.
"""

import json
from pathlib import Path
import time

import lsdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from sp_validation import io
from sp_validation.assembly.object_id import NAME as SHAPES
from sp_validation.assembly.object_id import OBJECT_ID
from sp_validation.hats import code_commit, dask_client, write_hats

SANITY_RADIUS_ARCSEC = 0.8
MATCHED, NO_COUNTERPART, NO_TILE = 0, 1, 2
NAME = "photopipe"
PREFIX = "PHOTOPIPE_"
#: The shape columns the extension carries: the keys, in hats-import's order.
KEYS = ["_healpix_29", OBJECT_ID, "XWIN_WORLD", "YWIN_WORLD"]
SHAPE_COLUMNS = [*KEYS[1:], "TILE_ID", "NUMBER"]


def tile_name(tile_id):
    """Return the tile string of a shape catalogue's numeric TILE_ID."""
    return f"{tile_id:07.3f}"


def load_extract(extract):
    """Index the extract by tile: shard path, row group and provenance."""
    index = {}
    for manifest in sorted(Path(extract).glob("ra=*.json")):
        content = json.loads(manifest.read_text())
        shard = manifest.with_suffix(".parquet")
        for tile, record in content["tiles"].items():
            index[tile] = dict(record, shard=str(shard))
    return index


def _photopipe_schema(index):
    shard = next(r["shard"] for r in index.values() if r["row_group"] is not None)
    return pq.read_schema(shard)


def _separation_arcsec(ra, dec, other_ra, other_dec):
    delta_ra = (ra - other_ra + 180) % 360 - 180
    return np.hypot(delta_ra * np.cos(np.radians(dec)), dec - other_dec) * 3600


def _target_name(name, shape_names):
    if name == "SeqNr":
        return PREFIX + "SEQNR"
    if name in shape_names:
        return PREFIX + name
    return name


def _output_meta(shape_meta, schema, shape_names):
    cols = {name: shape_meta[name].iloc[:0] for name in KEYS[1:]}
    cols["PHOTOPIPE_STATUS"] = pd.Series([], dtype=pd.ArrowDtype(pa.int8()))
    cols["MATCH_SEP_ARCSEC"] = pd.Series([], dtype=pd.ArrowDtype(pa.float32()))
    for field in schema:
        target = _target_name(field.name, shape_names)
        cols[target] = pd.Series([], dtype=pd.ArrowDtype(field.type))
    frame = pd.DataFrame(cols)
    frame.index = shape_meta.index[:0]
    return frame


def merge_frame(frame, index, schema, shape_names):
    """Return one pixel's PhotoPipe-joined DataFrame, preserving row order."""
    if not len(frame):
        return _output_meta(frame, schema, shape_names)
    ra = frame["XWIN_WORLD"].to_numpy(dtype=np.float64)
    dec = frame["YWIN_WORLD"].to_numpy(dtype=np.float64)
    tile_ids, tile_of_row = np.unique(
        frame["TILE_ID"].to_numpy(dtype=np.float64), return_inverse=True
    )
    all_numbers = frame["NUMBER"].to_numpy()

    status = np.full(len(ra), NO_TILE, np.int8)
    separation = np.full(len(ra), np.nan, np.float32)
    photo_row = np.zeros(len(ra), np.int64)
    pieces, offset = [], 0
    for code, tile_id in enumerate(tile_ids):
        tile = tile_name(tile_id)
        rows = np.flatnonzero(tile_of_row == code)
        record = index.get(tile)
        if record is None or record["row_group"] is None:
            continue
        photo = pq.ParquetFile(record["shard"]).read_row_group(record["row_group"])
        ids = photo["SeqNr"].to_numpy()
        numbers = all_numbers[rows]
        position = np.minimum(np.searchsorted(ids, numbers), len(ids) - 1)
        matched = ids[position] == numbers
        pairs = position[matched]
        distance = _separation_arcsec(
            ra[rows[matched]],
            dec[rows[matched]],
            photo["ALPHA_J2000"].to_numpy()[pairs],
            photo["DELTA_J2000"].to_numpy()[pairs],
        )
        status[rows] = np.where(matched, MATCHED, NO_COUNTERPART)
        separation[rows[matched]] = distance
        photo_row[rows[matched]] = pairs + offset
        pieces.append(photo)
        offset += photo.num_rows

    photo = pa.concat_tables(pieces) if pieces else schema.empty_table()
    taken = photo.take(pa.array(photo_row, mask=status != MATCHED))
    out = frame[KEYS[1:]].copy()
    out["PHOTOPIPE_STATUS"] = pd.Series(
        pa.array(status), index=out.index, dtype=pd.ArrowDtype(pa.int8())
    )
    out["MATCH_SEP_ARCSEC"] = pd.Series(
        pa.array(separation, mask=status != MATCHED),
        index=out.index,
        dtype=pd.ArrowDtype(pa.float32()),
    )
    for field in taken.schema:
        target = _target_name(field.name, shape_names)
        out[target] = pd.Series(
            taken[field.name].combine_chunks(),
            index=out.index,
            dtype=pd.ArrowDtype(field.type),
        )
    return out


def _tile_counts(shapes, catalogue):
    """Aggregate per-tile match counts from the written PhotoPipe catalogue."""
    totals = {}
    with io.Catalogue(shapes) as sh, io.Catalogue(catalogue) as pp:
        for pixel in sh.chunks:
            tile_id = sh.chunks[pixel]["TILE_ID"]
            status = pp.chunks[pixel]["PHOTOPIPE_STATUS"]
            sep = pp.chunks[pixel]["MATCH_SEP_ARCSEC"]
            ids, inverse = np.unique(tile_id, return_inverse=True)
            for code, tid in enumerate(ids):
                rows = inverse == code
                st = status[rows]
                tile = tile_name(tid)
                entry = totals.setdefault(
                    tile,
                    dict(
                        n_shape=0,
                        n_matched=0,
                        n_far=0,
                        has_tile=bool(np.any(st != NO_TILE)),
                    ),
                )
                entry["n_shape"] += int(rows.sum())
                matched = st == MATCHED
                entry["n_matched"] += int(matched.sum())
                entry["n_far"] += int(
                    (sep[rows][matched] > SANITY_RADIUS_ARCSEC).sum()
                )
                entry["has_tile"] = entry["has_tile"] or bool(np.any(st != NO_TILE))
    return totals


def _write_provenance(output, shapes, catalogue, extract, index):
    tiles = sorted(index)
    pq.write_table(
        pa.table(
            dict(
                tile=tiles,
                status=[index[t]["status"] for t in tiles],
                rows=[index[t]["rows"] for t in tiles],
                read_at=[index[t]["read_at"] for t in tiles],
                ext_mtime=[
                    (index[t]["sources"]["ext"] or {}).get("mtime") for t in tiles
                ],
                ext_size=[
                    (index[t]["sources"]["ext"] or {}).get("size") for t in tiles
                ],
                finalmask_mtime=[
                    (index[t]["sources"]["finalmask"] or {}).get("mtime")
                    for t in tiles
                ],
            )
        ),
        output / "photopipe_sources.parquet",
    )
    totals = _tile_counts(shapes, catalogue)
    tiles = sorted(totals)
    pq.write_table(
        pa.table(
            dict(
                tile=tiles,
                n_shape=[totals[t]["n_shape"] for t in tiles],
                n_matched=[totals[t]["n_matched"] for t in tiles],
                n_far=[totals[t]["n_far"] for t in tiles],
                has_tile=[totals[t]["has_tile"] for t in tiles],
            )
        ),
        output / "match_by_tile.parquet",
    )
    n_shape = sum(t["n_shape"] for t in totals.values())
    n_matched = sum(t["n_matched"] for t in totals.values())
    build = dict(
        built_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        code_commit=code_commit(),
        shapes=str(shapes),
        extract=str(extract),
        join="(TILE_ID, NUMBER) = (tile, SeqNr)",
        sanity_radius_arcsec=SANITY_RADIUS_ARCSEC,
        n_shape=n_shape,
        n_matched=n_matched,
        n_far=sum(t["n_far"] for t in totals.values()),
        n_tiles_shape=len(totals),
        n_tiles_without_photopipe=sum(not t["has_tile"] for t in totals.values()),
    )
    (output / "BUILD.json").write_text(json.dumps(build, indent=2) + "\n")
    return build


def merge(collection, extract, workers=1):
    """Write ``COLLECTION/photopipe``: the catalogue ``photopipe`` and its provenance."""
    shapes = Path(collection) / SHAPES
    output = Path(collection) / NAME
    catalogue = output / NAME
    index = load_extract(extract)
    schema = _photopipe_schema(index)
    shape_names = set(lsdb.open_catalog(shapes, columns="all").all_columns)
    catalog = lsdb.open_catalog(shapes, columns=SHAPE_COLUMNS)
    meta = _output_meta(catalog.meta, schema, shape_names)
    with dask_client(workers) as client:
        ref = client.scatter(index, broadcast=True) if client is not None else index
        write_hats(
            catalog.map_partitions(
                merge_frame,
                index=ref,
                schema=schema,
                shape_names=shape_names,
                meta=meta,
            ),
            catalogue,
            name=NAME,
            builder="sp_validation.assembly.photopipe_merge",
            overwrite=True,
        )
    build = _write_provenance(output, shapes, catalogue, extract, index)
    print(json.dumps(build, indent=2))
    return build
