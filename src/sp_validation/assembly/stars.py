"""Write the star and PSF HATS catalogues through LSDB, giving each star its DR6 OBJECT_ID.

Single-exposure star detections (ShapePipe's ``full_starcat_latest.hdf5``, or a
HATS star catalogue) carry no DR6 object ID, which belongs to objects detected
on stacked tiles. :func:`build` cross-matches each star row once to the shapes
(or comprehensive) HATS catalogue within ``radius_arcsec`` (default 0.5″) and
writes:

- ``<output>/catalogs/stars/``: every star held out of the PSF fit as a test
  (``GAIA_BINARY`` 0, where ShapePipe marks the binaries and the stars that are
  not certainly single), with its matched ``OBJECT_ID``
  (nullable int64, null where no DR6 object lies within ``radius_arcsec``), so
  PhotoPipe colours join on ``OBJECT_ID`` exactly as for galaxies;
- ``<output>/catalogs/psf/``: the unique matched DR6 objects passing the PSF
  star quality and mask cuts (``RA``, ``Dec``, ``e1``, ``e2``, ``OBJECT_ID``).

In shapes detected on each metacal image, a tile object has a row for every
detection nearest to it (``NGMIX_SLOT``, in no order of distance): the star's
own row is the nearest, the others are its neighbours. Where shapes carry
``PRIMARY``, only the rows of the tile that owns their position are read, so a
star where tiles overlap is one object.

Given a CCD list (:mod:`sp_validation.ccds`), both leave out what lies on a
listed CCD: a star row on one, and a PSF-catalogue object with a used epoch on
one.

Both catalogues are written through :func:`sp_validation.hats.write_hats` and
carry the snapshot record and ``code_commit`` in ``hats.properties``.
"""

import argparse
import json
import tempfile
from pathlib import Path

import lsdb
import numpy as np
import pandas as pd
import pyarrow as pa

from sp_validation import ccds, io
from sp_validation.assembly.object_id import OBJECT_ID
from sp_validation.hats import code_commit, dask_client, write_hats
from sp_validation.sample import snapshot as snapshot_mod
from sp_validation.sample.pipeline import PRIMARY

#: Default cross-match radius (arcsec) linking single-exposure stars to DR6 objects.
MATCH_RADIUS_ARCSEC = 0.5
#: Default constant HEALPix order when importing a non-HATS star catalogue.
DEFAULT_ORDER = 5
#: ShapePipe v2 structural masks excluding contaminated stars from the PSF catalogue.
PSF_MASK_COLUMNS = (
    "MASK_1_Faint_star_halos",
    "MASK_2_Bright_star_halos",
    "MASK_4_Stars",
    "MASK_8_Manual",
    "MASK_64_r",
    "MASK_1024_Maximask",
)
PSF_SOURCE_COLUMNS = (
    "XWIN_WORLD",
    "YWIN_WORLD",
    OBJECT_ID,
    "FLAGS",
    "NGMIX_MCAL_FLAGS",
    "NGMIX_G1_PSF_ORIG_NOSHEAR",
    "NGMIX_G2_PSF_ORIG_NOSHEAR",
    *PSF_MASK_COLUMNS,
)
#: Distance (arcsec) of a row from the tile object whose ``OBJECT_ID`` it carries,
#: and the distance from which it is another object's.
DISTANCE, OWN_ARCSEC = "TILE_OBJECT_DIST", 1.0


def _open_stars(path, order):
    """Return an ``lsdb.Catalog`` for ``path`` (HATS or ShapePipe HDF5)."""
    if io.is_hats(path):
        return lsdb.open_catalog(path, columns="all")
    data = io.read_catalogue(path, key_column="EXPOSURE")
    frame = pd.DataFrame(
        {
            name: pd.Series(
                pa.array(np.ascontiguousarray(data[name])),
                dtype=pd.ArrowDtype(pa.from_numpy_dtype(data.dtype[name])),
            )
            for name in data.dtype.names
        }
    )
    return lsdb.from_dataframe(
        frame,
        ra_column="RA",
        dec_column="DEC",
        lowest_order=order,
        highest_order=order,
        drop_empty_siblings=False,
    )


def _select_star_columns(frame, keep_columns, keys=None):
    out = frame[keep_columns].copy()
    out[OBJECT_ID] = out[OBJECT_ID].astype(pd.ArrowDtype(pa.int64()))
    if "GAIA_BINARY" in out:
        out = out[out["GAIA_BINARY"] == 0]
    if keys is not None:
        out = out[~ccds.on_list(out, keys)]
    return out


def _empty_psf_frame(index_name="_healpix_29"):
    cols = {
        "RA": "double[pyarrow]",
        "Dec": "double[pyarrow]",
        "e1": "double[pyarrow]",
        "e2": "double[pyarrow]",
        OBJECT_ID: "int64[pyarrow]",
    }
    df = pd.DataFrame({k: pd.Series([], dtype=v) for k, v in cols.items()})
    df.index = pd.Index([], dtype="int64[pyarrow]", name=index_name)
    return df


def _own_rows(ids, distance):
    """Whether each row is the one nearest to the tile object ``ids`` names, and
    within :data:`OWN_ARCSEC` of it."""
    order = np.lexsort((distance, ids))
    nearest = np.zeros(len(ids), dtype=bool)
    nearest[order[np.unique(ids[order], return_index=True)[1]]] = True
    return nearest & (distance < OWN_ARCSEC)


def _extract_psf_partition(frame, matched_ids, keys=None):
    if not len(frame) or not len(matched_ids):
        return _empty_psf_frame(frame.index.name)
    ids = frame[OBJECT_ID].to_numpy(dtype=np.int64, na_value=-1)
    idx = np.searchsorted(matched_ids, ids)
    in_stars = (ids >= 0) & (idx < len(matched_ids))
    in_stars[in_stars] = matched_ids[idx[in_stars]] == ids[in_stars]
    if not np.any(in_stars):
        return _empty_psf_frame(frame.index.name)
    keep = (
        in_stars
        & (frame["FLAGS"].to_numpy() == 0)
        & (frame["NGMIX_MCAL_FLAGS"].to_numpy() == 0)
        & (frame["NGMIX_G1_PSF_ORIG_NOSHEAR"].to_numpy() != -10)
    )
    if DISTANCE in frame:
        keep &= _own_rows(ids, frame[DISTANCE].to_numpy())
    for col in PSF_MASK_COLUMNS:
        keep &= ~frame[col].to_numpy(dtype=bool, na_value=False)
    if keys is not None:
        keep &= ~ccds.on_list(frame, keys)
    if not np.any(keep):
        return _empty_psf_frame(frame.index.name)
    sub = frame.iloc[np.flatnonzero(keep)]
    out = pd.DataFrame(
        {
            "RA": sub["XWIN_WORLD"].astype("double[pyarrow]"),
            "Dec": sub["YWIN_WORLD"].astype("double[pyarrow]"),
            "e1": sub["NGMIX_G1_PSF_ORIG_NOSHEAR"].astype("double[pyarrow]"),
            "e2": sub["NGMIX_G2_PSF_ORIG_NOSHEAR"].astype("double[pyarrow]"),
            OBJECT_ID: sub[OBJECT_ID].astype("int64[pyarrow]"),
        },
        index=sub.index,
    )
    return out


def _provenance_properties(snapshot_dir):
    props = {}
    commit = code_commit()
    if commit:
        props["code_commit"] = commit
    if snapshot_dir is not None:
        record = snapshot_mod.record(snapshot_mod.read(snapshot_dir))
        for key, prop in snapshot_mod.PROPERTIES.items():
            props[prop] = record[key]
    return props


def build(
    stars,
    shapes,
    output,
    *,
    snapshot=None,
    radius_arcsec=MATCH_RADIUS_ARCSEC,
    order=DEFAULT_ORDER,
    ccd_list=None,
    workers=1,
    overwrite=False,
):
    """Write ``<output>/catalogs/stars`` (with ``OBJECT_ID``) and ``<output>/catalogs/psf``.

    Parameters
    ----------
    stars : path-like
        Input star catalogue (ShapePipe ``full_starcat_latest.hdf5`` or HATS).
    shapes : path-like
        Shapes or comprehensive HATS catalogue (or collection) carrying ``OBJECT_ID``.
    output : path-like
        Release root directory; writes ``catalogs/stars`` and ``catalogs/psf``.
    snapshot : path-like, optional
        ShapePipe snapshot directory (holding ``MANIFEST.json``) for header provenance.
    radius_arcsec : float, optional
        Nearest-neighbour cross-match radius in arcsec (default 0.5).
    order : int, optional
        HEALPix order when importing a non-HATS star catalogue (default 5).
    ccd_list : path-like, optional
        CCD list (:mod:`sp_validation.ccds`) whose stars and PSF objects are
        left out.
    workers : int, optional
        Number of Dask workers (default 1).
    overwrite : bool, optional
        Overwrite existing ``catalogs/stars`` and ``catalogs/psf`` directories.

    Returns
    -------
    dict
        Summary counts: ``n_stars``, ``n_matched``, ``match_fraction``,
        ``n_unique_objects``, ``n_psf``, ``radius_arcsec``.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    stars_target = output / "catalogs" / "stars"
    psf_target = output / "catalogs" / "psf"
    provenance = _provenance_properties(snapshot)
    keys = None if ccd_list is None else ccds.read(ccd_list)

    source_shapes = io.hats_catalogue_dir(shapes)
    if source_shapes is None:
        raise ValueError(f"{shapes} is not a HATS catalogue or collection")
    available = set(lsdb.open_catalog(source_shapes).all_columns)
    owned = [(PRIMARY, "==", True)] if PRIMARY in available else None

    with tempfile.TemporaryDirectory(dir=output) as tmpdir:
        if io.is_hats(stars):
            star_cat = lsdb.open_catalog(stars, columns="all")
        else:
            raw_stars = Path(tmpdir) / "stars_raw"
            write_hats(_open_stars(stars, order), raw_stars, name="stars_raw")
            star_cat = lsdb.open_catalog(raw_stars, columns="all")

        orig_cols = [c for c in star_cat.all_columns if c != OBJECT_ID]
        keep_cols = [*orig_cols, OBJECT_ID]
        positions = {"XWIN_WORLD", "YWIN_WORLD", "RA", "DEC"} & available
        shape_match = lsdb.open_catalog(
            source_shapes, columns=[*sorted(positions), OBJECT_ID], filters=owned
        )

        with dask_client(workers) as client:
            matched = star_cat.crossmatch(
                shape_match,
                radius_arcsec=radius_arcsec,
                n_neighbors=1,
                how="left",
                suffixes=("", "_shape"),
                suffix_method="overlapping_columns",
                log_changes=False,
            )
            star_meta = _select_star_columns(matched.meta, keep_cols)
            stars_with_id = matched.map_partitions(
                _select_star_columns, keep_columns=keep_cols, keys=keys, meta=star_meta
            )
            write_hats(
                stars_with_id,
                stars_target,
                name="stars",
                builder="sp_validation.assembly.stars",
                properties=dict(provenance, ra_column="RA", dec_column="DEC"),
                overwrite=overwrite,
            )

            written_ids = io.read_catalogue(stars_target, columns=[OBJECT_ID])[
                OBJECT_ID
            ]
            n_stars = len(written_ids)
            valid = np.isfinite(written_ids)
            n_matched = int(valid.sum())
            matched_ids = np.unique(written_ids[valid].astype(np.int64))

            epochs = ccds.EPOCH_COLUMNS if keys is not None else ()
            shape_psf = lsdb.open_catalog(
                source_shapes,
                columns=[*PSF_SOURCE_COLUMNS, *epochs, *({DISTANCE} & available)],
                filters=owned,
            )
            ids_ref = (
                client.scatter(matched_ids, broadcast=True)
                if client is not None
                else matched_ids
            )
            psf_cat = shape_psf.map_partitions(
                _extract_psf_partition,
                matched_ids=ids_ref,
                keys=keys,
                meta=_empty_psf_frame(shape_psf.meta.index.name),
            )
            write_hats(
                psf_cat,
                psf_target,
                name="psf",
                builder="sp_validation.assembly.stars",
                properties=dict(provenance, ra_column="RA", dec_column="Dec"),
                overwrite=overwrite,
            )

    with io.Catalogue(psf_target) as psf_written:
        n_psf = len(psf_written)

    return dict(
        n_stars=n_stars,
        n_matched=n_matched,
        match_fraction=n_matched / n_stars if n_stars else 0.0,
        n_unique_objects=int(len(matched_ids)),
        n_psf=n_psf,
        radius_arcsec=radius_arcsec,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stars", help="ShapePipe star catalogue (HDF5 or HATS)")
    parser.add_argument(
        "shapes",
        help="Shapes or comprehensive HATS catalogue/collection with OBJECT_ID",
    )
    parser.add_argument(
        "output", help="Release root directory (writes catalogs/stars, catalogs/psf)"
    )
    parser.add_argument(
        "--snapshot",
        required=True,
        help="ShapePipe snapshot directory (MANIFEST.json)",
    )
    parser.add_argument("--radius-arcsec", type=float, default=MATCH_RADIUS_ARCSEC)
    parser.add_argument("--order", type=int, default=DEFAULT_ORDER)
    parser.add_argument(
        "--ccd-list",
        help="CCD list whose stars are left out (config/calibration/psf_ccds_run1.csv)",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    summary = build(
        args.stars,
        args.shapes,
        args.output,
        snapshot=args.snapshot,
        radius_arcsec=args.radius_arcsec,
        order=args.order,
        ccd_list=args.ccd_list,
        workers=args.workers,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
