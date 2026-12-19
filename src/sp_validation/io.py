"""IO.

:Name: io.py

:Description: Input and output: output directories and statistics files, and
    the catalogue reader (``read_catalogue``, ``Catalogue``), the one place
    that knows how a catalogue's rows are stored on disk.

:Author: Martin Kilbinger


"""

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import pyarrow.parquet as pq
import tqdm
from astropy.io import fits

from sp_validation import grammar, survey_record
from sp_validation.tables import (
    MAX_READ_THREADS,
    ConcatTable,
    JoinedFile,
    ParquetFile,
    _deliver,
    as_table,
    group_dtype,
    parquet_dtype,
)


def make_out_dirs(output_dir, plot_dir, plot_subdirs, verbose=False):
    """Make output directories.

    Create output directories and subdirs

    Parameters
    ----------
    plot_dir: string
        directory name
    plot_subdirs: array of string
        subdirectory names
    verbose: bool, optional, default=False
        verbose output if True
    """
    for d in (output_dir, plot_dir):
        if not os.path.isdir(d):
            if verbose:
                print("Creating dir {}".format(d))
            os.mkdir(d)
    for sd in plot_subdirs:
        dsd = "{}/{}".format(plot_dir, sd)
        if not os.path.isdir(dsd):
            if verbose:
                print("Creating dir {}".format(dsd))
            os.mkdir(dsd)


def open_stats_file(directory, file_name):
    """Open statistics file.

    Open output file for statistics

    Parameters
    ----------
    directory : string
        directory
    file_name : string
        file name
    """
    stats_file = open("{}/{}".format(directory, file_name), "w")

    return stats_file


def print_stats(msg, stats_file, verbose=False):
    """Print stats.

    Print message to stats file.

    Parameters
    ----------
    msg : string
        message
    stats_file : file handler
        statistics output file
    verbose : bool, optional, default=False
        print message to stdout if True
    """
    stats_file.write(msg)
    stats_file.write("\n")
    stats_file.flush()

    if verbose:
        print(msg)


def print_ratio(msg, numerator, denominator, stats_file, verbose=False):
    """Print Ratio.

    pretty-print ratio of two numbers

    msg : string
        message
    numerator : float
        ratio numerator
    denominator : float
        ratio denominator
    stats_file : file handler
        output staistic file
    verbose : bool, optional, default=False
        verbose output if True
    """
    if denominator != 0:
        ratio = numerator / denominator * 100
    else:
        ratio = 0

    print_stats(
        f"{msg} = {numerator}/{denominator}" + f" = {ratio:.1f}%",
        stats_file,
        verbose=verbose,
    )


def read_binned_quantity(filename):
    with np.load(filename) as data:
        return {key: data[key] for key in data.files}


# -- catalogues ---------------------------------------------------------------
#
# A catalogue is one table of objects, stored as row chunks. How the rows are
# stored (the container) is detected here from the path's contents, and each
# chunk handed to ``sp_validation.tables`` as a table; which names its columns
# carry is the column grammar's business (``sp_validation.grammar``). Every
# table this module hands out is presented through ``grammar.adapt``, which
# maps ShapePipe v1 names to v2 and passes any other naming convention through
# untouched, unless a ``column_map`` renames it.

#: Root attributes in which a chunked ShapePipe product declares its chunk
#: count, with the name of one chunk (for error messages).
N_UNITS_ATTRS = {"n_tiles": "tile", "n_exposures": "exposure"}


class Catalogue:
    """An open catalogue, presented as row chunks in the v2 grammar.

    The container is detected from the path's contents (a directory holding
    ``hats.properties``, or ``h5py.is_hdf5``), not from its extension.
    Supported layouts:

    - FITS: one table HDU, ``hdu`` or by default the first table HDU;
    - HDF5 comprehensive catalogue: a root ``data`` dataset, joined
      column-wise with ``data_ext`` when present;
    - HDF5 single dataset at the root, of any name;
    - HDF5 columnar table: a group of row-aligned, non-structured datasets
      (one dataset per column), at the root or nested under a single group;
    - HDF5 group of per-unit row chunks (one dataset per tile or exposure,
      as ShapePipe writes campaign galaxy and star catalogues), found by
      ``find_dataset_group``, concatenated in dataset-name order, and
      checked against a declared ``n_tiles`` or ``n_exposures`` count;
    - HATS catalogue directory, or a collection holding one: one chunk
      per HEALPix partition (named by its path, ``"Norder=5/Npix=1151"``), in
      ``partition_info.csv`` order. A collection's extensions join its
      primary column-wise, each pixel file joined to the primary's on the
      join columns (``tables.JoinedFile``). Rows come in sky order, not the tile
      order of the HDF5 the catalogue was built from; a ``_source_row``
      column, where the builder wrote one, maps them back.

    Nothing but metadata is read on opening: ``chunks`` maps each chunk name
    to a lazy ``grammar.V2View``, and ``whole`` is one lazy view over them
    all (HATS partitions are read in parallel threads). Use as a
    context manager, or ``close`` when done; arrays read stay valid after
    closing.

    Parameters
    ----------
    path : str or os.PathLike
        catalogue file, or HATS catalogue directory
    hdu : int, optional
        FITS HDU to read; ignored for HDF5. Default is ``None``, the first
        table HDU
    column_map : dict, optional
        ``{v2 name: name in the file}`` for a catalogue in another naming
        convention, applied by ``grammar.adapt`` (patterns such as
        ``{"NGMIX_*": "MYFIT_*"}`` allowed). Default is ``None``
    """

    def __init__(self, path, hdu=None, column_map=None):
        self.path = os.fspath(path)
        self.hdu = None
        self._file = None
        if is_hats(self.path):
            parts, self.chunked = _hats_parts(self.path), True
        elif h5py.is_hdf5(self.path):
            self._file = h5py.File(self.path, "r")
            parts, self.chunked = _hdf5_parts(self._file, self.path)
        else:
            self.hdu, parts = _fits_parts(self.path, hdu)
            self.chunked = False
        parts = {key: tuple(map(as_table, tables)) for key, tables in parts.items()}
        self.chunks = {
            key: grammar.adapt(*tables, column_map=column_map)
            for key, tables in parts.items()
        }
        if len(parts) == 1:
            (self.whole,) = self.chunks.values()
        else:
            stacked = [ConcatTable(column) for column in zip(*parts.values())]
            self.whole = grammar.adapt(*stacked, column_map=column_map)
        self.record = read_record(self.path)
        self.whole.record = self.record

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self):
        """Close the underlying file; a no-op once closed, and for FITS."""
        if self._file is not None:
            self._file.close()
            self._file = None

    def __len__(self):
        return len(self.whole)

    def dtype(self, columns=None):
        """Return the structured dtype ``read(columns)`` produces.

        Each column's dtype is promoted across every chunk (``group_dtype``).

        Raises
        ------
        KeyError
            if a chunk lacks one of ``columns``, naming the chunk
        """
        if columns is not None:
            for key, view in self.chunks.items():
                _check_columns(view.dtype, columns, self.path, key)
        return group_dtype(self.chunks, columns)

    def table(self):
        """Return the catalogue as one table.

        That is ``whole``, lazy and valid while the file is open, except for
        a chunked catalogue of ``row_major`` tables (HDF5 tiles or
        exposures), which is read into memory: read a column at a time, it
        would re-read every chunk for each column.
        """
        if self.chunked and self.whole.row_major:
            return self.read()
        return self.whole

    def iter_chunks(self, columns=None, verbose=False):
        """Yield the row chunks one at a time, in memory, restricted to ``columns``.

        A caller filling a preallocated array (``len`` and ``dtype`` give its
        shape) so never holds more than one chunk on top of its output.
        """
        self.dtype(columns)
        for view in tqdm.tqdm(list(self.chunks.values()), disable=not verbose):
            yield view.to_structured(columns)

    def read(self, columns=None, key_column=None, verbose=False):
        """Read the catalogue into one numpy structured array.

        Chunks are read in parallel threads straight into a preallocated
        output, so peak memory is the output plus the chunks in flight.

        Parameters
        ----------
        columns : list of str, optional
            v2-grammar columns to read; default is ``None`` (all)
        key_column : str, optional
            for a chunked catalogue, name of an integer column to add, holding
            for each row the leading integer of its chunk's name. ShapePipe
            star catalogues name each chunk by its exposure number
            (``"2086324"``, or ``"2110000p"`` with the CFIS processed-exposure
            suffix), which this keeps (``key_column="EXPID"``). An unchunked
            catalogue has no chunk names and gets no column. Default is
            ``None``
        verbose : bool, optional
            report progress if ``True``

        Returns
        -------
        numpy.ndarray
            catalogue data in the v2 grammar

        Raises
        ------
        KeyError
            if a chunk lacks one of ``columns``
        ValueError
            if ``key_column`` collides with a column, or a chunk name does
            not begin with an integer
        """
        dtype_out = self.dtype(columns)
        names = list(dtype_out.names)
        add_key = key_column is not None and self.chunked
        if add_key:
            key_values = _chunk_numbers(self.chunks, key_column, dtype_out, self.path)
            dtype_out = np.dtype(dtype_out.descr + [(key_column, "i8")])

        n_rows = len(self)
        if verbose:
            print(
                f"Reading {len(self.chunks)} datasets,"
                + f" estimating {dtype_out.itemsize * n_rows / 1024**3:.1f}"
                + f" Gb memory for the ({len(dtype_out.names)} x {n_rows})"
                + " data array ..."
            )
        out = np.empty(n_rows, dtype=dtype_out)
        self.whole.read(names, out={name: out[name] for name in names})
        if add_key:
            start = 0
            for key, view in self.chunks.items():
                out[key_column][start : start + len(view)] = key_values[key]
                start += len(view)
        return out

    def read_columns(self, columns=None, key_column=None, verbose=False):
        """Read the catalogue into a ``{name: ndarray}`` mapping of contiguous arrays.

        Avoids strided writes into a wide structured array when callers only
        consume separate column arrays.
        """
        dtype_out = self.dtype(columns)
        names = list(dtype_out.names)
        add_key = key_column is not None and self.chunked
        if add_key:
            key_values = _chunk_numbers(self.chunks, key_column, dtype_out, self.path)

        n_rows = len(self)
        if verbose:
            total_bytes = sum(dtype_out[n].itemsize for n in names) * n_rows
            print(
                f"Reading {len(self.chunks)} datasets,"
                + f" estimating {total_bytes / 1024**3:.1f}"
                + f" Gb memory for ({len(names)} x {n_rows}) columns ..."
            )
        out = {name: np.empty(n_rows, dtype=dtype_out[name]) for name in names}
        self.whole.read(names, out=out)
        if add_key:
            key_arr = np.empty(n_rows, dtype=np.int64)
            start = 0
            for key, view in self.chunks.items():
                key_arr[start : start + len(view)] = key_values[key]
                start += len(view)
            out[key_column] = key_arr
        return out

    def _parquet_fast_plan(self, names):
        """Return ``(files, raw_by_v2, out_dtypes)`` if every chunk is a single
        ``ParquetFile`` whose requested ``names`` need at most column renames,
        else ``None``."""
        views = list(self.chunks.values())
        if not views:
            return None
        first = views[0]
        if len(first._bases) != 1 or not isinstance(first._bases[0], ParquetFile):
            return None
        raw_by_v2 = {}
        for name in names:
            entry = first._derived.get(name)
            if entry is None:
                raw_by_v2[name] = name
            else:
                rule, source = entry
                if rule.kind != "rename":
                    return None
                raw_by_v2[name] = source
        files = []
        for view in views:
            if (
                len(view._bases) != 1
                or not isinstance(view._bases[0], ParquetFile)
                or any(view._derived.get(n) != first._derived.get(n) for n in names)
            ):
                return None
            files.append(view._bases[0].path)
        return files, raw_by_v2

    def iter_filtered_columns(
        self,
        columns,
        *,
        filter_col=None,
        predicate=None,
        pyarrow_filters=None,
        dtypes=None,
        max_workers=12,
    ):
        """Stream filtered per-chunk ``{name: ndarray}`` dicts with bounded memory.

        For HATS Parquet catalogues, pushes ``pyarrow_filters`` straight into
        PyArrow so non-matching row groups and rows are discarded in C++ before
        materialising NumPy arrays, using bounded prefetch concurrency so peak
        RSS stays proportional to the in-flight partitions. Falls back cleanly
        to chunked reads for HDF5, FITS, or derived v1 columns.
        """
        from collections import deque

        columns = list(dict.fromkeys(columns))
        if not columns:
            return {}
        dtypes = dtypes or {}
        need_cols = list(columns)
        if filter_col is not None and filter_col not in need_cols:
            need_cols.append(filter_col)
        for col, _, _ in pyarrow_filters or ():
            if col not in need_cols:
                need_cols.append(col)
        promoted_dtype = self.dtype(need_cols)

        plan = self._parquet_fast_plan(need_cols)
        if plan is not None:
            files, raw_by_v2 = plan
            base_dtype = promoted_dtype
            pa_filters = None
            if pyarrow_filters:
                pa_filters = [
                    (raw_by_v2.get(col, col), op, val)
                    for col, op, val in pyarrow_filters
                ]
            read_v2 = list(columns)
            if (
                predicate is not None
                and filter_col is not None
                and filter_col not in read_v2
            ):
                read_v2.append(filter_col)
            raw_cols = list(dict.fromkeys(raw_by_v2[c] for c in read_v2))

            def _to_array(pa_col, col_name, target_dtype):
                dt = np.dtype(target_dtype)
                if pa_col.null_count and dt.kind not in "fO":
                    raise ValueError(
                        f"column {col_name!r} has {pa_col.null_count} null value(s) "
                        f"and dtype {dt} cannot represent nulls"
                    )
                return pa_col.to_numpy(zero_copy_only=False).astype(dt, copy=False)

            def _read_one(path):
                tbl = pq.read_table(
                    path,
                    columns=raw_cols,
                    filters=pa_filters,
                    use_threads=False,
                )
                if tbl.num_rows == 0:
                    return None
                mask = None
                if predicate is not None:
                    fcol = _to_array(
                        tbl.column(raw_by_v2[filter_col]),
                        filter_col,
                        base_dtype[filter_col],
                    )
                    mask = np.asarray(predicate(fcol), dtype=bool)
                    if not np.any(mask):
                        return None
                    if np.all(mask):
                        mask = None
                chunk = {}
                for name in columns:
                    arr = _to_array(
                        tbl.column(raw_by_v2[name]),
                        name,
                        dtypes.get(name, base_dtype[name]),
                    )
                    chunk[name] = arr[mask] if mask is not None else arr
                return chunk

            n_threads = min(
                int(max_workers), MAX_READ_THREADS, len(os.sched_getaffinity(0))
            )
            if n_threads <= 1 or len(files) <= 1:
                for path in files:
                    chunk = _read_one(path)
                    if chunk is not None:
                        yield chunk
                return

            in_flight = deque()
            max_queued = 2 * n_threads
            with ThreadPoolExecutor(max_workers=n_threads) as pool:
                it = iter(files)
                for _ in range(min(max_queued, len(files))):
                    in_flight.append(pool.submit(_read_one, next(it)))
                while in_flight:
                    chunk = in_flight.popleft().result()
                    try:
                        nxt = next(it)
                    except StopIteration:
                        nxt = None
                    if nxt is not None:
                        in_flight.append(pool.submit(_read_one, nxt))
                    if chunk is not None:
                        yield chunk
            return

        # General fallback (FITS, HDF5, joined HATS extensions, derived v1 rules)
        for view in self.chunks.values():
            if not len(view):
                continue
            data = view.read(need_cols)
            mask = None
            if pyarrow_filters:
                mask = np.ones(len(view), dtype=bool)
                for col, op, val in pyarrow_filters:
                    arr = np.asarray(data[col])
                    if op == ">":
                        mask &= arr > val
                    elif op == ">=":
                        mask &= arr >= val
                    elif op == "<":
                        mask &= arr < val
                    elif op == "<=":
                        mask &= arr <= val
                    elif op in ("=", "=="):
                        mask &= arr == val
                    elif op == "!=":
                        mask &= arr != val
                    elif op == "in":
                        mask &= np.isin(arr, val)
                    else:
                        raise ValueError(f"unsupported filter operator {op!r}")
            if predicate is not None:
                p_mask = np.asarray(predicate(data[filter_col]), dtype=bool)
                mask = p_mask if mask is None else (mask & p_mask)
            if mask is not None:
                if not np.any(mask):
                    continue
                if np.all(mask):
                    mask = None
            chunk = {}
            for name in columns:
                arr = np.asarray(data[name])
                if mask is not None:
                    arr = arr[mask]
                if name in dtypes:
                    arr = arr.astype(dtypes[name], copy=False)
                chunk[name] = arr
            yield chunk

    def read_filtered_columns(
        self,
        columns,
        *,
        filter_col=None,
        predicate=None,
        pyarrow_filters=None,
        dtypes=None,
        max_workers=12,
    ):
        """Single-pass filtered columnar read packed column-by-column.

        Releasing each chunk's column as it is copied keeps peak RSS at
        ``output + 1 column`` while avoiding full-catalogue materialization.
        """
        columns = list(dict.fromkeys(columns))
        if not columns:
            return {}
        dtypes = dtypes or {}
        dtype_out = self.dtype(columns)
        parts = list(
            self.iter_filtered_columns(
                columns,
                filter_col=filter_col,
                predicate=predicate,
                pyarrow_filters=pyarrow_filters,
                dtypes=dtypes,
                max_workers=max_workers,
            )
        )
        if not parts:
            return {
                name: np.empty(0, dtype=dtypes.get(name, dtype_out[name]))
                for name in columns
            }
        first_col = columns[0]
        lengths = [len(p[first_col]) for p in parts]
        n_total = sum(lengths)
        out = {}
        for name in columns:
            target = np.empty(n_total, dtype=dtypes.get(name, dtype_out[name]))
            off = 0
            for p, m in zip(parts, lengths):
                arr = p.pop(name)
                target[off : off + m] = arr
                off += m
            out[name] = target
        parts.clear()
        return out


def read_catalogue(
    path, columns=None, hdu=None, column_map=None, key_column=None, verbose=False
):
    """Read a catalogue into memory, in the v2 column grammar.

    Any container ``Catalogue`` supports; ``columns`` restricts what is read.
    A catalogue in another naming convention keeps its own column names,
    unless ``column_map`` renames them. See ``Catalogue`` and
    ``Catalogue.read`` for the parameters.

    Returns
    -------
    numpy.ndarray
        catalogue data
    """
    with Catalogue(path, hdu=hdu, column_map=column_map) as catalogue:
        return catalogue.read(columns=columns, key_column=key_column, verbose=verbose)


def open_catalogue(path, hdu=None, column_map=None):
    """Return a catalogue as one table in the v2 grammar (``Catalogue.table``).

    FITS, unchunked HDF5 and HATS catalogues open as a lazy ``grammar.V2View``
    (FITS memory-mapped; an HDF5 file stays open while the view is
    referenced), so a consumer pays only for the columns it indexes, derived
    v2 columns included. HDF5 row chunks are read into a numpy array.
    Parameters as for ``Catalogue``.
    """
    return Catalogue(path, hdu=hdu, column_map=column_map).table()


def open_entry(entry):
    """Return the catalogue a config block names (e.g. a cat_config ``shear``).

    The block's ``path``, optional ``hdu`` and optional ``column_map`` go to
    ``open_catalogue``. A shear block whose ``full_sample`` is the union of its
    tomographic bins gives its rows in a bin, in catalogue order
    (:func:`sp_validation.survey_record.select_full_sample`).
    """
    catalogue = open_catalogue(
        entry["path"], hdu=entry.get("hdu"), column_map=entry.get("column_map")
    )
    if survey_record.measures_union(entry):
        return catalogue[np.asarray(catalogue[entry["tomo_bin_col"]]) > 0]
    return catalogue


def read_entry_columns(entry, columns, *, dtypes=None, max_workers=12):
    """Read ``columns`` of a config ``entry`` in one columnar pass.

    Applies the ``measures_union`` filter (``tomo_bin_col > 0``) via streaming
    Parquet predicate pushdown when supported, avoiding full unfiltered table
    materialisation and repeated per-column scans. Returns ``(columns_dict,
    record)``.
    """
    with Catalogue(
        entry["path"], hdu=entry.get("hdu"), column_map=entry.get("column_map")
    ) as cat:
        if survey_record.measures_union(entry):
            tomo_col = entry["tomo_bin_col"]
            data = cat.read_filtered_columns(
                columns,
                pyarrow_filters=[(tomo_col, ">", 0)],
                dtypes=dtypes,
                max_workers=max_workers,
            )
        else:
            data = cat.read_columns(list(dict.fromkeys(columns)))
            if dtypes:
                for name, dt in dtypes.items():
                    if name in data:
                        data[name] = data[name].astype(dt, copy=False)
        return data, cat.record


def _properties(path):
    """Return the ``key=value`` lines of a HATS properties file as a dict."""
    with open(path) as handle:
        return dict(
            line.strip().split("=", 1)
            for line in handle
            if "=" in line and not line.startswith("#")
        )


def hats_catalogue_dir(path):
    """Return the HATS catalogue directory at ``path``, or ``None``.

    ``path`` is a catalogue (holding ``hats.properties``) or a collection
    (holding ``collection.properties``, as ``lsdb`` writes by default), whose
    primary catalogue is returned.
    """
    path = os.fspath(path)
    collection = os.path.join(path, "collection.properties")
    if os.path.isfile(collection):
        path = os.path.join(path, _properties(collection)["hats_primary_table_url"])
    return path if os.path.isfile(os.path.join(path, "hats.properties")) else None


#: HATS property holding the catalogue's calibration record (JSON string).
CALIBRATION_PROPERTY = "calibration"


def read_record(path):
    """Return the calibration record carried by the catalogue at ``path``,
    or ``None`` if it carries none.

    For a HATS catalogue, reads the ``calibration`` JSON property in
    ``hats.properties``; if absent (or for a non-HATS file), falls back to a
    sibling ``response.json`` beside ``path`` (the v2.0.0 release layout).
    """
    directory = hats_catalogue_dir(path)
    if directory is not None:
        properties = _properties(os.path.join(directory, "hats.properties"))
        if CALIBRATION_PROPERTY in properties:
            return json.loads(properties[CALIBRATION_PROPERTY])
    sibling = os.path.join(os.path.dirname(os.path.abspath(path)), "response.json")
    if os.path.isfile(sibling):
        with open(sibling) as handle:
            return json.load(handle)
    return None


def is_hats(path):
    """Return whether ``path`` is a HATS catalogue or collection directory."""
    return hats_catalogue_dir(path) is not None


def _fits_parts(path, hdu):
    """Return (HDU, {HDU: (its table,)}) of a FITS file, memory-mapped."""
    with fits.open(path, memmap=True) as hdus:
        hdu = _first_table_hdu(hdus, path) if hdu is None else hdu
        return hdu, {str(hdu): (hdus[hdu].data,)}


def _hats_parts(path):
    """Return {partition: (its ParquetFile, ...)} of a HATS catalogue.

    For a collection with extensions (``all_extensions``), each partition's
    tuple holds the primary's file, then for each extension a ``JoinedFile``
    presenting the extension's own columns (``hats_ext_cols``) of that pixel,
    joined to the primary on the join columns. An extension holding fewer rows
    than the primary leaves rows null, so its integer columns read as float64.
    """
    primary = hats_catalogue_dir(path)
    pixels = _hats_pixels(primary)
    keys = [f"Norder={order}/Npix={pixel}" for order, pixel in pixels]
    files = _hats_files(primary, pixels)
    tables = [files]
    collection = os.path.join(path, "collection.properties")
    if os.path.isfile(collection):
        listed = _properties(collection).get("all_extensions", "").split()
        for listing in listed[1::2]:
            listing = os.path.join(path, listing)
            extension = _properties(listing)
            data = hats_catalogue_dir(
                os.path.join(
                    os.path.dirname(listing), extension["hats_assn_join_table_url"]
                )
            )
            own = _hats_pixels(data)
            by_pixel = dict(zip(map(tuple, own), _hats_files(data, own)))
            join = (extension["hats_col_assn_join"], extension["hats_col_assn_primary"])
            dtype = next(iter(by_pixel.values())).dtype
            sparse = sum(map(len, by_pixel.values())) < sum(map(len, files))
            dtype = np.dtype(
                [
                    (
                        name,
                        np.float64
                        if sparse and dtype[name].kind in "iu"
                        else dtype[name],
                    )
                    for name in extension["hats_ext_cols"].split()
                ]
            )
            tables.append(
                [
                    JoinedFile(by_pixel.get(tuple(pixel)), file, join, dtype)
                    for pixel, file in zip(pixels, files, strict=True)
                ]
            )
    return dict(zip(keys, zip(*tables, strict=True), strict=True))


def _hats_pixels(path):
    """Return the (order, pixel) rows of a HATS catalogue's ``partition_info.csv``."""
    return np.loadtxt(
        os.path.join(path, "partition_info.csv"),
        delimiter=",",
        skiprows=1,
        dtype=np.int64,
        ndmin=2,
    )


def _hats_files(path, pixels):
    """Return the ParquetFile of each of ``pixels`` of the HATS catalogue ``path``."""
    properties = _properties(os.path.join(path, "hats.properties"))
    suffix = properties.get("hats_npix_suffix", ".parquet")
    if suffix != ".parquet":
        raise ValueError(
            f"HATS catalogue {path}: partitions with suffix {suffix!r} are not"
            + " supported, only single .parquet files"
        )
    rels = [
        os.path.join(
            f"Norder={order}",
            f"Dir={pixel // 10000 * 10000}",
            f"Npix={pixel}.parquet",
        )
        for order, pixel in pixels
    ]
    dataset_dir = os.path.join(path, "dataset")
    files = [os.path.join(dataset_dir, rel) for rel in rels]
    common = os.path.join(dataset_dir, "_common_metadata")
    schema = pq.read_schema(common if os.path.isfile(common) else files[0])

    # Single-file _metadata holds every partition's row-group sizes and null
    # counts, avoiding opening thousands of partition files on network storage.
    # Any partition modified more recently than _metadata is re-read directly.
    meta_path = os.path.join(dataset_dir, "_metadata")
    if os.path.isfile(meta_path):
        meta_mtime = os.path.getmtime(meta_path)
        meta = pq.read_metadata(meta_path)
        sizes_by_rel: dict[str, list[int]] = {}
        for g in range(meta.num_row_groups):
            rg = meta.row_group(g)
            fp = rg.column(0).file_path
            if not fp:
                sizes_by_rel.clear()
                break
            parts = os.path.normpath(fp).split(os.sep)
            rel = os.path.join(*parts[-3:]) if len(parts) >= 3 else os.path.normpath(fp)
            sizes_by_rel.setdefault(rel, []).append(rg.num_rows)
        if sizes_by_rel and all(rel in sizes_by_rel for rel in rels):
            threads = min(MAX_READ_THREADS, len(os.sched_getaffinity(0)))
            with ThreadPoolExecutor(threads) as pool:
                mtimes = list(pool.map(os.path.getmtime, files))
                stale = [i for i, mt in enumerate(mtimes) if mt > meta_mtime]
                if not stale:
                    dtype = parquet_dtype(schema, (meta,))
                    return [
                        ParquetFile(file, sizes_by_rel[rel], dtype)
                        for file, rel in zip(files, rels, strict=True)
                    ]
                stale_list = list(pool.map(pq.read_metadata, [files[i] for i in stale]))
            stale_footers = dict(zip(stale, stale_list, strict=True))
            dtype = parquet_dtype(schema, (meta, *stale_footers.values()))
            return [
                ParquetFile(
                    file,
                    stale_footers[i] if i in stale_footers else sizes_by_rel[rel],
                    dtype,
                )
                for i, (file, rel) in enumerate(zip(files, rels, strict=True))
            ]

    threads = min(MAX_READ_THREADS, len(os.sched_getaffinity(0)))
    with ThreadPoolExecutor(threads) as pool:
        footers = list(pool.map(pq.read_metadata, files))
    dtype = parquet_dtype(schema, footers)
    return [ParquetFile(file, footer, dtype) for file, footer in zip(files, footers)]


def _first_table_hdu(hdus, path):
    for index, hdu in enumerate(hdus):
        if isinstance(hdu, (fits.BinTableHDU, fits.TableHDU)):
            return index
    raise ValueError(f"No table HDU in FITS file {path}")


class _ColumnarTable:
    """An HDF5 group holding one dataset per column, as a table
    (``sp_validation.tables``).

    A read touches only the span of rows it selects, never a whole input
    column.
    """

    row_major = False
    concurrent = False

    def __init__(self, group):
        self.group = group
        lengths = {len(column) for column in group.values()}
        if len(lengths) != 1:
            raise ValueError(f"Column lengths differ in HDF5 group {group.name}")
        self._length = lengths.pop()
        self.dtype = np.dtype(
            [
                (name, np.dtype((column.dtype, column.shape[1:])))
                for name, column in group.items()
            ]
        )

    def __len__(self):
        return self._length

    def read(self, names, rows=None, out=None):
        if rows is None:
            span, pick = (0, self._length), None
        elif isinstance(rows, range) and rows.step == 1:
            span, pick = (rows.start, max(rows.start, rows.stop)), None
        else:
            rows = np.asarray(rows, dtype=np.intp)
            span = (int(rows.min()), int(rows.max()) + 1) if len(rows) else (0, 0)
            pick = rows - span[0]
        columns = {}
        for name in names:
            column = self.group[name][span[0] : span[1]]
            columns[name] = column if pick is None else column[pick]
        return _deliver(columns, out)


def _hdf5_parts(hdf5_file, path):
    """Return ({chunk name: tuple of row-aligned datasets}, chunked) of a file."""
    data = hdf5_file.get("data")
    if isinstance(data, h5py.Dataset) and data.dtype.names is not None:
        parts = (data,) + ((hdf5_file["data_ext"],) if "data_ext" in hdf5_file else ())
        return {"data": parts}, False
    group = find_dataset_group(hdf5_file)
    if group and all(
        column.dtype.names is None and column.ndim >= 1 for column in group.values()
    ):
        return {"columns": (_ColumnarTable(group),)}, False
    check_n_units(hdf5_file, group, path)
    chunked = group.name != "/" or len(group) > 1
    return {key: (group[key],) for key in sorted(group)}, chunked


def _chunk_numbers(keys, key_column, dtype, path):
    """Return {chunk name: its leading integer}, for ``Catalogue.read``."""
    if key_column in (dtype.names or ()):
        raise ValueError(
            f"Cannot add column {key_column!r} to catalogue {path}:"
            + " a column of that name is already present."
        )
    matches = {key: re.match(r"\d+", key) for key in keys}
    bad = [key for key, match in matches.items() if match is None]
    if bad:
        raise ValueError(
            f"Cannot derive {key_column!r} for catalogue {path}:"
            + f" dataset name(s) {bad} do not begin with an integer."
        )
    return {key: int(match.group()) for key, match in matches.items()}


def _check_columns(dtype, columns, path, chunk=None):
    """Raise a clear error if requested columns are absent from a chunk."""
    missing = [col for col in columns if col not in (dtype.names or ())]
    if missing:
        where = f" (dataset {chunk!r})" if chunk is not None else ""
        raise KeyError(
            f"Column(s) {missing} not found in catalogue {path}{where}."
            + f" Available columns: {sorted(dtype.names or ())}"
        )


def find_dataset_group(hdf5_file):
    """Find Dataset Group.

    Descend from the root of an open HDF5 file to the single group whose
    members are the per-unit datasets (one per tile, or one per exposure).

    This makes the reader independent of how deeply the products nest that
    group: it walks down as long as the current node holds exactly one
    sub-group, and stops as soon as the members are datasets. It therefore
    reads both the nested ``patches/<campaign>/<tile-ID>`` layout (the
    "patches" key is a ShapePipe-side compatibility shim, not a concept) and
    a flat ``tiles/<tile-ID>`` or ``exposures/<exp>`` layout.

    Parameters
    ----------
    hdf5_file : h5py.File or h5py.Group
        open input file

    Returns
    -------
    h5py.Group
        group whose members are the per-unit datasets

    Raises
    ------
    ValueError
        if the file is empty, or a level holds more than one sub-group

    """
    node = hdf5_file
    while True:
        keys = list(node)
        if not keys:
            raise ValueError(
                f"No data found under {node.name!r} in {hdf5_file.file.filename}"
            )
        if all(isinstance(node[key], h5py.Dataset) for key in keys):
            return node
        if len(keys) != 1:
            raise ValueError(
                f"Expected a single container group under {node.name!r} in"
                + f" {hdf5_file.file.filename}, found {len(keys)}: {keys[:5]}"
            )
        node = node[keys[0]]


def check_n_units(hdf5_file, group, file_path):
    """Check Number of Units.

    Compare the number of datasets found against the count a ShapePipe
    product declares in a root attribute (``N_UNITS_ATTRS``: ``n_tiles`` for
    galaxy catalogues, ``n_exposures`` for star catalogues), to catch a
    catalogue truncated by an interrupted merge job or file transfer.

    A missing attribute is not an error: older products carry none.

    Parameters
    ----------
    hdf5_file : h5py.File
        open input file
    group : h5py.Group
        group holding the per-unit datasets
    file_path : str
        input file path, for the error message

    Raises
    ------
    ValueError
        if the number of datasets differs from the declared count

    """
    for attr, unit in N_UNITS_ATTRS.items():
        n_declared = hdf5_file.attrs.get(attr)
        if n_declared is None:
            continue
        n_found = len(group)
        if int(n_declared) != n_found:
            raise ValueError(
                f"Catalogue {file_path} declares {attr} = {int(n_declared)} but"
                + f" holds {n_found} {unit} dataset(s); the file is incomplete."
            )
