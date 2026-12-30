"""Write derived HATS catalogues through LSDB, and export HATS catalogues to FITS.

Command-line FITS export (also installed as ``hats-to-fits``):

    hats-to-fits /path/to/catalogs/calibrated out.fits
    hats-to-fits calibrated out/ --columns RA,Dec,e1,e2,w_des --box 195 200 35 40
    hats-to-fits calibrated out.fits --cone 195.3 36.5 0.5 --where "SNR > 15"
    hats-to-fits comprehensive --list-columns
"""

import argparse
import re
import ssl
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent
VOS_VAULT = "https://ws-cadc.canfar.net/vault/files"
DEFAULT_VOS_ROOT = f"{VOS_VAULT}/cfis/weak_lensing/ShapePipe/v2.x/v2.0.1"


@contextmanager
def dask_client(workers=1):
    """Yield a local Dask client for ``workers > 1``, or ``None`` in-process."""
    if workers > 1:
        from dask.distributed import Client

        with Client(
            n_workers=workers, threads_per_worker=1, memory_limit=None
        ) as client:
            yield client
    else:
        yield None


def code_commit():
    """Return HEAD commit SHA, or ``None`` outside a git checkout."""
    try:
        return subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def write_hats(
    catalog,
    target,
    *,
    name=None,
    builder=None,
    properties=None,
    default_columns=None,
    overwrite=False,
    row_group_size=100_000,
    write_table_kwargs=None,
):
    """Write ``catalog`` as a bare HATS catalogue at ``target`` via LSDB."""
    target = Path(target)
    extra = {k: v for k, v in (properties or {}).items() if v is not None}
    if builder is not None:
        extra["hats_builder"] = builder
    table_kwargs = {
        "compression": "zstd",
        "compression_level": 3,
        "row_group_size": row_group_size,
        **(write_table_kwargs or {}),
    }
    catalog.write_catalog(
        target,
        catalog_name=name or target.name,
        default_columns=default_columns,
        as_collection=False,
        overwrite=overwrite,
        addl_hats_properties=extra or None,
        write_table_kwargs=table_kwargs,
        progress_bar=False,
    )


async def _cadc_client(loop=None, certfile=None, **kwargs):
    import aiohttp

    context = ssl.create_default_context()
    if certfile:
        context.load_cert_chain(certfile)
    return aiohttp.ClientSession(connector=aiohttp.TCPConnector(ssl=context), **kwargs)


def _locate(catalogue, *, root=DEFAULT_VOS_ROOT, cert=None):
    """Resolve a local HATS directory, URL, ``vos:`` URI, or release catalog name."""
    text = str(catalogue)
    if Path(text).is_dir():
        return Path(text)
    from upath import UPath

    if text.startswith("vos:"):
        url = f"{VOS_VAULT}/{text.removeprefix('vos:').lstrip('/')}"
    elif text.startswith(("http://", "https://")):
        url = text
    else:
        url = f"{root.rstrip('/')}/catalogs/{text}"
    kwargs = {"certfile": str(cert)} if cert and Path(cert).is_file() else {}
    return UPath(url, get_client=_cadc_client, client_kwargs=kwargs)


def to_fits_table(frame):
    """Convert a pandas DataFrame into a FITS-writable Astropy ``Table``.

    Missing values become NaN in float columns and FITS nulls (``MaskedColumn``)
    in integer or boolean columns. Signed 8-bit integers are widened to ``int16``
    because FITS has no signed byte type.
    """
    from astropy.table import MaskedColumn, Table

    table = Table()
    for name, series in frame.items():
        if pd.api.types.is_string_dtype(series.dtype):
            table[name] = series.fillna("").to_numpy(dtype=str)
            continue
        missing = series.isna().to_numpy(dtype=bool)
        if pd.api.types.is_bool_dtype(series.dtype):
            values = series.fillna(False).to_numpy(dtype=bool)
            table[name] = (
                MaskedColumn(values, mask=missing) if missing.any() else values
            )
            continue
        dtype = np.dtype(getattr(series.dtype, "numpy_dtype", series.dtype))
        if dtype == np.int8:
            dtype = np.dtype(np.int16)
        if dtype.kind == "f":
            table[name] = series.to_numpy(dtype=dtype, na_value=np.nan)
        elif missing.any():
            table[name] = MaskedColumn(
                series.fillna(0).to_numpy(dtype=dtype), mask=missing
            )
        else:
            table[name] = series.to_numpy(dtype=dtype)
    return table


def export_hats_to_fits(
    catalogue,
    out,
    *,
    columns=None,
    where=None,
    box=None,
    cone=None,
    max_pixels=None,
    rows_per_file=5_000_000,
    workers=4,
    root=DEFAULT_VOS_ROOT,
    cert=None,
    progress=True,
):
    """Write a HATS catalogue, or a region or column subset of it, as FITS.

    Parameters
    ----------
    catalogue : str or Path
        Local HATS directory, ``vos:`` URI, HTTPS URL, or release catalogue name
        (``calibrated``, ``comprehensive``, ``psf``, ``stars``).
    out : str or Path
        Output ``.fits`` file path (writes directly when output fits within
        ``rows_per_file``, otherwise writes numbered ``<stem>-0000.fits`` files)
        or an output directory (writes ``<name>-0000.fits``, ...).
    columns : sequence of str, optional
        Column names to write. Defaults to all columns in the catalogue.
    where : str, optional
        Pandas query expression applied pixel by pixel.
    box : tuple of 4 float, optional
        ``(ra_min, ra_max, dec_min, dec_max)`` in degrees.
    cone : tuple of 3 float, optional
        ``(ra, dec, radius_deg)`` in degrees.
    max_pixels : int, optional
        Limit export to the first ``max_pixels`` HEALPix partitions.
    rows_per_file : int
        Maximum rows per written FITS file (default 5,000,000).
    workers : int
        Number of concurrent pixel reader threads (default 4).
    root : str
        Release root URL for bare catalogue names.
    cert : str or Path, optional
        Path to CADC proxy certificate for VOSpace reads.
    progress : bool
        Print one line per written FITS file and a final summary.
    """
    import lsdb

    if box is not None and cone is not None:
        raise ValueError("pass at most one of box and cone")

    path = _locate(catalogue, root=root, cert=cert)
    opened = lsdb.open_catalog(path)
    every = list(opened.all_columns)
    selected = every if columns is None else list(columns)
    unknown = sorted(set(selected) - set(every))
    if unknown:
        raise ValueError(f"not in the catalogue: {', '.join(unknown)}")

    extra = [
        c for c in every if where and re.search(rf"\b{re.escape(c)}\b", where)
    ]
    if box is not None or cone is not None:
        info = opened.hc_structure.catalog_info
        extra.extend([info.ra_column, info.dec_column])
    read = list(dict.fromkeys([*selected, *extra]))

    cat = lsdb.open_catalog(path, columns=read)
    if box is not None:
        ra_min, ra_max, dec_min, dec_max = box
        cat = cat.box_search(ra=(ra_min, ra_max), dec=(dec_min, dec_max))
    elif cone is not None:
        ra, dec, radius_deg = cone
        cat = cat.cone_search(ra=ra, dec=dec, radius_arcsec=radius_deg * 3600.0)

    pixels = cat.get_healpix_pixels()
    if max_pixels is not None:
        pixels = pixels[:max_pixels]

    def fetch(pixel):
        frame = pd.DataFrame(cat.get_partition(pixel.order, pixel.pixel).compute())
        if where and len(frame):
            frame = frame.query(where)
        return frame[selected]

    out = Path(out)
    single_target = out.suffix.lower() in (".fits", ".fit")
    if single_target:
        out.parent.mkdir(parents=True, exist_ok=True)
    else:
        out.mkdir(parents=True, exist_ok=True)
    stem = Path(str(catalogue).rstrip("/")).name

    held, n_held, n_rows = [], 0, 0
    written = []

    def write(frame, *, final=False):
        nonlocal n_rows
        if single_target and final and not written:
            target = out
        elif single_target:
            target = out.with_name(f"{out.stem}-{len(written):04d}{out.suffix}")
        else:
            target = out / f"{stem}-{len(written):04d}.fits"
        to_fits_table(frame).write(target, overwrite=True)
        written.append(target)
        n_rows += len(frame)
        if progress:
            print(f"{target}: {len(frame):,} rows", flush=True)

    def consume(frames):
        nonlocal held, n_held
        for frame in frames:
            if not len(frame):
                continue
            held.append(frame)
            n_held += len(frame)
            while n_held >= rows_per_file:
                merged = pd.concat(held, ignore_index=True)
                write(merged.iloc[:rows_per_file], final=False)
                rest = merged.iloc[rows_per_file:]
                held = [rest] if len(rest) else []
                n_held = len(rest)

    # One batch of pixels at a time, so that memory holds at most ``2 * workers``
    # pixels beside the rows waiting for the next file.
    with ThreadPoolExecutor(workers) as pool:
        for start in range(0, len(pixels), 2 * workers):
            consume(pool.map(fetch, pixels[start : start + 2 * workers]))
    if n_held:
        write(pd.concat(held, ignore_index=True), final=True)

    if progress:
        print(f"{n_rows:,} rows from {len(pixels)} pixels in {len(written)} files")
    return {
        "files": written,
        "n_rows": n_rows,
        "n_pixels": len(pixels),
        "columns": selected,
    }


def main(argv=None):
    """CLI entry point for exporting HATS catalogues to FITS."""
    parser = argparse.ArgumentParser(
        description="Write a HATS catalogue, or a region or set of columns of it, as FITS.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "catalogue",
        help="local HATS directory, vos:/https:// URI, or release name (calibrated, comprehensive, psf, stars)",
    )
    parser.add_argument("out", nargs="?", help="output .fits file or directory")
    parser.add_argument(
        "--columns",
        help="comma-separated column names (default: all columns)",
    )
    parser.add_argument(
        "--where",
        help='row cut as a pandas query, e.g. "FLAGS <= 2 and N_EPOCH >= 2"',
    )
    parser.add_argument(
        "--box",
        type=float,
        nargs=4,
        metavar=("RA_MIN", "RA_MAX", "DEC_MIN", "DEC_MAX"),
        help="sky box in degrees",
    )
    parser.add_argument(
        "--cone",
        type=float,
        nargs=3,
        metavar=("RA", "DEC", "RADIUS_DEG"),
        help="sky cone in degrees",
    )
    parser.add_argument("--rows-per-file", type=int, default=5_000_000)
    parser.add_argument(
        "--pixels",
        type=int,
        help="read only the first N HEALPix pixels",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="pixels read concurrently (default: 4)",
    )
    parser.add_argument(
        "--root",
        default=DEFAULT_VOS_ROOT,
        help="release root URL for bare catalogue names",
    )
    parser.add_argument(
        "--cert",
        default=str(Path.home() / ".ssl/cadcproxy.pem"),
        help="CADC proxy certificate for VOSpace reads",
    )
    parser.add_argument(
        "--list-columns",
        action="store_true",
        help="print column names and exit",
    )
    args = parser.parse_args(argv)

    if args.list_columns:
        import lsdb

        path = _locate(args.catalogue, root=args.root, cert=args.cert)
        print("\n".join(lsdb.open_catalog(path).all_columns))
        return

    if not args.out:
        parser.error("give an output .fits file or directory")
    if args.box and args.cone:
        parser.error("pass at most one of --box and --cone")

    columns = (
        [c.strip() for c in args.columns.split(",") if c.strip()]
        if args.columns
        else None
    )
    try:
        export_hats_to_fits(
            args.catalogue,
            args.out,
            columns=columns,
            where=args.where,
            box=tuple(args.box) if args.box else None,
            cone=tuple(args.cone) if args.cone else None,
            max_pixels=args.pixels,
            rows_per_file=args.rows_per_file,
            workers=args.workers,
            root=args.root,
            cert=args.cert,
        )
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
