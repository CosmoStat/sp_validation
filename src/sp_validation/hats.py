"""Write derived HATS catalogues through LSDB.

Every HATS catalogue ``sp_validation`` writes goes through :func:`write_hats`,
which delegates partitioning metadata, ``hats.properties``,
``partition_info.csv``, Parquet ``_metadata``/``_common_metadata`` and
``skymap.fits`` to :meth:`lsdb.Catalog.write_catalog`.
"""

from contextlib import contextmanager
from pathlib import Path
import subprocess

from dask.distributed import Client

ROOT = Path(__file__).resolve().parents[2]


@contextmanager
def dask_client(workers=1):
    """Yield a local Dask client for ``workers > 1``, or ``None`` for in-process runs."""
    if workers > 1:
        with Client(
            n_workers=workers, threads_per_worker=1, memory_limit=None
        ) as client:
            yield client
    else:
        yield None


def code_commit():
    """Return the repository HEAD commit SHA, or ``None`` outside a git checkout."""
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
    """Write ``catalog`` as a bare HATS catalogue at ``target`` via LSDB.

    Parameters
    ----------
    catalog : lsdb.Catalog
        Lazy or in-memory LSDB catalogue to write.
    target : path-like
        Output HATS catalogue directory.
    name : str, optional
        Catalogue name recorded in ``hats.properties`` (default: ``target``'s name).
    builder : str, optional
        Builder string written to ``hats_builder``.
    properties : dict, optional
        Extra properties written into ``hats.properties`` (snapshot record,
        ``code_commit``, ``calibration``, coordinate column renames, ...).
    default_columns : list of str, optional
        Default columns recorded in ``hats.properties`` (``None`` clears them).
    overwrite : bool, optional
        Overwrite an existing directory at ``target`` when True.
    row_group_size : int, optional
        Parquet row-group size passed to ``pyarrow.parquet.write_table``.
    write_table_kwargs : dict, optional
        Additional keyword arguments forwarded to ``pyarrow.parquet.write_table``.
    """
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
