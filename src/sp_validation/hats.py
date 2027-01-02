"""Write derived HATS catalogues through LSDB."""

import subprocess
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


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
