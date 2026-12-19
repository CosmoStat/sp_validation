"""A directory product as one file, for runners that record one file per result.

Lightcone records each result as one file, so a product that is a directory
(a HATS catalogue, the n(z) calibration's arrays) is written as an
uncompressed tar; Snakemake keeps the directory. An entry point takes either:
:func:`writing` gives it a directory to write into and :func:`reading` a
directory to read from, and a path ending ``.tar`` is packed or unpacked
around it. The tar carries no times or owners, so the same files make the
same bytes.

    python -m sp_validation.bundle <product.tar> <member> <out>

copies one member of a packed product to ``out``.
"""

import argparse
import shutil
import tarfile
import tempfile
from contextlib import contextmanager
from pathlib import Path


def packed(path):
    """Whether ``path`` names a packed product."""
    return Path(path).suffix == ".tar"


def _normalised(info):
    info.mtime = 0
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info


@contextmanager
def writing(path):
    """The directory to write the product ``path`` into; packed on exit when
    ``path`` ends ``.tar``."""
    path = Path(path)
    if not packed(path):
        path.mkdir(parents=True, exist_ok=True)
        yield path
        return
    with tempfile.TemporaryDirectory(prefix="bundle-") as tmp:
        yield Path(tmp)
        with tarfile.open(path, "w") as tar:
            tar.add(tmp, arcname=".", filter=_normalised)


@contextmanager
def reading(path, members=None):
    """The directory holding the product ``path``, unpacked into a temporary
    directory while in use when ``path`` ends ``.tar``: all of it, or only
    the files ``members`` names (paths inside the product)."""
    path = Path(path)
    if not packed(path):
        yield path
        return
    with tempfile.TemporaryDirectory(prefix="bundle-") as tmp:
        with tarfile.open(path) as tar:
            chosen = None
            if members is not None:
                chosen = [tar.getmember(f"./{Path(m).as_posix()}") for m in members]
            tar.extractall(tmp, members=chosen, filter="data")
        yield Path(tmp)


def unpack_into(path, directory):
    """Copy the product ``path`` (packed or not) into ``directory``."""
    if packed(path):
        with tarfile.open(path) as tar:
            tar.extractall(directory, filter="data")
    else:
        shutil.copytree(path, directory, dirs_exist_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("product", help="a directory product or its .tar")
    parser.add_argument("member", help="path of a file inside the product")
    parser.add_argument("out", help="where to copy it")
    args = parser.parse_args(argv)
    with reading(args.product, members=[args.member]) as product:
        shutil.copyfile(product / args.member, args.out)


if __name__ == "__main__":
    main()
