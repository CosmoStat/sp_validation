"""Bring in a product that is given to the analysis, and record what arrived.

A delivered product (a ShapePipe snapshot, PhotoPipe's photometry, a mask
ladder) is too large, or has too many files, to commit with the analysis. Its
ASTRA output is therefore this manifest: the product's source and version, and
the size and SHA-256 of every file. It names no machine-local path, so the same
bytes give the same manifest everywhere; a recipe that reads the product takes
the manifest as its input and finds the product with :func:`located`.

``source`` is written as in ``config/data_roots.yaml`` (``${unions_data}/...``)
and resolved by :mod:`sp_validation.data_roots`, which fetches a ``vos:`` path
into the local cache. That cache is not refreshed, so for a ``vos:`` product
pass ``--md5sums``: the checksum list is fetched afresh every time, and a file
the list names under the product that is missing or differs (a stale cached
copy included) is an error.

    python -m sp_validation.fetch '${unions_v2}/v2.0.0/nz' --version v2.0.0 \
        --md5sums '${unions_v2}/v2.0.0/MD5SUMS' --out nz.json

A product of a release that an ASTRA universe chooses is named by its path
inside the release; the options a recipe selects (``--options``,
``--select``) give the ``release`` (``root`` and ``version``), whose
``MD5SUMS`` it is checked against:

    python -m sp_validation.fetch catalogs/stars --options options.yaml \
        --select psf_ccd_cut=any_used_epoch --out stars.json
"""

import argparse
import hashlib
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sp_validation import astra_options, data_roots

CHUNK = 1 << 24


def digest(path):
    """SHA-256 and MD5 of a file, read once."""
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(CHUNK):
            sha.update(block)
            md5.update(block)
    return sha.hexdigest(), md5.hexdigest()


def read_md5sums(path):
    """``relative path -> md5`` from an ``md5sum``-format list."""
    table = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            md5, name = line.split(maxsplit=1)
            table[name.lstrip("*").removeprefix("./")] = md5
    return table


def manifest(source, version, md5sums=None):
    """The manifest of ``source``: its source, version, and every file's size and hash."""
    root = Path(data_roots.local(data_roots.expand(source)))
    files = (
        sorted(p for p in root.rglob("*") if p.is_file()) if root.is_dir() else [root]
    )
    entries, md5_of = {}, {}
    # One file per thread (hashlib releases the GIL), as many as the recipe's CPUs.
    with ThreadPoolExecutor(int(os.environ.get("OMP_NUM_THREADS", 1))) as pool:
        digests = pool.map(digest, files)
    for path, (sha, md5) in zip(files, digests):
        name = path.relative_to(root).as_posix() if root.is_dir() else path.name
        entries[name] = {"size": path.stat().st_size, "sha256": sha}
        md5_of[name] = md5
    if md5sums:
        md5sums = data_roots.expand(md5sums)
        if md5sums.startswith(data_roots.VOS):
            cached = data_roots.CACHE / md5sums.removeprefix(data_roots.VOS).strip("/")
            cached.unlink(missing_ok=True)
        listed = Path(data_roots.local(md5sums))
        prefix = root.relative_to(listed.parent).as_posix()
        under = "" if prefix == "." else prefix + "/"
        expected = {
            Path(name).name if not root.is_dir() else name.removeprefix(under): md5
            for name, md5 in read_md5sums(listed).items()
            if name == prefix or name.startswith(under)
        }
        missing = sorted(set(expected) - set(md5_of))
        wrong = sorted(n for n, m in expected.items() if n in md5_of and md5_of[n] != m)
        if missing or wrong:
            raise SystemExit(
                f"{source} does not match {md5sums}: "
                f"{len(missing)} missing {missing[:5]}, {len(wrong)} differ {wrong[:5]}"
            )
    return {"source": source, "version": version, "files": entries}


def located(manifest_path):
    """The local path of the product a manifest records: its ``source``,
    resolved on this machine by :mod:`sp_validation.data_roots`."""
    source = json.loads(Path(manifest_path).read_text())["source"]
    return data_roots.local(data_roots.expand(source))


def product(path):
    """The local path of a product named on a command line: the product a
    manifest records (a ``.json`` file), or a data-root path. A blind record
    (``<name>.blind.json``) is itself a product, never a manifest."""
    name = str(path)
    if name.endswith(".json") and not name.endswith(".blind.json"):
        return located(path)
    return data_roots.local(data_roots.expand(name))


def selections(items):
    """``{decision: option}`` from ``DECISION=OPTION`` command-line items."""
    return dict(item.split("=", 1) for item in items)


def prebuilt(options, selected):
    """The local root of the release the selected options read already built
    (their ``release``, when they mark it ``prebuilt``), or ``None``."""
    settings = astra_options.settings(options, selected) if options else {}
    if not settings.get("prebuilt"):
        return None
    return Path(data_roots.local(data_roots.expand(settings["release"]["root"])))


def copy_members(root, members, output):
    """Copy the directories ``members`` of the release at ``root`` into ``output``."""
    for member in members:
        shutil.copytree(Path(root) / member, Path(output) / member, dirs_exist_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "source", help="data-root path of the product, or its path in the release"
    )
    parser.add_argument("--version", help="the product's version")
    parser.add_argument("--md5sums", help="data-root path of an md5sum list to check")
    parser.add_argument("--options", help="an options.yaml giving the release")
    parser.add_argument(
        "--select",
        action="append",
        default=[],
        metavar="DECISION=OPTION",
        help="a decision's selected option (repeat)",
    )
    parser.add_argument("--out", required=True, help="where to write the manifest")
    args = parser.parse_args(argv)
    source, version, md5sums = args.source, args.version, args.md5sums
    if args.options:
        release = astra_options.settings(args.options, selections(args.select))[
            "release"
        ]
        source = f"{release['root']}/{args.source}"
        version, md5sums = release["version"], f"{release['root']}/MD5SUMS"
    record = manifest(source, version, md5sums)
    Path(args.out).write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
