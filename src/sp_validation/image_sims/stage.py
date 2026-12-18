"""Choose a real CFIS field's tiles and stage its tiles and exposures from CADC.

Produces the ``campaign_dir`` layout expected by
``sp_validation.image_sims.generate`` (backed by ``narcissus``)::

    tiles.txt                         XXX.YYY, one per line
    tiles/CFIS.XXX.YYY.r.fits         coadd (HISTORY names its exposures)
    tiles/CFIS.XXX.YYY.r.weight.fits.fz
    exposures.txt                     the exposures the tiles coadd
    exposures/NNNNNNNp{,.weight,.flag}.fits.fz
    READY.json                        tile -> exposures, from the HISTORY cards

Run on a login node, where one CADC stream reaches ~55 MB/s; transfers from
compute nodes collapse under load. Needs a CADC proxy certificate
(``~/.ssl/cadcproxy.pem``)::

    python -m sp_validation.image_sims.stage nearest --seed 253.246 --n 25 \\
        --manifest .../MANIFEST.json FIELD
    python -m sp_validation.image_sims.stage fetch FIELD
"""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from astropy.io import fits

TILES = "vos:cfis/tiles_DR6"
EXPOSURES = {
    "": "vos:cfis/pitcairn",
    ".weight": "vos:cfis/weights",
    ".flag": "vos:cfis/flags",
}


def tile_centre(tile):
    """Return ``(RA, Dec)`` in degrees of CFIS tile ``XXX.YYY``."""
    x, y = (int(v) for v in tile.split("."))
    dec = y / 2 - 90
    return x / 2 / np.cos(np.radians(dec)), dec


def nearest(seed, n, tiles):
    """Return the ``n`` tiles of ``tiles`` nearest ``seed`` on the sky."""
    tiles = sorted(tiles)
    radec = np.radians([tile_centre(t) for t in tiles])
    xyz = np.stack(
        [
            np.cos(radec[:, 1]) * np.cos(radec[:, 0]),
            np.cos(radec[:, 1]) * np.sin(radec[:, 0]),
            np.sin(radec[:, 1]),
        ],
        axis=1,
    )
    order = np.argsort(-(xyz @ xyz[tiles.index(seed)]), kind="stable")
    return sorted(tiles[i] for i in order[:n])


def copy(source, dest, certfile):
    """Copy ``source`` to ``dest`` from CADC VOSpace unless it already exists."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size:
        return
    import vos

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    vos.Client(vospace_certfile=str(certfile)).copy(source, str(part))
    part.rename(dest)
    print(dest, flush=True)


def exposures_of(tile_image):
    """Return the sorted 7-digit exposure IDs a tile coadds from HISTORY."""
    history = fits.getheader(tile_image)["HISTORY"]
    return sorted({re.search(r"(\d{7})p\.fits", str(h)).group(1) for h in history})


def prepare_tiles(
    field,
    *,
    tiles=None,
    tiles_uri=None,
    seed=None,
    n=None,
    manifest=None,
    certfile=None,
):
    """Ensure ``field/tiles.txt`` exists from an explicit list, VOSpace URI, or seed."""
    field = Path(field)
    field.mkdir(parents=True, exist_ok=True)
    tiles_file = field / "tiles.txt"
    if tiles is not None:
        tiles_file.write_text("".join(f"{t}\n" for t in tiles))
    elif tiles_uri is not None:
        copy(tiles_uri, tiles_file, certfile)
    elif seed is not None:
        if n is None or manifest is None:
            raise ValueError("stage: --seed requires both --n and --manifest")
        with open(manifest) as fh:
            all_tiles = json.load(fh)["tiles"]
        chosen = nearest(seed, n, all_tiles)
        tiles_file.write_text("".join(f"{t}\n" for t in chosen))
    return tiles_file


def fetch(field, certfile, streams):
    """Stage all tiles listed in ``field/tiles.txt`` and their exposures.

    Writes ``READY.json`` atomically only after every tile image, exposure, and
    tile weight map has finished downloading, so an interrupted fetch never
    leaves a false completion sentinel.
    """
    field = Path(field)
    tiles = field.joinpath("tiles.txt").read_text().split()
    (field / "tiles").mkdir(exist_ok=True)
    (field / "exposures").mkdir(exist_ok=True)

    def run(jobs):
        with ThreadPoolExecutor(streams) as pool:
            list(pool.map(lambda job: copy(*job, certfile), jobs))

    run(
        [
            (f"{TILES}/CFIS.{t}.r.fits", field / "tiles" / f"CFIS.{t}.r.fits")
            for t in tiles
        ]
    )
    ready = {t: exposures_of(field / "tiles" / f"CFIS.{t}.r.fits") for t in tiles}
    exps = sorted({e for es in ready.values() for e in es})
    field.joinpath("exposures.txt").write_text("".join(f"{e}\n" for e in exps))
    run(
        [
            (
                f"{root}/{e}p{kind}.fits.fz",
                field / "exposures" / f"{e}p{kind}.fits.fz",
            )
            for e in exps
            for kind, root in EXPOSURES.items()
        ]
    )
    run(
        [
            (
                f"{TILES}/CFIS.{t}.r.weight.fits.fz",
                field / "tiles" / f"CFIS.{t}.r.weight.fits.fz",
            )
            for t in tiles
        ]
    )
    ready_path = field / "READY.json"
    ready_part = field / "READY.json.part"
    ready_part.write_text(json.dumps({"tiles": ready}, indent=1))
    ready_part.replace(ready_path)
    print(f"{len(tiles)} tiles, {len(exps)} exposures staged in {field}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="step", required=True)
    near = sub.add_parser("nearest", help="choose the field's tiles")
    near.add_argument("field")
    near.add_argument("--seed", required=True, help="seed tile, XXX.YYY")
    near.add_argument("--n", type=int, required=True)
    near.add_argument(
        "--manifest",
        required=True,
        help="a v2 run manifest (JSON with a `tiles` list)",
    )
    get = sub.add_parser("fetch", help="stage the field's tiles and exposures")
    get.add_argument("field")
    get.add_argument(
        "--tiles", nargs="+", help="explicit tile IDs to write to tiles.txt"
    )
    get.add_argument("--tiles-uri", help="VOSpace URI of tiles.txt to fetch first")
    get.add_argument("--seed", help="seed tile (XXX.YYY) for nearest selection")
    get.add_argument("--n", type=int, help="number of nearest tiles (with --seed)")
    get.add_argument("--manifest", help="v2 run manifest JSON (with --seed)")
    get.add_argument("--certfile", default=str(Path.home() / ".ssl" / "cadcproxy.pem"))
    get.add_argument("--streams", type=int, default=4)
    args = parser.parse_args(argv)

    if args.step == "nearest":
        prepare_tiles(args.field, seed=args.seed, n=args.n, manifest=args.manifest)
        tiles = Path(args.field, "tiles.txt").read_text().split()
        print(f"{len(tiles)} tiles around {args.seed} in {args.field}/tiles.txt")
    else:
        prepare_tiles(
            args.field,
            tiles=args.tiles,
            tiles_uri=args.tiles_uri,
            seed=args.seed,
            n=args.n,
            manifest=args.manifest,
            certfile=args.certfile,
        )
        fetch(args.field, args.certfile, args.streams)


if __name__ == "__main__":
    main()
