"""Occupied-pixel footprints of the calibrated sample (HEALPix nside 4096, RING, uint8).

    python -m sp_validation.sample.footprint <sample: release directory or .tar> \
        [--full full.fits] [--tomo tomo.fits]

``--full`` is the pixels holding any galaxy of the sample; ``--tomo`` the
pixels holding any galaxy on a tile that has at least one galaxy in bins 1-4
(TOM_BIN_ID > 0), so a tile without usable photometry leaves the tomographic
footprint whole. The sample is the release layout, its HATS catalogue at
``catalogs/calibrated``.
"""

import argparse
import glob
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import healpy as hp
import numpy as np
import pyarrow.parquet as pq
from cs_util.cat import mask_area_deg2

from .. import bundle

NSIDE = 4096


def read(path, ra, dec):
    t = pq.read_table(path, columns=[ra, dec, "TOM_BIN_ID", "TILE_ID"])
    pix = hp.ang2pix(NSIDE, t[ra].to_numpy(), t[dec].to_numpy(), lonlat=True)
    return pix, t["TOM_BIN_ID"].to_numpy(), t["TILE_ID"].to_numpy()


def write(path, pixels, sample):
    m = np.zeros(hp.nside2npix(NSIDE), np.uint8)
    m[pixels] = 1
    header = [("MASKTYPE", "OCCUPIED")] + ([("SAMPLE", sample)] if sample else [])
    hp.write_map(
        path, m, dtype=np.uint8, overwrite=True, nest=False, extra_header=header
    )
    area = mask_area_deg2(m)
    print(f"{path}: {int(m.sum())} pixels, {area:.1f} deg2")


def footprints(catalogue, full=None, tomo=None):
    """Write the footprints asked for of the HATS catalogue ``catalogue``."""
    files = sorted(glob.glob(f"{catalogue}/dataset/**/*.parquet", recursive=True))
    schema = pq.read_schema(files[0]).names
    dec = "Dec" if "Dec" in schema else "DEC"
    with ThreadPoolExecutor(32) as pool:
        parts = list(pool.map(lambda f: read(f, "RA", dec), files))
    pix, tom_bin, tile = (np.concatenate([p[i] for p in parts]) for i in range(3))
    if full:
        write(full, pix, None)
    if tomo:
        binned_tiles = np.isin(tile, np.unique(tile[tom_bin > 0]))
        write(tomo, pix[binned_tiles], "TOM_BIN_ID>0 tiles")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sample", help="release directory or .tar")
    parser.add_argument("--full", help="footprint of the whole sample")
    parser.add_argument("--tomo", help="footprint of the tiles with binned galaxies")
    args = parser.parse_args(argv)
    with bundle.reading(args.sample) as sample:
        footprints(Path(sample) / "catalogs" / "calibrated", args.full, args.tomo)


if __name__ == "__main__":
    main()
