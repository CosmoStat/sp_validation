"""bright_cirrus_map.py LIGHT_DIR TILES.txt OUT.hsp: the sky behind bright Galactic cirrus, a boolean healsparse map (nside 16384, True = masked).

Masked is where the r light between 12 arcsec (Gaussian sigma) and 6.1 arcmin (FWHM, the beam of the
SFD dust map) exceeds 50 nJy/arcsec^2, on the tiles with a mean E(B-V) above 0.05. On tiles with less
dust the light above 50 is that of very bright stars and of nearby galaxies.

LIGHT_DIR holds one TILE.npz per tile: that light (``L``, cells of 16 pixels, NaN under masked objects)
in the sky-preserving (Elixir-LSB) r tile once its objects and stars are masked, and the tile's WCS
(``header``). The scripts that make them lie beside the note unions/detection/sky-behind-bright-cirrus
in Pando. TILES.txt lists tile and E(B-V)."""

import sys
from multiprocessing import Pool
from pathlib import Path

import healsparse as hsp
import hpgeom
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

NSIDE, CUT, EBV_MIN, CELL = 16384, 50.0, 0.05, 16


def count(path):
    """Map pixels of a tile with any cell above ``CUT``: their cells, and those above."""
    with np.load(path) as tile:
        header = fits.Header.fromstring(tile["header"].item())
        light = tile["L"]
    y, x = np.indices(light.shape) * CELL + (CELL - 1) / 2
    ra, dec = WCS(header).all_pix2world(x.ravel(), y.ravel(), 0)
    pixel, at = np.unique(
        hpgeom.angle_to_pixel(NSIDE, ra % 360, dec), return_inverse=True
    )
    above = np.bincount(at, (light > CUT).ravel())
    return pixel[above > 0], np.bincount(at)[above > 0], above[above > 0]


if __name__ == "__main__":
    light_dir, tiles, out = sys.argv[1:]
    ebv = {t: float(e) for t, e, *_ in map(str.split, open(tiles))}
    paths = [p for t in ebv if (p := Path(light_dir, f"{t}.npz")).exists()]
    paths = [p for p in paths if ebv[p.stem] >= EBV_MIN]
    with Pool(4) as pool:
        pixel, n, above = map(np.concatenate, zip(*pool.map(count, paths)))
    pixel, at = np.unique(pixel, return_inverse=True)
    masked = pixel[2 * np.bincount(at, above) >= np.bincount(at, n)]
    sky = hsp.HealSparseMap.make_empty(32, NSIDE, bool, bit_packed=True)
    sky.update_values_pix(masked, True)
    sky.write(out, clobber=True)
    print(f"{len(paths)} tiles, {sky.get_valid_area(degrees=True):.2f} sq deg masked")
