"""star_light_map.py GAIA.h5 OUT.hsp: the sky within 4.5 arcsec of Gaia's stars of 14 < G < 19.5, a boolean healsparse map (nside 131072, True = masked).

Subaru g and z stars shine beyond the PSF of their coadds, and a search in g or z finds the
rest as galaxies out to 4.5 arcsec. Of the brighter stars DR6's MASK_4_Stars covers 99.7% at
G = 14 to 15, 98% at 15 to 16 and 85% at 17.25 to 17.5. GAIA.h5 is ShapePipe's survey-wide
table (gaia_dr4_unions.h5)."""

import sys

import h5py
import healsparse as hsp
import hpgeom
import numpy as np

NSIDE, RADIUS, G_MIN, G_MAX = 131072, 4.5, 14, 19.5
STEP = 0.4  # arcsec between the points that fill a circle; a map pixel is 1.6 wide

if __name__ == "__main__":
    gaia, out = sys.argv[1:]
    with h5py.File(gaia) as f:
        g = f["phot_g_mean_mag"][:]
        on = (g > G_MIN) & (g < G_MAX)
        ra, dec = f["ra"][:][on], f["dec"][:][on]
    at = np.arange(-RADIUS, RADIUS + STEP / 2, STEP)
    x, y = (a.ravel() / 3600 for a in np.meshgrid(at, at))
    inside = np.hypot(x, y) * 3600 <= RADIUS
    x, y = x[inside], y[inside]
    mask = hsp.HealSparseMap.make_empty(128, NSIDE, bool, bit_packed=True)
    for k in range(0, len(ra), 100_000):
        a, d = ra[k : k + 100_000, None], dec[k : k + 100_000, None]
        pixels = hpgeom.angle_to_pixel(
            NSIDE, (a + x / np.cos(np.radians(d))) % 360, d + y, lonlat=True
        )
        mask.update_values_pix(np.unique(pixels), True)
    mask.write(out, clobber=True)
    print(f"{len(ra)} stars, {mask.get_valid_area():.1f} sq deg masked")
