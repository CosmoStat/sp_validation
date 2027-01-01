"""bright_star_circles.py TILES.txt CATALOGUES MASK_4.hsp MASK_8.hsp: add to
config/calibration/bright_stars_dr6.csv the stars and nearby galaxies that its header calls for
on the tiles listed and that it lacks. Rows that exist stay as they are.

CATALOGUES is a directory with five tables:

  gaia_dr3.csv  ESA's archive: SELECT source_id, ra, dec, pmra, pmdec, phot_g_mean_mag
                FROM gaiadr3.gaia_source WHERE phot_g_mean_mag < 8.05 AND dec > -9
  hip.tsv       VizieR I/239/hip_main: HIP,Vmag,B-V,RAICRS,DEICRS,pmRA,pmDE
  bsc.tsv       VizieR V/50/catalog: HR,Name,Vmag,B-V,_RAJ2000,_DEJ2000,pmRA,pmDE
  SGA-2020.fits Siena Galaxy Atlas (Moustakas et al. 2023), from
                portal.nersc.gov/project/cosmo/data/sga/2020
  rc3.tsv       VizieR VII/155/rc3: name,altname,D25,_RAJ2000,_DEJ2000
"""

import sys
from pathlib import Path

import hpgeom
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.spatial import cKDTree

from sp_validation import circles, masks

EPOCH = 2020.0
SAME = 30 / 3600  # degrees within which stars of two tables, alike to 3 mag, are one
DIAMETER = 1.0  # arcmin, from which on a galaxy is masked
OPEN = 0.1  # share of its ellipse that the masks may leave


def radius(g):
    """Circle radius (arcmin) of a star of magnitude ``g``."""
    r = np.maximum(10 ** (1.10 - 0.10 * g), 10 ** (1.38 - 0.145 * g))
    r = np.where(g < 5, np.maximum(r, 30 * 0.15 ** ((g - 2.5) / 2.5)), r)
    return np.clip(r, 1.5, 30)


def neighbors(a, b, degrees):
    """For each row of ``a``, the indices of the rows of ``b`` within ``degrees``."""
    chord = 2 * np.sin(np.radians(degrees) / 2)
    tree = cKDTree(circles._unit_xyz(b.ra, b.dec))
    return tree.query_ball_point(circles._unit_xyz(a.ra, a.dec), chord)


def missing(a, b):
    """The stars of ``a`` that ``b`` lacks."""
    g = b.g_mag.to_numpy()
    known = [(abs(g[j] - m) < 3).any() for j, m in zip(neighbors(a, b, SAME), a.g_mag)]
    return a[~np.array(known)]


def vizier(path):
    rows = pd.read_csv(path, sep="\t", comment="#", dtype=str, keep_default_na=False)
    return rows.iloc[2:].apply(lambda c: c.str.strip()).apply(numbers_or_text)


def numbers_or_text(column):
    numbers = pd.to_numeric(column, errors="coerce")
    return numbers if numbers[column != ""].notna().all() else column


def table(name, ra, dec, pmra, pmdec, g, epoch):
    """Stars at EPOCH; proper motions in mas a year."""
    ra, dec, pmra, pmdec, g = (c.to_numpy(float) for c in (ra, dec, pmra, pmdec, g))
    years = (EPOCH - epoch) / 3.6e6
    ra = (ra + np.nan_to_num(pmra) * years / np.cos(np.radians(dec))) % 360
    dec = dec + np.nan_to_num(pmdec) * years
    return pd.DataFrame(dict(ra=ra, dec=dec, g_mag=g, name=list(name))).dropna()


def g_of(t):
    """G from V and B-V (Riello et al. 2021, table C.2)."""
    c = t["B-V"].fillna(0.6).clip(-0.5, 2.5)
    return t.Vmag - 0.02704 + 0.01424 * c - 0.2156 * c**2 + 0.01426 * c**3


def stars(folder):
    """Gaia's stars, and those of Hipparcos (V < 8), then of the Yale catalogue
    (V < 5.5), that it lacks."""
    gaia = pd.read_csv(folder / "gaia_dr3.csv")
    hip, bsc = vizier(folder / "hip.tsv"), vizier(folder / "bsc.tsv")
    hip, bsc = hip[hip.Vmag < 8], bsc[bsc.Vmag < 5.5]
    out = table(
        "DR3_" + gaia.source_id.astype(str),
        *(gaia[k] for k in ("ra", "dec", "pmra", "pmdec", "phot_g_mean_mag")),
        2016.0,
    )
    position = (hip[k] for k in ("RAICRS", "DEICRS", "pmRA", "pmDE"))
    more = table("HIP" + hip.HIP.astype(str), *position, g_of(hip), 1991.25)
    out = pd.concat([out, missing(more, out)], ignore_index=True)
    name = bsc.Name.where(bsc.Name != "", "HR" + bsc.HR.astype(str))
    motion = (bsc[k] * 1000 for k in ("pmRA", "pmDE"))
    more = table(name, bsc._RAJ2000, bsc._DEJ2000, *motion, g_of(bsc), 2000.0)
    return pd.concat([out, missing(more, out)], ignore_index=True)


def tile_centers(path):
    names = [t.split()[0] for t in Path(path).read_text().splitlines() if t[:1] != "#"]
    x, y = np.array([t.split(".") for t in names], int).T
    dec = y / 2 - 90
    return pd.DataFrame(dict(ra=x / 2 / np.cos(np.radians(dec)), dec=dec))


def reaches(table, tiles):
    """Whether the circle of each row covers a part of a tile (half a degree wide)."""
    out = []
    for q, j in zip(table.itertuples(), neighbors(table, tiles, 1.0)):
        t = tiles.iloc[j]
        x = ((q.ra - t.ra + 180) % 360 - 180) * np.cos(np.radians(q.dec))
        beyond = [(abs(d) - 0.25).clip(0) for d in (x, q.dec - t.dec)]
        out.append(bool((np.hypot(*beyond) < q.radius_arcmin / 60).any()))
    return np.array(out)


def bare(table, mask):
    """Whether the mask leaves out a row's center or half of the ring 0.25' around it."""
    t = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    ra, dec = (table[k].to_numpy()[:, None] for k in ("ra", "dec"))
    ring_ra = (ra + 0.25 / 60 * np.cos(t) / np.cos(np.radians(dec))) % 360
    ring = masks.on_map(mask, ring_ra.ravel(), (dec + 0.25 / 60 * np.sin(t)).ravel())
    covered = ring.reshape(ring_ra.shape).mean(1) > 0.5
    return ~covered | ~masks.on_map(mask, ra.ravel(), dec.ravel())


def galaxies(folder):
    """Galaxies above ``DIAMETER``: the Siena Galaxy Atlas with their ellipses at
    26 mag/arcsec2 in r, and the RC3 with circles of D25 on sky that the atlas lacks."""
    with fits.open(folder / "SGA-2020.fits") as f:
        t = next(h.data for h in f[1:] if "D26" in h.columns.names)
        size = np.where(t["D26"] > 0, t["D26"], t["D25_LEDA"])
        numbers = (t["RA"], t["DEC"], size, t["BA"], t["PA"])
        columns = zip(("ra", "dec", "diameter", "ba", "pa"), numbers)
        atlas = pd.DataFrame({k: np.array(v, float) for k, v in columns})
        atlas["name"] = np.char.strip(t["GALAXY"].astype(str))
    rc3 = vizier(folder / "rc3.tsv")
    more = pd.DataFrame(
        dict(
            ra=rc3._RAJ2000,
            dec=rc3._DEJ2000,
            diameter=10**rc3.D25 / 10,
            ba=1.0,
            pa=0.0,
            name=rc3.name.where(rc3.name != "", rc3.altname),
        )
    )
    more = more[[not j for j in neighbors(more, atlas, 1.0)]]
    out = pd.concat([atlas, more], ignore_index=True)
    return out[out.diameter >= DIAMETER]


def open_share(table, mask, listed, points=100):
    """Share of each galaxy's ellipse that neither the mask nor a listed circle covers."""
    i = np.arange(points)
    r, turn = np.sqrt((i + 0.5) / points), i * np.pi * (3 - 5**0.5)
    share = np.zeros(len(table))
    order = np.argsort(hpgeom.angle_to_pixel(128, table.ra, table.dec))
    for part in np.array_split(order, len(order) // 100 + 1):
        t = table.iloc[part]
        ra, dec, half, ba, pa = (
            t[k].to_numpy()[:, None] for k in ("ra", "dec", "diameter", "ba", "pa")
        )
        half, pa = half / 120, np.radians(pa)
        along, across = half * r * np.cos(turn), half * ba * r * np.sin(turn)
        east = along * np.sin(pa) - across * np.cos(pa)
        north = along * np.cos(pa) + across * np.sin(pa)
        ra = ((ra + east / np.cos(np.radians(dec))) % 360).ravel()
        dec = (dec + north).ravel()
        covered = masks.on_map(mask, ra, dec) | circles.inside(ra, dec, listed)
        share[part] = 1 - covered.reshape(-1, points).mean(1)
    return share


if __name__ == "__main__":
    tiles, folder, mask_4, mask_8 = sys.argv[1:]
    tiles, folder = tile_centers(tiles), Path(folder)
    path = circles.ROOT / circles.BRIGHT_STARS_DR6
    header = [t for t in path.read_text().splitlines(True) if t[0] == "#"]
    listed = pd.read_csv(path, comment="#", dtype=str, keep_default_na=False)
    numbers = pd.read_csv(path, comment="#")

    new = stars(folder)
    new = new[new.g_mag < 8]
    new["radius_arcmin"] = radius(new.g_mag.to_numpy())
    new = missing(new[reaches(new, tiles)], numbers[numbers.g_mag < 8])
    new["reason"] = np.where(new.g_mag < 6.5, "bright_star", "bright_star_unmasked_dr6")
    new = new[(new.g_mag < 6.5) | bare(new, mask_4)]

    large = galaxies(folder)
    large = large.assign(radius_arcmin=large.diameter / 2, reason="nearby_galaxy")
    large = large[large.radius_arcmin < 30]
    large = large[reaches(large, tiles)]
    listed_circles = circles.read(circles.BRIGHT_STARS_DR6)
    large = large[open_share(large, mask_8, listed_circles) > OPEN]

    new = pd.concat([new, large])
    print(new.groupby("reason").size().to_string())
    text = new[["reason", "name"]].copy()
    for column, form in (("ra", "%.6f"), ("dec", "%.6f"), ("radius_arcmin", "%.2f")):
        text[column] = new[column].map(lambda v, form=form: form % v)
    text["g_mag"] = new.g_mag.map(lambda v: "" if np.isnan(v) else f"{v:.2f}")
    rows = pd.concat([listed, text[listed.columns]])
    place = rows.reason.map({r: k for k, r in enumerate(listed.reason.unique())})
    order = np.lexsort((pd.to_numeric(rows.g_mag), place))
    path.write_text(
        "".join(header) + rows.iloc[order].to_csv(index=False, lineterminator="\n")
    )
