"""Checks of the detection behind a ShapePipe catalogue, tile by tile.

For catalogues whose galaxies are detected on each metacal image. The checks
ask whether every tile is whole, whether each galaxy is there once, whether
anything but the sky decides which rows exist, and whether the rows are
galaxies. They use counts, positions and mean shapes, never a shear
correlation, so they need no blinding.

::

    python -m sp_validation.detection_checks tiles OUT INPUTS.yaml ROOT [ROOT ...]
    python -m sp_validation.detection_checks page OUT PAGE [--reference PAGE/checks.json]

``tiles`` reduces every ``final_cat-<tile>.hdf5`` below the ROOTs to
``OUT/<tile>.npz``, skipping those done, and can run while tiles still arrive.
The photometry of its rows is in the catalogue, or, in runs of ShapePipe's tag
``survey-1``, in ``aperture_phot-<tile>.parquet`` beside it.
``page`` adds the tiles up and writes ``checks.md``, ``checks.json``,
``checks.png`` and ``odd.csv`` (positions of what to look at) into PAGE.
Checks against another run read that run's ``checks.json``.

INPUTS.yaml names, with ``{tile}`` standing for a tile's ID:

``selection``
    the mask config of the sample, relative to the repository root;
``masks``
    the sky map (True = masked) of each ``MASK_`` column of the catalogue that
    the selection cuts on. A cut on a mask that the catalogue lacks reads the
    selection's own map. Rows and sky are masked from the same maps;
``stars``
    per tile, an ``.npz`` with ``ra``, ``dec``, ``mag`` of the stars in and
    around it;
``previous``
    per tile, an ``.npz`` with ``ra``, ``dec``, ``w`` of an earlier catalogue's
    galaxies on the sky the tile owns.

A row's sky, masks and photometry are read at the row's own position. Slices
are in the r magnitude that the fit gives the row on the image in question.

A tile owns the same fixed cell of the sky for its rows, its area and its stars
(:func:`sp_validation.sample.pipeline.primary_mask`), whichever tiles exist.

Positions are in arcsec from the tile's center on the tangent plane, ``u`` to
the west and ``v`` to the north, the frame of ngmix's ``g1`` and ``g2``.
"""

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import hpgeom
import numpy as np
import pyarrow.parquet as pq
import yaml
from scipy import ndimage
from scipy.spatial import cKDTree

from . import circles, masks, polygons, response, seen_only_in_r
from .data_roots import load_yaml
from .hats import ROOT
from .nz import inputs as nz_inputs
from .sample import pipeline

ARCSEC = 206264.806
TILE_HALF = 5000 * 0.18576  # half a tile's side
CELL_HALF = 900.0  # half the side of the sky a tile owns
STEP = 0.01  # metacal shear
GRID = 4.0  # spacing of the points that measure area
EXPECTED = 14.0  # a circle where the tile's density predicts this many rows, and
# none is there, is a hole: about 20 arcsec in radius on a tile of usual depth
TWICE = 0.8  # two rows closer than this are one galaxy. ShapePipe drops the later
# of two within 0.5 arcsec, so what is left lies beyond
SAME = 0.5  # one galaxy in two tiles
LOST = 1.0  # an earlier galaxy without a row this close is lost
STRIP = 45.0  # rows this near the border of the owned sky are kept for the overlaps
EDGE = 10.0  # rows this near a tile's edge are not compared
OVERLAP_SNR = 10.0
NEIGHBOR = 2.0  # two tiles may divide a closer pair differently, because each has
# its own coadds
PAIR_EDGES = np.array([1.0, 1.5, 2.0, 3.0])
MAG_EDGES = (22.0, 23.0, 24.0)
GROUPS = ("r < 22", "22 to 23", "23 to 24", "r > 24")
CELL = 26.928  # side of the cells ShapePipe searches one by one, one of them
# centered on the tile
BORDER = 1.0  # rows this near a cell's border are compared with the others
FITTED = dict(r="NGMIX_SNR_R", g="NGMIX_SNR_G", z="NGMIX_SNR_Z")  # S/N by band
UNSEEN = 2.0  # a band whose S/N is below this doesn't see a row
ELONGATED = 0.6  # |g| of a trail, a bleeding column or a cosmic ray
STAR_MAG = np.array([0.0, 11.0, 14.0, 16.0, 18.0])
STAR_RADII = np.array([2.0, 4.0, 7.0, 12.0, 20.0, 40.0, 80.0, 160.0])
BESIDE = 6.0  # half width (arcsec) of the strips along the chip columns and rows
ONE_BAND = 0.9  # above this share of the fit's squared S/N, one band makes the shape
ASTEROIDS = ("g", "z")  # the bands that hold an object elsewhere than r does
ECLIPTIC = 20.0  # degrees from the ecliptic, within which asteroids are common
NEVER_FITTED = (
    "NGMIX_N_EPOCH",
    "NGMIX_G1_PSF_ORIG_NOSHEAR",
    "NGMIX_G2_PSF_ORIG_NOSHEAR",
)


# Geometry


def center(tile):
    """RA and Dec of a tile's center in degrees."""
    x, y = (int(n) for n in tile.split("."))
    dec = y / 2 - 90
    return x / 2 / np.cos(np.radians(dec)), dec


def to_plane(tile, ra, dec):
    """``(n, 2)`` tangent-plane positions (u west, v north) in arcsec."""
    ra0, dec0 = np.radians(center(tile))
    ra, dec = (
        np.radians(np.asarray(ra, float)) - ra0,
        np.radians(np.asarray(dec, float)),
    )
    s, c, s0, c0 = np.sin(dec), np.cos(dec), np.sin(dec0), np.cos(dec0)
    depth = s0 * s + c0 * c * np.cos(ra)
    u, v = -c * np.sin(ra) / depth, (c0 * s - s0 * c * np.cos(ra)) / depth
    return np.column_stack([u, v]) * ARCSEC


def to_sky(tile, p):
    """RA and Dec in degrees of tangent-plane positions."""
    ra0, dec0 = np.radians(center(tile))
    x, y = -p[:, 0] / ARCSEC, p[:, 1] / ARCSEC
    depth = np.cos(dec0) - y * np.sin(dec0)
    ra = ra0 + np.arctan2(x, depth)
    dec = np.arctan2(np.sin(dec0) + y * np.cos(dec0), np.hypot(x, depth))
    return np.degrees(ra) % 360, np.degrees(dec)


def ecliptic(ra, dec):
    """Ecliptic latitude in degrees, and cos and sin of twice the direction along
    the ecliptic, in the frame of ngmix's ``g1`` and ``g2``."""
    ra, dec, tilt = np.radians(ra), np.radians(dec), np.radians(23.4393)
    latitude = np.degrees(
        np.arcsin(np.sin(dec) * np.cos(tilt) - np.cos(dec) * np.sin(tilt) * np.sin(ra))
    )
    # west and north toward the pole of the ecliptic, at right ascension 270 deg
    west = np.sin(tilt) * np.cos(ra)
    north = np.cos(tilt) * np.cos(dec) + np.sin(tilt) * np.sin(dec) * np.sin(ra)
    c, s = spin2(np.column_stack([west, north]))
    return latitude, -c, -s


def ecliptic_latitude(tile):
    """Degrees. Asteroids, and what is lost with them, follow it."""
    return ecliptic(*np.transpose([center(tile)]))[0][0]


def spin2(d):
    """cos and sin of twice the direction of the vectors ``d``."""
    r2 = (d**2).sum(1)
    return (d[:, 0] ** 2 - d[:, 1] ** 2) / r2, 2 * d[:, 0] * d[:, 1] / r2


def owned(tile, ra, dec):
    """Whether positions lie on the sky ``tile`` owns."""
    return pipeline.primary_mask(np.full(len(ra), float(tile)), ra, dec)


def masked(maps, ra, dec, circle_lists=None, polygon_lists=None):
    """Whether any of the maps, circle lists, or polygon lists masks each position."""
    out = np.zeros(len(ra), bool)
    for source in maps.values():
        out |= masks.on_map(source, ra, dec)
    for path in (circle_lists or {}).values():
        out |= circles.inside(ra, dec, circles.read(path))
    for path in (polygon_lists or {}).values():
        out |= polygons.inside(ra, dec, polygons.read(path))
    return out


# One tile


def whole(path):
    """The HDF5 file at `path`, read into memory at once: a catalogue's 480 columns
    lie in thousands of small chunks, which a busy network disk serves one by one."""
    return h5py.File(path, "r", driver="core", backing_store=False)


def read_rows(path, selection):
    """Columns of one ``final_cat``: those the selection reads and those used here."""
    images = [response.SUFFIX[b] for b in response.BRANCHES]
    with whole(path) as f:
        names = set(pipeline.source_columns(selection, set(f))) & set(f)
        names |= {
            f"NGMIX_{c}_{i}" for c in ("RA", "DEC", "DETECTED", "FLUX") for i in images
        }
        names |= {"NGMIX_SLOT", "NGMIX_T_PSF_ORIG_NOSHEAR"}
        names |= {f"{c}_NOSHEAR" for c in FITTED.values()} & set(f)
        names |= {"OBJECT_ID", "Z_PHOT_NOSHEAR"} & set(f)
        data = {name: f[name][()] for name in names}
    nz_inputs.ensure_photometry_of_each_image(data, path)
    return data


def passes(data, selection, maps):
    """For each row ``(own, pre, fit, clear)``: on the sky the tile owns;
    passing every cut but that one; passing those that don't ask for a fit;
    and outside the masks.

    The ``MASK_`` columns are read from ``maps``.
    """
    data = {k: v for k, v in data.items() if k not in maps}
    selection = dict(selection, maps=maps)
    columns = pipeline.with_derived(data, ())
    pre, fit = np.ones((2, len(data["NUMBER"])), bool)
    for cut in masks.catalogue_cuts(selection):
        if cut["col_name"] == "overlap" or cut["col_name"] in maps:
            continue
        one = dict(selection, dat=[cut])
        ok = np.asarray(masks.get_masks_from_config(one, columns)[0][0]._mask, bool)
        pre &= ok
        if cut["col_name"] not in NEVER_FITTED:
            fit &= ok
    clear = ~masked(maps, columns["RA"], columns["Dec"])
    return columns["overlap"], pre & clear, fit & clear, clear


def only_in_r(path):
    """Whether each row of the catalogue `path`, by its own photometry on the
    unsheared image, is seen in r alone (:mod:`sp_validation.seen_only_in_r`)."""
    names = [
        f"FLUX{x}_AP_{b}_NOSHEAR" for b in seen_only_in_r.BANDS for x in ("", "ERR")
    ]
    with whole(path) as f:
        if names[0] in f:
            d = {n: f[n][()] for n in names}
        else:
            beside = path.name.replace("final_cat", "aperture_phot")
            table = pq.read_table(
                path.with_name(beside).with_suffix(".parquet"), columns=names
            )
            d = {n: c.to_numpy() for n, c in zip(names, table)}
    own = {n.replace("_AP_", "_SW_").removesuffix("_NOSHEAR"): v for n, v in d.items()}
    own |= {f"OK_{b}": np.isfinite(own[f"FLUX_SW_{b}"]) for b in seen_only_in_r.BANDS}
    return seen_only_in_r.flag(own)


def by_one_band(data):
    """``(band, row)``: whether each band of :data:`FITTED` is the only one that
    sees a row.

    Trails, cosmic rays and bleeding columns are in the image of one band, and a
    search in every fitted band takes them for galaxies. Faint galaxies are seen
    in one band by chance too, but point nowhere. The S/N is the fit's on the
    unsheared image. A row fitted in one band can't be told, and where two are
    fitted many more faint galaxies are in the class than where three are.
    """
    absent = np.full(len(data["NUMBER"]), np.nan)
    snr = np.array([data.get(f"{c}_NOSHEAR", absent) for c in FITTED.values()])
    seen = snr >= UNSEEN
    return seen & (seen.sum(0) == 1) & (np.isfinite(snr).sum(0) > 1)


def asteroid_sums(data, columns, chosen, cut, table, own):
    """``(band, with or without the cut, quantity)`` for each of
    :data:`ASTEROIDS`: number, weight, and weighted shape along the ecliptic and
    at 45 degrees to it, of the rows near the ecliptic whose shape that band
    alone makes; then the same four of the whole sample there.

    An asteroid is in the coadd of one band and not in r, so its trail has a
    shape from that band alone, along the ecliptic. ``chosen`` is the sample
    without the cut on the S/N in r that takes them out, ``cut`` what passes it.
    """
    k = np.flatnonzero(chosen & own)
    latitude, c, s = ecliptic(data["NGMIX_RA_NOSHEAR"][k], data["NGMIX_DEC_NOSHEAR"][k])
    near = np.abs(latitude) < ECLIPTIC
    k, c, s = k[near], c[near], s[near]
    w = response.weights(table, {n: v[k] for n, v in columns.items()})
    e1, e2 = columns["g1"][k], columns["g2"][k]
    values = np.array([np.ones(len(k)), w, w * (e1 * c + e2 * s), w * (e2 * c - e1 * s)])
    total = np.nan_to_num(columns["snr"][k]) ** 2
    kinds = [np.ones(len(k), bool)]
    for band in ASTEROIDS:
        snr = data.get(f"{FITTED[band]}_NOSHEAR")
        alone = np.zeros(len(k)) if snr is None else np.nan_to_num(snr[k]) ** 2
        kinds.append(alone > ONE_BAND * total)
    return np.array(
        [[values[:, q].sum(1) for q in (kind & cut[k], kind)] for kind in kinds]
    )


def slices(flux):
    """Index into :data:`GROUPS` of each flux (zero point 30)."""
    mag = 30 - 2.5 * np.log10(np.maximum(flux, 1e-9))
    return np.digitize(mag, MAG_EDGES)


def empty_cells(points, clear, rows):
    """Of the search cells on clear sky, how many hold no row; how many of as
    large squares do on average, on the grid moved by half a cell along one
    axis or both; and the number of cells. What the first has more than the
    second are cells lost as a whole, too small for a hole."""
    number = []
    for move in ((0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5)):
        n = int(TILE_HALF // CELL)
        edges = [(np.arange(-n, n + 1) + 0.5 + m) * CELL for m in move]
        every, area, held = (
            np.histogram2d(*p.T, bins=edges)[0] for p in (points, points[clear], rows)
        )
        whole = area > 0.9 * every
        number.append(((held == 0) & whole).sum())
    return np.array([number[0], np.mean(number[1:]), whole.sum()])


def near_border(p):
    """Whether positions lie within :data:`BORDER` of a search cell's border."""
    return (np.abs((p + CELL / 2) / CELL % 1 - 0.5) > 0.5 - BORDER / CELL).any(1)


def pair_sums(p, psf=None):
    """Sums over the pairs of rows at ``p`` in each separation bin.

    ``p`` are positions on the unsheared sky, for the sheared images too.
    Columns: pairs, cos
    and sin of twice the pair's angle; with ``psf`` ``(n, 2)`` also the mean
    PSF ellipticity of the two, its product with (cos, sin), its square, and
    the product with the pair turned by 45 degrees.
    """
    i, j = cKDTree(p).query_pairs(PAIR_EDGES[-1], output_type="ndarray").T
    d = p[j] - p[i]
    k = np.digitize(np.hypot(*d.T), PAIR_EDGES) - 1
    use = k >= 0
    i, j, d, k = i[use], j[use], d[use], k[use]
    c, s = spin2(d)
    columns = [np.ones(len(k)), c, s]
    if psf is not None:
        e1, e2 = ((psf[i] + psf[j]) / 2).T
        columns += [e1, e2, c * e1 + s * e2, e1**2 + e2**2, s * e1 - c * e2]
    n = len(PAIR_EDGES) - 1
    return np.array([np.bincount(k, x, n)[:n] for x in columns]).T


def star_sums(stars, magnitude, points, p=None, w=None, e=None):
    """Per star magnitude and distance: number of ``points``; of those in the
    strip through the star along the chip columns (north) and along the chip
    rows; and for the rows of a catalogue their weight and weighted shape along
    and across the direction to the star."""
    pairs = cKDTree(stars).sparse_distance_matrix(
        cKDTree(points), STAR_RADII[-1], output_type="coo_matrix"
    )
    i, j, r = pairs.row, pairs.col, pairs.data
    m, k = np.digitize(magnitude[i], STAR_MAG) - 1, np.digitize(r, STAR_RADII) - 1
    use = (k >= 0) & (k < len(STAR_RADII) - 1) & (m >= 0) & (m < len(STAR_MAG) - 1)
    i, j, m, k = i[use], j[use], m[use], k[use]
    shape = (len(STAR_MAG) - 1, len(STAR_RADII) - 1)
    cell = m * shape[1] + k
    d = points[j] - stars[i]
    columns = [np.ones(len(i)), *(np.abs(d.T) < BESIDE)]
    if w is not None:
        c, s = spin2(d)
        columns += [
            w[j],
            w[j] * (e[j, 0] * c + e[j, 1] * s),
            w[j] * (e[j, 0] * s - e[j, 1] * c),
        ]
    return np.array(
        [np.bincount(cell, x, np.prod(shape)).reshape(shape) for x in columns]
    )


def holes(p, clear, rows, radius):
    """Where the grid points ``p`` ``(n, n, 2)`` lie in a circle of ``radius``
    about a clear point that holds no row; and its patches."""
    n = len(p)
    if not len(rows):
        empty = clear.copy()
    else:
        far = cKDTree(rows).query(p.reshape(-1, 2), distance_upper_bound=radius)[0]
        empty = clear & np.isinf(far).reshape(n, n)
    if not empty.any():
        return empty, np.zeros((n, n), int), 0
    inside = ndimage.distance_transform_edt(~empty) * GRID < radius
    return inside & clear, *ndimage.label(inside)


def grid():
    """The ``(n, n, 2)`` points that measure a tile's area."""
    x = np.arange(-TILE_HALF, TILE_HALF, GRID) + GRID / 2
    return np.stack(np.meshgrid(x, x, indexing="ij"), -1)


def reduce_tile(path, tile, inputs):
    """The sums and short lists of one tile that :func:`page` adds up."""
    selection = load_yaml(ROOT / inputs["selection"])
    weighting = response.Weighting.from_config(selection["metacal"])
    data = read_rows(path, selection)
    cuts = {c["col_name"] for c in masks.catalogue_cuts(selection)}
    extra = {k: v for k, v in (selection.get("maps") or {}).items() if k in cuts}
    maps = extra | inputs["masks"]
    own, pre, fit, clear_row = passes(data, selection, maps)
    named = lambda key: inputs[key].format(tile=tile)  # noqa: E731
    position = [pipeline.with_derived(data, ())[c] for c in ("RA", "Dec")]
    ra, dec = data["NGMIX_RA_NOSHEAR"], data["NGMIX_DEC_NOSHEAR"]
    found = (data["NGMIX_DETECTED_NOSHEAR"] == 1) & np.isfinite(ra)
    out, odd = {}, []

    def note(what, p, *values):
        for q, x in zip(
            zip(*to_sky(tile, p)), zip(*values) if values else [()] * len(p)
        ):
            odd.append((what, *q, " ".join(f"{a:.3g}" for a in x)))

    # The sample on each image
    only_r = only_in_r(path)
    count, twice, border = np.zeros((len(GROUPS), 5, 5)), np.zeros(5), np.zeros(5)
    without_r = weighting.cuts._replace(snr_r_min=None)
    pairs = np.zeros((5, len(PAIR_EDGES) - 1, 8))
    for b, branch in enumerate(response.BRANCHES):
        c = weighting.branch(data, branch)
        suffix = response.SUFFIX[branch]
        there = data[f"NGMIX_DETECTED_{suffix}"] == 1
        sel = pre & there & response.select(c, weighting.cuts)
        k = np.flatnonzero(sel & own)
        w = response.weights(weighting.fixed, {n: v[k] for n, v in c.items()})
        e = np.column_stack([c["g1"][k], c["g2"][k]])
        p = to_plane(
            tile, data[f"NGMIX_RA_{suffix}"][k], data[f"NGMIX_DEC_{suffix}"][k]
        )
        border[b] = near_border(p).sum()
        group = slices(data[f"NGMIX_FLUX_{suffix}"][k])
        if b == 0:
            ns = dict(sel=sel, k=k, w=w, e=e, p=p, group=group)
            any_r = pre & there & response.select(c, without_r)
            out["asteroids"] = asteroid_sums(
                data, c, any_r, sel, weighting.fixed, own
            )
            psf = np.column_stack(
                [data[f"NGMIX_G{i}_PSF_ORIG_NOSHEAR"][k] for i in (1, 2)]
            )
            pairs[0] = pair_sums(p, psf)
            close = cKDTree(p).query_pairs(TWICE, output_type="ndarray")
            twice[0] = len(close)
            note(
                "twice", p[close[:, 0]], np.hypot(*(p[close[:, 0]] - p[close[:, 1]]).T)
            )
        else:
            pairs[b, :, :3] = pair_sums(p)
            twice[b] = len(cKDTree(p).query_pairs(TWICE))
        for i, x in enumerate((None, w, *(w * e.T), w * (e**2).mean(1))):
            count[:, b, i] = np.bincount(group, x, len(GROUPS))
    out.update(count=count, twice=twice, border=border, pairs=pairs)
    sel, k, w, e, p, group = (ns[n] for n in ("sel", "k", "w", "e", "p", "group"))

    # Rows that may be no galaxies: what they add to the mean shape
    g = np.array([data[f"NGMIX_G{i}_NOSHEAR"][k] for i in (1, 2)])
    elongated = np.hypot(*g) > ELONGATED
    kinds = {"seen in r alone": only_r[k]}
    for band, alone in zip(FITTED, by_one_band(data)):
        kinds[f"elongated, fitted light in {band} alone"] = alone[k]
    out["strange"] = np.array(
        [
            [
                np.bincount(group[q], x[q], len(GROUPS))
                for x in (np.ones(len(k)), w, w * e[:, 0], w * e[:, 1])
            ]
            for q in kinds.values()
        ]
    )
    out["elongated"] = np.array(
        [
            [(q & x).sum() for x in (elongated, g[0] > ELONGATED, g[0] < -ELONGATED)]
            for q in kinds.values()
        ]
    )
    snr = data["NGMIX_SNR_NOSHEAR"][k]
    for name, q in kinds.items():
        q = q & elongated if name.startswith("elongated") else q
        note(name, p[q], g[0][q], g[1][q], snr[q])

    # The clear sky the tile owns, and holes in it
    circle_lists = selection.get("circles")
    polygon_lists = selection.get("polygons")
    points = grid()
    flat = points.reshape(-1, 2)
    pra, pdec = to_sky(tile, flat)
    clear = owned(tile, pra, pdec)
    clear[clear] = ~masked(maps, pra[clear], pdec[clear], circle_lists, polygon_lists)
    everything = to_plane(tile, ra[found], dec[found])
    clear_sky_row = (
        clear_row & ~masked({}, *position, circle_lists, polygon_lists)
        if (circle_lists or polygon_lists)
        else clear_row
    )
    number = (found & own & clear_sky_row).sum()
    radius = np.sqrt(EXPECTED / np.pi * clear.sum() * GRID**2 / max(number, 1))
    # a circle must fit on the tile, which ends the sky of one without a neighbor
    inner = clear & (np.abs(flat).max(1) < TILE_HALF - radius)
    out["cells"] = empty_cells(flat, clear, everything)
    lost, label, n = holes(points, inner.reshape(points.shape[:2]), everything, radius)
    area = GRID**2 / 3600
    out["hole_radius"] = np.array(radius)
    out["area"] = np.array([clear.sum(), lost.sum()]) * area
    if n:
        size = np.bincount(label[lost], minlength=n + 1)[1:] * area
        at = np.array(ndimage.center_of_mass(label > 0, label, range(1, n + 1)))
        at = (at + 0.5) * GRID - TILE_HALF
        note("hole", at, size)
    out["density"] = np.histogram2d(*p.T, bins=np.linspace(-CELL_HALF, CELL_HALF, 7))[0]

    # Tile objects without a fit
    first = own & fit & (data["NGMIX_SLOT"] == 0)
    columns = [
        data[m].astype(bool) if m in data else masks.on_map(maps[m], *position)
        for m in maps
    ]
    out["mask_differs"] = np.array([np.mean(np.any(columns, 0) == clear_row)])
    out["objects"] = np.array(
        [first.sum(), (first & (data["NGMIX_N_EPOCH"] == 0)).sum()]
    )

    # Stars
    star = np.load(named("stars"))
    s = to_plane(tile, star["ra"], star["dec"])
    out["star_rows"] = star_sums(s, star["mag"], p, w=w, e=e)
    out["star_area"] = star_sums(s, star["mag"], flat[clear])

    # Galaxies of the earlier catalogue
    old = np.load(named("previous"))
    q = to_plane(tile, old["ra"], old["dec"])
    use = owned(tile, old["ra"], old["dec"]) & (
        np.abs(q).max(1) < TILE_HALF - EDGE
    )
    use[use] = ~masked(maps, old["ra"][use], old["dec"][use], circle_lists)
    q = q[use]
    gone = (
        np.isinf(cKDTree(everything).query(q, distance_upper_bound=LOST)[0])
        if len(everything)
        else np.ones(len(q), bool)
    )
    ow = old["w"][use]
    out["previous"] = np.array([len(q), gone.sum(), ow.sum(), ow[gone].sum()])
    note("lost", q[gone], ow[gone])

    # Rows of the strips shared with other tiles
    full = to_plane(tile, ra, dec)
    strip = (
        found
        & (data["NGMIX_FLAGS_NOSHEAR"] == 0)
        & (np.abs(full).max(1) > strip_edge(tile))
    )
    i = np.flatnonzero(strip)
    out.update(
        strip_at=np.column_stack([ra[i], dec[i]]),
        strip_g=np.column_stack(
            [data["NGMIX_G1_NOSHEAR"][i], data["NGMIX_G2_NOSHEAR"][i]]
        ).astype(np.float32),
        strip_snr=data["NGMIX_SNR_NOSHEAR"][i].astype(np.float32),
        strip_use=pre[i],
        strip_sel=sel[i],
        strip_own=own[i],
    )
    psf_size = data["NGMIX_T_PSF_ORIG_NOSHEAR"][k]
    out["seeing"] = (
        np.array([np.mean(psf_size), np.mean(data["N_EPOCH"][k]), *psf.mean(0)])
        if len(k)
        else np.full(4, np.nan)
    )
    out["odd"] = (
        np.array([(tile, *o) for o in odd], dtype=object).reshape(-1, 5).astype(str)
    )
    return out


def _job(args):
    path, tile, inputs, out = args
    result = reduce_tile(path, tile, inputs)
    part = out / f".{tile}.npz"
    np.savez_compressed(part, **result)
    part.rename(out / f"{tile}.npz")
    return tile


def reduce_all(out, inputs, roots):
    """Reduce every tile below ``roots`` that ``out`` doesn't hold yet."""
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        p.stem.split("-")[1]: p
        for r in roots
        for p in Path(r).rglob("final_cat-???.???.hdf5")
    }
    jobs = [
        (p, t, inputs, out)
        for t, p in sorted(paths.items())
        if not (out / f"{t}.npz").exists()
    ]
    print(len(paths), "tiles,", len(jobs), "to do", flush=True)
    with ProcessPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", 1))) as pool:
        for i, tile in enumerate(pool.map(_job, jobs)):
            print(i + 1, tile, flush=True)


# All tiles


def jackknife(f, *tables):
    """``f`` of the tables summed over tiles, and its delete-one-tile error."""
    total = [t.sum(0) for t in tables]
    value = np.asarray(f(*total), float)
    n = len(tables[0])
    each = np.array([f(*(a - t[i] for a, t in zip(total, tables))) for i in range(n)])
    return value, np.sqrt((n - 1) / n * ((each - each.mean(0)) ** 2).sum(0))


def ratio(a, b):
    """The quotient, NaN where ``b`` is 0."""
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b != 0)


def strip_edge(tile):
    """How far from a tile's middle the strips begin whose rows are kept for
    :func:`overlaps`, in arcsec. Tiles of one row come closer toward the pole."""
    return CELL_HALF - STRIP - 10 * np.tan(np.radians(center(tile)[1]))


def overlaps(tiles, load):
    """Per tile, over the tiles it overlaps: rows compared, those the other
    tile also has, rows of the sample in both (each pair of tiles once), the
    sum of their shape differences, galaxies that both tiles' samples keep, and
    the first two again for rows near a border of the other tile's cells, and for
    rows that neither tile has a second row beside, within :data:`NEIGHBOR`.

    ``load`` returns the ``strip_*`` arrays of a tile.
    """
    at = hpgeom.angle_to_vector(*np.transpose([center(t) for t in tiles]))
    near = cKDTree(at).query_ball_point(at, np.radians(0.75))
    strips = [load(t) for t in tiles]
    out = np.zeros((len(tiles), 10))
    inside = TILE_HALF - EDGE
    for a, tile in enumerate(tiles):
        s = strips[a]
        p = to_plane(tile, *s["strip_at"].T)
        base = np.abs(p).max(1) < inside
        beside = dict(k=2, distance_upper_bound=NEIGHBOR)
        single = np.isinf(cKDTree(p).query(p, **beside)[0][:, 1]) if len(p) else base
        for b in near[a]:
            t = strips[b]
            if b == a or not len(p) or not len(t["strip_at"]):
                continue
            there = to_plane(tiles[b], *s["strip_at"].T)
            # Only the other tile's strips are kept. Across right ascension 0 two
            # tiles share more sky than that.
            depth = np.abs(there).max(1)
            both = base & (depth < inside) & (depth > strip_edge(tiles[b]) + SAME)
            r, j = cKDTree(to_plane(tile, *t["strip_at"].T)).query(p, **beside)
            hit, j, alone = r[:, 0] < SAME, j[:, 0], single & np.isinf(r[:, 1])
            use = both & s["strip_use"] & (s["strip_snr"] > OVERLAP_SNR)
            out[a, :2] += use.sum(), (use & hit).sum()
            out[a, 8:] += (use & alone).sum(), (use & alone & hit).sum()
            use &= near_border(there)
            out[a, 6:8] += use.sum(), (use & hit).sum()
            if a < b:
                i = np.flatnonzero(both & hit & s["strip_sel"])
                i = i[t["strip_sel"][j[i]]]
                out[a, 2] += len(i)
                out[a, 3:5] += (s["strip_g"][i].astype(float) - t["strip_g"][j[i]]).sum(
                    0
                )
                i = np.flatnonzero(hit & s["strip_sel"] & s["strip_own"])
                k = j[i]
                out[a, 5] += (t["strip_sel"][k] & t["strip_own"][k]).sum()
    return out


def angle_slope(pairs):
    """From summed :func:`pair_sums` ``(image, separation, column)``: how the
    pairs' mean (cos, sin) follows the PSF ellipticity, the same turned by 45
    degrees, and how it follows metacal shear.

    A shear stretches the image but not the detection, so two galaxies in line
    with it are told apart at a smaller distance on the sky. An ellipticity that
    the PSF leaves in the image does the opposite: the third slope is what the
    first would be, up to its sign, if all of the PSF's ellipticity were left."""
    n, c, s, e1, e2, along, square, across = pairs[0].T
    spread = square - (e1**2 + e2**2) / n
    slope = ratio(along - (c * e1 + s * e2) / n, spread)
    cross = ratio(across - (s * e1 - c * e2) / n, spread)
    mean = pairs[1:, :, 1:3] / pairs[1:, :, :1]
    shear = (mean[0, :, 0] - mean[1, :, 0] + mean[2, :, 1] - mean[3, :, 1]) / (4 * STEP)
    return np.array([slope, cross, shear])


def additive(count):
    """The additive bias (c1, c2) twice, from summed ``count`` ``(group, image,
    column)``: as the preference for one orientation that the summed weights of
    1p against 1m, and 2p against 2m, amount to; and as the mean shape."""
    _, w, e1, e2, square = count.sum(0).T
    e = np.array([e1, e2]) / w
    r = np.array([e[0, 1] - e[0, 2], e[1, 3] - e[1, 4]]) / (2 * STEP)
    uneven = np.array([w[1] / w[2], w[3] / w[4]]) - 1
    return np.array([uneven * square[0] / w[0] / (2 * STEP * r**2), e[:, 0] / r])


def measure(out):
    """Every quantity of the page: ``{name: (value, error)}``, and the numbers
    of each tile that outliers are sought in."""
    tiles = sorted(p.stem for p in out.glob("???.???.npz"))
    keys = (
        "count",
        "twice",
        "border",
        "cells",
        "pairs",
        "strange",
        "elongated",
        "asteroids",
        "area",
        "density",
        "objects",
        "star_rows",
        "star_area",
        "previous",
        "seeing",
        "mask_differs",
        "hole_radius",
    )

    def load(tile, keys):
        with np.load(out / f"{tile}.npz") as f:
            return {k: f[k] for k in keys}

    rows = [load(t, keys) for t in tiles]
    d = {k: np.array([r[k] for r in rows]).astype(float) for k in keys}
    strips = [f"strip_{k}" for k in ("at", "g", "snr", "use", "sel", "own")]
    over = overlaps(tiles, lambda t: load(t, strips))
    n = d["count"][:, :, :, 0].sum(1)  # tile, image
    q = {}
    q["area"] = d["area"][:, 0].sum() / 3600, 0
    q["rows"] = n[:, 0].sum(), 0
    q["mask columns differ from the maps"] = np.nanmean(d["mask_differs"]), 0
    middle = np.median(d["hole_radius"])
    spread = 1.4826 * np.median(np.abs(d["hole_radius"] - middle))
    q["radius of a hole"] = middle, spread
    q["empty share"] = jackknife(lambda a: ratio(a[1], a[0]), d["area"])
    q["search cells lost"] = jackknife(lambda a: ratio(a[0] - a[1], a[2]), d["cells"])
    q["objects without a fit"] = jackknife(lambda a: ratio(a[1], a[0]), d["objects"])
    q["twice"] = jackknife(lambda a, b: ratio(a[0], b[0]), d["twice"], n)
    q["twice, five images"] = jackknife(
        lambda a, b: ratio(a.sum(), b.sum()), d["twice"], n
    )
    share = 1 - (1 - 2 * BORDER / CELL) ** 2  # of the sky, near a border
    q["rows at the borders of search cells"] = jackknife(
        lambda a, b: ratio(a.sum(), b.sum() * share) - 1, d["border"], n
    )
    # the same sky lies elsewhere on the other tile's cells, so its own
    # fluctuations drop out
    q["found at the borders of search cells"] = jackknife(
        lambda a: ratio(ratio(a[7], a[6]), ratio(a[1] - a[7], a[0] - a[6])) - 1, over
    )
    q["twice between tiles"] = jackknife(lambda a, b: ratio(a[5], b[0]), over, n)
    q["sheared over unsheared"] = jackknife(lambda a: a[1:].mean() / a[0] - 1, n)
    q["1p over 1m"] = jackknife(lambda a: a[1] / a[2] - 1, n)
    q["2p over 2m"] = jackknife(lambda a: a[3] / a[4] - 1, n)
    v, e = jackknife(additive, d["count"])
    q["c from the counts"], q["c from the mean shape"] = zip(v, e)
    v, e = jackknife(angle_slope, d["pairs"])
    q["pair angle, PSF"], q["pair angle, PSF turned"], q["pair angle, shear"] = zip(
        v, e
    )
    v, e = jackknife(lambda a: angle_slope(a.sum(1, keepdims=True))[:, 0], d["pairs"])
    (
        q["pair angle, PSF, 1 to 3"],
        q["pair angle, PSF turned, 1 to 3"],
        q["pair angle, shear, 1 to 3"],
    ) = zip(v, e)
    q["found by both tiles"] = jackknife(lambda a: ratio(a[9], a[8]), over)
    q["found by both tiles, close pairs"] = jackknife(
        lambda a: ratio(a[1] - a[9], a[0] - a[8]), over
    )
    q["shape difference between tiles"] = jackknife(lambda a: ratio(a[3:5], a[2]), over)
    q["rows compared between tiles"] = over[:, 0].sum(), 0

    # tile, kind, quantity, group -> kind, group with the whole sample first
    add = lambda x: np.concatenate([x.sum(-1, keepdims=True), x], -1)  # noqa: E731
    w = add(d["count"][:, :, 0, 1])
    s, name = add(d["strange"][:, 0]), "seen in r alone"
    q[f"{name}: share"] = jackknife(lambda a, b: ratio(a[1], b), s, w)
    q[f"{name}: adds to g"] = jackknife(lambda a, b: ratio(a[2:4], b), s, w)
    q[f"{name}: rows"] = s[:, 0].sum(0), np.sqrt(s[:, 0].sum(0))
    # tile, band, quantity
    s, w, name = d["strange"][:, 1:].sum(-1), w[:, 0], "one band alone"
    q[f"{name}: share"] = jackknife(lambda a, b: a[:, 1] / b, s, w)
    q[f"{name}: adds to g"] = jackknife(lambda a, b: a[:, 2:4] / b, s, w)
    q[f"{name}: rows"] = s[:, :, 0].sum(0), np.sqrt(s[:, :, 0].sum(0))
    long = d["elongated"][:, 1:].sum(0)
    q[f"{name}: elongated, along u, along v"] = long, np.sqrt(long)

    # tile, sample or band, with or without the cut, quantity
    s = d["asteroids"]
    q["asteroids: rows"] = s[:, 1:, :, 0].sum(0), np.sqrt(s[:, 1:, :, 0].sum(0))
    q["asteroids: share"] = jackknife(lambda a: ratio(a[1:, :, 1], a[0, :, 1]), s)
    q["asteroids: shape"] = jackknife(lambda a: ratio(a[1:, :, 2:], a[1:, :, 1:2]), s)
    q["asteroids: adds"] = jackknife(lambda a: ratio(a[1:, :, 2:], a[0, :, 1:2]), s)

    clear = d["area"][:, 0] * 3600 / GRID**2
    expected = d["star_area"][:, 0] * ratio(n[:, 0], clear)[:, None, None]
    q["star excess"] = jackknife(
        lambda a, b: ratio(a[0], b) - 1, d["star_rows"], np.nan_to_num(expected)
    )
    q["star shape along"] = jackknife(lambda a: ratio(a[4], a[3]), d["star_rows"])
    q["star shape across"] = jackknife(lambda a: ratio(a[5], a[3]), d["star_rows"])
    q["star columns over rows"] = jackknife(
        lambda a, b: ratio(a[1] * b[2], a[2] * b[1]) - 1, d["star_rows"], d["star_area"]
    )
    q["earlier galaxies lost"] = jackknife(lambda a: ratio(a[1], a[0]), d["previous"])
    q["earlier weight lost"] = jackknife(lambda a: ratio(a[3], a[2]), d["previous"])
    q["mean e by magnitude"] = jackknife(
        lambda a: ratio(a[:, 0, 2:4], a[:, 0, 1:2]).T, d["count"]
    )

    each = {  # numerator, denominator
        "empty share": (d["area"][:, 1], d["area"][:, 0]),
        "search cells without a row": (d["cells"][:, 0], d["cells"][:, 2]),
        "rows per arcmin2": (n[:, 0], d["area"][:, 0]),
        "found twice": (d["twice"].sum(1), n.sum(1)),
        "objects without a fit": d["objects"].T[::-1],
        "missing from the other tile": (over[:, 8] - over[:, 9], over[:, 8]),
        "earlier galaxies lost": (d["previous"][:, 1], d["previous"][:, 0]),
        "seen in r alone": (d["strange"][:, 0, 0].sum(1), n[:, 0]),
        **{
            f"seen by the fit in {b} alone": (d["strange"][:, i, 0].sum(1), n[:, 0])
            for i, b in enumerate(FITTED, 1)
        },
        "sheared over unsheared": (n[:, 1:].mean(1), n[:, 0]),
        "1p over 1m": (n[:, 1], n[:, 2]),
        "2p over 2m": (n[:, 3], n[:, 4]),
    }
    return tiles, d, q, each


# The page

LIMITS = {
    "empty share": 5e-4,
    "search cells lost": 1e-4,
    "hole": 1.0,  # arcmin², each larger one is listed
    "twice": 1e-4,
    "found at the borders of search cells": 5e-3,
    "twice between tiles": 1e-5,
    "sheared over unsheared": 5e-4,
    "plus over minus": 5e-5,
    "leakage": 0.01,
    "found by both tiles": 3e-3,
    "shape difference between tiles": 3e-4,
    "adds to g": np.array([3e-4, 1e-4, 1e-4, 1e-4, 1e-4]),  # whole sample, slices
    "one band adds to g": 1e-4,
    "asteroids add": 1e-4,
    "earlier galaxies lost": 1.5e-3,
}
"""What passes. ``adds to g``, a share of rows that may be no galaxies, holds
for the whole sample first, then the slices in magnitude."""
SCATTER = 4.0  # a tile this many times the scatter from the median is listed


def star_difference(q, ref):
    """How far rows around stars differ from the reference run's, in errors:
    ``(name, magnitude, distance)`` arrays of excess and shape. An excess is
    one over chance too: the smaller of the two distances counts, so a run that
    only misses fewer rows near stars than the reference has none."""
    out = {}
    for name in ("star excess", "star shape along", "star columns over rows"):
        (v, e), (rv, re) = q[name], ref[name]
        out[name] = ratio(v - np.array(rv, float), np.hypot(e, np.array(re, float)))
        if name != "star shape along":
            out[name] = np.minimum(out[name], ratio(v, e))
    return out


def verdicts(q, ref=None):
    """``(check, value, limit, passed)`` for every check; ``passed`` is None
    where it needs a reference and there is none."""
    rows = []

    def add(
        check, name, limit, scale=1, unit="", errors=0, base=0.0, below=False, digits=3
    ):
        v, e = (np.atleast_1d(np.asarray(x, float)) for x in q[name])
        e = np.broadcast_to(e, v.shape)
        text = ", ".join(
            f"{a * scale:.{digits}g} ± {b * scale:.2g}" for a, b in zip(v, e)
        )
        far = v - base if below else np.abs(v - base)
        ok = (
            bool(np.all(far < (np.maximum(limit, errors * e) if errors else limit)))
            if limit is not None
            else None
        )
        return rows.append([check, text + unit, "", ok])

    def limit(text):
        rows[-1][2] = text

    add(
        f"Clear sky without rows, in circles that should hold {EXPECTED:g}",
        "empty share",
        LIMITS["empty share"],
        100,
        "%",
    )
    limit(f"below {100 * LIMITS['empty share']:g}%")
    add(
        "Search cells lost: empty cells beyond the empty squares of a moved grid",
        "search cells lost",
        LIMITS["search cells lost"],
        100,
        "%",
        errors=3,
    )
    limit(f"below {100 * LIMITS['search cells lost']:g}% or three errors")
    add(
        f"One galaxy twice on an image, within {TWICE:g}″",
        "twice",
        LIMITS["twice"],
        100,
        "%",
    )
    limit(f"below {100 * LIMITS['twice']:.3g}%")
    near = f"within {BORDER:g}″ of a search cell's border"
    add(
        f"Rows of one tile that the overlapping tile finds {near}, over elsewhere, minus 1",
        "found at the borders of search cells",
        LIMITS["found at the borders of search cells"],
        100,
        "%",
    )
    limit(f"within {100 * LIMITS['found at the borders of search cells']:g}%")
    add(
        f"Rows {near}, over their share of the sky, minus 1",
        "rows at the borders of search cells",
        None,
        100,
        "%",
    )
    limit("for comparison")
    add(
        "One galaxy in two tiles after the overlap cut",
        "twice between tiles",
        LIMITS["twice between tiles"],
        100,
        "%",
    )
    limit("below 0.001%")
    add(
        "Rows, sheared images over unsheared, minus 1 (10⁻⁴)",
        "sheared over unsheared",
        LIMITS["sheared over unsheared"],
        1e4,
    )
    limit("within 5")
    for name in ("1p over 1m", "2p over 2m"):
        add(
            f"Rows, {name}, minus 1 (10⁻⁴)",
            name,
            LIMITS["plus over minus"],
            1e4,
            errors=3,
        )
        limit("within 0.5 or three errors")
    for name in ("c from the counts", "c from the mean shape"):
        add(f"Additive bias c1, c2 {name[2:]} (10⁻⁴)", name, None, 1e4)
        limit("for comparison")
    bins = [f"{a:g} to {b:g}″" for a, b in zip(PAIR_EDGES, PAIR_EDGES[1:])]
    for where, at, tail in [
        *((b, i, "") for i, b in enumerate(bins)),
        ("1 to 3″", ..., ", 1 to 3"),
    ]:
        (v, e), (s, _) = (
            (x[0][at], x[1][at])
            for x in (q["pair angle, PSF" + tail], q["pair angle, shear" + tail])
        )
        most = max(LIMITS["leakage"] * abs(s), 3 * e)
        rows.append(
            [
                f"Pairs along the PSF, {where}: ⟨cos 2φ⟩ per PSF ellipticity",
                f"{v:.3f} ± {e:.3f}",
                f"within 0.01 × {s:.2f}, the slope with shear, or three errors",
                bool(abs(v) < most),
            ]
        )
    base = ref["found by both tiles"][0] if ref else 0.0
    add(
        "Rows with S/N > 10 that the overlapping tile also has, for rows that stand alone in both",
        "found by both tiles",
        LIMITS["found by both tiles"] if ref else None,
        100,
        "%",
        base=base,
        digits=4,
    )
    limit(f"within 0.3% of {100 * base:.2f}%" if ref else "needs a reference")
    add(
        f"The same for rows with a neighbor within {NEIGHBOR:g}″ in either",
        "found by both tiles, close pairs",
        None,
        100,
        "%",
        digits=4,
    )
    limit("for comparison")
    add(
        "Shape of the same galaxy in two tiles, difference (10⁻⁴)",
        "shape difference between tiles",
        LIMITS["shape difference between tiles"],
        1e4,
        errors=3,
    )
    limit("within 3 or three errors")
    adds = lambda v, e: "; ".join(  # noqa: E731
        f"{1e4 * a:.2f}, {1e4 * b:.2f} ± {1e4 * max(x):.2f}" for (a, b), x in zip(v, e)
    )
    # 0 for a slice without rows
    v, e = (np.nan_to_num(x) for x in q["seen in r alone: adds to g"])
    rows.append(
        [
            f"What rows seen in r alone add to g1, g2 (10⁻⁴): all; {', '.join(GROUPS)}",
            adds(v.T, e.T),
            "all within 3, each slice within 1",
            bool((np.abs(v) < LIMITS["adds to g"]).all()),
        ]
    )
    v, e = q["one band alone: adds to g"]
    rows.append(
        [
            f"What rows that one fitted band alone sees add to g1, g2 (10⁻⁴): {'; '.join(FITTED)}",
            adds(v, e),
            "each within 1 or three errors",
            bool((np.abs(v) < np.maximum(LIMITS["one band adds to g"], 3 * e)).all()),
        ]
    )
    v, e = (x[1:] for x in q["one band alone: share"])
    rows.append(
        [
            "Shear weight of rows that g alone sees; z alone (10⁻⁴)",
            "; ".join(f"{1e4 * a:.1f} ± {1e4 * b:.1f}" for a, b in zip(v, e)),
            "for comparison",
            None,
        ]
    )
    # band, with or without the cut, along the ecliptic or at 45 degrees
    (v, e), (shape, error), (share, _) = (
        [np.nan_to_num(x) for x in q[f"asteroids: {name}"]]
        for name in ("adds", "shape", "share")
    )
    most = np.maximum(LIMITS["asteroids add"], 3 * e[:, 0, 0])
    rows.append(
        [
            f"Asteroids: what rows whose shape {' or '.join(ASTEROIDS)} alone makes, within {ECLIPTIC:g}° of the ecliptic, add to the mean shape along it (10⁻⁴), with and without the cut on S/N in r",
            "; ".join(
                f"{b}: {1e4 * v[i, 0, 0]:.2f} ± {1e4 * e[i, 0, 0]:.2f}, {1e4 * v[i, 1, 0]:.2f} ± {1e4 * e[i, 1, 0]:.2f}"
                for i, b in enumerate(ASTEROIDS)
            ),
            "with the cut within 1 or three errors",
            bool((np.abs(v[:, 0, 0]) < most).all()),
        ]
    )
    for j, name in enumerate(("with the cut", "without it")):
        rows.append(
            [
                f"Their own mean shape along the ecliptic and at 45° (10⁻⁴), and weight (10⁻⁴), {name}",
                "; ".join(
                    f"{b}: {1e4 * shape[i, j, 0]:.0f} ± {1e4 * error[i, j, 0]:.0f}, {1e4 * shape[i, j, 1]:.0f} ± {1e4 * error[i, j, 1]:.0f}, {1e4 * share[i, j]:.1f}"
                    for i, b in enumerate(ASTEROIDS)
                ),
                "for comparison",
                None,
            ]
        )
    if ref:
        far = star_difference(q, ref)
        worst = [
            np.nanmax(far["star excess"]),
            np.nanmax(np.abs(far["star shape along"])),
            np.nanmax(far["star columns over rows"]),
        ]
        cells = far["star excess"].size
        rows.append(
            [
                f"Rows around stars: largest of {cells} excesses over both the reference and chance, shapes against the reference, and excesses along the chip columns (errors)",
                ", ".join(f"{x:.1f}" for x in worst),
                "below 4",
                bool(max(worst) < 4),
            ]
        )
    base = ref["earlier galaxies lost"][0] if ref else 0.0
    add(
        "Galaxies of the earlier catalogue without a row",
        "earlier galaxies lost",
        LIMITS["earlier galaxies lost"] if ref else None,
        100,
        "%",
        base=base,
        below=True,
    )
    limit(
        f"at most {100 * (base + LIMITS['earlier galaxies lost']):.2f}%"
        if ref
        else "needs a reference"
    )
    return rows


def outliers(tiles, each):
    """``(tile, quantity, value, median, distance in scatters)`` of every tile
    beyond :data:`SCATTER`. The scatter is the robust one between tiles, and
    at least the counting noise of the tile."""
    rows = []
    empty = np.flatnonzero(np.asarray(each["rows per arcmin2"][0]) == 0)
    rows += [(tiles[i], "no rows", 0.0, np.nan, np.inf) for i in empty]
    for name, (a, b) in each.items():
        a, b = np.asarray(a, float), np.asarray(b, float)
        v = ratio(a, b)
        middle = np.nanmedian(v)
        spread = 1.4826 * np.nanmedian(np.abs(v - middle))
        # both counts of a ratio near 1 hold mostly the same rows
        noise = (
            0
            if middle > 0.5 and "arcmin" not in name
            else np.sqrt(ratio(np.maximum(middle * b, 1), b**2))
        )
        far = ratio(v - middle, np.hypot(spread, noise) if np.ndim(noise) else spread)
        rows += [
            (tiles[i], name, v[i], middle, far[i])
            for i in np.flatnonzero(np.abs(far) > SCATTER)
        ]
    return sorted(rows, key=lambda r: -abs(r[4]))


def figure(path, tiles, q, ref, bad):
    """The page's one figure: outlying tiles, pairs, counts, stars, odd rows."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, soft, blue, orange, red = "#191919", "#666666", "#257de0", "#f47230", "#ec4647"
    ramp = ("#84b9f3", "#338ced", "#1b64be", "#0e3d7e")
    plt.rcParams.update(
        {
            "text.usetex": False,  # the labels hold characters LaTeX lacks
            "font.size": 8,
            "axes.edgecolor": soft,
            "axes.labelcolor": ink,
            "xtick.color": soft,
            "ytick.color": soft,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlelocation": "left",
            "axes.titlesize": 9,
        }
    )
    fig, ax = plt.subplots(2, 4, figsize=(16.5, 7.2), layout="constrained")

    a = ax[0, 0]
    at = np.array([center(t) for t in tiles])
    flagged = np.isin(tiles, list(bad))
    a.scatter(
        *at[~flagged].T,
        s=np.clip(2000 / len(tiles), 4, 40),
        c="#c9c9c9",
        marker="s",
        lw=0,
        label="within the scatter",
    )
    a.scatter(
        *at[flagged].T,
        s=np.clip(2500 / len(tiles), 8, 40),
        c=red,
        marker="s",
        lw=0,
        label=f"off in some quantity ({flagged.sum()} of {len(tiles)})",
    )
    a.invert_xaxis()
    a.set(title="Tiles", xlabel="RA (deg)", ylabel="Dec (deg)")
    a.legend(frameon=False)

    a = ax[0, 1]
    names = ("sheared over unsheared", "1p over 1m", "2p over 2m")
    for i, name in enumerate(names):
        a.errorbar(i, 1e4 * q[name][0], 1e4 * q[name][1], fmt="o", c=blue, ms=6, lw=2)
        if ref:
            a.errorbar(
                i + 0.18,
                1e4 * ref[name][0],
                1e4 * ref[name][1],
                fmt="o",
                c=soft,
                ms=4,
                lw=1,
            )
        most = 1e4 * (
            LIMITS["sheared over unsheared"] if i == 0 else LIMITS["plus over minus"]
        )
        a.fill_between(
            [i - 0.35, i + 0.35], -most, most, color="#e6e6e6", lw=0, zorder=0
        )
    a.axhline(0, c=soft, lw=0.8)
    a.set_xticks(range(3), names)
    a.set(
        title="Rows on the five images: ratio minus 1 (gray band: passes)",
        ylabel="10⁻⁴",
    )

    a = ax[0, 2]
    x = (PAIR_EDGES[1:] + PAIR_EDGES[:-1]) / 2
    shear = LIMITS["leakage"] * np.abs(q["pair angle, shear"][0])
    a.fill_between(
        PAIR_EDGES,
        -np.r_[shear, shear[-1]],
        np.r_[shear, shear[-1]],
        step="post",
        color="#e6e6e6",
        lw=0,
        label="leakage of 0.01",
    )
    a.errorbar(
        x, *q["pair angle, PSF"], fmt="o", c=blue, ms=6, lw=2, label="along the PSF"
    )
    a.errorbar(
        x + 0.06,
        *q["pair angle, PSF turned"],
        fmt="s",
        c=orange,
        ms=5,
        lw=2,
        label="turned by 45°",
    )
    a.axhline(0, c=soft, lw=0.8)
    a.set(
        title="Do pairs of rows follow the PSF?",
        xlabel="separation (arcsec)",
        ylabel="⟨cos 2φ⟩ per PSF ellipticity",
    )
    a.legend(frameon=False)

    r = np.sqrt(STAR_RADII[1:] * STAR_RADII[:-1])
    for a, name, title in (
        (ax[1, 0], "star excess", "Rows around stars: excess over chance"),
        (
            ax[1, 1],
            "star shape along",
            "Their mean shape along the direction to the star",
        ),
        (
            ax[1, 3],
            "star columns over rows",
            "Rows on the star's chip columns over chip rows, minus 1",
        ),
    ):
        for m, color in enumerate(ramp[::-1]):
            v, e = (z[m] for z in q[name])
            good = np.isfinite(v) & (e < 0.3)
            shift = 1.05 ** (m - 1.5)
            a.errorbar(
                r[good] * shift,
                v[good],
                e[good],
                fmt="o-",
                c=color,
                ms=4,
                lw=1.5,
                label=f"G {STAR_MAG[m]:g} to {STAR_MAG[m + 1]:g}",
            )
            if ref:
                a.plot(
                    r[good] * shift,
                    np.array(ref[name][0], float)[m][good],
                    "_",
                    c=soft,
                    ms=9,
                    label="reference" if m == 3 else None,
                )
        a.axhline(0, c=soft, lw=0.8)
        a.set(
            xscale="log",
            xlim=STAR_RADII[[0, -1]],
            title=title,
            xlabel="distance to the star (arcsec)",
        )
    ax[1, 0].legend(frameon=False)

    a = ax[1, 2]
    v, e = q["seen in r alone: adds to g"]
    fit_v, fit_e = q["one band alone: adds to g"]
    for name, color, x, v, e in (
        ("seen in r alone", blue, np.arange(5), v, e),
        ("one fitted band alone", orange, np.arange(5, 8), fit_v.T, fit_e.T),
    ):
        for c, marker in ((0, "o"), (1, "s")):
            a.errorbar(
                x + 0.2 * (c - 0.5),
                1e4 * v[c],
                1e4 * e[c],
                fmt=marker,
                c=color,
                ms=5,
                lw=1.5,
                label=f"{name}, g{c + 1}",
            )
    most_each = [*LIMITS["adds to g"], *[LIMITS["one band adds to g"]] * len(FITTED)]
    for i, most in enumerate(1e4 * np.array(most_each)):
        a.fill_between(
            [i - 0.42, i + 0.42], -most, most, color="#e6e6e6", lw=0, zorder=0
        )
    a.axhline(0, c=soft, lw=0.8)
    a.set_xticks(range(8), ["all", *GROUPS, *FITTED])
    a.tick_params(axis="x", labelsize=6.5)
    a.set(
        title="What rows that may be no galaxies add to the mean shear", ylabel="10⁻⁴"
    )
    a.legend(frameon=False)

    a = ax[0, 3]
    for i, (name, color) in enumerate(
        (("c from the counts", blue), ("c from the mean shape", orange))
    ):
        v, e = q[name]
        x = np.arange(2) + 0.2 * i - 0.1
        a.errorbar(x, 1e4 * v, 1e4 * e, fmt="o", c=color, ms=6, lw=2, label=name[2:])
    a.axhline(0, c=soft, lw=0.8)
    a.set_xticks(range(2), ["c1", "c2"])
    a.set(title="Additive bias", ylabel="10⁻⁴", xlim=(-0.6, 1.6))
    a.legend(frameon=False)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_page(out, page, reference=None):
    """Add the tiles in ``out`` up and write the page into ``page``."""
    page.mkdir(parents=True, exist_ok=True)
    tiles, _, q, each = measure(out)
    ref = json.loads(Path(reference).read_text())["quantities"] if reference else None
    odd = np.concatenate([np.load(out / f"{t}.npz")["odd"] for t in tiles])
    checks, off = verdicts(q, ref), outliers(tiles, each)
    big = [o for o in odd[odd[:, 1] == "hole"] if float(o[4]) > LIMITS["hole"]]
    plain = {k: [np.asarray(x, float).tolist() for x in v] for k, v in q.items()}
    (page / "checks.json").write_text(
        json.dumps(
            dict(
                tiles=tiles,
                quantities=plain,
                checks=checks,
                outliers=[(*o[:2], *map(float, o[2:])) for o in off],
            ),
            indent=1,
        )
    )
    with open(page / "odd.csv", "w", newline="") as f:
        csv.writer(f).writerows([("tile", "what", "ra", "dec", "values"), *odd])
    figure(page / "checks.png", tiles, q, ref, {o[0] for o in off})
    word = {True: "yes", False: "**no**", None: "?"}
    text = [
        f"# Detection checks: {len(tiles)} tiles, {q['area'][0]:.1f} deg² of clear sky, {q['rows'][0]:,.0f} galaxies",
        "", "| what | measured | passes if | passes |", "|---|---|---|---|",
        *(f"| {a} | {b} | {c} | {word[d]} |" for a, b, c, d in checks),
        "", f"Rows whose mask columns differ from the maps: {100 * q['mask columns differ from the maps'][0]:.3g}%.",
        f"Seen in r alone, not in g or i: {q['seen in r alone: rows'][0][0]:.0f} rows. Seen by the fit in one band alone, with S/N below {UNSEEN:g} in the others:",
        "; ".join(
            f"{b} {n:.0f}, of which |g| > {ELONGATED} for {m:.0f}, g1 > {ELONGATED} for {x:.0f} and g1 < −{ELONGATED} for {y:.0f}"
            for b, n, (m, x, y) in zip(FITTED, q["one band alone: rows"][0], q["one band alone: elongated, along u, along v"][0])
        ) + ".",
        "", "![checks](checks.png)", "", f"## Holes above {LIMITS['hole']:g} arcmin²", "",
        f"A hole is a circle without a row where {EXPECTED:g} are expected: {q['radius of a hole'][0]:.0f}″ in radius on the median tile, with a scatter of {q['radius of a hole'][1]:.0f}″ between tiles.", "",
        *([f"- {o[0]} at {float(o[2]):.5f}, {float(o[3]):.5f}: {o[4]} arcmin²" for o in big] or ["None."]),
        "", f"## Tiles more than {SCATTER:g} times the scatter from the median", "",
        "| tile | ecliptic latitude | quantity | value | median | scatters |", "|---|---|---|---|---|---|",
        *(f"| {t} | {ecliptic_latitude(t):.0f}° | {n} | {v:.4g} | {m:.4g} | {z:+.1f} |" for t, n, v, m, z in off),
    ]  # fmt: skip
    (page / "checks.md").write_text("\n".join(text) + "\n")
    return checks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("tiles", help="reduce finished tiles")
    one.add_argument("out", type=Path)
    one.add_argument("inputs", type=Path)
    one.add_argument("roots", nargs="+")
    two = commands.add_parser("page", help="add them up and write the page")
    two.add_argument("out", type=Path)
    two.add_argument("page", type=Path)
    two.add_argument("--reference", help="checks.json of the run to compare with")
    args = parser.parse_args(argv)
    if args.command == "tiles":
        reduce_all(args.out, yaml.safe_load(args.inputs.read_text()), args.roots)
    else:
        for row in write_page(args.out, args.page, args.reference):
            print(*row, sep=" | ")


if __name__ == "__main__":
    main()
