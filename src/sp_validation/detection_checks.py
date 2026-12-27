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
``tiles``
    a list of every tile of the survey, which decides the sky a tile owns;
``masks``
    the sky map (True = masked) of each ``MASK_`` column the selection cuts
    on. Rows and sky are masked from the same maps;
``stars``
    per tile, an ``.npz`` with ``ra``, ``dec``, ``mag`` of the stars in and
    around it;
``previous``
    per tile, an ``.npz`` with ``ra``, ``dec``, ``w`` of an earlier catalogue's
    galaxies on the sky the tile owns.

A row's sky, masks and photometry are read at the row's own position. Slices
are in the r magnitude that the fit gives the row on the image in question.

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
import healsparse as hsp
import hpgeom
import numpy as np
import pyarrow.parquet as pq
import yaml
from scipy import ndimage
from scipy.spatial import cKDTree

from . import circles, galaxy, masks, response, seen_only_in_r
from .data_roots import load_yaml
from .hats import ROOT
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
PAIR_EDGES = np.array([1.0, 1.5, 2.0, 3.0])
MAG_EDGES = (22.0, 23.0, 24.0)
GROUPS = ("r < 22", "22 to 23", "23 to 24", "r > 24")
CELL = 26.928  # side of the cells ShapePipe searches one by one, one of them
# centered on the tile
BORDER = 1.0  # rows this near a cell's border are compared with the others
ELONGATED, AWAY = 0.6, 1.0  # |g| and distance (arcsec) to the tile object
STAR_MAG = np.array([0.0, 11.0, 14.0, 16.0, 18.0])
STAR_RADII = np.array([2.0, 4.0, 7.0, 12.0, 20.0, 40.0, 80.0, 160.0])
BESIDE = 6.0  # half width (arcsec) of the strips along the chip columns and rows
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


def ecliptic_latitude(tile):
    """Degrees. Asteroids, and what is lost with them, follow it."""
    ra, dec = np.radians(center(tile))
    tilt = np.radians(23.4393)
    return np.degrees(
        np.arcsin(np.sin(dec) * np.cos(tilt) - np.cos(dec) * np.sin(tilt) * np.sin(ra))
    )


def spin2(d):
    """cos and sin of twice the direction of the vectors ``d``."""
    r2 = (d**2).sum(1)
    return (d[:, 0] ** 2 - d[:, 1] ** 2) / r2, 2 * d[:, 0] * d[:, 1] / r2


def owned(tile, ra, dec, tiles):
    """Whether positions lie on the sky ``tile`` owns among ``tiles``."""
    rows = dict(TILE_ID=np.full(len(ra), float(tile)), RA=ra, Dec=dec)
    return galaxy.classification_galaxy_overlap_ra_dec(rows, "RA", "Dec", tiles=tiles)


def masked(maps, ra, dec, circle_lists=None):
    """Whether any of the maps or circle lists masks each position."""
    out = np.zeros(len(ra), bool)
    for path in maps.values():
        cover = hsp.HealSparseCoverage.read(path)
        pixels = np.unique(hpgeom.angle_to_pixel(cover.nside_coverage, ra, dec))
        pixels = pixels[cover.coverage_mask[pixels]]
        if len(pixels):
            sky = hsp.HealSparseMap.read(path, pixels=pixels)
            out |= sky.get_values_pos(ra, dec, lonlat=True).astype(bool)
    for path in (circle_lists or {}).values():
        out |= circles.inside(ra, dec, circles.read(path))
    return out


# One tile


def read_rows(path, selection):
    """Columns of one ``final_cat``: those the selection reads and those used here."""
    images = [response.SUFFIX[b] for b in response.BRANCHES]
    with h5py.File(path) as f:
        names = set(pipeline.source_columns(selection, set(f))) & set(f)
        names |= {
            f"NGMIX_{c}_{i}" for c in ("RA", "DEC", "DETECTED", "FLUX") for i in images
        }
        names |= {"NGMIX_SLOT", "NGMIX_T_PSF_ORIG_NOSHEAR", "XWIN_WORLD", "YWIN_WORLD"}
        return {name: f[name][()] for name in names}


def passes(data, selection, tiles, maps):
    """For each row ``(own, pre, fit, clear)``: on the sky the tile owns;
    passing every cut but that one; passing those that don't ask for a fit;
    and outside the masks.

    The ``MASK_`` columns are read from ``maps``.
    """
    data = {k: v for k, v in data.items() if k not in maps}
    selection = dict(selection, maps=maps)
    columns = pipeline.with_derived(data, tiles)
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
    with h5py.File(path) as f:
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


def reduce_tile(path, tile, inputs, tiles):
    """The sums and short lists of one tile that :func:`page` adds up."""
    selection = load_yaml(ROOT / inputs["selection"])
    weighting = response.Weighting.from_config(selection["metacal"])
    data = read_rows(path, selection)
    own, pre, fit, clear_row = passes(data, selection, tiles, inputs["masks"])
    named = lambda key: inputs[key].format(tile=tile)  # noqa: E731
    position = [pipeline.with_derived(data, tiles)[c] for c in ("RA", "Dec")]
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
    offset = np.hypot(
        *(p - to_plane(tile, data["XWIN_WORLD"][k], data["YWIN_WORLD"][k])).T
    )
    kinds = {
        "seen in r alone": only_r[k],
        "elongated, away from the tile object": (np.hypot(*g) > ELONGATED)
        & (offset > AWAY),
    }
    out["strange"] = np.array(
        [
            [
                np.bincount(group[q], x[q], len(GROUPS))
                for x in (np.ones(len(k)), w, w * e[:, 0], w * e[:, 1])
            ]
            for q in kinds.values()
        ]
    )
    out["g1_sign"] = np.array(
        [
            (g[0][kinds["elongated, away from the tile object"]] * s > ELONGATED).sum()
            for s in (1, -1)
        ]
    )
    snr = data["NGMIX_SNR_NOSHEAR"][k]
    for name in list(kinds)[:2]:
        q = kinds[name]
        note(name, p[q], g[0][q], g[1][q], snr[q])

    # The clear sky the tile owns, and holes in it
    circle_lists = selection.get("circles")
    points = grid()
    flat = points.reshape(-1, 2)
    pra, pdec = to_sky(tile, flat)
    clear = owned(tile, pra, pdec, tiles)
    clear[clear] = ~masked(inputs["masks"], pra[clear], pdec[clear], circle_lists)
    everything = to_plane(tile, ra[found], dec[found])
    clear_sky_row = (
        clear_row & ~masked({}, *position, circle_lists) if circle_lists else clear_row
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
    columns = [data[m].astype(bool) for m in inputs["masks"]]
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
    use = owned(tile, old["ra"], old["dec"], tiles) & (
        np.abs(q).max(1) < TILE_HALF - EDGE
    )
    use[use] = ~masked(inputs["masks"], old["ra"][use], old["dec"][use], circle_lists)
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
    # tiles of one row come closer toward the pole
    narrowing = 10 * np.tan(np.radians(center(tile)[1]))
    strip = (
        found
        & (data["NGMIX_FLAGS_NOSHEAR"] == 0)
        & (np.abs(full).max(1) > CELL_HALF - STRIP - narrowing)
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
    path, tile, inputs, tiles, out = args
    result = reduce_tile(path, tile, inputs, tiles)
    part = out / f".{tile}.npz"
    np.savez_compressed(part, **result)
    part.rename(out / f"{tile}.npz")
    return tile


def reduce_all(out, inputs, roots):
    """Reduce every tile below ``roots`` that ``out`` doesn't hold yet."""
    out.mkdir(parents=True, exist_ok=True)
    tiles = Path(inputs["tiles"]).read_text().split()
    paths = {
        p.stem.split("-")[1]: p
        for r in roots
        for p in Path(r).rglob("final_cat-???.???.hdf5")
    }
    jobs = [
        (p, t, inputs, tiles, out)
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


def overlaps(tiles, load):
    """Per tile, over the tiles it overlaps: rows compared, those the other
    tile also has, rows of the sample in both (each pair of tiles once), the
    sum of their shape differences, galaxies that both tiles' samples keep, and
    the first two again for rows near a border of the other tile's cells.

    ``load`` returns the ``strip_*`` arrays of a tile.
    """
    at = hpgeom.angle_to_vector(*np.transpose([center(t) for t in tiles]))
    near = cKDTree(at).query_ball_point(at, np.radians(0.75))
    strips = [load(t) for t in tiles]
    out = np.zeros((len(tiles), 8))
    inside = TILE_HALF - EDGE
    for a, tile in enumerate(tiles):
        s = strips[a]
        p = to_plane(tile, *s["strip_at"].T)
        base = np.abs(p).max(1) < inside
        for b in near[a]:
            t = strips[b]
            if b == a or not len(p) or not len(t["strip_at"]):
                continue
            there = to_plane(tiles[b], *s["strip_at"].T)
            both = base & (np.abs(there).max(1) < inside)
            r, j = cKDTree(to_plane(tile, *t["strip_at"].T)).query(
                p, distance_upper_bound=SAME
            )
            hit = np.isfinite(r)
            use = both & s["strip_use"] & (s["strip_snr"] > OVERLAP_SNR)
            out[a, :2] += use.sum(), (use & hit).sum()
            use &= near_border(there)
            out[a, 6:] += use.sum(), (use & hit).sum()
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
        "g1_sign",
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
    q["found by both tiles"] = jackknife(lambda a: ratio(a[1], a[0]), over)
    q["shape difference between tiles"] = jackknife(lambda a: ratio(a[3:5], a[2]), over)
    q["rows compared between tiles"] = over[:, 0].sum(), 0

    # tile, kind, quantity, group -> kind, group with the whole sample first
    add = lambda x: np.concatenate([x.sum(-1, keepdims=True), x], -1)  # noqa: E731
    w = add(d["count"][:, :, 0, 1])
    for i, name in enumerate(("seen in r alone", "elongated and away")):
        s = add(d["strange"][:, i])
        q[f"{name}: share"] = jackknife(lambda a, b: ratio(a[1], b), s, w)
        q[f"{name}: adds to g"] = jackknife(lambda a, b: ratio(a[2:4], b), s, w)
        q[f"{name}: rows"] = s[:, 0].sum(0), np.sqrt(s[:, 0].sum(0))
    q["elongated and away: g1 above and below 0"] = (
        d["g1_sign"].sum(0),
        np.sqrt(d["g1_sign"].sum(0)),
    )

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
        "missing from the other tile": (over[:, 0] - over[:, 1], over[:, 0]),
        "earlier galaxies lost": (d["previous"][:, 1], d["previous"][:, 0]),
        "seen in r alone": (d["strange"][:, 0, 0].sum(1), n[:, 0]),
        "elongated and away": (d["strange"][:, 1, 0].sum(1), n[:, 0]),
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
    "earlier galaxies lost": 1.5e-3,
}
"""What passes. ``adds to g``, a share of rows that may be no galaxies, holds
for the whole sample first, then the slices in magnitude."""
SCATTER = 4.0  # a tile this many times the scatter from the median is listed


def star_difference(q, ref):
    """How far rows around stars differ from the reference run's, in errors:
    ``(name, magnitude, distance)`` arrays of excess and shape."""
    out = {}
    for name in ("star excess", "star shape along", "star columns over rows"):
        (v, e), (rv, re) = q[name], ref[name]
        out[name] = ratio(v - np.array(rv, float), np.hypot(e, np.array(re, float)))
    return out


def verdicts(q, ref=None):
    """``(check, value, limit, passed)`` for every check; ``passed`` is None
    where it needs a reference and there is none."""
    rows = []

    def add(check, name, limit, scale=1, unit="", errors=0, base=0.0, below=False):
        v, e = (np.atleast_1d(np.asarray(x, float)) for x in q[name])
        e = np.broadcast_to(e, v.shape)
        text = ", ".join(f"{a * scale:.3g} ± {b * scale:.2g}" for a, b in zip(v, e))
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
        "Rows with S/N > 10 that the overlapping tile also has",
        "found by both tiles",
        LIMITS["found by both tiles"] if ref else None,
        100,
        "%",
        base=base,
    )
    limit(f"within 0.3% of {100 * base:.2f}%" if ref else "needs a reference")
    add(
        "Shape of the same galaxy in two tiles, difference (10⁻⁴)",
        "shape difference between tiles",
        LIMITS["shape difference between tiles"],
        1e4,
        errors=3,
    )
    limit("within 3 or three errors")
    for name in ("seen in r alone", "elongated and away"):
        v, e = (
            np.nan_to_num(x) for x in q[f"{name}: adds to g"]
        )  # a slice without rows
        rows.append([f"What rows {name} add to g1, g2 (10⁻⁴): all; {', '.join(GROUPS)}", "; ".join(f"{1e4 * a:.2f}, {1e4 * b:.2f} ± {1e4 * max(x):.2f}" for (a, b), x in zip(v.T, e.T)),
                     "all within 3, each slice within 1", bool((np.abs(v) < LIMITS["adds to g"]).all())])  # fmt: skip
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
                f"Rows around stars against the reference: largest of {cells} excesses, shapes, and excesses along the chip columns (errors)",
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
    for i, (name, color) in enumerate(
        (("seen in r alone", blue), ("elongated and away", orange))
    ):
        v, e = q[f"{name}: adds to g"]
        for c, marker in ((0, "o"), (1, "s")):
            a.errorbar(
                np.arange(5) + 0.15 * (2 * i + c - 1.5),
                1e4 * v[c],
                1e4 * e[c],
                fmt=marker,
                c=color,
                ms=5,
                lw=1.5,
                label=f"{name}, g{c + 1}",
            )
    for i, most in enumerate(1e4 * LIMITS["adds to g"]):
        a.fill_between(
            [i - 0.42, i + 0.42], -most, most, color="#e6e6e6", lw=0, zorder=0
        )
    a.axhline(0, c=soft, lw=0.8)
    a.set_xticks(range(5), ["all", *GROUPS])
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
        f"Seen in r alone: {q['seen in r alone: rows'][0][0]:.0f} rows. |g| > {ELONGATED} and over {AWAY:g}″ from the tile object: {q['elongated and away: rows'][0][0]:.0f}, of which g1 > {ELONGATED} for {q['elongated and away: g1 above and below 0'][0][0]:.0f} and g1 < −{ELONGATED} for {q['elongated and away: g1 above and below 0'][0][1]:.0f}.",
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
