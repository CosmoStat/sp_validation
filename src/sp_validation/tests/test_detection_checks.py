"""The detection checks find what was put into a small made-up catalogue."""

import h5py
import healsparse as hsp
import numpy as np
import numpy.testing as npt
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from astropy.coordinates import SkyCoord

from sp_validation import detection_checks as checks
from sp_validation import response, star_probability

A, B = "254.289", "255.289"  # neighbors along RA
TWINS, MISSING, LOST, ONLY_R, TRAIL = 60, 9, 30, 7, 40
IN_G = 11  # of the trail's rows, those that only g sees
SHEARS = 0.01 * np.array([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)])
G2 = 0.04  # variance of one shape component
HOLE = (-300.0, 200.0, 60.0)  # center and radius, arcsec, in tile A
LEAK, SHIFT, RESPONSE = 0.4, 0.01, 0.9


def sky(rng):
    """Galaxies over both tiles, half of them in pairs whose angle follows the
    PSF ellipticity, in tile A's plane."""
    p = np.stack(
        np.meshgrid(np.arange(-2900, 950, 15.0), np.arange(-950, 950, 15.0)), -1
    )
    p = p.reshape(-1, 2) + rng.uniform(-5, 5, (p.size // 2, 2))
    n = len(p)
    e = rng.normal(0, 0.05, (n, 2))
    # P(phi) = (1 + 2 LEAK e cos 2 (phi - phi_e)) has <cos 2 phi> = LEAK e
    phi = rng.uniform(0, np.pi, (n, 20))
    chance = 0.5 * (
        1 + 2 * LEAK * (e[:, :1] * np.cos(2 * phi) + e[:, 1:] * np.sin(2 * phi))
    )
    phi = phi[np.arange(n), np.argmax(rng.uniform(size=phi.shape) < chance, 1)]
    mate = p + 1.75 * np.column_stack([np.cos(phi), np.sin(phi)])
    far = np.hypot(*(p - HOLE[:2]).T) > HOLE[2] + 5
    return np.concatenate([p[far], mate[far]]), np.concatenate([e[far], e[far]])


def write_tile(path, tile, p, psf, g, drop=(), in_g=()):
    """One ``final_cat``; ``drop`` lists rows without a detection on 1P, ``in_g``
    those without light in r."""
    n = len(p)
    ra, dec = checks.to_sky(tile, p)
    one, zero = np.ones(n), np.zeros(n)
    cat = dict(
        NUMBER=np.arange(n), OBJECT_ID=np.arange(n), NGMIX_SLOT=zero.astype(int), TILE_ID=np.full(n, float(tile)),
        RA=ra, DEC=dec, FLAGS=zero.astype(int), MAG_AUTO=23 * one,
        N_EPOCH=3 * one, NGMIX_N_EPOCH=3 * one, MASK_4_Stars=zero.astype(bool),
    )  # fmt: skip
    cat |= {f"EXTINCTION_{b}": zero for b in star_probability.BANDS}
    for branch, shear in zip(response.BRANCHES, SHEARS):
        s, seen = response.SUFFIX[branch], g + RESPONSE * np.array(shear)
        cat |= {
            f"NGMIX_RA_{s}": ra, f"NGMIX_DEC_{s}": dec, f"NGMIX_DETECTED_{s}": one.astype(int),
            f"NGMIX_FLAGS_{s}": zero.astype(int), f"NGMIX_SNR_{s}": 20 * one, f"NGMIX_T_{s}": one,
            f"NGMIX_T_ERR_{s}": 0.05 * one,
            f"NGMIX_T_PSF_RECONV_{s}": one, f"NGMIX_G1_{s}": seen[:, 0], f"NGMIX_G2_{s}": seen[:, 1],
            f"NGMIX_G1_PSF_ORIG_{s}": psf[:, 0], f"NGMIX_G2_PSF_ORIG_{s}": psf[:, 1],
            f"NGMIX_T_PSF_ORIG_{s}": one, f"NGMIX_FLUX_{s}": 1000 * one,
            f"NGMIX_SNR_R_{s}": np.where(np.isin(np.arange(n), in_g), 1, 16), f"NGMIX_SNR_G_{s}": 12 * one,
        }  # fmt: skip
    cat["NGMIX_DETECTED_1P"] = np.where(np.isin(np.arange(n), drop), 0, 1)
    with h5py.File(path, "w") as f:
        for k, v in cat.items():
            f[k] = v


def photometry(only_r):
    one = np.ones(len(only_r))
    t = {"Z_PHOT_NOSHEAR": 0.5 * one}
    for s in response.SUFFIX.values():
        for b in star_probability.BANDS:
            t[f"FLUX_AP_{b}_{s}"] = one if b == "r" else 1.0 - only_r
            t[f"FLUXERR_AP_{b}_{s}"] = 0.1 * one
    return t


def write_parquet(path, columns):
    pq.write_table(pa.table(columns), path)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """The two tiles, reduced and added up."""
    d = tmp_path_factory.mktemp("checks")
    rng = np.random.default_rng(3)
    p, psf = sky(rng)
    # a bleed trail through the star at (0, 0)
    trail = np.column_stack([np.full(TRAIL, 1.0), np.linspace(-150, 150, TRAIL)])
    p, psf = np.concatenate([trail, p]), np.concatenate([np.zeros((TRAIL, 2)), psf])
    g = rng.normal(0, G2**0.5, p.shape).clip(-0.55, 0.55)
    g[:IN_G] = -0.8, 0
    inner = np.flatnonzero((np.abs(p) < 700).all(1))
    twins = p[inner[:TWINS]] + 0.2
    ra, dec = checks.to_sky(A, p)

    in_a = np.concatenate(
        [np.abs(p).max(1) < checks.TILE_HALF - 2, np.ones(TWINS, bool)]
    )
    pa, ga = np.concatenate([p, twins])[in_a], np.concatenate([g, g[:TWINS]])[in_a]
    psf_a = np.concatenate([psf, psf[inner[:TWINS]]])[in_a]
    only_r = np.zeros(len(p), bool)
    only_r[inner[-ONLY_R:]] = True
    twice_r = np.concatenate([only_r, only_r[inner[:TWINS]]])[in_a]
    # A has its photometry beside the catalogue, B in it
    ids = np.arange(len(twice_r))
    write_parquet(
        d / f"aperture_phot-{A}.parquet",
        dict(OBJECT_ID=ids, NGMIX_SLOT=0 * ids, **photometry(twice_r)),
    )
    in_middle = np.flatnonzero((np.abs(pa) < 700).all(1))
    write_tile(
        d / f"final_cat-{A}.hdf5",
        A,
        pa,
        psf_a,
        ga,
        drop=in_middle[-MISSING:],
        in_g=range(IN_G),
    )
    pb = checks.to_plane(B, ra, dec)
    in_b = (np.abs(pb).max(1) < checks.TILE_HALF - 2) & (
        rng.uniform(size=len(pb)) < 0.9
    )
    # B loses half the galaxies at the borders of its search cells
    in_b &= ~checks.near_border(pb) | (rng.uniform(size=len(pb)) < 0.5)
    write_tile(d / f"final_cat-{B}.hdf5", B, pb[in_b], psf[in_b], g[in_b] + SHIFT)

    with h5py.File(d / f"final_cat-{B}.hdf5", "a") as f:
        for name, values in photometry(only_r[in_b]).items():
            f[name] = values

    sky_map = hsp.HealSparseMap.make_empty(32, 32768, bool)
    sky_map.update_values_pos(
        *checks.to_sky(A, np.array([[500.0, 500.0]])), True, lonlat=True
    )
    sky_map.write(str(d / "mask.hsp"))
    extra = np.array(HOLE[:2]) + rng.uniform(-30, 30, (LOST, 2))
    old = np.concatenate([p, extra])
    for t in (A, B):
        r, q = checks.to_sky(A, old)
        np.savez(d / f"old-{t}.npz", ra=r, dec=q, w=np.ones(len(r)))
        r, q = checks.to_sky(A, np.array([[0.0, 0.0], [-1900.0, -300.0]]))
        np.savez(d / f"stars-{t}.npz", ra=r, dec=q, mag=np.array([13.0, 13.0]))
    metacal = dict(
        gal_snr="NGMIX_SNR", gal_snr_min_band="both", gal_snr_min=7, gal_snr_max=500, gal_rel_size_min=0.2,
        gal_rel_size_max=9, gal_size_corr_ell=False, weight_scheme="iv", sigma_eps_prior=0.3,
    )  # fmt: skip
    cut = [
        dict(col_name="overlap", label="", kind="equal", value=True),
        dict(col_name="MASK_4_Stars", label="", kind="equal", value=False),
        dict(col_name="MASK_STAR_LIGHT", label="", kind="equal", value=False),
        dict(col_name="NGMIX_N_EPOCH", label="", kind="greater_equal", value=1),
    ]
    # a mask that the catalogue has no column for
    maps = dict(MASK_STAR_LIGHT=str(d / "mask.hsp"))
    (d / "selection.yaml").write_text(
        yaml.safe_dump(dict(dat=cut, metacal=metacal, maps=maps))
    )
    inputs = dict(
        selection=str(d / "selection.yaml"),
        masks=dict(MASK_4_Stars=str(d / "mask.hsp")), stars=str(d / "stars-{tile}.npz"),
        previous=str(d / "old-{tile}.npz"),
    )  # fmt: skip
    checks.reduce_all(d / "out", inputs, [d])
    return d


def test_measures_what_was_put_in(run):
    tiles, d, q, each = checks.measure(run / "out")
    value = {k: v for k, (v, _) in q.items()}
    assert tiles == [A, B]
    n = q["rows"][0]
    npt.assert_allclose(value["twice"], TWINS / n)
    npt.assert_allclose(value["1p over 1m"], -MISSING / n)
    # Of A's rows B has 45% at its borders and 90% elsewhere, 84% in all; A has
    # all of B's: (0.45 + 0.84) / (0.90 + 0.84)
    npt.assert_allclose(value["found at the borders of search cells"], -0.26, atol=0.1)
    assert value["2p over 2m"] == value["twice between tiles"] == 0
    # the hole, and at most the distance to the galaxies around it
    empty = value["empty share"] * value["area"] * 3600
    assert np.pi * (65 / 60) ** 2 < empty < np.pi * (75 / 60) ** 2
    assert d["previous"][0, 1] == LOST
    assert value["seen in r alone: rows"][0] == ONLY_R
    # beyond 80 arcsec, 18 of the trail's rows on top of those by chance
    columns, _ = q["star columns over rows"]
    assert columns[1, -1] > 1
    # the rows missing on 1P alone, as an additive bias
    c, _ = q["c from the counts"]
    npt.assert_allclose(c, [-MISSING / n * G2 / (0.02 * RESPONSE**2), 0], rtol=0.05)
    slope, error = (x[1] for x in q["pair angle, PSF"])
    assert abs(slope - LEAK) < 3 * error and error < 0.15
    # the borders are 14% of the sky
    npt.assert_allclose(value["found by both tiles, close pairs"], 0.91, atol=0.02)
    npt.assert_allclose(value["one band alone: rows"], [0, IN_G, 0])
    npt.assert_allclose(
        value["one band alone: elongated, along u, along v"][1], [IN_G, 0, IN_G]
    )
    npt.assert_allclose(
        value["one band alone: adds to g"][1],
        [-0.8 * IN_G / n, 0],
        rtol=0.02,
        atol=1e-9,
    )
    npt.assert_allclose(value["shape difference between tiles"], -SHIFT, rtol=1e-3)


def test_page_says_what_failed(run):
    checks.write_page(run / "out", run / "first")
    rows = checks.write_page(run / "out", run / "page", run / "first" / "checks.json")
    passed = {r[0]: r[3] for r in rows}
    assert not passed["One galaxy twice on an image, within 0.8″"]
    assert passed["One galaxy in two tiles after the overlap cut"]
    assert passed["Galaxies of the earlier catalogue without a row"]
    text = (run / "page" / "checks.md").read_text()
    assert text.count("arcmin²\n") == 2  # the heading and the one hole
    assert (run / "page" / "checks.png").exists()


def test_the_ecliptic_lies_where_astropy_puts_it():
    ra, dec = np.array([10.0, 130.0, 210.0, 355.0]), np.array([5.0, 32.0, 60.0, -3.0])
    latitude, *along = checks.ecliptic(ra, dec)
    here = SkyCoord(ra, dec, unit="deg").barycentricmeanecliptic
    npt.assert_allclose(latitude, here.lat.deg, atol=0.01)
    next_to = SkyCoord(
        here.lon.deg + 0.01, here.lat.deg, unit="deg", frame=here.frame
    ).icrs
    west = ((ra - next_to.ra.deg + 180) % 360 - 180) * np.cos(np.radians(dec))
    d = np.column_stack([west, next_to.dec.deg - dec])
    npt.assert_allclose(along, checks.spin2(d), atol=0.01)


def test_asteroids_are_told_by_their_one_band_and_their_direction():
    """Ten trails that the cut on S/N in r takes out, five that it leaves, and
    galaxies, half of them far from the ecliptic."""
    n, out, left = 200, slice(0, 10), slice(10, 15)
    ra, dec = np.full(n, 20.0), np.where(np.arange(n) < 100, 5.0, 60.0)
    _, c, s = checks.ecliptic(ra, dec)
    snr_r, snr_g, g = np.full(n, 12.0), np.full(n, 12.0), np.zeros((2, n))
    snr_r[out], snr_r[left] = 1, 3
    for trails in (out, left):
        g[:, trails] = 0.5 * np.array([c, s])[:, trails]
    data = dict(NGMIX_RA_NOSHEAR=ra, NGMIX_DEC_NOSHEAR=dec, NGMIX_SNR_G_NOSHEAR=snr_g)
    columns = dict(g1=g[0], g2=g[1], snr=np.hypot(snr_r, snr_g), size=np.ones(n))
    table = response.unit_table((np.array([7.0, 500.0]), np.array([0.2, 9.0])))
    every = np.ones(n, bool)
    sums = checks.asteroid_sums(data, columns, every, snr_r >= 2, table, every)
    sample, in_g, in_z = sums
    npt.assert_allclose(sample[:, 0], [90, 100])
    npt.assert_allclose(in_g, [[5, 5, 2.5, 0], [15, 15, 7.5, 0]], atol=1e-12)
    assert not in_z.any()


def test_excess_around_stars_is_over_the_reference_and_over_chance():
    names = ("star excess", "star shape along", "star columns over rows")
    # below chance in both runs, above both, above chance but as the reference
    q = {k: (np.array([[-0.1, 0.5, 0.5]]), np.full((1, 3), 0.05)) for k in names}
    ref = {k: ([[-0.6, -0.1, 0.5]], [[0.05, 0.05, 0.05]]) for k in names}
    far = checks.star_difference(q, ref)
    for name in names[::2]:
        npt.assert_allclose(far[name], [[-2, 6 * 2**0.5, 0]])
    npt.assert_allclose(far["star shape along"], [[5 * 2**0.5, 6 * 2**0.5, 0]])


def test_close_pairs_are_apart_from_rows_that_stand_alone():
    """Tile B sees each pair as one row and lacks three of the single galaxies."""
    singles = np.column_stack([np.full(100, -905.0), np.linspace(-500, 500, 100)])
    pairs = np.column_stack([np.full(20, -890.0), np.linspace(-500, 500, 20)])
    rows = {
        A: np.concatenate([singles, pairs - [0, 0.75], pairs + [0, 0.75]]),
        B: np.concatenate([singles[3:], pairs]),
    }

    def load(tile):
        n = len(rows[tile])
        one = np.ones(n, bool)
        return dict(
            strip_at=np.column_stack(checks.to_sky(A, rows[tile])), strip_g=np.zeros((n, 2)),
            strip_snr=20.0 * one, strip_use=one, strip_sel=one, strip_own=~one,
        )  # fmt: skip

    compared, found, *_, alone, alone_found = checks.overlaps([A, B], load).sum(0)
    assert (compared, found) == (140 + 117, 97 + 97)
    assert (alone, alone_found) == (100 + 97, 97 + 97)


def test_tiles_that_share_more_than_their_strips():
    """Across right ascension 0 rows in a tile's middle lie in the other tile too,
    whose table keeps only its strips: they aren't compared."""
    tiles = "000.248", "596.248"
    grid = np.arange(-900.0, 901, 20)
    sky = checks.to_sky(tiles[0], np.stack(np.meshgrid(grid, grid), -1).reshape(-1, 2))

    def load(tile):
        kept = np.abs(checks.to_plane(tile, *sky)).max(1)
        kept = (kept > checks.strip_edge(tile)) & (kept < checks.TILE_HALF)
        one = np.ones(kept.sum(), bool)
        return dict(
            strip_at=np.column_stack(sky)[kept], strip_g=np.zeros((kept.sum(), 2)),
            strip_snr=20.0 * one, strip_use=one, strip_sel=one, strip_own=~one,
        )  # fmt: skip

    compared, found = checks.overlaps(tiles, load).sum(0)[:2]
    assert compared == found > 50


def test_pairs_told_apart_on_the_sheared_image():
    """Pairs seen as two beyond 1.7 arcsec on the image follow the shear."""
    rng = np.random.default_rng(5)
    n = 200_000
    phi, r = rng.uniform(0, np.pi, n), np.sqrt(rng.uniform(1.5**2, 2**2, n))
    d = r[:, None] * np.column_stack([np.cos(phi), np.sin(phi)])
    first = 10.0 * np.column_stack([np.arange(n), np.zeros(n)])
    sums = []
    for g1, g2 in SHEARS:
        seen = d @ np.array([[1 + g1, g2], [g2, 1 - g1]])
        two = np.hypot(*seen.T) > 1.7
        p = np.concatenate([first[two], first[two] + d[two]])
        sums.append(checks.pair_sums(p, np.zeros_like(p)))
    # <cos 2 phi> = g r0^2 / (r1^2 - r0^2) for a cut at r0 in a flat field to r1
    slope = checks.angle_slope(np.array(sums))[2, 1]
    npt.assert_allclose(slope, 1.7**2 / (2**2 - 1.7**2), rtol=0.05)


def test_additive_bias_shows_in_the_counts():
    """Galaxies kept with probability (1 + a e1) / 2 on each image: the uneven
    numbers of rows and the mean shape give the same c."""
    rng = np.random.default_rng(7)
    n, a = 1_000_000, 0.1
    e, chance = rng.normal(0, 0.25, (n // 2, 2)), rng.uniform(size=n // 2)
    # each galaxy again turned by 90 degrees, against shape noise
    e, chance = np.concatenate([e, -e]), np.tile(chance, 2)
    count = np.zeros((1, 5, 5))
    for b, shear in enumerate(SHEARS):
        seen = e + RESPONSE * shear
        seen = seen[chance < (1 + a * seen[:, 0]) / 2]
        one = np.ones(len(seen))
        count[0, b] = [len(seen), *(x.sum() for x in (one, *seen.T, (seen**2).mean(1)))]
    from_counts, from_shapes = checks.additive(count)
    npt.assert_allclose(from_shapes, [a * 0.25**2 / RESPONSE, 0], atol=5e-4)
    npt.assert_allclose(from_counts, from_shapes, atol=5e-4)


def test_a_lost_search_cell_is_counted():
    rng = np.random.default_rng(11)
    rows = rng.uniform(-checks.TILE_HALF, checks.TILE_HALF, (60_000, 2))
    points = checks.grid().reshape(-1, 2)
    clear = np.ones(len(points), bool)
    lost = np.abs(rows - checks.CELL * np.array([5, -8])).max(1) < checks.CELL / 2
    before, _, cells = checks.empty_cells(points, clear, rows)
    after, moved, _ = checks.empty_cells(points, clear, rows[~lost])
    assert (before, after) == (0, 1) and moved < 0.4
    assert cells == 68**2
