"""Invariants of mask degrading and NEST mask saving.

Each test draws its inputs from a seeded random stream and checks the defining
property of the quantity, so it holds for any valid input, not one example.
"""

import importlib.util
from pathlib import Path

import healpy as hp
import healsparse as hsp
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
SEEDS = range(5)

_spec = importlib.util.spec_from_file_location(
    "_process_mask", REPO / "workflow" / "scripts" / "process_mask.py"
)
process_mask = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(process_mask)


def _random_coverage(rng, nside_sparse, target_nside):
    """NEST pixels at ``nside_sparse`` partially covering random parent pixels."""
    n_child = (nside_sparse // target_nside) ** 2
    parents = rng.choice(hp.nside2npix(target_nside), size=40, replace=False)
    children = parents[:, None] * n_child + np.arange(n_child)
    keep = rng.random(children.shape) < rng.random((len(parents), 1))
    return children[keep]


def _boolean_map(pixels, nside_sparse):
    mask = hsp.HealSparseMap.make_empty(
        nside_coverage=8, nside_sparse=nside_sparse, dtype=bool
    )
    mask[pixels] = True
    return mask


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize(
    "nside_sparse, target_nside", [(64, 32), (128, 32), (256, 32), (256, 128)]
)
def test_degrade_mask_is_covered_fraction(seed, nside_sparse, target_nside):
    """Each degraded pixel holds its covered-children fraction; area is conserved."""
    rng = np.random.default_rng(seed)
    pixels = _random_coverage(rng, nside_sparse, target_nside)

    degraded = process_mask.degrade_mask(
        _boolean_map(pixels, nside_sparse), target_nside, verbose=False
    )

    n_child = (nside_sparse // target_nside) ** 2
    expected = np.bincount(pixels // n_child, minlength=degraded.size) / n_child
    np.testing.assert_allclose(degraded, expected, atol=1e-7)
    np.testing.assert_allclose(
        process_mask.calculate_effective_area(degraded, target_nside),
        pixels.size * hp.nside2pixarea(nside_sparse, degrees=True),
        rtol=1e-6,
    )


def _centroid_offset_deg(ring_map, lon, lat):
    """Angle between a RING map's weighted centroid and the point (lon, lat)."""
    vec = np.array(hp.pix2vec(hp.get_nside(ring_map), np.arange(ring_map.size)))
    centroid = vec @ ring_map
    return np.degrees(hp.rotator.angdist(centroid, hp.ang2vec(lon, lat, lonlat=True)))


@pytest.mark.parametrize("seed", SEEDS)
def test_saved_mask_reads_back_in_place(tmp_path, seed):
    """A degraded mask saved with defaults reads back right in RING and NEST.

    A random cap is built in NEST, degraded and saved; a default (RING) read
    is the NEST array reordered, and its centroid stays on the cap centre.
    """
    rng = np.random.default_rng(seed)
    lon, lat = rng.uniform(0, 360), np.degrees(np.arcsin(rng.uniform(-1, 1)))
    radius = np.radians(rng.uniform(5, 40))
    nside_sparse, nside = 128, 64
    cap = hp.query_disc(
        nside_sparse, hp.ang2vec(lon, lat, lonlat=True), radius, nest=True
    )
    degraded = process_mask.degrade_mask(
        _boolean_map(cap, nside_sparse), nside, verbose=False
    )

    path = str(tmp_path / "mask.fits")
    process_mask.save_healpix_mask(degraded, path, nside, verbose=False)
    ring = hp.read_map(path)

    np.testing.assert_array_equal(ring, hp.reorder(degraded, n2r=True))
    np.testing.assert_array_equal(hp.read_map(path, nest=True), degraded)
    assert _centroid_offset_deg(ring, lon, lat) < 0.5
    # A NEST array read as RING scatters the cap; the centroid check sees it.
    assert _centroid_offset_deg(degraded, lon, lat) > 0.5
