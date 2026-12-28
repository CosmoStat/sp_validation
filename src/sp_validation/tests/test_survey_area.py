"""cosmo_val survey areas agree with cs_util.cat for every mask form they read."""

import contextlib

import healpy as hp
import numpy as np
import pytest
from cs_util.cat import mask_area_deg2, occupied_area_deg2

from sp_validation.cosmo_val.catalog_characterization import (
    CatalogCharacterizationMixin,
)

NSIDE = 64
PIXAREA = hp.nside2pixarea(NSIDE, degrees=True)
RING_PIXELS = np.arange(100, 140)


class _Result:
    def __init__(self, ra, dec):
        self.dat_shear = {"RA": ra, "Dec": dec}

    @contextlib.contextmanager
    def temporarily_read_data(self, **_):
        yield


class _Stub(CatalogCharacterizationMixin):
    def __init__(self, cc, nside_mask=NSIDE, ra=None, dec=None):
        self.versions = list(cc)
        self.cc = cc
        self.nside_mask = nside_mask
        self.results = {ver: _Result(ra, dec) for ver in cc}

    def print_start(self, *args, **kwargs):
        pass

    def print_done(self, *args, **kwargs):
        pass

    def print_magenta(self, *args, **kwargs):
        pass


def _write(tmp_path, name, m, nest=False, dtype=None):
    path = str(tmp_path / name)
    hp.write_map(path, m, nest=nest, dtype=dtype or m.dtype)
    return path


def test_uint8_ring_and_nested_masks_give_the_same_area(tmp_path):
    ring = np.zeros(hp.nside2npix(NSIDE), np.uint8)
    ring[RING_PIXELS] = 1
    nested = ring[hp.nest2ring(NSIDE, np.arange(ring.size))]
    cc = {
        "ring": {"mask": _write(tmp_path, "ring.fits", ring)},
        "nest": {"mask": _write(tmp_path, "nest.fits", nested, nest=True)},
    }
    stub = _Stub(cc)
    stub.calculate_area()
    expected = RING_PIXELS.size * PIXAREA
    assert stub.area["ring"] == pytest.approx(expected, rel=1e-12)
    assert stub.area["nest"] == pytest.approx(expected, rel=1e-12)


def test_fractional_mask_with_unseen_sums_covered_fractions(tmp_path):
    m = np.full(hp.nside2npix(NSIDE), hp.UNSEEN)
    m[RING_PIXELS] = 0.5
    m[RING_PIXELS[:4]] = 1.0
    m[RING_PIXELS[-4:]] = 0.0
    path = _write(tmp_path, "frac.fits", m, dtype=np.float64)
    stub = _Stub({"v": {"mask": path}})
    stub.calculate_area()
    expected = (4 * 1.0 + (RING_PIXELS.size - 8) * 0.5) * PIXAREA
    assert stub.area["v"] == pytest.approx(expected, rel=1e-12)
    assert stub.area["v"] == pytest.approx(mask_area_deg2(path), rel=1e-12)


def test_occupancy_area_matches_binned_mask_and_cs_util():
    rng = np.random.default_rng(1)
    ra = rng.uniform(150.0, 152.0, 5000)
    dec = rng.uniform(30.0, 32.0, 5000)
    stub = _Stub({"v": {}}, nside_mask=256, ra=ra, dec=dec)
    stub.calculate_area()
    binned = stub._get_binned_catalog_mask("v")
    assert binned.size == hp.nside2npix(256)
    assert stub.area["v"] == pytest.approx(mask_area_deg2(binned), rel=1e-12)
    assert stub.area["v"] == occupied_area_deg2(ra, dec, nside=256)
