"""Survey area from a HEALPix mask must ignore hp.UNSEEN (unobserved) pixels (#387)."""

import healpy as hp
import numpy as np
import pytest

from sp_validation.cosmo_val.catalog_characterization import (
    CatalogCharacterizationMixin,
)

NSIDE = 64
N_OBSERVED = 10  # Pixels with mask value 1; every other pixel is unobserved.


class _Stub(CatalogCharacterizationMixin):
    def __init__(self, mask_path):
        self.versions = ["v"]
        self.cc = {"v": {"mask": mask_path, "cov_th": {"tomo": {"mask": mask_path}}}}

    def print_start(self, *args, **kwargs):
        pass

    def print_done(self, *args, **kwargs):
        pass

    def print_magenta(self, *args, **kwargs):
        pass


@pytest.fixture
def partial_mask(tmp_path):
    """Store a cut-sky mask with explicit indices, as healpy writes partial maps.

    hp.read_map returns such a map as a full-sky array with hp.UNSEEN
    (-1.6375e30) in every pixel that is not listed in the file.
    """
    mask = np.full(hp.nside2npix(NSIDE), hp.UNSEEN)
    # High indices avoid healpy's unsupported int8 index columns.
    mask[-N_OBSERVED:] = 1.0
    path = tmp_path / "mask_partial.fits"
    hp.write_map(str(path), mask, partial=True, dtype=np.float64)
    expected = N_OBSERVED * hp.nside2pixarea(NSIDE, degrees=True)
    # Guard the fixture: the read-back must really carry the sentinel.
    back = hp.read_map(str(path), dtype=np.float64)
    assert np.sum(back == hp.UNSEEN) == hp.nside2npix(NSIDE) - N_OBSERVED
    return str(path), expected


def test_mask_area_excludes_unseen_pixels_in_calculate_area(partial_mask):
    """Protect CosmologyValidation.area when a version's config names a mask.

    This per-version area determines n_eff_gal and the covariance inputs.
    The mask has 10 observed pixels at NSIDE=64, so the correct area is
    10 * nside2pixarea(64) = 10 * 0.8393 deg^2 by construction.
    """
    path, expected = partial_mask
    stub = _Stub(path)
    stub.calculate_area()
    assert stub._area["v"] == pytest.approx(expected, rel=1e-12)


def test_mask_area_excludes_unseen_pixels_in_tomographic_area(partial_mask):
    """Protect the tomographic footprint area, read from ``cov_th.tomo.mask``."""
    path, expected = partial_mask
    assert _Stub(path).tomographic_area("v") == pytest.approx(expected, rel=1e-12)
