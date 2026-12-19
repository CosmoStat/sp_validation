"""Occupied-pixel footprints of a calibrated sample."""

import healpy as hp
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from sp_validation.sample.footprint import NSIDE, main


def test_tomo_footprint_keeps_whole_tiles_with_a_binned_galaxy(tmp_path):
    """Tile 1 has one binned galaxy and keeps both its pixels; tile 2 has
    none and drops out of the tomographic footprint only."""
    ra = np.array([10.0, 10.5, 50.0])
    dec = np.array([5.0, 5.5, -20.0])
    table = pa.table(
        {"RA": ra, "Dec": dec, "TOM_BIN_ID": [0, 3, 0], "TILE_ID": [1, 1, 2]}
    )
    dataset = tmp_path / "sample" / "catalogs" / "calibrated" / "dataset" / "Norder=0"
    dataset.mkdir(parents=True)
    pq.write_table(table, dataset / "part.parquet")

    full, tomo = tmp_path / "full.fits", tmp_path / "tomo.fits"
    main([str(tmp_path / "sample"), "--full", str(full), "--tomo", str(tomo)])

    pix = hp.ang2pix(NSIDE, ra, dec, lonlat=True)
    assert set(np.flatnonzero(hp.read_map(full, dtype=np.uint8))) == set(pix)
    assert set(np.flatnonzero(hp.read_map(tomo, dtype=np.uint8))) == set(pix[:2])
