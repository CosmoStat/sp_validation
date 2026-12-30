"""Tests for :mod:`sp_validation.hats_to_fits`."""

import lsdb
import numpy as np
import pandas as pd
import pytest
from astropy.io import fits
from astropy.table import Table

from sp_validation import hats, hats_to_fits


def _make_hats(tmp_path):
    rng = np.random.default_rng(7)
    n = 40
    ra = np.concatenate([rng.uniform(195.0, 196.0, 20), rng.uniform(210.0, 211.0, 20)])
    dec = np.concatenate([rng.uniform(35.0, 36.0, 20), rng.uniform(45.0, 46.0, 20)])
    df = pd.DataFrame(
        {
            "RA": ra,
            "Dec": dec,
            "e1": np.where(np.arange(n) == 3, np.nan, rng.normal(0, 0.2, n)).astype(
                np.float32
            ),
            "e2": rng.normal(0, 0.2, n).astype(np.float64),
            "N_EPOCH": np.arange(n, dtype=np.int16),
            "SIGNED_BYTE": pd.array(
                [i % 4 if i != 5 else pd.NA for i in range(n)], dtype="Int8"
            ),
            "TILE_ID": [f"{100 + i}.200" if i != 7 else None for i in range(n)],
            "FLAG_OK": pd.array(
                [bool(i % 2) if i != 9 else pd.NA for i in range(n)], dtype="boolean"
            ),
        }
    )
    target = tmp_path / "calibrated"
    cat = lsdb.from_dataframe(df, ra_column="RA", dec_column="Dec")
    hats.write_hats(cat, target, overwrite=True)
    return target, df


def test_export_all_columns_matches_hats(tmp_path):
    cat_dir, _ = _make_hats(tmp_path)
    out = tmp_path / "all.fits"
    result = hats_to_fits.export_hats_to_fits(cat_dir, out, workers=1, progress=False)
    assert result["files"] == [out]

    expected = lsdb.open_catalog(cat_dir).compute().reset_index(drop=True)
    got = Table.read(out)
    assert len(got) == len(expected) == result["n_rows"]
    assert list(got.colnames) == list(expected.columns)

    np.testing.assert_allclose(got["RA"], expected["RA"].to_numpy(), rtol=0, atol=0)
    np.testing.assert_allclose(
        got["e1"],
        expected["e1"].to_numpy(dtype=np.float32, na_value=np.nan),
        equal_nan=True,
    )
    np.testing.assert_array_equal(got["N_EPOCH"], expected["N_EPOCH"].to_numpy())
    # Signed int8 widened to int16 (big-endian in FITS) with null preserved as masked value.
    assert got["SIGNED_BYTE"].dtype.kind == "i" and got["SIGNED_BYTE"].dtype.itemsize == 2
    exp_mask = expected["SIGNED_BYTE"].isna().to_numpy()
    np.testing.assert_array_equal(np.ma.getmaskarray(got["SIGNED_BYTE"]), exp_mask)
    np.testing.assert_array_equal(
        np.asarray(got["SIGNED_BYTE"])[~exp_mask],
        expected["SIGNED_BYTE"].dropna().to_numpy(dtype=np.int16),
    )
    exp_str = expected["TILE_ID"].fillna("").to_numpy(dtype=str)
    np.testing.assert_array_equal(np.asarray(got["TILE_ID"], dtype=str), exp_str)


def test_export_region_columns_where_and_chunking(tmp_path):
    cat_dir, _ = _make_hats(tmp_path)

    # Box search with a column subset that omits RA/Dec.
    box_out = tmp_path / "box.fits"
    res = hats_to_fits.export_hats_to_fits(
        cat_dir,
        box_out,
        columns=["e1", "N_EPOCH"],
        box=(194.5, 196.5, 34.5, 36.5),
        where="N_EPOCH >= 5",
        workers=1,
        progress=False,
    )
    assert res["n_rows"] == 15
    with fits.open(box_out) as hdul:
        assert list(hdul[1].columns.names) == ["e1", "N_EPOCH"]
        assert len(hdul[1].data) == 15
        assert hdul[1].data["N_EPOCH"].min() >= 5

    # Cone search via CLI.
    cone_out = tmp_path / "cone.fits"
    hats_to_fits.main(
        [
            str(cat_dir),
            str(cone_out),
            "--columns",
            "RA,Dec,e2",
            "--cone",
            "210.5",
            "45.5",
            "1.0",
            "--workers",
            "1",
        ]
    )
    cone_tbl = Table.read(cone_out)
    assert len(cone_tbl) == 20
    assert list(cone_tbl.colnames) == ["RA", "Dec", "e2"]

    # Directory output split across files by --rows-per-file.
    chunk_dir = tmp_path / "chunks"
    chunk_res = hats_to_fits.export_hats_to_fits(
        cat_dir,
        chunk_dir,
        columns=["RA", "Dec"],
        rows_per_file=15,
        workers=2,
        progress=False,
    )
    assert len(chunk_res["files"]) == 3
    counts = [len(Table.read(path)) for path in chunk_res["files"]]
    assert counts == [15, 15, 10]


def test_list_columns_and_unknown_column(tmp_path, capsys):
    cat_dir, _ = _make_hats(tmp_path)
    hats_to_fits.main([str(cat_dir), "--list-columns"])
    listed = capsys.readouterr().out.strip().splitlines()
    assert "RA" in listed and "e1" in listed

    with pytest.raises(ValueError, match="NO_SUCH_COL"):
        hats_to_fits.export_hats_to_fits(
            cat_dir, tmp_path / "bad.fits", columns=["NO_SUCH_COL"], progress=False
        )
