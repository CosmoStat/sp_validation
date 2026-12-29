"""Star and PSF HATS assembly: cross-match assigns OBJECT_ID and selects PSF stars."""

import hashlib
import json

import h5py
import lsdb
import numpy as np
import numpy.testing as npt
import pandas as pd
import pyarrow as pa
from hats.io.validation import is_valid_catalog

from sp_validation import io
from sp_validation.assembly import stars as stars_mod
from sp_validation.assembly.object_id import OBJECT_ID
from sp_validation.hats import write_hats
from sp_validation.sample import snapshot


def _make_inputs(root):
    """Write a synthetic shapes HATS catalogue, a snapshot, and an HDF5 star catalogue."""
    rng = np.random.default_rng(11)
    n_obj = 300
    ra = rng.uniform(180.0, 185.0, n_obj)
    dec = rng.uniform(30.0, 35.0, n_obj)
    ids = 24237 * 10**6 + np.arange(1, n_obj + 1, dtype=np.int64)
    flags = np.zeros(n_obj, dtype=np.int16)
    flags[:10] = 4  # fails FLAGS == 0
    mcal_flags = np.zeros(n_obj, dtype=np.int32)
    mcal_flags[10:15] = 1
    g1_psf = rng.normal(0.0, 0.02, n_obj)
    g2_psf = rng.normal(0.0, 0.02, n_obj)
    g1_psf[15:18] = -10.0  # invalid PSF
    masks = {col: np.zeros(n_obj, dtype=bool) for col in stars_mod.PSF_MASK_COLUMNS}
    masks["MASK_4_Stars"][18:22] = True
    # Every object has a used epoch on CCD 1 of exposure 2074309; objects
    # 30..49 also have one on CCD 1 of 2074310, unused (PSF flagged) for 35..37.
    epochs = {}
    for k in range(1, 13):
        epochs[f"EXP_ID_{k}"] = np.full(n_obj, -1, dtype=np.int32)
        epochs[f"CCD_{k}"] = np.full(n_obj, -1, dtype=np.int32)
        epochs[f"HSM_FLAG_PSF_{k}"] = np.ones(n_obj, dtype=np.int16)
    epochs["EXP_ID_1"][:], epochs["CCD_1"][:], epochs["HSM_FLAG_PSF_1"][:] = (
        2074309,
        1,
        0,
    )
    epochs["EXP_ID_2"][30:50], epochs["CCD_2"][30:50] = 2074310, 1
    epochs["HSM_FLAG_PSF_2"][30:50] = 0
    epochs["HSM_FLAG_PSF_2"][35:38] = 1

    shape_df = pd.DataFrame(
        {
            "XWIN_WORLD": ra,
            "YWIN_WORLD": dec,
            OBJECT_ID: pd.Series(ids, dtype=pd.ArrowDtype(pa.int64())),
            "FLAGS": flags,
            "NGMIX_MCAL_FLAGS": mcal_flags,
            "NGMIX_G1_PSF_ORIG_NOSHEAR": g1_psf,
            "NGMIX_G2_PSF_ORIG_NOSHEAR": g2_psf,
            **masks,
            **epochs,
        }
    )
    shapes_dir = root / "shapes"
    write_hats(
        lsdb.from_dataframe(
            shape_df,
            ra_column="XWIN_WORLD",
            dec_column="YWIN_WORLD",
            lowest_order=5,
            highest_order=5,
            drop_empty_siblings=False,
        ),
        shapes_dir,
        name="shapes",
    )

    # Single-exposure stars: 2 exposures seeing objects 0..49 (some seen twice),
    # plus 3 unmatched stars offset by 10 arcsec.
    exp1_idx = np.arange(0, 40)
    exp2_idx = np.arange(20, 50)
    unmatched_ra = np.array([180.0, 182.5, 184.9])
    unmatched_dec = np.array([30.0, 32.5, 34.9]) + 10.0 / 3600.0
    star_dtype = np.dtype(
        [
            ("RA", "f8"),
            ("DEC", "f8"),
            ("HSM_G1_PSF", "f8"),
            ("HSM_G2_PSF", "f8"),
            ("MAG", "f4"),
            ("CCD_NB", "i4"),
        ]
    )

    def _pack(r, d):
        arr = np.zeros(len(r), dtype=star_dtype)
        arr["RA"] = r
        arr["DEC"] = d
        arr["HSM_G1_PSF"] = 0.01
        arr["HSM_G2_PSF"] = -0.01
        arr["MAG"] = 19.5
        arr["CCD_NB"] = 1
        return arr

    star_h5 = root / "full_starcat_latest.hdf5"
    with h5py.File(star_h5, "w") as handle:
        grp = handle.create_group("exposures")
        # Tiny 0.02 arcsec astrometric jitter well inside 0.5 arcsec.
        grp.create_dataset(
            "2074309",
            data=_pack(ra[exp1_idx] + 0.02 / 3600.0, dec[exp1_idx]),
        )
        grp.create_dataset(
            "2074310",
            data=_pack(
                np.concatenate([ra[exp2_idx] - 0.02 / 3600.0, unmatched_ra]),
                np.concatenate([dec[exp2_idx], unmatched_dec]),
            ),
        )
        handle.attrs["n_exposures"] = 2

    snap = root / "run1-snap3"
    snap.mkdir()
    manifest = dict(status="complete", tiles={"024.237": {"objects": n_obj}})
    (snap / "MANIFEST.json").write_text(json.dumps(manifest))
    sha = hashlib.sha256((snap / "MANIFEST.json").read_bytes()).hexdigest()
    return star_h5, shapes_dir, snap, sha, shape_df


def test_build_writes_stars_with_object_id_and_psf_via_lsdb(tmp_path):
    star_h5, shapes_dir, snap, sha, shape_df = _make_inputs(tmp_path)
    out = tmp_path / "release"

    summary = stars_mod.build(
        star_h5, shapes_dir, out, snapshot=snap, radius_arcsec=0.5, workers=1
    )

    stars_dir = out / "catalogs" / "stars"
    psf_dir = out / "catalogs" / "psf"
    assert is_valid_catalog(stars_dir, strict=True)
    assert is_valid_catalog(psf_dir, strict=True)

    # 40 + 30 = 70 matched star rows (50 unique objects), 3 unmatched rows -> 73 total.
    assert summary["n_stars"] == 73
    assert summary["n_matched"] == 70
    assert summary["n_unique_objects"] == 50
    # Objects 0..21 fail FLAGS / NGMIX_MCAL_FLAGS / invalid PSF / MASK_4_Stars -> 28 valid PSF stars.
    assert summary["n_psf"] == 28

    # Both catalogues carry snapshot provenance and code_commit.
    expected_snap = dict(name="run1-snap3", tiles=1, manifest_sha256=sha)
    assert snapshot.recorded(stars_dir) == expected_snap
    assert snapshot.recorded(psf_dir) == expected_snap

    # Stars catalogue carries EXPOSURE and nullable OBJECT_ID.
    stars_df = lsdb.open_catalog(stars_dir, columns="all").compute()
    assert "EXPOSURE" in stars_df.columns
    assert set(stars_df["EXPOSURE"].tolist()) == {2074309, 2074310}
    assert stars_df[OBJECT_ID].isna().sum() == 3
    matched_ids = set(stars_df[OBJECT_ID].dropna().astype(int).tolist())
    assert matched_ids == set(shape_df[OBJECT_ID].iloc[:50].astype(int).tolist())

    # PSF catalogue holds RA, Dec, e1, e2, OBJECT_ID of the 28 valid unique stars.
    psf_arr = io.read_catalogue(psf_dir)
    assert set(psf_arr.dtype.names) >= {"RA", "Dec", "e1", "e2", OBJECT_ID}
    assert len(psf_arr) == 28
    expected_psf = shape_df.iloc[22:50].set_index(OBJECT_ID)
    order = psf_arr[OBJECT_ID]
    npt.assert_allclose(
        psf_arr["e1"], expected_psf.loc[order, "NGMIX_G1_PSF_ORIG_NOSHEAR"]
    )
    npt.assert_allclose(
        psf_arr["e2"], expected_psf.loc[order, "NGMIX_G2_PSF_ORIG_NOSHEAR"]
    )

    # Also accepts an existing HATS star catalogue as input.
    out2 = tmp_path / "release2"
    summary2 = stars_mod.build(
        stars_dir, shapes_dir, out2, snapshot=snap, radius_arcsec=0.5, workers=1
    )
    assert summary2["n_stars"] == 73
    assert summary2["n_matched"] == 70
    assert summary2["n_psf"] == 28


def test_build_leaves_out_stars_and_psf_objects_on_listed_ccds(tmp_path):
    star_h5, shapes_dir, snap, _, shape_df = _make_inputs(tmp_path)
    ccd_list = tmp_path / "ccds.csv"
    ccd_list.write_text("# a comment line\nexp,ccd,reason\n2074310,1,test\n")

    summary = stars_mod.build(
        star_h5, shapes_dir, tmp_path / "release", snapshot=snap, ccd_list=ccd_list
    )

    # Exposure 2074310's 33 star rows are on the listed CCD; 2074309's 40 stay.
    assert summary["n_stars"] == 40
    assert summary["n_unique_objects"] == 40
    stars_df = lsdb.open_catalog(
        tmp_path / "release/catalogs/stars", columns="all"
    ).compute()
    assert set(stars_df["EXPOSURE"].tolist()) == {2074309}

    # Of the valid PSF stars 22..39, objects 30..39 used an epoch on the listed
    # CCD, except 35..37, whose epoch there is flagged and unused.
    psf_ids = sorted(io.read_catalogue(tmp_path / "release/catalogs/psf")[OBJECT_ID])
    expected = shape_df[OBJECT_ID].to_numpy()[[*range(22, 30), 35, 36, 37]]
    npt.assert_array_equal(psf_ids, sorted(expected))


def test_build_keeps_only_certain_single_stars(tmp_path):
    """Binaries (1) and stars not certainly single (2) stay out of the release."""
    star_h5, shapes_dir, snap, _, _ = _make_inputs(tmp_path)
    with h5py.File(star_h5, "r+") as handle:
        group = handle["exposures"]
        for name in list(group):
            rows = group[name][:]
            marked = np.zeros(len(rows), rows.dtype.descr + [("GAIA_BINARY", "i2")])
            for column in rows.dtype.names:
                marked[column] = rows[column]
            marked["GAIA_BINARY"][:5] = [1, 1, 2, 2, 2]
            del group[name]
            group.create_dataset(name, data=marked)

    summary = stars_mod.build(star_h5, shapes_dir, tmp_path / "out", snapshot=snap)

    assert summary["n_stars"] == 73 - 2 * 5
    stars = lsdb.open_catalog(tmp_path / "out/catalogs/stars", columns="all").compute()
    assert set(stars["GAIA_BINARY"].tolist()) == {0}


def test_a_star_with_neighbours_gives_the_psf_catalogue_its_own_row(tmp_path):
    """Detected on each metacal image, a star's neighbours carry its OBJECT_ID, and
    can come first among its rows; the next tile holds it under another OBJECT_ID."""
    star_h5, _, snap, _, shapes = _make_inputs(tmp_path)
    cos = np.cos(np.radians(shapes["YWIN_WORLD"]))
    own = shapes.assign(
        RA=shapes["XWIN_WORLD"],
        DEC=shapes["YWIN_WORLD"],
        NGMIX_SLOT=1,
        TILE_OBJECT_DIST=0.03,
        PRIMARY=True,
    )
    neighbour = own.assign(
        RA=own["RA"] + 2 / 3600 / cos,
        NGMIX_SLOT=0,
        TILE_OBJECT_DIST=2.0,
        NGMIX_G1_PSF_ORIG_NOSHEAR=0.5,
    )
    # Of star 49 only the neighbour is measured.
    lone = own[OBJECT_ID] == own[OBJECT_ID][49]
    other_tile = own.assign(PRIMARY=False, NGMIX_G1_PSF_ORIG_NOSHEAR=0.7)
    other_tile[OBJECT_ID] += 10**6
    rows = pd.concat([neighbour, own[~lone], other_tile], ignore_index=True)
    write_hats(
        lsdb.from_dataframe(
            rows, ra_column="RA", dec_column="DEC", lowest_order=5, highest_order=5
        ),
        tmp_path / "per_image",
        name="per_image",
    )

    stars_mod.build(star_h5, tmp_path / "per_image", tmp_path / "out", snapshot=snap)

    psf = np.sort(io.read_catalogue(tmp_path / "out/catalogs/psf"), order=OBJECT_ID)
    expected = shapes.iloc[22:49]
    npt.assert_array_equal(psf[OBJECT_ID], expected[OBJECT_ID])
    npt.assert_allclose(psf["e1"], expected["NGMIX_G1_PSF_ORIG_NOSHEAR"])
