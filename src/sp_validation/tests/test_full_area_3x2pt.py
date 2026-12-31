"""Tests for sp_validation.full_area_3x2pt."""

import json

import numpy as np
import pytest
import yaml

from sp_validation import full_area_3x2pt as fa


def _make_fake_tile(path, rng, n=400, ra0=200.0, dec0=50.0, r_true=(0.8, 1.0)):
    """Create a synthetic rows.py tile .npz with known linear response in 2 seeing steps."""
    ra = ra0 + rng.uniform(-0.2, 0.2, n)
    dec = dec0 + rng.uniform(-0.2, 0.2, n)
    # Half sharp (FWHM=0.60 -> T_PSF = (0.60/2)^2 / ln(2)), half blurry (FWHM=0.90)
    fwhm = np.where(np.arange(n) < n // 2, 0.60, 0.90)
    t_psf = (fwhm / 2.0) ** 2 / np.log(2.0)
    r_gal = np.where(np.arange(n) < n // 2, r_true[0], r_true[1])

    sel = np.ones((5, n), dtype=bool)
    w = np.full((5, n), 2.0, dtype=np.float32)
    e1_0 = rng.normal(0.0, 0.2, n)
    e2_0 = rng.normal(0.0, 0.2, n)
    h = 0.01
    e1 = np.array(
        [e1_0, e1_0 + r_gal * h, e1_0 - r_gal * h, e1_0, e1_0], dtype=np.float32
    )
    e2 = np.array(
        [e2_0, e2_0, e2_0, e2_0 + r_gal * h, e2_0 - r_gal * h], dtype=np.float32
    )
    zb = np.linspace(0.15, 1.15, n)
    seen = np.ones(n, dtype=bool)
    np.savez(
        path,
        sel=sel,
        w=w,
        e1=e1,
        e2=e2,
        ra=ra,
        dec=dec,
        ngmix_t_psf_orig_noshear=t_psf,
        zb=zb,
        seen=seen,
    )


def test_build_sources_seeing_calibration_and_duplicates(tmp_path):
    rng = np.random.default_rng(42)
    rows_dir = tmp_path / "rows"
    rows_dir.mkdir()
    _make_fake_tile(rows_dir / "200.280.npz", rng, n=400, ra0=200.0, dec0=50.0)
    _make_fake_tile(rows_dir / "201.280.npz", rng, n=400, ra0=201.0, dec0=50.0)

    out_dir = tmp_path / "out"
    survey_tomo, rec = fa.build_sources(
        [str(rows_dir)],
        out_dir,
        psf_size_edges=(0.75,),
        min_tiles_for_seeing=2,
        min_step_count=50,
        workers=1,
    )
    assert rec["cells_applied"] is True
    assert rec["cross_tile_pairs_lt_0p5arcsec"] == 0
    r_all = np.array(rec["records"]["all"]["cells"]["R"])
    assert np.allclose(r_all[0], np.diag([0.8, 0.8]), atol=1e-3)
    assert np.allclose(r_all[1], np.diag([1.0, 1.0]), atol=1e-3)

    src = np.load(out_dir / "sources.npz")
    assert str(src["blind"]) == "unions"
    assert set(src.files) == {"ra", "dec", "e1", "e2", "w", "bin", "blind"}
    assert len(src["ra"]) == 800
    assert survey_tomo["tiles"]["all"] == 2
    assert json.loads((out_dir / "survey_tomo.json").read_text())["area_deg2"] > 0


def test_cross_tile_duplicate_guard_triggers():
    ra = np.array([10.0, 10.0, 11.0])
    dec = np.array([20.0, 20.0, 21.0])
    tid = np.array([0, 1, 1])
    with pytest.raises(RuntimeError, match="cross-tile duplicates"):
        fa.check_cross_tile_duplicates(ra, dec, tid, arcsec=0.5, max_fraction=0.01)


def test_rotate_shapes_preserves_amplitude():
    rng = np.random.default_rng(7)
    e1 = rng.normal(0.0, 0.25, 1000).astype(np.float32)
    e2 = rng.normal(0.0, 0.25, 1000).astype(np.float32)
    r1, r2 = fa._rotate_shapes(e1, e2, rng)
    assert np.allclose(e1**2 + e2**2, r1**2 + r2**2, atol=1e-5)
    assert abs(np.corrcoef(e1, r1)[0, 1]) < 0.1


def _make_fake_fiveband_final_cat(
    path, rng, *, tile_id, ra0, dec0, has_z, r_true, has_g=False, n=300
):
    """Create a synthetic five-band final_cat HDF5 with per-image photometry."""
    import h5py

    from sp_validation import response

    ra = ra0 + rng.uniform(-0.15, 0.15, n)
    dec = dec0 + rng.uniform(-0.15, 0.15, n)
    t_psf = np.full(n, (0.70 / 2.0) ** 2 / np.log(2.0), dtype=np.float64)
    h = 0.01
    g1_0 = rng.normal(0.0, 0.05, n)
    g2_0 = rng.normal(0.0, 0.05, n)
    deltas = {
        "ns": (0, 0),
        "p1": (r_true * h, 0),
        "m1": (-r_true * h, 0),
        "p2": (0, r_true * h),
        "m2": (0, -r_true * h),
    }

    with h5py.File(path, "w") as f:
        f.create_dataset("RA", data=ra)
        f.create_dataset("DEC", data=dec)
        f.create_dataset("XWIN_WORLD", data=ra)
        f.create_dataset("YWIN_WORLD", data=dec)
        f.create_dataset("MAG_AUTO", data=np.full(n, 22.0, dtype=np.float32))
        f.create_dataset("FLAGS", data=np.zeros(n, dtype=np.int16))
        f.create_dataset("PRIMARY", data=np.ones(n, dtype=bool))
        for mcol in (
            "MASK_4_Stars",
            "MASK_8_Manual",
            "MASK_1024_Maximask",
            "MASK_64_r",
        ):
            f.create_dataset(mcol, data=np.zeros(n, dtype=bool))
        f.create_dataset("N_EPOCH", data=np.full(n, 4, dtype=np.int16))
        f.create_dataset("NGMIX_N_EPOCH", data=np.full(n, 4, dtype=np.int16))
        f.create_dataset("TILE_ID", data=np.full(n, float(tile_id), dtype=np.float64))
        f.create_dataset("NUMBER", data=np.arange(1, n + 1, dtype=np.int32))
        f.create_dataset("NGMIX_SLOT", data=np.zeros(n, dtype=np.int16))
        f.create_dataset(
            "NGMIX_G1_PSF_ORIG_NOSHEAR", data=np.zeros(n, dtype=np.float64)
        )
        f.create_dataset(
            "NGMIX_G2_PSF_ORIG_NOSHEAR", data=np.zeros(n, dtype=np.float64)
        )
        f.create_dataset("NGMIX_T_PSF_ORIG_NOSHEAR", data=t_psf)
        for band in ("u", "g", "r", "i", "z", "z2"):
            f.create_dataset(f"EXTINCTION_{band}", data=np.zeros(n, np.float32))
        if has_z:
            tz = np.where(np.arange(n) < n // 2, 0.12, 0.25)
            f.create_dataset("NGMIX_T_PSF_RECONV_Z", data=tz)
            f.create_dataset("NGMIX_HSC_Z_NOSHEAR", data=np.ones(n, dtype=bool))
        if has_g:
            tg = np.where(np.arange(n) < n // 2, 0.11, 0.26)
            f.create_dataset("NGMIX_T_PSF_RECONV_G", data=tg)
            f.create_dataset("NGMIX_HSC_G_NOSHEAR", data=np.ones(n, dtype=bool))

        z_base = np.linspace(0.20, 1.10, n)
        for br in response.BRANCHES:
            s = response.SUFFIX[br]
            d1, d2 = deltas[br]
            f.create_dataset(f"NGMIX_FLAGS_{s}", data=np.zeros(n, dtype=np.int32))
            f.create_dataset(f"NGMIX_G1_{s}", data=(g1_0 + d1).astype(np.float32))
            f.create_dataset(f"NGMIX_G2_{s}", data=(g2_0 + d2).astype(np.float32))
            f.create_dataset(f"NGMIX_T_{s}", data=np.full(n, 0.30, dtype=np.float32))
            f.create_dataset(f"NGMIX_T_ERR_{s}", data=np.full(n, 0.02, np.float32))
            f.create_dataset(
                f"NGMIX_T_PSF_RECONV_{s}", data=np.full(n, 0.20, dtype=np.float32)
            )
            f.create_dataset(
                f"NGMIX_SNR_{s}",
                data=np.full(n, 25.0 if has_z else 20.0, dtype=np.float32),
            )
            if has_z or has_g:
                f.create_dataset(
                    f"NGMIX_SNR_R_{s}", data=np.full(n, 20.0, dtype=np.float32)
                )
            if has_z:
                f.create_dataset(
                    f"NGMIX_SNR_Z_{s}", data=np.full(n, 15.0, dtype=np.float32)
                )
            if has_g:
                f.create_dataset(
                    f"NGMIX_SNR_G_{s}", data=np.full(n, 18.0, dtype=np.float32)
                )
            f.create_dataset(f"Z_PHOT_{s}", data=z_base.astype(np.float32))
            for band in ("u", "g", "r", "i", "z", "z2"):
                f.create_dataset(
                    f"FLUX_AP_{band}_{s}", data=np.full(n, 10.0, dtype=np.float32)
                )
                f.create_dataset(
                    f"FLUXERR_AP_{band}_{s}", data=np.full(n, 1.0, dtype=np.float32)
                )


@pytest.mark.usefixtures("star_light")
def test_build_sources_fiveband_separates_tiles_by_fitted_bands(tmp_path):
    rng = np.random.default_rng(123)
    prod = tmp_path / "prod"
    prod.mkdir()
    _make_fake_fiveband_final_cat(
        prod / "final_cat-200.280.hdf5",
        rng,
        tile_id="200.280",
        ra0=200.0,
        dec0=50.0,
        has_z=True,
        r_true=0.80,
    )
    _make_fake_fiveband_final_cat(
        prod / "final_cat-201.280.hdf5",
        rng,
        tile_id="201.280",
        ra0=201.0,
        dec0=50.0,
        has_z=False,
        r_true=1.00,
    )
    _make_fake_fiveband_final_cat(
        prod / "final_cat-202.280.hdf5",
        rng,
        tile_id="202.280",
        ra0=202.0,
        dec0=50.0,
        has_z=True,
        has_g=True,
        r_true=0.90,
    )
    tiles_txt = tmp_path / "tiles.txt"
    tiles_txt.write_text("200.280\n201.280\n202.280\n")

    out = tmp_path / "out"
    survey_tomo, rec = fa.build_sources_fiveband(
        [str(prod)], str(tiles_txt), out, min_tiles_for_seeing=100, workers=1
    )
    assert rec["photometry"] == "own_fiveband_per_image"
    assert survey_tomo["tiles"]["strata"] == {"r": 1, "rgz": 1, "rz": 1}
    r_rz = np.array(rec["strata"]["rz"]["records"]["all"]["R"])
    r_ro = np.array(rec["strata"]["r"]["records"]["all"]["R"])
    # Separate strata get distinct response matrices (score weights depend on r+z S/N)
    assert np.all(np.isfinite(r_rz)) and np.all(np.isfinite(r_ro))
    assert abs(r_rz[0, 0] - r_ro[0, 0]) > 0.1
    src = np.load(out / "sources.npz")
    assert set(survey_tomo["samples"].keys()) == {"bin1", "bin2", "bin3", "bin4"}
    assert "all" in survey_tomo
    assert len(src["ra"]) == 900
    assert str(src["blind"]) == "unions"
    assert abs(np.average(src["e1"], weights=src["w"])) < 1e-5
    assert "g_share_edges" in rec["strata"]["rz"]["records"]["all"]["cells"]
    assert "g_share_edges" in rec["strata"]["r"]["records"]["all"]["cells"]


@pytest.mark.usefixtures("star_light")
def test_galaxies_that_miss_a_band_of_their_tile_have_their_own_response(tmp_path):
    import h5py

    path = tmp_path / "prod" / "final_cat-200.280.hdf5"
    path.parent.mkdir()
    _make_fake_fiveband_final_cat(
        path,
        np.random.default_rng(3),
        tile_id="200.280",
        ra0=200.0,
        dec0=50.0,
        has_z=True,
        has_g=True,
        r_true=0.80,
    )
    # Every second galaxy lacks g and responds 1.5 times as much, at equal PSF sizes.
    with h5py.File(path, "a") as f:
        lacks = np.arange(300) % 2 == 0
        f["NGMIX_HSC_G_NOSHEAR"][:] = ~lacks
        for s in ("NOSHEAR", "1P", "1M", "2P", "2M"):
            f[f"NGMIX_SNR_G_{s}"][:] = np.where(lacks, np.nan, 18.0).astype(np.float32)
        for g in ("G1", "G2"):
            own = f[f"NGMIX_{g}_NOSHEAR"][:]
            for s in ("1P", "1M", "2P", "2M"):
                e = f[f"NGMIX_{g}_{s}"][:]
                f[f"NGMIX_{g}_{s}"][:] = np.where(lacks, own + 1.5 * (e - own), e)
    tiles = tmp_path / "tiles.txt"
    tiles.write_text("200.280\n")
    _, rec = fa.build_sources_fiveband(
        [str(path.parent)],
        str(tiles),
        tmp_path / "out",
        min_tiles_for_seeing=1,
        workers=1,
    )
    cells = rec["strata"]["rgz"]["records"]["all"]["cells"]
    used = np.flatnonzero(cells["counts"])
    assert np.array(cells["counts"])[used].tolist() == [75] * 4
    R = np.array(cells["R"])[used].trace(axis1=1, axis2=2) / 2
    np.testing.assert_allclose(R[:2] / R[2:], 1.5, atol=0.1)


@pytest.mark.usefixtures("star_light")
def test_a_step_with_few_galaxies_takes_the_mean_of_its_psf_row(tmp_path):
    """Half of the galaxies lack g and respond more; each cell holds 25% of the
    sample and min_step_share is 0.3, so each falls back to its PSF-size row
    (50% of the sample), keeping g-fitted and g-absent responses distinct."""
    import h5py

    path = tmp_path / "prod" / "final_cat-200.280.hdf5"
    path.parent.mkdir()
    _make_fake_fiveband_final_cat(
        path,
        np.random.default_rng(3),
        tile_id="200.280",
        ra0=200.0,
        dec0=50.0,
        has_z=True,
        has_g=True,
        r_true=0.80,
    )
    with h5py.File(path, "a") as f:
        lacks = np.arange(300) % 2 == 0
        f["NGMIX_HSC_G_NOSHEAR"][:] = ~lacks
        for s in ("NOSHEAR", "1P", "1M", "2P", "2M"):
            f[f"NGMIX_SNR_G_{s}"][:] = np.where(lacks, np.nan, 18.0).astype(np.float32)
        for g in ("G1", "G2"):
            own = f[f"NGMIX_{g}_NOSHEAR"][:]
            for s in ("1P", "1M", "2P", "2M"):
                e = f[f"NGMIX_{g}_{s}"][:]
                f[f"NGMIX_{g}_{s}"][:] = np.where(lacks, own + 1.5 * (e - own), e)
    tiles = tmp_path / "tiles.txt"
    tiles.write_text("200.280\n")
    _, rec = fa.build_sources_fiveband(
        [str(path.parent)],
        str(tiles),
        tmp_path / "out",
        min_tiles_for_seeing=1,
        min_step_share=0.3,
        workers=1,
    )
    cells = rec["strata"]["rgz"]["records"]["all"]["cells"]
    used = np.flatnonzero(cells["counts"])
    assert max(cells["counts"]) == 75 and set(used) <= set(cells["fallback_steps"])
    R = np.array(cells["R"])[used].trace(axis1=1, axis2=2) / 2
    assert len(np.unique(R[:2])) == len(np.unique(R[2:])) == 1
    np.testing.assert_allclose(R[0] / R[2], 1.5, atol=0.1)


@pytest.mark.usefixtures("star_light")
def test_a_packed_build_measures_as_its_sources(tmp_path):
    """The command line builds the same sample from a run's folder and from the fetch
    manifest of its tiles, and the cosmic-shear suite, which reads the release layout,
    gets the shear that the 3x2pt estimators read in ``sources.npz``."""
    from sp_validation import bundle, fetch, response
    from sp_validation.io import Catalogue

    run = tmp_path / "run"
    run.mkdir()
    _make_fake_fiveband_final_cat(
        run / "final_cat-200.280.hdf5",
        np.random.default_rng(7),
        tile_id="200.280",
        ra0=200.0,
        dec0=50.0,
        has_z=True,
        r_true=0.80,
    )
    (run / "notes.log").write_text("not a tile")
    tiles = tmp_path / "tiles.txt"
    tiles.write_text("200.280\n")
    manifest = tmp_path / "tiles.json"
    fetch.main(
        [
            str(run),
            "--version",
            "x",
            "--files",
            "**/final_cat-*.hdf5",
            "--out",
            str(manifest),
        ]
    )
    assert [p.name for p in fetch.files(manifest)] == ["final_cat-200.280.hdf5"]

    build = ["build-sources-fiveband", "--survey-tiles", str(tiles), "--workers", "1"]
    fa.main([*build, "--products-root", str(run), "--out-dir", str(tmp_path / "dir")])
    packed = tmp_path / "sources.tar"
    fa.main([*build, "--products-root", str(manifest), "--out-dir", str(packed)])
    with bundle.reading(packed) as out:
        src = dict(np.load(out / "sources.npz"))
        folder = np.load(tmp_path / "dir" / "sources.npz")
        assert all(np.array_equal(src[k], folder[k]) for k in src)
        with Catalogue(out / "catalogs" / "calibrated") as cat:
            assert cat.record["weights"] == "des"
            data = cat.read(["e1", "e2", "w_des", "TOM_BIN_ID"])
            for b in np.unique(data["TOM_BIN_ID"]):
                m = data["TOM_BIN_ID"] == b
                g = response.calibrated_shear(
                    np.array([data["e1"][m], data["e2"][m]]),
                    data["w_des"][m],
                    response.sample_response(cat.record, "TOM_BIN_ID", b),
                    cat.record["R"],
                )
                same = src["bin"] == b - 1
                np.testing.assert_allclose(g[0], src["e1"][same], atol=1e-7)
                np.testing.assert_allclose(g[1], src["e2"][same], atol=1e-7)


@pytest.mark.usefixtures("star_light")
def test_r_limit_cuts_each_metacal_image_on_its_own_magnitude(tmp_path):
    """A galaxy that shear carries across the limit counts in the response of the
    images where it is brighter, and only the unsheared image decides who is a source."""
    import h5py

    path = tmp_path / "prod" / "final_cat-200.280.hdf5"
    path.parent.mkdir()
    _make_fake_fiveband_final_cat(
        path,
        np.random.default_rng(5),
        tile_id="200.280",
        ra0=200.0,
        dec0=50.0,
        has_z=True,
        r_true=0.80,
    )
    n_faint = dict(NOSHEAR=100, **{"1P": 90, "1M": 110, "2P": 100, "2M": 100})
    with h5py.File(path, "a") as f:
        for s, k in n_faint.items():
            f[f"FLUX_AP_r_{s}"][:k] = 10 ** (0.4 * (23.9 - 24.6))
            f[f"FLUXERR_AP_r_{s}"][:k] = 0.01
    tiles = tmp_path / "tiles.txt"
    tiles.write_text("200.280\n")
    selection = yaml.safe_load(
        (fa.ROOT / "config/calibration/mask_per_image_detection.yaml").read_text()
    )
    counts = {}
    for limit in (None, 24.5):
        out = tmp_path / str(limit)
        _, rec = fa.build_sources_fiveband(
            [str(path.parent)], str(tiles), out, r_limit=limit, workers=1
        )
        assert rec["r_limit"] == limit
        counts[limit] = len(np.load(out / "sources_all.npz")["ra"])
        res = fa._accumulate_one_fiveband_tile(
            (
                0,
                "200.280",
                str(path),
                selection,
                ["200.280"],
                fa.DEFAULT_FIVEBAND_BIN_EDGES,
                fa.DEFAULT_PSF_SIZE_EDGES,
                fa.DEFAULT_G_SHARE_EDGES,
                limit,
            )
        )
        per_image = res[-1][-1].sum(0).tolist()
        assert per_image == ([300] * 5 if limit is None else [200, 210, 190, 200, 200])
    assert counts == {None: 300, 24.5: 200}
    # Default r_limit matches the 3x2pt source cut (r < 24.5).
    out_def = tmp_path / "default"
    _, rec_def = fa.build_sources_fiveband([str(path.parent)], str(tiles), out_def, workers=1)
    assert rec_def["r_limit"] == 24.5
    assert len(np.load(out_def / "sources_all.npz")["ra"]) == 200
    assert yaml.safe_load((fa.ROOT / "config/calibration/nz/shapepipe_photometry.yaml").read_text())["z2_offset"] == -0.085


def test_joint_psf_and_response_cell_in_3x2pt():
    from sp_validation import response

    data = {
        "NGMIX_T_PSF_RECONV_NOSHEAR": np.array([0.20, 0.20, 0.25, 0.25]),
        "NGMIX_SNR_R_NOSHEAR": np.array([15.0, 15.0, 15.0, 15.0]),
        "NGMIX_T_PSF_RECONV_Z": np.array([np.nan, np.nan, 0.12, 0.35]),
        "NGMIX_SNR_Z_NOSHEAR": np.array([np.nan, np.nan, 15.0, 15.0]),
        "NGMIX_T_PSF_RECONV_G": np.array([np.nan, 0.10, np.nan, 0.50]),
        "NGMIX_SNR_G_NOSHEAR": np.array([np.nan, 20.0, np.nan, 15.0]),
    }
    area, g_share, z_fit = response.joint_psf(data)
    np.testing.assert_allclose(area[0], 0.20)
    np.testing.assert_allclose(area[1], (225 + 400) / (225 / 0.20 + 400 / 0.10))
    np.testing.assert_allclose(area[2], 2 / (1 / 0.25 + 1 / 0.12))
    np.testing.assert_allclose(area[3], 3 / (1 / 0.25 + 1 / 0.50 + 1 / 0.35))
    # Row 0: r-only, FWHM=0.744 -> s=0, g=0, z=0 -> 0
    # Row 1: r+g, FWHM=0.583 -> s=0, g=0.64 -> g_bin=3, z=0 -> (3*2+0)*2+0 = 12
    # Row 2: r+z, FWHM=0.669 -> s=0, g=0, z=1 -> (0*2+1)*2+0 = 2
    # Row 3: r+g+z, FWHM=0.969 -> s=1, g=1/3 -> g_bin=2, z=1 -> (2*2+1)*2+1 = 11
    st = response.response_cell(area, [0.80], g_share, [0.25, 0.45], z_fit)
    np.testing.assert_array_equal(st, [0, 12, 2, 11])
