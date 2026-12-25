"""Tests for sp_validation.image_sims (truth matching, per-z-bin m, staging, masks)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import h5py
import lsdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import yaml
from astropy.io import fits
from astropy.table import Table
from hats.pixel_math.spatial_index import SPATIAL_INDEX_COLUMN, compute_spatial_index
from numpy.lib import recfunctions as rfn

from sp_validation import response
from sp_validation.hats import write_hats
from sp_validation.image_sims import (
    accumulate_simulation,
    apply_star_mask,
    assign_bins_true_z,
    load_stars,
    load_truth,
    match_truth,
    stage,
)
from sp_validation.sample import pipeline

REPO = Path(__file__).resolve().parents[3]


def _load_manifest_script():
    path = REPO / "workflow" / "scripts" / "im_build_manifest.py"
    spec = importlib.util.spec_from_file_location("im_build_manifest", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _selection():
    with open(REPO / "config" / "calibration" / "mask_v2.0_im_sim.yaml") as fh:
        return yaml.safe_load(fh)


def _write_truth_fits(path, ra, dec, z_true, mag_r=None):
    if mag_r is None:
        mag_r = np.full(len(ra), 22.0, dtype=float)
    flux = 10.0 ** (-0.4 * (np.asarray(mag_r, float) - 30.0))
    tbl = Table(
        {
            "ID": np.arange(len(ra), dtype=np.int64),
            "RA": np.asarray(ra, float),
            "DEC": np.asarray(dec, float),
            "Z_TRUE": np.asarray(z_true, float),
            "MAG_R": np.asarray(mag_r, float),
            "FLUX_ZP30": flux,
        }
    )
    tbl.write(path, format="fits", overwrite=True)


def _synthetic_branch_table(
    ra,
    dec,
    tile_ids,
    g_true_per_obj,
    r_true=0.8,
    step=0.01,
):
    """Build a minimal v2-grammar ShapePipe structured array with known shear."""
    n = len(ra)
    rng = np.random.default_rng(42)
    e1_int = rng.normal(0.0, 0.02, n)
    e2_int = rng.normal(0.0, 0.02, n)
    g1_in, g2_in = g_true_per_obj

    dtype = [
        ("TILE_ID", "S7"),
        ("NUMBER", "i4"),
        ("N_EPOCH", "i4"),
        ("FLAGS", "i4"),
        ("PRIMARY", "?"),
        ("XWIN_WORLD", "f8"),
        ("YWIN_WORLD", "f8"),
        ("MAG_AUTO", "f8"),
        ("NGMIX_MCAL_TYPES_FAIL", "i4"),
        ("NGMIX_N_EPOCH", "i4"),
        ("NGMIX_G1_PSF_ORIG_NOSHEAR", "f8"),
        ("NGMIX_G2_PSF_ORIG_NOSHEAR", "f8"),
        ("NGMIX_T_PSF_ORIG_NOSHEAR", "f8"),
    ]
    for b in response.BRANCHES:
        sfx = response.SUFFIX[b]
        dtype += [
            (f"NGMIX_FLAGS_{sfx}", "i4"),
            (f"NGMIX_G1_{sfx}", "f8"),
            (f"NGMIX_G2_{sfx}", "f8"),
            (f"NGMIX_FLUX_{sfx}", "f8"),
            (f"NGMIX_FLUX_ERR_{sfx}", "f8"),
            (f"NGMIX_T_{sfx}", "f8"),
            (f"NGMIX_T_PSF_RECONV_{sfx}", "f8"),
        ]

    arr = np.zeros(n, dtype=dtype)
    arr["TILE_ID"] = np.asarray(tile_ids, dtype="S7")
    arr["NUMBER"] = np.arange(1, n + 1, dtype=np.int32)
    arr["N_EPOCH"] = 4
    arr["FLAGS"] = 0
    arr["PRIMARY"] = True
    arr["XWIN_WORLD"] = ra
    arr["YWIN_WORLD"] = dec
    arr["MAG_AUTO"] = 22.0
    arr["NGMIX_MCAL_TYPES_FAIL"] = 0
    arr["NGMIX_N_EPOCH"] = 4
    arr["NGMIX_G1_PSF_ORIG_NOSHEAR"] = 0.01
    arr["NGMIX_G2_PSF_ORIG_NOSHEAR"] = -0.01
    arr["NGMIX_T_PSF_ORIG_NOSHEAR"] = 0.18

    shifts = {
        "ns": (0.0, 0.0),
        "p1": (+step, 0.0),
        "m1": (-step, 0.0),
        "p2": (0.0, +step),
        "m2": (0.0, -step),
    }
    for b, (dg1, dg2) in shifts.items():
        sfx = response.SUFFIX[b]
        arr[f"NGMIX_FLAGS_{sfx}"] = 0
        arr[f"NGMIX_G1_{sfx}"] = e1_int + r_true * (g1_in + dg1)
        arr[f"NGMIX_G2_{sfx}"] = e2_int + r_true * (g2_in + dg2)
        arr[f"NGMIX_FLUX_{sfx}"] = 500.0
        arr[f"NGMIX_FLUX_ERR_{sfx}"] = 10.0
        arr[f"NGMIX_T_{sfx}"] = 1.5
        arr[f"NGMIX_T_PSF_RECONV_{sfx}"] = 0.5
    return arr


def _write_hdf5_cat(path, arr):
    with h5py.File(path, "w") as fh:
        grp = fh.create_group("data")
        for tile in sorted({t.decode() for t in np.unique(arr["TILE_ID"])}):
            mask = arr["TILE_ID"] == tile.encode()
            grp.create_dataset(tile, data=arr[mask])
        grp.attrs["n_tiles"] = len(np.unique(arr["TILE_ID"]))


def _write_hats_cat(path, arr):
    cols = {}
    for name in arr.dtype.names:
        col = arr[name]
        if col.dtype.kind == "S":
            cols[name] = pa.array([v.decode() for v in col], type=pa.string())
        else:
            cols[name] = pa.array(col)
    healpix = compute_spatial_index(arr["XWIN_WORLD"], arr["YWIN_WORLD"])
    cols[SPATIAL_INDEX_COLUMN] = pa.array(healpix, type=pa.int64())
    order = np.argsort(healpix, kind="stable")
    df = (
        pa.table(cols)
        .take(order)
        .to_pandas(types_mapper=pd.ArrowDtype)
        .set_index(SPATIAL_INDEX_COLUMN)
    )
    cat = lsdb.from_dataframe(
        df.reset_index(drop=True),
        ra_column="XWIN_WORLD",
        dec_column="YWIN_WORLD",
        catalog_name="sim_shapes",
    )
    write_hats(cat, path, name="sim_shapes", builder="test")


def test_match_truth_isolated_and_blended():
    truth_ra = np.array([150.0, 150.0 + 0.4 / 3600.0, 151.0])
    truth_dec = np.array([20.0, 20.0, 20.0])
    truth_z = np.array([0.30, 0.80, 1.10])
    truth_flux = np.array([10.0, 30.0, 5.0])  # second galaxy in blend is 3x brighter

    det_ra = np.array([150.0 + 0.05 / 3600.0, 151.0 + 0.1 / 3600.0, 152.0])
    det_dec = np.array([20.0, 20.0, 20.0])

    res = match_truth(
        det_ra,
        det_dec,
        truth_ra,
        truth_dec,
        truth_z,
        truth_flux,
        max_radius_arcsec=1.0,
    )
    assert list(res["matched"]) == [True, True, False]
    assert list(res["n_within"]) == [2, 1, 0]
    assert res["z_nearest"][0] == pytest.approx(0.30)
    assert res["z_brightest"][0] == pytest.approx(0.80)
    assert res["z_flux_weighted"][0] == pytest.approx((10 * 0.30 + 30 * 0.80) / 40.0)
    assert res["flux_frac_primary"][0] == pytest.approx(0.75)
    assert res["z_brightest"][1] == pytest.approx(1.10)
    assert np.isnan(res["z_brightest"][2])


def test_assign_bins_true_z_edges():
    edges = [0.10, 0.38, 0.55, 0.75, 1.20]
    z = np.array([0.05, 0.10, 0.379, 0.38, 0.75, 1.199, 1.20, np.nan])
    bins = assign_bins_true_z(z, edges)
    assert list(bins) == [0, 1, 1, 2, 4, 4, 0, 0]

    with pytest.raises(ValueError, match="strictly increasing"):
        assign_bins_true_z(z, [0.5, 0.5, 1.0])


def test_accumulate_simulation_recovers_known_per_bin_m(tmp_path):
    """Per-true-z-bin m recovers distinct injected biases per bin (HDF5 and HATS)."""
    tiles = ["200.250", "201.250", "202.250", "203.250"]
    n_per_tile_per_bin = 40
    z_edges = [0.10, 0.50, 1.00]
    m_true = {1: +0.025, 2: -0.040}
    g_in = 0.025

    ra_list, dec_list, z_list, tile_list, bin_list = [], [], [], [], []
    for t_idx, tile in enumerate(tiles):
        for b, z_val in ((1, 0.30), (2, 0.75)):
            idx = np.arange(n_per_tile_per_bin)
            ra_list.append(150.0 + t_idx * 0.5 + idx * 0.002)
            dec_list.append(20.0 + b * 0.05 + idx * 0.0005)
            z_list.append(np.full(n_per_tile_per_bin, z_val))
            tile_list.append(np.full(n_per_tile_per_bin, tile))
            bin_list.append(np.full(n_per_tile_per_bin, b, dtype=int))

    ra = np.concatenate(ra_list)
    dec = np.concatenate(dec_list)
    z_true = np.concatenate(z_list)
    tile_ids = np.concatenate(tile_list)
    true_bins = np.concatenate(bin_list)

    truth_path = tmp_path / "truth.fits"
    _write_truth_fits(truth_path, ra, dec, z_true)
    loaded = load_truth(truth_path)
    assert len(loaded[0]) == len(ra)

    selection = _selection()
    bin_sums_by_branch = {}
    for branch, (s1, s2) in (
        ("1p2z", (+g_in, 0.0)),
        ("1m2z", (-g_in, 0.0)),
        ("1z2p", (0.0, +g_in)),
        ("1z2m", (0.0, -g_in)),
    ):
        scale = np.where(true_bins == 1, 1.0 + m_true[1], 1.0 + m_true[2])
        arr = _synthetic_branch_table(ra, dec, tile_ids, (s1 * scale, s2 * scale))
        h5_path = tmp_path / f"final_cat_{branch}.hdf5"
        _write_hdf5_cat(h5_path, arr)

        g_sums, b_sums, summary = accumulate_simulation(
            h5_path,
            selection,
            truth_path=truth_path,
            z_bin_edges=z_edges,
            z_match="brightest",
            max_radius_arcsec=1.0,
        )
        assert summary["match_fraction"] == pytest.approx(1.0)
        assert summary["blend_fraction"] == pytest.approx(0.0)
        assert summary["bin_preselected"] == [160, 160]

        reloaded = {}
        for b, sums_b in b_sums.items():
            npz_path = tmp_path / f"sums_{branch}_zbin{b}.npz"
            sums_b.save(npz_path)
            reloaded[b] = response.Sums.load(npz_path)
        bin_sums_by_branch[branch] = reloaded

        # Verify HATS input produces identical sums on one branch.
        if branch == "1p2z":
            hats_dir = tmp_path / f"hats_{branch}"
            _write_hats_cat(hats_dir, arr)
            g_hats, b_hats, sum_hats = accumulate_simulation(
                hats_dir,
                selection,
                truth_path=truth_path,
                z_bin_edges=z_edges,
            )
            assert sum_hats["bin_preselected"] == summary["bin_preselected"]
            for k in g_sums.arrays:
                np.testing.assert_allclose(
                    g_hats.arrays[k], g_sums.arrays[k], rtol=1e-12, atol=1e-12
                )
            for b in (1, 2):
                for k in b_sums[b].arrays:
                    np.testing.assert_allclose(
                        b_hats[b].arrays[k],
                        b_sums[b].arrays[k],
                        rtol=1e-12,
                        atol=1e-12,
                    )

    table = response.unit_table(bin_sums_by_branch["1p2z"][1].edges)
    for b, expected_m in m_true.items():
        pairs = {
            0: (bin_sums_by_branch["1p2z"][b], bin_sums_by_branch["1m2z"][b]),
            1: (bin_sums_by_branch["1z2p"][b], bin_sums_by_branch["1z2m"][b]),
        }
        est = response.shear_bias(pairs, g_in, table)
        jk_tiles, _, cov = response.shear_bias_jackknife(pairs, g_in, table)
        assert len(jk_tiles) == len(tiles)
        assert est["m1"] == pytest.approx(expected_m, abs=1e-12)
        assert est["m2"] == pytest.approx(expected_m, abs=1e-12)
        assert np.all(np.isfinite(cov))


def test_accumulate_simulation_handles_empty_bin_chunk(tmp_path):
    """A tile with zero galaxies in one z-bin still gathers shared tile labels."""
    ra = np.array([150.0, 150.01, 151.0, 151.01])
    dec = np.array([20.0, 20.0, 20.0, 20.0])
    # Tile 200.250 has only bin 1; tile 201.250 has both bin 1 and bin 2.
    z_true = np.array([0.25, 0.30, 0.25, 0.80])
    tile_ids = np.array(["200.250", "200.250", "201.250", "201.250"])

    truth_path = tmp_path / "truth.fits"
    _write_truth_fits(truth_path, ra, dec, z_true)
    h5_path = tmp_path / "final_cat.hdf5"
    _write_hdf5_cat(h5_path, _synthetic_branch_table(ra, dec, tile_ids, (0.0, 0.0)))

    g_sums, b_sums, summary = accumulate_simulation(
        h5_path,
        _selection(),
        truth_path=truth_path,
        z_bin_edges=[0.10, 0.50, 1.00],
    )
    assert np.array_equal(b_sums[1].labels, g_sums.labels)
    assert np.array_equal(b_sums[2].labels, g_sums.labels)
    assert summary["bin_preselected"] == [3, 1]


@pytest.mark.parametrize("name", ["mask_v2.0", "mask_per_image_detection"])
def test_im_sim_mask_matches_data_cuts(name):
    """Each ``*_im_sim.yaml`` matches the data's file on all cuts but the sky
    masks and the list of real exposure CCDs, and on the weights and response but
    for the steps of seeing, which calibrate the data's redshift bins."""
    data_cfg, sim_cfg = (
        yaml.safe_load(
            (REPO / "config" / "calibration" / f"{name}{x}.yaml").read_text()
        )
        for x in ("", "_im_sim")
    )

    data_only_cols = {
        "MASK_4_Stars",
        "MASK_BRIGHT_STARS",
        "MASK_8_Manual",
        "MASK_1024_Maximask",
        "MASK_64_r",
        "MASK_PSF_CCD",
    }
    expected_dat = [c for c in data_cfg["dat"] if c["col_name"] not in data_only_cols]
    assert sim_cfg["dat"] == expected_dat

    data_cfg["metacal"].pop("seeing_edges", None)
    data_cfg["metacal"].pop("psf_ratio_edges", None)
    assert sim_cfg["metacal"] == data_cfg["metacal"]


def test_a_per_image_catalogue_refuses_a_cut_on_all_five_images():
    """The matched selection stops on a catalogue with ``NGMIX_SLOT``; the
    per-image one reads it."""
    config = REPO / "config" / "calibration" / "mask_per_image_detection_im_sim.yaml"
    pipeline.source_columns(_selection(), ["NUMBER"])
    pipeline.source_columns(yaml.safe_load(config.read_text()), ["NGMIX_SLOT"])
    with pytest.raises(ValueError, match="NGMIX_MCAL_TYPES_FAIL"):
        pipeline.source_columns(_selection(), ["NGMIX_SLOT"])


def test_stage_nearest_and_exposures(tmp_path):
    tiles = ["253.246", "253.247", "254.246", "260.246", "200.200"]
    picked = stage.nearest("253.246", 3, tiles)
    assert picked == ["253.246", "253.247", "254.246"]

    tile_fits = tmp_path / "CFIS.253.246.r.fits"
    hdr = fits.Header()
    hdr.add_history("input image 2605805p.fits")
    hdr.add_history("input image 2605806p.fits")
    hdr.add_history("input image 2605805p.fits")
    fits.PrimaryHDU(np.zeros((2, 2), dtype=np.float32), header=hdr).writeto(tile_fits)
    assert stage.exposures_of(tile_fits) == ["2605805", "2605806"]


def test_stage_copy_uses_vos_client(tmp_path, monkeypatch):
    """stage.copy fetches via vos.Client atomically and skips existing files."""
    import sys
    import types

    calls = []

    class FakeClient:
        def __init__(self, vospace_certfile):
            self.certfile = vospace_certfile

        def copy(self, src, dst):
            calls.append((self.certfile, src, dst))
            Path(dst).write_bytes(b"payload")

    fake_vos = types.ModuleType("vos")
    fake_vos.Client = FakeClient
    monkeypatch.setitem(sys.modules, "vos", fake_vos)

    dest = tmp_path / "sub" / "tiles.txt"
    stage.copy("vos:cfis/example/tiles.txt", dest, "/tmp/cert.pem")
    assert dest.read_bytes() == b"payload"
    assert len(calls) == 1
    assert calls[0][0] == "/tmp/cert.pem"
    assert calls[0][1] == "vos:cfis/example/tiles.txt"
    assert calls[0][2].endswith(".part")

    # Second call sees non-empty dest and skips transfer
    stage.copy("vos:cfis/example/tiles.txt", dest, "/tmp/cert.pem")
    assert len(calls) == 1


def test_stage_fetch_writes_ready_atomically_at_end(tmp_path, monkeypatch):
    """Interrupted fetch leaves no READY.json; completed fetch writes it last."""
    field = tmp_path / "field"
    stage.prepare_tiles(field, tiles=["253.246"])

    def fake_copy(source, dest, certfile, *, fail_on=None):
        dest = Path(dest)
        if fail_on and fail_on in str(dest):
            raise RuntimeError("simulated transfer failure")
        if dest.name.endswith(".r.fits"):
            hdr = fits.Header()
            hdr.add_history("input image 2605805p.fits")
            fits.PrimaryHDU(np.zeros((2, 2), dtype=np.float32), header=hdr).writeto(
                dest, overwrite=True
            )
        else:
            dest.write_bytes(b"ok")

    monkeypatch.setattr(
        stage, "copy", lambda s, d, c: fake_copy(s, d, c, fail_on="2605805p.weight")
    )
    with pytest.raises(RuntimeError, match="simulated transfer failure"):
        stage.fetch(field, "cert", streams=1)
    assert not (field / "READY.json").exists()

    monkeypatch.setattr(stage, "copy", fake_copy)
    stage.fetch(field, "cert", streams=1)
    assert (field / "READY.json").exists()
    assert not (field / "READY.json.part").exists()
    assert json.loads((field / "READY.json").read_text()) == {
        "tiles": {"253.246": ["2605805"]}
    }


def test_load_truth_joins_skills_index_feather(tmp_path):
    """Existing truth.fits with SKILLS_INDEX (no Z_TRUE) joins zobs from feather."""
    import pyarrow.feather as feather

    feather_dir = tmp_path / "skills"
    feather_dir.mkdir()
    feather.write_feather(
        pa.table({"index": [10, 20, 30], "zobs": [0.25, 0.65, 1.15]}),
        feather_dir / "skills_part0.feather",
    )
    feather.write_feather(
        pa.table({"index": [40, 50], "zobs": [0.45, 0.90]}),
        feather_dir / "skills_part1.feather",
    )

    truth_path = tmp_path / "truth_legacy.fits"
    Table(
        {
            "RA": [150.0, 150.1, 150.2],
            "DEC": [20.0, 20.1, 20.2],
            "SKILLS_INDEX": np.array([40, 10, 30], dtype=np.int64),
            "MAG_R": [21.0, 22.0, 23.0],
        }
    ).write(truth_path, format="fits", overwrite=True)

    with pytest.raises(ValueError, match="skills_catalogue"):
        load_truth(truth_path)

    _, _, z_true, flux = load_truth(
        truth_path, skills_glob=str(feather_dir / "skills_part*.feather")
    )
    np.testing.assert_allclose(z_true, [0.45, 0.25, 1.15])
    assert np.all(flux > 0)


def test_im_build_manifest_string_num_and_layouts(tmp_path):
    mod = _load_manifest_script()
    branches = ["1z2z", "1p2z", "1m2z", "1z2p", "1z2m"]
    shears = {
        "1z2z": (0.0, 0.0),
        "1p2z": (0.025, 0.0),
        "1m2z": (-0.025, 0.0),
        "1z2p": (0.0, 0.025),
        "1z2m": (0.0, -0.025),
    }
    for layout, num, expected_suffix in (
        ("grid", "1", "_grid_1"),
        ("skills", "2-blended", "_skills_2-blended"),
        ("none", "3", "_3"),
    ):
        base = tmp_path / f"sims_{layout}"
        for b, (g1, g2) in shears.items():
            d = base / f"{b}{expected_suffix}"
            d.mkdir(parents=True)
            (d / "basic_info.txt").write_text(f"g_cosmic = {g1} {g2}\n")
        manifest = mod.build_manifest(str(base), layout, num, branches)
        assert manifest["shear_amplitude"] == pytest.approx(0.025)
        assert manifest["layout"] == layout
        assert manifest["num"] == num
        assert len(manifest["pairs"]) == 2


def test_cli_calibrate_and_mbias_roundtrip(tmp_path):
    """Standalone CLI entry points im_calibrate.py -> im_mbias.py recover known m."""
    import subprocess
    import sys

    sims = tmp_path / "sims"
    out = tmp_path / "out"
    out.mkdir()
    mask_cfg = REPO / "config" / "calibration" / "mask_v2.0_im_sim.yaml"
    branches = {
        "1z2z": (0.0, 0.0),
        "1p2z": (0.025, 0.0),
        "1m2z": (-0.025, 0.0),
        "1z2p": (0.0, 0.025),
        "1z2m": (0.0, -0.025),
    }
    n = 120
    ra = np.linspace(150.0, 150.1, n)
    dec = np.linspace(30.0, 30.1, n)
    z_true = np.where(np.arange(n) < 60, 0.3, 0.7)
    tiles = np.where(np.arange(n) % 2 == 0, b"253.246", b"253.247")

    for b, (g1, g2) in branches.items():
        sdir = sims / f"{b}_skills_1"
        (sdir / "catalogues" / "input").mkdir(parents=True)
        (sdir / "basic_info.txt").write_text(f"g_cosmic = {g1} {g2}\n")
        truth_p = sdir / "catalogues" / "input" / "truth.fits"
        _write_truth_fits(truth_p, ra, dec, z_true)
        cat = tmp_path / f"{b}.hdf5"
        arr = _synthetic_branch_table(
            ra, dec, tiles, (np.full(n, 1.02 * g1), np.full(n, 0.98 * g2))
        )
        _write_hdf5_cat(cat, arr)
        subprocess.run(
            [
                sys.executable,
                str(REPO / "workflow" / "scripts" / "im_calibrate.py"),
                "--catalogue",
                str(cat),
                "--mask",
                str(mask_cfg),
                "--sums-out",
                str(out / f"{b}.npz"),
                "--truth",
                str(truth_p),
                "--z-bin-edges",
                "0.1",
                "0.5",
                "1.0",
                "--zbin-out",
                str(out / f"{b}_z1.npz"),
                str(out / f"{b}_z2.npz"),
                "--match-summary-out",
                str(out / f"{b}_match.yaml"),
            ],
            check=True,
        )

    subprocess.run(
        [
            sys.executable,
            str(REPO / "workflow" / "scripts" / "im_build_manifest.py"),
            "--input-sims-base",
            str(sims),
            "--layout",
            "skills",
            "--num",
            "1",
            *[arg for b in branches for arg in ("--branch", b)],
            "-o",
            str(out / "manifest.yaml"),
        ],
        check=True,
    )
    mb_cmd = [
        sys.executable,
        str(REPO / "workflow" / "scripts" / "im_mbias.py"),
        "--manifest",
        str(out / "manifest.yaml"),
        "--mask",
        str(mask_cfg),
        "--weight-table",
        "unit",
        "-o",
        str(out / "results.yaml"),
    ]
    for b in branches:
        mb_cmd += [
            "--sums",
            f"{b}={out / f'{b}.npz'}",
            "--match-summary",
            f"{b}={out / f'{b}_match.yaml'}",
            "--zbin-sums",
            f"{b}:1={out / f'{b}_z1.npz'}",
            "--zbin-sums",
            f"{b}:2={out / f'{b}_z2.npz'}",
        ]
    subprocess.run(mb_cmd, check=True)
    res = yaml.safe_load((out / "results.yaml").read_text())
    assert res["response_estimator"] == "joint"
    assert res["m1"] == pytest.approx(0.02, abs=1e-6)
    assert res["m2"] == pytest.approx(-0.02, abs=1e-6)
    assert len(res["z_bins"]["bins"]) == 2
    assert all(b["m1"] == pytest.approx(0.02, abs=1e-6) for b in res["z_bins"]["bins"])

    # Opt-in split estimator ("total") threads through global and per-z-bin sums.
    total_cfg = yaml.safe_load(mask_cfg.read_text())
    total_cfg["metacal"]["response_estimator"] = "total"
    total_mask = tmp_path / "mask_total.yaml"
    total_mask.write_text(yaml.safe_dump(total_cfg))
    total_cmd = [str(total_mask) if arg == str(mask_cfg) else arg for arg in mb_cmd]
    total_cmd[total_cmd.index(str(out / "results.yaml"))] = str(
        out / "results_total.yaml"
    )
    subprocess.run(total_cmd, check=True)
    res_total = yaml.safe_load((out / "results_total.yaml").read_text())
    assert res_total["response_estimator"] == "total"
    assert res_total["m1"] == pytest.approx(0.02, abs=1e-6)
    assert all(
        b["m1"] == pytest.approx(0.02, abs=1e-6) for b in res_total["z_bins"]["bins"]
    )

    # Unknown estimator fails immediately instead of being swallowed in the z-bin loop.
    bad_cfg = yaml.safe_load(mask_cfg.read_text())
    bad_cfg["metacal"]["response_estimator"] = "bogus"
    bad_mask = tmp_path / "mask_bad.yaml"
    bad_mask.write_text(yaml.safe_dump(bad_cfg))
    bad_cmd = [str(bad_mask) if arg == str(mask_cfg) else arg for arg in mb_cmd]
    bad_cmd[bad_cmd.index(str(out / "results.yaml"))] = str(out / "results_bad.yaml")
    bad_proc = subprocess.run(bad_cmd, capture_output=True, text=True)
    assert bad_proc.returncode != 0
    assert "response estimator" in bad_proc.stderr


def test_apply_star_mask_and_accumulate_veto(tmp_path):
    """Bright-star mask vetoes detections inside empirical MASK_4_Stars radii."""
    stars_ra = np.array([150.0, 150.05])
    stars_dec = np.array([20.0, 20.0])
    stars_mag = np.array([17.5, 19.5])  # first masked (<17.8, 7.3"), second unmasked
    stars_path = tmp_path / "stars.fits"
    fits.BinTableHDU.from_columns(
        [
            fits.Column(name="RA", format="D", array=stars_ra),
            fits.Column(name="DEC", format="D", array=stars_dec),
            fits.Column(name="MAG_R", format="D", array=stars_mag),
        ]
    ).writeto(stars_path)

    s_ra, s_dec, s_mag = load_stars(stars_path)
    # 3" from bright star (masked), 12" from bright star (kept), 1" from faint star (kept)
    det_ra = np.array([150.0, 150.0, 150.05])
    det_dec = np.array([20.0 + 3.0 / 3600.0, 20.0 + 12.0 / 3600.0, 20.0 + 1.0 / 3600.0])
    keep = apply_star_mask(det_ra, det_dec, s_ra, s_dec, s_mag, star_mask="mask4")
    assert list(keep) == [False, True, True]
    assert list(
        apply_star_mask(det_ra, det_dec, s_ra, s_dec, s_mag, star_mask="none")
    ) == [True, True, True]

    tile_ids = np.array(["200.250", "200.250", "200.250"])
    h5_path = tmp_path / "final_cat.hdf5"
    _write_hdf5_cat(
        h5_path, _synthetic_branch_table(det_ra, det_dec, tile_ids, (0.0, 0.0))
    )
    g_masked, _, _ = accumulate_simulation(
        h5_path, _selection(), stars_path=stars_path, star_mask="mask4"
    )
    g_unmasked, _, _ = accumulate_simulation(
        h5_path, _selection(), stars_path=stars_path, star_mask="none"
    )
    assert int(g_masked.total().arrays["count"][0].sum()) == 2
    assert int(g_unmasked.total().arrays["count"][0].sum()) == 3


def test_cli_selects_a_per_image_catalogue_with_its_own_config(tmp_path):
    """im_calibrate takes ``--mask-per-image`` for a catalogue with
    ``NGMIX_SLOT``, and im_mbias weights it with that config's own table."""
    import subprocess
    import sys

    config, scripts = REPO / "config" / "calibration", REPO / "workflow" / "scripts"
    per_image = config / "mask_per_image_detection_im_sim.yaml"
    n = 400
    ra, dec = np.linspace(150.0, 150.1, n), np.linspace(30.0, 30.1, n)
    tiles = np.where(np.arange(n) % 2 == 0, b"253.246", b"253.247")
    sims = {
        "1p2z": (0.02, 0),
        "1m2z": (-0.02, 0),
        "1z2p": (0, 0.02),
        "1z2m": (0, -0.02),
    }
    pairs = [
        dict(component=0, plus="1p2z", minus="1m2z"),
        dict(component=1, plus="1z2p", minus="1z2m"),
    ]
    (tmp_path / "manifest.yaml").write_text(
        yaml.safe_dump(dict(shear_amplitude=0.02, pairs=pairs))
    )
    command = [sys.executable, str(scripts / "im_mbias.py"), "--weight-table", "unit"]
    for b, (g1, g2) in sims.items():
        arr = _synthetic_branch_table(
            ra, dec, tiles, (np.full(n, 1.02 * g1), np.full(n, 1.02 * g2))
        )
        extra = {"NGMIX_SLOT": np.zeros(n, np.int16)}
        for x in response.SUFFIX.values():
            extra[f"NGMIX_SNR_{x}"] = (
                arr[f"NGMIX_FLUX_{x}"] / arr[f"NGMIX_FLUX_ERR_{x}"]
            )
        arr = rfn.append_fields(arr, list(extra), list(extra.values()), usemask=False)
        _write_hdf5_cat(tmp_path / f"{b}.hdf5", arr)
        used = tmp_path / f"{b}.yaml"
        subprocess.run(
            [sys.executable, str(scripts / "im_calibrate.py")]
            + ["--catalogue", str(tmp_path / f"{b}.hdf5")]
            + ["--mask", str(config / "mask_v2.0_im_sim.yaml")]
            + ["--mask-per-image", str(per_image), "--selection-out", str(used)]
            + ["--sums-out", str(tmp_path / f"{b}.npz")],
            check=True,
        )
        assert used.read_text() == per_image.read_text()
        command += ["--sums", f"{b}={tmp_path / f'{b}.npz'}"]
    command += ["--manifest", str(tmp_path / "manifest.yaml"), "--mask", str(used)]
    subprocess.run([*command, "-o", str(tmp_path / "results.yaml")], check=True)
    results = yaml.safe_load((tmp_path / "results.yaml").read_text())
    assert results["response_across_shear"] is True
    assert results["weight_table"].endswith("score_weights_per_image_detection.fits")
    for key in ("m1", "m2"):
        assert results[key] == pytest.approx(0.02, abs=0.01)
