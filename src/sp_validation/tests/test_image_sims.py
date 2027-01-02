"""Tests for sp_validation.image_sims (truth matching, per-z-bin m, masks)."""

from __future__ import annotations

from pathlib import Path

import h5py
import lsdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from astropy.io import fits
from astropy.table import Table
from hats.pixel_math.spatial_index import SPATIAL_INDEX_COLUMN, compute_spatial_index

from sp_validation import response
from sp_validation.hats import write_hats
from sp_validation.image_sims import (
    accumulate_simulation,
    apply_star_mask,
    assign_bins_true_z,
    load_stars,
    load_truth,
    match_truth,
    score,
)
from sp_validation.nz import inputs as nz_inputs
from sp_validation.sample import pipeline

REPO = Path(__file__).resolve().parents[3]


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
        "MASK_MISPLACED_SUBARU",
        "MASK_STAR_LIGHT",
        "MASK_BRIGHT_CIRRUS",
        "MASK_8_Manual",
        "MASK_1024_Maximask",
        "MASK_64_r",
        "MASK_PSF_CCD",
    }
    expected_dat = [c for c in data_cfg["dat"] if c["col_name"] not in data_only_cols]
    assert sim_cfg["dat"] == expected_dat

    if name == "mask_v2.0":
        data_cfg["metacal"].pop("psf_size_edges", None)
        data_cfg["metacal"].pop("g_share_edges", None)
    assert sim_cfg["metacal"] == data_cfg["metacal"]


def test_a_per_image_catalogue_refuses_a_cut_on_all_five_images():
    """The matched selection stops on a catalogue with ``NGMIX_SLOT``; the
    per-image one reads it."""
    config = REPO / "config" / "calibration" / "mask_per_image_detection_im_sim.yaml"
    pipeline.source_columns(_selection(), ["NUMBER"])
    pipeline.source_columns(yaml.safe_load(config.read_text()), ["NGMIX_SLOT"])
    with pytest.raises(ValueError, match="NGMIX_MCAL_TYPES_FAIL"):
        pipeline.source_columns(_selection(), ["NGMIX_SLOT"])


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


def test_score_snr_cut_weightings_and_average_m_cuts():
    from sp_validation.image_sims import score as sim_score

    assert len(sim_score.SNR_CUT_FACTORS) == 13
    assert sim_score.SNR_CUT_FACTORS[0] == 0.94
    assert 1.0 in sim_score.SNR_CUT_FACTORS
    assert sim_score.SNR_CUT_FACTORS[-1] == 1.06

    sel = sim_score.load_selection()
    wts = sim_score.snr_cut_weightings(sel, with_z=True)
    assert len(wts) == 36
    assert (sim_score.SURVEY_LABEL, 1.0) not in wts
    assert (sim_score.PLAIN_LABEL, 1.0) not in wts
    base_min = sel["metacal"]["gal_snr_min"]
    assert np.isclose(
        wts[(sim_score.SURVEY_LABEL, 0.94)][0].cuts.snr_min, base_min * 0.94
    )
    assert np.isclose(wts[(sim_score.R_LABEL, 1.06)][0].cuts.snr_min, base_min * 1.06)
    plain_w, plain_t = wts[(sim_score.PLAIN_LABEL, 0.94)]
    assert np.isclose(plain_w.cuts.snr_min, 9.4)
    assert np.all(plain_t.w == 1.0)
    assert plain_t.snr == plain_w.cuts.snr
    assert (
        len(sim_score.snr_cut_weightings(sel, with_z=True, include_plain=False)) == 24
    )

    n_pairs, n_cells = 5, 10
    rng = np.random.default_rng(7)
    base_dp = rng.normal(0.0, 2e-3, n_pairs)
    base_dc = rng.normal(0.0, 3e-3, n_cells)
    cut_offsets_a = np.linspace(-3e-3, +3e-3, 13)
    cut_offsets_b = -cut_offsets_a
    by_run = [{}, {}]
    for idx, f in enumerate(sim_score.SNR_CUT_FACTORS):
        ma = 1e-3 + cut_offsets_a[idx]
        mb = -1e-3 + cut_offsets_b[idx]
        dp_a = np.column_stack([base_dp + ma, np.zeros(n_pairs)])
        dc_a = np.column_stack([base_dc + ma, np.zeros(n_cells)])
        dp_b = np.column_stack([base_dp + mb, np.zeros(n_pairs)])
        dc_b = np.column_stack([base_dc + mb, np.zeros(n_cells)])
        by_run[0][f] = (
            ({"m": ma, "c1": 0.0}, dc_a, np.ones(n_cells, bool)),
            ({"m": ma, "c1": 0.0}, dp_a, np.ones(n_pairs, bool)),
        )
        by_run[1][f] = (
            ({"m": mb, "c1": 0.0}, dc_b, np.ones(n_cells, bool)),
            ({"m": mb, "c1": 0.0}, dp_b, np.ones(n_pairs, bool)),
        )

    cols = sim_score.average_m_cuts(by_run)
    assert len(cols) == 3
    (va, epa, eca), (vb, epb, ecb), (vd, epd, ecd) = cols
    assert np.isclose(va, +1e-3, atol=1e-12)
    assert np.isclose(vb, -1e-3, atol=1e-12)
    assert np.isclose(vd, +2e-3, atol=1e-12)
    assert np.isclose(epd, 0.0, atol=1e-12)
    assert np.isclose(ecd, 0.0, atol=1e-12)
    assert np.isclose(
        epa, sim_score._jackknife_error_1d(base_dp, np.ones(n_pairs, bool)), rtol=1e-12
    )
    assert np.isclose(
        eca, sim_score._jackknife_error_1d(base_dc, np.ones(n_cells, bool)), rtol=1e-12
    )
    assert np.isclose(epb, epa, rtol=1e-12)
    assert np.isclose(ecb, eca, rtol=1e-12)


def test_apply_star_light_mask():
    """MASK_STAR_LIGHT cuts within 4.5 arcsec of 14 < G < 19.5 Gaia stars only."""
    from sp_validation.image_sims.truth import apply_star_light_mask

    gaia_ra = np.array([150.0, 150.05, 150.10])
    gaia_dec = np.array([20.0, 20.0, 20.0])
    gaia_g = np.array([16.0, 13.0, 20.0])  # only first is inside (14, 19.5)
    det_ra = np.array([150.0, 150.0, 150.05, 150.10])
    det_dec = np.array(
        [
            20.0 + 3.0 / 3600.0,
            20.0 + 6.0 / 3600.0,
            20.0 + 1.0 / 3600.0,
            20.0 + 1.0 / 3600.0,
        ]
    )
    keep = apply_star_light_mask(det_ra, det_dec, gaia_ra, gaia_dec, gaia_g)
    assert list(keep) == [False, True, True, True]


def test_apply_cirrus_mask():
    """Detections behind drawn cirrus above 50 nJy/arcsec^2 go; off the map none do."""
    from astropy.wcs import WCS

    from sp_validation.image_sims.truth import apply_cirrus_mask

    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval, wcs.wcs.crpix, wcs.wcs.cdelt = [150, 20], [51, 51], [-1e-3, 1e-3]
    light = np.full((101, 101), 10.0, dtype=np.float32)
    light[60:70, 20:30] = 90.0
    det_ra, det_dec = wcs.all_pix2world([25, 25, 300], [65, 40, 300], 0)
    header = wcs.to_header().tostring()
    assert list(apply_cirrus_mask(det_ra, det_dec, light, header)) == [0, 1, 1]


def test_r_limit_cuts_each_metacal_image_on_its_own_magnitude(tmp_path):
    """The magnitudes come from the table beside the catalogue, whatever its row order."""
    ids, slots = np.array([7, 7, 9]), np.array([0, 1, 0])
    faint = {"NOSHEAR": [24.0, 24.6, 24.0], "1P": [24.6, 24.0, 24.0]}
    table = {"OBJECT_ID": ids[::-1], "NGMIX_SLOT": slots[::-1]}
    rows = {"OBJECT_ID": ids, "NGMIX_SLOT": slots}
    for s in response.SUFFIX.values():
        rows[f"NGMIX_FLAGS_{s}"] = np.array([0, 0, 4])
        flux = 10 ** (0.4 * (23.9 - np.array(faint.get(s, [24.0] * 3))))
        for name in nz_inputs.OF_IMAGE:
            table[name.format(s)] = flux[::-1] if "FLUX_AP" in name else flux[::-1] / 50
    pq.write_table(pa.table(table), tmp_path / "aperture_phot-200.250.parquet")
    score.cut_on_r(rows, tmp_path / "final_cat-200.250.hdf5", 24.5)
    assert rows["NGMIX_FLAGS_NOSHEAR"].tolist() == [0, 1, 4]
    assert rows["NGMIX_FLAGS_1P"].tolist() == [1, 0, 4]
    assert rows["NGMIX_FLAGS_2M"].tolist() == [0, 0, 4]
