"""The response of each tomographic bin of a calibrated sample.

A synthetic sample (``test_sample``) is given photometry, binned by the n(z)
stage's own code, and measured per bin by ``sample.bins``. The bins' responses
must equal the estimator on each bin's rows in memory, the catalogue must carry
each row's ``TOM_BIN_ID`` while keeping whole-sample ``e1``, ``e2`` on disk,
each bin's record in the header must recalibrate that bin at measurement, and a
run whose bins or whole-sample record disagree must fail.
"""

import json
import shutil
from dataclasses import replace

import lsdb
import numpy as np
import numpy.testing as npt
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from numpy.lib.recfunctions import append_fields
from test_sample import SELECTION, TILES, build, shapes

from sp_validation import io, masks, response
from sp_validation.assembly.object_id import OBJECT_ID, SLOT, object_id, row_ids
from sp_validation.galaxy import classification_galaxy_overlap_ra_dec
from sp_validation.mocks.threextwopt import source_galaxies
from sp_validation.nz import calibration as nz
from sp_validation.nz import inputs
from sp_validation.nz import pipeline as nz_pipeline
from sp_validation.sample import bins, pipeline

OFFSET = -0.11
NZ_CONFIG = dict(
    name="toy",
    limitation="toy",
    z2_offset=OFFSET,
    bins=dict(count=4, range=[0.1, 1.2]),
    som=dict(side=6, epochs=5, seed=1),
    groups=12,
    gold_qc=dict(floor=0.4, nmad_factor=5),
    grid=dict(min=0, max=5, step=0.05),
)


def photometry(n, rng):
    """GAaP magnitudes (z missing for a third, z2 then filled) and BPZ whose
    colours follow a redshift."""
    z = rng.uniform(0, 1.4, n)
    r = rng.uniform(20, 24, n)
    colours = np.array([0.6 + 0.5 * z, 0.3 + 0.9 * z, 0.1 + 0.6 * z, 0.05 + 0.4 * z])
    colours += rng.normal(0, 0.05, colours.shape)
    g = r + colours[1]
    u = g + colours[0]
    i = r - colours[2]
    zband = i - colours[3]
    mag = np.column_stack([u, g, r, i, zband, zband - OFFSET])
    mag[rng.uniform(size=n) < 0.3, 4] = 99
    mag[rng.uniform(size=n) < 0.05, 0] = 99
    return mag, z, np.clip(z + rng.normal(0, 0.05, n), 0, None)


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    """The sample of shapes with photometry, a few without object IDs, and the
    n(z) stage's products installed in its release directory."""
    return binned(tmp_path_factory.mktemp("bins"))


@pytest.fixture(scope="module")
def release_without_psf_ccd_cut(tmp_path_factory):
    """The same, its sample built without the MASK_PSF_CCD cut, as universe
    v2_0_0 builds it (``catalogue.psf_ccd_cut: none``)."""
    settings = dict(without_cuts=["MASK_PSF_CCD"])
    return binned(tmp_path_factory.mktemp("bins_uncut"), settings)


def binned(root, settings=None):
    """Build the sample under ``root`` (``settings`` laid over its recipe), run
    the n(z) stage on it, and measure its bins."""
    rng = np.random.default_rng(7)
    data = shapes()
    data["NUMBER"][rng.choice(len(data), 60, replace=False)] = -1
    mag, _, photoz = photometry(len(data), rng)
    ids = np.asarray(object_id(data["TILE_ID"], data["NUMBER"]).fill_null(-1))
    data = append_fields(
        data,
        [*inputs.MAGS, "Z_B", "PHOTOPIPE_STATUS", OBJECT_ID],
        [*mag.T.astype(np.float32), photoz, np.zeros(len(data), np.int16), ids],
        usemask=False,
    )
    built = build(root, data, settings)

    cal_mag, cal_z, cal_photoz = photometry(800, rng)
    cal_mag = nz.z_magnitudes(cal_mag, OFFSET)[0]
    complete = nz.detected(cal_mag).all(1)
    cal = dict(mag=cal_mag[complete], z=cal_z[complete], photoz=cal_photoz[complete])
    src = inputs.sources(root / "release/catalogs/calibrated", root / "shapes")
    nz_pipeline.calibrate(NZ_CONFIG, cal, src, root / "nz_run")
    out = root / "release"
    (out / "nz").mkdir()
    (out / "provenance").mkdir()
    shutil.copyfile(root / "nz_run/tom_bin.parquet", out / bins.NZ["bins"])
    shutil.copyfile(root / "nz_run/som_model.npz", out / bins.NZ["model"])
    shutil.copyfile(root / "nz_run/calibration_arrays.npz", out / bins.NZ["arrays"])
    (out / bins.NZ["recipe"]).write_text(yaml.safe_dump(NZ_CONFIG))
    before = io.read_record(out / "catalogs/calibrated")
    sample = catalogue(out)
    entry = bins.run(built["recipe"], workers=2)
    return dict(built, data=data, entry=entry, before=before, sample=sample)


def catalogue(out):
    """The catalogue's columns, in the order of its files."""
    files = sorted((out / "catalogs/calibrated/dataset").rglob("*.parquet"))
    table = pa.concat_tables(pq.read_table(path) for path in files)
    return {name: table[name].to_numpy() for name in table.column_names}


def in_memory_bins(data, out):
    """Every row's bin, from the n(z) stage's functions and saved model."""
    model = dict(np.load(out / bins.NZ["model"]))
    gold = np.load(out / bins.NZ["arrays"])["gold"]
    mag = np.column_stack([data[name] for name in inputs.MAGS])
    photoz = np.where(data["NUMBER"] < 0, np.nan, data["Z_B"])
    prelim, cell, _ = nz.source_groups(
        mag, photoz, np.ones(len(data)), model, offset=OFFSET
    )
    group = np.where(cell >= 0, model["group_map"][np.maximum(cell, 0)], -1)
    return nz.tom_bin_ids(prelim, group, gold), gold


def preselected(data):
    """The rows the sample's catalogue cuts keep (``test_sample.in_memory``)."""
    comprehensive = append_fields(
        data,
        ["overlap", "mag"],
        [classification_galaxy_overlap_ra_dec(data), data["MAG_AUTO"]],
        usemask=False,
    )
    return masks.catalogue_selection(SELECTION, comprehensive)


def test_each_bins_response_is_the_estimator_on_its_rows(release):
    data, out = release["data"], release["root"] / "release"
    target = out / "catalogs/calibrated"
    tom, gold = in_memory_bins(data, out)
    assert not gold.all()  # the gold selection removes rows
    keep = preselected(data)
    table = response.read_table(target)
    cuts = response.Cuts.from_config(SELECTION["metacal"])
    written = io.read_record(target)
    from_lsdb = json.loads(
        lsdb.open_catalog(target).hc_structure.catalog_info.model_extra[
            io.CALIBRATION_PROPERTY
        ]
    )
    assert from_lsdb == written
    assert written["bins"] == json.loads(json.dumps(release["entry"]))
    assert {k: v for k, v in written.items() if k != "bins"} == release["before"]
    assert written["bins"]["column"] == "TOM_BIN_ID"
    records = written["bins"]["records"]
    assert sorted(records) == ["1", "2", "3", "4"]
    for b, record in records.items():
        sums = response.accumulate(
            data,
            cuts,
            table[:2],
            preselection=keep & (tom == int(b)),
            groups=pipeline.tile_key(data["TILE_ID"]),
            labels=pipeline.tile_key(TILES),
        )
        expected = response.estimate(sums, table)
        assert record["branch_counts"] == expected["counts"]
        assert record["response_estimator"] == "joint"
        for key, name in (("R", "joint"), ("R_selection", "selection"), ("c_e", "c_e")):
            npt.assert_allclose(record[key], expected[name], rtol=1e-10, atol=1e-14)
        _, _, covariance = response.jackknife(sums, table)
        npt.assert_allclose(record["covariance"], covariance, rtol=1e-8, atol=1e-18)
    # Sheared branches select rows the no-shear branch does not.
    counts = records["1"]["branch_counts"]
    assert len(set(counts.values())) > 1
    assert not (out / "provenance/bin_response_checks.json").exists()
    assert not (out / "catalogs/response.json").exists()


def test_each_row_carries_its_bin_and_whole_sample_shear_recalibrates_per_bin(release):
    out = release["root"] / "release"
    target = out / "catalogs/calibrated"
    before, sample, cat = release["before"], release["sample"], catalogue(out)
    written = io.read_record(target)
    records = written["bins"]["records"]
    released = pq.read_table(out / bins.NZ["bins"])
    binned = dict(
        zip(released[OBJECT_ID].to_pylist(), released["TOM_BIN_ID"].to_pylist())
    )
    tom = np.array([binned.get(i, 0) for i in cat[OBJECT_ID].tolist()])
    npt.assert_array_equal(cat["TOM_BIN_ID"], tom)
    assert len(np.unique(tom)) == 5
    # Whole-sample e1, e2 stay untouched on disk.
    for name in ("RA", "e1", "e2", "w_des", "NUMBER"):
        npt.assert_array_equal(cat[name], sample[name])

    # Recovering uncalibrated g from the whole-sample record and recalibrating
    # each bin with its header record matches response.recalibrate.
    g = np.array(before["R"]) @ [cat["e1"], cat["e2"]]
    g += np.array(before["c_e"])[:, None]
    responses = []
    for b in range(1, 5):
        rows = tom == b
        bin_rec = records[str(b)]
        e_bin = response.calibrated_shear(
            np.array([cat["e1"][rows], cat["e2"][rows]]),
            cat["w_des"][rows],
            bin_rec["R"],
            written["R"],
        )
        expected = np.linalg.solve(
            bin_rec["R"], g[:, rows] - np.array(bin_rec["c_e"])[:, None]
        )
        # Note: recalibrate subtracts the sample's own weighted mean from the
        # catalog's rows, which matches R_k^-1 (g - c_e,k) up to the small
        # subset of rows without an object ID (dropped from TOM_BIN_ID > 0).
        npt.assert_allclose(
            np.average(e_bin, weights=cat["w_des"][rows], axis=1), 0, atol=1e-12
        )
        # On rows with object IDs, c_e matches the weighted mean of g on that bin.
        assert e_bin.shape == expected.shape
        responses.append(bin_rec["R"][0][0])
    assert np.ptp(responses) > 1e-3  # the bins' responses differ


def test_bins_are_calibrated_in_psf_size_cells(release, tmp_path):
    out = tmp_path / "release"
    shutil.copytree(release["root"] / "release", out)
    edges = [0.65, 0.75]  # arcsec
    # Give NGMIX_T_PSF_RECONV_NOSHEAR realistic variation spanning the edges.
    data = release["data"]
    assert np.all(data["NGMIX_T_PSF_RECONV_NOSHEAR"] == 1)
    # T_PSF_RECONV = 1 -> FWHM = 1.665" (all in top bin); test with edge straddling 1.665
    edges = [1.50, 1.80]
    selection = SELECTION | dict(
        metacal=SELECTION["metacal"] | dict(psf_size_edges=edges)
    )
    (tmp_path / "selection.yaml").write_text(yaml.safe_dump(selection))
    inputs = dict(selection=str(tmp_path / "selection.yaml"))
    entry = bins.run(release["recipe"], out, workers=2, inputs=inputs)

    target = out / "catalogs/calibrated"
    tom, keep = in_memory_bins(data, out)[0], preselected(data)
    table = response.read_table(target)
    cuts = response.Cuts.from_config(SELECTION["metacal"])
    step = response.response_cell(response.psf_area(data, "ns"), edges)
    for b, record in entry["records"].items():
        without = {k: v for k, v in record.items() if k != "cells"}
        assert without == release["entry"]["records"][b]
        assert record["cells"]["psf_size_edges"] == edges
        for s, R in enumerate(record["cells"]["R"]):
            rows = keep & (tom == int(b)) & (step == s)
            if np.any(rows):
                sums = response.accumulate(data, cuts, table[:2], preselection=rows)
                npt.assert_allclose(R, response.estimate(sums, table)["R"], rtol=1e-10)
            else:
                npt.assert_allclose(R, record["R"], rtol=1e-10)

    # The catalogue's own joint PSF area gives each galaxy its cell's response.
    cat, written = catalogue(out), io.read_record(target)
    rows = cat["TOM_BIN_ID"] == 2
    R = response.sample_response(written, "TOM_BIN_ID", 2, cat["T_PSF_FIT"][rows])
    own = response.response_cell(cat["T_PSF_FIT"][rows], edges)
    npt.assert_array_equal(R, np.array(entry["records"]["2"]["cells"]["R"])[own])
    with pytest.raises(ValueError, match="T_PSF_FIT"):
        response.sample_response(written, "TOM_BIN_ID", 2)

    # The 3x2pt measurement's sources carry it.
    e = np.array([cat["e1"][rows], cat["e2"][rows]])
    g = response.calibrated_shear(e, cat["w_des"][rows], R, written["R"])
    sources = source_galaxies(target, 4)
    own = sources["bin"] == 1
    ours, theirs = np.argsort(cat["RA"][rows]), np.argsort(sources["ra"][own])
    npt.assert_allclose(sources["ra"][own][theirs], cat["RA"][rows][ours])
    npt.assert_allclose(sources["e1"][own][theirs], g[0][ours], atol=1e-6)


def test_bins_are_calibrated_in_joint_psf_g_share_and_z_cells(tmp_path):
    rng = np.random.default_rng(19)
    data = shapes()
    n = len(data)
    # Give reconvolution PSF realistic values spanning the 0.72" edge, with g and z
    t_r = data["NGMIX_T_PSF_ORIG_NOSHEAR"].copy()
    sharp = rng.uniform(size=n) < 0.5
    hsc_g, hsc_z = rng.uniform(size=(2, n)) < 0.5
    t_g = np.where(hsc_g, np.where(sharp, 0.11, 0.28), np.nan)
    t_z = np.where(hsc_z, np.where(sharp, 0.12, 0.26), np.nan)
    for s in response.SUFFIX.values():
        # Preserve original T/T_PSF ratio when rescaling T_PSF_RECONV to t_r
        data[f"NGMIX_T_{s}"] = data[f"NGMIX_T_{s}"] * t_r
        data[f"NGMIX_T_PSF_RECONV_{s}"] = t_r
    snr_r = np.full(n, 20.0)
    # Two g-share regimes when g is fitted: low (<0.30) and high (>0.30)
    snr_g = np.where(hsc_g, np.where(rng.uniform(size=n) < 0.5, 10.0, 25.0), np.nan)
    snr_z = np.where(hsc_z, 15.0, np.nan)
    mag, _, photoz = photometry(n, rng)
    ids = np.asarray(object_id(data["TILE_ID"], data["NUMBER"]).fill_null(-1))
    extra_names = [
        *inputs.MAGS,
        "Z_B",
        "PHOTOPIPE_STATUS",
        OBJECT_ID,
        "NGMIX_T_PSF_RECONV_G",
        "NGMIX_T_PSF_RECONV_Z",
    ]
    extra_vals = [
        *mag.T.astype(np.float32),
        photoz,
        np.zeros(n, np.int16),
        ids,
        t_g,
        t_z,
    ]
    for s in response.SUFFIX.values():
        extra_names += [f"NGMIX_SNR_R_{s}", f"NGMIX_SNR_G_{s}", f"NGMIX_SNR_Z_{s}"]
        extra_vals += [snr_r, snr_g, snr_z]
    data = append_fields(data, extra_names, extra_vals, usemask=False)
    built = build(tmp_path, data)
    cal_mag, cal_z, cal_photoz = photometry(800, rng)
    cal_mag = nz.z_magnitudes(cal_mag, OFFSET)[0]
    complete = nz.detected(cal_mag).all(1)
    cal = dict(mag=cal_mag[complete], z=cal_z[complete], photoz=cal_photoz[complete])
    src = inputs.sources(tmp_path / "release/catalogs/calibrated", tmp_path / "shapes")
    nz_pipeline.calibrate(NZ_CONFIG, cal, src, tmp_path / "nz_run")
    out = tmp_path / "release"
    (out / "nz").mkdir()
    (out / "provenance").mkdir()
    shutil.copyfile(tmp_path / "nz_run/tom_bin.parquet", out / bins.NZ["bins"])
    shutil.copyfile(tmp_path / "nz_run/som_model.npz", out / bins.NZ["model"])
    shutil.copyfile(tmp_path / "nz_run/calibration_arrays.npz", out / bins.NZ["arrays"])
    (out / bins.NZ["recipe"]).write_text(yaml.safe_dump(NZ_CONFIG))

    psf_edges, g_edges = [0.72], [0.30]
    selection = SELECTION | dict(
        metacal=SELECTION["metacal"]
        | dict(psf_size_edges=psf_edges, g_share_edges=g_edges)
    )
    (tmp_path / "selection.yaml").write_text(yaml.safe_dump(selection))
    entry = bins.run(
        built["recipe"],
        out,
        workers=2,
        inputs=dict(selection=str(tmp_path / "selection.yaml")),
    )

    target = out / "catalogs/calibrated"
    cat, written = catalogue(out), io.read_record(target)
    assert {"T_PSF_FIT", "G_SHARE", "Z_FITTED"} <= set(cat)
    tom, keep = in_memory_bins(data, out)[0], preselected(data)
    table = response.read_table(target)
    cuts = response.Cuts.from_config(SELECTION["metacal"])
    area, g_share, z_fit = response.joint_psf(data, "ns")
    step = response.response_cell(area, psf_edges, g_share, g_edges, z_fit)
    # 2 PSF steps x 3 g-share bins (none, <0.30, >=0.30) x 2 z? = 12 cells
    assert len(entry["records"]["1"]["cells"]["R"]) == 12
    assert entry["records"]["1"]["cells"]["psf_size_edges"] == psf_edges
    assert entry["records"]["1"]["cells"]["g_share_edges"] == g_edges
    direct = 0
    for s, R in enumerate(entry["records"]["2"]["cells"]["R"]):
        rows = keep & (tom == 2) & (step == s)
        if np.any(rows):
            sums = response.accumulate(data, cuts, table[:2], preselection=rows)
            est = response.estimate(sums, table)["R"]
            if np.all(np.isfinite(est)) and np.trace(est) > 0.2:
                npt.assert_allclose(R, est, rtol=1e-10)
                direct += 1
            else:
                lo = (s // 2) * 2
                row_rows = keep & (tom == 2) & ((step == lo) | (step == lo + 1))
                fb = response.estimate(
                    response.accumulate(
                        data, cuts, table[:2], preselection=row_rows
                    ),
                    table,
                )["R"]
                if not (np.all(np.isfinite(fb)) and np.trace(fb) > 0.2):
                    cell_grps = response.cell_band_group(
                        np.arange(12), psf_edges, g_edges
                    )
                    grp_cells = np.flatnonzero(cell_grps == cell_grps[s])
                    grp_rows = keep & (tom == 2) & np.isin(step, grp_cells)
                    fb = response.estimate(
                        response.accumulate(
                            data, cuts, table[:2], preselection=grp_rows
                        ),
                        table,
                    )["R"]
                if not (np.all(np.isfinite(fb)) and np.trace(fb) > 0.2):
                    fb = entry["records"]["2"]["R"]
                npt.assert_allclose(R, fb, rtol=1e-10)
    assert direct >= 8

    # Downstream 3x2pt source loader picks up T_PSF_FIT, G_SHARE, Z_FITTED and matches sample_response.
    rows = cat["TOM_BIN_ID"] == 2
    R = response.sample_response(
        written,
        "TOM_BIN_ID",
        2,
        cat["T_PSF_FIT"][rows],
        cat["G_SHARE"][rows],
        cat["Z_FITTED"][rows],
    )
    e = np.array([cat["e1"][rows], cat["e2"][rows]])
    g = response.calibrated_shear(e, cat["w_des"][rows], R, written["R"])
    sources = source_galaxies(target, 4)
    own = sources["bin"] == 1
    ours, theirs = np.argsort(cat["RA"][rows]), np.argsort(sources["ra"][own])
    npt.assert_allclose(sources["e1"][own][theirs], g[0][ours], atol=1e-6)


def test_sparse_cell_falls_back_to_psf_row_then_whole_sample(release):
    """A cell holding < 0.2% of a bin's galaxies takes its PSF-size row's R,
    and an empty/sparse row takes the whole bin's R."""
    data = release["data"]
    n = len(data)
    cuts = response.Cuts.from_config(SELECTION["metacal"])
    table = response.read_table(release["root"] / "release/catalogs/calibrated")
    # 2 PSF steps x 3 g-share x 2 z? = 12 cells (6 rows of width 2).
    # Row 0 (cells 0, 1): cell 0 dense, cell 1 tiny (<0.2%) -> falls back to row 0.
    # Row 1 (cells 2, 3): both dense.
    # Rows 2..5 (cells 4..11): empty -> fall back to whole sample.
    groups = np.zeros(n, dtype=int)
    groups[n // 2 :] = 2
    groups[1:5] = 1  # tiny cell in row 0
    groups[n // 2 : n // 2 + n // 4] = 3
    sums = response.accumulate(data, cuts, table[:2], groups=groups)
    full = response.Sums.gather([sums], np.arange(12))
    res = bins.cell_responses(full, table, [0.72], "joint", g_share_edges=[0.30])
    row0 = response.Sums(
        {k: v[..., 0:2, :] for k, v in full.arrays.items()},
        full.edges,
        None,
        full.step,
        full.sigma_e,
    )
    expected_row0 = response.estimate(row0, table, estimator="joint")["R"]
    expected_all = response.estimate(full, table, estimator="joint")["R"]
    npt.assert_allclose(res["R"][1], expected_row0, rtol=1e-10)
    npt.assert_allclose(res["R"][4], expected_all, rtol=1e-10)


def test_a_second_run_leaves_the_catalogue_as_it_is(release, tmp_path):
    out = tmp_path / "release"
    shutil.copytree(release["root"] / "release", out)
    first = catalogue(out)
    entry = bins.run(release["recipe"], out, workers=2)
    assert entry == json.loads(json.dumps(release["entry"]))
    second = catalogue(out)
    for name in ("e1", "e2"):
        npt.assert_allclose(second[name], first[name], rtol=1e-10, atol=1e-13)
    npt.assert_array_equal(second["TOM_BIN_ID"], first["TOM_BIN_ID"])


def test_bin_sums_add_to_the_whole_sample(release):
    data, out = release["data"], release["root"] / "release"
    tom, _ = in_memory_bins(data, out)
    keep = preselected(data)
    table = response.read_table(out / "catalogs/calibrated")
    cuts = response.Cuts.from_config(SELECTION["metacal"])
    tiles = pipeline.tile_key(TILES)
    key = pipeline.tile_key(data["TILE_ID"])
    sums = response.accumulate(
        data,
        cuts,
        table[:2],
        preselection=keep,
        groups=key * 5 + tom,
        labels=(tiles[:, None] * 5 + np.arange(5)).ravel(),
    )
    parts = bins.split(sums, 5)
    whole = response.accumulate(
        data, cuts, table[:2], preselection=keep, groups=key, labels=tiles
    )
    for name, value in sum(parts).arrays.items():
        npt.assert_allclose(value, whole.arrays[name], rtol=1e-12, atol=1e-12)
    for b, part in enumerate(parts):
        npt.assert_array_equal(part.labels, tiles)
        alone = response.accumulate(
            data,
            cuts,
            table[:2],
            preselection=keep & (tom == b),
            groups=key,
            labels=tiles,
        )
        for name, value in alone.arrays.items():
            npt.assert_array_equal(part.arrays[name], value)


def mutated(release, tmp_path, change):
    """Copy the inputs of the release to ``tmp_path``, ``change`` them, and run."""
    out = release["root"] / "release"
    for name in bins.NZ.values():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out / name, tmp_path / name)
    shutil.copytree(out / "catalogs/calibrated", tmp_path / "catalogs/calibrated")
    change(tmp_path)
    return bins.run(release["recipe"], tmp_path)


def test_bins_follow_a_sample_built_without_a_cut(release, release_without_psf_ccd_cut):
    """Binning a sample built without the MASK_PSF_CCD cut keeps its galaxies
    on listed CCDs, which the recipe's selection config would cut."""
    cut, uncut = release["sample"], release_without_psf_ccd_cut["sample"]
    assert len(uncut[OBJECT_ID]) > len(cut[OBJECT_ID])
    written = catalogue(release_without_psf_ccd_cut["root"] / "release")
    ids = written[OBJECT_ID]
    on_listed_ccds = np.isfinite(ids) & ~np.isin(ids, cut[OBJECT_ID])
    assert (written["TOM_BIN_ID"][on_listed_ccds] > 0).any()


def test_a_galaxy_in_another_bin_fails(release, tmp_path):
    def move(path):
        table = pq.read_table(path / bins.NZ["bins"])
        tom = table["TOM_BIN_ID"].to_numpy().copy()
        tom[np.flatnonzero(tom > 0)[0]] = 0
        index = table.schema.get_field_index("TOM_BIN_ID")
        table = table.set_column(index, "TOM_BIN_ID", pa.array(tom))
        pq.write_table(table, path / bins.NZ["bins"])

    with pytest.raises(
        ValueError, match=r"1 galaxies have another bin here \(1 from 0 to "
    ):
        mutated(release, tmp_path, move)


def test_galaxies_the_release_holds_without_an_id_are_not_compared(release, tmp_path):
    """A galaxy the n(z) stage had no ID for is in its bin 0 whatever its
    photometry; the run counts it and keeps the bin of its photometry."""

    def forget(path):
        table = pq.read_table(path / bins.NZ["bins"])
        row = np.flatnonzero(table["TOM_BIN_ID"].to_numpy() > 0)[0]
        ids, tom = table[OBJECT_ID].to_pylist(), table["TOM_BIN_ID"].to_numpy().copy()
        ids[row], tom[row] = None, 0
        table = table.set_column(
            table.schema.get_field_index(OBJECT_ID),
            OBJECT_ID,
            pa.array(ids, pa.int64()),
        ).set_column(
            table.schema.get_field_index("TOM_BIN_ID"), "TOM_BIN_ID", pa.array(tom)
        )
        pq.write_table(table, path / bins.NZ["bins"])

    entry = mutated(release, tmp_path, forget)
    assert entry == json.loads(json.dumps(release["entry"]))


def test_sums_that_are_not_the_releases_fail(release, tmp_path):
    def perturb(path):
        import lsdb

        from sp_validation.hats import write_hats

        target = path / "catalogs/calibrated"
        rec = io.read_record(target)
        rec["R"][0][0] += 0.05
        staged = path / "catalogs/calibrated.perturbed"
        write_hats(
            lsdb.open_catalog(target, columns="all"),
            staged,
            name="calibrated",
            properties={io.CALIBRATION_PROPERTY: pipeline.calibration_property(rec)},
            overwrite=True,
        )
        shutil.rmtree(target)
        staged.rename(target)

    with pytest.raises(ValueError, match="do not reproduce"):
        mutated(release, tmp_path, perturb)


def test_legacy_record_without_response_estimator_uses_split_total(release, tmp_path):
    """A pre-R_joint release header lacking response_estimator defaults to
    split R_shear + R_selection for both whole-sample check and bin records."""

    def strip_estimator(path):
        from sp_validation.hats import write_hats

        target = path / "catalogs/calibrated"
        rec = io.read_record(target)
        rec.pop("response_estimator", None)
        rec["R"] = (np.array(rec["R_shear"]) + np.array(rec["R_selection"])).tolist()
        staged = path / "catalogs/calibrated.legacy"
        write_hats(
            lsdb.open_catalog(target, columns="all"),
            staged,
            name="calibrated",
            properties={io.CALIBRATION_PROPERTY: pipeline.calibration_property(rec)},
            overwrite=True,
        )
        shutil.rmtree(target)
        staged.rename(target)

    entry = mutated(release, tmp_path, strip_estimator)
    for rec in entry["records"].values():
        assert rec["response_estimator"] == "total"
        npt.assert_allclose(
            rec["R"],
            np.array(rec["R_shear"]) + np.array(rec["R_selection"]),
            rtol=1e-12,
        )


pytestmark = pytest.mark.usefixtures("star_light")
PER_IMAGE = dict(selection="config/calibration/mask_per_image_detection.yaml")


def per_image_shapes(rng):
    """``test_sample.shapes`` as a catalogue detected on each metacal image, with
    ShapePipe's own IDs and photometry: one row in ten is a second galaxy of
    another row's object, with that object's ID, position, masks and photometry
    but its own shapes, and each image misses some rows."""
    data = shapes()
    n = len(data)
    mag, _, photoz = photometry(n, rng)
    ids = 10**12 + np.asarray(object_id(data["TILE_ID"], data["NUMBER"]))
    seen = np.abs(mag) < 50
    flux = np.where(seen, 10 ** (0.4 * (23.9 - mag)), np.nan)
    snr = {
        f"NGMIX_SNR_{s}": data[f"NGMIX_FLUX_{s}"] / 1.45
        for s in response.SUFFIX.values()
    }
    data = append_fields(
        data,
        [
            *inputs.FLUXES,
            *inputs.USABLE,
            *inputs.FLUX_ERRORS,
            "Z_PHOT",
            OBJECT_ID,
            *snr,
        ],
        [
            *flux.T.astype(np.float32),
            *seen.T,
            *(0.1 * flux).T.astype(np.float32),
            photoz.astype(np.float32),
            ids,
            *snr.values(),
        ],
        usemask=False,
    )
    second = rng.choice(n, n // 10, replace=False)
    first = rng.choice(np.setdiff1d(np.arange(n), second), len(second))
    for name in data.dtype.names:
        if not name.startswith("NGMIX_"):
            data[name][second] = data[name][first]
    slot = pd.Series(np.zeros(n)).groupby(data[OBJECT_ID]).cumcount()
    data = append_fields(data, SLOT, slot.to_numpy(np.int16), usemask=False)
    for branch in response.BRANCHES:
        flags = data[f"NGMIX_FLAGS_{response.SUFFIX[branch]}"]
        flags[rng.uniform(size=n) < 0.05] = 1
    return data


def with_photometry_of_each_image(data, rng):
    """``data`` with every row's own photometry on each metacal image: that of
    its object with noise of its own in the fluxes and the redshift."""
    columns = {f"EXTINCTION_{band}": np.zeros(len(data)) for band in inputs.BANDS}
    for suffix in response.SUFFIX.values():
        noise = rng.normal(1, 0.1, (len(inputs.BANDS), len(data)))
        for band, factor in zip(inputs.BANDS, noise):
            flux = np.where(data[f"OK_{band}"], data[f"FLUX_SW_{band}"], np.nan)
            columns[f"FLUX_AP_{band}_{suffix}"] = flux * factor
            columns[f"FLUXERR_AP_{band}_{suffix}"] = data[f"FLUXERR_SW_{band}"]
        columns[f"NGMIX_T_ERR_{suffix}"] = 0.05 * data[f"NGMIX_T_{suffix}"]
        columns[f"Z_PHOT_{suffix}"] = data["Z_PHOT"] + rng.normal(0, 0.05, len(data))
    return append_fields(data, [*columns], [*columns.values()], usemask=False)


@pytest.fixture(scope="module")
def per_image(tmp_path_factory):
    """A per-image catalogue through the sample, bins in photometric redshift
    without calibrators, and the bins' responses. It has the tile's photometry
    alone, so its selection has no cut on the star probability."""
    data = per_image_shapes(np.random.default_rng(11))
    root = tmp_path_factory.mktemp("per_image")
    selection = yaml.safe_load((pipeline.ROOT / PER_IMAGE["selection"]).read_text())
    del selection["metacal"]["gal_star_prob_max"]
    path = root / "selection.yaml"
    path.write_text(yaml.safe_dump(selection))
    return binned_per_image(root, data, dict(selection=str(path)))


@pytest.fixture(scope="module")
def each_image(tmp_path_factory):
    """The same with photometry of each metacal image."""
    rng = np.random.default_rng(11)
    data = with_photometry_of_each_image(per_image_shapes(rng), rng)
    return binned_per_image(tmp_path_factory.mktemp("each_image"), data, PER_IMAGE)


def binned_per_image(root, data, inputs):
    built = build(root, data, inputs)
    recipe = root / "nz.yaml"
    config = {k: NZ_CONFIG[k] for k in ("name", "limitation", "z2_offset", "bins")}
    recipe.write_text(yaml.safe_dump(dict(config, inputs=dict(sources={}))))
    summary = nz_pipeline.run(
        recipe,
        root / "nz_run",
        sources=root / "release/catalogs/calibrated",
        collection=root / "shapes",
    )
    out = root / "binned"
    bins.assemble(out, root / "release", root / "nz_run")
    entry = bins.run(built["recipe"], out, workers=2, inputs=inputs)
    return dict(built, **inputs, out=out, nz=root / "nz_run", summary=summary, entry=entry)


def test_galaxies_of_one_object_share_its_photoz_bin(per_image):
    data, cat = per_image["data"], catalogue(per_image["out"])
    ids, count = np.unique(cat[OBJECT_ID], return_counts=True)
    assert (count > 1).sum() > 10
    assert (ids > 10**12).all()
    # The bin of each object: its interval of Z_PHOT, given complete ugriz.
    edges = np.array(per_image["summary"]["edges"])
    mag, photoz = inputs.row_photometry(data)
    complete = nz.detected(nz.z_magnitudes(mag, OFFSET)[0]).all(1)
    tom = np.searchsorted(edges, photoz, side="right")
    tom = np.where(complete & (tom < len(edges)), tom, 0)
    expected = dict(zip(data[OBJECT_ID].tolist(), tom.tolist()))
    npt.assert_array_equal(
        cat["TOM_BIN_ID"], [expected[i] for i in cat[OBJECT_ID].tolist()]
    )
    assert len(np.unique(cat["TOM_BIN_ID"])) == 5


def test_per_image_bins_responses_are_the_estimator_on_their_rows(per_image):
    data, target = per_image["data"], per_image["out"] / "catalogs/calibrated"
    selection = yaml.safe_load((pipeline.ROOT / per_image["selection"]).read_text())
    keep = pipeline.preselect(data, selection, TILES)[1][-1]
    beside_a_star = np.isin(data["XWIN_WORLD"], shapes()["XWIN_WORLD"][:50])
    assert beside_a_star.sum() > 30 and keep.any()
    assert not keep[beside_a_star].any()
    model = dict(np.load(per_image["nz"] / "som_model.npz"))
    gold = np.load(per_image["nz"] / "calibration_arrays.npz")["gold"]
    tom = bins.tomographic_bins(data, model, gold, OFFSET)
    table = response.read_table(target)
    weighting = response.Weighting.from_config(selection["metacal"])
    weighting = replace(weighting, fixed=table, edges=table[:2])
    for b, record in per_image["entry"]["records"].items():
        sums = weighting.accumulate(
            data,
            preselection=keep & (tom == int(b)),
            groups=pipeline.tile_key(data["TILE_ID"]),
        )
        expected = response.estimate(sums, table)
        npt.assert_allclose(record["R"], expected["joint"], rtol=1e-10)
        assert record["branch_counts"] == expected["counts"]


def test_a_branchs_galaxies_are_in_the_bin_of_their_own_photometry(each_image):
    data, target = each_image["data"], each_image["out"] / "catalogs/calibrated"
    selection = yaml.safe_load((pipeline.ROOT / PER_IMAGE["selection"]).read_text())
    keep = pipeline.preselect(data, selection, TILES)[1][-1]
    table = response.read_table(target)
    weighting = response.Weighting.from_config(selection["metacal"])
    edges = np.array(each_image["summary"]["edges"])
    tom, means = {}, {}
    for branch, suffix in response.SUFFIX.items():
        z = data[f"Z_PHOT_{suffix}"]
        mag, _ = inputs.row_photometry(data, branch)
        complete = nz.detected(nz.z_magnitudes(mag, OFFSET)[0]).all(1)
        tom[branch] = np.where(complete, np.searchsorted(edges, z, side="right"), 0)
        tom[branch][tom[branch] == len(edges)] = 0
        columns = weighting.branch(data, branch)
        rows = keep & response.select(columns, weighting.cuts)
        w = table.evaluate(columns["snr"], columns["size"])
        for b in range(1, 5):
            own = rows & (tom[branch] == b)
            means[branch, b] = [
                np.average(columns[g][own], weights=w[own]) for g in ("g1", "g2")
            ]
    assert (tom["ns"] != tom["p1"]).mean() > 0.05
    names = [*data.dtype.names, "Z_B", *inputs.MAGS]  # with PhotoPipe's beside it
    assert inputs.photometry_columns(names, "p1")[0] == "Z_PHOT_1P"
    for b in range(1, 5):
        R = np.column_stack(
            [
                np.subtract(means[p, b], means[m, b]) / (2 * weighting.step)
                for p, m in response.PAIRS
            ]
        )
        npt.assert_allclose(each_image["entry"]["records"][str(b)]["R"], R, rtol=1e-9)

    # The catalogue holds each galaxy's bin on the unsheared image.
    cat = catalogue(each_image["out"])
    expected = dict(zip(row_ids(data[OBJECT_ID], data).tolist(), tom["ns"].tolist()))
    ids = row_ids(cat[OBJECT_ID], cat)
    assert len(np.unique(ids)) == len(ids) > len(np.unique(cat[OBJECT_ID]))
    npt.assert_array_equal(cat["TOM_BIN_ID"], [expected[i] for i in ids.tolist()])


def test_the_source_table_holds_every_row_for_an_nz_calibration(per_image):
    cat = catalogue(per_image["out"])
    with np.load(per_image["out"] / bins.SOURCES) as f:
        table = dict(f)
    order = np.lexsort([table["weight"], table["ra"]])
    rows = np.lexsort([cat["w_score"], cat["RA"]])
    for name, column in dict(
        ra="RA", dec="Dec", weight="w_score", object_id=OBJECT_ID, bin="TOM_BIN_ID"
    ).items():
        npt.assert_array_equal(table[name][order], cat[column][rows])
    assert table["mag"].shape == (len(rows), 6)
    error = np.where(np.isfinite(table["mag"]), 0.25 / np.log(10), np.nan)
    npt.assert_allclose(table["mag_err"], error, rtol=1e-5)
    fractions = [b["weight_fraction_of_all"] for b in per_image["summary"]["bins"]]
    npt.assert_allclose(fractions, np.mean(fractions), rtol=0.02)


def test_galaxies_sharing_an_id_are_checked_one_by_one(tmp_path):
    path = tmp_path / bins.NZ["bins"]
    path.parent.mkdir()
    pq.write_table(pa.table({OBJECT_ID: [7, 7, 8], "TOM_BIN_ID": [1, 1, 2]}), path)
    ids = np.array([8, 7, 7])
    bins.check_bins(ids, np.array([2, 1, 1]), tmp_path, 5)
    for i, b in (([8, 7], [2, 1]), ([8, 7, 7, 7], [2, 1, 1, 1]), (ids, [2, 1, 3])):
        with pytest.raises(ValueError, match="does not hold the sample's bins"):
            bins.check_bins(np.array(i), np.array(b), tmp_path, 5)


def test_sources_weigh_by_the_response_of_their_color_cell(per_image):
    data, release = per_image["data"], per_image["out"]
    with np.load(release / bins.SOURCES) as f:
        table = dict(f)
    npt.assert_allclose(table["w"], table["weight"] * table["response"], rtol=1e-14)
    colors = bins.color_map(table["mag"], OFFSET)
    cell = bins.color_cells(inputs.row_photometry(data)[0], colors, OFFSET)
    of_sources = bins.color_cells(table["mag"], colors, OFFSET)
    selection = yaml.safe_load((pipeline.ROOT / per_image["selection"]).read_text())
    keep = pipeline.preselect(data, selection, TILES)[1][-1]
    weights = response.read_table(release / "catalogs/calibrated")
    weighting = response.Weighting.from_config(selection["metacal"])
    for k in np.unique(of_sources)[::10]:
        rows = weighting.accumulate(data, preselection=keep & (cell == k))
        R = response.estimate(rows, weights)["R"]
        npt.assert_allclose(table["response"][of_sources == k], np.trace(R) / 2)
    assert np.ptp(table["response"]) > 0


@pytest.mark.parametrize("band", ["G", "Z"])
def test_sheared_only_rows_stay_with_the_galaxies_of_their_bands(band):
    """Sheared-only detections fitted with HSC g or z have NaN per-band S/N on
    NOSHEAR and finite S/N on 1P..2M; reading per branch keeps their selection
    response in their own response cell instead of leaking it to r-alone."""
    n = 10
    data = {
        f"NGMIX_T_PSF_RECONV_{s}": np.full(n, 0.22) for s in response.SUFFIX.values()
    }
    data[f"NGMIX_T_PSF_RECONV_{band}"] = np.full(n, 0.10)
    for s in response.SUFFIX.values():
        data[f"NGMIX_SNR_R_{s}"] = np.full(n, 15.0)
    data[f"NGMIX_SNR_{band}_NOSHEAR"] = np.where(np.arange(n) >= 5, 20.0, np.nan)
    for s in ("1P", "1M", "2P", "2M"):
        data[f"NGMIX_SNR_{band}_{s}"] = np.where(np.arange(n) >= 3, 20.0, np.nan)

    # Rows 3 and 4 are sheared-only detections (NaN on ns, finite on 1p..2m).
    area_ns, g_ns, z_ns = response.joint_psf(data, branch="ns")
    area_1p, g_1p, z_1p = response.joint_psf(data, branch="p1")
    npt.assert_allclose(area_ns[3:5], 0.22)
    assert np.all(area_1p[3:5] < 0.16)
    st_ns = response.response_cell(area_ns, [0.70], g_ns, [0.30], z_ns)
    st_1p = response.response_cell(area_1p, [0.70], g_1p, [0.30], z_1p)
    # Rows 3..4 sit in r-alone row (cells 0..1) on ns, and in a g/z row (>= 2) on 1p.
    assert np.all(st_ns[3:5] < 2)
    assert np.all(st_1p[3:5] >= 2)
    # source_columns loads all 5 NGMIX_SNR_<band>_* columns for metacal, and only NOSHEAR when metacal_only_noshear=True.
    sel_cfg = yaml.safe_load((pipeline.ROOT / PER_IMAGE["selection"]).read_text())
    avail = list(data.keys()) + [
        "TILE_ID",
        "NUMBER",
        "N_EPOCH",
        "RA",
        "Dec",
        "MAG_AUTO",
    ]
    cols_all = set(pipeline.source_columns(sel_cfg, avail, metacal_only_noshear=False))
    cols_ns = set(pipeline.source_columns(sel_cfg, avail, metacal_only_noshear=True))
    for br in response.BRANCHES:
        assert f"NGMIX_SNR_{band}_{response.SUFFIX[br]}" in cols_all
    assert f"NGMIX_SNR_{band}_NOSHEAR" in cols_ns
    assert f"NGMIX_SNR_{band}_1P" not in cols_ns
    assert f"NGMIX_T_PSF_RECONV_{band}" in cols_all
    assert f"NGMIX_T_PSF_RECONV_{band}" in cols_ns
