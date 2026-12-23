"""The calibrated sample: its chunked build equals the in-memory calibration.

A synthetic shape catalogue over four neighbouring tiles is calibrated twice:
by ``response.calibrate_catalogue`` on all rows at once, the definition, and
by the sample build in chunks and from a HATS catalogue. Both must give the same
galaxies, weights, response and calibrated shapes.
"""

import hashlib
import json
import shutil

import lsdb
import numpy as np
import numpy.testing as npt
import pandas as pd
import pyarrow.parquet as pq
import pytest
import yaml
from cs_util import cfis
from hats.io.validation import is_valid_catalog
from numpy.lib.recfunctions import append_fields

from sp_validation import ccds, io, masks, response
from sp_validation.assembly.object_id import OBJECT_ID, object_id
from sp_validation.galaxy import classification_galaxy_overlap_ra_dec
from sp_validation.hats import write_hats
from sp_validation.sample import compare, pipeline, snapshot
from sp_validation.survey import effective_survey_stats

TILES = ["200.290", "201.290", "201.291", "202.290"]
SELECTION = yaml.safe_load(
    (pipeline.ROOT / "config/calibration/mask_v2.0.yaml").read_text()
)
N = 6000


def shapes(seed=3):
    """Rows with every column the build reads, over ``TILES``. Positions reach
    past the tile edges, so neighbours share objects."""
    rng = np.random.default_rng(seed)
    names = pipeline.source_columns(SELECTION)
    integer = {"FLAGS": "i2", "NUMBER": "i4", "N_EPOCH": "i2", "NGMIX_N_EPOCH": "i2"}
    integer["NGMIX_MCAL_TYPES_FAIL"] = "i2"
    integer.update({name: "i4" for name in ccds.EPOCH_COLUMNS})
    dtype = [
        (name, "?" if name.startswith("MASK_") else integer.get(name, "f8"))
        for name in names
    ]
    d = np.zeros(N, dtype=dtype)
    tile = rng.integers(0, len(TILES), N)
    d["TILE_ID"] = np.array(TILES, dtype=float)[tile]
    d["NUMBER"] = np.arange(N)
    for i, name in enumerate(TILES):
        ra, dec = cfis.get_tile_coord_from_nixy(*([n] for n in name.split(".")))
        here = tile == i
        scale = np.cos(np.radians(dec[0].value))
        d["XWIN_WORLD"][here] = (
            ra[0].value + rng.uniform(-0.27, 0.27, here.sum()) / scale
        )
        d["YWIN_WORLD"][here] = dec[0].value + rng.uniform(-0.27, 0.27, here.sum())
    d["FLAGS"] = rng.choice([0, 1, 2, 3, 16, 18, 19], N)
    for name in names:
        if name.startswith("MASK_"):
            d[name] = rng.uniform(size=N) < 0.03
    d["N_EPOCH"] = rng.integers(1, 5, N)
    # Epochs on the selection's listed CCDs and on others; one in ten unused.
    listed = pd.read_csv(
        ccds.ROOT / SELECTION["ccds"]["MASK_PSF_CCD"], comment="#"
    ).query("ccd >= 0")
    for k in ccds.EPOCHS:
        on_list = rng.uniform(size=N) < 0.03
        row = rng.integers(0, len(listed), N)
        d[f"EXP_ID_{k}"] = np.where(on_list, listed["exp"].to_numpy()[row], 1)
        d[f"CCD_{k}"] = np.where(on_list, listed["ccd"].to_numpy()[row], 0)
        d[f"HSM_FLAG_PSF_{k}"] = (k > d["N_EPOCH"]) | (rng.uniform(size=N) < 0.1)
    d["NGMIX_N_EPOCH"] = rng.integers(0, 4, N)
    d["NGMIX_MCAL_TYPES_FAIL"] = rng.uniform(size=N) < 0.02
    d["MAG_AUTO"] = rng.uniform(14, 31, N)
    for i in (1, 2):
        d[f"NGMIX_G{i}_PSF_ORIG_NOSHEAR"] = np.where(
            rng.uniform(size=N) < 0.02, -10, rng.normal(0, 0.02, N)
        )
    intrinsic = rng.normal(0, 0.25, (2, N))
    # From its own generator, so that every other column keeps its draws.
    d["NGMIX_T_PSF_ORIG_NOSHEAR"] = np.random.default_rng(seed + 1).uniform(
        0.13, 0.26, N
    )
    flux = 10 ** rng.uniform(0.8, 2.9, N)
    size = 10 ** rng.uniform(-0.3, 1.1, N)
    matrix = np.array([[0.8, 0.02], [-0.01, 0.75]])
    for shear, g in zip(
        ("NOSHEAR", "1P", "1M", "2P", "2M"),
        ([0, 0], [0.01, 0], [-0.01, 0], [0, 0.01], [0, -0.01]),
    ):
        e = intrinsic + (matrix @ g)[:, None] + 0.003
        # Flux and size respond to the shear, so objects cross the cuts and
        # change weight cell between branches.
        gain = 1 + 3 * (intrinsic[0] * g[0] + intrinsic[1] * g[1])
        d[f"NGMIX_G1_{shear}"], d[f"NGMIX_G2_{shear}"] = e
        d[f"NGMIX_FLUX_{shear}"] = flux * gain
        d[f"NGMIX_FLUX_ERR_{shear}"] = 1
        d[f"NGMIX_T_{shear}"] = size / gain
        d[f"NGMIX_T_PSF_RECONV_{shear}"] = 1
        d[f"NGMIX_FLAGS_{shear}"] = rng.uniform(size=N) < 0.01
    return d


def in_memory(data, selection=SELECTION):
    """The definition: ``selection`` and ``response.calibrate_catalogue`` on all
    rows, with ``overlap`` from ``PRIMARY`` where ``data`` carries it."""
    overlap = (
        data["PRIMARY"]
        if "PRIMARY" in data.dtype.names
        else classification_galaxy_overlap_ra_dec(data)
    )
    comprehensive = append_fields(
        data, ["overlap", "mag"], [overlap, data["MAG_AUTO"]], usemask=False
    )
    keep = masks.catalogue_selection(selection, comprehensive)
    cal = response.calibrate_catalogue(data, selection["metacal"], preselection=keep)
    index = cal["index"]
    ids = object_id(data["TILE_ID"][index], data["NUMBER"][index]).to_numpy()
    order = np.argsort(ids)
    return cal, dict(id=ids[order], e=cal["e"][:, order], w=cal["w"][order])


def chunked(data, parts, rng):
    """The build's sums over a random split of ``data`` into ``parts``."""
    part = rng.integers(0, parts, len(data))
    results = [pipeline.select(data[part == i], SELECTION, TILES) for i in range(parts)]
    rows = {
        name: np.concatenate([r["rows"][name] for r in results])
        for name in results[0]["rows"]
    }
    sums = response.Sums.gather((r["sums"] for r in results), pipeline.tile_key(TILES))
    table = response.fit_table(sums, 3)
    return rows, table, response.estimate(sums, table)


def test_chunked_build_equals_the_in_memory_calibration():
    data = shapes()
    cal, expected = in_memory(data)
    assert 500 < len(expected["id"]) < 0.5 * N
    on_list = ccds.on_list(data, ccds.read(SELECTION["ccds"]["MASK_PSF_CCD"]))
    assert 0.02 < on_list.mean() < 0.2  # the CCD cut is exercised
    cut = object_id(data["TILE_ID"][on_list], data["NUMBER"][on_list]).to_numpy()
    assert not np.isin(expected["id"], cut).any()
    counts = cal["result"]["counts"]
    assert len(set(counts.values())) > 1  # branches select differently
    rows, table, estimate = chunked(data, 7, np.random.default_rng(1))
    npt.assert_allclose(table.w, cal["table"].w, rtol=1e-12)
    npt.assert_array_equal(table.count, cal["table"].count)
    for name in ("total", "shear", "selection", "joint", "c_e"):
        npt.assert_allclose(
            estimate[name], cal["result"][name], rtol=1e-10, atol=1e-14, err_msg=name
        )
    assert abs(estimate["selection"][0, 0]) > 1e-3  # the selection term is exercised
    assert estimate["counts"] == counts
    out = pipeline.calibrate(rows, table, estimate).to_pydict()
    order = np.argsort(out[OBJECT_ID])
    npt.assert_array_equal(np.array(out[OBJECT_ID])[order], expected["id"])
    npt.assert_allclose(np.array(out["w_des"])[order], expected["w"], rtol=1e-12)
    for i, name in enumerate(("e1", "e2")):
        npt.assert_allclose(np.array(out[name])[order], expected["e"][i], atol=1e-12)


def test_overlap_neighbours_come_from_the_tile_set():
    data = shapes()
    whole = classification_galaxy_overlap_ra_dec(data)
    assert 0.5 < whole.mean() < 0.98
    one = data["TILE_ID"] == 201.290
    alone = classification_galaxy_overlap_ra_dec(data[one])
    listed = classification_galaxy_overlap_ra_dec(data[one], tiles=TILES)
    # Alone, the tile has no neighbour and keeps the objects it shares.
    assert alone.sum() > whole[one].sum()
    npt.assert_array_equal(listed, whole[one])


def with_primary(data, seed=5):
    """``data`` with a ``PRIMARY`` flag that disagrees with the RA/Dec overlap cut
    on about a fifth of the rows."""
    cut = classification_galaxy_overlap_ra_dec(data)
    flip = np.random.default_rng(seed).uniform(size=len(data)) < 0.2
    return append_fields(data, "PRIMARY", cut ^ flip, usemask=False)


def test_primary_column_is_the_overlap_cut(monkeypatch):
    data = with_primary(shapes())
    # PRIMARY wraps across RA 0°/360°: rows either side of the dateline keep
    # their flag, where the RA/Dec cut has no neighbour to compare against.
    data["XWIN_WORLD"][:4] = [359.9, 359.99, 0.01, 0.1]
    data["PRIMARY"][:4] = [True, False, True, False]
    assert "PRIMARY" in pipeline.source_columns(SELECTION, data.dtype.names)
    assert "PRIMARY" not in pipeline.source_columns(SELECTION, shapes().dtype.names)

    def computed(*args, **kwargs):
        raise AssertionError("the RA/Dec overlap cut ran on a PRIMARY catalogue")

    monkeypatch.setattr(pipeline, "classification_galaxy_overlap_ra_dec", computed)
    overlap = pipeline.with_derived(data, TILES)["overlap"]
    assert overlap.dtype == bool
    npt.assert_array_equal(overlap, data["PRIMARY"])


def test_catalogue_without_primary_cuts_overlap_on_ra_dec():
    data = shapes()
    npt.assert_array_equal(
        pipeline.with_derived(data, TILES)["overlap"],
        classification_galaxy_overlap_ra_dec(data, tiles=TILES),
    )


def test_rows_with_their_own_position_are_placed_there():
    """``RA``, ``DEC`` of a catalogue detected on each metacal image are the
    row's; its tile object may be elsewhere."""
    there = shapes()
    data = append_fields(
        there, ["RA", "DEC"], [there["XWIN_WORLD"], there["YWIN_WORLD"]], usemask=False
    )
    data["XWIN_WORLD"] = data["YWIN_WORLD"] = 0
    read = pipeline.source_columns(SELECTION, data.dtype.names)
    assert {"RA", "DEC"} <= set(read) and "XWIN_WORLD" not in read
    own, tile = (pipeline.with_derived(d, TILES) for d in (data, there))
    for name in ("RA", "Dec", "overlap"):
        npt.assert_array_equal(own[name], tile[name])


def test_run_reads_primary_from_the_catalogue(tmp_path):
    data = with_primary(shapes())
    result = build(tmp_path, data)
    target = tmp_path / "release" / "catalogs" / "calibrated"
    with io.Catalogue(target) as catalogue:
        out = catalogue.read()
    _, expected = in_memory(data)
    _, cut = in_memory(shapes())
    assert len(expected["id"]) != len(cut["id"])  # PRIMARY changes the sample
    npt.assert_array_equal(np.sort(out[OBJECT_ID]), expected["id"])
    assert result["result"]["selected_rows"] == len(expected["id"])


def test_a_catalogue_with_null_object_ids_builds(tmp_path):
    data = shapes()
    data["NUMBER"][:600] = -1
    ids = object_id(data["TILE_ID"], data["NUMBER"])
    frame = pd.DataFrame({name: data[name] for name in data.dtype.names})
    frame[OBJECT_ID] = pd.Series(ids, dtype=pd.ArrowDtype(ids.type))
    columns = pipeline._frame_to_columns(frame)
    npt.assert_array_equal(columns[OBJECT_ID][:600], -1)
    result = pipeline.select(columns, SELECTION, TILES)
    table = response.fit_table(result["sums"], 3)
    estimate = response.estimate(result["sums"], table)
    out = pipeline.calibrate(result["rows"], table, estimate)
    number = out["NUMBER"].to_numpy()
    assert (number < 0).any()
    npt.assert_array_equal(out[OBJECT_ID].is_null().to_numpy(False), number < 0)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """A snapshot, its shapes as HATS, a recipe, and the sample built from it."""
    return build(tmp_path_factory.mktemp("sample"), shapes())


def build(root, data, settings=None):
    """Write a snapshot of ``data``, its shapes as HATS (``root/shapes``) and a
    recipe under ``root``, and build the sample into ``root/release`` (with
    ``settings`` laid over the recipe)."""
    snap = root / "snap"
    snap.mkdir()
    counts = {t: int((data["TILE_ID"] == float(t)).sum()) for t in TILES}
    manifest = dict(
        status="complete", tiles={t: {"objects": n} for t, n in counts.items()}
    )
    (snap / "MANIFEST.json").write_text(json.dumps(manifest))
    sha = hashlib.sha256((snap / "MANIFEST.json").read_bytes()).hexdigest()
    frame = pd.DataFrame({name: data[name] for name in data.dtype.names})
    write_hats(
        lsdb.from_dataframe(
            frame, ra_column="XWIN_WORLD", dec_column="YWIN_WORLD", partition_rows=1500
        ),
        root / "shapes",
        properties={"source_manifest_sha256": sha},
    )
    recipe = root / "recipe.yaml"
    recipe.write_text(
        yaml.safe_dump(
            dict(
                snapshot=str(snap),
                catalogue=str(root / "shapes"),
                selection="config/calibration/mask_v2.0.yaml",
                footprint_nside=4096,
                output=str(root / "release"),
            )
        )
    )
    result = pipeline.run(recipe, workers=2, settings=settings)
    return dict(root=root, data=data, recipe=recipe, result=result, sha=sha)


def test_run_writes_the_in_memory_sample_as_hats(built):
    release = built["root"] / "release"
    target = release / "catalogs" / "calibrated"
    assert is_valid_catalog(target, strict=True)
    for unwanted in (
        release / "catalogs/response.json",
        release / "catalogs/des_weights.fits",
        release / "catalogs/response_sums.npz",
        release / "catalogs/survey.json",
        release / "catalogs/config_mask.yaml",
        release / "provenance",
    ):
        assert not unwanted.exists(), unwanted

    with io.Catalogue(target) as catalogue:
        assert len(catalogue.chunks) > 1
        assert catalogue.record is not None
        assert catalogue.whole.record == catalogue.record
        assert catalogue.whole[:5].record == catalogue.record
        out = catalogue.read()
    assert out.dtype.names == pipeline.columns("des")
    cal, expected = in_memory(built["data"])
    order = np.argsort(out[OBJECT_ID])
    npt.assert_array_equal(out[OBJECT_ID][order], expected["id"])
    npt.assert_allclose(out["w_des"][order], expected["w"], rtol=1e-12)
    npt.assert_allclose(out["e1"][order], expected["e"][0], atol=1e-12)
    npt.assert_allclose(out["e2"][order], expected["e"][1], atol=1e-12)
    npt.assert_array_equal(out["TILE_KEY"], np.rint(out["TILE_ID"] * 1000))

    written = io.open_catalogue(target).record
    lsdb_cat = lsdb.open_catalog(target)
    from_lsdb = json.loads(
        lsdb_cat.hc_structure.catalog_info.model_extra[io.CALIBRATION_PROPERTY]
    )
    assert from_lsdb == written
    npt.assert_allclose(written["R"], cal["result"]["R"], rtol=1e-10)
    assert written["response_estimator"] == "joint"
    npt.assert_allclose(written["R"], cal["result"]["joint"], rtol=1e-10)
    assert written["selected_rows"] == len(out) == built["result"]["selected_rows"]
    assert written["raw_rows"] == N
    table = response.read_table(target)
    npt.assert_allclose(table.w, cal["table"].w, rtol=1e-12)
    assert table.min_count == 3
    sums = response.Sums.gather(
        [pipeline.select(built["data"], SELECTION, TILES)["sums"]],
        pipeline.tile_key(TILES),
    )
    _, _, covariance = response.jackknife(sums, response.refit(3))
    npt.assert_allclose(written["covariance"], covariance, rtol=1e-10, atol=1e-16)
    survey = written["survey"]
    assert survey["rows"] == len(out) and survey["area_deg2"] > 0
    stats = effective_survey_stats(
        expected["e"][0], expected["e"][1], expected["w"], survey["area_deg2"]
    )
    for name, value in stats.items():
        assert survey["samples"]["all"][name] == pytest.approx(value, rel=1e-10)
    assert np.ptp(expected["w"]) > 0  # the weights matter to these statistics
    assert out["NUMBER"].dtype == built["data"]["NUMBER"].dtype
    assert written["snapshot"] == dict(
        name="snap", tiles=len(TILES), manifest_sha256=built["sha"]
    )
    assert written["selection"]["metacal"] == SELECTION["metacal"]


def test_sample_records_its_snapshot_and_an_entry_is_checked_against_it(built):
    target = built["root"] / "release/catalogs/calibrated"
    record = dict(name="snap", tiles=len(TILES), manifest_sha256=built["sha"])
    assert snapshot.recorded(target) == record
    snapshot.check(dict(path=target, snapshot=record))
    snapshot.check(dict(path=target))  # nothing expected, no check
    for wrong in (dict(tiles=3), dict(manifest_sha256="0" * 64), dict(name="other")):
        with pytest.raises(ValueError, match="was built from snapshot"):
            snapshot.check(dict(path=target, snapshot=record | wrong))
    # A catalogue that records no snapshot fails an entry that expects one.
    with pytest.raises(ValueError, match="was built from snapshot None"):
        snapshot.check(dict(path=built["root"] / "shapes", snapshot=record))


def test_run_refuses_a_stale_catalogue_or_an_existing_sample(built):
    root = built["root"]
    with pytest.raises(FileExistsError):
        pipeline.run(built["recipe"])
    config = yaml.safe_load(built["recipe"].read_text())

    def rerun(name, manifest):
        snap = root / name
        snap.mkdir()
        (snap / "MANIFEST.json").write_text(json.dumps(manifest))
        recipe = root / f"{name}.yaml"
        recipe.write_text(yaml.safe_dump(config | dict(snapshot=str(snap))))
        return pipeline.run(recipe, root / f"{name}-out")

    manifest = json.loads((root / "snap/MANIFEST.json").read_text())
    # The snapshot grew after the catalogue was assembled from it.
    grown = json.loads(json.dumps(manifest))
    grown["tiles"]["203.290"] = {"objects": 10}
    with pytest.raises(ValueError, match="was not built from the manifest"):
        rerun("grown", grown)
    with pytest.raises(ValueError, match="not complete"):
        rerun("partial", manifest | dict(status="partial"))

    # Shapes that name the manifest but hold other rows than it lists.
    moved = json.loads(json.dumps(manifest))
    moved["tiles"][TILES[0]]["objects"] += 1
    moved["tiles"][TILES[1]]["objects"] -= 1
    shapes_copy = root / "shapes-moved"
    sha = hashlib.sha256(json.dumps(moved).encode()).hexdigest()
    write_hats(
        lsdb.open_catalog(root / "shapes", columns="all"),
        shapes_copy,
        properties={"source_manifest_sha256": sha},
    )
    config = config | dict(catalogue=str(shapes_copy))
    with pytest.raises(ValueError, match="2 tiles hold other rows"):
        rerun("moved", moved)


def test_universe_without_the_psf_ccd_cut_keeps_galaxies_on_listed_ccds(
    built, tmp_path
):
    """Option ``none`` of ``catalogue.psf_ccd_cut`` (universe v2_0_0), passed
    as the Lightcone recipe passes it, builds the sample without the cut."""
    options = pipeline.ROOT / "papers/tomographic/catalog/analyses/catalogue"
    pipeline.main(
        [str(built["recipe"]), "--output", str(tmp_path), "--workers", "2"]
        + ["--options", str(options / "options.yaml"), "--select", "psf_ccd_cut=none"]
    )
    target = tmp_path / "catalogs/calibrated"
    ids = np.sort(io.read_catalogue(target)[OBJECT_ID])
    _, uncut = in_memory(built["data"], masks.without_cut(SELECTION, "MASK_PSF_CCD"))
    npt.assert_array_equal(ids, uncut["id"])
    assert len(ids) > built["result"]["selected_rows"]
    cuts = io.open_catalogue(target).record["selection"]["dat"]
    assert "MASK_PSF_CCD" not in [cut["col_name"] for cut in cuts]


def test_compare_pairs_rows_and_finds_a_changed_shape(built, tmp_path):
    target = built["root"] / "release/catalogs/calibrated"
    same = compare.compare(target, target, workers=2)
    assert same["agree"] and same["only_new"] == same["only_reference"] == 0
    assert same["paired"]["by_id"] == built["result"]["selected_rows"]

    data = io.read_catalogue(target)
    other = data.copy()
    other["e1"][5] += 1e-6
    a, b, by_id = compare.pair(data, other[::-1])
    assert by_id == len(data)
    npt.assert_array_equal(data[OBJECT_ID][a], other[::-1][OBJECT_ID][b])
    # A reference row without an ID is paired on its position.
    legacy = np.empty(
        len(data), dtype=[*data.dtype.descr[:2], ("NUMBER", "i8"), ("TILE_ID", "f8")]
    )
    for name in ("RA", "Dec", "NUMBER", "TILE_ID"):
        legacy[name] = data[name]
    legacy["NUMBER"][:4] = -1
    a, b, by_id = compare.pair(data, legacy)
    assert (by_id, len(a)) == (len(data) - 4, len(data))
    npt.assert_array_equal(data["RA"][a], legacy["RA"][b])

    changed = tmp_path / "changed"
    shutil.copytree(target, changed)
    file = next(changed.glob("dataset/Norder=*/Dir=*/Npix=*.parquet"))
    table = pq.read_table(file)
    e1 = table["e1"].to_numpy().copy()
    e1[0] += 1e-6
    table = table.set_column(table.schema.get_field_index("e1"), "e1", [e1])
    pq.write_table(table, file)
    result = compare.compare(changed, target)
    assert not result["agree"]
    assert result["largest_difference"]["e1"] == pytest.approx(1e-6, rel=1e-6)
    assert result["largest_difference"]["e2"] == 0

    # A row missing from one sample, and a NaN where the other has a value.
    pq.write_table(pq.read_table(file).slice(1), file)
    result = compare.compare(changed, target)
    assert (result["only_new"], result["only_reference"]) == (0, 1)
    assert not result["agree"] and result["largest_difference"]["e1"] == 0
    files = sorted(changed.glob("dataset/Norder=*/Dir=*/Npix=*.parquet"))
    table = pq.read_table(files[-1])
    w = table["w_des"].to_numpy().copy()
    w[0] = np.nan
    table = table.set_column(table.schema.get_field_index("w_des"), "w_des", [w])
    pq.write_table(table, files[-1])
    result = compare.compare(changed, target)
    assert result["largest_difference"]["w_des"] == np.inf and not result["agree"]


def test_accumulate_catalogue_reads_chunked_hdf5_and_matches_in_memory(built, tmp_path):
    """``pipeline.accumulate_catalogue`` reads a tile-chunked HDF5 catalogue
    (as ShapePipe image simulations write) directly into ``response.Sums``,
    matching the in-memory calibration and reading the data weight table from
    a calibrated HATS catalogue's header."""
    import h5py

    data = built["data"]
    hdf5 = tmp_path / "final_cat_sim.hdf5"
    with h5py.File(hdf5, "w") as handle:
        grp = handle.create_group("patches").create_group("sim")
        for tile in TILES:
            grp.create_dataset(tile, data=data[data["TILE_ID"] == float(tile)])
        handle.attrs["n_tiles"] = len(TILES)

    sums = pipeline.accumulate_catalogue(hdf5, SELECTION)
    table = response.read_table(built["root"] / "release/catalogs/calibrated")
    est = response.estimate(sums, table)
    cal, _ = in_memory(data)
    for key in ("total", "shear", "selection", "c_e"):
        npt.assert_allclose(est[key], cal["result"][key], rtol=1e-10, atol=1e-14)
    assert est["counts"] == cal["result"]["counts"]

    # Non-tile chunk keys (e.g. HATS pixels) and nix < 100 tiles zero-pad cleanly.
    hats_sums = pipeline.accumulate_catalogue(built["root"] / "shapes", SELECTION)
    hats_est = response.estimate(hats_sums, table)
    npt.assert_allclose(hats_est["total"], cal["result"]["total"], rtol=1e-10)
    assert hats_est["counts"] == cal["result"]["counts"]


def test_overlap_keeps_each_position_once_across_0h():
    """Around RA 0 the first and the last tile of a row share the sky."""
    tiles = ["659.227", "660.227", "000.227", "001.227"]
    ra = (np.linspace(-0.8, 0.8, 2001) + 1e-5) % 360
    dec = np.full(len(ra), 23.5)
    kept = sum(
        classification_galaxy_overlap_ra_dec(
            {
                "TILE_ID": np.full(len(ra), float(t)),
                "XWIN_WORLD": ra,
                "YWIN_WORLD": dec,
            },
            tiles=tiles,
        ).astype(int)
        for t in tiles
    )
    assert (kept == 1).all()
