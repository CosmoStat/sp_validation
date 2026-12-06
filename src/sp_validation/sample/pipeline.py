"""Build a calibrated shear sample from a recipe.

A recipe (``config/calibration/sample/``) names the snapshot, its shape
catalogue, the selection config and the output directory. ``run`` makes two
passes over the catalogue's HEALPix pixels, in parallel:

1. :func:`measure` selects each pixel's galaxies and reduces them to
   per-(tile, cell) sums (:func:`sp_validation.response.accumulate`) and a
   per-tile cut flow, staging the selected rows. The sums of all pixels give
   the DES weight table (``fit_table``), the response ``R`` and the additive
   bias ``c_e`` of the whole sample (``estimate``), and their delete-one-tile
   jackknife covariance, with the table refitted per deletion.
2. :func:`write` gives each staged row its weight and calibrated ellipticity
   ``R⁻¹ (g − c_e)`` (``response.calibrate``) and writes its pixel of the HATS
   catalogue.

The pixels of the output are those of the input, so no row is ever moved
between files and the catalogue is never held in memory.

Products, under the output directory:

- ``catalogs/calibrated/``: the HATS catalogue (:data:`COLUMNS`), carrying in
  its header (``hats.properties``) both the snapshot (:mod:`.snapshot`) and
  the one ``calibration`` record (``R`` and its parts, ``c``, tile-jackknife
  covariance, weight scheme, the 20 × 20 weight table, selection cuts, survey
  statistics and built-from provenance). Once the n(z) stage has assigned the
  tomographic bins, :mod:`.bins` adds each bin's record under ``bins`` in that
  same header while keeping whole-sample ``e1``, ``e2`` on disk;
- ``masks/footprint-nside<N>-ring.fits``: the occupied-pixel footprint mask.
"""

import argparse
import json
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import healpy as hp
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from hats.catalog import PartitionInfo, TableProperties
from hats.io import paths, write_parquet_metadata
from hats.io.skymap import write_skymap
from hats.pixel_math import HealpixPixel
from hats.pixel_math.spatial_index import (
    SPATIAL_INDEX_COLUMN,
    SPATIAL_INDEX_ORDER,
    compute_spatial_index,
)

from .. import io, masks, response
from ..assembly.object_id import OBJECT_ID, object_id
from ..data_roots import load_yaml
from ..galaxy import classification_galaxy_overlap_ra_dec
from ..survey import effective_survey_stats
from . import snapshot

ROOT = Path(__file__).parents[3]

#: The catalogue's columns. ``e1``, ``e2`` are calibrated, ``w_des`` is the
#: shear weight, ``e1_PSF``, ``e2_PSF`` the PSF ellipticity at the galaxy,
#: ``TILE_KEY`` the tile as an integer (194248 for tile 194.248).
COLUMNS = (
    "RA",
    "Dec",
    "e1",
    "e2",
    "w_des",
    "e1_PSF",
    "e2_PSF",
    "SIZE_RATIO",
    "SNR",
    "N_EPOCH",
    "TILE_KEY",
    "TILE_ID",
    "NUMBER",
    OBJECT_ID,
    SPATIAL_INDEX_COLUMN,
)

_METACAL = [
    f"NGMIX_{quantity}_{response.SUFFIX[branch]}"
    for branch in response.BRANCHES
    for quantity in ("FLAGS", "G1", "G2", "FLUX", "FLUX_ERR", "T", "T_PSF_RECONV")
]
_SOURCE = {
    "RA": "XWIN_WORLD",
    "Dec": "YWIN_WORLD",
    "mag": "MAG_AUTO",
    "e1_PSF": "NGMIX_G1_PSF_ORIG_NOSHEAR",
    "e2_PSF": "NGMIX_G2_PSF_ORIG_NOSHEAR",
}
_METACAL_STAGE = "metacal (S/N, size, flags)"


def tile_key(tile_id):
    """Return tile IDs (strings ``"194.248"`` or floats) as integers, 194248."""
    return np.rint(np.asarray(tile_id, dtype=np.float64) * 1000).astype(np.int64)


def source_columns(selection):
    """Return the catalogue columns the build of ``selection`` reads."""
    cuts = [cut["col_name"] for cut in masks.catalogue_cuts(selection)]
    names = [name for name in cuts if name != "overlap" and name not in _SOURCE]
    names += ["TILE_ID", "NUMBER", "N_EPOCH", *_SOURCE.values(), *_METACAL]
    return sorted(set(names))


def with_derived(data, tiles):
    """Return ``data``'s columns with those the selection and the sample derive.

    These are the comprehensive catalogue's (``scripts/calibration/
    extract_info.py``): ``RA``, ``Dec``, ``mag``, ``e1_PSF``, ``e2_PSF``, and
    ``overlap``, True for an object kept by the tile-overlap cut.

    @sc [decision:dr6_catalogue.overlap_cut] overlap-neighbours-are-snapshot-tiles
    A tile's neighbours are looked up among ``tiles``, every tile of the
    snapshot, never among the tiles of the rows in hand.
    """
    columns = {name: data[name] for name in data.dtype.names}
    columns.update({name: data[source] for name, source in _SOURCE.items()})
    columns["overlap"] = classification_galaxy_overlap_ra_dec(data, tiles=tiles)
    return columns


def preselect(data, selection, tiles):
    """Return ``data``'s columns with the derived ones (:func:`with_derived`),
    and the rows kept before the catalogue cuts of ``selection`` and after
    each in turn."""
    columns = with_derived(data, tiles)
    kept = [np.ones(len(data), dtype=bool)]
    for cut in masks.get_masks_from_config(selection, columns)[0]:
        kept.append(kept[-1] & np.asarray(cut._mask, dtype=bool))
    return columns, kept


def select(data, selection, tiles):
    """Select the galaxies of ``data`` and reduce them to sums and staged rows.

    Parameters
    ----------
    data : numpy.ndarray
        rows of the shape catalogue, with :func:`source_columns`
    selection : dict
        selection config: the ``dat`` cuts and the ``metacal`` block
    tiles : list of str
        every tile ID of the snapshot, sorted

    Returns
    -------
    dict
        ``flow`` (stage, tile), the rows of each tile left after each cut;
        ``sums``, the :class:`~sp_validation.response.Sums` of the rows, over
        the ``TILE_KEY`` of the tiles they hold; and ``rows``, the selected
        galaxies with their uncalibrated shapes ``g1``, ``g2``

    @sc [decision:dr6_catalogue.sample_wide_calibration] sample-sums-add-over-chunks
    ``sums`` of disjoint sets of rows add to those of their union
    (``Sums.gather``), so the sample's one table, response and additive bias
    do not depend on how the catalogue is cut into pixels.
    """
    keys = tile_key(tiles)
    key = tile_key(data["TILE_ID"])
    tile = np.searchsorted(keys, key)
    if np.any(keys[np.minimum(tile, len(keys) - 1)] != key):
        raise ValueError("the catalogue holds a tile the snapshot does not list")

    def per_tile(index):
        return np.bincount(index, minlength=len(keys))

    columns, kept = preselect(data, selection, tiles)
    flow = [per_tile(tile[keep]) for keep in kept]
    keep = kept[-1]

    metacal = selection["metacal"]
    cuts = response.Cuts.from_config(metacal)
    edges = response.table_edges(cuts, metacal.get("des_num_bins", 20))
    sums = response.accumulate(
        data,
        cuts,
        edges,
        preselection=keep,
        groups=key,
        step=metacal.get("step", 0.01),
    )
    ns = response.branch_columns(data, "ns")
    keep = keep & response.select(ns, cuts)
    flow.append(per_tile(tile[keep]))
    names = ("RA", "Dec", "e1_PSF", "e2_PSF", "N_EPOCH", "TILE_ID", "NUMBER")
    rows = {name: columns[name][keep] for name in names}
    rows.update(
        g1=ns["g1"][keep],
        g2=ns["g2"][keep],
        SNR=ns["snr"][keep],
        SIZE_RATIO=ns["size"][keep],
    )
    return dict(flow=np.array(flow), sums=sums, rows=rows)


def accumulate_catalogue(path, selection):
    """Accumulate per-tile :class:`~sp_validation.response.Sums` directly from
    a raw ShapePipe catalogue (such as an image-simulation ``final_cat_*.hdf5``
    or a HATS collection) under ``selection``.
    """
    metacal = selection["metacal"]
    scheme = metacal.get("weight_scheme", "des")
    cuts = response.Cuts.from_config(metacal)
    edges = response.table_edges(cuts, metacal.get("des_num_bins", 20))
    sigma_e = metacal["sigma_eps_prior"] if scheme == "iv" else None
    columns = source_columns(selection)
    if sigma_e is not None:
        columns = sorted(
            set(columns)
            | {
                f"NGMIX_G{i}_ERR_{response.SUFFIX[b]}"
                for b in response.BRANCHES
                for i in (1, 2)
            }
        )
    with io.Catalogue(path) as catalogue:
        chunk_keys = sorted(catalogue.chunks)
        try:
            for k in chunk_keys:
                float(k)
            tiles = chunk_keys
        except ValueError:
            tiles = sorted(
                {f"{float(t):07.3f}" for t in np.unique(catalogue.whole["TILE_ID"])}
            )
        parts = []
        for chunk in catalogue.chunks.values():
            data = chunk.to_structured(columns)
            keep = preselect(data, selection, tiles)[1][-1]
            parts.append(
                response.accumulate(
                    data,
                    cuts,
                    edges,
                    preselection=keep,
                    groups=tile_key(data["TILE_ID"]),
                    sigma_e=sigma_e,
                    step=metacal.get("step", 0.01),
                )
            )
    return response.Sums.gather(parts, tile_key(tiles))


def calibrate(rows, table, estimate):
    """Return the catalogue columns of staged ``rows``.

    @sc [decision:dr6_catalogue.additive_bias,decision:dr6_catalogue.leakage_correction] calibrated-e-is-inverse-R-of-centred-g
    ``(e1, e2) = R⁻¹ (g − c_e)`` with the sample's one ``R`` and ``c_e``, and
    ``w_des`` is the sample's table at the galaxy's own S/N and size.
    """
    e1, e2 = response.calibrate(np.array([rows["g1"], rows["g2"]]), estimate)
    healpix = compute_spatial_index(rows["RA"], rows["Dec"])
    out = dict(
        rows,
        e1=e1,
        e2=e2,
        w_des=table.evaluate(rows["SNR"], rows["SIZE_RATIO"]),
        N_EPOCH=np.asarray(rows["N_EPOCH"], dtype=np.int16),
        TILE_KEY=tile_key(rows["TILE_ID"]).astype(np.int32),
    )
    out[OBJECT_ID] = object_id(rows["TILE_ID"], rows["NUMBER"])
    out[SPATIAL_INDEX_COLUMN] = healpix
    order = np.argsort(healpix, kind="stable")
    return pa.table({name: out[name] for name in COLUMNS}).take(order)


_state = {}


def _start(catalogue, selection, tiles, staging):
    _state.update(
        catalogue=io.Catalogue(catalogue),
        selection=selection,
        tiles=tiles,
        staging=Path(staging),
        columns=source_columns(selection),
    )


def _staged(pixel):
    return _state["staging"] / (pixel.replace("/", "-") + ".parquet")


def measure(pixel):
    """Pass 1 of one pixel: stage its selected rows and return its sums."""
    data = _state["catalogue"].chunks[pixel].to_structured(_state["columns"])
    result = select(data, _state["selection"], _state["tiles"])
    pq.write_table(pa.table(result.pop("rows")), _staged(pixel))
    return result


def write(job):
    """Pass 2 of one pixel: write its file of the catalogue, return its rows."""
    pixel, target, table, estimate = job
    staged = pq.read_table(_staged(pixel))
    rows = {name: staged[name].to_numpy() for name in staged.column_names}
    if not len(rows["RA"]):
        return 0
    order, number = (int(part.split("=")[1]) for part in pixel.split("/"))
    path = paths.pixel_catalog_file(target, HealpixPixel(order, number))
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        calibrate(rows, table, estimate),
        path,
        compression="zstd",
        compression_level=3,
        row_group_size=100_000,
    )
    return len(rows["RA"])


def write_hats_metadata(target, pixels, record):
    """Make the pixel files under ``target`` a HATS catalogue recording the
    snapshot ``record``. ``pixels`` are the chunk names of the files written."""
    healpix = [
        HealpixPixel(*(int(part.split("=")[1]) for part in pixel.split("/")))
        for pixel in pixels
    ]
    PartitionInfo.from_healpix(healpix).write_to_file(catalog_path=target)
    rows = write_parquet_metadata(target)
    order = max(pixel.order for pixel in healpix)
    TableProperties(
        catalog_name=Path(target).name,
        catalog_type="object",
        total_rows=rows,
        ra_column="RA",
        dec_column="Dec",
        healpix_column=SPATIAL_INDEX_COLUMN,
        healpix_order=SPATIAL_INDEX_ORDER,
        skymap_order=order,
        **{snapshot.PROPERTIES[name]: value for name, value in record.items()},
        **TableProperties.new_provenance_dict(target, builder="sp_validation.sample"),
    ).to_properties_file(target)
    index = io.read_catalogue(target, columns=[SPATIAL_INDEX_COLUMN])
    cells = index[SPATIAL_INDEX_COLUMN] >> (2 * (SPATIAL_INDEX_ORDER - order))
    write_skymap(np.bincount(cells, minlength=hp.order2npix(order)), target)
    return rows


def survey(target, nside, footprint):
    """Write the footprint of the catalogue ``target`` and return its survey
    statistics: the pixels of ``nside`` holding a galaxy, and the area, n_eff
    and σ_e (per component) over them."""
    data = io.read_catalogue(target, columns=["RA", "Dec", "e1", "e2", "w_des"])
    occupied = np.unique(hp.ang2pix(nside, data["RA"], data["Dec"], lonlat=True))
    area = float(len(occupied) * hp.nside2pixarea(nside, degrees=True))
    mask = np.zeros(hp.nside2npix(nside), dtype=np.uint8)
    mask[occupied] = 1
    footprint.parent.mkdir(parents=True, exist_ok=True)
    hp.write_map(
        footprint,
        mask,
        nest=False,
        dtype=np.uint8,
        extra_header=[("COORDSYS", "C"), ("MASKTYPE", "OCCUPIED")],
    )
    stats = effective_survey_stats(data["e1"], data["e2"], data["w_des"], area)
    stats = {name: float(value) for name, value in stats.items()}
    return dict(rows=len(data), area_deg2=area, nside=nside, samples={"all": stats})


def accounting(flow, stages, tiles):
    """Return the tile accounting of a cut ``flow`` (stage, tile): the rows of
    every tile after each of ``stages``, and for each tile left without a
    galaxy the first cut that empties it."""
    emptied = {}
    for column in flow.T[flow[-1] == 0].T.T:
        stage = stages[int(np.argmax(column == 0))]
        emptied[stage] = emptied.get(stage, 0) + 1
    return dict(
        tiles=len(tiles),
        with_selected=int(np.count_nonzero(flow[-1])),
        empty_by_first_emptying_cut=emptied,
        totals={stage: int(total) for stage, total in zip(stages, flow.sum(axis=1))},
        stages=stages,
        rows={tile: column.tolist() for tile, column in zip(tiles, flow.T)},
    )


def _plain(x):
    return x.tolist() if isinstance(x, np.ndarray) else x.item()


def _code_commit():
    try:
        return subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _selection_summary(selection):
    """Selection cuts without plot labels (which carry raw LaTeX backslashes
    that HATS Java-properties readers unescape)."""
    return {
        "dat": [
            {k: v for k, v in cut.items() if k != "label"}
            for cut in masks.catalogue_cuts(selection)
        ],
        "metacal": selection["metacal"],
    }


def write_calibration(target, record):
    """Write ``record`` into the ``calibration`` property of the HATS
    catalogue ``target`` (``hats.properties`` and ``properties``)."""
    blob = json.dumps(record, separators=(",", ":"), default=_plain)
    if "\\" in blob:
        raise ValueError(
            "calibration JSON contains a backslash, which HATS properties unescape"
        )
    directory = io.hats_catalogue_dir(target) or Path(target)
    props = TableProperties.read_from_dir(directory)
    data = props.model_dump(by_alias=True, exclude_none=True)
    data[io.CALIBRATION_PROPERTY] = blob
    TableProperties(**data).to_properties_file(directory)


def run(recipe, output=None, *, workers=1):
    """Build the sample of the recipe file ``recipe``.

    Products go under the recipe's ``output`` directory, or under ``output``.
    The catalogue is never overwritten: a directory already holding one is
    refused.

    @sc [decision:dr6_catalogue.snapshot_record] sample-is-the-whole-snapshot
    The catalogue read is the snapshot's: it declares the manifest's SHA-256
    as its source, and holds exactly the manifest's object count of every
    tile. The sample then records that snapshot.
    """
    config = load_yaml(recipe)
    output = Path(output or config["output"])
    catalogs = output / "catalogs"
    target = catalogs / "calibrated"
    if (target / "hats.properties").exists() or (target / "dataset").exists():
        raise FileExistsError(f"{target} exists; a sample is built in a new place")
    selection_file = ROOT / config["selection"]
    selection = yaml.safe_load(selection_file.read_text())
    metacal = selection["metacal"]

    snap = snapshot.read(config["snapshot"])
    tiles = sorted(snap["objects"])
    source = io.hats_catalogue_dir(config["catalogue"])
    declared = io._properties(Path(source) / "hats.properties")
    if declared.get("source_manifest_sha256") != snap["manifest_sha256"]:
        raise ValueError(
            f"{source} was not built from the manifest of {config['snapshot']}"
        )

    staging = catalogs / "calibrated.staging"
    shutil.rmtree(staging, ignore_errors=True)  # left by an interrupted build
    staging.mkdir(parents=True)
    with io.Catalogue(source) as catalogue:
        pixels = list(catalogue.chunks)
    start = (source, selection, tiles, staging)
    flow = 0
    with ProcessPoolExecutor(workers, initializer=_start, initargs=start) as pool:

        def parts():
            nonlocal flow
            for done, result in enumerate(pool.map(measure, pixels), 1):
                flow = flow + result["flow"]
                if done % 100 == 0:
                    print(f"measured {done}/{len(pixels)} pixels", flush=True)
                yield result["sums"]

        sums = response.Sums.gather(parts(), tile_key(tiles))
        expected = np.array([snap["objects"][tile] for tile in tiles])
        if not np.array_equal(flow[0], expected):
            differ = [tile for tile, a, b in zip(tiles, flow[0], expected) if a != b]
            raise ValueError(
                f"{len(differ)} tiles hold other rows than the manifest: {differ[:5]}"
            )
        min_count = metacal.get("des_min_count", 3)
        table = response.fit_table(sums, min_count)
        estimate = response.estimate(sums, table)

        jobs = [(pixel, target, table, estimate) for pixel in pixels]
        written = list(pool.map(write, jobs))
    shutil.rmtree(staging)
    selected = estimate["counts"]["ns"]
    if sum(written) != selected:
        raise ValueError(f"wrote {sum(written)} rows, selected {selected}")
    kept = [pixel for pixel, rows in zip(pixels, written) if rows]
    snap_record = snapshot.record(snap)
    write_hats_metadata(target, kept, snap_record)

    _, _, covariance = response.jackknife(sums, response.refit(min_count))
    nside = config["footprint_nside"]
    footprint = output / "masks" / f"footprint-nside{nside}-ring.fits"
    survey_stats = survey(target, nside, footprint)
    result = dict(
        response.record(estimate, "des", covariance),
        raw_rows=int(flow[0].sum()),
        preselection=int(flow[-2].sum()),
        selected_rows=selected,
        weight_table=response.table_to_dict(table),
        selection=_selection_summary(selection),
        survey=survey_stats,
        snapshot=snap_record,
        code_commit=_code_commit(),
        built_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    write_calibration(target, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("recipe", help="recipe file (config/calibration/sample/)")
    parser.add_argument(
        "--output", help="directory to write under (default: the recipe's)"
    )
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    result = run(args.recipe, args.output, workers=args.workers)
    print(json.dumps({k: result[k] for k in ("selected_rows", "raw_rows")}))
