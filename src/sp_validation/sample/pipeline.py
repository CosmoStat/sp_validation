"""Build a calibrated shear sample from a recipe through LSDB.

A recipe (``config/calibration/sample/``) names the snapshot, its shape
catalogue, the selection config and the output directory; its optional
``without_cuts`` lists selection columns whose cut is not applied. A Lightcone
recipe lays the settings of the universe's options (``--options``,
``--select``) over it. ``run`` makes two
LSDB passes over the shape catalogue's HEALPix pixels:

1. Select each pixel's galaxies and accumulate per-(tile, cell) sums
   (:func:`sp_validation.response.accumulate`), cut flow, per-cell second
   moments and occupied footprint pixels. Fit the DES weight table, response
   ``R``, additive bias ``c_e``, delete-one-tile jackknife covariance and
   exact survey statistics.
2. Calibrate each pixel's selected galaxies (``R⁻¹ (g − c_e)`` and ``w_<scheme>``)
   and write ``catalogs/calibrated/`` via :func:`sp_validation.hats.write_hats`,
   carrying the snapshot (:mod:`.snapshot`) and ``calibration`` record in
   ``hats.properties``, alongside ``masks/footprint-nside<N>-ring.fits``.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import healpy as hp
import lsdb
import numpy as np
import pandas as pd
import pyarrow as pa
import yaml
from cs_util.cat import mask_area_deg2
from hats.pixel_math.spatial_index import SPATIAL_INDEX_COLUMN, compute_spatial_index

from .. import (
    astra_options,
    bundle,
    ccds,
    fetch,
    io,
    masks,
    response,
    seen_only_in_r,
)
from ..assembly.object_id import OBJECT_ID, SLOT, object_ids
from ..data_roots import load_yaml
from ..galaxy import classification_galaxy_overlap_ra_dec
from ..hats import ROOT, code_commit, dask_client, write_hats
from . import snapshot

SUBARU_PSF = [f"NGMIX_T_PSF_ORIG_{band}" for band in response.SUBARU]
SUBARU_FITTED = [f"NGMIX_HSC_{band}_NOSHEAR" for band in response.SUBARU]


def has_effective_psf(available):
    """Whether ``available`` holds per-exposure r or Subaru PSF areas."""
    return bool(response.epoch_psf_columns(available)) or bool(
        {"T_PSF_EFF", *SUBARU_PSF} & set(available)
    )


def has_bands(available):
    """Whether ``available`` says which Subaru bands each shape is fitted in."""
    return bool({"HSC_BANDS", *SUBARU_FITTED} & set(available))


def columns(scheme, available=()):
    """The calibrated catalogue's columns; its weights are ``w_<scheme>``.
    ``NGMIX_SLOT``, ``T_PSF_EFF``, and ``HSC_BANDS`` are among them when their
    source columns are among ``available``."""
    has_eff = has_effective_psf(available)
    return (
        "RA",
        "Dec",
        "e1",
        "e2",
        f"w_{scheme}",
        "e1_PSF",
        "e2_PSF",
        "T_PSF",
        *(("T_PSF_EFF",) if has_eff else ()),
        *(("HSC_BANDS",) if has_bands(available) else ()),
        "SIZE_RATIO",
        "SNR",
        "N_EPOCH",
        "TILE_KEY",
        "TILE_ID",
        "NUMBER",
        OBJECT_ID,
        *((SLOT,) if per_image_detection(available) else ()),
        SPATIAL_INDEX_COLUMN,
    )


_METACAL_QUANTITIES = ("FLAGS", "G1", "G2", "T", "T_PSF_RECONV")
_SNR_QUANTITIES = {"FLUX/FLUX_ERR": ("FLUX", "FLUX_ERR"), "NGMIX_SNR": ("SNR",)}
_SOURCE = {
    "RA": "XWIN_WORLD",
    "Dec": "YWIN_WORLD",
    "mag": "MAG_AUTO",
    "e1_PSF": "NGMIX_G1_PSF_ORIG_NOSHEAR",
    "e2_PSF": "NGMIX_G2_PSF_ORIG_NOSHEAR",
    "T_PSF": "NGMIX_T_PSF_ORIG_NOSHEAR",
}
PRIMARY = "PRIMARY"
_METACAL_STAGE = "metacal (S/N, size, flags)"
_INT_DTYPES = {
    "N_EPOCH": "int16",
    "TILE_KEY": "int32",
    "NUMBER": "int32",
    OBJECT_ID: "int64",
    SLOT: "int16",
    "HSC_BANDS": "int8",
}


def _sources(available):
    """The columns behind the derived ones. A catalogue detected on each metacal
    image places every row at ``RA``, ``DEC``; ``XWIN_WORLD``, ``YWIN_WORLD``
    are the tile object's."""
    return {**_SOURCE, "RA": "RA", "Dec": "DEC"} if "DEC" in available else _SOURCE


def tile_key(tile_id):
    """Return tile IDs (strings ``"194.248"`` or floats) as integers, 194248."""
    return np.rint(np.asarray(tile_id, dtype=np.float64) * 1000).astype(np.int64)


def per_image_detection(available):
    """Whether a catalogue with the columns ``available`` was detected on each
    metacal image separately."""
    return SLOT in available


def source_columns(selection, available=(), *, metacal_only_noshear=False):
    """Return the catalogue columns the build of ``selection`` reads.

    A catalogue detected on each metacal image must not be cut on a fit on all
    five: that removes the detection response, and biases m by -0.006.

    ``available`` names the catalogue's columns; ``PRIMARY`` and ``OBJECT_ID``
    are read when they are among them. A cut on a CCD list
    (``selection["ccds"]``) reads each object's epochs, and a cut on
    ``SEEN_ONLY_IN_R`` its photometry. A cut on a mask that ``available`` lacks and
    ``selection["maps"]`` holds reads the sky map.
    """
    cuts = [cut["col_name"] for cut in masks.catalogue_cuts(selection)]
    matched = {"NGMIX_MCAL_TYPES_FAIL", "NGMIX_MCAL_FLAGS"} & set(cuts)
    if matched and per_image_detection(available):
        raise ValueError(
            f"This catalogue was detected on each metacal image (NGMIX_SLOT), and "
            f"the selection cuts on {sorted(matched)}, a fit on all five images. "
            "Select with config/calibration/mask_per_image_detection.yaml, or "
            "mask_per_image_detection_im_sim.yaml for simulations."
        )
    lists = selection.get("ccds") or {}
    circle_lists = selection.get("circles") or {}
    sky_maps = selection.get("maps") or {}
    names = [
        name
        for name in cuts
        if name not in ("overlap", seen_only_in_r.COLUMN)
        and name not in _SOURCE
        and name not in lists
        and name not in circle_lists
        and not (available and name not in available and name in sky_maps)
    ]
    if seen_only_in_r.COLUMN in cuts:
        names += seen_only_in_r.columns(available)
    if any(name in lists for name in cuts):
        names += ccds.EPOCH_COLUMNS
    if "overlap" in cuts and PRIMARY in available:
        names.append(PRIMARY)
    names += response.epoch_psf_columns(available)
    fitted = {
        f"NGMIX_HSC_{band}_{response.SUFFIX[b]}"
        for band in response.SUBARU
        for b in (("ns",) if metacal_only_noshear else response.BRANCHES)
    }
    names += {OBJECT_ID, SLOT, *SUBARU_PSF, *fitted} & set(available)
    snr = _SNR_QUANTITIES[response.Cuts.from_config(selection["metacal"]).snr]
    if snr == ("SNR",) and "NGMIX_SNR_R_NOSHEAR" in available:
        snr += ("SNR_R",)
    metacal = [
        f"NGMIX_{q}_{response.SUFFIX[b]}"
        for b in (("ns",) if metacal_only_noshear else response.BRANCHES)
        for q in _METACAL_QUANTITIES + snr
    ]
    names += ["TILE_ID", "NUMBER", "N_EPOCH", *_sources(available).values(), *metacal]
    return sorted(set(names))


def with_derived(data, tiles):
    """Return ``data``'s columns with ``RA``, ``Dec``, ``mag``, ``e*_PSF``, ``T_PSF``, and ``overlap``.

    @sc [decision:catalogue.overlap_cut] overlap-neighbours-are-snapshot-tiles
    A tile's neighbours are looked up among ``tiles``, every tile of the
    snapshot, never among the tiles of the rows in hand.
    """
    names = data.dtype.names if hasattr(data, "dtype") else tuple(data.keys())
    columns = {name: data[name] for name in names}
    source = _sources(names)
    columns.update({name: data[column] for name, column in source.items()})
    if has_effective_psf(names):
        columns["T_PSF_EFF"] = response.effective_psf_area(data)
    if has_bands(names):
        columns["HSC_BANDS"] = response.hsc_bands(data)
    if PRIMARY in names:
        # Use ShapePipe's rule-fixed per-tile sky-cell flag directly when present.
        columns["overlap"] = np.asarray(data[PRIMARY], dtype=bool)
    else:
        columns["overlap"] = classification_galaxy_overlap_ra_dec(
            data, source["RA"], source["Dec"], tiles=tiles
        )
    return columns


def preselect(data, selection, tiles):
    """Return derived columns and cumulative boolean masks after each selection cut."""
    columns = with_derived(data, tiles)
    n_rows = len(data) if hasattr(data, "dtype") else len(next(iter(columns.values())))
    kept = [np.ones(n_rows, dtype=bool)]
    for cut in masks.get_masks_from_config(selection, columns)[0]:
        kept.append(kept[-1] & np.asarray(cut._mask, dtype=bool))
    return columns, kept


def _selected_rows(columns, ns, keep, *, ns_keep=None):
    names = ["RA", "Dec", "e1_PSF", "e2_PSF", "T_PSF", "N_EPOCH", "TILE_ID", "NUMBER"]
    names += [c for c in ("T_PSF_EFF", "HSC_BANDS", OBJECT_ID, SLOT) if c in columns]
    rows = {name: columns[name][keep] for name in names}
    nk = keep if ns_keep is None else ns_keep
    rows.update(
        g1=ns["g1"][nk],
        g2=ns["g2"][nk],
        SNR=ns["snr"][nk],
        SIZE_RATIO=ns["size"][nk],
    )
    return rows


def select(data, selection, tiles):
    """Select galaxies of ``data`` and reduce them to cut flow, sums and selected rows.

    @sc [decision:catalogue.sample_wide_calibration] sample-sums-add-over-chunks
    ``sums`` of disjoint sets of rows add to those of their union
    (``Sums.gather``), so the sample's one table, response and additive bias
    do not depend on how the catalogue is cut into pixels.
    """
    keys = tile_key(tiles)
    key = tile_key(data["TILE_ID"])
    tile = np.searchsorted(keys, key)
    if np.any(keys[np.minimum(tile, len(keys) - 1)] != key):
        raise ValueError("the catalogue holds a tile the snapshot does not list")

    columns, kept = preselect(data, selection, tiles)
    flow = [np.bincount(tile[keep], minlength=len(keys)) for keep in kept]
    keep = kept[-1]

    weighting = response.Weighting.from_config(selection["metacal"])
    sums = weighting.accumulate(data, preselection=keep, groups=key)
    pick = np.flatnonzero(keep)
    ns = weighting.branch(data, "ns", selection=pick)
    sel_ns = response.select(ns, weighting.cuts)
    keep_idx = pick[sel_ns]
    flow.append(np.bincount(tile[keep_idx], minlength=len(keys)))
    return dict(
        flow=np.array(flow),
        sums=sums,
        rows=_selected_rows(columns, ns, keep_idx, ns_keep=sel_ns),
    )


def accumulate_catalogue(path, selection, *, subsamples=None, extra_keep=None):
    """Accumulate per-tile :class:`~sp_validation.response.Sums` directly from
    a raw ShapePipe catalogue (such as an image-simulation ``final_cat_*.hdf5``
    or a HATS collection) under ``selection``.

    When ``extra_keep`` is provided, it is called on each chunk as
    ``extra_keep(derived, keep)`` and must return a boolean mask intersected
    with ``keep`` before accumulating both global and subsample sums.

    When ``subsamples`` is provided, it is called on each chunk as
    ``subsamples(derived, keep)`` and must return a mapping ``{key: mask}`` of
    boolean row masks over the chunk (all keys fixed across chunks); this
    function then returns ``(global_sums, {key: sums})`` sharing the same tile
    labels in a single pass.
    """
    weighting = response.Weighting.from_config(selection["metacal"])
    with io.Catalogue(path) as catalogue:
        columns = source_columns(selection, catalogue.whole.dtype.names)
        if weighting.sigma_e is not None:
            columns = sorted(
                set(columns)
                | {
                    f"NGMIX_G{i}_ERR_{response.SUFFIX[b]}"
                    for b in response.BRANCHES
                    for i in (1, 2)
                }
            )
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
        sub_parts = None
        for chunk in catalogue.chunks.values():
            data = chunk.to_structured(columns)
            derived, kept = preselect(data, selection, tiles)
            keep = kept[-1]
            if extra_keep is not None:
                keep = keep & np.asarray(extra_keep(derived, keep), dtype=bool)
            groups = tile_key(data["TILE_ID"])
            parts.append(weighting.accumulate(data, preselection=keep, groups=groups))
            if subsamples is not None:
                masks_chunk = subsamples(derived, keep)
                if sub_parts is None:
                    sub_parts = {key: [] for key in masks_chunk}
                for key, sub_mask in masks_chunk.items():
                    sub_parts[key].append(
                        weighting.accumulate(data, preselection=sub_mask, groups=groups)
                    )
    tile_keys = tile_key(tiles)
    global_sums = response.Sums.gather(parts, tile_keys)
    if subsamples is None:
        return global_sums
    return global_sums, {
        key: response.Sums.gather(sp, tile_keys)
        for key, sp in (sub_parts or {}).items()
    }


def calibrate(rows, table, estimate):
    """Return the catalogue columns of selected ``rows``.

    @sc [decision:catalogue.additive_bias,decision:catalogue.leakage_correction] calibrated-e-is-inverse-R-of-centred-g
    ``(e1, e2) = R⁻¹ (g − c_e)`` with the sample's one ``R`` and ``c_e``, and
    ``w_<scheme>`` is the sample's table at the galaxy's own S/N and size.
    """
    e1, e2 = response.calibrate(np.array([rows["g1"], rows["g2"]]), estimate)
    healpix = compute_spatial_index(rows["RA"], rows["Dec"])
    out = dict(
        rows,
        e1=e1,
        e2=e2,
        N_EPOCH=np.asarray(rows["N_EPOCH"], dtype=np.int16),
        TILE_KEY=tile_key(rows["TILE_ID"]).astype(np.int32),
        **{
            f"w_{table.scheme}": table.evaluate(rows["SNR"], rows["SIZE_RATIO"]),
            OBJECT_ID: object_ids(rows),
            SPATIAL_INDEX_COLUMN: healpix,
        },
    )
    order = np.argsort(healpix, kind="stable")
    if SLOT in rows:
        out[SLOT] = np.asarray(rows[SLOT], dtype=np.int16)
    names = columns(table.scheme, rows)
    return pa.table({name: out[name] for name in names}).take(order)


def _frame_to_columns(frame):
    """The numpy columns of ``frame``; a null is NaN, -1 or False by its type."""

    def null(dtype):
        if pd.api.types.is_float_dtype(dtype):
            return np.nan
        return -1 if pd.api.types.is_integer_dtype(dtype) else False

    return {
        c: frame[c].to_numpy(na_value=null(frame[c].dtype))
        if frame[c].isna().any()
        else frame[c].to_numpy()
        for c in frame.columns
    }


def _empty_frame(scheme, available):
    cols = {
        c: pd.Series([], dtype=f"{_INT_DTYPES.get(c, 'double')}[pyarrow]")
        for c in columns(scheme, available)[:-1]
    }
    return pd.DataFrame(
        cols, index=pd.Index([], dtype="int64[pyarrow]", name=SPATIAL_INDEX_COLUMN)
    )


def _measure_partition(frame, selection, tiles, edges, nside):
    if not len(frame):
        return pd.DataFrame({"res": pd.Series([], dtype=object)})
    result = select(_frame_to_columns(frame), selection, tiles)
    rows = result.pop("rows")
    n_size = len(edges[1]) - 1
    ncells = (len(edges[0]) - 1) * n_size
    cell = response.cell_index(rows["SNR"], edges[0]) * n_size + response.cell_index(
        rows["SIZE_RATIO"], edges[1]
    )
    g1, g2 = rows["g1"], rows["g2"]
    result["moments"] = np.vstack(
        [
            np.bincount(cell, minlength=ncells).astype(np.float64),
            *(
                np.bincount(cell, v, minlength=ncells)
                for v in (g1, g2, g1 * g1, g1 * g2, g2 * g2)
            ),
        ]
    )
    result["occupied"] = np.unique(
        hp.ang2pix(nside, rows["RA"], rows["Dec"], lonlat=True)
    )
    return pd.DataFrame({"res": [result]})


def _calibrate_partition(frame, selection, tiles, table, estimate):
    empty = _empty_frame(table.scheme, frame)
    if not len(frame):
        return empty
    data = _frame_to_columns(frame)
    columns, kept = preselect(data, selection, tiles)
    pick = np.flatnonzero(kept[-1])
    if not len(pick):
        return empty
    weighting = response.Weighting.from_config(selection["metacal"])
    ns = weighting.branch(data, "ns", selection=pick)
    sel_ns = response.select(ns, weighting.cuts)
    if not np.any(sel_ns):
        return empty
    return (
        calibrate(
            _selected_rows(columns, ns, pick[sel_ns], ns_keep=sel_ns), table, estimate
        )
        .to_pandas(types_mapper=pd.ArrowDtype)
        .set_index(SPATIAL_INDEX_COLUMN)
    )


def _survey_from_moments(moments, occupied, table, estimate, nside, footprint):
    """Write the occupied-pixel footprint and return exact survey statistics."""
    mask = np.zeros(hp.nside2npix(nside), dtype=np.uint8)
    mask[occupied] = 1
    area = mask_area_deg2(mask)
    footprint.parent.mkdir(parents=True, exist_ok=True)
    hp.write_map(
        footprint,
        mask,
        nest=False,
        dtype=np.uint8,
        extra_header=[("COORDSYS", "C"), ("MASKTYPE", "OCCUPIED")],
    )
    w = table.w.ravel()
    n, s_g1, s_g2, s_g11, s_g12, s_g22 = moments
    sum_w, sum_w2 = float(np.sum(w * n)), float(np.sum(w**2 * n))
    c1, c2 = estimate["c_e"]
    rinv = np.linalg.inv(estimate["R"])
    m = rinv.T @ rinv
    d11 = s_g11 - 2 * c1 * s_g1 + c1**2 * n
    d12 = s_g12 - c1 * s_g2 - c2 * s_g1 + c1 * c2 * n
    d22 = s_g22 - 2 * c2 * s_g2 + c2**2 * n
    sum_w2_e2 = float(
        np.sum(w**2 * (m[0, 0] * d11 + 2 * m[0, 1] * d12 + m[1, 1] * d22))
    )
    stats = dict(
        n_eff=float(sum_w**2 / (area * 3600.0 * sum_w2)) if sum_w2 > 0 else 0.0,
        sigma_e=float(np.sqrt(sum_w2_e2 / (2 * sum_w2))) if sum_w2 > 0 else 0.0,
        sum_w=sum_w,
        sum_w2=sum_w2,
    )
    return dict(
        rows=int(round(n.sum())), area_deg2=area, nside=nside, samples={"all": stats}
    )


def accounting(flow, stages, tiles):
    """Return per-tile cut-flow accounting and first emptying cut counts."""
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


def _selection_summary(selection):
    """Selection cuts without plot labels (whose LaTeX backslashes HATS properties unescape)."""
    return {
        "dat": [
            {k: v for k, v in cut.items() if k != "label"}
            for cut in masks.catalogue_cuts(selection)
        ],
        "metacal": selection["metacal"],
    }


def calibration_property(record):
    """Encode ``record`` as a single-line JSON string safe for ``hats.properties``."""
    blob = json.dumps(record, separators=(",", ":"), default=_plain)
    if "\\" in blob:
        raise ValueError(
            "calibration JSON contains a backslash, which HATS properties unescape"
        )
    return blob


def run(recipe, output=None, *, workers=1, inputs=None, settings=None):
    """Build the calibrated sample of ``recipe`` under ``output`` (refusing overwrite).

    ``settings`` (the settings of the selected ASTRA options) are laid over
    the recipe, and ``inputs`` replaces recipe entries naming what is read
    (``snapshot``, ``catalogue``) with local paths.

    @sc [decision:catalogue.snapshot_record] sample-is-the-whole-snapshot
    The catalogue read is the snapshot's: it declares the manifest's SHA-256
    as its source, and holds exactly the manifest's object count of every
    tile. The sample then records that snapshot.
    """
    config = {**load_yaml(recipe), **(settings or {}), **(inputs or {})}
    output = Path(output or config["output"])
    target = output / "catalogs" / "calibrated"
    if (target / "hats.properties").exists() or (target / "dataset").exists():
        raise FileExistsError(f"{target} exists; a sample is built in a new place")
    selection = yaml.safe_load((ROOT / config["selection"]).read_text())
    # @sc [decision:catalogue.psf_ccd_cut]
    # Universe v2_0_0 (option none) builds without the MASK_PSF_CCD cut.
    for column in config.get("without_cuts", []):
        selection = masks.without_cut(selection, column)
    metacal = selection["metacal"]
    # @sc [decision:catalogue.response_estimator]
    # The universe's option replaces the selection config's estimator.
    if "response_estimator" in config:
        metacal["response_estimator"] = config["response_estimator"]
    weighting = response.Weighting.from_config(metacal)
    nside = config["footprint_nside"]

    snap = snapshot.read(config["snapshot"])
    tiles = sorted(snap["objects"])
    source = io.hats_catalogue_dir(config["catalogue"])
    if (
        io._properties(Path(source) / "hats.properties").get("source_manifest_sha256")
        != snap["manifest_sha256"]
    ):
        raise ValueError(
            f"{source} was not built from the manifest of {config['snapshot']}"
        )

    with io.Catalogue(source) as catalogue:
        available = catalogue.whole.dtype.names
    with dask_client(workers):
        results = (
            open_shapes(
                config["catalogue"], source_columns(selection, available), available
            )
            .map_partitions(
                _measure_partition,
                selection=selection,
                tiles=tiles,
                edges=weighting.edges,
                nside=nside,
                meta=pd.DataFrame({"res": pd.Series([], dtype=object)}),
            )
            .compute(progress_bar=False)["res"]
        )
        flow = sum(r["flow"] for r in results)
        expected = np.array([snap["objects"][tile] for tile in tiles])
        if not np.array_equal(flow[0], expected):
            differ = [tile for tile, a, b in zip(tiles, flow[0], expected) if a != b]
            raise ValueError(
                f"{len(differ)} tiles hold other rows than the manifest: {differ[:5]}"
            )

        sums = response.Sums.gather((r["sums"] for r in results), tile_key(tiles))
        table = weighting.table(sums)
        estimate = response.estimate(sums, table, estimator=weighting.estimator)
        _, _, covariance = response.jackknife(
            sums, weighting.rule, estimator=weighting.estimator
        )

        moments = sum(r["moments"] for r in results)
        occupied = np.unique(np.concatenate([r["occupied"] for r in results]))
        footprint = output / "masks" / f"footprint-nside{nside}-ring.fits"
        snap_record = snapshot.record(snap)
        commit = code_commit()
        selected = estimate["counts"]["ns"]
        result = dict(
            response.record(estimate, weighting.scheme, covariance),
            raw_rows=int(flow[0].sum()),
            preselection=int(flow[-2].sum()),
            selected_rows=selected,
            weight_table=response.table_to_dict(table),
            selection=_selection_summary(selection),
            survey=_survey_from_moments(
                moments, occupied, table, estimate, nside, footprint
            ),
            snapshot=snap_record,
            code_commit=commit,
            built_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        properties = {
            "ra_column": "RA",
            "dec_column": "Dec",
            **{snapshot.PROPERTIES[name]: value for name, value in snap_record.items()},
            "code_commit": commit,
            io.CALIBRATION_PROPERTY: calibration_property(result),
        }
        calibrated = open_shapes(
            config["catalogue"],
            source_columns(selection, available, metacal_only_noshear=True),
            available,
        ).map_partitions(
            _calibrate_partition,
            selection=selection,
            tiles=tiles,
            table=table,
            estimate=estimate,
            meta=_empty_frame(weighting.scheme, available),
        )
        write_hats(
            calibrated,
            target,
            name="calibrated",
            builder="sp_validation.sample",
            properties=properties,
        )

    with io.Catalogue(target) as written:
        if len(written) != selected:
            raise ValueError(f"wrote {len(written)} rows, selected {selected}")
    return result


def open_shapes(path, columns, available):
    """Open the shape catalogue at ``path`` through LSDB with ``columns``: those
    of ``available`` from the shapes, the others from the collection's
    PhotoPipe extension, null where it has no row."""
    joined = sorted(set(columns) - set(available))
    if not joined:
        return lsdb.open_catalog(io.hats_catalogue_dir(path), columns=columns)
    own = sorted({OBJECT_ID, *(name for name in columns if name in available)})
    return lsdb.open_catalog(path, columns=own).load_extension(
        "photopipe", columns=joined
    )


def input_arguments(parser):
    """Add ``--snapshot`` and ``--catalogue``: what a sample recipe reads,
    given as a fetch manifest or a data-root path instead of the recipe's."""
    parser.add_argument("--snapshot", help="the ShapePipe snapshot")
    parser.add_argument("--catalogue", help="its shape catalogue (the collection)")


def given_inputs(args):
    """The recipe entries ``args`` replaces, as local paths."""
    return {
        name: fetch.product(getattr(args, name))
        for name in ("snapshot", "catalogue")
        if getattr(args, name)
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("recipe", help="recipe file (config/calibration/sample/)")
    parser.add_argument(
        "--output",
        help="directory to write under, or a .tar to pack it into "
        "(default: the recipe's directory)",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--options", help="the section's options.yaml")
    parser.add_argument(
        "--select",
        action="append",
        default=[],
        metavar="DECISION=OPTION",
        help="a decision's selected option (repeat)",
    )
    input_arguments(parser)
    args = parser.parse_args(argv)
    selected = dict(item.split("=", 1) for item in args.select)
    settings = astra_options.settings(args.options, selected) if args.options else {}
    with bundle.writing(args.output or load_yaml(args.recipe)["output"]) as output:
        result = run(
            args.recipe,
            output,
            workers=args.workers,
            inputs=given_inputs(args),
            settings=settings,
        )
    print(json.dumps({k: result[k] for k in ("selected_rows", "raw_rows")}))


if __name__ == "__main__":
    main()
