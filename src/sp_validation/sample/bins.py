"""The response of each tomographic bin of a calibrated sample.

The sample's response (:mod:`.pipeline`) is that of all its galaxies, carried
by the catalogue's ``e1``, ``e2`` on disk. Each tomographic bin has its own:
the same estimator on the bin's rows, with the sample's cuts (those its record
lists, which a universe may have built without some of the selection config's),
cells and weight table held fixed (``docs/source/response_calibration.md``). The bins are the
n(z) stage's (:mod:`sp_validation.nz`), which gives ``TOM_BIN_ID`` to the
galaxies the sample selects. The selection response also needs the galaxies a
sheared metacal branch selects and the no-shear branch does not, which have no
``TOM_BIN_ID``. So :func:`run` gives every preselected row its bin from its
photometry with the n(z) stage's saved model (:func:`tomographic_bins`), and
reduces the rows to sums per (tile, bin) and cell in one pass over the shapes'
HEALPix pixels. Where the catalogue holds photometry of each metacal image
(:func:`.nz.inputs.of_each_image`), a branch's rows are binned on that image's own,
so the response counts the galaxies that shear carries across a bin's edge;
otherwise a row's bin is the same on every branch.

Two checks make the bins' sums the release's, and the run stops unless both
hold:

- every galaxy of ``nz/tom_bin.parquet`` with an object ID is selected here
  with its ``TOM_BIN_ID``, and the galaxies selected here it does not name
  are as many as its rows without an ID (:func:`check_bins`);
- the sums of all bins (bin 0 included) reproduce the whole sample's
  ``R``, ``c_e`` and branch counts recorded in ``catalogs/calibrated``'s
  header (:func:`check_whole_sample`).

Each bin's response, additive bias and delete-one-tile jackknife covariance
(``response.record``) go into ``catalogs/calibrated``'s ``calibration`` header
property under ``bins``, ``{"column": "TOM_BIN_ID", "records": {"1": ...,
"2": ...}}``, and ``TOM_BIN_ID`` is attached to each row of the catalogue
through LSDB (:func:`sp_validation.hats.write_hats`). The catalogue's ``e1``,
``e2`` on disk stay calibrated with the whole sample's ``R`` and ``c_e``, and
``cosmo_val`` applies each bin's ``R`` and ``c`` at measurement.

Where the selection's ``metacal`` block names ``seeing_edges``, each bin's record
also holds the bin's response in each step of seeing, ``seeing: {edges, R}``,
which then calibrates the bin's galaxies (:func:`sp_validation.response.sample_response`).

Where the n(z) stage left a table of sources for a later n(z) calibration
(``nz/sources.npz``), the same pass measures the response of groups of alike
colors and magnitudes, and gives each source the weight its redshift has in the
bin's shear (:func:`weight_sources`).
"""

import argparse
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import lsdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from .. import bundle, io, masks, response
from ..assembly.object_id import OBJECT_ID, SLOT, object_ids, row_ids
from ..data_roots import load_yaml
from ..hats import dask_client, write_hats
from ..nz import calibration as nz
from ..nz.inputs import of_each_image, photometry_columns, row_photometry
from . import pipeline, snapshot

COLUMN = "TOM_BIN_ID"
T_PSF = "NGMIX_T_PSF_ORIG_NOSHEAR"
NZ = dict(
    bins="nz/tom_bin.parquet",
    model="provenance/nz_som_model.npz",
    arrays="provenance/nz_calibration_arrays.npz",
    recipe="provenance/nz_recipe.yaml",
)
SOURCES = "nz/sources.npz"
#: Cells a side of the map of colors and magnitude whose responses weight the
#: sources of an n(z), and the sources it is trained on.
COLOR_CELLS, COLOR_TRAINING = 10, 200_000


def on_each_branch(label, data):
    """Return ``label(branch)``, one integer per row of ``data`` from its
    photometry, on every metacal branch: ``(5, n)`` in :data:`.response.BRANCHES`
    order. It is computed once where the photometry is the same on all."""
    if of_each_image(data.dtype.names if hasattr(data, "dtype") else data):
        return np.array([label(branch) for branch in response.BRANCHES])
    return np.array([label("ns")] * len(response.BRANCHES))


def tomographic_bins(data, model, gold, offset, branch="ns"):
    """Return the ``TOM_BIN_ID`` of every row of ``data`` from its photometry on
    the metacal image ``branch``.

    The n(z) stage's assignment (:func:`.nz.calibration.source_groups`, the
    map's groups, :func:`.nz.calibration.tom_bin_ids`) with its saved
    ``model``, ``gold`` mask and z2 ``offset``. A row without an object ID
    has no photometry, as in :func:`.nz.inputs.sources`, and is in no bin.
    Every row counts as weighted, so a row's bin depends on the branch through
    its photometry alone.
    """
    mag, photoz = row_photometry(data, branch)
    missing = np.asarray(data["NUMBER"]) < 0
    mag[missing], photoz[missing] = np.nan, np.nan
    prelim, cell, _ = nz.source_groups(
        mag, photoz, np.ones(len(photoz)), model, offset=offset
    )
    group = np.where(cell >= 0, model["group_map"][np.maximum(cell, 0)], -1)
    return nz.tom_bin_ids(prelim, group, gold)


def color_map(mag, offset):
    """Train a small map of the colors and magnitude ``mag`` of the sources."""
    mag, _ = nz.z_magnitudes(mag, offset)
    rows = np.flatnonzero(nz.detected(mag).all(1))
    if len(rows) > COLOR_TRAINING:
        rows = np.random.default_rng(1).choice(rows, COLOR_TRAINING, replace=False)
    return nz.train(mag[rows], side=COLOR_CELLS)


def color_cells(mag, colors, offset):
    """Return each row's cell of the map ``colors``, from 1; 0 without
    complete photometry."""
    mag, _ = nz.z_magnitudes(mag, offset)
    cell = np.zeros(len(mag), np.int64)
    rows = nz.detected(mag).all(1)
    if rows.any():
        cell[rows] = nz.assign(mag[rows], colors)[1] + 1
    return cell


def split(sums, width):
    """Return the sums of bins 0 to ``width - 1``, each grouped by tile, from
    ``sums`` grouped by ``tile key * width + bin``."""
    return [
        replace(
            sums,
            arrays={k: v[..., b::width, :] for k, v in sums.arrays.items()},
            labels=sums.labels[b::width] // width,
        )
        for b in range(width)
    ]


_state = {}


def _start(catalogue, selection, tiles, table, model, gold, offset, colors):
    catalogue = io.Catalogue(catalogue)
    weighting = response.Weighting.from_config(selection["metacal"])
    available = catalogue.whole.dtype.names
    _state.update(
        # The sample's own table and cells.
        weighting=replace(weighting, fixed=table, edges=table[:2]),
        catalogue=catalogue,
        selection=selection,
        tiles=tiles,
        model=model,
        gold=gold,
        offset=offset,
        colors=colors,
        columns=sorted(
            {
                *pipeline.source_columns(selection, available),
                *(
                    c
                    for b in response.BRANCHES
                    for c in photometry_columns(available, b)
                ),
            }
        ),
        seeing_edges=selection["metacal"].get("seeing_edges"),
        ratio_edges=(
            selection["metacal"].get("psf_ratio_edges")
            if pipeline.has_effective_psf(available)
            else None
        ),
        split_bands=pipeline.has_bands(available),
    )


def measure(pixel):
    """One pixel: its sums per (tile, bin), per color cell (``None`` without a
    map of colors) and per (step of seeing, bin) (``None`` without steps), and the
    IDs (:func:`.row_ids`, -1 for none) and bins of the galaxies the sample selects."""
    data = _state["catalogue"].chunks[pixel].to_structured(_state["columns"])
    keep = pipeline.preselect(data, _state["selection"], _state["tiles"])[1][-1]
    weighting = _state["weighting"]
    saved = _state["model"], _state["gold"], _state["offset"]
    tom = on_each_branch(lambda b: tomographic_bins(data, *saved, b), data)
    width = len(_state["gold"]) + 1
    sums = weighting.accumulate(
        data,
        preselection=keep,
        groups=pipeline.tile_key(data["TILE_ID"]) * width + tom,
    )
    by_color = None
    if _state["colors"] is not None:
        colors = _state["colors"], _state["offset"]
        cell = on_each_branch(
            lambda b: color_cells(row_photometry(data, b)[0], *colors), data
        )
        by_color = weighting.accumulate(data, preselection=keep, groups=cell)
    by_seeing = None
    if _state["seeing_edges"] is not None:

        def _step_for(branch):
            t_eff = (
                response.effective_psf_area(data, branch=branch)
                if _state["ratio_edges"] is not None
                else None
            )
            bands = (
                response.hsc_bands(data, branch=branch)
                if (_state["ratio_edges"] is not None and _state["split_bands"])
                else None
            )
            return response.seeing_step(
                data[T_PSF], _state["seeing_edges"], t_eff, _state["ratio_edges"], bands
            )

        names = data.dtype.names if hasattr(data, "dtype") else tuple(data.keys())
        on_branches = _state["ratio_edges"] is not None and any(
            f"NGMIX_HSC_{band}_{response.SUFFIX[b]}" in names
            for band in response.SUBARU
            for b in response.BRANCHES[1:]
        )
        step = (
            np.array([_step_for(b) for b in response.BRANCHES])
            if on_branches
            else _step_for("ns")
        )
        by_seeing = weighting.accumulate(
            data, preselection=keep, groups=step * width + tom
        )
    selected = keep & response.select(weighting.branch(data, "ns"), weighting.cuts)
    ids = row_ids(object_ids(data).fill_null(-1), data)
    return sums, by_color, by_seeing, ids[selected], tom[0, selected]


def seeing_responses(
    sums, table, edges, estimator, *, ratio_edges=None, split_bands=False
):
    """One bin's response in each step of seeing (and ``T_PSF_EFF / T_PSF``
    when ``ratio_edges`` is given), from its ``sums`` grouped by step:
    ``{edges, [ratio_edges, split_bands,] R}``, for a response record. An unreached
    step takes its PSF-ratio stratum mean across seeing steps when populated,
    then the mean of the galaxies fitted in its bands (``split_bands``), then the
    bin's mean response."""

    def measured(steps):
        arrays = {k: v[..., steps, :] for k, v in sums.arrays.items()}
        return response.estimate(
            replace(sums, arrays=arrays), table, estimator=estimator
        )["R"].tolist()

    def valid_response(steps):
        try:
            r_mat = np.asarray(measured(steps), dtype=float)
        except (ValueError, ZeroDivisionError):
            return None
        if not np.all(np.isfinite(r_mat)) or np.trace(r_mat) <= 0.2:
            return None
        return r_mat.tolist()

    counts = sums.arrays["count"].sum(axis=-1)
    reached = counts.all(axis=0)
    mean = measured(slice(None))
    if ratio_edges is None:
        R = [measured([s]) if ok else mean for s, ok in enumerate(reached)]
        return dict(edges=list(edges), R=R)
    ns_counts = counts[0]
    min_count = 0.002 * float(ns_counts.sum())
    n_s = len(edges) + 1
    n_q = len(ratio_edges) + 1
    n_sets = response.N_BAND_SETS if split_bands else 1
    n_r = n_q * n_sets
    kind_fb = {}
    if split_bands:
        for ki in range(n_sets):
            klo, khi = ki * n_q * n_s, (ki + 1) * n_q * n_s
            kind_ok = (
                counts[:, klo:khi].sum(axis=-1).all()
                and float(ns_counts[klo:khi].sum()) >= min_count
            )
            kind_fb[ki] = (valid_response(slice(klo, khi)) if kind_ok else None) or mean
    R = []
    for r_idx in range(n_r):
        lo, hi = r_idx * n_s, (r_idx + 1) * n_s
        base_fb = kind_fb[r_idx // n_q] if split_bands else mean
        stratum_ok = (
            counts[:, lo:hi].sum(axis=-1).all()
            and float(ns_counts[lo:hi].sum()) >= min_count
        )
        fallback = (valid_response(slice(lo, hi)) if stratum_ok else None) or base_fb
        for s in range(lo, hi):
            cell = (
                valid_response([s])
                if (reached[s] and float(ns_counts[s]) >= min_count)
                else None
            )
            R.append(cell if cell is not None else fallback)
    return dict(
        edges=list(edges), ratio_edges=list(ratio_edges), split_bands=split_bands, R=R
    )


def weight_sources(path, sums, table, colors, offset, estimator):
    """Give the sources of ``path`` (``sources.npz``) their weight in an n(z).

    A bin's mean shear is the mean of its galaxies' shears weighted by shear
    weight times response, so its n(z) takes that weight. A galaxy's own
    response cannot be measured where each metacal image has its own
    detections; its color cell's can, from the cell's ``sums``. Adds
    ``response``, that response (half the trace of ``R``), and ``w``, the
    shear weight ``weight`` times it.

    @sc [decision:redshifts.source_photometry_join]
    """
    with np.load(path) as f:
        sources = dict(f)
    cell = color_cells(sources["mag"], colors, offset)
    groups = split(sums, len(colors["code"]) + 1)
    by_cell = np.full(len(groups), np.nan)
    for k in np.unique(cell):
        R = response.estimate(groups[k], table, estimator=estimator)["R"]
        by_cell[k] = np.trace(R) / 2
    sources["response"] = by_cell[cell]
    sources["w"] = sources["weight"] * sources["response"]
    np.savez(path, **sources)


def sample_cuts(selection, record):
    """``selection`` without the cuts the sample's calibration ``record`` does
    not list: the cuts the sample was built with.

    @sc [decision:catalogue.psf_ccd_cut]
    Universe v2_0_0 builds its sample without the MASK_PSF_CCD cut, and its
    bins follow that sample.
    """
    applied = {cut["col_name"] for cut in record["selection"]["dat"]}
    for cut in masks.catalogue_cuts(selection):
        if cut["col_name"] not in applied:
            selection = masks.without_cut(selection, cut["col_name"])
    return selection


def released_bins(release):
    """The row IDs (:func:`.row_ids`, -1 for none) and bins of ``tom_bin.parquet``."""
    table = pq.read_table(release / NZ["bins"])
    table = {
        name: table[name] for name in {OBJECT_ID, SLOT, COLUMN} & {*table.column_names}
    }
    ids = row_ids(table[OBJECT_ID].fill_null(-1), table)
    return ids, np.asarray(table[COLUMN])


def check_bins(ids, bins, release, width):
    """Fail unless every galaxy of the release's ``tom_bin.parquet`` that has
    an object ID is one of ``ids`` (-1 for none) with the same bin in ``bins``
    (0 to ``width - 1``), and the galaxies here it does not name by ID are as
    many as its rows without one. An ID several galaxies share must have as
    many here, all in its bin. Returns what was compared, with the bins here of
    the galaxies it does not name (``unnamed_per_bin``).

    A row the release holds without an ID is not compared: the row has no
    other key, and the n(z) stage, which joins photometry by ID, gave it bin 0.
    """
    theirs, released = released_bins(release)
    order = np.argsort(ids)
    at = order[np.minimum(np.searchsorted(ids, theirs, sorter=order), len(ids) - 1)]
    named = theirs >= 0
    found = named & (ids[at] == theirs)
    here = ~np.isin(ids, theirs[named])
    moved = np.zeros((width, width), np.int64)
    np.add.at(moved, (released[found], bins[at[found]]), 1)
    differ = moved.sum() - np.trace(moved)
    absent = np.count_nonzero(named & ~found)
    same = np.array_equal(
        np.sort(ids[~here] * width + bins[~here]),
        np.sort(theirs[named] * width + released[named]),
    )
    if not same or np.count_nonzero(here) != np.count_nonzero(~named):
        pairs = ", ".join(
            f"{n} from {a} to {b}"
            for (a, b), n in np.ndenumerate(moved)
            if n and a != b
        )
        raise ValueError(
            f"{NZ['bins']} does not hold the sample's bins: {differ} galaxies have "
            f"another bin here ({pairs or 'none'}), {absent} of its galaxies with "
            f"an object ID are not selected here, and {np.count_nonzero(here)} "
            f"selected here are not among its {np.count_nonzero(named)} with an "
            f"ID ({np.count_nonzero(~here)} here have one of those IDs), while it "
            f"has {np.count_nonzero(~named)} without one"
        )
    return dict(
        matched_by_object_id=int(np.count_nonzero(found)),
        released_without_object_id=int(np.count_nonzero(~named)),
        unnamed_per_bin=np.bincount(bins[here], minlength=width),
    )


def check_whole_sample(per_bin, table, record):
    """Fail unless the sums of all bins reproduce the catalogue's whole-sample
    branch counts, response ``R`` and additive bias ``c_e``."""
    estimator = record.get("response_estimator", "total")
    whole = response.estimate(sum(per_bin), table, estimator=estimator)
    if (
        whole["counts"] != record["branch_counts"]
        or not np.allclose(whole["R"], record["R"], rtol=1e-10, atol=1e-12)
        or not np.allclose(whole["c_e"], record["c_e"], rtol=1e-10, atol=1e-12)
    ):
        raise ValueError(
            "the bins' sums do not reproduce the whole sample's calibration record"
        )


def _attach_partition(frame, ids_path, bins_path, bin_arrow_type):
    """Add or update ``TOM_BIN_ID`` in one partition without changing ``e1``, ``e2``."""
    out = frame.copy()
    if not len(out):
        out[COLUMN] = pd.Series(
            [], index=out.index, dtype=pd.ArrowDtype(bin_arrow_type)
        )
        return out
    ids_sorted, bins_sorted = (
        np.load(ids_path, mmap_mode="r"),
        np.load(bins_path, mmap_mode="r"),
    )
    ids = row_ids(out[OBJECT_ID].to_numpy(dtype=np.int64, na_value=-1), out)
    at = np.minimum(np.searchsorted(ids_sorted, ids), len(ids_sorted) - 1)
    tom = np.where((ids >= 0) & (ids_sorted[at] == ids), bins_sorted[at], 0).astype(
        bins_sorted.dtype
    )
    out[COLUMN] = pd.Series(
        pa.array(tom, type=bin_arrow_type),
        index=out.index,
        dtype=pd.ArrowDtype(bin_arrow_type),
    )
    return out


def attach_bins(release, workers, *, record=None):
    """Attach ``TOM_BIN_ID`` from ``nz/tom_bin.parquet`` to ``catalogs/calibrated`` via LSDB."""
    target = Path(release) / "catalogs" / "calibrated"
    ids, tom = released_bins(Path(release))
    order = np.argsort(ids)
    bin_arrow_type = pa.from_numpy_dtype(tom.dtype)
    catalog = lsdb.open_catalog(target, columns="all")
    meta = catalog.meta.copy()
    meta[COLUMN] = pd.Series([], index=meta.index, dtype=pd.ArrowDtype(bin_arrow_type))
    props = (
        {io.CALIBRATION_PROPERTY: pipeline.calibration_property(record)}
        if record is not None
        else None
    )

    with tempfile.TemporaryDirectory(dir=target.parent) as tmpdir:
        tmp = Path(tmpdir)
        np.save(tmp / "ids.npy", ids[order])
        np.save(tmp / "bins.npy", tom[order])
        staged = tmp / "calibrated"
        with dask_client(workers):
            write_hats(
                catalog.map_partitions(
                    _attach_partition,
                    ids_path=tmp / "ids.npy",
                    bins_path=tmp / "bins.npy",
                    bin_arrow_type=bin_arrow_type,
                    meta=meta,
                ),
                staged,
                name="calibrated",
                builder="sp_validation.sample",
                properties=props,
                overwrite=True,
            )
        backup = tmp / "previous"
        target.rename(backup)
        try:
            staged.rename(target)
        except BaseException:
            backup.rename(target)
            raise
        shutil.rmtree(backup)


def run(recipe, output=None, *, workers=1, inputs=None):
    """Measure the response of each bin of the sample of the recipe file
    ``recipe``, built under its ``output`` directory or under ``output``,
    attach ``TOM_BIN_ID`` to ``catalogs/calibrated``, and write each bin's
    record into ``catalogs/calibrated``'s header under ``bins``. Returns the
    ``bins`` entry.

    @sc [decision:catalogue.sample_wide_calibration] bins-on-the-sample-table
    Each bin's sums are those of the sample's rows in the bin, and its
    response, additive bias and jackknife are taken with the sample's weight
    table held fixed, the weights the catalogue carries.
    """
    config = {**load_yaml(recipe), **(inputs or {})}
    release = Path(output or config["output"])
    target = release / "catalogs/calibrated"
    record = io.read_record(target)
    if record is None or "weight_table" not in record:
        raise ValueError(
            f"{target} carries no calibration record with weight_table in its header"
        )
    selection = sample_cuts(
        yaml.safe_load((pipeline.ROOT / config["selection"]).read_text()), record
    )
    tiles = sorted(snapshot.read(config["snapshot"])["objects"])
    # A collection's shapes come with their PhotoPipe extension.
    source = config["catalogue"]
    table = response.table_from_dict(record["weight_table"])
    model = dict(np.load(release / NZ["model"]))
    gold = np.load(release / NZ["arrays"])["gold"]
    offset = yaml.safe_load((release / NZ["recipe"]).read_text())["z2_offset"]
    colors = None
    if (release / SOURCES).exists():
        with np.load(release / SOURCES) as f:
            colors = color_map(f["mag"], offset)
    width = len(gold) + 1
    labels = (pipeline.tile_key(tiles)[:, None] * width + np.arange(width)).ravel()

    with io.Catalogue(source) as catalogue:
        pixels = list(catalogue.chunks)
        avail = catalogue.whole.dtype.names
        has_eff = pipeline.has_effective_psf(avail)
        split_bands = pipeline.has_bands(avail)
    ids, bins, by_color, by_seeing = [], [], [], []
    start = (source, selection, tiles, table, model, gold, offset, colors)
    with ProcessPoolExecutor(workers, initializer=_start, initargs=start) as pool:

        def parts():
            for done, (sums, color, seeing, i, b) in enumerate(
                pool.map(measure, pixels), 1
            ):
                by_color.append(color)
                by_seeing.append(seeing)
                ids.append(i)
                bins.append(b)
                if done % 100 == 0:
                    print(f"measured {done}/{len(pixels)} pixels", flush=True)
                yield sums

        per_bin = split(response.Sums.gather(parts(), labels), width)
    ids, bins = np.concatenate(ids), np.concatenate(bins)
    check_bins(ids, bins, release, width)
    check_whole_sample(per_bin, table, record)

    scheme = record["weights"]
    estimator = record.get("response_estimator", "total")
    if colors is not None:
        cells = np.arange(len(colors["code"]) + 1)
        sums = response.Sums.gather(by_color, cells)
        weight_sources(release / SOURCES, sums, table, colors, offset, estimator)
    records = {}
    for b in range(1, width):
        _, _, covariance = response.jackknife(per_bin[b], table, estimator=estimator)
        records[str(b)] = response.record(
            response.estimate(per_bin[b], table, estimator=estimator),
            scheme,
            covariance,
        )
    edges = selection["metacal"].get("seeing_edges")
    ratio_edges = selection["metacal"].get("psf_ratio_edges") if has_eff else None
    if edges is not None:
        n_strata = (
            (len(ratio_edges) + 1) * (response.N_BAND_SETS if split_bands else 1)
            if ratio_edges is not None
            else 1
        )
        n_steps = (len(edges) + 1) * n_strata
        groups = np.arange(n_steps * width)
        steps = split(response.Sums.gather(by_seeing, groups), width)
        for b, rec in records.items():
            rec["seeing"] = seeing_responses(
                steps[int(b)],
                table,
                edges,
                estimator,
                ratio_edges=ratio_edges,
                split_bands=split_bands,
            )
    entry = dict(column=COLUMN, records=records)
    attach_bins(release, workers, record=record | dict(bins=entry))
    return entry


def assemble(release, sample, calibration):
    """Lay out a release under ``release`` from a calibrated sample product
    and an n(z) calibration product (each a directory or its .tar): the
    sample's tree, with the calibration's bins and SOM provenance where
    :func:`run` reads them."""
    bundle.unpack_into(sample, release)
    with bundle.reading(calibration) as nz_dir:
        sources = dict(
            bins="tom_bin.parquet",
            model="som_model.npz",
            arrays="calibration_arrays.npz",
            recipe="recipe.yaml",
        )
        for key, name in sources.items():
            (release / NZ[key]).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(nz_dir / name, release / NZ[key])
        if (nz_dir / "sources.npz").exists():
            shutil.copyfile(nz_dir / "sources.npz", release / SOURCES)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("recipe", help="sample recipe (config/calibration/sample/)")
    parser.add_argument(
        "--output",
        help="the sample's directory, or a .tar to pack a new one into "
        "(default: the recipe's output)",
    )
    parser.add_argument(
        "--sample", help="build the output from this calibrated sample (dir or .tar)"
    )
    parser.add_argument(
        "--nz", help="and this n(z) calibration (dir or .tar); with --sample"
    )
    parser.add_argument("--workers", type=int, default=1)
    pipeline.input_arguments(parser)
    args = parser.parse_args(argv)
    with bundle.writing(args.output or load_yaml(args.recipe)["output"]) as release:
        if args.sample:
            assemble(release, args.sample, args.nz)
        entry = run(
            args.recipe,
            release,
            workers=args.workers,
            inputs=pipeline.given_inputs(args),
        )
    for b, rec in entry["records"].items():
        print(f"{COLUMN} {b}: R diagonal {np.diag(rec['R']).tolist()}")


if __name__ == "__main__":
    main()
