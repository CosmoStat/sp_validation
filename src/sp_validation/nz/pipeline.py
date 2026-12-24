"""Run an n(z) recipe: SOM direct calibration of a shear catalogue's bins.

A recipe names its inputs, every choice of the calibration and its output
directory. ``run`` reads the calibrators and sources (:mod:`.inputs`), and
``calibrate`` trains the SOM on the calibrators, groups its cells, places the
bin edges, assigns every source, selects gold groups on the sources
themselves, and writes:

- ``nz_tomo.txt``: z and one density per bin, integrating to the bin's share of
  the retained shear weight (cosmo_val's ``shear.redshift_path``);
- ``nz_nontomo.txt``: their sum, the n(z) of every ``TOM_BIN_ID > 0`` row;
- ``tom_bin.parquet``: ``OBJECT_ID`` (and ``NGMIX_SLOT`` where the catalogue was
  detected on each metacal image), ``TOM_BIN_ID`` and ``ZBAND``, row-aligned
  with the catalogue;
- ``realisations.npz``: draws of every bin at once (:mod:`.ensemble`), from
  ``ensemble_inputs.npz`` (per-group source tables, their response to
  magnitude offsets, the calibrators' BPZ gradients and, with the
  ``specz_selection`` term, the n(z) shift of the alternative calibrators);
- ``summary.json``: bin edges, means and weights, and the photometry match
  (:func:`.inputs.match_report`);
- ``calibrators.npz`` (and ``calibrators_selection.npz``, the alternative
  calibrators), ``som_model.npz`` and ``calibration_arrays.npz``;
- ``recipe.yaml``: the recipe file, byte for byte.

A recipe without ``calibrators`` has no spectra with the sources' photometry to
train a map on. Its bins are then the intervals of photometric redshift alone
(:func:`photoz_bins`), and the n(z) is left to a calibration that reads the
table of sources it writes (``papers/tomographic/3x2pt/nz``).
"""

import argparse
import json
import shutil
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .. import bundle, fetch
from ..assembly.object_id import OBJECT_ID, SLOT
from ..data_roots import load_yaml
from ..io import read_catalogue
from . import calibration as nz
from . import ensemble, inputs


def output_grid(config):
    grid = config["grid"]
    return np.linspace(
        grid["min"], grid["max"], round((grid["max"] - grid["min"]) / grid["step"]) + 1
    )


def run(recipe, output=None, *, workers=1, sources=None, collection=None):
    """Calibrate the catalogue of the recipe file ``recipe``.

    Products go to the recipe's ``output`` directory, or to ``output``.
    ``sources`` (the calibrated catalogue) and ``collection`` (the photometry
    of sources and calibrators) replace the recipe's paths with local ones.
    """
    config = load_yaml(recipe)
    given = config["inputs"]
    if sources:
        given["sources"]["catalogue"] = sources
    if collection:
        for sample in given.values():
            sample["photometry"] = collection
    output = Path(output or config["output"])
    if "calibrators" not in given:
        src = inputs.sources(**given["sources"], workers=workers, errors=True)
        position = read_catalogue(given["sources"]["catalogue"], columns=["RA", "Dec"])
        summary = photoz_bins(
            config, dict(src, ra=position["RA"], dec=position["Dec"]), output
        )
        shutil.copyfile(recipe, output / "recipe.yaml")
        return summary
    spectra = dict(config["inputs"]["calibrators"], offset=config["z2_offset"])
    cal = inputs.calibrators(**spectra, workers=workers)
    selection = config.get("ensemble", {}).get("specz_selection")
    alternative = None
    if selection:
        alternative = inputs.calibrators(
            **dict(spectra, surveys=selection["surveys"]), workers=workers
        )
    src = inputs.sources(**config["inputs"]["sources"], workers=workers)
    summary = calibrate(config, cal, src, output, alternative, workers=workers)
    shutil.copyfile(recipe, output / "recipe.yaml")
    return summary


def write_bins(path, src, tom, channel):
    """Write ``tom_bin.parquet``: the ID of each of the sources ``src``, its slot
    where they have one, bin and z channel."""
    ids = pa.array(src["object_id"], mask=src["object_id"] < 0)
    slot = {SLOT: src[SLOT] for _ in {SLOT} & set(src)}
    pq.write_table(
        pa.table({OBJECT_ID: ids, **slot, "TOM_BIN_ID": tom, "ZBAND": channel}), path
    )


def photoz_bins(config, src, output):
    """Bin sources ``src`` on their photometric redshift alone and write the products.

    ``src`` holds the arrays of :func:`.inputs.sources`, magnitude errors
    included, and the positions ``ra``, ``dec``. The edges and the sources they bin (complete ugriz, photo-z
    in range) are those of :func:`calibrate`; the map has one cell, and every
    group is gold. Writes ``tom_bin.parquet``, ``som_model.npz`` and
    ``calibration_arrays.npz``, which :mod:`sp_validation.sample.bins` reads,
    ``summary.json``, and ``sources.npz``, row-aligned with the catalogue: what
    an n(z) calibration needs of the sources (``ra``, ``dec``, ``weight``,
    ``photoz``, ``mag`` and ``mag_err`` in u, g, r, i, z and z2, ``bin``,
    ``object_id``).

    @sc [decision:redshifts.tomographic_bins]
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    offset = config["z2_offset"]
    mag, photoz, weight = src["mag"], src["photoz"], src["weight"]
    edges = nz.quantile_edges(mag, photoz, weight, offset=offset, **config["bins"])
    model = dict(nz.one_cell(), group_map=np.zeros(1, int), edges=edges)
    gold = np.ones((len(edges) - 1, 1), bool)
    prelim, cell, channel = nz.source_groups(mag, photoz, weight, model, offset=offset)
    tom = nz.tom_bin_ids(prelim, cell, gold)
    write_bins(output / "tom_bin.parquet", src, tom, channel)
    np.savez(output / "som_model.npz", **model)
    np.savez(output / "calibration_arrays.npz", gold=gold, edges=edges)
    names = ("ra", "dec", "weight", "photoz", "mag", "mag_err", "object_id")
    np.savez(output / "sources.npz", bin=tom, **{name: src[name] for name in names})
    total = float(weight.sum())
    in_bin = [tom == k for k in range(1, len(edges))]
    summary = dict(
        name=config["name"],
        limitation=config["limitation"],
        bins=[
            dict(
                bin=k + 1,
                edges=edges[k : k + 2].tolist(),
                n_rows=int(rows.sum()),
                weight_fraction_of_all=float(weight[rows].sum() / total),
                mean_photoz=float(np.average(photoz[rows], weights=weight[rows])),
            )
            for k, rows in enumerate(in_bin)
        ],
        n_rows=len(weight),
        n_objects=len(np.unique(src["object_id"])),
        total_weight=total,
        match=inputs.match_report(src["status"], mag, weight),
        edges=edges.tolist(),
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def calibrate(config, cal, src, output, alternative=None, *, workers=1):
    """Calibrate sources ``src`` on calibrators ``cal`` and write the products.

    ``cal`` and ``src`` are the arrays of :func:`.inputs.calibrators` and
    :func:`.inputs.sources`; ``config`` is a loaded recipe. ``alternative``
    holds the alternative calibrators of the ensemble's ``specz_selection``
    term, which needs them.

    @sc [label:coupling] calibrator-edges-are-source-edges
    One set of edges, computed from the sources, bins the sources
    (``model["edges"]``), the calibrators (:func:`.calibration.calibrate`) and,
    through ``calibration_arrays.npz``, the ensemble; a bin's sources are
    calibrated only by the spectra in the same BPZ interval.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "calibrators.npz", **cal)
    if alternative:
        np.savez_compressed(output / "calibrators_selection.npz", **alternative)
    edges = nz.quantile_edges(
        src["mag"],
        src["photoz"],
        src["weight"],
        offset=config["z2_offset"],
        **config["bins"],
    )
    grid = output_grid(config)
    n_groups = config["groups"]

    model = nz.train(cal["mag"], workers=workers, **config["som"])
    model["group_map"] = nz.group_cells(model, n_groups)
    model["edges"] = edges
    _, cal_cell = nz.assign(cal["mag"], model, workers=workers)
    cal_group = model["group_map"][cal_cell]

    weight, photoz = src["weight"], src["photoz"]
    prelim, cell, channel = nz.source_groups(
        src["mag"],
        photoz,
        weight,
        model,
        offset=config["z2_offset"],
        workers=workers,
    )
    group = np.where(cell >= 0, model["group_map"][np.maximum(cell, 0)], -1)
    threshold = nz.gold_threshold(cal["z"], cal["photoz"], **config["gold_qc"])
    est = nz.calibrate(
        prelim,
        group,
        weight,
        photoz,
        cal["z"],
        cal["photoz"],
        cal_group,
        edges,
        n_groups,
        grid,
        threshold=threshold,
    )
    tom = nz.tom_bin_ids(prelim, group, est["gold"])
    total_weight = float(weight.sum())
    for b in est["bins"]:
        b["weight_fraction_of_all"] = b["weight_sum"] / total_weight

    fractions = [b["weight_sum"] for b in est["bins"]]
    nz.write_nz(output / "nz_tomo.txt", grid, est["bin_hists"], fractions)
    mixture = (np.asarray(fractions) / np.sum(fractions)) @ est["bin_hists"]
    nz.write_nz(output / "nz_nontomo.txt", grid, mixture[None], [1.0])
    write_bins(output / "tom_bin.parquet", src, tom, channel)
    np.savez(output / "som_model.npz", **model)
    eligible = cell >= 0
    n_cells = len(model["code"])
    np.savez_compressed(
        output / "calibration_arrays.npz",
        z=cal["z"],
        cal_photoz=cal["photoz"],
        cal_cell=cal_cell,
        cal_group=cal_group,
        grid=grid,
        edges=edges,
        gold_qc=json.dumps(config["gold_qc"]),
        gold=est["gold"],
        cal_weights=est["cal_weights"],
        bin_hists=est["bin_hists"],
        source_weight_cell=np.bincount(
            cell[eligible], weights=weight[eligible], minlength=n_cells
        ),
        source_photoz_cell=np.bincount(
            cell[eligible],
            weights=weight[eligible] * photoz[eligible],
            minlength=n_cells,
        ),
    )
    summary = dict(
        name=config["name"],
        limitation=config["limitation"],
        bins=est["bins"],
        n_rows=len(weight),
        n_calibrators=len(cal["z"]),
        total_weight=total_weight,
        match=inputs.match_report(src["status"], src["mag"], weight),
        retention=dict(
            bpz_bounds=float(weight[prelim >= 0].sum() / total_weight),
            gold=float(np.sum(fractions) / total_weight),
        ),
        tom_bin_counts=np.bincount(tom, minlength=len(edges)).tolist(),
        edges=edges.tolist(),
        gold_qc_threshold=threshold,
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if "ensemble" in config:
        tables = ensemble.ensemble_inputs(
            src["mag"],
            photoz,
            weight,
            prelim,
            channel,
            model,
            est["gold"],
            offset=config["z2_offset"],
            workers=workers,
        )
        if alternative:
            on_grid = alternative["z"] <= grid[-1]
            _, alt_cell = nz.assign(alternative["mag"][on_grid], model, workers=workers)
            tables["selection_shift"] = ensemble.selection_shift(
                alternative["z"][on_grid],
                alternative["photoz"][on_grid],
                model["group_map"][alt_cell],
                edges,
                tables["source_weight"] * est["gold"],
                grid,
                est["bin_hists"],
            )
        np.savez_compressed(
            output / "ensemble_inputs.npz",
            cal_photoz_gradient=ensemble.photoz_gradient(
                cal["mag"], cal["photoz"], model
            ),
            **tables,
        )
        ensemble.run(output, output / "realisations.npz", config["ensemble"])
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe")
    parser.add_argument(
        "--output",
        help="write here, or pack into this .tar, not to the recipe's release",
    )
    parser.add_argument(
        "--sources",
        help="the calibrated sample (a release directory or its .tar), "
        "not the recipe's catalogue",
    )
    parser.add_argument(
        "--collection",
        help="the v2 collection (fetch manifest or data-root path), "
        "not the recipe's photometry",
    )
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    collection = fetch.product(args.collection) if args.collection else None
    with ExitStack() as stack:
        sources = None
        if args.sources:
            release = stack.enter_context(bundle.reading(args.sources))
            sources = str(release / "catalogs" / "calibrated")
        output = stack.enter_context(
            bundle.writing(args.output or load_yaml(args.recipe)["output"])
        )
        run(
            args.recipe,
            output,
            workers=args.workers,
            sources=sources,
            collection=collection,
        )


if __name__ == "__main__":
    main()
