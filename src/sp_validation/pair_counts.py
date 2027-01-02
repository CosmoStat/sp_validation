"""Weighted pair counts of a catalogue, for the shape noise of ξ±'s covariance.

OneCovariance's own estimate of the pair counts takes galaxies as uniform over
the survey area, and so misses mask holes and the spatial pattern of the
weights. :func:`measure` counts the pairs on the θ grid of one covariance and
:func:`sp_validation.onecovariance.prepare` hands them over. Snakemake's
``covariance_pair_counts`` rule calls it; a Lightcone recipe calls the command
line, for a tomographic sample:

    python -m sp_validation.pair_counts \\
        --catalogue <tomographic sample: release directory or .tar> \\
        --options options.yaml --select reporting_grid=log_20_bins_1_250 \\
        --grid reporting --out pairs.json

Only positions, weights and bin labels are read: no shape and no blind.

Each pair of bins has W = Σ wᵢwⱼ, Q = Σ (wᵢwⱼ)² and the raw count, over pairs
of distinct galaxies counted once. With shapes of per-component dispersion
s₁, s₂ the variance of ξ₊ or ξ₋ is 2 s₁² s₂² Q/W². ``effective`` is the number
that makes OneCovariance's noise term equal it, 2 W²/Q for a bin with itself
and W²/Q for two bins (docs/pair-count-noise.md).
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import treecorr

from .io import Catalogue


def measure(
    catalogue,
    out,
    *,
    min_sep,
    max_sep,
    nbins,
    ra_col="RA",
    dec_col="Dec",
    w_col=None,
    tomo_bin_col=None,
    num_threads=None,
    bin_slop=None,
):
    """Count the pairs of ``catalogue`` in ``nbins`` logarithmic bins of
    ``min_sep``–``max_sep`` arcmin and write them to ``out`` as JSON.

    ``w_col`` is by default the weight the catalogue's calibration record
    names. With ``tomo_bin_col`` every pair of its positive labels is counted,
    numbered from one in ascending order, in OneCovariance's order (1,1),
    (1,2), …, (2,2), …; without, the whole catalogue is one bin.

    The file holds ``theta``, the geometric centres of the θ bins in arcmin,
    and ``pairs``, one entry per pair of bins: ``bins``, ``npairs``,
    ``weight`` (W), ``weight_squared`` (Q) and ``effective``. Effective counts
    do not add up across θ bins, so each grid is counted separately.
    """
    labels = [tomo_bin_col] if tomo_bin_col else []
    with Catalogue(catalogue) as cat:
        w_col = w_col or f"w_{cat.record['weights']}"
        data = cat.read_columns([ra_col, dec_col, w_col, *labels])
    if tomo_bin_col:
        bin_col = data[tomo_bin_col]
        ids = np.unique(bin_col)
        masks = [bin_col == i for i in ids[ids > 0]]
    else:
        masks = [slice(None)]
    cats = []
    for mask in masks:
        w = np.asarray(data[w_col][mask], dtype=np.float64)
        cats.append(
            treecorr.Catalog(
                ra=np.asarray(data[ra_col][mask], dtype=np.float64),
                dec=np.asarray(data[dec_col][mask], dtype=np.float64),
                w=w,
                k=w,
                ra_units="deg",
                dec_units="deg",
            )
        )
    del data

    threads = num_threads or len(os.sched_getaffinity(0))
    kk_kw = dict(
        min_sep=min_sep,
        max_sep=max_sep,
        nbins=nbins,
        sep_units="arcmin",
        min_top=6,
        num_threads=threads,
    )
    if bin_slop is not None:
        kk_kw["bin_slop"] = bin_slop

    pairs = []
    rnom = None
    for i in range(len(cats)):
        for j in range(i, len(cats)):
            # A single KKCorrelation with k=w and w=w yields both
            # W = sum(w_i w_j) in kk.weight and Q = sum((w_i w_j)^2) in
            # kk.xi * kk.weight from one tree traversal.
            kk = treecorr.KKCorrelation(**kk_kw)
            kk.process(cats[i], None if i == j else cats[j])
            W = kk.weight
            Q = kk.xi * W
            rnom = kk.rnom
            pairs.append(
                {
                    "bins": [i + 1, j + 1],
                    "npairs": kk.npairs.tolist(),
                    "weight": W.tolist(),
                    "weight_squared": Q.tolist(),
                    "effective": ((2 if i == j else 1) * W**2 / Q).tolist(),
                }
            )
            print(f"Counted the pairs of bins {i + 1} and {j + 1}", flush=True)
        cats[i] = None  # release TreeCorr spatial field once bin i is done
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"theta": rnom.tolist(), "pairs": pairs}))


def main(argv=None):
    from . import bundle
    from . import suite_recipe as recipe

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--catalogue", required=True, help="release directory or .tar")
    recipe.add_settings_arguments(parser)
    parser.add_argument("--grid", choices=("reporting", "integration"), required=True)
    parser.add_argument("--out", required=True, help="the pair counts to write")
    args = parser.parse_args(argv)

    grid = recipe.grid_settings(recipe.suite(args), args.grid)
    with bundle.reading(args.catalogue) as catalogue:
        measure(
            Path(catalogue) / "catalogs" / "calibrated",
            args.out,
            min_sep=grid["min_sep"],
            max_sep=grid["max_sep"],
            nbins=grid["nbins"],
            tomo_bin_col="TOM_BIN_ID",
        )


if __name__ == "__main__":
    main()
