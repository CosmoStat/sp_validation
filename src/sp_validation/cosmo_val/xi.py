"""ξ±(θ) of one catalogue on one angular grid, as its concealed SACC part.

The measurement both runners call. Snakemake's ``xi`` rule calls
:func:`measure` (workflow/scripts/run_2pcf.py) with the catalogue config's
entry as it stands; a Lightcone recipe calls the command line, which takes the
catalogue, its n(z) and its blind as products and the grid as the decision
options a universe selects, ``source_sample`` naming the entry:

    python -m sp_validation.cosmo_val.xi \\
        --catalogue <tomographic sample: release directory or .tar> \\
        --nz <nz_tomo.txt> --blind <blind: fetch manifest or path> \\
        --options options.yaml --select source_sample=release \\
        --select reporting_grid=log_20_bins_1_250 \\
        --grid reporting --tomo --out xi.sacc

The products replace what the catalogue config's entry reads (its shear
catalogue, ``redshift_path`` and ``blind``); everything else about the entry
is the repository's. The grid is the ``cosmo_val`` block the options give:
``theta_min``, ``theta_max``, ``nbins``, ``npatch`` for the reporting grid,
``integration`` for the integration grid (one patch unless it says). Without
``--tomo`` the measurement is of the full sample, which
``--select full_sample=...`` chooses (``full_sample`` in that block).
"""

import argparse
from pathlib import Path

from . import recipe
from .core import CosmologyValidation


def measure(
    ver,
    min_sep,
    max_sep,
    nbins,
    npatch,
    cat_config,
    out,
    grid="reporting",
    b_target=0.01,
    compute_tomography=False,
    output_dir=None,
    full_sample="every_calibrated_galaxy",
):
    """Measure ξ±(θ) of catalogue-config entry ``ver`` and write its SACC part
    to ``out``, concealed under the entry's blind.

    ``min_sep``/``max_sep`` in arcmin, ``nbins`` logarithmic bins, ``npatch``
    jackknife patches (1: the shot-noise diagonal). ``compute_tomography``
    measures every tomographic bin pair instead of ``("all", "all")``, the
    pair of the full sample ``full_sample`` names
    (:func:`sp_validation.survey_record.select_full_sample`).
    Returns the part as written.
    """
    cv = CosmologyValidation(
        versions=[ver],
        catalog_config=cat_config,
        output_dir=output_dir or str(Path(out).parent),
        npatch=npatch,
        b_target=b_target,
        full_sample=full_sample,
    )
    cv.calculate_2pcf_version(
        ver,
        npatch=npatch,
        compute_tomography=compute_tomography,
        grid=grid,
        out=str(out),
        min_sep=min_sep,
        max_sep=max_sep,
        nbins=nbins,
    )
    parts = cv.xi_tomo_parts if compute_tomography else cv.xi_parts
    print(f"Wrote {grid} ξ± SACC part: {out}")
    return parts[ver, grid]


def grid_settings(cosmo_val, grid):
    """``min_sep``, ``max_sep``, ``nbins``, ``npatch`` of a named grid from a
    workflow config's ``cosmo_val`` block."""
    if grid == "integration":
        given = {"npatch": 1, **cosmo_val["integration"]}
    else:
        given = {
            "min_sep": cosmo_val["theta_min"],
            "max_sep": cosmo_val["theta_max"],
            "nbins": cosmo_val["nbins"],
            "npatch": cosmo_val["npatch"],
        }
    return dict(
        min_sep=float(given["min_sep"]),
        max_sep=float(given["max_sep"]),
        nbins=int(given["nbins"]),
        npatch=int(given["npatch"]),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    recipe.add_catalogue_arguments(parser)
    recipe.add_settings_arguments(parser)
    parser.add_argument("--grid", choices=("reporting", "integration"), required=True)
    parser.add_argument("--b-target", type=float, default=0.01)
    parser.add_argument("--out", required=True, help="the SACC part to write")
    args = parser.parse_args(argv)

    suite = recipe.suite(args)
    with recipe.catalogue_entry(args) as (config_path, tmp):
        measure(
            recipe.version(args),
            **grid_settings(suite, args.grid),
            cat_config=config_path,
            out=args.out,
            grid=args.grid,
            b_target=args.b_target,
            compute_tomography=args.tomo,
            output_dir=str(tmp),
            full_sample=suite.get("full_sample", "every_calibrated_galaxy"),
        )


if __name__ == "__main__":
    main()
