"""ξ±(θ) of one catalogue on one angular grid, as its concealed SACC part.

The measurement both runners call. Snakemake's ``xi`` rule calls
:func:`measure` (workflow/scripts/run_2pcf.py) with the catalogue config's
entry as it stands; a Lightcone recipe calls the command line, which takes the
catalogue, its n(z) and its blind as products and the grid as the decision
options a universe selects:

    python -m sp_validation.cosmo_val.xi SP_v2.0.0 \\
        --catalogue <tomographic sample: release directory or .tar> \\
        --nz <nz_tomo.txt> --blind <blind: fetch manifest or path> \\
        --options options.yaml --select reporting_grid=log_20_bins_1_250 \\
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
import copy
import tempfile
from contextlib import ExitStack
from pathlib import Path

import yaml

from .. import astra_options, blinding, bundle, fetch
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


def entry_from_products(cat_config, ver, catalogue, nz, blind):
    """The catalogue config with entry ``ver`` reading the given products: the
    shear catalogue of the release directory ``catalogue``, the n(z) file
    ``nz`` and the blind record ``blind``."""
    config = copy.deepcopy(cat_config)
    entry = config[ver]
    entry["subdir"] = str(Path(catalogue) / "catalogs")
    entry["shear"]["path"] = str(Path(catalogue) / "catalogs" / "calibrated")
    entry["shear"]["redshift_path"] = str(Path(nz).resolve())
    entry["blind"] = str(blind)
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("version", help="the catalogue-config entry, e.g. SP_v2.0.0")
    parser.add_argument("--catalogue", required=True, help="release directory or .tar")
    parser.add_argument("--nz", required=True, help="the n(z) file of its bins")
    parser.add_argument("--blind", required=True, help="fetch manifest or path")
    parser.add_argument("--options", required=True, help="the section's options.yaml")
    parser.add_argument(
        "--select",
        action="append",
        default=[],
        metavar="DECISION=OPTION",
        help="a decision's selected option (repeat)",
    )
    parser.add_argument("--grid", choices=("reporting", "integration"), required=True)
    parser.add_argument("--tomo", action="store_true", help="every bin pair")
    parser.add_argument("--b-target", type=float, default=0.01)
    parser.add_argument(
        "--cat-config", default=str(blinding.REPO_CAT_CONFIG), help="catalogue config"
    )
    parser.add_argument("--out", required=True, help="the SACC part to write")
    args = parser.parse_args(argv)

    selected = dict(item.split("=", 1) for item in args.select)
    settings = astra_options.settings(args.options, selected)
    binning = grid_settings(settings["cosmo_val"], args.grid)
    with open(args.cat_config) as fh:
        cat_config = yaml.safe_load(fh)
    with ExitStack() as stack:
        catalogue = stack.enter_context(bundle.reading(args.catalogue))
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="xi-")))
        derived = entry_from_products(
            cat_config, args.version, catalogue, args.nz, fetch.product(args.blind)
        )
        config_path = tmp / "cat_config.yaml"
        config_path.write_text(yaml.safe_dump(derived, sort_keys=False))
        measure(
            args.version,
            **binning,
            cat_config=config_path,
            out=args.out,
            grid=args.grid,
            b_target=args.b_target,
            compute_tomography=args.tomo,
            output_dir=str(tmp),
            **{k: v for k, v in settings["cosmo_val"].items() if k == "full_sample"},
        )


if __name__ == "__main__":
    main()
