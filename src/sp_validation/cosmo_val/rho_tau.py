"""ρ and τ statistics of one catalogue, as their SACC part.

The measurement both runners call. Snakemake's ``rho_tau_stats`` rules call
:func:`measure` with the catalogue config's entry as it stands; a Lightcone
recipe calls the command line, which takes the galaxies, the stars and what
the τ covariance reads (the n(z) and the footprint) as products:

    python -m sp_validation.cosmo_val.rho_tau SP_v2.0.0 \\
        --catalogue <tomographic sample: release directory or .tar> \\
        --stars <star catalogue> --masks <structural masks> \\
        --footprint <footprint_tomo.fits> --nz <nz_tomo.txt> --blind <blind> \\
        --config cosmo_val/config/v2.0.0.yaml --options options.yaml \\
        --select reporting_grid=log_20_bins_1_250 --tau-covariance th --tomo \\
        --out rho_tau.sacc

With ``--leakage-fit-inputs`` it writes instead what the PSF-leakage fit reads
(:mod:`sp_validation.leakage_fit`), measured in each bin on the same galaxies
and stars.

ρ and τ carry no cosmological signal, so the blind shifts nothing; the part is
stamped with it like every other part of the data vector.
"""

import argparse
import inspect
import shutil
from pathlib import Path

import numpy as np

from .. import suite_recipe as recipe
from ..leakage_fit import pack_sample_inputs
from .core import CosmologyValidation


def measure(
    ver,
    min_sep,
    max_sep,
    nbins,
    npatch,
    cat_config,
    output_dir,
    cov_estimate_method="th",
    b_target=0.01,
    compute_tomography=False,
    cv_params=None,
):
    """Measure ρ and τ of catalogue-config entry ``ver`` under ``output_dir``
    and return the path of their SACC part.

    ``min_sep``/``max_sep`` in arcmin, ``nbins`` logarithmic bins, ``npatch``
    jackknife patches of ρ. ``cov_estimate_method`` is the τ covariance:
    ``th``, ``jk`` or ``sim``. ``compute_tomography`` measures τ per bin
    instead of for the whole sample. ``cv_params`` are further
    CosmologyValidation settings; the explicit arguments win over them. The
    FITS tables and covariances of the run stay beside the part.
    """
    cv = CosmologyValidation(
        **{
            **(cv_params or {}),
            "versions": [ver],
            "theta_min": float(min_sep),
            "theta_max": float(max_sep),
            "nbins": int(nbins),
            "npatch": int(npatch),
            "b_target": b_target,
            "catalog_config": cat_config,
            "output_dir": str(output_dir),
            "cov_estimate_method": cov_estimate_method,
        }
    )
    cv.calculate_rho_tau_stats(tomography=compute_tomography)
    suffix = "_tomo" if compute_tomography else ""
    return (
        Path(output_dir) / "rho_tau_stats" / f"rho_tau_{cv.basename(ver)}{suffix}.sacc"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    recipe.add_catalogue_arguments(parser)
    recipe.add_settings_arguments(parser)
    parser.add_argument("--stars", required=True, help="the star catalogue")
    parser.add_argument("--masks", required=True, help="the structural masks")
    parser.add_argument("--footprint", required=True, help="the sample's footprint")
    parser.add_argument("--tau-covariance", choices=("th", "jk", "sim"), default="th")
    parser.add_argument(
        "--leakage-fit-inputs",
        action="store_true",
        help="write the inputs of each bin's leakage fit (.npz) instead",
    )
    parser.add_argument("--out", required=True, help="the file to write")
    args = parser.parse_args(argv)

    suite = recipe.suite(args)
    accepted = set(inspect.signature(CosmologyValidation).parameters)
    with recipe.catalogue_entry(
        args, stars=args.stars, masks=args.masks, footprint=args.footprint
    ) as (config_path, tmp):
        settings = {k: v for k, v in suite.items() if k in accepted}
        if args.leakage_fit_inputs:
            name = recipe.version(args)
            cv = CosmologyValidation(
                **{
                    **settings,
                    "versions": [name],
                    "catalog_config": str(config_path),
                    "output_dir": str(tmp),
                }
            )
            inputs = pack_sample_inputs(cv.leakage_fit_inputs(name))
            with open(args.out, "wb") as stream:
                np.savez(stream, **inputs)
            return
        part = measure(
            recipe.version(args),
            suite["theta_min"],
            suite["theta_max"],
            suite["nbins"],
            suite["npatch"],
            cat_config=str(config_path),
            output_dir=tmp,
            cov_estimate_method=args.tau_covariance,
            b_target=suite["b_target"],
            compute_tomography=args.tomo,
            cv_params=settings,
        )
        shutil.move(part, args.out)


if __name__ == "__main__":
    main()
