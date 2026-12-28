"""Pseudo-Cℓ of one catalogue as its concealed SACC part, and their covariance.

The measurements both runners call. Snakemake's ``pseudo_cl`` and
``pseudo_cl_cov`` rules call :func:`measure` and :func:`measure_covariance`
with the catalogue config's entry as it stands; a Lightcone recipe calls the
command line, which takes the catalogue, its n(z) and its blind as products,
the estimator and binning as the decision options a universe selects, and the
rest of the suite's settings from the workflow config:

    python -m sp_validation.cosmo_val.cl \\
        --catalogue <tomographic sample: release directory or .tar> \\
        --nz <nz_tomo.txt> --blind <blind: fetch manifest or path> \\
        --config cosmo_val/config/v2.0.0.yaml \\
        --options options.yaml --select source_sample=release \\
        --select harmonic_estimator=catalogue \\
        --select harmonic_binning=powspace_32 --tomo [--covariance] --out cl.sacc

Cℓ_EE is concealed as it is saved; Cℓ_BB and Cℓ_EB take no shift. With
``--covariance`` the output is NaMaster's Gaussian covariance (FITS, one
``COVAR_XX_XX`` extension per spectrum), evaluated at the analysis cosmology
with the catalogue's own noise.
"""

import argparse
import inspect
import os
import shutil
import tempfile
from pathlib import Path

from .. import suite_recipe as recipe
from .core import CosmologyValidation


def _validation(
    version,
    output_dir,
    cat_config,
    nside=1024,
    npatch=1,
    cosmo_params=None,
    binning="powspace",
    nbins=32,
    power=0.5,
    cv_params=None,
):
    """The CosmologyValidation that measures one version's pseudo-Cℓ.

    ``binning`` is ``linear``, ``logspace`` or ``powspace`` (uniform in
    ℓ^``power``) with ``nbins`` band powers. ``cv_params`` are further
    CosmologyValidation settings (estimator, noise debiasing, seeds); the
    explicit arguments win over them. ``cosmo_params`` default to the analysis
    cosmology (config/analysis_cosmology.json).
    """
    cv_kwargs = {
        "cell_method": "catalog",
        "nrandom_cell": 100,
        "theta_min": 1.0,
        "theta_max": 250.0,
        "nbins": 20,
        **(cv_params or {}),
        "versions": [version],
        "catalog_config": cat_config,
        "output_dir": output_dir,
        "binning": binning,
        "nside": nside,
        "cosmo_params": cosmo_params,
        "npatch": npatch,
        "n_ell_bins": nbins,
    }
    if binning == "linear":
        cv_kwargs["ell_step"] = None
    else:
        cv_kwargs["power"] = power
    return CosmologyValidation(**cv_kwargs)


def measure(version, out_path, cat_config, compute_tomography=False, **settings):
    """Measure the pseudo-Cℓ of catalogue-config entry ``version`` and write
    its SACC part to ``out_path``, concealed under the entry's blind.

    ``compute_tomography`` measures every bin pair into the one part;
    ``settings`` are :func:`_validation`'s.
    """
    output_dir = os.path.dirname(out_path)
    os.makedirs(output_dir, exist_ok=True)
    cv = _validation(version, output_dir, cat_config, **settings)
    cv.calculate_pseudo_cl(compute_tomography=compute_tomography, out_path=out_path)
    ell = next(iter(cv._pseudo_cls[version].values()))["pseudo_cl"]["ELL"]
    print(
        f"Wrote pseudo-Cℓ SACC part ({len(ell)} bins, "
        f"ℓ {ell.min():.1f}–{ell.max():.1f}): {out_path}"
    )
    return out_path


def measure_covariance(
    version, out_path, cat_config, compute_tomography=False, **settings
):
    """Write the Gaussian covariance of the same pseudo-Cℓ to ``out_path``.

    The blocks are computed in a directory of their own: they are cached under
    names that carry the binning only, so a shared directory could hand back
    another configuration's.
    """
    with tempfile.TemporaryDirectory(
        prefix="pseudo-cl-cov-", ignore_cleanup_errors=True
    ) as work:
        cv = _validation(version, work, cat_config, **settings)
        cv.calculate_pseudo_cl_inka_cov(compute_tomography=compute_tomography)
        shutil.move(
            cv._output_path_pseudo_cl_cov(
                version, "iNKA", tomography=compute_tomography
            ),
            out_path,
        )
    print(f"Wrote pseudo-Cℓ covariance: {out_path}")
    return out_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    recipe.add_catalogue_arguments(parser)
    recipe.add_settings_arguments(parser)
    parser.add_argument(
        "--covariance", action="store_true", help="write their covariance instead"
    )
    parser.add_argument("--out", required=True, help="the file to write")
    args = parser.parse_args(argv)

    suite = recipe.suite(args)
    accepted = set(inspect.signature(CosmologyValidation).parameters)
    with recipe.catalogue_entry(args) as (config_path, tmp):
        work = tmp / "out" / f"pseudo_cl{Path(args.out).suffix}"
        work.parent.mkdir()
        (measure_covariance if args.covariance else measure)(
            recipe.version(args),
            str(work),
            str(config_path),
            compute_tomography=args.tomo,
            nside=int(suite["nside"]),
            binning=suite["binning"],
            nbins=int(suite["n_ell_bins"]),
            power=float(suite["power"]),
            cv_params={k: v for k, v in suite.items() if k in accepted},
        )
        shutil.move(work, args.out)


if __name__ == "__main__":
    main()
