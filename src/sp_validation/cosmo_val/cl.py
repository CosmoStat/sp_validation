"""Pseudo-Cℓ of one catalogue, as its concealed SACC part.

The measurement both runners call. Snakemake's ``pseudo_cl`` rule calls
:func:`measure` (workflow/scripts/generate_pseudo_cl.py) with the catalogue
config's entry as it stands; a Lightcone recipe calls the command line, which
takes the catalogue, its n(z) and its blind as products, the estimator and
binning as the decision options a universe selects, and the rest of the suite's
settings from the workflow config:

    python -m sp_validation.cosmo_val.cl SP_v2.0.0 \\
        --catalogue <tomographic sample: release directory or .tar> \\
        --nz <nz_tomo.txt> --blind <blind: fetch manifest or path> \\
        --config cosmo_val/config/v2.0.0.yaml \\
        --options options.yaml --select harmonic_estimator=catalogue \\
        --select harmonic_binning=powspace_32 --tomo --out cl.sacc

The products replace what the catalogue config's entry reads, as for ξ±
(:func:`sp_validation.cosmo_val.xi.entry_from_products`). Cℓ_EE is concealed
as it is saved; Cℓ_BB and Cℓ_EB take no shift.
"""

import argparse
import inspect
import json
import os
import shutil
import tempfile
from contextlib import ExitStack
from pathlib import Path

import yaml

from .. import astra_options, blinding, bundle, fetch
from .core import CosmologyValidation
from .xi import entry_from_products

FIDUCIAL_COSMOLOGY = blinding.REPO_CAT_CONFIG.parent / "results/cosmology/planck18.json"


def _get_cosmo_params(cosmo_params):
    """``cosmo_params`` under the names ``cs_util.cosmo.get_cosmo`` takes, with
    the keys it does not accept (A_s, Omega_v of PLANCK18) dropped."""
    from cs_util.cosmo import get_cosmo

    aliases = {"sigma_8": "sig8", "n_s": "ns", "m_nu": "mnu"}
    accepted = set(inspect.signature(get_cosmo).parameters)
    return {
        aliases.get(k, k): v
        for k, v in cosmo_params.items()
        if aliases.get(k, k) in accepted
    }


def measure(
    version,
    out_path,
    cat_config,
    nside=1024,
    npatch=1,
    cosmo_params=None,
    binning="linear",
    nbins=None,
    power=0.5,
    compute_tomography=False,
    cv_params=None,
):
    """Measure the pseudo-Cℓ of catalogue-config entry ``version`` and write
    its SACC part to ``out_path``, concealed under the entry's blind.

    ``binning`` is ``linear``, ``logspace`` or ``powspace`` (uniform in
    ℓ^``power``) with ``nbins`` band powers. ``cv_params`` are further
    CosmologyValidation settings (estimator, noise debiasing, seeds); the
    explicit arguments win over them. ``cosmo_params`` default to Planck 2018.
    ``compute_tomography`` measures every bin pair into the one part.
    """
    output_dir = os.path.dirname(out_path)
    os.makedirs(output_dir, exist_ok=True)
    cv_kwargs = dict(cv_params or {})
    cv_kwargs.setdefault("cell_method", "catalog")
    cv_kwargs.setdefault("nrandom_cell", 100)
    cv_kwargs.setdefault("theta_min", 1.0)
    cv_kwargs.setdefault("theta_max", 250.0)
    cv_kwargs.setdefault("nbins", 20)
    cv_kwargs.update(
        versions=[version],
        catalog_config=cat_config,
        output_dir=output_dir,
        binning=binning,
        nside=nside,
        cosmo_params=_get_cosmo_params(cosmo_params) if cosmo_params else None,
        npatch=npatch,
        n_ell_bins=nbins,
    )
    if binning == "linear":
        cv_kwargs["ell_step"] = None
    else:
        cv_kwargs["power"] = power

    cv = CosmologyValidation(**cv_kwargs)
    cv.calculate_pseudo_cl(compute_tomography=compute_tomography, out_path=out_path)
    ell = next(iter(cv._pseudo_cls[version].values()))["pseudo_cl"]["ELL"]
    print(
        f"Wrote pseudo-Cℓ SACC part ({binning}, {len(ell)} bins, "
        f"ℓ {ell.min():.1f}–{ell.max():.1f}): {out_path}"
    )
    return out_path


def suite_settings(config_path, options_path, selected):
    """The ``cosmo_val`` block of the workflow config at ``config_path`` with
    the settings ``options_path`` gives the ``selected`` options laid over it."""
    with open(config_path) as fh:
        config = yaml.safe_load(fh)
    overlay = astra_options.settings(options_path, selected)
    return astra_options.deep_merge(config, overlay)["cosmo_val"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("version", help="the catalogue-config entry, e.g. SP_v2.0.0")
    parser.add_argument("--catalogue", required=True, help="release directory or .tar")
    parser.add_argument("--nz", required=True, help="the n(z) file of its bins")
    parser.add_argument("--blind", required=True, help="fetch manifest or path")
    parser.add_argument("--config", required=True, help="the workflow config")
    parser.add_argument("--options", required=True, help="the section's options.yaml")
    parser.add_argument(
        "--select",
        action="append",
        default=[],
        metavar="DECISION=OPTION",
        help="a decision's selected option (repeat)",
    )
    parser.add_argument("--tomo", action="store_true", help="every bin pair")
    parser.add_argument(
        "--cosmology", default=str(FIDUCIAL_COSMOLOGY), help="fiducial cosmology JSON"
    )
    parser.add_argument(
        "--cat-config", default=str(blinding.REPO_CAT_CONFIG), help="catalogue config"
    )
    parser.add_argument("--out", required=True, help="the SACC part to write")
    args = parser.parse_args(argv)

    selected = dict(item.split("=", 1) for item in args.select)
    suite = suite_settings(args.config, args.options, selected)
    accepted = set(inspect.signature(CosmologyValidation).parameters)
    cv_params = {k: v for k, v in suite.items() if k in accepted}
    with open(args.cosmology) as fh:
        cosmo_params = json.load(fh)
    with open(args.cat_config) as fh:
        cat_config = yaml.safe_load(fh)
    with ExitStack() as stack:
        catalogue = stack.enter_context(bundle.reading(args.catalogue))
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="cl-")))
        derived = entry_from_products(
            cat_config, args.version, catalogue, args.nz, fetch.product(args.blind)
        )
        config_path = tmp / "cat_config.yaml"
        config_path.write_text(yaml.safe_dump(derived, sort_keys=False))
        work = tmp / "out" / "pseudo_cl.sacc"
        measure(
            args.version,
            str(work),
            str(config_path),
            nside=int(suite["nside"]),
            npatch=1,
            cosmo_params=cosmo_params,
            binning=suite["binning"],
            nbins=int(suite["n_ell_bins"]),
            power=float(suite["power"]),
            compute_tomography=args.tomo,
            cv_params=cv_params,
        )
        shutil.move(work, args.out)


if __name__ == "__main__":
    main()
