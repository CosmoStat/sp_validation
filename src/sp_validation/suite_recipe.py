"""What the suite's command lines share: products in, a catalogue entry out.

A Lightcone recipe hands a command the files it declared: the tomographic
sample, its n(z), the blind, the star catalogue. The measurement functions
read a catalogue-config entry. :func:`catalogue_entry` writes the repository's
entry with its paths replaced by the recipe's products, so both runners call
the same function. :func:`suite` gives the settings the same way: the workflow
config's ``cosmo_val`` block with the selected ASTRA options laid over it; the
options' ``catalogue`` settings are laid over the entry.

It is no part of :mod:`sp_validation.cosmo_val`: Lightcone makes a result again
when a module its command imports changes, and the pair counts and covariances
that take their settings from here use nothing of the suite's.
"""

import copy
import tempfile
from contextlib import contextmanager
from pathlib import Path

import yaml

from . import astra_options, bundle, fetch
from .data_roots import REPO_CAT_CONFIG


def add_catalogue_arguments(parser):
    """The catalogue-config entry and the products that replace its paths."""
    parser.add_argument(
        "version",
        nargs="?",
        help="the catalogue-config entry, e.g. SP_v2.0.0 (by default the `version` "
        "that the selected options give)",
    )
    parser.add_argument("--catalogue", required=True, help="release directory or .tar")
    parser.add_argument("--nz", required=True, help="the n(z) file of its bins")
    parser.add_argument("--blind", required=True, help="fetch manifest or path")
    parser.add_argument("--tomo", action="store_true", help="every tomographic bin")
    parser.add_argument(
        "--cat-config", default=str(REPO_CAT_CONFIG), help="catalogue config"
    )


def add_settings_arguments(parser):
    """The workflow config and the ASTRA options laid over it."""
    parser.add_argument("--config", help="the workflow config")
    parser.add_argument(
        "--options", action="append", required=True, help="an options.yaml (repeat)"
    )
    parser.add_argument(
        "--select",
        action="append",
        default=[],
        metavar="DECISION=OPTION",
        help="a decision's selected option (repeat)",
    )


def selected(args):
    """``{decision: option}`` of the arguments' ``--select``."""
    return dict(item.split("=", 1) for item in getattr(args, "select", []))


def version(args):
    """The catalogue-config entry: the one named, or the selected options' own."""
    return (
        args.version or astra_options.settings(args.options, selected(args))["version"]
    )


def suite(args):
    """The ``cosmo_val`` settings the arguments of :func:`add_settings_arguments` give."""
    return suite_settings(args.config, args.options, selected(args))


def entry_settings(args):
    """The ``catalogue`` settings of the selected options, laid over the entry
    (none without ``--options``)."""
    options = getattr(args, "options", None)
    if not options:
        return {}
    return astra_options.settings(options, selected(args)).get("catalogue", {})


def suite_settings(config_path, options_path, selected):
    """The ``cosmo_val`` block of the workflow config at ``config_path`` (none:
    empty) with the settings ``options_path`` gives the ``selected`` options
    laid over it."""
    config = yaml.safe_load(Path(config_path).read_text()) if config_path else {}
    overlay = astra_options.settings(options_path, selected)
    return astra_options.deep_merge(config, overlay)["cosmo_val"]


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


@contextmanager
def catalogue_entry(args, stars=None, masks=None, footprint=None):
    """``(catalogue config, scratch directory)``: the repository's entry
    of :func:`version` reading the recipe's products.

    ``stars`` is the star catalogue ρ and τ read, ``masks`` the directory of
    structural masks its ``mask_config`` takes sky maps from, and ``footprint``
    the tomographic footprint. Each is a fetch manifest or a path.
    """
    cat_config = Path(args.cat_config)
    config = copy.deepcopy(yaml.safe_load(cat_config.read_text()))
    name = version(args)
    entry = astra_options.deep_merge(config[name], entry_settings(args))
    config[name] = entry
    with (
        bundle.reading(args.catalogue) as catalogue,
        # CosmologyValidation holds its leakage log open; on NFS a deleted open file
        # leaves a placeholder that keeps the directory from being removed.
        tempfile.TemporaryDirectory(
            prefix="cosmo-val-", ignore_cleanup_errors=True
        ) as tmp,
    ):
        tmp = Path(tmp)
        entry["subdir"] = str(Path(catalogue) / "catalogs")
        entry["shear"]["path"] = str(Path(catalogue) / "catalogs" / "calibrated")
        entry["shear"]["redshift_path"] = str(Path(args.nz).resolve())
        entry["blind"] = str(fetch.product(args.blind))
        if stars is not None:
            entry["psf"]["path"] = str(fetch.product(stars))
        if masks is not None:
            mask_config = yaml.safe_load(
                (cat_config.parent / entry["psf"]["mask_config"]).read_text()
            )
            root = Path(fetch.product(masks))
            mask_config["maps"] = {
                column: str(root / Path(source).name)
                for column, source in mask_config["maps"].items()
            }
            entry["psf"]["mask_config"] = str(tmp / "mask.yaml")
            (tmp / "mask.yaml").write_text(yaml.safe_dump(mask_config))
        if footprint is not None:
            entry["cov_th"] = {"tomo": {"mask": str(Path(footprint).resolve())}}
        path = tmp / "cat_config.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        yield path, tmp
