"""What the suite's command lines share: products in, a catalogue entry out.

A Lightcone recipe hands a command the files it declared: the tomographic
sample, its n(z), the blind, the star catalogue. The measurement functions
read a catalogue-config entry. :func:`catalogue_entry` writes the repository's
entry with its paths replaced by the recipe's products, so both runners call
the same function. :func:`suite` gives the settings the same way: the workflow
config's ``cosmo_val`` block with the selected ASTRA options laid over it.
"""

import copy
import tempfile
from contextlib import contextmanager
from pathlib import Path

import yaml

from .. import astra_options, blinding, bundle, fetch


def add_catalogue_arguments(parser):
    """The catalogue-config entry and the products that replace its paths."""
    parser.add_argument(
        "version",
        help="the catalogue-config entry, e.g. SP_v2.0.1, or 'auto' from --options",
    )
    parser.add_argument("--catalogue", required=True, help="release directory or .tar")
    parser.add_argument("--nz", required=True, help="the n(z) file of its bins")
    parser.add_argument("--blind", required=True, help="fetch manifest or path")
    parser.add_argument("--tomo", action="store_true", help="every tomographic bin")
    parser.add_argument(
        "--cat-config", default=str(blinding.REPO_CAT_CONFIG), help="catalogue config"
    )


def add_settings_arguments(parser, *, options_required=True):
    """The workflow config and the ASTRA options laid over it."""
    parser.add_argument("--config", help="the workflow config")
    parser.add_argument(
        "--options",
        action="append",
        required=options_required,
        default=[] if not options_required else None,
        help="an options.yaml (repeat)",
    )
    parser.add_argument(
        "--select",
        action="append",
        default=[],
        metavar="DECISION=OPTION",
        help="a decision's selected option (repeat)",
    )


def overlay(args):
    """The merged option dictionary from ``--options`` and ``--select``."""
    options = getattr(args, "options", None) or []
    if not options:
        return {}
    selected = dict(item.split("=", 1) for item in getattr(args, "select", ()))
    return astra_options.settings(options, selected)


def version(args):
    """Resolve the catalogue version (``SP_v2.0.x``), supporting ``auto``."""
    if args.version != "auto":
        return args.version
    resolved = overlay(args).get("version")
    if not resolved:
        raise ValueError("version 'auto' requires --options resolving 'version'")
    return resolved


def suite(args):
    """The ``cosmo_val`` settings the arguments of :func:`add_settings_arguments` give."""
    selected = dict(item.split("=", 1) for item in args.select)
    return suite_settings(args.config, args.options, selected)


def suite_settings(config_path, options_path, selected):
    """The ``cosmo_val`` block of the workflow config at ``config_path`` (or
    resolved via ``cosmo_val_config`` in ``options_path``) with the settings
    ``options_path`` gives the ``selected`` options laid over it."""
    over = astra_options.settings(options_path, selected) if options_path else {}
    if not config_path and "cosmo_val_config" in over:
        config_path = astra_options.REPO_ROOT / over["cosmo_val_config"]
    config = yaml.safe_load(Path(config_path).read_text()) if config_path else {}
    return astra_options.deep_merge(config, over).get("cosmo_val", {})


@contextmanager
def catalogue_entry(
    args, stars=None, masks=None, footprint=None, footprint_full=None
):
    """``(catalogue config, scratch directory)``: the repository's entry
    ``version(args)`` reading the recipe's products.

    ``stars`` is the star catalogue ρ and τ read, ``masks`` the directory of
    structural masks its ``mask_config`` takes sky maps from, ``footprint``
    the tomographic footprint and ``footprint_full`` the full footprint. Each
    is a fetch manifest or a path. Any ``psf`` overrides resolved from
    ``--options``/``--select`` are applied to ``entry["psf"]``.
    """
    cat_config = Path(args.cat_config)
    config = copy.deepcopy(yaml.safe_load(cat_config.read_text()))
    ver = version(args)
    entry = config[ver]
    over = overlay(args)
    if "psf" in over and isinstance(entry.get("psf"), dict):
        for key, val in over["psf"].items():
            if val is None:
                entry["psf"].pop(key, None)
            else:
                entry["psf"][key] = val
    with (
        bundle.reading(args.catalogue) as catalogue,
        tempfile.TemporaryDirectory(prefix="cosmo-val-") as tmp,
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
        if footprint_full is not None:
            entry["mask"] = str(Path(footprint_full).resolve())
        if footprint is not None:
            entry.setdefault("cov_th", {})["tomo"] = {
                "mask": str(Path(footprint).resolve())
            }
        path = tmp / "cat_config.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        yield path, tmp
