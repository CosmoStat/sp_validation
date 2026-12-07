"""CATALOG BUILDERS.

Catalogue construction pipeline — the runner classes that create, mask, and
calibrate joint comprehensive catalogues, plus the ``run_*`` entry-point
functions. Built on the catalogue data layer in ``catalog`` (imported here as
``sp_cat``), which supplies the read/write/column-access/matching primitives.

:Author: Martin Kilbinger
"""

import datetime
import os
from importlib.metadata import version

import numpy as np
import yaml
from cs_util import args as cs_args
from cs_util import logging

# Spatial-masking primitives now live in ``masks``; re-exported here so external
# code using ``from sp_validation import catalog_builders as sp_joint`` keeps
# resolving ``sp_joint.Mask``, ``sp_joint.get_masks_from_config``, etc.
from sp_validation.masks import (
    Mask,
    confusion_matrix,
    correlation_matrix,
    get_masks_from_config,
    print_mask_stats,
)

from . import calibration, format
from . import io as sp_io

# Names re-exported for external code that resolves them off this module.
__all__ = [
    "Mask",
    "get_masks_from_config",
    "print_mask_stats",
    "correlation_matrix",
    "confusion_matrix",
]


class BaseCat(object):
    """Base_Cat.

    Basic catalogue class.

    """

    def __init__(self):
        pass

    def set_params_from_command_line(self, args):
        """Set Params From Command Line.

        Only use when calling using python from command line.
        Does not work from ipython or jupyter.

        """
        # Read command line options (parses sys.argv; may exit on --help)
        cs_args.parse_options(
            self._params,
            self._short_options,
            self._types,
            self._help_strings,
        )

        # Save calling command
        logging.log_command(args)

    def read_config_set_params(self, fpath):
        """Read Config Set Params.

        Read configuration file and sets class parameters.

        Parameters
        ----------
        fpath : str
            inpput file path

        Returns
        -------
        dict
            configuration

        """
        # Load YAML configuration file.
        with open(fpath, "r") as f:
            config = yaml.safe_load(f)
        # Read general parameters from configuration and remove
        if "params" in config:
            params = config.pop("params")

            # Copy parameters to object
            for key in params:
                self._params[key] = params[key]

        return config

    def read_cat(self, load_into_memory=False):
        """Read Cat.

        Read the input catalogue (``input_path``) as one table in the v2
        column grammar, through ``sp_validation.io.Catalogue``, which detects
        the container. A comprehensive HDF5 catalogue's ``data`` and, when
        present, ``data_ext`` datasets are joined column-wise, so mask
        columns read the same whether they sit in ``data`` (ShapePipe v2) or
        in ``data_ext`` (post-processed v1). The optional ``column_map``
        parameter renames a catalogue in another naming convention.

        Parameters
        ----------
        load_into_memory: bool, optional
            read the data into memory (potentially slow) if ``True``;
            otherwise return a lazy table, valid until ``close_cat``.
            Default is ``False``

        Returns
        -------
        numpy.ndarray or grammar.V2View
            catalogue data

        """
        fpath = self._params["input_path"]
        verbose = self._params["verbose"]

        if verbose:
            print(f"Reading catalogue {fpath}...")
        self._catalogue = sp_io.Catalogue(
            fpath, column_map=self._params.get("column_map")
        )
        if load_into_memory:
            dat = self._catalogue.read(verbose=verbose)
            self.close_cat()
        else:
            dat = self._catalogue.table()

        if verbose:
            print(
                f"Found {len(dat)} (~{format.millify(len(dat))}) objects"
                + " in catalogue"
            )

        return dat

    def write_hdf5_header(self, hd5file):
        """Write HDF5 Header.

        Write basic header information to HDF5 file.

        Parameters
        ----------
        hd5file : h5py.File
            input HDF5 file

        """
        author = os.getenv("USER", "unknown")
        software_name = "sp_validation"
        software_version = version(software_name)
        date = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        hd5file.attrs["author"] = author
        hd5file.attrs["softname"] = software_name
        hd5file.attrs["softver"] = software_version
        hd5file.attrs["date"] = date

    def close_cat(self):
        """Close Cat.

        Close the catalogue file ``read_cat`` opened.

        """
        self._catalogue.close()


def compute_PSF_leakage(cat_gal, e, dat, index, num_bins=20, weight_type="des"):
    """Per-object PSF leakage of calibrated shapes ``e`` of rows ``index``.

    Adds ``e1``, ``e2``, ``e1_PSF`` and ``e2_PSF`` to ``cat_gal``, which holds
    the selected galaxies' ``w_<weight_type>``, ``snr`` and NGMIX sizes, and
    returns ``(alpha_1, alpha_2)``, or ``(-99, -99)`` when the fit fails.
    """
    cat_gal["e1"], cat_gal["e2"] = e
    for key in ("e1_PSF", "e2_PSF"):
        cat_gal[key] = np.asarray(dat[key])[index]
    try:
        return calibration.get_alpha_leakage_per_object(cat_gal, num_bins, weight_type)
    except Exception:
        return -99, -99
