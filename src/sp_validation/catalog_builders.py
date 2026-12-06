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

import h5py
import healsparse as hsp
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

from . import calibration, format, grammar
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

    def get_header(self, path=None):
        """Get Header.

        Return header of hd5 file.

        Parameters
        ----------
        path : str, optional
            input path; if not ``None`` (default) use `output_path` of
            self._params dict

        Returns
        -------
        dict
            header

        """
        if path is None:
            path = self._params["output_path"]

        with h5py.File(path, "r") as f:
            header = dict(f.attrs)
        return header

    def close_cat(self):
        """Close Cat.

        Close the catalogue file ``read_cat`` opened.

        """
        self._catalogue.close()


class ApplyHspMasks(BaseCat):
    """Apply Hsp Masks."""

    def __init__(self):
        # Set default parameters
        self.params_default()

    @classmethod
    def get_mask_col_name(cls, bit):
        """Get Mask Col Name.

        Return column name of mask corresponding to input bit:
        ``MASK_{bit}_{label}`` (``grammar.mask_column``).

        Parameters
        ----------
        bit : int
            input bit

        Returns
        -------
        str
            column name

        """
        return grammar.mask_column(bit)

    def params_default(self):
        """Params Default.

        Set default parameter values.

        """
        self._params = {
            "input_path": None,
            "output_path": "output.hdf5",
            "mask_dir": ".",
            "nside": 131072,
            "file_base": "mask_r_",
            "bits": 1,
            "aux_mask_files": None,
            "aux_mask_labels": None,
            "verbose": False,
        }
        self._short_options = {
            "input_path": "-i",
            "output_path": "-o",
            "mask_dir": "-d",
            "nside": "-n",
            "file_base": "-f",
            "bits": "-b",
        }
        self._types = {
            "nside": "int",
            "bits": "int",
        }
        self._help_strings = {
            "input_path": "path of input hdf5 catalogue, default={}",
            "output_path": "path of output hdf5 catalogue, default={}",
            "mask_dir": "directory with mask files, default={}",
            "nside": "healsparse resolution parameter, default={}",
            "file_base": "base name of mask files, default={}",
            "bits": "bits to apply, default={}",
            "aux_mask_files": "auxiliary mask files separated with '\\', defualt={}",
            "aux_mask_labels": "auxiliary mask column names separated with '\\'",
        }

    def check_params(self):
        """Check Params.

        Check whether parameter values are valid.

        Raises
        ------
        ValueError
            if a parameter value is not valid

        """
        if (self._params["aux_mask_files"] is None) != (
            self._params["aux_mask_labels"] is None
        ):
            raise ValueError("Both or none of the 'aux_mask_*' can be None")

    def update_params(self):
        """Update Params.

        Update and transform parameter values.

        """
        if self._params["aux_mask_files"] is not None:
            self._params["aux_mask_file_list"] = cs_args.my_string_split(
                self._params["aux_mask_files"],
                verbose=self._params["verbose"],
                stop=True,
                sep="\\",
            )
            self._params["aux_mask_num"] = len(self._params["aux_mask_file_list"])
            self._params["aux_mask_label_list"] = cs_args.my_string_split(
                self._params["aux_mask_labels"],
                verbose=self._params["verbose"],
                stop=True,
                num=self._params["aux_mask_num"],
                sep="\\",
            )
        else:
            self._params["aux_mask_file_list"] = []

        if "verbose" not in self._params:
            self._params["verbose"] = False

    def reverse_bit_list(self):
        """Reverse Bit List.

        Split bit-coded integer into bits.

        Parameters
        ----------
        bit : int
            Bit-coded integer

        Returns
        -------
        list
            List of bits

        """
        bit_list = []
        bits = self._params["bits"]
        while bits:
            lowest_bit = bits & -bits  # Extract lowest set bit
            bit_list.append(lowest_bit)
            bits -= lowest_bit  # Remove this bit from bit

        return bit_list

    def get_paths_bit_masks(self):
        """Get Paths Bit Masks.

        Return paths of bit-coded mask files.

        Returns
        -------
        dict
            Dictionary with bit as key and path as value.

        """
        paths = {}
        bit_list = self.reverse_bit_list()
        for bit in bit_list:
            paths[bit] = (
                f"{self._params['mask_dir']}/{self._params['file_base']}"
                + f"nside{self._params['nside']}_n{bit}.hsp"
            )
        return paths

    def get_mask(self, path):
        """Get Mask.

        Read from file and return healsparse mask.

        Parameters
        ----------
        path: str
            input path

        Returns
        -------
        hsp.HealSparseMap
            mask

        """
        if self._params["verbose"]:
            print(f"Reading mask file {path}...")
        return hsp.HealSparseMap.read(path)

    def apply_mask(self, ra, dec, hsp_mask, label):
        """Apply Mask.

        Apply mask to input coordinates.

        Parameters
        ----------
        hsp_mask : hsp.HealSparseMap
            input mask
        ra : numpy.ndarray
            input right ascension
        dec : numpy.ndarray
            input declination

        Returns
        -------
        numpy.ndarray
            mask values

        """
        if self._params["verbose"]:
            print(f"Applying mask {label}...")

        return hsp_mask.get_values_pos(ra, dec, lonlat=True)

    def get_masks(self, dat=None):
        """Get Masks.

        Returns per-object masks for all bits.

        Parameters
        ----------
        dat: numpy.ndarray, optional
            input data; if not given (default), data will be read from
            input file

        Returns
        -------
        dict
            masks

        """
        masks = {}

        # Get bit-coded mask file paths
        paths = self.get_paths_bit_masks()

        # Get coordinates from data
        if dat is None:
            dat = self.read_cat()
        if self._params["verbose"]:
            print("Reading coordinates from data...")
        ra = dat["RA"]
        dec = dat["Dec"]

        # Read healsparse files and apply masks to coordinate
        for bit in paths:
            hsp_mask = self.get_mask(paths[bit])

            label = self.get_mask_col_name(bit)
            masks[label] = self.apply_mask(ra, dec, hsp_mask, label)

        # Read auxiliary mask files"
        for idx, path in enumerate(self._params["aux_mask_file_list"]):
            hsp_mask = self.get_mask(path)
            label = self._params["aux_mask_label_list"][idx]
            masks[label] = self.apply_mask(ra, dec, hsp_mask, label)

        return masks

    def run(self):
        """Run.

        Main processing function.

        """
        obj = self

        # Check parameters
        obj.check_params()

        # Update parameters
        obj.update_params()

        # Read input data
        dat = obj.read_cat(load_into_memory=True)

        # Get masks
        masks = obj.get_masks(dat=dat)

        # Append masks to data
        dat_ext = obj.append_masks(dat, masks)

        # Write extended data to new HDF5 file
        obj.write_hdf5_file(dat_ext)

    def append_masks(self, dat, masks):
        """Append Masks.

        Add mask information as columns to data.

        Parameters
        ----------
        dat: numpy.ndarray
            input data
        masks: dict
            mask information

        Returns
        --------
        numpy.ndarray
            updated data

        """
        labels = [label for label in masks]
        dtypes = [masks[label].dtype for label in masks]

        # Create a structured dtype
        structured_dtype = np.dtype(
            [(label, dtype) for label, dtype in zip(labels, dtypes)]
        )

        new_data = np.zeros(dat.shape, dtype=structured_dtype)

        # Copy masks as new columns
        for label in masks:
            new_data[label] = masks[label]

        return new_data

    def write_hdf5_file(self, dat, dat_new=None, masks=None):
        """Write HDF5 File.

        Save data to a hdf5 file on disk.

        Parameters
        ----------
        dat : h5py dataset
            input dataset
        dat_new : h5py dataset, optional
            second dataset; unused if ``None``
        masks : list, optional
            masks, to be added to header information

        Returns
        -------
        """
        with h5py.File(self._params["output_path"], "w") as f:
            self.write_hdf5_header(f)

            dset = f.create_dataset(
                "data", shape=dat.shape, dtype=dat.dtype, chunks=True
            )
            if dat_new is not None:
                dset_new = f.create_dataset(
                    "data_ext",
                    shape=dat_new.shape,
                    dtype=dat_new.dtype,
                    chunks=True,
                )

            chunk_size = 10000
            nrow = dat.shape[0]

            for i in range(0, nrow, chunk_size):
                end = min(i + chunk_size, nrow)
                dset[i:end] = dat[i:end]  # Write chunk to dataset
                if dat_new is not None:
                    dset_new[i:end] = dat_new[i:end]  # Write chunk to dataset

            if masks is not None:
                # Adding mask descriptions to header
                dtype = np.dtype([("expr", "S20"), ("desc", "S20")])
                descr_arr = np.zeros(len(masks), dtype=dtype)
                for idx, mask in enumerate(masks):
                    descr_arr[idx] = (
                        mask._descr.encode("utf-8"),
                        mask._label.encode("utf-8"),
                    )
                f.create_dataset("applied_masks", data=descr_arr)

    def write_hdf5_header(self, hd5file):
        """Write HDF5 Header.

        Write header information to HDF5 file.

        Parameters
        ----------
        hd5file : h5py.File
            input HDF5 file

        """
        super().write_hdf5_header(hd5file)

        hd5file.attrs["hsp_nside"] = self._params["nside"]

        # Bit-mask file paths
        paths = self.get_paths_bit_masks()
        for bit in paths:
            hd5file.attrs[f"hsp_path_{bit}"] = paths[bit]

        # Auxiliary mask file paths
        if "aux_mask_file_list" in self._params:
            for idx, path in enumerate(self._params["aux_mask_file_list"]):
                label = self._params["aux_mask_label_list"][idx]
                hd5file.attrs[f"hsp_path_{label}"] = path


class ReadCat:
    def __init__(self):
        self.params_default()

    def params_default(self):
        """Params Default.

        Set default parameter values.

        """
        self._params = {
            "input": "input_cat.hdf5",
            "n_row": None,
            "verbose": False,
        }
        self.short_options = {
            "input": "-i",
            "n_row": "-n",
        }
        self._help_string = {
            "input": "input file, default={}",
            "n_row": "print first N_ROW rows only",
        }

    def run(self):
        pass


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


def run_apply_hsp_masks(*args):
    """Run Apply Healsparse Masks.

    Run class to apply healsparse masks.

    """
    obj = ApplyHspMasks()

    obj.set_params_from_command_line(args)

    obj.run()
