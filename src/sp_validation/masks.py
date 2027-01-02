"""SPATIAL MASKS.

This module implements the healsparse-backed ``Mask`` class and the
spatial-masking helpers (config-driven mask construction, mask statistics,
correlation/confusion matrices) used when building catalogues.

:Author: Martin Kilbinger
"""

import os
import pwd
import subprocess
from pathlib import Path

import healsparse as hsp
import hpgeom
import numpy as np
from astropy.io import fits
from scipy import stats

from . import ccds, circles, polygons, seen_only_in_r

_KIND_ALIASES = {"smaller_equal": "less_equal"}

REMOTE_SCHEMES = ("arc:", "vos:")

_KIND_OPS = {
    "equal": lambda a, v: a == v,
    "not_equal": lambda a, v: a != v,
    "greater": lambda a, v: a > v,
    "greater_equal": lambda a, v: a >= v,
    "less": lambda a, v: a < v,
    "less_equal": lambda a, v: a <= v,
    "range": lambda a, v: (a >= v[0]) & (a <= v[1]),
}


def apply_condition(array, kind, value, ignore_bits=0):
    """Apply Condition.

    Evaluate one mask condition (``kind``/``value``, as specified in mask
    config YAML files) against an array and return a boolean mask. Single
    shared grammar for the object-selection ``Mask`` class and the
    cosmo_inference footprint builder (see issue #181).

    Parameters
    ----------
    array : numpy.ndarray
        input data
    kind : str
        operation type, one of "equal", "not_equal", "greater",
        "greater_equal", "less", "less_equal" (alias "smaller_equal"),
        "range"
    value : float or list
        value(s) to be used in mask operation; two-element list for "range"

    ignore_bits : int, optional
        Bits to clear before comparison; requires an integer array.

    Returns
    -------
    numpy.ndarray
        boolean mask

    """
    kind = _KIND_ALIASES.get(kind, kind)
    if kind not in _KIND_OPS:
        raise ValueError(f"Unknown mask condition kind: {kind!r}")
    if ignore_bits:
        array = np.asarray(array)
        if not np.issubdtype(array.dtype, np.integer):
            raise ValueError("ignore_bits requires an integer array")
        array = array & np.bitwise_not(np.array(ignore_bits, dtype=array.dtype))
    return _KIND_OPS[kind](array, value)


def map_path(source):
    """Return a local path to the sky map ``source`` names.

    ``source`` is a path, or an ``arc:``/``vos:`` URL on CANFAR. A URL is
    fetched once with ``vcp`` into the mask cache, ``$SP_VALIDATION_MASK_CACHE``
    or ``~/.cache/sp_validation/masks``, mirroring its remote path, and read
    from there afterwards.
    """
    source = str(source)
    if not source.startswith(REMOTE_SCHEMES):
        return source
    rel = source.split(":", 1)[1].lstrip("/")
    env_cache = os.environ.get("SP_VALIDATION_MASK_CACHE")
    cache = Path(env_cache) if env_cache else (Path.home() / ".cache/sp_validation/masks")
    local = cache / rel
    if not local.exists() and not env_cache:
        # Snakemake passes ``--home <workdir>`` to apptainer, hiding ``~/.cache``.
        try:
            pw = pwd.getpwuid(os.getuid())
            for base in (Path(pw.pw_dir), Path("/home") / pw.pw_name):
                cand = base / ".cache/sp_validation/masks" / rel
                if cand.exists():
                    return str(cand)
        except KeyError:
            pass
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        part = local.with_name(f"{local.name}.part{os.getpid()}")
        subprocess.run(["vcp", source, str(part)], check=True)
        os.replace(part, local)
    return str(local)


def on_map(source, ra, dec):
    """Whether the boolean sky map ``source`` names (see :func:`map_path`) masks
    each position. Only the parts of the map that hold them are read."""
    path = map_path(source)
    cover = hsp.HealSparseCoverage.read(path)
    pixels = np.unique(hpgeom.angle_to_pixel(cover.nside_coverage, ra, dec))
    pixels = pixels[cover.coverage_mask[pixels]]
    if not len(pixels):
        return np.zeros(len(ra), bool)
    sky = hsp.HealSparseMap.read(path, pixels=pixels)
    return sky.get_values_pos(ra, dec, lonlat=True).astype(bool)


class MapColumns:
    """A catalogue whose missing columns are read from sky maps.

    ``maps`` takes a column name to a boolean healsparse map (True = masked).
    A column the catalogue has is read from the catalogue; a column it lacks
    is the map's value at each object's ``ra_col``/``dec_col``. So one cut,
    e.g. ``MASK_8_Manual equal False``, masks galaxies from their column and
    stars, whose catalogue has no mask columns, from the map.
    """

    def __init__(self, cat, maps, ra_col="RA", dec_col="Dec"):
        self._cat = cat
        self._maps = maps
        self._ra_col = ra_col
        self._dec_col = dec_col

    def __len__(self):
        return len(self._cat)

    def __getitem__(self, col):
        if col not in self._maps:
            return self._cat[col]
        try:
            return self._cat[col]
        except (KeyError, ValueError):
            ra, dec = (np.asarray(self._cat[c]) for c in (self._ra_col, self._dec_col))
            return on_map(self._maps[col], ra, dec)


class CCDColumns:
    """A catalogue whose missing columns say which rows lie on listed CCDs.

    ``lists`` takes a column name to a CCD list (:mod:`sp_validation.ccds`).
    A column the catalogue lacks is True for each row on a listed CCD: a star
    on one, or an object with a used epoch on one. So one cut, e.g.
    ``MASK_PSF_CCD equal False``, drops galaxies and stars alike.
    """

    def __init__(self, cat, lists):
        self._cat = cat
        self._lists = lists

    def __len__(self):
        return len(self._cat)

    def __getitem__(self, col):
        if col not in self._lists:
            return self._cat[col]
        try:
            return self._cat[col]
        except (KeyError, ValueError):
            return ccds.on_list(self._cat, ccds.read(self._lists[col]))


class CircleColumns:
    """A catalogue whose missing columns say which rows fall in listed sky circles.

    ``lists`` takes a column name to a circle list (:mod:`sp_validation.circles`).
    A column the catalogue has is read from the catalogue; a column it lacks is
    True for each row inside a listed circle at ``ra_col``/``dec_col``.
    """

    def __init__(self, cat, lists, ra_col="RA", dec_col="Dec"):
        self._cat = cat
        self._lists = lists
        self._ra_col = ra_col
        self._dec_col = dec_col

    def __len__(self):
        return len(self._cat)

    def __getitem__(self, col):
        if col not in self._lists:
            return self._cat[col]
        try:
            return self._cat[col]
        except (KeyError, ValueError):
            return circles.inside(
                self._cat[self._ra_col],
                self._cat[self._dec_col],
                circles.read(self._lists[col]),
            )


class PolygonColumns:
    """A catalogue whose missing columns say which rows fall in listed sky polygons.

    ``lists`` takes a column name to a polygon list (:mod:`sp_validation.polygons`).
    A column the catalogue has is read from the catalogue; a column it lacks is
    True for each row inside a listed polygon at ``ra_col``/``dec_col``.
    """

    def __init__(self, cat, lists, ra_col="RA", dec_col="Dec"):
        self._cat = cat
        self._lists = lists
        self._ra_col = ra_col
        self._dec_col = dec_col

    def __len__(self):
        return len(self._cat)

    def __getitem__(self, col):
        if col not in self._lists:
            return self._cat[col]
        try:
            return self._cat[col]
        except (KeyError, ValueError):
            return polygons.inside(
                self._cat[self._ra_col],
                self._cat[self._dec_col],
                polygons.read(self._lists[col]),
            )


class OnlyInRColumn:
    """A catalogue with the column ``SEEN_ONLY_IN_R``, made from its
    photometry (:mod:`sp_validation.seen_only_in_r`)."""

    def __init__(self, cat):
        self._cat = cat

    def __len__(self):
        return len(self._cat)

    def __getitem__(self, col):
        if col == seen_only_in_r.COLUMN:
            return seen_only_in_r.flag(self._cat)
        return self._cat[col]


def correlation_matrix(masks, confidence_level=0.9):
    n_key = len(masks)
    print(n_key)

    cm = np.empty((n_key, n_key))
    r_val = np.zeros_like(cm)
    r_cl = np.empty((n_key, n_key, 2))

    for idx, mask_idx in enumerate(masks):
        for jdx, mask_jdx in enumerate(masks):
            res = stats.pearsonr(mask_idx._mask, mask_jdx._mask)
            r_val[idx][jdx] = res.statistic
            r_cl[idx][jdx] = res.confidence_interval(confidence_level=confidence_level)

    return r_val, r_cl


def confusion_matrix(prediction, observation):
    result = {}

    result["true_pos"] = sum(prediction & observation)
    result["true_neg"] = sum(np.logical_not(prediction) & np.logical_not(observation))
    result["false_neg"] = sum(prediction & np.logical_not(observation))
    result["false_pos"] = sum(np.logical_not(prediction) & observation)
    result["false_pos_rate"] = result["false_pos"] / (
        result["false_pos"] + result["true_neg"]
    )
    result["false_neg_rate"] = result["false_neg"] / (
        result["false_neg"] + result["true_pos"]
    )
    result["sensitivity"] = result["true_pos"] / (
        result["true_pos"] + result["false_neg"]
    )
    result["specificity"] = result["true_neg"] / (
        result["true_neg"] + result["false_pos"]
    )

    cm = np.zeros((2, 2))
    cm[0][0] = result["true_pos"]
    cm[1][1] = result["true_neg"]
    cm[0][1] = result["false_neg"]
    cm[1][0] = result["false_pos"]
    cmn = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
    result["cmn"] = cmn

    return result


class Mask:
    """Mask.

    Class to handle masking of catalogues.

    Parameters
    ----------
    col_name : str
        name of column to use for mask
    label : str
        mask label
    kind : str
        operation type; see :func:`apply_condition` for the allowed values,
        plus "not_equal_2bands", which keeps objects whose value differs
        from ``value`` in ``col_name`` *or* ``col_name2`` (two-band OR), and
        "covered_2bands", which keeps objects that have one band both
        measured and inside that band's footprint (see :meth:`apply`)
    value : float or list
        value(s) to be used in mask operation
    col_name2 : str, optional
        name of second column; required for kinds "not_equal_2bands" and
        "covered_2bands"
    mag_col, mag_col2 : str, optional
        magnitude columns belonging to ``col_name`` and ``col_name2``;
        required for (and only used by) kind "covered_2bands"
    dat : numpy.ndarray, optional
        input data, default is `None`; apply mask if given
    verbose : bool, optional
        verbose output if ``True``; default is ``False``
    ignore_bits : int, optional
        Bits to clear before evaluating the condition.

    """

    def __init__(
        self,
        col_name,
        label,
        kind=None,
        value=0,
        col_name2=None,
        mag_col=None,
        mag_col2=None,
        dat=None,
        verbose=False,
        ignore_bits=0,
    ):
        self._ignore_bits = ignore_bits
        self._col_name = col_name
        self._label = label
        self._value = value
        self._kind = kind
        if kind == "not_equal_2bands" and col_name2 is None:
            raise ValueError("kind 'not_equal_2bands' requires col_name2")
        if kind == "covered_2bands" and None in (col_name2, mag_col, mag_col2):
            raise ValueError(
                "kind 'covered_2bands' requires col_name2, mag_col and mag_col2"
            )
        self._col_name2 = col_name2
        self._mag_col = mag_col
        self._mag_col2 = mag_col2
        self._num_ok = None
        self._verbose = verbose

        if self._verbose:
            print("Initialising mask:", self)

        if dat is not None:
            self.apply(dat)

    def __repr__(self):
        return (
            f"Mask(col_name={self._col_name}, label={self._label}, kind={self._kind},"
            + f" value={self._value})"
        )

    @classmethod
    def from_list(cls, masks, label="combined", verbose=False):
        if verbose:
            print(f"Combining {len(masks)} masks")

        my_mask = cls(label, label, kind="combined", value=None)

        my_mask._mask = np.logical_and.reduce([m._mask for m in masks])

        return my_mask

    def _band_measured_and_covered(self, dat, bit_col, mag_col):
        """One band: magnitude present, and the footprint bit says covered.

        The bit is set where the band has no imaging, so a covered position
        has it ``False``.
        """
        measured = apply_condition(
            dat[mag_col], "not_equal", self._value, self._ignore_bits
        )
        return measured & ~np.asarray(dat[bit_col], dtype=bool)

    def apply(self, dat):
        if self._kind == "not_equal_2bands":
            self._mask = apply_condition(
                dat[self._col_name], "not_equal", self._value, self._ignore_bits
            ) | apply_condition(
                dat[self._col_name2], "not_equal", self._value, self._ignore_bits
            )
        elif self._kind == "covered_2bands":
            # Each footprint bit is paired with its own band's magnitude so
            # objects outside the overlap of the two surveys are kept whenever
            # at least one band is both measured and covered.
            self._mask = self._band_measured_and_covered(
                dat, self._col_name, self._mag_col
            ) | self._band_measured_and_covered(dat, self._col_name2, self._mag_col2)
        else:
            self._mask = apply_condition(
                dat[self._col_name], self._kind, self._value, self._ignore_bits
            )

    def to_bool(self, hsp_mask):
        if self._verbose:
            print("to_bool: get valid pixels")
        valid_pixels = hsp_mask.valid_pixels

        # Abuse of col_name
        self._col_name = valid_pixels

        if self._verbose:
            print("to_bool: apply mask")
        self.apply(hsp_mask)
        mask_bool = hsp.HealSparseMap.make_empty(
            hsp_mask.nside_coverage,
            hsp_mask.nside_sparse,
            dtype="bool",
        )
        mask_bool[valid_pixels] = self._mask
        return mask_bool

    @classmethod
    def print_strings(cls, coln, lab, num, fnum, f_out=None):
        msg = f"{coln:30s} {lab:30s} {num:10s} {fnum:10s}"
        print(msg)
        if f_out:
            print(msg, file=f_out)

    def print_stats(self, num_obj, f_out=None):
        if self._num_ok is None:
            self._num_ok = sum(self._mask)

        si = f"{self._num_ok:10d}"
        sf = f"{self._num_ok / num_obj:10.2%}"
        self.print_strings(self._col_name, self._label, si, sf, f_out=f_out)

    def get_sign(self, latex=False):
        sign = None
        if self._kind == "equal":
            sign = "$=$" if latex else "="
        elif self._kind == "not_equal":
            sign = r"$\ne$" if latex else "!="
        elif self._kind == "greater_equal":
            sign = r"$\geq$" if latex else ">="
        elif self._kind in ("smaller_equal", "less_equal", "range"):
            sign = r"$\leq$" if latex else "<="
        elif self._kind == "greater":
            sign = ">"
        elif self._kind == "less":
            sign = "<"
        return sign

    def print_condition(self, f_out, latex=False):
        if self._value is None:
            return ""

        sign = self.get_sign(latex=latex)

        name = self._label if latex else self._col_name
        if self._ignore_bits:
            name = f"({name} & ~{self._ignore_bits})"

        if sign is not None and self._kind != "range":
            print(f"{name} {sign} {self._value}", file=f_out)

        if self._kind == "not_equal_2bands":
            print(
                f"{name} != {self._value} or {self._col_name2} != {self._value}",
                file=f_out,
            )

        if self._kind == "covered_2bands":
            print(
                f"({self._mag_col} != {self._value} and {name} = False)"
                f" or ({self._mag_col2} != {self._value}"
                f" and {self._col_name2} = False)",
                file=f_out,
            )

        if self._kind == "range":
            print(f"{self._value[0]} {sign} {name} {sign} {self._value[1]}", file=f_out)

    def print_summary(self, f_out):
        print(f"[{self._label}]\t\t\t", file=f_out, end="")
        self.print_condition(f_out)

    def create_descr(self):
        """Create Descr.

        Create description of mask for later use in output file header.

        Returns
        -------
        str
            description

        """
        sign = self.get_sign()
        descr = f"{sign}{self._value}" if sign is not None else str(self._kind)
        if self._ignore_bits and sign is not None:
            descr = f"({self._col_name} & ~{self._ignore_bits}) {sign} {self._value}"
        if self._kind == "range":
            name = self._col_name
            if self._ignore_bits:
                name = f"({name} & ~{self._ignore_bits})"
            descr = f"{self._value[0]}<={name}<={self._value[1]}"
        if self._kind == "not_equal_2bands":
            descr = f"!={self._value} in {self._col_name} or {self._col_name2}"
        if self._kind == "covered_2bands":
            descr = (
                f"{self._mag_col}!={self._value} and {self._col_name}=False, or "
                f"{self._mag_col2}!={self._value} and {self._col_name2}=False"
            )
        self._descr = descr

        # Create description for FITS header

    def add_summary_to_FITS_header(self, header):
        header_new = fits.Header()

        self.create_descr()

        header_new[self._col_name] = (self._descr, self._label)

        header.update(header_new)


def print_mask_stats(num_obj, masks, mask_combined):
    """Print Mask Stats.

    Print mask statistics.

    Parameters
    ----------
    num_obj

    """
    Mask.print_strings("flag", "label", f"{'num_ok':>10}", f"{'num_ok[%]':>10}")
    for my_mask in masks:
        my_mask.print_stats(num_obj)

    mask_combined.print_stats(num_obj)


def catalogue_cuts(config):
    """Return the catalogue cuts of a mask config: its ``dat`` list.

    Every cut names a column of the one v2-grammar table
    ``CalibrateCat.read_cat`` returns, mask columns included.

    Raises
    ------
    ValueError
        if the config also has a ``dat_ext`` list, whose cuts would otherwise
        be silently dropped
    """
    if "dat_ext" in config:
        names = [cut.get("col_name") for cut in config["dat_ext"] or []]
        raise ValueError(
            f"mask config has a 'dat_ext' cut list {names}, which is not read:"
            + " move its entries into 'dat', renaming the mask columns"
            + " {b}_{label} to MASK_{b}_{label} (e.g. 4_Stars -> MASK_4_Stars;"
            + " see sp_validation.grammar.MASK_LABELS)"
        )
    return config.get("dat") or []


def without_cut(config, column):
    """A copy of mask config ``config`` without its cut on ``column`` and
    without any CCD, circle, or polygon list that column reads."""
    out = dict(config, dat=[c for c in config["dat"] if c["col_name"] != column])
    out["ccds"] = {k: v for k, v in (config.get("ccds") or {}).items() if k != column}
    if config.get("circles"):
        out["circles"] = {
            k: v for k, v in config["circles"].items() if k != column
        }
    if config.get("polygons"):
        out["polygons"] = {
            k: v for k, v in config["polygons"].items() if k != column
        }
    return out


def get_masks_from_config(
    config, dat, masks_to_apply=None, verbose=False, ra_col="RA", dec_col="Dec"
):
    """Get Masks From Config.

    Return the masks of the config's ``dat`` cut list (``catalogue_cuts``),
    evaluated on ``dat``. A cut on a column ``dat`` lacks reads it from the
    config's ``maps`` (column name -> healsparse map path or ``arc:``/``vos:``
    URL), at ``dat``'s ``ra_col``/``dec_col`` (see :class:`MapColumns`), or
    from its ``ccds`` (column name -> CCD list, see :class:`CCDColumns`).
    ``SEEN_ONLY_IN_R`` is made from the photometry (:class:`OnlyInRColumn`).

    Parameters
    ----------
    config : dict
        config information
    dat : numpy.ndarray or grammar.V2View
        input catalogue, in the v2 column grammar (e.g. from
        ``CalibrateCat.read_cat``)
    masks_to_apply: list, optional
        masks to apply exclusively; if `None` (default), use all masks
    verbose : bool, optional
        verbose output if ``True``; default is ``False``
    ra_col, dec_col : str, optional
        position columns for map lookups; default ``RA``, ``Dec``

    Returns
    -------
    list
        list of masks
    dict
        list of indices for given mask column name (label)

    """
    if any(c["col_name"] == seen_only_in_r.COLUMN for c in catalogue_cuts(config)):
        dat = OnlyInRColumn(dat)
    if config.get("maps"):
        dat = MapColumns(dat, config["maps"], ra_col=ra_col, dec_col=dec_col)
    if config.get("ccds"):
        dat = CCDColumns(dat, config["ccds"])
    if config.get("circles"):
        dat = CircleColumns(dat, config["circles"], ra_col=ra_col, dec_col=dec_col)
    if config.get("polygons"):
        dat = PolygonColumns(dat, config["polygons"], ra_col=ra_col, dec_col=dec_col)

    # List to store all mask objects
    masks = []

    # Dict to associate labels with index in mask list
    labels = {}

    for mask_params in catalogue_cuts(config):
        if masks_to_apply is not None and mask_params["col_name"] not in masks_to_apply:
            if verbose:
                print(f"Skipping mask {mask_params['col_name']}")
            continue

        # Ensure 'range' kind has exactly two values
        value = mask_params["value"]
        if mask_params["kind"] == "range" and (
            not isinstance(value, list) or len(value) != 2
        ):
            raise ValueError(f"Range kind requires a list of two values, got {value}")

        # Create mask instance and append to list
        my_mask = Mask(**mask_params, dat=dat, verbose=verbose)
        labels[my_mask._col_name] = len(masks)
        masks.append(my_mask)

    return masks, labels


def catalogue_selection(config, dat, cuts=None, ra_col="RA", dec_col="Dec"):
    """Return the objects of ``dat`` that pass a mask config's cuts.

    The one place a mask config is evaluated on a catalogue, galaxies and PSF
    stars alike: the AND of :func:`get_masks_from_config`'s masks.

    Parameters
    ----------
    config : dict
        mask config (``dat`` cut list, optional ``maps`` and ``ccds``)
    dat : mapping
        catalogue, indexable by column name
    cuts : list of str, optional
        column names of the cuts to apply; default all
    ra_col, dec_col : str, optional
        position columns for map lookups

    Returns
    -------
    numpy.ndarray
        boolean, True for objects kept
    """
    masks, _ = get_masks_from_config(
        config, dat, masks_to_apply=cuts, ra_col=ra_col, dec_col=dec_col
    )
    keep = np.ones(len(dat), dtype=bool)
    for my_mask in masks:
        keep &= np.asarray(my_mask._mask, dtype=bool)
    return keep
