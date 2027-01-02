"""Metacalibration response, weights, additive bias and image-simulation bias.

The definitions are in ``docs/source/response_calibration.md``.

Every weight is ``w = u * W[cell]``: ``cell`` is the object's (S/N, size) cell
on the branch being averaged, ``W`` a :class:`Table` on those cells, and ``u``
a per-object factor, 1 or the inverse variance of that branch's measured
ellipticity. Every estimate is therefore a table contracted with per-cell,
``u``-weighted sums over the selected rows of each branch. :class:`Sums` holds
those sums per spatial group; they add over catalogue chunks and over groups,
so one object serves an in-memory catalogue, a catalogue read in chunks, the
delete-one-group jackknife (with the table fixed or refitted per deletion) and
the image-simulation multiplicative bias.

Typical use::

    cuts = Cuts.from_config(config["metacal"])
    edges = table_edges(cuts, config["metacal"]["des_num_bins"])
    sums = Sums.gather(
        (accumulate(chunk, cuts, edges, groups=tiles) for chunk, tiles in chunks),
        all_tiles,
    )
    table = fit_table(sums, min_count=3)
    result = estimate(sums, table)
    labels, deleted, covariance = jackknife(sums, refit(3))

No detection response is inferred from aligned metacal branches.
"""

from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import NamedTuple

import numpy as np
from astropy.io import fits
from numpy.lib.stride_tricks import sliding_window_view

from . import star_probability

ROOT = Path(__file__).resolve().parents[2]
BRANCHES = ("ns", "p1", "m1", "p2", "m2")
SUFFIX = dict(ns="NOSHEAR", p1="1P", m1="1M", p2="2P", m2="2M")
# Sheared branch pairs (+, -) of shear component j = 0, 1.
PAIRS = (("p1", "m1"), ("p2", "m2"))
# Estimates in covariance order; matrices flatten row-major.
ESTIMATES = ("shear", "selection", "total", "joint", "c_e", "c_g")
# Supported calibration response estimators: same-type joint (default) or split total.
RESPONSE_ESTIMATORS = ("joint", "total")
# The S/N of the cuts and of the table: the fitted flux over its error, or the
# fit's matched-filter S/N (columns NGMIX_SNR_<TYPE>). In a catalogue fitted in
# r and z together, the upper cut always reads the S/N of r alone
# (NGMIX_SNR_R_<TYPE>), gal_snr_min_band chooses which S/N the lower cut
# reads: r (default) or both bands (NGMIX_SNR_<TYPE>), and optional
# gal_snr_r_min requires NGMIX_SNR_R_<TYPE> >= gal_snr_r_min on each branch.
SNR_COLUMNS = ("FLUX/FLUX_ERR", "NGMIX_SNR")
SNR_MIN_BANDS = ("r", "both")


def _check_estimator(estimator):
    """Validate the calibration response estimator name."""
    if estimator not in RESPONSE_ESTIMATORS:
        raise ValueError(
            f"response estimator must be one of {RESPONSE_ESTIMATORS}, "
            f"got {estimator!r}"
        )
    return estimator


# Columns and selection


def joint_psf(rows, branch="ns", *, selection=None, weighting="snr2"):
    """Joint-fit PSF area (2 sigma^2, arcsec^2), g-band weight share, and z-fit flag.

    Computes the inverse-area mean ``1/A = sum(w_b / T_PSF_RECONV_b) / sum(w_b)``
    over the fitted bands among r, g and z on ``branch``.

    ``weighting`` selects the band weights ``w_b``:
    - ``"snr2"`` (default): ``w_b = NGMIX_SNR_{R,G,Z}_<TYPE>^2`` on ``branch``.
    - ``"ivar"``: shear-free ``w_b = NGMIX_IVAR_{R,G,Z}`` (band inverse variance,
      independent of metacal shear branch, eliminating the sheared-branch
      ``s_b^2`` selection-response coupling).

    Equals ``NGMIX_T_PSF_RECONV_<TYPE>`` exactly where only r is fitted or the
    multi-band columns are absent.

    Returns ``(area, g_share, z_fitted)``: float64 joint PSF area, float64 share
    of g in ``sum(w_b)`` (0 where g is not fitted), and bool flag for whether z
    is fitted on ``branch``.
    """
    if weighting not in ("snr2", "ivar"):
        raise ValueError(f"weighting must be 'snr2' or 'ivar', got {weighting!r}")
    suffix = SUFFIX[branch]
    names = rows.dtype.names if hasattr(rows, "dtype") else rows

    def get(col):
        arr = rows[col]
        return arr if selection is None else arr[selection]

    t_r = np.asarray(get(f"NGMIX_T_PSF_RECONV_{suffix}"), dtype=float)
    if weighting == "ivar":
        has_g = "NGMIX_T_PSF_RECONV_G" in names and "NGMIX_IVAR_G" in names
        has_z = "NGMIX_T_PSF_RECONV_Z" in names and "NGMIX_IVAR_Z" in names
        if not has_g and not has_z:
            return (
                t_r,
                np.zeros(len(t_r), dtype=float),
                np.zeros(len(t_r), dtype=bool),
            )
        if "NGMIX_IVAR_R" in names:
            iv_r = np.asarray(get("NGMIX_IVAR_R"), dtype=float)
            w_r = np.where(
                np.isfinite(iv_r) & (iv_r > 0) & np.isfinite(t_r) & (t_r > 0), iv_r, 0.0
            )
        else:
            w_r = np.zeros(len(t_r), dtype=float)
        if has_g:
            t_g = np.asarray(get("NGMIX_T_PSF_RECONV_G"), dtype=float)
            iv_g = np.asarray(get("NGMIX_IVAR_G"), dtype=float)
            w_g = np.where(
                np.isfinite(iv_g) & (iv_g > 0) & np.isfinite(t_g) & (t_g > 0), iv_g, 0.0
            )
        else:
            t_g = np.ones_like(t_r)
            w_g = np.zeros(len(t_r), dtype=float)
        if has_z:
            t_z = np.asarray(get("NGMIX_T_PSF_RECONV_Z"), dtype=float)
            iv_z = np.asarray(get("NGMIX_IVAR_Z"), dtype=float)
            w_z = np.where(
                np.isfinite(iv_z) & (iv_z > 0) & np.isfinite(t_z) & (t_z > 0), iv_z, 0.0
            )
        else:
            t_z = np.ones_like(t_r)
            w_z = np.zeros(len(t_r), dtype=float)
        w_tot = w_r + w_g + w_z
        only_r = ((w_g == 0) & (w_z == 0)) | (w_tot <= 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv_sum = (
                np.where(w_r > 0, w_r / np.where(w_r > 0, t_r, 1.0), 0.0)
                + np.where(w_g > 0, w_g / np.where(w_g > 0, t_g, 1.0), 0.0)
                + np.where(w_z > 0, w_z / np.where(w_z > 0, t_z, 1.0), 0.0)
            )
            area = np.where(only_r, t_r, w_tot / np.where(only_r, 1.0, inv_sum))
            g_share = np.divide(w_g, w_tot, out=np.zeros_like(t_r), where=w_g > 0)
        return area, g_share, w_z > 0
    has_g = "NGMIX_T_PSF_RECONV_G" in names and f"NGMIX_SNR_G_{suffix}" in names
    has_z = "NGMIX_T_PSF_RECONV_Z" in names and f"NGMIX_SNR_Z_{suffix}" in names
    for band, present in (("G", has_g), ("Z", has_z)):
        if present:
            continue
        for flag_col in (f"NGMIX_HSC_{band}_{suffix}", f"NGMIX_HSC_{band}_NOSHEAR"):
            if flag_col in names and np.any(get(flag_col)):
                raise ValueError(
                    f"Rows have {flag_col} set, but lack NGMIX_T_PSF_RECONV_{band} "
                    f"or NGMIX_SNR_{band}_{suffix} needed for the joint-fit PSF area."
                )
    if not has_g and not has_z:
        return (
            t_r,
            np.zeros(len(t_r), dtype=float),
            np.zeros(len(t_r), dtype=bool),
        )

    snr_r_col = (
        f"NGMIX_SNR_R_{suffix}"
        if f"NGMIX_SNR_R_{suffix}" in names
        else (f"NGMIX_SNR_{suffix}" if f"NGMIX_SNR_{suffix}" in names else None)
    )
    if snr_r_col is not None:
        s_r = np.asarray(get(snr_r_col), dtype=float)
        ok_r = np.isfinite(s_r) & np.isfinite(t_r) & (t_r > 0)
        s2_r = np.where(ok_r, s_r, 0.0) ** 2
    else:
        s2_r = np.zeros(len(t_r), dtype=float)

    if has_g:
        t_g = np.asarray(get("NGMIX_T_PSF_RECONV_G"), dtype=float)
        s_g = np.asarray(get(f"NGMIX_SNR_G_{suffix}"), dtype=float)
        ok_g = np.isfinite(s_g) & np.isfinite(t_g) & (t_g > 0)
        s2_g = np.where(ok_g, s_g, 0.0) ** 2
    else:
        t_g = np.ones_like(t_r)
        s2_g = np.zeros(len(t_r), dtype=float)

    if has_z:
        t_z = np.asarray(get("NGMIX_T_PSF_RECONV_Z"), dtype=float)
        s_z = np.asarray(get(f"NGMIX_SNR_Z_{suffix}"), dtype=float)
        ok_z = np.isfinite(s_z) & np.isfinite(t_z) & (t_z > 0)
        s2_z = np.where(ok_z, s_z, 0.0) ** 2
    else:
        t_z = np.ones_like(t_r)
        s2_z = np.zeros(len(t_r), dtype=float)

    s2_tot = s2_r + s2_g + s2_z
    only_r = (s2_g == 0) & (s2_z == 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_sum = (
            np.where(s2_r > 0, s2_r / np.where(s2_r > 0, t_r, 1.0), 0.0)
            + np.where(s2_g > 0, s2_g / np.where(s2_g > 0, t_g, 1.0), 0.0)
            + np.where(s2_z > 0, s2_z / np.where(s2_z > 0, t_z, 1.0), 0.0)
        )
        area = np.where(only_r, t_r, s2_tot / np.where(only_r, 1.0, inv_sum))
        g_share = np.divide(s2_g, s2_tot, out=np.zeros_like(t_r), where=s2_g > 0)
    return area, g_share, s2_z > 0


def psf_area(rows, branch="ns", *, selection=None):
    """Joint-fit PSF area on ``branch`` (:func:`joint_psf`)."""
    return joint_psf(rows, branch, selection=selection)[0]


def branch_columns(rows, branch, *, selection=None, snr=SNR_COLUMNS[0]):
    """Columns of one metacal ``branch`` (``ns``, ``p1``, ``m1``, ``p2``, ``m2``).

    ``rows`` is a structured array or a mapping of ``NGMIX_*`` columns. When
    ``selection`` is given (boolean mask or integer indices), each raw column
    is sliced before deriving ``snr`` and ``size``. Returns the shapes ``g1``,
    ``g2``, the table coordinates ``snr`` (one of :data:`SNR_COLUMNS`) and
    ``size = T / psf_area`` (with ``psf_area`` from :func:`joint_psf`),
    ``psf_area``, ``g_share``, ``z_fitted``, ``snr_cut`` (the S/N of the r
    epochs alone when ``snr`` is ``NGMIX_SNR`` and the rows carry
    ``NGMIX_SNR_R``, else ``snr``), ``flag``, and where the rows carry them the
    measured ellipticity errors ``g1_err``, ``g2_err`` and what the star
    probability reads, ``star_features`` (n, 14)
    (:func:`sp_validation.star_probability.features`).
    """
    suffix = SUFFIX[branch]
    names = rows.dtype.names if hasattr(rows, "dtype") else rows

    def column(name):
        col = rows[f"NGMIX_{name}_{suffix}"]
        return col if selection is None else col[selection]

    t_psf, g_share, z_fitted = joint_psf(rows, branch, selection=selection)
    with np.errstate(divide="ignore", invalid="ignore"):
        columns = dict(
            g1=column("G1"),
            g2=column("G2"),
            snr=column("SNR")
            if snr == "NGMIX_SNR"
            else column("FLUX") / column("FLUX_ERR"),
            size=column("T") / t_psf,
            psf_area=t_psf,
            g_share=g_share,
            z_fitted=z_fitted,
            flag=column("FLAGS"),
        )
    in_r = snr == "NGMIX_SNR" and f"NGMIX_SNR_R_{suffix}" in names
    columns["snr_cut"] = column("SNR_R") if in_r else columns["snr"]
    for i in (1, 2):
        if f"NGMIX_G{i}_ERR_{suffix}" in names:
            columns[f"g{i}_err"] = column(f"G{i}_ERR")
    features = _star_features(rows, names, suffix, selection, columns)
    if features is not None:
        columns["star_features"] = features
    return columns


def _star_features(rows, names, suffix, selection, columns):
    """:func:`sp_validation.star_probability.features` of one metacal image, or
    None where ``rows`` lack its photometry. A band they lack is missing."""
    needed = (f"NGMIX_T_ERR_{suffix}", f"NGMIX_SNR_{suffix}", f"FLUX_AP_r_{suffix}")
    if not {*needed, "EXTINCTION_r"} <= set(names):
        return None

    def get(name):
        if name not in names:
            return np.full(len(columns["size"]), np.nan)
        return np.asarray(rows[name] if selection is None else rows[name][selection])

    with np.errstate(divide="ignore", invalid="ignore"):
        size_err = get(f"NGMIX_T_ERR_{suffix}") / columns["psf_area"]
    return star_probability.features(
        columns["size"],
        size_err,
        get(f"NGMIX_SNR_{suffix}"),
        *(
            np.array([get(name.format(q)) for q in star_probability.BANDS], dtype=float)
            for name in (
                f"FLUX_AP_{{}}_{suffix}",
                f"FLUXERR_AP_{{}}_{suffix}",
                "EXTINCTION_{}",
            )
        ),
    )


class Cuts(NamedTuple):
    """The metacal selection of one branch; every inequality is strict except
    ``snr_r_min``, which requires ``NGMIX_SNR_R >= snr_r_min``.

    With ``size_corr_ell`` the size cut applies to
    ``size * (1 - |e|^2) / (1 + |e|^2)``; the table coordinate stays ``size``.
    ``snr`` names the S/N of the table and cuts (:data:`SNR_COLUMNS`). Where a
    second band was fitted (``NGMIX_SNR_R_<TYPE>`` is present with
    ``NGMIX_SNR``), the upper S/N cut always reads ``r`` alone,
    ``snr_min_band`` (:data:`SNR_MIN_BANDS`) chooses whether the lower cut reads
    ``"r"`` (default) or ``"both"`` bands, and an optional ``snr_r_min``
    requires at least that matched-filter S/N in ``r`` alone on each branch
    (falling back to ``NGMIX_SNR_<TYPE>`` on r-only catalogues). A detection
    whose probability of being a star (:mod:`sp_validation.star_probability`) is
    not below ``star_prob_max`` is left out; one too faint to have a probability
    stays.
    """

    snr_min: float
    snr_max: float
    size_min: float
    size_max: float
    size_corr_ell: bool
    snr: str = SNR_COLUMNS[0]
    snr_min_band: str = SNR_MIN_BANDS[0]
    star_prob_max: float | None = None
    snr_r_min: float | None = None

    @classmethod
    def from_config(cls, metacal):
        """Cuts of a ``metacal`` config block (``gal_snr_min``, ...)."""
        snr = metacal.get("gal_snr", SNR_COLUMNS[0])
        if snr not in SNR_COLUMNS:
            raise ValueError(f"gal_snr must be one of {SNR_COLUMNS}, got {snr!r}")
        snr_min_band = metacal.get("gal_snr_min_band", SNR_MIN_BANDS[0])
        if snr_min_band not in SNR_MIN_BANDS:
            raise ValueError(
                f"gal_snr_min_band must be one of {SNR_MIN_BANDS}, got {snr_min_band!r}"
            )
        return cls(
            metacal["gal_snr_min"],
            metacal["gal_snr_max"],
            metacal["gal_rel_size_min"],
            metacal["gal_rel_size_max"],
            metacal["gal_size_corr_ell"],
            snr,
            snr_min_band,
            metacal.get("gal_star_prob_max"),
            metacal.get("gal_snr_r_min"),
        )


def select(columns, cuts):
    """Boolean selection of :func:`branch_columns` under ``cuts``.

    A selected row also has finite table coordinates. With ``NGMIX_SNR`` on a
    joint fit, ``snr_max`` always applies to the r epochs (``snr_cut``),
    ``snr_min`` applies to ``snr_cut`` when ``cuts.snr_min_band == "r"`` and to
    the joint ``snr`` when ``cuts.snr_min_band == "both"``, and ``snr_r_min``
    (when set) requires ``snr_cut >= snr_r_min``. The star probability is
    computed for the rows that pass every other cut.
    """
    size = columns["size"]
    if cuts.size_corr_ell:
        e2 = columns["g1"] ** 2 + columns["g2"] ** 2
        size = size * (1 - e2) / (1 + e2)
    snr_hi = columns["snr_cut"]
    snr_lo = columns["snr"] if cuts.snr_min_band == "both" else snr_hi
    with np.errstate(invalid="ignore"):
        chosen = (
            (columns["flag"] == 0)
            & (snr_lo > cuts.snr_min)
            & (snr_hi < cuts.snr_max)
            & (size > cuts.size_min)
            & (size < cuts.size_max)
            & np.isfinite(columns["snr"])
            & np.isfinite(snr_hi)
            & np.isfinite(columns["size"])
        )
        if cuts.snr_r_min is not None:
            chosen &= snr_hi >= cuts.snr_r_min
    if cuts.star_prob_max is not None:
        if "star_features" not in columns:
            raise ValueError(
                "The selection cuts on the star probability (gal_star_prob_max), and "
                "the rows lack its columns: "
                f"{star_probability.photometry_columns('<TYPE>')} and NGMIX_SNR_<TYPE>."
            )
        chosen = np.asarray(chosen)
        index = np.flatnonzero(chosen)
        p = star_probability.probability(columns["star_features"][index])
        chosen[index[p >= cuts.star_prob_max]] = False
    return chosen


def inverse_variance(columns, sigma_e):
    """``u = 1 / (2 sigma_e^2 + g1_err^2 + g2_err^2)`` from a branch's errors."""
    return 1 / (2 * sigma_e**2 + columns["g1_err"] ** 2 + columns["g2_err"] ** 2)


def shear_response(columns, step):
    """Per-object ``R_g[i, j] = (e_i^{j+} - e_i^{j-}) / 2h``, shape (2, 2, n).

    ``columns`` maps each branch to its :func:`branch_columns`.
    """
    return np.array(
        [
            [
                (columns[p][f"g{i + 1}"] - columns[m][f"g{i + 1}"]) / (2 * step)
                for p, m in PAIRS
            ]
            for i in range(2)
        ]
    )


# The weight table


def cell_index(x, edges):
    """Right-closed cells; out-of-range finite values use nearest edge cell."""
    return np.clip(np.searchsorted(edges, x, side="left") - 1, 0, len(edges) - 2)


def table_edges(cuts, num_bins=20):
    """Logarithmic (S/N, size) cell edges between the cuts, ``num_bins`` a side."""
    return (
        np.logspace(np.log10(cuts.snr_min), np.log10(cuts.snr_max), num_bins + 1),
        np.logspace(np.log10(cuts.size_min), np.log10(cuts.size_max), num_bins + 1),
    )


class Table(NamedTuple):
    """A weight table ``w`` on (S/N, size) cells, with its training counts.

    ``count`` is the unpooled number of training objects per cell and
    ``min_count`` the pooling threshold the table was fitted with. ``scheme``
    names the weights (``des`` or ``score``) and ``snr`` the S/N of the cells
    (:data:`SNR_COLUMNS`).
    """

    snr_edges: np.ndarray
    size_edges: np.ndarray
    w: np.ndarray
    count: np.ndarray
    min_count: int
    scheme: str = "des"
    snr: str = SNR_COLUMNS[0]

    def evaluate(self, snr, size):
        """Table weight at (snr, size); zero where a coordinate is nonfinite."""
        snr, size = np.asarray(snr), np.asarray(size)
        w = self.w[cell_index(snr, self.snr_edges), cell_index(size, self.size_edges)]
        return np.where(np.isfinite(snr) & np.isfinite(size), w, 0.0)


def unit_table(edges):
    """The all-ones table: unit weights, or inverse-variance weights with ``u``."""
    shape = (len(edges[0]) - 1, len(edges[1]) - 1)
    return Table(*edges, np.ones(shape), np.zeros(shape, dtype=np.int64), 0)


def _ratio(n, r, e2):
    return np.divide(r**2, n * e2, out=np.zeros_like(r), where=n * e2 > 0)


def _box_sums(moments, radius):
    """Sums of each cell's clipped square window of half-width ``radius``."""
    padded = np.pad(moments, ((0, 0), (radius, radius), (radius, radius)))
    rows = sliding_window_view(padded, 2 * radius + 1, axis=1).sum(axis=-1)
    return sliding_window_view(rows, 2 * radius + 1, axis=2).sum(axis=-1)


def pool(count, rsum, esum, min_count):
    """The DES weight per cell, ``W = (sum r)^2 / (n sum |e|^2/2)``.

    ``count``, ``rsum`` and ``esum`` are per-cell training moments on the
    (S/N, size) grid. A cell with fewer than ``min_count`` training objects
    takes the moments of the smallest square of cells centred on it (clipped
    at the table edges) that holds ``min_count``, or of the whole table. A
    cell whose (pooled) ``n sum |e|^2`` is zero gets zero weight. Window sums
    add moments directly, never by differencing cumulative sums, so a sparse
    window carries no cancellation error from dense neighbours.
    """
    moments = np.array([count, rsum, esum], dtype=float)
    w = _ratio(*moments)
    pending = count < min_count
    largest = max(count.shape) - 1
    for radius in range(1, largest + 1):
        if not pending.any():
            break
        window = _box_sums(moments, radius)
        ready = pending & ((window[0] >= min_count) | (radius == largest))
        w[ready] = _ratio(*window)[ready]
        pending &= ~ready
    return w


def fit_table(sums, min_count):
    """Fit the DES table on the no-shear training moments of ``sums``.

    The moments are unweighted, over no-shear-selected rows whose coordinates,
    shapes and response are all finite; :func:`pool` gives ``W``.

    @sc [decision:catalogue.weight_table] table-from-unweighted-no-shear-moments
    ``W = (sum r)^2 / (n sum |e|^2/2)`` per cell from unweighted no-shear
    moments; a cell under ``min_count`` takes its pooled window's moments.
    """
    total = sums.total().arrays
    shape = (len(sums.edges[0]) - 1, len(sums.edges[1]) - 1)
    count = total["train_count"][0].reshape(shape)
    rsum, esum = (x[0].reshape(shape) for x in total["train"])
    return Table(*sums.edges, pool(count, rsum, esum, min_count), count, min_count)


def refit(min_count):
    """A table rule for :func:`estimate` and :func:`jackknife`: fit the table on
    whichever sums are being estimated (every deletion refits it)."""
    return partial(fit_table, min_count=min_count)


def table_to_dict(table):
    """Return ``table`` as a JSON-serialisable dict (the catalogue header form)."""
    return {
        "weight_scheme": table.scheme,
        "snr_col": table.snr,
        "size_def": "T/T_PSF_RECONV",
        "min_count": int(table.min_count),
        "snr_edges": np.asarray(table.snr_edges, dtype=float).tolist(),
        "size_edges": np.asarray(table.size_edges, dtype=float).tolist(),
        "w": np.asarray(table.w, dtype=float).tolist(),
        "count": np.asarray(table.count, dtype=int).tolist(),
    }


def table_from_dict(data):
    """Return a :class:`Table` from a :func:`table_to_dict` dict."""
    if (
        data.get("weight_scheme") not in ("des", "score")
        or data.get("snr_col") not in SNR_COLUMNS
        or data.get("size_def") != "T/T_PSF_RECONV"
    ):
        raise ValueError("weight_table does not declare its scheme and coordinates")
    return Table(
        np.array(data["snr_edges"], dtype=float),
        np.array(data["size_edges"], dtype=float),
        np.array(data["w"], dtype=float),
        np.array(data["count"], dtype=int),
        int(data["min_count"]),
        data["weight_scheme"],
        data["snr_col"],
    )


def write_table(path, table):
    """Write ``table`` as the weight product :func:`read_table` reads."""
    header = fits.Header()
    header["WGHTSCH"] = table.scheme
    header["WSNRCOL"] = table.snr
    header["WSIZDEF"] = "T/T_PSF_RECONV"
    header["DESNMIN"] = (table.min_count, "Minimum DES training count")
    header["DESMERGE"] = "concentric square; pooled moments"
    fits.HDUList(
        [
            fits.PrimaryHDU(header=header),
            fits.ImageHDU(table.w, name="W_DES"),
            fits.ImageHDU(table.count, name="W_COUNT"),
            fits.ImageHDU(
                np.array([table.snr_edges, table.size_edges]), name="W_EDGES"
            ),
        ]
    ).writeto(path, overwrite=True)


def read_table(path):
    """Read a weight table from a calibrated HATS catalogue's header or from a
    FITS product with ``W_DES``, ``W_COUNT`` and ``W_EDGES`` extensions."""
    from . import io

    if io.is_hats(path):
        rec = io.read_record(path)
        if not rec or "weight_table" not in rec:
            raise ValueError(f"{path} carries no weight_table in its header")
        return table_from_dict(rec["weight_table"])
    with fits.open(path) as hdus:
        header = hdus[0].header
        if (
            header.get("WGHTSCH") not in ("des", "score")
            or header.get("WSNRCOL") not in SNR_COLUMNS
            or header.get("WSIZDEF") != "T/T_PSF_RECONV"
        ):
            raise ValueError(f"{path} does not declare its scheme and coordinates")
        snr_edges, size_edges = np.array(hdus["W_EDGES"].data, dtype=float)
        return Table(
            snr_edges,
            size_edges,
            np.array(hdus["W_DES"].data, dtype=float),
            np.array(hdus["W_COUNT"].data),
            header["DESNMIN"],
            header["WGHTSCH"],
            header["WSNRCOL"],
        )


# Sufficient statistics


@dataclass(frozen=True)
class Sums:
    """Per-(group, cell) sums of the selected rows of every metacal branch.

    ``arrays`` holds, with the group and cell axes last:

    - ``count`` (5, G, C), ``weight`` (5, G, C): rows and ``sum u`` per branch
      (in :data:`BRANCHES` order), over that branch's selection, in the cells
      of that branch's own coordinates;
    - ``ns_e`` (5, 2, G, C), ``own_e`` (5, 2, G, C): ``sum u e`` of the
      no-shear shapes and of the branch's own shapes over the same rows;
    - ``rg`` (2, 2, G, C): ``sum u R_g`` over the no-shear selection;
    - ``train_count`` (G, C), ``train`` (2, G, C): the table's unweighted
      training moments, ``n``, ``sum r`` with ``r = (R_g11 + R_g22) / 2`` and
      ``sum |e|^2 / 2``.

    ``labels`` names the G groups (``None``: one group), ``edges`` the cells,
    ``step`` the metacal shear step and ``sigma_e`` the inverse-variance
    ``u`` (``None``: ``u = 1``). Sums of disjoint row sets add with ``+``,
    or with :meth:`gather` when each holds only the groups of its rows.
    """

    arrays: dict
    edges: tuple
    labels: np.ndarray = None
    step: float = 0.01
    sigma_e: float = None

    def _check(self, other, groups=True):
        same = (
            self.step == other.step
            and self.sigma_e == other.sigma_e
            and all(map(np.array_equal, self.edges, other.edges))
            and (
                not groups
                or (self.labels is None and other.labels is None)
                or (
                    self.labels is not None
                    and other.labels is not None
                    and np.array_equal(self.labels, other.labels)
                )
            )
        )
        if not same:
            raise ValueError("Sums differ in groups, cells, step or weights")

    @classmethod
    def gather(cls, parts, labels):
        """The sum of ``parts``, each over some of the groups ``labels``.

        ``labels`` are sorted; each part holds the groups of its own rows
        (:func:`accumulate` without ``labels``), so a part is as small as the
        groups it holds, and the result holds every group of ``labels``.
        """
        labels = np.asarray(labels)
        total = None
        for part in parts:
            if total is None:
                total = replace(
                    part,
                    arrays={
                        k: np.zeros((*v.shape[:-2], len(labels), v.shape[-1]), v.dtype)
                        for k, v in part.arrays.items()
                    },
                    labels=labels,
                )
            total._check(part, groups=False)
            index = np.searchsorted(labels, part.labels)
            if np.any(labels[np.minimum(index, len(labels) - 1)] != part.labels):
                raise ValueError("a part holds a group that labels lacks")
            for k, v in part.arrays.items():
                total.arrays[k][..., index, :] += v
        return total

    def __add__(self, other):
        if isinstance(other, int) and other == 0:  # the start value of sum()
            return self
        self._check(other)
        return replace(
            self, arrays={k: v + other.arrays[k] for k, v in self.arrays.items()}
        )

    __radd__ = __add__

    def total(self):
        """The sums over all groups, as one group."""
        return replace(
            self,
            arrays={k: v.sum(axis=-2, keepdims=True) for k, v in self.arrays.items()},
            labels=None,
        )

    def deletions(self):
        """Yield, for each group in turn, the sums of all the other groups."""
        total = self.total().arrays
        for k in range(len(self.labels)):
            yield replace(
                self,
                arrays={
                    key: total[key] - v[..., k : k + 1, :]
                    for key, v in self.arrays.items()
                },
                labels=None,
            )

    def save(self, path):
        """Write the sums to an ``.npz`` file that :meth:`load` reads."""
        extra = {} if self.labels is None else {"labels": self.labels}
        np.savez(
            path,
            **{f"array_{k}": v for k, v in self.arrays.items()},
            snr_edges=self.edges[0],
            size_edges=self.edges[1],
            step=self.step,
            sigma_e=np.nan if self.sigma_e is None else self.sigma_e,
            **extra,
        )

    @classmethod
    def load(cls, path):
        """Read sums written by :meth:`save`."""
        with np.load(path) as npz:
            sigma_e = float(npz["sigma_e"])
            return cls(
                {k[6:]: npz[k] for k in npz.files if k.startswith("array_")},
                (npz["snr_edges"], npz["size_edges"]),
                npz["labels"] if "labels" in npz.files else None,
                float(npz["step"]),
                None if np.isnan(sigma_e) else sigma_e,
            )


def _empty(groups, cells):
    def zeros(*shape, dtype=float):
        return np.zeros((*shape, groups, cells), dtype=dtype)

    return dict(
        count=zeros(5, dtype=np.int64),
        weight=zeros(5),
        ns_e=zeros(5, 2),
        own_e=zeros(5, 2),
        rg=zeros(2, 2),
        train_count=zeros(dtype=np.int64),
        train=zeros(2),
    )


def _add(target, index, values=None):
    """Add ``values`` (or 1) at flat ``index`` of the contiguous ``target``."""
    if not len(index):
        return
    lo, hi = index.min(), index.max() + 1
    target.reshape(-1)[lo:hi] += np.bincount(
        index - lo, weights=values, minlength=hi - lo
    ).astype(target.dtype, copy=False)


def _resolve_groups(groups, labels, n_branches, n):
    """Normalize a group specification into ``(labels, group_idx (5, n))``."""
    if groups is None:
        return None, np.broadcast_to(np.zeros(n, dtype=np.int64), (n_branches, n))
    groups = np.asarray(groups)
    labels = np.unique(groups) if labels is None else np.asarray(labels)
    group = np.searchsorted(labels, groups)
    if len(groups.ravel()) and (
        len(labels) == 0 or np.any(labels[np.minimum(group, len(labels) - 1)] != groups)
    ):
        raise ValueError("groups hold a label that labels lacks")
    return labels, np.broadcast_to(group, (n_branches, n))


def _accumulate_branch_into(
    arrays,
    k,
    b,
    group_k,
    rows_b,
    w_cell,
    cells,
    e_ns,
    own_shapes,
    u,
    rg_vals,
    train_valid_mask,
    train_r,
    train_e2,
):
    """Accumulate one branch's precomputed selected-row quantities into ``arrays``."""
    index = group_k[rows_b] * cells + w_cell
    _add(arrays["count"][k], index)
    if u is None:
        arrays["weight"][k] = arrays["count"][k].astype(np.float64)
    else:
        _add(arrays["weight"][k], index, u)
    for i in range(2):
        e_i = e_ns[i]
        _add(arrays["ns_e"][k, i], index, e_i if u is None else u * e_i)
        if b == "ns":
            arrays["own_e"][k, i] = arrays["ns_e"][k, i]
        else:
            own_i = own_shapes[i]
            _add(arrays["own_e"][k, i], index, own_i if u is None else u * own_i)
    if b == "ns":
        for i in range(2):
            for j in range(2):
                rg_ij = rg_vals[i][j]
                _add(
                    arrays["rg"][i, j],
                    index,
                    rg_ij if u is None else u * rg_ij,
                )
        idx_v = index[train_valid_mask]
        _add(arrays["train_count"], idx_v)
        _add(arrays["train"][0], idx_v, train_r)
        _add(arrays["train"][1], idx_v, train_e2)


def accumulate(
    rows,
    cuts,
    edges,
    *,
    preselection=None,
    groups=None,
    labels=None,
    sigma_e=None,
    step=0.01,
):
    """Reduce catalogue rows to :class:`Sums`.

    Parameters
    ----------
    rows : numpy.ndarray or mapping
        catalogue rows with the ``NGMIX_*`` columns of all five branches
    cuts : Cuts
        the metacal selection, made on each branch separately
    edges : tuple of numpy.ndarray
        (S/N, size) cell edges, the same for every chunk; those of the table
        the sums will be contracted with
    preselection : numpy.ndarray of bool, optional
        rows that enter the metacal selection at all
    groups : numpy.ndarray, optional
        group (e.g. tile) of each row, or ``(5, n)``, its group on each branch
        in :data:`BRANCHES` order; ``None`` makes one group
    labels : numpy.ndarray, optional
        the sorted labels of all groups, shared by every chunk; defaults to the
        labels present in ``groups``
    sigma_e : float, optional
        ``u = 1 / (2 sigma_e^2 + g1_err^2 + g2_err^2)`` from each branch's own
        errors, which the rows must carry; ``None`` makes ``u = 1`` (DES and
        unit weights)
    step : float
        metacal shear step h

    Each branch's rows are its own :func:`select`.

    @sc [decision:catalogue.galaxy_weights] weight-at-each-branch-own-cell
    Every branch's rows are binned in the cells of that branch's own S/N and
    size, so a table weights each branch at its own coordinates.
    """
    names = rows.dtype.names if hasattr(rows, "dtype") else rows
    if sigma_e is not None:
        missing = [
            f"NGMIX_G{i}_ERR_{SUFFIX[b]}"
            for b in BRANCHES
            for i in (1, 2)
            if f"NGMIX_G{i}_ERR_{SUFFIX[b]}" not in names
        ]
        if missing:
            raise ValueError(
                "Inverse-variance weights need every metacal branch's own shape "
                f"errors; the rows lack {missing}."
            )
    pick = None if preselection is None else np.flatnonzero(preselection)
    ns_g1 = rows["NGMIX_G1_NOSHEAR"]
    ns_g2 = rows["NGMIX_G2_NOSHEAR"]
    if pick is not None:
        ns_g1 = ns_g1[pick]
        ns_g2 = ns_g2[pick]
        groups = None if groups is None else np.asarray(groups)[..., pick]
    n = len(ns_g1)
    labels, group = _resolve_groups(groups, labels, len(BRANCHES), n)
    n_size = len(edges[1]) - 1
    cells = (len(edges[0]) - 1) * n_size
    arrays = _empty(1 if labels is None else len(labels), cells)
    e_ns_all = (ns_g1, ns_g2)
    inv_2h = 1.0 / (2.0 * step)
    for k, b in enumerate(BRANCHES):
        c = branch_columns(rows, b, selection=pick, snr=cuts.snr)
        rows_b = np.flatnonzero(select(c, cuts))
        if not len(rows_b):
            continue
        w_cell = cell_index(c["snr"][rows_b], edges[0]) * n_size + cell_index(
            c["size"][rows_b], edges[1]
        )
        u = (
            None
            if sigma_e is None
            else 1.0
            / (2.0 * sigma_e**2 + c["g1_err"][rows_b] ** 2 + c["g2_err"][rows_b] ** 2)
        )
        e_ns = (e_ns_all[0][rows_b], e_ns_all[1][rows_b])
        own_shapes = e_ns if b == "ns" else (c["g1"][rows_b], c["g2"][rows_b])
        rg_vals = train_valid = train_r = train_e2 = None
        if b == "ns":
            ns_raw = rows_b if pick is None else pick[rows_b]
            rg_vals = [
                [
                    (
                        rows[f"NGMIX_G{i + 1}_{SUFFIX[p]}"][ns_raw]
                        - rows[f"NGMIX_G{i + 1}_{SUFFIX[m]}"][ns_raw]
                    )
                    * inv_2h
                    for p, m in PAIRS
                ]
                for i in range(2)
            ]
            r = 0.5 * (rg_vals[0][0] + rg_vals[1][1])
            e0, e1 = e_ns
            train_valid = np.isfinite(r) & np.isfinite(e0) & np.isfinite(e1)
            train_r = r[train_valid]
            train_e2 = 0.5 * (e0[train_valid] ** 2 + e1[train_valid] ** 2)
        _accumulate_branch_into(
            arrays,
            k,
            b,
            group[k],
            rows_b,
            w_cell,
            cells,
            e_ns,
            own_shapes,
            u,
            rg_vals,
            train_valid,
            train_r,
            train_e2,
        )
    return Sums(arrays, tuple(edges), labels, step, sigma_e)


# Estimates


def _table(sums, table):
    """``table`` itself, or the table its rule makes from ``sums``."""
    if not isinstance(table, Table):
        table = table(sums)
    if not all(map(np.array_equal, sums.edges, table[:2])):
        raise ValueError("The table's cells are not those of the sums")
    return table


def estimate(sums, table, *, estimator="joint"):
    """Response, additive bias and branch populations of ``sums``.

    ``table`` is a :class:`Table` or a rule making one from the sums
    (:func:`refit`). Every branch mean is ``sum u W e / sum u W`` over that
    branch's own selection, weights and cells. ``estimator`` selects the
    applied calibration response ``R``: ``"joint"`` (default, each sheared
    branch's own shapes under its own selection and weights) or ``"total"``
    (split ``shear + selection``). Returns ``R``, ``estimator``, ``shear``
    (``R_g`` averaged on no-shear), ``selection``, ``total = shear + selection``,
    ``joint``, ``c_e`` (raw no-shear mean), ``c_g = R^-1 c_e``, and per branch
    the selected row ``counts`` and ``weight_sums``.

    The joint response reads each branch's own rows only, so the branches may
    hold different objects (ShapePipe's per-image detection). ``shear``,
    ``selection`` and ``total`` follow a row across branches: they are NaN
    where a selected row was not measured on every branch, and only
    ``estimator="total"`` fails on that.

    @sc [decision:catalogue.response_estimator] response-of-the-weighted-mean
    Every branch mean is divided by its own branch's weight sum, so the applied
    response (``joint`` by default, or split ``total = shear + selection``) is
    the derivative of the weighted mean.
    """
    _check_estimator(estimator)
    w = _table(sums, table).w.ravel()
    a = {k: v.sum(axis=-2) for k, v in sums.arrays.items()}
    den = a["weight"] @ w
    if not np.all(np.isfinite(den) & (den > 0)):
        raise ValueError(f"Empty or invalid weighted population: {den}")
    ns_e = a["ns_e"] @ w / den[:, None]
    own_e = a["own_e"] @ w / den[:, None]
    shear = a["rg"] @ w / den[0]
    selection, joint = np.empty((2, 2)), np.empty((2, 2))
    for j, (p, m) in enumerate(PAIRS):
        p, m = BRANCHES.index(p), BRANCHES.index(m)
        selection[:, j] = (ns_e[p] - ns_e[m]) / (2 * sums.step)
        joint[:, j] = (own_e[p] - own_e[m]) / (2 * sums.step)
    total = shear + selection
    applied = joint if estimator == "joint" else total
    if not all(np.isfinite(x).all() for x in (applied, ns_e[0])):
        raise ValueError(
            "The response or c_e is not finite: a selected row has a nonfinite "
            "shape on a branch the estimator reads. The split response reads a "
            "row's shapes on other branches than the one that selected it: "
            "preselect NGMIX_MCAL_TYPES_FAIL == 0, or use the joint response."
        )
    return dict(
        R=applied,
        estimator=estimator,
        shear=shear,
        selection=selection,
        total=total,
        joint=joint,
        c_e=ns_e[0],
        c_g=np.linalg.solve(applied, ns_e[0]),
        counts=dict(zip(BRANCHES, a["count"].sum(axis=-1).tolist(), strict=True)),
        weight_sums=dict(zip(BRANCHES, den.tolist(), strict=True)),
    )


def _covariance(vectors):
    """Delete-one jackknife covariance ``(K - 1)/K sum delta delta^T``."""
    delta = vectors - vectors.mean(axis=0)
    return (len(vectors) - 1) / len(vectors) * delta.T @ delta


def jackknife(sums, table, *, estimator="joint"):
    """Delete each group of ``sums`` in turn and re-estimate.

    A :class:`Table` stays fixed; a rule (:func:`refit`) refits the table on
    each deletion's retained training moments. Returns the group labels, the
    deleted :data:`ESTIMATES` stacked along a first axis, and their covariance
    in :data:`ESTIMATES` order, matrices row-major (20 elements).

    @sc [decision:catalogue.calibration_uncertainties] jackknife-recomputes-response
    Each deletion removes the group from every branch and recomputes the
    response; only a table rule is refitted.
    """
    _check_estimator(estimator)
    if sums.labels is None or len(sums.labels) < 2:
        raise ValueError("A jackknife needs at least two groups")
    if isinstance(table, Table):
        w = _table(sums, table).w.ravel()
        a = sums.arrays
        g_weight = a["weight"] @ w  # (5, G)
        g_ns_e = a["ns_e"] @ w  # (5, 2, G)
        g_own_e = a["own_e"] @ w  # (5, 2, G)
        g_rg = a["rg"] @ w  # (2, 2, G)

        den = g_weight.sum(axis=-1, keepdims=True) - g_weight  # (5, G)
        if not np.all(np.isfinite(den) & (den > 0)):
            bad = np.flatnonzero(~np.all(np.isfinite(den) & (den > 0), axis=0))[0]
            raise ValueError(f"Empty or invalid weighted population: {den[:, bad]}")
        inv_2h = 1.0 / (2.0 * sums.step)
        ns_e = (g_ns_e.sum(axis=-1, keepdims=True) - g_ns_e) / den[:, None, :]
        own_e = (g_own_e.sum(axis=-1, keepdims=True) - g_own_e) / den[:, None, :]
        shear = np.moveaxis(
            (g_rg.sum(axis=-1, keepdims=True) - g_rg) / den[0], -1, 0
        )  # (G, 2, 2)
        n_grp = len(sums.labels)
        selection = np.empty((n_grp, 2, 2), dtype=float)
        joint = np.empty((n_grp, 2, 2), dtype=float)
        for j, (p, m) in enumerate(PAIRS):
            pi, mi = BRANCHES.index(p), BRANCHES.index(m)
            selection[:, :, j] = ((ns_e[pi] - ns_e[mi]) * inv_2h).T
            joint[:, :, j] = ((own_e[pi] - own_e[mi]) * inv_2h).T
        total = shear + selection
        applied = joint if estimator == "joint" else total
        c_e = ns_e[0].T  # (G, 2)
        if not (np.isfinite(applied).all() and np.isfinite(c_e).all()):
            raise ValueError(
                "The response or c_e is not finite: a selected row has a nonfinite "
                "shape on a branch the estimator reads. The split response reads a "
                "row's shapes on other branches than the one that selected it: "
                "preselect NGMIX_MCAL_TYPES_FAIL == 0, or use the joint response."
            )
        # Analytic 2x2 solve for all G deletions at once
        a00, a01 = applied[:, 0, 0], applied[:, 0, 1]
        a10, a11 = applied[:, 1, 0], applied[:, 1, 1]
        det = a00 * a11 - a01 * a10
        c_g = np.column_stack(
            [
                (a11 * c_e[:, 0] - a01 * c_e[:, 1]) / det,
                (-a10 * c_e[:, 0] + a00 * c_e[:, 1]) / det,
            ]
        )
        deleted = dict(
            shear=shear,
            selection=selection,
            total=total,
            joint=joint,
            c_e=c_e,
            c_g=c_g,
        )
        vectors = np.concatenate(
            [deleted[key].reshape(n_grp, -1) for key in ESTIMATES], axis=1
        )
        return sums.labels, deleted, _covariance(vectors)

    samples = [
        estimate(retained, table, estimator=estimator) for retained in sums.deletions()
    ]
    deleted = {key: np.array([s[key] for s in samples]) for key in ESTIMATES}
    vectors = np.concatenate(
        [deleted[key].reshape(len(samples), -1) for key in ESTIMATES], axis=1
    )
    return sums.labels, deleted, _covariance(vectors)


def record(result, weights, covariance=None):
    """The JSON record of an :func:`estimate`, with its :func:`jackknife`
    covariance when given (in :data:`ESTIMATES` order, matrices row-major).

    ``weights`` names the weight scheme the response was measured with
    (``des``, ``iv`` or ``score``); the catalogue's weight column is
    ``w_<weights>``.
    """
    out = dict(
        weights=weights,
        response_estimator=result["estimator"],
        R=result["R"].tolist(),
        R_shear=result["shear"].tolist(),
        R_selection=result["selection"].tolist(),
        R_joint=result["joint"].tolist(),
        c_e=result["c_e"].tolist(),
        c_g=result["c_g"].tolist(),
        branch_counts=result["counts"],
        branch_weight_sums=result["weight_sums"],
    )
    if covariance is not None:
        out["covariance"] = np.asarray(covariance).tolist()
        out["covariance_order"] = list(ESTIMATES)
    return out


def additive_bias(e, w, groups=None):
    """Additive bias of catalogue rows held in memory, with its errors.

    ``e`` (2, n) are the shapes and ``w`` their weights. Returns ``c``, the
    weighted mean; ``shape_noise``, ``sqrt(sum w^2 (e - c)^2) / sum w``; and
    with ``groups``, the delete-one-group jackknife ``covariance`` (2, 2) and
    errors ``jackknife``, over the groups present. On the selected no-shear
    rows with their weights this is the ``c_e`` of :func:`estimate` and
    :func:`jackknife`.
    """
    e, w = np.asarray(e, dtype=float), np.asarray(w, dtype=float)
    c = e @ w / w.sum()
    out = dict(
        c=c, shape_noise=np.sqrt((w**2 * (e - c[:, None]) ** 2).sum(1)) / w.sum()
    )
    if groups is not None:
        _, group = np.unique(groups, return_inverse=True)
        sw = np.bincount(group, weights=w)
        swe = np.array([np.bincount(group, weights=w * x) for x in e])
        has_data = sw > 0
        sw, swe = sw[has_data], swe[:, has_data]
        deleted = ((swe.sum(1)[:, None] - swe) / (sw.sum() - sw)).T
        out["covariance"] = _covariance(deleted)
        out["jackknife"] = np.sqrt(np.diag(out["covariance"]))
    return out


# Image-simulation shear bias


def shear_bias(pairs, g_in, table, response="joint", across=False):
    """Multiplicative and additive bias from simulations sheared by +-g_in.

    ``pairs`` maps shear component j (0, 1) to the :class:`Sums` of its ``+g``
    and ``-g`` simulations. Each simulation's mean shear is
    ``g = R^-1 <e>_ns`` with its own response ``R = estimate[response]``
    (``joint`` by default, ``total`` for split ``shear + selection``, or
    ``shear`` for the shear part alone) and no additive subtraction; then
    ``m_j = (g_j^+ - g_j^-) / 2 g_in - 1`` and ``c_j = (g_j^+ + g_j^-) / 2``.
    ``table`` is as in :func:`estimate`, used by every simulation. Returns
    ``{m1, c1, m2, c2}`` for the given components.

    ``across`` calibrates component j with the mean response of the simulations
    sheared along the other component instead, divided by ``1 + g_in^2``. A mean
    shape that bends with shear, ``R0 g (1 + a |g|^2)``, has the derivative
    ``R0 (1 + 3 a g^2)`` along ``g`` and ``R0 (1 + a g^2)``, its ratio to ``g``,
    across it: only the second leaves the simulations' large shear out of m.
    The metacal step composes with the simulation's shear rather than adding to
    it, and across ``g`` a step ``d`` moves the shear by ``d (1 + g^2)``. Shapes
    weighted by their own ellipticity (``score``) bend most.

    @sc [decision:shear_calibration.simulation_shear_bias] m-from-full-populations
    Each simulation's mean is over its whole selection with its own response
    and weights; no objects are matched between simulations.
    @sc [decision:shear_calibration.simulation_weight_table] one-table-for-every-simulation
    The one ``table`` weights every simulation of every pair.
    """
    estimates = {j: [estimate(s, table) for s in sims] for j, sims in pairs.items()}
    result = {}
    for j, sims in estimates.items():
        if across:
            R = np.mean([e[response] for e in estimates[1 - j]], axis=0)
            matrices = [R / (1 + g_in**2)] * 2
        else:
            matrices = [e[response] for e in sims]
        g = [
            np.linalg.solve(R, e["c_e"])[j] for R, e in zip(matrices, sims, strict=True)
        ]
        result[f"m{j + 1}"] = (g[0] - g[1]) / (2 * g_in) - 1
        result[f"c{j + 1}"] = (g[0] + g[1]) / 2
    return result


def shear_bias_jackknife(pairs, g_in, table, response="joint", across=False):
    """Delete each group from every simulation at once and re-measure.

    All simulations' sums must share their group labels (the tiles the
    simulations share). Returns the labels, the deleted values of
    :func:`shear_bias` keyed by name, and their covariance in that key order.

    @sc [decision:catalogue.calibration_uncertainties] tile-deleted-from-every-simulation
    Each deletion removes the same group from every simulation at once.
    """
    sims = [sums for pair in pairs.values() for sums in pair]
    labels = sims[0].labels
    if labels is None or len(labels) < 2:
        raise ValueError("A jackknife needs at least two groups")
    if not all(np.array_equal(s.labels, labels) for s in sims):
        raise ValueError("The simulations' groups differ")
    samples = []
    for retained in zip(*(s.deletions() for s in sims), strict=True):
        it = iter(retained)
        deleted = {j: (next(it), next(it)) for j in pairs}
        samples.append(shear_bias(deleted, g_in, table, response, across))
    deleted = {key: np.array([s[key] for s in samples]) for key in samples[0]}
    return labels, deleted, _covariance(np.array([list(s.values()) for s in samples]))


# Per-object products


def weights(table, columns, sigma_e=None):
    """Per-object weights ``u * W`` of one branch's :func:`branch_columns`."""
    w = table.evaluate(columns["snr"], columns["size"])
    return w if sigma_e is None else w * inverse_variance(columns, sigma_e)


def calibrate(g, result, additive=True):
    """Calibrated shear ``R^-1 (g - c_e)`` of shapes ``g`` (2, n), with the
    applied response ``R`` and ``c_e`` of an :func:`estimate`; ``R^-1 g``
    without the ``additive`` correction (constant-shear simulations).

    @sc [decision:catalogue.additive_bias,decision:catalogue.shear_estimator] calibrated-shear-is-inverse-R-of-centred-e
    Calibrated shear is ``R^-1 (e - c_e)``, with ``c_e`` the weighted
    no-shear mean of the selected sample, unless ``additive`` is false.
    """
    g = np.asarray(g)
    if additive:
        g = g - np.asarray(result["c_e"], dtype=float)[:, None]
    return np.linalg.solve(np.asarray(result["R"], dtype=float), g)


#: The Subaru bands a shape can be fitted in beside r.
SUBARU = ("G", "Z")
#: Fitted-band groups of a galaxy: (has_g, has_z) -> index 0..3.
BAND_GROUPS = ("r", "rz", "rg", "rgz")
_FWHM_SCALE = 2.0 * np.sqrt(np.log(2.0))


def band_group(g_share, z_fitted):
    """Fitted-band group index of each galaxy: 0=r, 1=rz, 2=rg, 3=rgz."""
    g = np.asarray(g_share, dtype=float)
    has_g = np.isfinite(g) & (g >= 1e-6)
    has_z = np.asarray(z_fitted, dtype=bool)
    return (has_g.astype(np.int8) * 2 + has_z.astype(np.int8)).astype(np.int8)


def cell_band_group(cell, psf_size_edges, g_share_edges=None):
    """Map response-cell index ``cell`` to its :data:`BAND_GROUPS` index (0..3)."""
    if not g_share_edges:
        return np.zeros_like(np.asarray(cell, dtype=np.int8), dtype=np.int8)
    n_s = len(psf_size_edges) + 1
    c = np.asarray(cell, dtype=np.int64)
    z_bin = (c // n_s) % 2
    g_bin = c // (2 * n_s)
    return ((g_bin > 0).astype(np.int8) * 2 + z_bin.astype(np.int8)).astype(np.int8)


def cell_responses(
    sums,
    table,
    psf_size_edges,
    estimator="joint",
    *,
    g_share_edges=None,
    min_share=0.002,
    apply_cells=True,
):
    """Measure per-cell 2 x 2 responses and exact per-band-group calibrated additive
    bias from ``sums`` grouped by response cell (``0 .. n_cells - 1``).

    Fallback hierarchy when ``apply_cells`` is true:
    1. cell itself (if all five branches are populated, no-shear count is at
       least ``min_share`` of the sample, and ``trace(R) > 0.2``);
    2. its PSF-size row (all PSF-size bins at the same ``g_share`` and ``z_fitted``);
    3. its fitted-band group (``r``, ``rz``, ``rg``, ``rgz``);
    4. the whole sample's mean response.

    When ``apply_cells`` is false, each cell takes its band group's response
    (when ``g_share_edges`` is given and the group is populated), else the
    sample mean. Per-band-group additive bias ``c_g_by_band`` is computed
    algebraically as ``sum_{k in group} R_k^-1 (sum_{i in k} w_i e_i) / sum w_i``,
    so calibrated shapes ``R_k^-1 e - c_g_by_band[group]`` have exact zero
    weighted mean in every band group and overall.
    """
    n_cells = n_response_cells(psf_size_edges, g_share_edges)
    w_vec = _table(sums, table).w.ravel()

    def _subset_estimate(indices):
        arrays = {k: v[..., indices, :] for k, v in sums.arrays.items()}
        return estimate(replace(sums, arrays=arrays), table, estimator=estimator)

    def _valid_r(indices):
        try:
            r_mat = np.asarray(_subset_estimate(indices)["R"], dtype=float)
        except (ValueError, ZeroDivisionError):
            return None
        if (
            not np.all(np.isfinite(r_mat))
            or np.trace(r_mat) <= 0.2
            or abs(float(np.linalg.det(r_mat))) <= 1e-6
        ):
            return None
        return r_mat

    counts = sums.arrays["count"].sum(axis=-1)  # (5, n_cells)
    reached = counts.all(axis=0)
    ns_counts = counts[0]
    ns_weights = sums.arrays["weight"][0] @ w_vec  # (n_cells,)
    ns_we = np.einsum("icw,w->ci", sums.arrays["ns_e"][0], w_vec)

    mean_r = np.asarray(_subset_estimate(slice(None))["R"], dtype=float)
    min_count = max(float(min_share) * float(ns_counts.sum()), 1.0)
    n_s = len(psf_size_edges) + 1

    r_cells = np.empty((n_cells, 2, 2), dtype=float)
    fallback_steps = []

    if not g_share_edges:
        for s in range(n_cells):
            r_s = (
                _valid_r([s])
                if (apply_cells and reached[s] and float(ns_counts[s]) >= min_count)
                else None
            )
            if r_s is not None:
                r_cells[s] = r_s
            else:
                r_cells[s] = mean_r
                fallback_steps.append(s)
    else:
        cell_groups = cell_band_group(np.arange(n_cells), psf_size_edges, g_share_edges)
        group_r = {}
        for g_idx in range(len(BAND_GROUPS)):
            idx = np.flatnonzero(cell_groups == g_idx)
            if (
                len(idx)
                and counts[:, idx].sum(axis=-1).all()
                and float(ns_counts[idx].sum()) >= 1.0
            ):
                group_r[g_idx] = _valid_r(idx)
            else:
                group_r[g_idx] = None

        n_rows = (len(g_share_edges) + 2) * 2
        for r_idx in range(n_rows):
            lo, hi = r_idx * n_s, (r_idx + 1) * n_s
            g_idx = int(cell_groups[lo])
            grp_fallback = group_r[g_idx] if group_r[g_idx] is not None else mean_r
            if not apply_cells:
                for s in range(lo, hi):
                    r_cells[s] = grp_fallback
                    fallback_steps.append(s)
                continue
            row_ok = (
                counts[:, lo:hi].sum(axis=-1).all()
                and float(ns_counts[lo:hi].sum()) >= min_count
            )
            row_r = _valid_r(slice(lo, hi)) if row_ok else None
            fallback = row_r if row_r is not None else grp_fallback
            for s in range(lo, hi):
                r_s = (
                    _valid_r([s])
                    if (reached[s] and float(ns_counts[s]) >= min_count)
                    else None
                )
                if r_s is not None:
                    r_cells[s] = r_s
                else:
                    r_cells[s] = fallback
                    fallback_steps.append(s)

    # Exact weighted mean of R_cell^-1 e per band group and overall
    wg_cell = np.zeros((n_cells, 2), dtype=float)
    for s in range(n_cells):
        if ns_weights[s] > 0:
            wg_cell[s] = np.linalg.solve(r_cells[s], ns_we[s])
    total_w = float(ns_weights.sum())
    c_g_all = (wg_cell.sum(axis=0) / total_w) if total_w > 0 else np.zeros(2)

    out = dict(
        applied=bool(apply_cells),
        psf_size_edges=list(psf_size_edges),
        R=r_cells.tolist(),
        c_g=c_g_all.tolist(),
        fallback_steps=fallback_steps,
        counts=ns_counts.astype(int).tolist(),
        weight=ns_weights.tolist(),
    )
    if g_share_edges:
        out["g_share_edges"] = list(g_share_edges)
        cell_groups = cell_band_group(np.arange(n_cells), psf_size_edges, g_share_edges)
        c_by_band = {}
        for g_idx, g_name in enumerate(BAND_GROUPS):
            idx = np.flatnonzero(cell_groups == g_idx)
            sw_g = float(ns_weights[idx].sum())
            if sw_g > 0:
                c_by_band[g_name] = (wg_cell[idx].sum(axis=0) / sw_g).tolist()
        out["c_g_by_band"] = c_by_band
    return out


def calibrate_sample(
    g, record, *, psf_area=None, g_share=None, z_fitted=None, additive=True
):
    """Calibrate raw shapes ``g`` (2, n) using ``record``.

    When ``record`` carries response cells (``record["cells"]``) and
    ``psf_area`` is given, applies each galaxy's cell response ``R_cell^-1 g``
    and subtracts the per-band-group additive bias ``c_g_by_band`` (when
    recorded) or ``cells["c_g"]``. Otherwise applies the whole-sample
    :func:`calibrate`.
    """
    cells = record.get("cells")
    if cells is None or psf_area is None:
        return calibrate(g, record, additive=additive)
    g_share_edges = cells.get("g_share_edges")
    cell = response_cell(
        psf_area,
        cells["psf_size_edges"],
        g_share,
        g_share_edges,
        z_fitted,
    )
    r_inv = np.linalg.inv(np.asarray(cells["R"], dtype=float))
    g_arr = np.asarray(g, dtype=float)
    cal = np.empty_like(g_arr)
    cal[0] = r_inv[cell, 0, 0] * g_arr[0] + r_inv[cell, 0, 1] * g_arr[1]
    cal[1] = r_inv[cell, 1, 0] * g_arr[0] + r_inv[cell, 1, 1] * g_arr[1]
    if not additive:
        return cal
    c_by_band = cells.get("c_g_by_band")
    if c_by_band and g_share is not None and z_fitted is not None:
        grp = band_group(g_share, z_fitted)
        c_default = np.asarray(cells["c_g"], dtype=float)
        c_lut = np.array(
            [c_by_band.get(name, c_default) for name in BAND_GROUPS], dtype=float
        )
        return cal - c_lut[grp].T
    return cal - np.asarray(cells["c_g"], dtype=float)[:, None]


def n_response_cells(psf_size_edges, g_share_edges=None):
    """Number of response cells for ``psf_size_edges`` and optional ``g_share_edges``."""
    n_s = len(psf_size_edges) + 1
    if not g_share_edges:
        return n_s
    return (len(g_share_edges) + 2) * 2 * n_s


def response_cell(
    psf_area, psf_size_edges, g_share=None, g_share_edges=None, z_fitted=None
):
    """Index of each galaxy's response cell on one metacal image.

    ``psf_area`` is the joint fit's PSF area (2 sigma^2, arcsec^2;
    :func:`joint_psf`), binned by its Gaussian FWHM (arcsec) at
    ``psf_size_edges``. Without ``g_share_edges``, returns steps
    ``0 .. len(psf_size_edges)``. With ``g_share_edges``, crosses those
    ``n_s = len(psf_size_edges) + 1`` PSF-size steps with g's share of the
    fit's squared S/N (``0`` when absent, then ``g_share_edges``) and whether
    z is fitted (``0`` or ``1``):
    ``(g_bin * 2 + z_bin) * n_s + psf_bin``.
    """
    a = np.asarray(psf_area, dtype=float)
    fwhm = _FWHM_SCALE * np.sqrt(np.maximum(a, 0.0))
    step = np.digitize(fwhm, psf_size_edges)
    if not g_share_edges:
        return step
    if g_share is None or z_fitted is None:
        raise ValueError(
            "Response cells with g_share_edges require g_share and z_fitted."
        )
    n_s = len(psf_size_edges) + 1
    g = np.asarray(g_share, dtype=float)
    g = np.where(np.isfinite(g), g, 0.0)
    g_bin = np.digitize(g, [1e-6, *g_share_edges])
    z_bin = np.asarray(z_fitted, dtype=bool).astype(int)
    return (g_bin * 2 + z_bin) * n_s + step


def sample_response(
    record, column=None, value=None, psf_area=None, g_share=None, z_fitted=None
):
    """Return the 2 × 2 response matrix of a sample from a calibration record.

    Without ``column``, returns the whole sample's ``R``; with ``column`` and
    ``value`` (e.g. ``"TOM_BIN_ID"``, ``1``), returns that bin's ``R`` from
    ``record["bins"]``, failing if the record holds none. Where the bin's record
    holds responses in response cells (``cells``), ``psf_area``, the joint PSF
    area of each of its n galaxies (``T_PSF_FIT``), is needed (plus ``g_share``
    and ``z_fitted`` when ``g_share_edges`` is recorded) and each galaxy gets
    its cell's response, (n, 2, 2).

    A two-point function weights each galaxy by its neighbours' weights, which
    follow the PSF size and band composition as the response does. Calibrated in
    those cells, a bin's pairs respond like its mean
    (``docs/source/response_calibration.md``).
    """
    if column is None:
        if "cells" in record and psf_area is not None:
            cells = record["cells"]
            g_share_edges = cells.get("g_share_edges")
            if g_share_edges is not None and (g_share is None or z_fitted is None):
                raise ValueError(
                    "The whole sample is calibrated in joint-PSF, g-share and "
                    "z-band cells: give each galaxy's G_SHARE and Z_FITTED."
                )
            return np.array(cells["R"])[
                response_cell(
                    psf_area,
                    cells["psf_size_edges"],
                    g_share,
                    g_share_edges,
                    z_fitted,
                )
            ]
        return np.array(record["R"])
    bins = record.get("bins", {})
    if bins.get("column") != column or str(value) not in bins.get("records", {}):
        raise KeyError(
            f"The response record holds no response for the sample {column} == "
            f"{value}; that sample is calibrated with its own response, which the "
            "release build writes under the record's 'bins'."
        )
    found = bins["records"][str(value)]
    if "cells" not in found:
        if "seeing" in found:
            raise ValueError(
                f"The sample {column} == {value} carries a superseded 'seeing' "
                "response record; rebuild it with the joint-PSF response cells."
            )
        return np.array(found["R"])
    if psf_area is None:
        raise ValueError(
            f"The sample {column} == {value} is calibrated in response cells: give "
            "each galaxy's joint PSF area (the catalogue's T_PSF_FIT) as psf_area."
        )
    cells = found["cells"]
    g_share_edges = cells.get("g_share_edges")
    if g_share_edges is not None and (g_share is None or z_fitted is None):
        raise ValueError(
            f"The sample {column} == {value} is calibrated in joint-PSF, g-share "
            "and z-band cells: give each galaxy's G_SHARE and Z_FITTED as "
            "g_share and z_fitted."
        )
    return np.array(cells["R"])[
        response_cell(
            psf_area,
            cells["psf_size_edges"],
            g_share,
            g_share_edges,
            z_fitted,
        )
    ]


def recalibrate(e, response, applied=None):
    """``response^-1 applied e``: shapes ``e`` (2, n) that carry the 2 × 2
    response ``applied`` (none: raw shapes) calibrated with ``response``
    instead, one (2, 2) or each galaxy's own (n, 2, 2), before any additive
    correction."""
    g = np.asarray(e, dtype=float)
    if applied is not None:
        a = np.asarray(applied, dtype=float)
        g = np.einsum("nij,jn->in", a, g) if a.ndim == 3 else a @ g
    if np.ndim(response) == 3:
        return np.linalg.solve(response, g.T[..., None])[..., 0].T
    return np.linalg.solve(response, g)


def calibrated_shear(e, w, response, applied=None):
    """Calibrated shear of one sample: ``response^-1 applied e`` minus its
    weighted mean.

    ``e`` (2, n) are the sample's shapes and ``w`` their weights; the shapes
    carry the 2 × 2 response ``applied`` (none: raw shapes), and ``response``
    is the sample's own (:func:`sample_response`), or its galaxies'. A released catalogue's
    ``e1``, ``e2`` carry the whole sample's ``R``, so the shear of one of its
    tomographic bins is ``calibrated_shear(e, w, sample_response(record,
    "TOM_BIN_ID", k), record["R"])``.

    @sc [decision:redshifts.sample_calibration] per-sample-at-measurement
    Each sample measured is calibrated with its own response and additive
    bias.
    """
    g = recalibrate(e, response, applied)
    return g - additive_bias(g, w)["c"][:, None]


# The metacal block of a selection config


@dataclass(frozen=True)
class Weighting:
    """The cuts, cells and weights a ``metacal`` config block declares.

    ``weight_scheme`` is one of

    - ``des``: the table at ``weight_table`` (a :func:`write_table` product on
      the cells of these cuts and ``des_num_bins``) when given, else one fitted
      on the catalogue's own sums, with ``des_num_bins`` cells a side and
      ``des_min_count``;
    - ``iv``: inverse variances, with ``sigma_eps_prior`` and the unit table;
    - ``score``: weights that also depend on each galaxy's own ellipticity
      (:mod:`sp_validation.score_weight`), with the coefficients at
      ``weight_table``, relative to the repository root. Every branch's shapes
      are replaced by ``e_score`` at that branch's own S/N, size and
      ellipticity, and the table holds ``w_score``.

    ``fixed`` is the table the block names, ``None`` when it is fitted.
    """

    scheme: str
    cuts: Cuts
    edges: tuple
    estimator: str
    step: float
    min_count: int
    sigma_e: float = None
    fixed: Table = None
    score: object = None

    @classmethod
    def from_config(cls, metacal):
        """The weighting of a ``metacal`` block."""
        scheme = metacal.get("weight_scheme")
        if scheme not in ("des", "iv", "score"):
            raise ValueError(
                "The metacal block must declare weight_scheme: des, iv or score."
            )
        cuts = Cuts.from_config(metacal)
        edges = table_edges(cuts, metacal.get("des_num_bins", 20))
        fixed = score = None
        if scheme == "iv":
            fixed = unit_table(edges)._replace(snr=cuts.snr)
        elif scheme == "score":
            from . import score_weight

            if cuts.size_corr_ell:
                raise ValueError(
                    "Score weights replace the shapes that gal_size_corr_ell reads."
                )
            score = score_weight.read_table(ROOT / metacal["weight_table"])
            fixed = score_weight.cell_weights(score, cuts)
            edges = fixed[:2]
        elif metacal.get("weight_table"):
            fixed = read_table(metacal["weight_table"])
            if not all(
                len(a) == len(b) and np.allclose(a, b, rtol=1e-12, atol=0)
                for a, b in zip(fixed[:2], edges, strict=True)
            ):
                raise ValueError(
                    f"The table {metacal['weight_table']} spans other cells than "
                    "this selection's cuts and des_num_bins: select as the table's "
                    "catalogue was selected, so that no object takes an edge cell's "
                    "weight."
                )
            edges = fixed[:2]
        if fixed is not None and fixed.snr != cuts.snr:
            raise ValueError(
                f"The weight table's S/N is {fixed.snr}, the cuts' {cuts.snr}."
            )
        return cls(
            scheme,
            cuts,
            edges,
            _check_estimator(metacal.get("response_estimator", "joint")),
            metacal.get("step", 0.01),
            metacal.get("des_min_count", 3),
            metacal["sigma_eps_prior"] if scheme == "iv" else None,
            fixed,
            score,
        )

    @property
    def rule(self):
        """What :func:`estimate` and :func:`jackknife` take as their table."""
        return refit(self.min_count) if self.fixed is None else self.fixed

    def table(self, sums):
        """The table that weights the catalogue of ``sums``."""
        if self.fixed is not None:
            return self.fixed
        return fit_table(sums, self.min_count)._replace(snr=self.cuts.snr)

    def branch(self, rows, branch, *, selection=None):
        """:func:`branch_columns` with the shapes this weighting averages."""
        columns = branch_columns(rows, branch, selection=selection, snr=self.cuts.snr)
        if self.score is not None:
            from . import score_weight

            columns["g1"], columns["g2"] = score_weight.score_shapes(
                self.score, columns
            )
        return columns

    def accumulate_multi(
        self,
        rows,
        group_specs,
        *,
        preselection=None,
        return_ns=False,
    ):
        """Accumulate one or more group partitions in a single pass over the five branches.

        Evaluates each metacal image (``branch_columns``, optional score shapes,
        and ``select`` including star probability) exactly once. Each entry of
        ``group_specs`` is ``(groups, labels)``, where ``groups`` is either
        ``None``, a 1D/2D array over ``rows``, or a callable
        ``fn(branch_name, branch_cols) -> 1D array`` evaluated on preselected rows.
        """
        names = rows.dtype.names if hasattr(rows, "dtype") else rows
        if self.sigma_e is not None:
            missing = [
                f"NGMIX_G{i}_ERR_{SUFFIX[b]}"
                for b in BRANCHES
                for i in (1, 2)
                if f"NGMIX_G{i}_ERR_{SUFFIX[b]}" not in names
            ]
            if missing:
                raise ValueError(
                    "Inverse-variance weights need every metacal branch's own shape "
                    f"errors; the rows lack {missing}."
                )

        pick = None if preselection is None else np.flatnonzero(preselection)
        n_total = len(rows["NGMIX_G1_NOSHEAR"])
        n = n_total if pick is None else len(pick)
        n_size = len(self.edges[1]) - 1
        cells = (len(self.edges[0]) - 1) * n_size
        inv_2h = 1.0 / (2.0 * self.step)

        # Evaluate each of the 5 branches ONCE on preselected rows.
        # For score weights, all 5 branches' score shapes are needed for R_g on ns.
        branches_cache = (
            {b: self.branch(rows, b, selection=pick) for b in BRANCHES}
            if self.score is not None
            else {}
        )

        # Resolve static group specs upfront; callable specs are evaluated per branch.
        n_specs = len(group_specs)
        spec_labels = [None] * n_specs
        spec_groups = [None] * n_specs
        spec_dynamic = [False] * n_specs
        for s_idx, (grp, lbl) in enumerate(group_specs):
            if callable(grp):
                spec_dynamic[s_idx] = True
                spec_labels[s_idx] = lbl
                spec_groups[s_idx] = [None] * len(BRANCHES)
            else:
                g_sub = (
                    None
                    if grp is None
                    else (
                        np.asarray(grp) if pick is None else np.asarray(grp)[..., pick]
                    )
                )
                spec_labels[s_idx], spec_groups[s_idx] = _resolve_groups(
                    g_sub, lbl, len(BRANCHES), n
                )

        # If any group spec is callable, collect all 5 branches first so labels
        # match np.unique across all 5 branches when labels is None.
        if any(spec_dynamic):
            for b in BRANCHES:
                if b not in branches_cache:
                    branches_cache[b] = self.branch(rows, b, selection=pick)
            for s_idx, (grp_fn, lbl) in enumerate(group_specs):
                if not spec_dynamic[s_idx]:
                    continue
                per_b = np.asarray([grp_fn(b, branches_cache[b]) for b in BRANCHES])
                spec_labels[s_idx], spec_groups[s_idx] = _resolve_groups(
                    per_b, lbl, len(BRANCHES), n
                )

        arrays_list = [
            _empty(1 if lbl is None else len(lbl), cells) for lbl in spec_labels
        ]

        if "ns" in branches_cache:
            ns_g1 = branches_cache["ns"]["g1"]
            ns_g2 = branches_cache["ns"]["g2"]
        else:
            ns_g1 = rows["NGMIX_G1_NOSHEAR"]
            ns_g2 = rows["NGMIX_G2_NOSHEAR"]
            if pick is not None:
                ns_g1 = ns_g1[pick]
                ns_g2 = ns_g2[pick]
        e_ns_all = (ns_g1, ns_g2)

        ns_cols = None
        ns_sel = None
        for k, b in enumerate(BRANCHES):
            c = branches_cache.get(b)
            if c is None:
                c = self.branch(rows, b, selection=pick)
            sel_b = select(c, self.cuts)
            if b == "ns":
                ns_cols = c
                ns_sel = sel_b
            rows_b = np.flatnonzero(sel_b)
            if not len(rows_b):
                continue
            w_cell = cell_index(c["snr"][rows_b], self.edges[0]) * n_size + cell_index(
                c["size"][rows_b], self.edges[1]
            )
            u = (
                None
                if self.sigma_e is None
                else 1.0
                / (
                    2.0 * self.sigma_e**2
                    + c["g1_err"][rows_b] ** 2
                    + c["g2_err"][rows_b] ** 2
                )
            )
            e_ns = (e_ns_all[0][rows_b], e_ns_all[1][rows_b])
            own_shapes = e_ns if b == "ns" else (c["g1"][rows_b], c["g2"][rows_b])
            rg_vals = train_valid = train_r = train_e2 = None
            if b == "ns":
                if self.score is not None:
                    rg_vals = [
                        [
                            (
                                branches_cache[p][f"g{i + 1}"][rows_b]
                                - branches_cache[m][f"g{i + 1}"][rows_b]
                            )
                            * inv_2h
                            for p, m in PAIRS
                        ]
                        for i in range(2)
                    ]
                else:
                    ns_raw = rows_b if pick is None else pick[rows_b]
                    rg_vals = [
                        [
                            (
                                rows[f"NGMIX_G{i + 1}_{SUFFIX[p]}"][ns_raw]
                                - rows[f"NGMIX_G{i + 1}_{SUFFIX[m]}"][ns_raw]
                            )
                            * inv_2h
                            for p, m in PAIRS
                        ]
                        for i in range(2)
                    ]
                r = 0.5 * (rg_vals[0][0] + rg_vals[1][1])
                e0, e1 = e_ns
                train_valid = np.isfinite(r) & np.isfinite(e0) & np.isfinite(e1)
                train_r = r[train_valid]
                train_e2 = 0.5 * (e0[train_valid] ** 2 + e1[train_valid] ** 2)

            for s_idx in range(n_specs):
                _accumulate_branch_into(
                    arrays_list[s_idx],
                    k,
                    b,
                    spec_groups[s_idx][k],
                    rows_b,
                    w_cell,
                    cells,
                    e_ns,
                    own_shapes,
                    u,
                    rg_vals,
                    train_valid,
                    train_r,
                    train_e2,
                )

        sums_out = [
            Sums(arrs, tuple(self.edges), lbl, self.step, self.sigma_e)
            for arrs, lbl in zip(arrays_list, spec_labels, strict=True)
        ]
        if return_ns:
            return sums_out, ns_cols, ns_sel
        return sums_out

    def accumulate(self, rows, **kwargs):
        """:func:`accumulate` of ``rows`` under these cuts and weights;
        ``preselection``, ``groups`` and ``labels`` are its arguments."""
        preselection = kwargs.get("preselection")
        groups = kwargs.get("groups")
        labels = kwargs.get("labels")
        (sums,) = self.accumulate_multi(
            rows, [(groups, labels)], preselection=preselection
        )
        return sums


# A catalogue held in memory


def calibrate_catalogue(rows, metacal, *, preselection=None, groups=None):
    """Calibrate catalogue rows under a ``metacal`` config block.

    The block declares the cuts and the weights (:class:`Weighting`).
    ``additive_correction: false`` (constant-shear simulations) leaves ``c_e``
    in the calibrated shapes.

    Returns a dict: ``sums``, ``table``, ``result`` (:func:`estimate`), with
    ``groups`` also ``jackknife`` (:func:`jackknife`; a self-fitted table is
    refitted per deletion), and for the selected no-shear rows their
    positions ``index`` in ``rows``, weights ``w``, uncalibrated shapes ``g``
    (2, n), calibrated shapes ``e`` (2, n) and per-object response ``R_g``
    (2, 2, n).
    """
    weighting = Weighting.from_config(metacal)
    sums = weighting.accumulate(rows, preselection=preselection, groups=groups)
    table = weighting.table(sums)
    result = estimate(sums, table, estimator=weighting.estimator)
    out = dict(sums=sums, table=table, result=result)
    if groups is not None:
        out["jackknife"] = jackknife(
            sums, weighting.rule, estimator=weighting.estimator
        )

    n = len(rows["NGMIX_G1_NOSHEAR"])
    rows_in = np.arange(n) if preselection is None else np.flatnonzero(preselection)
    ns = weighting.branch(rows, "ns", selection=rows_in)
    index = rows_in[select(ns, weighting.cuts)]
    columns = {b: weighting.branch(rows, b, selection=index) for b in BRANCHES}
    g = np.array([columns["ns"]["g1"], columns["ns"]["g2"]])
    out.update(
        index=index,
        w=weights(table, columns["ns"], weighting.sigma_e),
        g=g,
        e=calibrate(g, result, metacal.get("additive_correction", True)),
        R_g=shear_response(columns, sums.step),
    )
    return out
