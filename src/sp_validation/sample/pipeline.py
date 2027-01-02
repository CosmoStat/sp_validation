"""Build a calibrated shear sample from a recipe through LSDB, and provide the
one shared selection, accumulation, response and calibration engine used by the
released shear sample, the 3x2pt's sources, and tile/chip mean diagnostics.

A recipe (``config/calibration/sample/``) names the shape catalogue (and
optionally its snapshot), the selection config and the output directory; its
optional ``without_cuts`` lists selection columns whose cut is not applied. A
Lightcone recipe lays the settings of the universe's options (``--options``,
``--select``) over it. ``run`` makes two LSDB passes over the shape catalogue's
HEALPix pixels:

1. Select each pixel's galaxies and accumulate per-(tile, weight-cell) sums and
   (when ``psf_size_edges`` is configured) per-(response-cell, weight-cell) sums,
   cut flow, per-cell second moments and occupied footprint pixels. Fit the
   weight table (if DES), response ``R`` (global and in 32 joint-PSF, g-share
   and z-fitted response cells when configured), additive bias (per fitted-band
   group when ``g_share_edges`` is configured), delete-one-tile jackknife
   covariance and exact survey statistics.
2. Calibrate each pixel's selected galaxies and write ``catalogs/calibrated/``
   via :func:`sp_validation.hats.write_hats`, carrying the snapshot (when
   present) and ``calibration`` record in ``hats.properties``, alongside
   ``masks/footprint-nside<N>-ring.fits``.
"""

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from .. import (
    io,
    response,
    seen_only_in_r,
    star_probability,
)
from ..assembly.object_id import OBJECT_ID, SLOT, object_ids
from ..data_roots import load_yaml
from ..hats import ROOT, code_commit, dask_client, write_hats
from ..nz import inputs as nz_inputs

SPATIAL_INDEX_COLUMN = "_healpix_29"

SUBARU_PSF_RECONV = tuple(f"NGMIX_T_PSF_RECONV_{band}" for band in response.SUBARU)
SUBARU_FITTED = tuple(f"NGMIX_HSC_{band}_NOSHEAR" for band in response.SUBARU)
#: Unsheared photometry and photo-z columns carried by the released shear sample
#: when the input catalogue provides per-image aperture photometry: enough to cut
#: on magnitude and photo-z without copying the four sheared branches.
NOSHEAR_PHOTOMETRY = (
    "MAG_r",
    nz_inputs.OF_IMAGE[0].format(response.SUFFIX["ns"]),
    *(f"FLUX_AP_{band}_NOSHEAR" for band in nz_inputs.BANDS),
    *(f"FLUXERR_AP_{band}_NOSHEAR" for band in nz_inputs.BANDS),
)
MIN_TILES_FOR_CELLS = 100
MIN_STEP_SHARE = 0.002


def classification_galaxy_overlap_ra_dec(*args, **kwargs):
    """Lazy wrapper around :func:`sp_validation.galaxy.classification_galaxy_overlap_ra_dec`."""
    from ..galaxy import classification_galaxy_overlap_ra_dec as _fn

    return _fn(*args, **kwargs)


def columns(scheme, available=()):
    """The calibrated catalogue's columns; its weights are ``w_<scheme>``.

    ``NGMIX_SLOT`` is included when the catalogue was detected per metacal image,
    so ``(OBJECT_ID, NGMIX_SLOT)`` joins the uncut catalogue 1-to-1. Unsheared
    aperture photometry (``NOSHEAR_PHOTOMETRY``: ``MAG_r``, ``Z_PHOT_NOSHEAR``,
    and the six-band ``FLUX_AP_*_NOSHEAR`` / ``FLUXERR_AP_*_NOSHEAR``) is carried
    when present so downstream users can cut on magnitude and photo-z without
    copying redshift bins or the sheared metacal branches.

    @sc [decision:catalogue.recalibration_columns] calibrated-keeps-base-columns
    Five-branch metacalibration columns stay in the comprehensive HATS
    catalogue rather than being copied into ``catalogs/calibrated/``.
    """
    phot = NOSHEAR_PHOTOMETRY if nz_inputs.of_each_image(available) else ()
    return (
        "RA",
        "Dec",
        "e1",
        "e2",
        f"w_{scheme}",
        "e1_PSF",
        "e2_PSF",
        "T_PSF",
        "T_PSF_FIT",
        "G_SHARE",
        "Z_FITTED",
        "SIZE_RATIO",
        "SNR",
        "N_EPOCH",
        "TILE_KEY",
        "TILE_ID",
        "NUMBER",
        OBJECT_ID,
        *((SLOT,) if per_image_detection(available) else ()),
        *phot,
        SPATIAL_INDEX_COLUMN,
    )


_METACAL_QUANTITIES = ("FLAGS", "G1", "G2", "T", "T_PSF_RECONV")
_SNR_QUANTITIES = {"FLUX/FLUX_ERR": ("FLUX", "FLUX_ERR"), "NGMIX_SNR": ("SNR",)}
_SOURCE = {
    "RA": "XWIN_WORLD",
    "Dec": "YWIN_WORLD",
    "mag": "MAG_AUTO",
    "e1_PSF": "NGMIX_G1_PSF_ORIG_NOSHEAR",
    "e2_PSF": "NGMIX_G2_PSF_ORIG_NOSHEAR",
    "T_PSF": "NGMIX_T_PSF_ORIG_NOSHEAR",
}
PRIMARY = "PRIMARY"
_METACAL_STAGE = "metacal (S/N, size, flags)"
_COL_DTYPES = {
    "N_EPOCH": "int16",
    "TILE_KEY": "int32",
    "NUMBER": "int32",
    OBJECT_ID: "int64",
    SLOT: "int16",
    "Z_FITTED": "bool",
    **{c: "float32" for c in NOSHEAR_PHOTOMETRY},
}


def _sources(available):
    """The columns behind the derived ones. A catalogue detected on each metacal
    image places every row at ``RA``, ``DEC``; ``XWIN_WORLD``, ``YWIN_WORLD``
    are the tile object's."""
    return {**_SOURCE, "RA": "RA", "Dec": "DEC"} if "DEC" in available else _SOURCE


def tile_key(tile_id):
    """Return tile IDs (strings ``"194.248"`` or floats) as integers, 194248."""
    return np.rint(np.asarray(tile_id, dtype=np.float64) * 1000).astype(np.int64)


def per_image_detection(available):
    """Whether a catalogue with the columns ``available`` was detected on each
    metacal image separately."""
    return SLOT in available


_PRIMARY_Y_MAX = 345
_PRIMARY_DEC0 = np.arange(_PRIMARY_Y_MAX, dtype=np.float64) * 0.5 - 90.0
_PRIMARY_COS = np.array([math.cos(math.radians(d)) for d in _PRIMARY_DEC0])
_PRIMARY_XMAX = np.array(
    [math.ceil(720.0 * c) - 1 for c in _PRIMARY_COS], dtype=np.int64
)
_PRIMARY_SEAM = np.where(
    _PRIMARY_XMAX > 0,
    (_PRIMARY_XMAX / (2.0 * _PRIMARY_COS) + 360.0) * 0.5,
    0.0,
)


def primary_mask(tile_id, ra, dec):
    """Fixed-grid primary cell of each row's CFIS/UNIONS tile, identical to
    ShapePipe's ``tile_universe.primary_mask``.

    Tile ``x.y`` owns ``[dec0 - 0.25, dec0 + 0.25)`` (``dec0 = y/2 - 90``) and
    the circularly wrapped RA midpoint interval between ``x - 1`` and ``x + 1``
    regardless of which neighbour tiles were processed.
    """
    keys = tile_key(tile_id)
    if not len(keys):
        return np.zeros(0, dtype=bool)
    x = keys // 1000
    y = keys % 1000
    bad_y = (x < 0) | (y < 0) | (y >= _PRIMARY_Y_MAX)
    if np.any(bad_y):
        i = int(np.flatnonzero(bad_y)[0])
        raise ValueError(
            f"Tile {int(x[i]):03d}.{int(y[i]):03d} is outside the UNIONS tile universe"
        )
    x_max = _PRIMARY_XMAX[y]
    bad_x = x > x_max
    if np.any(bad_x):
        i = int(np.flatnonzero(bad_x)[0])
        raise ValueError(
            f"Tile {int(x[i]):03d}.{int(y[i]):03d} is outside the UNIONS tile universe"
        )

    ra_mod = np.asarray(ra, dtype=np.float64) % 360.0
    dec_arr = np.asarray(dec, dtype=np.float64)
    dec0 = _PRIMARY_DEC0[y]
    in_dec = (dec_arr >= dec0 - 0.25) & (dec_arr < dec0 + 0.25)

    inv_2cos = 0.5 / _PRIMARY_COS[y]
    ra_seam = _PRIMARY_SEAM[y]
    ra_hi = np.where(x == x_max, ra_seam, (x + 0.5) * inv_2cos)
    ra_lo = (x - 0.5) * inv_2cos

    in_ra = np.where(
        x_max <= 0,
        np.isfinite(ra_mod),
        np.where(
            x == 0,
            (ra_mod >= ra_seam) | (ra_mod < ra_hi),
            (ra_mod >= ra_lo) & (ra_mod < ra_hi),
        ),
    )
    return in_dec & in_ra


def source_columns(
    selection, available=(), *, metacal_only_noshear=False, need_branch_photometry=False
):
    """Return the catalogue columns the build of ``selection`` reads.

    A catalogue detected on each metacal image must not be cut on a fit on all
    five: that removes the detection response, and biases m by -0.006.

    ``available`` names the catalogue's columns; ``PRIMARY`` and ``OBJECT_ID``
    are read when they are among them. A cut on a CCD list
    (``selection["ccds"]``) reads each object's epochs, and a cut on
    ``SEEN_ONLY_IN_R`` or on the star probability its photometry. A cut on a mask
    that ``available`` lacks and ``selection["maps"]`` holds reads the sky map.
    When per-image aperture photometry is present, its unsheared columns are
    read (and all five branches' when ``need_branch_photometry`` is true).
    """
    if "dat_ext" in selection:
        from .. import masks

        cuts = [cut["col_name"] for cut in masks.catalogue_cuts(selection)]
    else:
        cuts = [cut["col_name"] for cut in (selection.get("dat") or [])]
    matched = {"NGMIX_MCAL_TYPES_FAIL", "NGMIX_MCAL_FLAGS"} & set(cuts)
    if matched and per_image_detection(available):
        raise ValueError(
            f"This catalogue was detected on each metacal image (NGMIX_SLOT), and "
            f"the selection cuts on {sorted(matched)}, a fit on all five images. "
            "Select with config/calibration/mask_per_image_detection.yaml, or "
            "mask_per_image_detection_im_sim.yaml for simulations."
        )
    lists = selection.get("ccds") or {}
    circle_lists = selection.get("circles") or {}
    polygon_lists = selection.get("polygons") or {}
    sky_maps = selection.get("maps") or {}
    names = [
        name
        for name in cuts
        if name not in ("overlap", seen_only_in_r.COLUMN)
        and name not in _SOURCE
        and name not in lists
        and name not in circle_lists
        and name not in polygon_lists
        and not (available and name not in available and name in sky_maps)
    ]
    if seen_only_in_r.COLUMN in cuts:
        names += seen_only_in_r.columns(available)
    if any(name in lists for name in cuts):
        from .. import ccds

        names += ccds.EPOCH_COLUMNS
    if "overlap" in cuts and PRIMARY in available:
        names.append(PRIMARY)
    branches = ("ns",) if metacal_only_noshear else response.BRANCHES
    band_snr = {
        f"NGMIX_SNR_{band}_{response.SUFFIX[b]}"
        for band in ("R", *response.SUBARU)
        for b in branches
    }
    names += {
        OBJECT_ID,
        SLOT,
        *SUBARU_PSF_RECONV,
        *SUBARU_FITTED,
        *band_snr,
    } & set(available)
    metacal_cuts = response.Cuts.from_config(selection["metacal"])
    if metacal_cuts.star_prob_max is not None:
        photometry = {
            name
            for b in branches
            for name in star_probability.photometry_columns(response.SUFFIX[b])
        } | {f"NGMIX_SNR_{response.SUFFIX[b]}" for b in branches}
        names += photometry & set(available) if available else photometry
    if available and nz_inputs.of_each_image(available):
        phot_branches = branches if need_branch_photometry else ("ns",)
        for b in phot_branches:
            names += nz_inputs.photometry_columns(available, branch=b)
    snr = _SNR_QUANTITIES[metacal_cuts.snr]
    metacal = [
        f"NGMIX_{q}_{response.SUFFIX[b]}"
        for b in branches
        for q in _METACAL_QUANTITIES + snr
    ]
    names += ["TILE_ID", "NUMBER", "N_EPOCH", *_sources(available).values(), *metacal]
    return sorted(set(names))


def with_derived(data, tiles):
    """Return ``data``'s columns with ``RA``, ``Dec``, ``mag``, ``e*_PSF``,
    ``T_PSF``, and ``overlap``.

    @sc [decision:catalogue.overlap_cut] overlap-neighbours-are-snapshot-tiles
    A tile's neighbours are looked up among ``tiles``, every tile of the
    snapshot, never among the tiles of the rows in hand.
    """
    names = data.dtype.names if hasattr(data, "dtype") else tuple(data.keys())
    columns = {name: data[name] for name in names}
    source = _sources(names)
    columns.update({name: data[column] for name, column in source.items()})
    if PRIMARY in names:
        # Use ShapePipe's rule-fixed per-tile sky-cell flag directly when present.
        columns["overlap"] = np.asarray(data[PRIMARY], dtype=bool)
    elif per_image_detection(names) and "DEC" in names:
        # Raw per-image tile catalogues use the same fixed-cell rule as HATS PRIMARY.
        columns["overlap"] = primary_mask(
            data["TILE_ID"], columns["RA"], columns["Dec"]
        )
    else:
        columns["overlap"] = classification_galaxy_overlap_ra_dec(
            data, source["RA"], source["Dec"], tiles=tiles
        )
    return columns


def preselect(data, selection, tiles):
    """Return derived columns and cumulative boolean masks after each selection cut."""
    from .. import masks

    columns = with_derived(data, tiles)
    n_rows = len(data) if hasattr(data, "dtype") else len(next(iter(columns.values())))
    kept = [np.ones(n_rows, dtype=bool)]
    for cut in masks.get_masks_from_config(selection, columns)[0]:
        kept.append(kept[-1] & np.asarray(cut._mask, dtype=bool))
    return columns, kept


def assign_fiveband_bins(data, branch, bin_edges):
    """Assign 0-based tomographic bin (-1 if unbinned) from our own per-image
    five-band photometry (``Z_PHOT_<TYPE>`` and ``FLUX_AP_<band>_<TYPE>``)."""
    mags, photoz = nz_inputs.row_photometry(data, branch=branch)
    seen = (
        np.isfinite(mags[:, 0])
        & np.isfinite(mags[:, 1])
        & np.isfinite(mags[:, 2])
        & np.isfinite(mags[:, 3])
        & (np.isfinite(mags[:, 4]) | np.isfinite(mags[:, 5]))
        & np.isfinite(photoz)
    )
    n = len(photoz)
    bins = np.full(n, -1, dtype=np.int8)
    if not np.any(seen):
        return bins
    idx = np.digitize(photoz[seen], bin_edges) - 1
    n_bins = len(bin_edges) - 1
    in_range = (idx >= 0) & (idx < n_bins)
    out = np.full(idx.shape, -1, dtype=np.int8)
    out[in_range] = idx[in_range]
    bins[seen] = out
    return bins


def _with_r_limit(data, r_limit, branches=response.BRANCHES):
    """Return a shallow dict copy of ``data`` with rows fainter than ``r_limit``
    flagged on each branch in ``branches``."""
    if r_limit is None:
        return data
    names = data.dtype.names if hasattr(data, "dtype") else tuple(data.keys())
    copy = {name: data[name] for name in names}
    nz_inputs.cut_on_r(copy, r_limit, branches=branches)
    return copy


def _selected_rows(columns, ns, keep, *, ns_keep=None, bins=None):
    names = ["RA", "Dec", "e1_PSF", "e2_PSF", "T_PSF", "N_EPOCH", "TILE_ID", "NUMBER"]
    names += [c for c in (OBJECT_ID, SLOT) if c in columns]
    rows = {name: columns[name][keep] for name in names}
    nk = keep if ns_keep is None else ns_keep
    rows.update(
        T_PSF_FIT=ns["psf_area"][nk],
        G_SHARE=ns["g_share"][nk],
        Z_FITTED=ns["z_fitted"][nk],
        g1=ns["g1"][nk],
        g2=ns["g2"][nk],
        SNR=ns["snr"][nk],
        SIZE_RATIO=ns["size"][nk],
    )
    if nz_inputs.of_each_image(columns):
        ns_phot = nz_inputs.photometry_columns(columns, branch="ns")
        for col in ns_phot:
            rows[col] = np.asarray(columns[col][keep], dtype=np.float32)
        mags, _ = nz_inputs.row_photometry(
            {col: rows[col] for col in ns_phot}, branch="ns"
        )
        rows["MAG_r"] = mags[:, nz_inputs.BANDS.index("r")].astype(np.float32)
    if bins is not None:
        rows["bin"] = np.asarray(bins[nk], dtype=np.int8)
    return rows


def select_noshear(data, selection, tiles, *, r_limit=None, bin_edges=None):
    """Select no-shear galaxies of ``data`` and return ``(indices, rows)``.

    Used by Pass 2 of the shear sample build and by tile/chip diagnostics so
    every consumer applies the exact same cuts and score shapes.
    """
    data = _with_r_limit(data, r_limit, branches=("ns",))
    columns, kept = preselect(data, selection, tiles)
    pick = np.flatnonzero(kept[-1])
    if not len(pick):
        return np.empty(0, dtype=np.intp), None
    weighting = response.Weighting.from_config(selection["metacal"])
    ns = weighting.branch(data, "ns", selection=pick)
    sel_ns = response.select(ns, weighting.cuts)
    if not np.any(sel_ns):
        return np.empty(0, dtype=np.intp), None
    bins = None
    if bin_edges is not None:
        data_pick = {k: data[k][pick] for k in nz_inputs.photometry_columns(data, "ns")}
        bins = assign_fiveband_bins(data_pick, "ns", bin_edges)
    keep_idx = pick[sel_ns]
    return keep_idx, _selected_rows(columns, ns, keep_idx, ns_keep=sel_ns, bins=bins)


def _cell_groups(data, pick, psf_size_edges, g_share_edges, bin_edges):
    """Per-branch group indices ``(5, n_pick)`` for response cells and optional bins.

    Without ``bin_edges``: ``cell`` in ``0 .. n_cells - 1``.
    With ``bin_edges``: ``(bin + 1) * n_cells + cell``, where ``bin == -1``
    (unbinned) sits at slot 0 and ``bin == 0 .. n_bins - 1`` sit at slots
    ``1 .. n_bins``, so summing slots ``0 .. n_bins`` recovers ``"all"``.
    """
    n_cells = (
        response.n_response_cells(psf_size_edges, g_share_edges)
        if psf_size_edges is not None
        else 1
    )
    groups = []
    bins_ns = None
    if bin_edges is not None:
        phot_cols = sorted(
            {
                c
                for b in response.BRANCHES
                for c in nz_inputs.photometry_columns(data, b)
            }
        )
        data_pick = {c: data[c][pick] for c in phot_cols}
    for br in response.BRANCHES:
        if psf_size_edges is not None:
            area, g_share, z_fit = response.joint_psf(data, br, selection=pick)
            cell = response.response_cell(
                area, psf_size_edges, g_share, g_share_edges, z_fit
            ).astype(np.int64)
        else:
            cell = np.zeros(len(pick), dtype=np.int64)
        if bin_edges is not None:
            b_arr = assign_fiveband_bins(data_pick, br, bin_edges)
            if br == "ns":
                bins_ns = b_arr
            groups.append((b_arr.astype(np.int64) + 1) * n_cells + cell)
        else:
            groups.append(cell)
    return np.asarray(groups, dtype=np.int64), bins_ns


def select(
    data,
    selection,
    tiles=None,
    *,
    r_limit=None,
    bin_edges=None,
    tile_sums=True,
):
    """Select galaxies of ``data`` and reduce them to cut flow, sums and selected rows.

    @sc [decision:catalogue.sample_wide_calibration] sample-sums-add-over-chunks
    ``sums`` of disjoint sets of rows add to those of their union
    (``Sums.gather``), so the sample's one table, response and additive bias
    do not depend on how the catalogue is cut into pixels.
    """
    data = _with_r_limit(data, r_limit)
    key = tile_key(data["TILE_ID"])
    if tiles is not None:
        keys = tile_key(tiles)
        tile = np.searchsorted(keys, key)
        if len(keys) == 0 or np.any(keys[np.minimum(tile, len(keys) - 1)] != key):
            raise ValueError("the catalogue holds a tile the snapshot does not list")
    else:
        keys = None
        tile = None

    columns, kept = preselect(data, selection, tiles)
    flow = (
        [np.bincount(tile[keep], minlength=len(keys)) for keep in kept]
        if keys is not None
        else [int(keep.sum()) for keep in kept]
    )
    keep = kept[-1]
    pick = np.flatnonzero(keep)

    metacal = selection["metacal"]
    weighting = response.Weighting.from_config(metacal)
    psf_size_edges = metacal.get("psf_size_edges")
    g_share_edges = metacal.get("g_share_edges")
    want_cells = psf_size_edges is not None or bin_edges is not None

    group_specs = []
    tile_spec_idx = None
    cell_spec_idx = None
    if tile_sums:
        tile_spec_idx = len(group_specs)
        group_specs.append((key, None))

    bins_ns = None
    if want_cells:
        cell_spec_idx = len(group_specs)
        if len(pick):
            n_cells = (
                response.n_response_cells(psf_size_edges, g_share_edges)
                if psf_size_edges is not None
                else 1
            )
            data_phot = None
            if bin_edges is not None:
                phot_cols = sorted(
                    {
                        c
                        for b in response.BRANCHES
                        for c in nz_inputs.photometry_columns(data, b)
                    }
                )
                data_phot = {c: data[c][pick] for c in phot_cols}

            def _branch_cell_group(br, c_cols):
                nonlocal bins_ns
                if psf_size_edges is not None:
                    cell = response.response_cell(
                        c_cols["psf_area"],
                        psf_size_edges,
                        c_cols["g_share"],
                        g_share_edges,
                        c_cols["z_fitted"],
                    ).astype(np.int64)
                else:
                    cell = np.zeros(len(pick), dtype=np.int64)
                if bin_edges is not None:
                    b_arr = assign_fiveband_bins(data_phot, br, bin_edges)
                    if br == "ns":
                        bins_ns = b_arr
                    return (b_arr.astype(np.int64) + 1) * n_cells + cell
                return cell

            group_specs.append((_branch_cell_group, None))
        else:
            if bin_edges is not None:
                bins_ns = np.empty(0, dtype=np.int8)
            group_specs.append((np.zeros((5, len(keep)), dtype=np.int64), None))

    if group_specs:
        sums_list, ns, sel_ns = weighting.accumulate_multi(
            data, group_specs, preselection=keep, return_ns=True
        )
        sums = sums_list[tile_spec_idx] if tile_spec_idx is not None else None
        cell_sums = sums_list[cell_spec_idx] if cell_spec_idx is not None else None
    else:
        sums = None
        cell_sums = None
        ns = weighting.branch(data, "ns", selection=pick)
        sel_ns = response.select(ns, weighting.cuts)

    keep_idx = pick[sel_ns]
    if keys is not None:
        flow.append(np.bincount(tile[keep_idx], minlength=len(keys)))
    else:
        flow.append(int(len(keep_idx)))
    return dict(
        flow=np.array(flow),
        sums=sums,
        cell_sums=cell_sums,
        rows=_selected_rows(columns, ns, keep_idx, ns_keep=sel_ns, bins=bins_ns),
    )


def _split_cell_sums(cell_sums, n_cells, n_bins):
    """Extract ``"all"`` cell sums and per-bin cell sums ``[bin1, ..., binN]``
    from ``cell_sums`` gathered over ``(n_bins + 1) * n_cells`` groups."""
    from dataclasses import replace

    all_arrays = {
        k: sum(v[..., b * n_cells : (b + 1) * n_cells, :] for b in range(n_bins + 1))
        for k, v in cell_sums.arrays.items()
    }
    all_sums = replace(cell_sums, arrays=all_arrays, labels=np.arange(n_cells))
    bin_sums = [
        replace(
            cell_sums,
            arrays={
                k: v[..., (b + 1) * n_cells : (b + 2) * n_cells, :]
                for k, v in cell_sums.arrays.items()
            },
            labels=np.arange(n_cells),
        )
        for b in range(n_bins)
    ]
    return all_sums, bin_sums


def fit_calibration(
    sums,
    selection,
    *,
    cell_sums=None,
    n_tiles=None,
    min_tiles_for_cells=MIN_TILES_FOR_CELLS,
    min_step_share=MIN_STEP_SHARE,
    bin_edges=None,
    compute_jackknife=True,
):
    """Fit weight table, global and per-cell responses, additive biases, and
    optional tomographic bin records from gathered sums.

    Returns ``(table, estimate, record, bin_records)``.
    """
    metacal = selection["metacal"]
    weighting = response.Weighting.from_config(metacal)
    psf_size_edges = metacal.get("psf_size_edges")
    g_share_edges = metacal.get("g_share_edges")
    n_cells = (
        response.n_response_cells(psf_size_edges, g_share_edges)
        if psf_size_edges is not None
        else 1
    )

    if cell_sums is not None and bin_edges is not None:
        all_cell_sums, per_bin_sums = _split_cell_sums(
            cell_sums, n_cells, len(bin_edges) - 1
        )
    else:
        all_cell_sums, per_bin_sums = cell_sums, None

    base_sums = sums if sums is not None else all_cell_sums
    table = weighting.table(base_sums)
    estimate = response.estimate(base_sums, table, estimator=weighting.estimator)
    covariance = None
    if (
        compute_jackknife
        and sums is not None
        and sums.labels is not None
        and len(sums.labels) >= 2
    ):
        _, _, covariance = response.jackknife(
            sums, weighting.rule, estimator=weighting.estimator
        )
    cal_record = response.record(estimate, weighting.scheme, covariance)
    apply_cells = (n_tiles is None) or (n_tiles >= min_tiles_for_cells)

    if psf_size_edges is not None and all_cell_sums is not None:
        cal_record["cells"] = response.cell_responses(
            all_cell_sums,
            table,
            psf_size_edges,
            estimator=weighting.estimator,
            g_share_edges=g_share_edges,
            min_share=min_step_share,
            apply_cells=apply_cells,
        )

    bin_records = None
    if per_bin_sums is not None:
        bin_records = {}
        w_vec = table.w.ravel()
        for b_idx, b_sums in enumerate(per_bin_sums):
            b_den = b_sums.arrays["weight"].sum(axis=-2) @ w_vec
            if not np.all(np.isfinite(b_den) & (b_den > 0)):
                b_counts = b_sums.arrays["count"].sum(axis=(-2, -1))
                bin_records[f"bin{b_idx + 1}"] = dict(
                    R=cal_record["R"],
                    c_e=[0.0, 0.0],
                    c_g=[0.0, 0.0],
                    weights=weighting.scheme,
                    response_estimator=weighting.estimator,
                    branch_counts={
                        b: int(c)
                        for b, c in zip(response.BRANCHES, b_counts, strict=True)
                    },
                    branch_weight_sums={
                        b: float(v)
                        for b, v in zip(response.BRANCHES, b_den, strict=True)
                    },
                    count=int(b_counts[0]),
                    weight=float(b_den[0]),
                )
                continue
            b_est = response.estimate(b_sums, table, estimator=weighting.estimator)
            b_rec = response.record(b_est, weighting.scheme)
            b_rec["count"] = int(b_est["counts"]["ns"])
            b_rec["weight"] = float(b_est["weight_sums"]["ns"])
            if psf_size_edges is not None:
                b_rec["cells"] = response.cell_responses(
                    b_sums,
                    table,
                    psf_size_edges,
                    estimator=weighting.estimator,
                    g_share_edges=g_share_edges,
                    min_share=min_step_share,
                    apply_cells=apply_cells,
                )
            bin_records[f"bin{b_idx + 1}"] = b_rec

    return table, estimate, cal_record, bin_records


def accumulate_catalogue(path, selection, *, subsamples=None, extra_keep=None):
    """Accumulate per-tile :class:`~sp_validation.response.Sums` directly from
    a raw ShapePipe catalogue (such as an image-simulation ``final_cat_*.hdf5``
    or a HATS collection) under ``selection``."""
    weighting = response.Weighting.from_config(selection["metacal"])
    with io.Catalogue(path) as catalogue:
        columns = source_columns(selection, catalogue.whole.dtype.names)
        if weighting.sigma_e is not None:
            columns = sorted(
                set(columns)
                | {
                    f"NGMIX_G{i}_ERR_{response.SUFFIX[b]}"
                    for b in response.BRANCHES
                    for i in (1, 2)
                }
            )
        chunk_keys = sorted(catalogue.chunks)
        try:
            for k in chunk_keys:
                float(k)
            tiles = chunk_keys
        except ValueError:
            tiles = sorted(
                {f"{float(t):07.3f}" for t in np.unique(catalogue.whole["TILE_ID"])}
            )
        parts = []
        sub_parts = None
        for chunk in catalogue.chunks.values():
            data = chunk.to_structured(columns)
            derived, kept = preselect(data, selection, tiles)
            keep = kept[-1]
            if extra_keep is not None:
                keep = keep & np.asarray(extra_keep(derived, keep), dtype=bool)
            groups = tile_key(data["TILE_ID"])
            parts.append(weighting.accumulate(data, preselection=keep, groups=groups))
            if subsamples is not None:
                masks_chunk = subsamples(derived, keep)
                if sub_parts is None:
                    sub_parts = {key: [] for key in masks_chunk}
                for key, sub_mask in masks_chunk.items():
                    sub_parts[key].append(
                        weighting.accumulate(data, preselection=sub_mask, groups=groups)
                    )
    tile_keys = tile_key(tiles)
    global_sums = response.Sums.gather(parts, tile_keys)
    if subsamples is None:
        return global_sums
    return global_sums, {
        key: response.Sums.gather(sp, tile_keys)
        for key, sp in (sub_parts or {}).items()
    }


def calibrate_rows(rows, table, record):
    """Return calibrated ``(e1, e2, w)`` for selected ``rows`` using ``table``
    and ``record`` (single ``R`` or 32-cell ``record["cells"]``)."""
    e1, e2 = response.calibrate_sample(
        np.array([rows["g1"], rows["g2"]], dtype=float),
        record,
        psf_area=rows.get("T_PSF_FIT"),
        g_share=rows.get("G_SHARE"),
        z_fitted=rows.get("Z_FITTED"),
    )
    w = table.evaluate(rows["SNR"], rows["SIZE_RATIO"])
    return e1, e2, w


def calibrate(rows, table, estimate):
    """Return the calibrated Arrow table of selected ``rows``.

    @sc [decision:catalogue.additive_bias,decision:catalogue.leakage_correction] calibrated-e-is-inverse-R-of-centred-g
    ``(e1, e2)`` are calibrated by :func:`response.calibrate_sample` (either
    ``R⁻¹ (g − c_e)`` with the sample's one ``R`` and ``c_e``, or per response
    cell with per-band-group additive bias when ``cells`` is recorded), and
    ``w_<scheme>`` is the sample's table at the galaxy's own S/N and size.
    """
    import pyarrow as pa
    from hats.pixel_math.spatial_index import compute_spatial_index

    e1, e2, w = calibrate_rows(rows, table, estimate)
    healpix = compute_spatial_index(rows["RA"], rows["Dec"])
    out = dict(
        rows,
        e1=e1,
        e2=e2,
        N_EPOCH=np.asarray(rows["N_EPOCH"], dtype=np.int16),
        TILE_KEY=tile_key(rows["TILE_ID"]).astype(np.int32),
        **{
            f"w_{table.scheme}": w,
            OBJECT_ID: object_ids(rows),
            SPATIAL_INDEX_COLUMN: healpix,
        },
    )
    order = np.argsort(healpix, kind="stable")
    if SLOT in rows:
        out[SLOT] = np.asarray(rows[SLOT], dtype=np.int16)
    names = columns(table.scheme, rows)
    return pa.table({name: out[name] for name in names}).take(order)


def _frame_to_columns(frame):
    """The numpy columns of ``frame``; a null is NaN, -1 or False by its type."""
    import pandas as pd

    def null(dtype):
        if pd.api.types.is_float_dtype(dtype):
            return np.nan
        return -1 if pd.api.types.is_integer_dtype(dtype) else False

    return {
        c: frame[c].to_numpy(na_value=null(frame[c].dtype))
        if frame[c].isna().any()
        else frame[c].to_numpy()
        for c in frame.columns
    }


def _empty_frame(scheme, available):
    import pandas as pd

    cols = {
        c: pd.Series([], dtype=f"{_COL_DTYPES.get(c, 'double')}[pyarrow]")
        for c in columns(scheme, available)[:-1]
    }
    return pd.DataFrame(
        cols, index=pd.Index([], dtype="int64[pyarrow]", name=SPATIAL_INDEX_COLUMN)
    )


def _measure_partition(frame, selection, tiles, edges, nside, r_limit=None):
    import healpy as hp
    import pandas as pd

    if not len(frame):
        return pd.DataFrame({"res": pd.Series([], dtype=object)})
    data = _frame_to_columns(frame)
    result = select(data, selection, tiles, r_limit=r_limit)
    rows = result.pop("rows")
    n_size = len(edges[1]) - 1
    nw = (len(edges[0]) - 1) * n_size
    wcell = response.cell_index(rows["SNR"], edges[0]) * n_size + response.cell_index(
        rows["SIZE_RATIO"], edges[1]
    )
    metacal = selection["metacal"]
    psf_edges = metacal.get("psf_size_edges")
    g_edges = metacal.get("g_share_edges")
    if psf_edges is not None:
        n_rcells = response.n_response_cells(psf_edges, g_edges)
        rcell = response.response_cell(
            rows["T_PSF_FIT"], psf_edges, rows["G_SHARE"], g_edges, rows["Z_FITTED"]
        )
    else:
        n_rcells = 1
        rcell = np.zeros(len(wcell), dtype=np.int64)
    joint_idx = rcell * nw + wcell
    n_joint = n_rcells * nw
    g1, g2 = rows["g1"], rows["g2"]
    result["moments"] = np.vstack(
        [
            np.bincount(joint_idx, minlength=n_joint).astype(np.float64),
            *(
                np.bincount(joint_idx, v, minlength=n_joint)
                for v in (g1, g2, g1 * g1, g1 * g2, g2 * g2)
            ),
        ]
    )
    result["occupied"] = np.unique(
        hp.ang2pix(nside, rows["RA"], rows["Dec"], lonlat=True)
    )
    if tiles is None:
        result["tiles"] = np.unique(tile_key(data["TILE_ID"]))
    return pd.DataFrame({"res": [result]})


def _calibrate_partition(frame, selection, tiles, table, record, r_limit=None):
    import pandas as pd

    empty = _empty_frame(table.scheme, frame)
    if not len(frame):
        return empty
    data = _frame_to_columns(frame)
    _, rows = select_noshear(data, selection, tiles, r_limit=r_limit)
    if rows is None:
        return empty
    return (
        calibrate(rows, table, record)
        .to_pandas(types_mapper=pd.ArrowDtype)
        .set_index(SPATIAL_INDEX_COLUMN)
    )


def _survey_from_moments(moments, occupied, table, cal_record, nside, footprint):
    """Write the occupied-pixel footprint and return exact survey statistics."""
    import healpy as hp
    from cs_util.cat import mask_area_deg2

    mask = np.zeros(hp.nside2npix(nside), dtype=np.uint8)
    mask[occupied] = 1
    area = mask_area_deg2(mask)
    footprint.parent.mkdir(parents=True, exist_ok=True)
    hp.write_map(
        footprint,
        mask,
        nest=False,
        dtype=np.uint8,
        extra_header=[("COORDSYS", "C"), ("MASKTYPE", "OCCUPIED")],
    )
    w = table.w.ravel()
    nw = len(w)
    n_rcells = moments.shape[1] // nw
    cells = cal_record.get("cells")
    if cells is not None:
        r_all = np.asarray(cells["R"], dtype=float)
        g_edges = cells.get("g_share_edges")
        c_by_band = cells.get("c_g_by_band")
        c_default = np.asarray(cells["c_g"], dtype=float)
        if c_by_band and g_edges is not None:
            grps = response.cell_band_group(
                np.arange(n_rcells), cells["psf_size_edges"], g_edges
            )
            c_cells = np.array(
                [c_by_band.get(response.BAND_GROUPS[g], c_default) for g in grps],
                dtype=float,
            )
        else:
            c_cells = np.broadcast_to(c_default, (n_rcells, 2))
    else:
        r_all = np.asarray(cal_record["R"], dtype=float)[None, :, :]
        c_cells = np.asarray(cal_record["c_g"], dtype=float)[None, :]

    sum_w = sum_w2 = sum_w2_e2 = 0.0
    total_rows = 0
    for rc in range(n_rcells):
        sl = slice(rc * nw, (rc + 1) * nw)
        n, s_g1, s_g2, s_g11, s_g12, s_g22 = moments[:, sl]
        total_rows += int(round(n.sum()))
        if not np.any(n):
            continue
        sum_w += float(np.sum(w * n))
        sum_w2 += float(np.sum(w**2 * n))
        rinv = np.linalg.inv(r_all[rc])
        # e_cal = rinv @ g - c  ->  |e_cal|^2 = g^T M g - 2 (c^T rinv) g + |c|^2
        m = rinv.T @ rinv
        c_vec = c_cells[rc]
        a = c_vec @ rinv
        c2 = float(c_vec @ c_vec)
        cell_e2 = (
            m[0, 0] * s_g11
            + 2 * m[0, 1] * s_g12
            + m[1, 1] * s_g22
            - 2 * a[0] * s_g1
            - 2 * a[1] * s_g2
            + c2 * n
        )
        sum_w2_e2 += float(np.sum(w**2 * cell_e2))
    stats = dict(
        n_eff=float(sum_w**2 / (area * 3600.0 * sum_w2)) if sum_w2 > 0 else 0.0,
        sigma_e=float(np.sqrt(max(sum_w2_e2, 0.0) / (2 * sum_w2)))
        if sum_w2 > 0
        else 0.0,
        sum_w=sum_w,
        sum_w2=sum_w2,
    )
    return dict(rows=total_rows, area_deg2=area, nside=nside, samples={"all": stats})


def accounting(flow, stages, tiles):
    """Return per-tile cut-flow accounting and first emptying cut counts."""
    emptied = {}
    for column in flow.T[flow[-1] == 0].T.T:
        stage = stages[int(np.argmax(column == 0))]
        emptied[stage] = emptied.get(stage, 0) + 1
    return dict(
        tiles=len(tiles),
        with_selected=int(np.count_nonzero(flow[-1])),
        empty_by_first_emptying_cut=emptied,
        totals={stage: int(total) for stage, total in zip(stages, flow.sum(axis=1))},
        stages=stages,
        rows={tile: column.tolist() for tile, column in zip(tiles, flow.T)},
    )


def _plain(x):
    return x.tolist() if isinstance(x, np.ndarray) else x.item()


def _selection_summary(selection):
    """Selection cuts without plot labels (whose LaTeX backslashes HATS properties unescape)."""
    from .. import masks

    return {
        "dat": [
            {k: v for k, v in cut.items() if k != "label"}
            for cut in masks.catalogue_cuts(selection)
        ],
        "metacal": selection["metacal"],
    }


def calibration_property(record):
    """Encode ``record`` as a single-line JSON string safe for ``hats.properties``."""
    blob = json.dumps(record, separators=(",", ":"), default=_plain)
    if "\\" in blob:
        raise ValueError(
            "calibration JSON contains a backslash, which HATS properties unescape"
        )
    return blob


def run(recipe, output=None, *, workers=1, inputs=None, settings=None):
    """Build the calibrated sample of ``recipe`` under ``output`` (refusing overwrite).

    ``settings`` (the settings of the selected ASTRA options) are laid over
    the recipe, and ``inputs`` replaces recipe entries naming what is read
    (``snapshot``, ``catalogue``, ``star_light``) with local paths.

    @sc [decision:catalogue.snapshot_record] sample-is-the-whole-snapshot
    When ``snapshot`` is given, the catalogue read is the snapshot's: it declares
    the manifest's SHA-256 as its source, and holds exactly the manifest's object
    count of every tile. The sample then records that snapshot.
    """
    from .. import masks
    from . import snapshot

    config = {**load_yaml(recipe), **(settings or {}), **(inputs or {})}
    output = Path(output or config["output"])
    target = output / "catalogs" / "calibrated"
    if (target / "hats.properties").exists() or (target / "dataset").exists():
        raise FileExistsError(f"{target} exists; a sample is built in a new place")
    selection = yaml.safe_load((ROOT / config["selection"]).read_text())
    if config.get("star_light"):
        selection.setdefault("maps", {})["MASK_STAR_LIGHT"] = str(config["star_light"])
    # @sc [decision:catalogue.psf_ccd_cut]
    # Universe v2_0_0 (option none) builds without the MASK_PSF_CCD cut.
    for column in config.get("without_cuts", []):
        selection = masks.without_cut(selection, column)
    metacal = selection["metacal"]
    # @sc [decision:catalogue.response_estimator]
    # The universe's option replaces the selection config's estimator.
    if "response_estimator" in config:
        metacal["response_estimator"] = config["response_estimator"]
    r_limit = config.get("r_limit")
    min_tiles_for_cells = config.get("min_tiles_for_cells", MIN_TILES_FOR_CELLS)
    weighting = response.Weighting.from_config(metacal)
    nside = config["footprint_nside"]

    source = io.hats_catalogue_dir(config["catalogue"])
    snap_dir = config.get("snapshot")
    if snap_dir is None and (Path(source).parent / "MANIFEST.json").is_file():
        snap_dir = str(Path(source).parent)
    if snap_dir is not None:
        snap = snapshot.read(snap_dir)
        tiles = sorted(snap["objects"])
        if (
            io._properties(Path(source) / "hats.properties").get(
                "source_manifest_sha256"
            )
            != snap["manifest_sha256"]
        ):
            raise ValueError(f"{source} was not built from the manifest of {snap_dir}")
    else:
        snap = None
        tiles = None

    with io.Catalogue(source) as catalogue:
        available = catalogue.whole.dtype.names
    read_cols = source_columns(
        selection, available, need_branch_photometry=(r_limit is not None)
    )
    import pandas as pd

    with dask_client(workers):
        results = (
            open_shapes(config["catalogue"], read_cols, available)
            .map_partitions(
                _measure_partition,
                selection=selection,
                tiles=tiles,
                edges=weighting.edges,
                nside=nside,
                r_limit=r_limit,
                meta=pd.DataFrame({"res": pd.Series([], dtype=object)}),
            )
            .compute(progress_bar=False)["res"]
        )
        flow = sum(r["flow"] for r in results)
        if snap is not None:
            expected = np.array([snap["objects"][tile] for tile in tiles])
            if not np.array_equal(flow[0], expected):
                differ = [
                    tile for tile, a, b in zip(tiles, flow[0], expected) if a != b
                ]
                raise ValueError(
                    f"{len(differ)} tiles hold other rows than the manifest: {differ[:5]}"
                )
            all_tile_keys = tile_key(tiles)
            n_tiles = len(tiles)
        else:
            all_tile_keys = np.unique(
                np.concatenate([r["tiles"] for r in results if "tiles" in r])
            )
            n_tiles = len(all_tile_keys)

        sums = response.Sums.gather((r["sums"] for r in results), all_tile_keys)
        psf_size_edges = metacal.get("psf_size_edges")
        g_share_edges = metacal.get("g_share_edges")
        cell_sums = None
        if psf_size_edges is not None:
            n_cells = response.n_response_cells(psf_size_edges, g_share_edges)
            cell_sums = response.Sums.gather(
                (r["cell_sums"] for r in results if r["cell_sums"] is not None),
                np.arange(n_cells),
            )
        table, estimate, cal_record, _ = fit_calibration(
            sums,
            selection,
            cell_sums=cell_sums,
            n_tiles=n_tiles,
            min_tiles_for_cells=min_tiles_for_cells,
        )

        moments = sum(r["moments"] for r in results)
        occupied = np.unique(np.concatenate([r["occupied"] for r in results]))
        footprint = output / "masks" / f"footprint-nside{nside}-ring.fits"
        commit = code_commit()
        selected = estimate["counts"]["ns"]
        raw_total = int(flow[0].sum()) if snap is not None else int(flow[0])
        presel_total = int(flow[-2].sum()) if snap is not None else int(flow[-2])
        result = dict(
            cal_record,
            raw_rows=raw_total,
            preselection=presel_total,
            selected_rows=selected,
            r_limit=r_limit,
            weight_table=response.table_to_dict(table),
            selection=_selection_summary(selection),
            survey=_survey_from_moments(
                moments, occupied, table, cal_record, nside, footprint
            ),
            code_commit=commit,
            built_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        properties = {
            "ra_column": "RA",
            "dec_column": "Dec",
            "code_commit": commit,
            io.CALIBRATION_PROPERTY: calibration_property(result),
        }
        if snap is not None:
            snap_record = snapshot.record(snap)
            result["snapshot"] = snap_record
            properties.update(
                {
                    snapshot.PROPERTIES[name]: value
                    for name, value in snap_record.items()
                }
            )
            properties[io.CALIBRATION_PROPERTY] = calibration_property(result)

        calibrated = open_shapes(
            config["catalogue"],
            source_columns(selection, available, metacal_only_noshear=True),
            available,
        ).map_partitions(
            _calibrate_partition,
            selection=selection,
            tiles=tiles,
            table=table,
            record=cal_record,
            r_limit=r_limit,
            meta=_empty_frame(weighting.scheme, available),
        )
        write_hats(
            calibrated,
            target,
            name="calibrated",
            builder="sp_validation.sample",
            properties=properties,
        )

    with io.Catalogue(target) as written:
        if len(written) != selected:
            raise ValueError(f"wrote {len(written)} rows, selected {selected}")
    return result


def open_shapes(path, columns, available):
    """Open the shape catalogue at ``path`` through LSDB with ``columns``: those
    of ``available`` from the shapes, the others from the collection's
    PhotoPipe extension, null where it has no row."""
    import lsdb

    joined = sorted(set(columns) - set(available))
    if not joined:
        return lsdb.open_catalog(io.hats_catalogue_dir(path), columns=columns)
    own = sorted({OBJECT_ID, *(name for name in columns if name in available)})
    return lsdb.open_catalog(path, columns=own).load_extension(
        "photopipe", columns=joined
    )


def input_arguments(parser):
    """Add ``--snapshot``, ``--catalogue`` and ``--star-light``."""
    parser.add_argument("--snapshot", help="the ShapePipe snapshot (optional)")
    parser.add_argument("--catalogue", help="its shape catalogue (HATS or collection)")
    parser.add_argument(
        "--star-light",
        help="local path or fetch manifest for MASK_STAR_LIGHT healsparse map",
    )


def given_inputs(args):
    """The recipe entries ``args`` replaces, as local paths."""
    from .. import fetch

    out = {
        name: fetch.product(getattr(args, name))
        for name in ("snapshot", "catalogue")
        if getattr(args, name)
    }
    star_light = getattr(args, "star_light", None)
    if star_light:
        resolved = fetch.product(star_light)
        if Path(resolved).is_dir():
            (resolved,) = Path(resolved).glob("*.hsp")
        out["star_light"] = str(resolved)
    return out


def _parse_r_limit(val):
    if val is None or str(val).strip().lower() in ("none", "null", "off"):
        return None
    return float(val)


_UNSET = object()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("recipe", help="recipe file (config/calibration/sample/)")
    parser.add_argument(
        "--output",
        help="directory to write under, or a .tar to pack it into "
        "(default: the recipe's directory)",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--options", help="the section's options.yaml")
    parser.add_argument(
        "--select",
        action="append",
        default=[],
        metavar="DECISION=OPTION",
        help="a decision's selected option (repeat)",
    )
    parser.add_argument(
        "--r-limit",
        type=_parse_r_limit,
        default=_UNSET,
        help="optional r-band magnitude cut on each metacal image (default: none)",
    )
    parser.add_argument(
        "--min-tiles-for-cells",
        type=int,
        default=_UNSET,
        help=f"minimum tile count to apply 32 response cells (default: {MIN_TILES_FOR_CELLS})",
    )
    input_arguments(parser)
    args = parser.parse_args(argv)
    from .. import astra_options, bundle

    selected = dict(item.split("=", 1) for item in args.select)
    settings = astra_options.settings(args.options, selected) if args.options else {}
    if args.r_limit is not _UNSET:
        settings["r_limit"] = args.r_limit
    if args.min_tiles_for_cells is not _UNSET:
        settings["min_tiles_for_cells"] = args.min_tiles_for_cells
    with bundle.writing(args.output or load_yaml(args.recipe)["output"]) as output:
        result = run(
            args.recipe,
            output,
            workers=args.workers,
            inputs=given_inputs(args),
            settings=settings,
        )
    print(json.dumps({k: result[k] for k in ("selected_rows", "raw_rows")}))


if __name__ == "__main__":
    main()
