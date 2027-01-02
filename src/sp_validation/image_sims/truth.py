"""True-redshift matching and per-bin response accumulation for image sims.

Matches simulated detections to the input ``truth.fits`` catalogue written by
``sp_validation.image_sims.generate`` within a sky radius (default 1 arcsec), assigns detections to
true-redshift bins ``[z_lo, z_hi)``, and delegates single-pass HDF5/HATS
accumulation to :func:`sp_validation.sample.pipeline.accumulate_catalogue`.
"""

from __future__ import annotations

import glob

import numpy as np
import pyarrow.feather as feather
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from ..sample import pipeline

Z_MATCH_MODES = ("brightest", "nearest", "flux_weighted")

# Empirical UNIONS v2.0.0 bright-star mask radii R50(r) measured directly on
# mask_ugriz_nside131072_n{4,1,2}.hsp. Each entry is (r_mag_max, radius_arcsec)
# in ascending r_mag_max order; stars brighter than r_mag_max receive the first
# matching radius, and stars fainter than the last threshold are unmasked.
STAR_MASK_PRESETS = {
    "none": (),
    "mask4": (
        (12.0, 60.0),
        (14.0, 45.7),
        (15.0, 28.1),
        (16.0, 17.3),
        (17.0, 11.9),
        (17.8, 7.3),
    ),
    "mask124": (
        (14.0, 60.0),
        (15.0, 33.0),
        (16.0, 18.9),
        (17.0, 13.3),
        (17.8, 7.6),
    ),
}

# Mirrors workflow/scripts/star_light_map.py (MASK_STAR_LIGHT on real data):
# 4.5 arcsec circles around Gaia stars with 14 < G < 19.5.
STAR_LIGHT_G_MIN = 14.0
STAR_LIGHT_G_MAX = 19.5
STAR_LIGHT_RADIUS_ARCSEC = 4.5

# The cut of workflow/scripts/bright_cirrus_map.py (MASK_BRIGHT_CIRRUS on real
# data): light between 12 arcsec and 6.1 arcmin [nJy/arcsec^2].
CIRRUS_CUT = 50.0


def _unit_xyz(ra_deg, dec_deg):
    ra = np.radians(np.asarray(ra_deg, dtype=float))
    dec = np.radians(np.asarray(dec_deg, dtype=float))
    cos_dec = np.cos(dec)
    return np.column_stack((cos_dec * np.cos(ra), cos_dec * np.sin(ra), np.sin(dec)))


def _validate_bin_edges(bin_edges):
    edges = np.asarray(bin_edges, dtype=float)
    if edges.ndim != 1 or len(edges) < 2 or not np.all(np.diff(edges) > 0):
        raise ValueError(
            f"bin_edges must be a strictly increasing 1D sequence, got {bin_edges!r}"
        )
    return edges


def _lookup_skills_z(skills_index, skills_glob, z_col="zobs"):
    """Look up true redshifts for ``skills_index`` from SKiLLS feather parts."""
    files = sorted(glob.glob(str(skills_glob)))
    if not files:
        raise FileNotFoundError(f"skills_catalogue matched no files: {skills_glob!r}")
    idx_parts, z_parts = [], []
    for path in files:
        tbl = feather.read_table(path, columns=["index", z_col])
        idx_parts.append(tbl["index"].to_numpy(zero_copy_only=False))
        z_parts.append(tbl[z_col].to_numpy(zero_copy_only=False))
    all_idx = np.concatenate(idx_parts)
    all_z = np.concatenate(z_parts).astype(float, copy=False)
    order = np.argsort(all_idx)
    sorted_idx = all_idx[order]
    sorted_z = all_z[order]
    pos = np.searchsorted(sorted_idx, skills_index)
    valid = (pos < len(sorted_idx)) & (
        sorted_idx[np.minimum(pos, len(sorted_idx) - 1)] == skills_index
    )
    if not np.all(valid):
        missing = int(np.count_nonzero(~valid))
        raise ValueError(
            f"{missing} SKILLS_INDEX rows were not found in {skills_glob!r}"
        )
    return sorted_z[pos]


def load_truth(
    path,
    *,
    z_col="Z_TRUE",
    flux_col="FLUX_ZP30",
    mag_col="MAG_R",
    skills_glob=None,
    skills_z_col="zobs",
):
    """Load truth ``(ra, dec, z_true, flux)`` arrays from a FITS truth table.

    Reads ``Z_TRUE`` directly when present; for existing truth tables on disk
    that store ``SKILLS_INDEX`` instead, joins against ``skills_glob``
    (``skills_v07Ds_input_part*.feather``) on ``index`` -> ``skills_z_col``.
    """
    with fits.open(path) as hdus:
        table = next((h.data for h in hdus if h.data is not None), None)
        if table is None:
            raise ValueError(f"{path} contains no table HDU")
        names = set(table.columns.names)
        for req in ("RA", "DEC"):
            if req not in names:
                raise ValueError(f"{path} is missing required column {req!r}")
        ra = np.asarray(table["RA"], dtype=float)
        dec = np.asarray(table["DEC"], dtype=float)
        if z_col in names:
            z_true = np.asarray(table[z_col], dtype=float)
        elif "SKILLS_INDEX" in names and skills_glob:
            z_true = _lookup_skills_z(
                np.asarray(table["SKILLS_INDEX"], dtype=np.int64),
                skills_glob,
                z_col=skills_z_col,
            )
        else:
            raise ValueError(
                f"{path} is missing {z_col!r}; for truth tables carrying "
                "SKILLS_INDEX, set skills_catalogue to the SKiLLS feather glob"
            )
        if flux_col in names:
            flux = np.asarray(table[flux_col], dtype=float)
        elif mag_col in names:
            mag = np.asarray(table[mag_col], dtype=float)
            flux = np.where(np.isfinite(mag), 10.0 ** (-0.4 * (mag - 30.0)), 0.0)
        else:
            flux = np.ones(len(ra), dtype=float)
    return ra, dec, z_true, flux


def match_truth(
    det_ra,
    det_dec,
    truth_ra,
    truth_dec,
    truth_z,
    truth_flux=None,
    *,
    max_radius_arcsec=1.0,
    tree=None,
):
    """Match detections to truth galaxies within ``max_radius_arcsec``.

    For blends where multiple truth galaxies lie within ``max_radius_arcsec``
    of a detection, records the nearest match, the brightest match, the
    multiplicity ``n_within``, the flux-weighted mean true redshift, and the
    primary (brightest) flux fraction.
    """
    det_xyz = _unit_xyz(det_ra, det_dec)
    truth_z = np.asarray(truth_z, dtype=float)
    if truth_flux is None:
        truth_flux = np.ones(len(truth_z), dtype=float)
    else:
        truth_flux = np.asarray(truth_flux, dtype=float)
    n_det = len(det_xyz)

    if tree is None:
        tree = cKDTree(_unit_xyz(truth_ra, truth_dec))

    chord = 2.0 * np.sin(0.5 * np.radians(float(max_radius_arcsec) / 3600.0))
    dist, nearest = tree.query(det_xyz)
    matched = dist <= chord
    neighbors = tree.query_ball_point(det_xyz, r=chord)

    n_within = np.fromiter(
        (len(nbrs) for nbrs in neighbors), dtype=np.int32, count=n_det
    )
    nearest_idx = np.where(matched, nearest, -1).astype(np.int64)
    brightest = np.full(n_det, -1, dtype=np.int64)
    z_nearest = np.full(n_det, np.nan, dtype=float)
    z_brightest = np.full(n_det, np.nan, dtype=float)
    z_flux_weighted = np.full(n_det, np.nan, dtype=float)
    flux_frac_primary = np.full(n_det, np.nan, dtype=float)

    single = n_within == 1
    if np.any(single):
        idx1 = nearest[single]
        brightest[single] = idx1
        z1 = truth_z[idx1]
        z_nearest[single] = z1
        z_brightest[single] = z1
        z_flux_weighted[single] = z1
        flux_frac_primary[single] = 1.0

    for i in np.flatnonzero(n_within > 1):
        idx_arr = np.asarray(neighbors[i], dtype=np.int64)
        z_nearest[i] = truth_z[nearest[i]]
        fl = np.maximum(truth_flux[idx_arr], 0.0)
        f_tot = float(fl.sum())
        best = int(np.argmax(fl))
        brightest[i] = idx_arr[best]
        z_brightest[i] = truth_z[idx_arr[best]]
        if f_tot > 0:
            z_flux_weighted[i] = float((fl @ truth_z[idx_arr]) / f_tot)
            flux_frac_primary[i] = float(fl[best] / f_tot)
        else:
            z_flux_weighted[i] = z_nearest[i]
            flux_frac_primary[i] = 1.0 / len(idx_arr)

    return dict(
        matched=matched,
        nearest_idx=nearest_idx,
        brightest_idx=brightest,
        n_within=n_within,
        z_nearest=z_nearest,
        z_brightest=z_brightest,
        z_flux_weighted=z_flux_weighted,
        flux_frac_primary=flux_frac_primary,
    )


def assign_bins_true_z(z_true, bin_edges):
    """Assign 1-based true-redshift bin IDs ``1..n_bin`` on ``[z_lo, z_hi)``.

    Objects outside ``[bin_edges[0], bin_edges[-1])`` or with non-finite
    ``z_true`` receive bin ID ``0``.
    """
    z = np.asarray(z_true, dtype=float)
    edges = _validate_bin_edges(bin_edges)
    n_bin = len(edges) - 1
    idx = np.searchsorted(edges, z, side="right")
    valid = np.isfinite(z) & (z >= edges[0]) & (z < edges[-1])
    return np.where(valid, np.clip(idx, 1, n_bin), 0).astype(np.int32)


def load_stars(path, *, mag_col="MAG_R"):
    """Load simulated input stars ``(ra, dec, mag)`` from a FITS stars table."""
    with fits.open(path) as hdus:
        table = next((h.data for h in hdus if h.data is not None), None)
        if table is None:
            raise ValueError(f"{path} contains no table HDU")
        names = set(table.columns.names)
        for req in ("RA", "DEC", mag_col):
            if req not in names:
                raise ValueError(f"{path} is missing required column {req!r}")
        return (
            np.asarray(table["RA"], dtype=float),
            np.asarray(table["DEC"], dtype=float),
            np.asarray(table[mag_col], dtype=float),
        )


def _resolve_star_mask_bins(star_mask):
    """Normalize ``star_mask`` (preset name or sequence of ``(mag_max, r_arcsec)``)."""
    if star_mask is None or star_mask == "none":
        return ()
    if isinstance(star_mask, str):
        if star_mask not in STAR_MASK_PRESETS:
            raise ValueError(
                f"star_mask must be one of {tuple(STAR_MASK_PRESETS)}, got {star_mask!r}"
            )
        return STAR_MASK_PRESETS[star_mask]
    bins = tuple((float(m), float(r)) for m, r in star_mask)
    if any(r < 0 for _, r in bins):
        raise ValueError(f"star_mask radii must be non-negative, got {star_mask!r}")
    return tuple(sorted(bins, key=lambda pair: pair[0]))


def _build_star_mask_trees(stars_ra, stars_dec, stars_mag, bins):
    """Build per-magnitude-bin KD-trees for fast bright-star veto queries."""
    if not bins or len(stars_ra) == 0:
        return []
    xyz = _unit_xyz(stars_ra, stars_dec)
    trees = []
    lo = -np.inf
    for hi, radius_arcsec in bins:
        if radius_arcsec > 0:
            sel = (stars_mag >= lo) & (stars_mag < hi)
            if np.any(sel):
                chord = 2.0 * np.sin(0.5 * np.radians(radius_arcsec / 3600.0))
                trees.append((cKDTree(xyz[sel]), chord))
        lo = hi
    return trees


def apply_star_mask(
    det_ra, det_dec, stars_ra, stars_dec, stars_mag, *, star_mask="mask4", trees=None
):
    """Return a boolean keep mask excluding detections inside ``star_mask`` radii."""
    n = len(det_ra)
    if trees is None:
        bins = _resolve_star_mask_bins(star_mask)
        trees = _build_star_mask_trees(stars_ra, stars_dec, stars_mag, bins)
    if not trees or n == 0:
        return np.ones(n, dtype=bool)
    det_xyz = _unit_xyz(det_ra, det_dec)
    keep = np.ones(n, dtype=bool)
    for tree, chord in trees:
        dist, _ = tree.query(det_xyz, k=1)
        keep &= dist > chord
    return keep


def apply_star_light_mask(
    det_ra,
    det_dec,
    gaia_ra,
    gaia_dec,
    gaia_g,
    *,
    g_min=STAR_LIGHT_G_MIN,
    g_max=STAR_LIGHT_G_MAX,
    radius_arcsec=STAR_LIGHT_RADIUS_ARCSEC,
):
    """Return a boolean keep mask matching ``MASK_STAR_LIGHT`` (4.5" around 14 < G < 19.5)."""
    n = len(det_ra)
    if n == 0:
        return np.ones(0, dtype=bool)
    g = np.asarray(gaia_g, dtype=float)
    sel = np.isfinite(g) & (g > float(g_min)) & (g < float(g_max))
    if not np.any(sel):
        return np.ones(n, dtype=bool)
    tree = cKDTree(_unit_xyz(np.asarray(gaia_ra)[sel], np.asarray(gaia_dec)[sel]))
    chord = 2.0 * np.sin(0.5 * np.radians(float(radius_arcsec) / 3600.0))
    dist, _ = tree.query(_unit_xyz(det_ra, det_dec), k=1)
    return dist > chord


def apply_cirrus_mask(det_ra, det_dec, light, header, *, cut=CIRRUS_CUT):
    """Return a boolean keep mask matching ``MASK_BRIGHT_CIRRUS``: False where the
    cirrus drawn into the images is brighter than ``cut``.

    ``light`` is the brightness of the drawn cirrus in the band of the cut
    (``cirrus_L`` in Narcissus's truth file) and ``header`` its WCS
    (``cirrus_L_wcs``).
    """
    wcs = WCS(fits.Header.fromstring(str(header)))
    x, y = wcs.all_world2pix(np.asarray(det_ra), np.asarray(det_dec), 0)
    return map_coordinates(np.asarray(light, dtype=float), [y, x], order=1) <= cut


def accumulate_simulation(
    path,
    selection,
    *,
    truth_path=None,
    z_bin_edges=None,
    z_match="brightest",
    max_radius_arcsec=1.0,
    skills_glob=None,
    stars_path=None,
    star_mask="mask4",
):
    """Accumulate global and optional per-true-z-bin :class:`response.Sums`.

    Delegates catalogue reading, preselection, and per-tile accumulation to
    :func:`sp_validation.sample.pipeline.accumulate_catalogue`, so both
    ShapePipe HDF5 (``final_cat_*.hdf5``) and HATS catalogues are supported in
    one pass. When ``stars_path`` is set and ``star_mask`` is not ``"none"``,
    vetoes detections within the magnitude-dependent star-mask radii before
    accumulating both global and per-bin sums.
    """
    star_bins = _resolve_star_mask_bins(star_mask)
    extra_keep = None
    if stars_path is not None and star_bins:
        s_ra, s_dec, s_mag = load_stars(stars_path)
        star_trees = _build_star_mask_trees(s_ra, s_dec, s_mag, star_bins)
        if star_trees:

            def extra_keep(derived, keep):
                keep_idx = np.flatnonzero(keep)
                out = np.zeros(len(keep), dtype=bool)
                if len(keep_idx):
                    out[keep_idx] = apply_star_mask(
                        derived["RA"][keep_idx],
                        derived["Dec"][keep_idx],
                        s_ra,
                        s_dec,
                        s_mag,
                        trees=star_trees,
                    )
                return out

    if z_bin_edges is None:
        return (
            pipeline.accumulate_catalogue(path, selection, extra_keep=extra_keep),
            {},
            {},
        )

    if truth_path is None:
        raise ValueError("truth_path is required when z_bin_edges is set")
    if z_match not in Z_MATCH_MODES:
        raise ValueError(f"z_match must be one of {Z_MATCH_MODES}, got {z_match!r}")
    edges_z = _validate_bin_edges(z_bin_edges)
    n_bins = len(edges_z) - 1

    truth_ra, truth_dec, truth_z, truth_flux = load_truth(
        truth_path, skills_glob=skills_glob
    )
    tree = cKDTree(_unit_xyz(truth_ra, truth_dec))

    counts = {
        "n_preselected": 0,
        "n_matched": 0,
        "n_blended": 0,
        "bin_preselected": np.zeros(n_bins, dtype=np.int64),
    }

    def _chunk_bins(derived, keep):
        keep_idx = np.flatnonzero(keep)
        counts["n_preselected"] += len(keep_idx)
        bin_ids = np.zeros(len(keep), dtype=np.int32)
        if len(keep_idx):
            matched = match_truth(
                derived["RA"][keep_idx],
                derived["Dec"][keep_idx],
                truth_ra,
                truth_dec,
                truth_z,
                truth_flux,
                max_radius_arcsec=max_radius_arcsec,
                tree=tree,
            )
            counts["n_matched"] += int(matched["matched"].sum())
            counts["n_blended"] += int((matched["n_within"] > 1).sum())
            bins_kept = assign_bins_true_z(matched[f"z_{z_match}"], edges_z)
            bin_ids[keep_idx] = bins_kept
            for b in range(1, n_bins + 1):
                counts["bin_preselected"][b - 1] += int(
                    np.count_nonzero(bins_kept == b)
                )
        return {b: bin_ids == b for b in range(1, n_bins + 1)}

    global_sums, bin_sums = pipeline.accumulate_catalogue(
        path, selection, subsamples=_chunk_bins, extra_keep=extra_keep
    )
    n_pre = counts["n_preselected"]
    n_mat = counts["n_matched"]
    summary = {
        "z_bin_edges": [float(e) for e in edges_z],
        "z_match": z_match,
        "max_radius_arcsec": float(max_radius_arcsec),
        "n_preselected": n_pre,
        "n_matched": n_mat,
        "match_fraction": float(n_mat / n_pre) if n_pre else 0.0,
        "blend_fraction": float(counts["n_blended"] / n_mat) if n_mat else 0.0,
        "bin_preselected": [int(c) for c in counts["bin_preselected"]],
    }
    return global_sums, bin_sums, summary
