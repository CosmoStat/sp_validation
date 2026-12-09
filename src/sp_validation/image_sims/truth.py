"""True-redshift matching and per-bin response accumulation for image sims.

Matches simulated detections to the input ``truth.fits`` catalogue written by
``unions-twin`` within a sky radius (default 1 arcsec), assigns detections to
true-redshift bins ``[z_lo, z_hi)``, and accumulates per-tile
:class:`sp_validation.response.Sums` for both the global sample and each true-z
bin in a single pass over an HDF5 or HATS catalogue.
"""

from __future__ import annotations

import json

import numpy as np
from astropy.io import fits
from scipy.spatial import cKDTree

from .. import io, response
from ..sample import pipeline

Z_MATCH_MODES = ("brightest", "nearest", "flux_weighted")


def _unit_xyz(ra_deg, dec_deg):
    ra = np.radians(np.asarray(ra_deg, dtype=float))
    dec = np.radians(np.asarray(dec_deg, dtype=float))
    cos_dec = np.cos(dec)
    return np.column_stack((cos_dec * np.cos(ra), cos_dec * np.sin(ra), np.sin(dec)))


def load_truth(path, *, z_col="Z_TRUE", flux_col="FLUX_ZP30", mag_col="MAG_R"):
    """Load truth ``(ra, dec, z_true, flux)`` arrays from a FITS truth table."""
    with fits.open(path) as hdus:
        table = next((h.data for h in hdus if h.data is not None), None)
        if table is None:
            raise ValueError(f"{path} contains no table HDU")
        names = set(table.columns.names)
        for req in ("RA", "DEC", z_col):
            if req not in names:
                raise ValueError(f"{path} is missing required column {req!r}")
        ra = np.asarray(table["RA"], dtype=float)
        dec = np.asarray(table["DEC"], dtype=float)
        z_true = np.asarray(table[z_col], dtype=float)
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
    edges = np.asarray(bin_edges, dtype=float)
    if edges.ndim != 1 or len(edges) < 2 or not np.all(np.diff(edges) > 0):
        raise ValueError(
            f"bin_edges must be a strictly increasing 1D sequence, got {bin_edges!r}"
        )
    n_bin = len(edges) - 1
    idx = np.searchsorted(edges, z, side="right")
    valid = np.isfinite(z) & (z >= edges[0]) & (z < edges[-1])
    return np.where(valid, np.clip(idx, 1, n_bin), 0).astype(np.int32)


def accumulate_simulation(
    path,
    selection,
    *,
    truth_path=None,
    z_bin_edges=None,
    z_match="brightest",
    max_radius_arcsec=1.0,
):
    """Accumulate global and optional per-true-z-bin :class:`response.Sums`.

    Reads either a ShapePipe HDF5 catalogue (``final_cat_*.hdf5``) or a HATS
    catalogue directory via :class:`sp_validation.io.Catalogue`. When
    ``z_bin_edges`` is ``None``, returns ``(global_sums, {}, {})``. Otherwise
    matches preselected rows against ``truth_path`` within ``max_radius_arcsec``
    and accumulates one :class:`response.Sums` per bin ``1..n_bin`` sharing the
    same per-tile labels as the global sums.
    """
    if z_bin_edges is None:
        return pipeline.accumulate_catalogue(path, selection), {}, {}

    if truth_path is None:
        raise ValueError("truth_path is required when z_bin_edges is set")
    if z_match not in Z_MATCH_MODES:
        raise ValueError(f"z_match must be one of {Z_MATCH_MODES}, got {z_match!r}")
    edges_z = np.asarray(z_bin_edges, dtype=float)
    if edges_z.ndim != 1 or len(edges_z) < 2 or not np.all(np.diff(edges_z) > 0):
        raise ValueError(
            f"z_bin_edges must be strictly increasing, got {z_bin_edges!r}"
        )
    n_bins = len(edges_z) - 1

    truth_ra, truth_dec, truth_z, truth_flux = load_truth(truth_path)
    tree = cKDTree(_unit_xyz(truth_ra, truth_dec))

    metacal = selection["metacal"]
    scheme = metacal.get("weight_scheme", "des")
    cuts = response.Cuts.from_config(metacal)
    edges = response.table_edges(cuts, metacal.get("des_num_bins", 20))
    sigma_e = metacal["sigma_eps_prior"] if scheme == "iv" else None
    step = metacal.get("step", 0.01)

    global_parts = []
    bin_parts = {b: [] for b in range(1, n_bins + 1)}
    n_preselected = 0
    n_matched = 0
    n_blended = 0
    bin_preselected = np.zeros(n_bins, dtype=np.int64)

    with io.Catalogue(path) as catalogue:
        columns = pipeline.source_columns(selection, catalogue.whole.dtype.names)
        if sigma_e is not None:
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

        for chunk in catalogue.chunks.values():
            data = chunk.to_structured(columns)
            derived, kept = pipeline.preselect(data, selection, tiles)
            keep = kept[-1]
            groups = pipeline.tile_key(data["TILE_ID"])

            global_parts.append(
                response.accumulate(
                    data,
                    cuts,
                    edges,
                    preselection=keep,
                    groups=groups,
                    sigma_e=sigma_e,
                    step=step,
                )
            )

            keep_idx = np.flatnonzero(keep)
            n_preselected += len(keep_idx)
            bin_ids = np.zeros(len(data), dtype=np.int32)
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
                n_matched += int(matched["matched"].sum())
                n_blended += int((matched["n_within"] > 1).sum())
                z_assigned = matched[f"z_{z_match}"]
                bins_kept = assign_bins_true_z(z_assigned, edges_z)
                bin_ids[keep_idx] = bins_kept
                for b in range(1, n_bins + 1):
                    bin_preselected[b - 1] += int(np.count_nonzero(bins_kept == b))

            for b in range(1, n_bins + 1):
                bin_parts[b].append(
                    response.accumulate(
                        data,
                        cuts,
                        edges,
                        preselection=bin_ids == b,
                        groups=groups,
                        sigma_e=sigma_e,
                        step=step,
                    )
                )

    tile_keys = pipeline.tile_key(tiles)
    global_sums = response.Sums.gather(global_parts, tile_keys)
    bin_sums = {
        b: response.Sums.gather(parts, tile_keys) for b, parts in bin_parts.items()
    }
    summary = {
        "z_bin_edges": [float(e) for e in edges_z],
        "z_match": z_match,
        "max_radius_arcsec": float(max_radius_arcsec),
        "n_preselected": n_preselected,
        "n_matched": n_matched,
        "match_fraction": float(n_matched / n_preselected) if n_preselected else 0.0,
        "blend_fraction": float(n_blended / n_matched) if n_matched else 0.0,
        "bin_preselected": [int(c) for c in bin_preselected],
    }
    return global_sums, bin_sums, summary


def save_binned_sums(path, bin_sums, summary):
    """Save per-bin :class:`response.Sums` and match summary into one ``.npz``."""
    if not bin_sums:
        raise ValueError("bin_sums must be non-empty")
    first = next(iter(bin_sums.values()))
    payload = {
        "bin_ids": np.array(sorted(bin_sums), dtype=np.int32),
        "snr_edges": first.edges[0],
        "size_edges": first.edges[1],
        "step": first.step,
        "sigma_e": np.nan if first.sigma_e is None else first.sigma_e,
        "meta_json": np.array(json.dumps(summary)),
    }
    if first.labels is not None:
        payload["labels"] = first.labels
    for b in sorted(bin_sums):
        s = bin_sums[b]
        for k, v in s.arrays.items():
            payload[f"bin{b}_array_{k}"] = v
    np.savez(path, **payload)


def load_binned_sums(path):
    """Read per-bin :class:`response.Sums` and summary written by :func:`save_binned_sums`."""
    with np.load(path) as npz:
        bin_ids = [int(b) for b in npz["bin_ids"]]
        edges = (npz["snr_edges"], npz["size_edges"])
        labels = npz["labels"] if "labels" in npz.files else None
        step = float(npz["step"])
        sigma_e_val = float(npz["sigma_e"])
        sigma_e = None if np.isnan(sigma_e_val) else sigma_e_val
        summary = json.loads(str(npz["meta_json"].item()))
        bin_sums = {}
        for b in bin_ids:
            prefix = f"bin{b}_array_"
            arrays = {
                k[len(prefix) :]: npz[k] for k in npz.files if k.startswith(prefix)
            }
            bin_sums[b] = response.Sums(arrays, edges, labels, step, sigma_e)
    return bin_sums, summary
