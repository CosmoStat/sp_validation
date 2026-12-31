"""Prepare the full-area per-image-detection shape catalogue for the 3x2pt pipeline.

Builds the calibrated source table (with response in joint-PSF cells), footprint,
survey statistics, matched LSx lens catalogues, side-by-side v2.0.1 tile subset,
B-mode null tests (harmonic BB/EB and COSEBIs Bn for all galaxies and every pair
of source bins), and tile/chip mean-shape diagnostics.

Nothing in this module prints, plots, or saves unblinded E-modes, xi_+, xi_-, or
cosmological signals from blinded catalogues.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import healpy as hp
import numpy as np
import yaml
from scipy import stats
from scipy.spatial import cKDTree

from sp_validation import astra_options, b_modes, bundle, fetch, response
from sp_validation import measure_3x2pt as m3
from sp_validation.cloe.survey import Survey
from sp_validation.hats import ROOT
from sp_validation.nz import inputs as nz_inputs
from sp_validation.sample import pipeline as sample_pipeline

DEFAULT_BIN_EDGES = (0.10, 0.38, 0.55, 0.75, 1.20)
DEFAULT_FIVEBAND_BIN_EDGES = (0.10, 0.460, 0.590, 0.834, 1.20)
DEFAULT_R_LIMIT = 24.5
_DEFAULT_METACAL = yaml.safe_load(
    (ROOT / "config/calibration/mask_per_image_detection.yaml").read_text()
)["metacal"]
DEFAULT_PSF_SIZE_EDGES = tuple(_DEFAULT_METACAL["psf_size_edges"])
DEFAULT_G_SHARE_EDGES = tuple(_DEFAULT_METACAL.get("g_share_edges", ()))
NSIDE_FOOTPRINT = 4096
METACAL_STEP = 0.01
COSEBIS_SCALE_CUTS = ((1.0, 250.0), (1.0, 12.0), (2.0, 250.0), (83.0, 250.0), (12.0, 83.0))


def _xyz(ra_deg, dec_deg):
    ra = np.radians(np.asarray(ra_deg, dtype=np.float64))
    dec = np.radians(np.asarray(dec_deg, dtype=np.float64))
    cosd = np.cos(dec)
    return np.c_[cosd * np.cos(ra), cosd * np.sin(ra), np.sin(dec)]


def _tile_centers(tiles):
    """(ra_deg, dec_deg) of CFIS/UNIONS tiles named ``XXX.YYY``."""
    xxx = np.array([int(t.split(".")[0]) for t in tiles], dtype=np.float64)
    yyy = np.array([int(t.split(".")[1]) for t in tiles], dtype=np.float64)
    dec = yyy * 0.5 - 90.0
    ra = (xxx * 0.5 / np.cos(np.radians(dec))) % 360.0
    return ra, dec


def _assign_bins_release(data, bin_edges):
    """Assign 0-based tomographic bin (-1 if unbinned) from release photometry."""
    n = len(data["ra"])
    bins = np.full(n, -1, dtype=np.int8)
    seen = np.asarray(data["seen"], dtype=bool)
    zb = np.asarray(data["zb"], dtype=np.float64)
    ok = seen & np.isfinite(zb)
    if not np.any(ok):
        return bins
    idx = np.digitize(zb[ok], bin_edges) - 1
    n_bins = len(bin_edges) - 1
    in_range = (idx >= 0) & (idx < n_bins)
    out = np.full(idx.shape, -1, dtype=np.int8)
    out[in_range] = idx[in_range]
    bins[ok] = out
    return bins


def _r_joint_from_sums(sw, swe1, swe2, step=METACAL_STEP):
    """2x2 joint metacalibration response matrix from branch sums (5,)."""
    if np.any(sw[1:] <= 0):
        return np.full((2, 2), np.nan, dtype=np.float64)
    m1 = swe1 / sw
    m2 = swe2 / sw
    r11 = (m1[1] - m1[2]) / (2.0 * step)
    r12 = (m1[3] - m1[4]) / (2.0 * step)
    r21 = (m2[1] - m2[2]) / (2.0 * step)
    r22 = (m2[3] - m2[4]) / (2.0 * step)
    return np.array([[r11, r12], [r21, r22]], dtype=np.float64)


def _read_row_files(rows_dirs, tile_list=None):
    """Return sorted list of unique (tile_id, path) pairs from one or more rows dirs."""
    wanted = set(tile_list) if tile_list is not None else None
    found = {}
    for d in rows_dirs:
        for p in sorted(glob.glob(os.path.join(d, "*.npz"))):
            tile = Path(p).stem
            if wanted is not None and tile not in wanted:
                continue
            if tile in found:
                raise ValueError(
                    f"duplicate tile {tile} across rows dirs: {found[tile]} and {p}"
                )
            found[tile] = p
    return sorted(found.items())


def _accumulate_one_tile(args):
    """Read one rows.py .npz file and return noshear arrays + branch sums."""
    tile_idx, tile, path, bin_edges, psf_size_edges = args
    n_bins = len(bin_edges) - 1
    n_steps = len(psf_size_edges) + 1
    with np.load(path) as d:
        sel = np.asarray(d["sel"], dtype=bool)
        w = np.asarray(d["w"], dtype=np.float64)
        e1_raw = np.asarray(d["e1"], dtype=np.float64)
        e2_raw = np.asarray(d["e2"], dtype=np.float64)
        if not (
            np.all(np.isfinite(e1_raw[sel]))
            and np.all(np.isfinite(e2_raw[sel]))
            and np.all(np.isfinite(w[sel]))
        ):
            raise ValueError(f"tile {tile}: non-finite e1, e2, or w in selected galaxies")
        e1 = np.nan_to_num(e1_raw)
        e2 = np.nan_to_num(e2_raw)
        t_psf = np.asarray(d["ngmix_t_psf_orig_noshear"], dtype=np.float64)
        ra = np.asarray(d["ra"], dtype=np.float64)
        dec = np.asarray(d["dec"], dtype=np.float64)
        bins = _assign_bins_release(d, bin_edges)

    step = response.response_cell(t_psf, psf_size_edges)

    # Branch sums: shape (n_bins + 1, n_steps, 5) where last bin index is "all"
    sw = np.zeros((n_bins + 1, n_steps, 5), dtype=np.float64)
    swe1 = np.zeros_like(sw)
    swe2 = np.zeros_like(sw)
    cnt = np.zeros((n_bins + 1, n_steps, 5), dtype=np.int64)

    for br in range(5):
        wb = np.where(sel[br], w[br], 0.0)
        we1b = wb * e1[br]
        we2b = wb * e2[br]
        # all galaxies
        sw[n_bins, :, br] = np.bincount(step, weights=wb, minlength=n_steps)
        swe1[n_bins, :, br] = np.bincount(step, weights=we1b, minlength=n_steps)
        swe2[n_bins, :, br] = np.bincount(step, weights=we2b, minlength=n_steps)
        cnt[n_bins, :, br] = np.bincount(
            step, weights=sel[br].astype(np.int64), minlength=n_steps
        )
        # per tomographic bin
        for b in range(n_bins):
            m = (bins == b) & sel[br]
            if np.any(m):
                st = step[m]
                sw[b, :, br] = np.bincount(st, weights=wb[m], minlength=n_steps)
                swe1[b, :, br] = np.bincount(st, weights=we1b[m], minlength=n_steps)
                swe2[b, :, br] = np.bincount(st, weights=we2b[m], minlength=n_steps)
                cnt[b, :, br] = np.bincount(st, minlength=n_steps)

    ns = sel[0]
    ns_out = dict(
        ra=ra[ns],
        dec=dec[ns],
        e1=e1[0, ns].astype(np.float32),
        e2=e2[0, ns].astype(np.float32),
        w=w[0, ns].astype(np.float32),
        bin=bins[ns],
        step=step[ns].astype(np.int8),
        tile_idx=np.full(int(ns.sum()), tile_idx, dtype=np.int32),
        has_binned=bool(np.any(bins[ns] >= 0)),
    )
    return tile, ns_out, sw, swe1, swe2, cnt


def check_cross_tile_duplicates(ra, dec, tile_idx, arcsec=0.5, max_fraction=1e-3):
    """Count pairs within ``arcsec`` belonging to different tiles.

    Raises RuntimeError if the cross-tile duplicate fraction exceeds ``max_fraction``
    (a tile-border overlap bug creates a ~5 sigma false B-mode).
    """
    tree = cKDTree(_xyz(ra, dec), balanced_tree=False, compact_nodes=False)
    reach = 2.0 * np.sin(np.radians(arcsec / 3600.0) / 2.0)
    pairs = tree.query_pairs(reach, output_type="ndarray")
    if len(pairs) == 0:
        return 0, 0
    cross = int(np.sum(tile_idx[pairs[:, 0]] != tile_idx[pairs[:, 1]]))
    same = int(len(pairs) - cross)
    frac = cross / max(len(ra), 1)
    if frac > max_fraction:
        raise RuntimeError(
            f"cross-tile duplicates within {arcsec} arcsec: {cross} / {len(ra)} "
            f"({frac:.4%}) exceeds limit {max_fraction:.4%}"
        )
    return cross, same


def _survey_stats(e1, e2, w, area_deg2):
    """Effective density (arcmin^-2) and per-component shape noise sigma_e."""
    w64 = np.asarray(w, dtype=np.float64)
    e1_64 = np.asarray(e1, dtype=np.float64)
    e2_64 = np.asarray(e2, dtype=np.float64)
    sum_w = float(np.sum(w64))
    sum_w2 = float(np.sum(w64 * w64))
    area_arcmin2 = area_deg2 * 3600.0
    n_eff = (sum_w * sum_w / sum_w2) / area_arcmin2 if sum_w2 > 0 else 0.0
    sum_w2_e2 = float(np.sum(w64 * w64 * (e1_64 * e1_64 + e2_64 * e2_64)))
    sigma_e = float(np.sqrt(sum_w2_e2 / (2.0 * sum_w2))) if sum_w2 > 0 else 0.0
    return dict(
        n_eff=float(n_eff),
        sigma_e=sigma_e,
        sum_w=sum_w,
        sum_w2=sum_w2,
        sigma_e_per_component=sigma_e,
    )


def build_sources(
    rows_dirs,
    out_dir,
    *,
    tile_list=None,
    bin_edges=DEFAULT_BIN_EDGES,
    psf_size_edges=DEFAULT_PSF_SIZE_EDGES,
    blind="unions",
    min_tiles_for_seeing=100,
    min_step_count=1000,
    workers=8,
):
    """Build calibrated ``sources.npz``, ``sources_all.npz``, footprints, and JSON records
    from legacy ``rows.py`` tile files in 1D PSF-size cells."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    items = _read_row_files(rows_dirs, tile_list=tile_list)
    if not items:
        raise FileNotFoundError(f"no tile .npz files found in {rows_dirs}")

    n_bins = len(bin_edges) - 1
    n_steps = len(psf_size_edges) + 1
    jobs = [(i, t, p, bin_edges, psf_size_edges) for i, (t, p) in enumerate(items)]

    sw = np.zeros((n_bins + 1, n_steps, 5), dtype=np.float64)
    swe1 = np.zeros_like(sw)
    swe2 = np.zeros_like(sw)
    cnt = np.zeros((n_bins + 1, n_steps, 5), dtype=np.int64)
    chunks = []
    tiles_used = []
    tomo_tiles = 0

    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            results = list(pool.map(_accumulate_one_tile, jobs))
    else:
        results = [_accumulate_one_tile(j) for j in jobs]

    for tile, ns_out, sw_t, swe1_t, swe2_t, cnt_t in results:
        tiles_used.append(tile)
        if ns_out["has_binned"]:
            tomo_tiles += 1
        chunks.append(ns_out)
        sw += sw_t
        swe1 += swe1_t
        swe2 += swe2_t
        cnt += cnt_t

    ra = np.concatenate([c["ra"] for c in chunks])
    dec = np.concatenate([c["dec"] for c in chunks])
    e1_raw = np.concatenate([c["e1"] for c in chunks]).astype(np.float64)
    e2_raw = np.concatenate([c["e2"] for c in chunks]).astype(np.float64)
    w = np.concatenate([c["w"] for c in chunks]).astype(np.float64)
    bins = np.concatenate([c["bin"] for c in chunks])
    step = np.concatenate([c["step"] for c in chunks])
    tile_idx = np.concatenate([c["tile_idx"] for c in chunks])

    cross_dup, same_dup = check_cross_tile_duplicates(ra, dec, tile_idx)

    use_seeing = len(tiles_used) >= min_tiles_for_seeing
    records = {}
    labels = [f"bin{b + 1}" for b in range(n_bins)] + ["all"]
    for idx_b, label in enumerate(labels):
        r_bin = _r_joint_from_sums(
            sw[idx_b].sum(0), swe1[idx_b].sum(0), swe2[idx_b].sum(0)
        )
        c_e = np.array([swe1[idx_b, :, 0].sum(), swe2[idx_b, :, 0].sum()]) / max(
            sw[idx_b, :, 0].sum(), 1e-30
        )
        r_steps = np.empty((n_steps, 2, 2), dtype=np.float64)
        fallback_steps = []
        for s in range(n_steps):
            if use_seeing and cnt[idx_b, s, 0] >= min_step_count:
                r_s = _r_joint_from_sums(sw[idx_b, s], swe1[idx_b, s], swe2[idx_b, s])
                if np.all(np.isfinite(r_s)):
                    r_steps[s] = r_s
                    continue
            r_steps[s] = r_bin
            fallback_steps.append(s)
        records[label] = dict(
            R=r_bin.tolist(),
            c_e=c_e.tolist(),
            c_g=np.linalg.solve(r_bin, c_e).tolist(),
            cells=dict(
                applied=bool(use_seeing),
                psf_size_edges=list(psf_size_edges),
                R=r_steps.tolist(),
                fallback_steps=fallback_steps,
                counts=cnt[idx_b, :, 0].tolist(),
                weight=sw[idx_b, :, 0].tolist(),
            ),
            count=int(cnt[idx_b, :, 0].sum()),
            weight=float(sw[idx_b, :, 0].sum()),
        )

    # Calibrate all galaxies together
    r_all_steps = np.array(records["all"]["cells"]["R"], dtype=np.float64)
    g_all = response.calibrated_shear(np.array([e1_raw, e2_raw]), w, r_all_steps[step])
    np.savez(
        out / "sources_all.npz",
        ra=ra,
        dec=dec,
        e1=g_all[0].astype(np.float32),
        e2=g_all[1].astype(np.float32),
        w=w.astype(np.float32),
        bin=np.zeros(len(ra), dtype=np.int8),
        blind=np.array(blind),
    )

    # Calibrate tomographic bins
    in_tomo = bins >= 0
    ra_t = ra[in_tomo]
    dec_t = dec[in_tomo]
    w_t = w[in_tomo]
    bin_t = bins[in_tomo]
    step_t = step[in_tomo]
    e1_t = np.empty(len(ra_t), dtype=np.float64)
    e2_t = np.empty(len(ra_t), dtype=np.float64)
    e1_raw_t = e1_raw[in_tomo]
    e2_raw_t = e2_raw[in_tomo]

    for b in range(n_bins):
        m = bin_t == b
        r_steps = np.array(records[f"bin{b + 1}"]["cells"]["R"], dtype=np.float64)
        g_b = response.calibrated_shear(
            np.array([e1_raw_t[m], e2_raw_t[m]]), w_t[m], r_steps[step_t[m]]
        )
        e1_t[m], e2_t[m] = g_b[0], g_b[1]

    np.savez(
        out / "sources.npz",
        ra=ra_t,
        dec=dec_t,
        e1=e1_t.astype(np.float32),
        e2=e2_t.astype(np.float32),
        w=w_t.astype(np.float32),
        bin=bin_t.astype(np.int8),
        blind=np.array(blind),
    )

    # Footprints at nside=4096 (exact sp_validation.sample.footprint convention)
    pix_all = hp.ang2pix(NSIDE_FOOTPRINT, ra, dec, lonlat=True)
    fp_full = np.zeros(hp.nside2npix(NSIDE_FOOTPRINT), dtype=np.uint8)
    fp_full[pix_all] = 1
    hp.write_map(
        out / "footprint-full-nside4096-ring.fits",
        fp_full,
        dtype=np.uint8,
        overwrite=True,
        nest=False,
    )
    pix_area_deg2 = hp.nside2pixarea(NSIDE_FOOTPRINT, degrees=True)
    full_area_deg2 = float(fp_full.sum() * pix_area_deg2)

    binned_tile_ids = np.unique(tile_idx[in_tomo])
    in_tomo_tile = np.isin(tile_idx, binned_tile_ids)
    fp_tomo = np.zeros(hp.nside2npix(NSIDE_FOOTPRINT), dtype=np.uint8)
    fp_tomo[pix_all[in_tomo_tile]] = 1
    hp.write_map(
        out / "footprint-tomo-nside4096-ring.fits",
        fp_tomo,
        dtype=np.uint8,
        overwrite=True,
        nest=False,
    )
    tomo_area_deg2 = float(fp_tomo.sum() * pix_area_deg2)

    samples = {}
    for b in range(n_bins):
        m = bin_t == b
        samples[f"bin{b + 1}"] = _survey_stats(e1_t[m], e2_t[m], w_t[m], tomo_area_deg2)
    all_stats = _survey_stats(g_all[0], g_all[1], w, full_area_deg2)

    survey_tomo = dict(
        nside=NSIDE_FOOTPRINT,
        area_deg2=tomo_area_deg2,
        full_area_deg2=full_area_deg2,
        tiles=dict(all=len(tiles_used), tomographic=tomo_tiles),
        binned_weight_in_footprint=1.0,
        samples=samples,
        all=all_stats,
    )
    (out / "survey_tomo.json").write_text(json.dumps(survey_tomo, indent=1) + "\n")

    resp_record = dict(
        blind=blind,
        n_tiles=len(tiles_used),
        bin_edges=list(bin_edges),
        psf_size_edges=list(psf_size_edges),
        cells_applied=bool(use_seeing),
        cross_tile_pairs_lt_0p5arcsec=cross_dup,
        same_tile_pairs_lt_0p5arcsec=same_dup,
        records=records,
        tiles=tiles_used,
    )
    (out / "response.json").write_text(json.dumps(resp_record, indent=1) + "\n")
    print(
        f"Built sources in {out}: {len(tiles_used)} tiles, "
        f"{len(ra):,} all / {len(ra_t):,} binned galaxies, "
        f"area={tomo_area_deg2:.1f} deg2, cross_dup={cross_dup}"
    )
    return survey_tomo, resp_record


def _assign_bins_fiveband_branch(data, branch, bin_edges):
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


def _find_fiveband_final_cats(roots, tile_list=None):
    """Locate ``final_cat-<tile>.hdf5``: the files a fetch manifest (``.json``) among
    ``roots`` records, or those under a root's completed shards (``COMPLETE.json``),
    or directly under a root without shard markers."""
    wanted = set(tile_list) if tile_list is not None else None
    found = {}
    for root in roots:
        if str(root).endswith(".json"):
            paths = [str(p) for p in fetch.files(root)]
        else:
            shards = sorted(
                str(Path(p).parent)
                for p in glob.glob(f"{root}/**/COMPLETE.json", recursive=True)
            )
            paths = [
                p
                for sdir in shards or [str(root)]
                for p in sorted(
                    glob.glob(f"{sdir}/**/final_cat-*.hdf5", recursive=True)
                )
            ]
        for p in paths:
            tile = Path(p).stem.replace("final_cat-", "")
            if wanted is not None and tile not in wanted:
                continue
            if tile in found:
                raise ValueError(
                    f"duplicate tile {tile} across five-band roots: {found[tile]} and {p}"
                )
            found[tile] = p
    return sorted(found.items())


def _accumulate_one_fiveband_tile(args):
    """Read one five-band ``final_cat-<tile>.hdf5`` directly with ``sp_validation``
    cuts, score weights, per-image five-band bins, and its stratum: the bands
    its shapes are fitted in."""
    (
        tile_idx,
        tile,
        path,
        sel_cfg,
        survey_tiles,
        bin_edges,
        psf_size_edges,
        g_share_edges,
        r_limit,
    ) = args
    wt = response.Weighting.from_config(sel_cfg["metacal"])
    table = wt.fixed
    n_bins = len(bin_edges) - 1
    n_steps = response.n_response_cells(psf_size_edges, g_share_edges)

    with h5py.File(path, "r") as f:
        avail = set(f.keys())
        in_hdf5 = nz_inputs.of_each_image(avail)
        ap_path = Path(path).with_name(f"aperture_phot-{tile}.parquet")
        if not in_hdf5 and not ap_path.is_file():
            raise ValueError(
                f"{path} lacks per-image five-band photometry (Z_PHOT_NOSHEAR) "
                f"and sibling {ap_path} does not exist; PhotoPipe photometry is disallowed"
            )
        want = list(sample_pipeline.source_columns(sel_cfg, avail))
        if in_hdf5:
            for br in response.BRANCHES:
                want.extend(nz_inputs.photometry_columns(avail, branch=br))
        else:
            want.extend(["OBJECT_ID", "NGMIX_SLOT"])
        want = [c for c in dict.fromkeys(want) if c in avail]
        data = {c: f[c][()] for c in want}

    if not in_hdf5:
        nz_inputs.add_photometry_beside(data, ap_path)
    if r_limit is not None:
        nz_inputs.cut_on_r(data, r_limit)

    # The bands of the tile's shapes: r, and Subaru g and z where any row has them
    stratum = "r" + "".join(
        b.lower() for b in "GZ" if np.any(data.get(f"NGMIX_HSC_{b}_NOSHEAR", False))
    )

    derived, kept = sample_pipeline.preselect(data, sel_cfg, survey_tiles)
    pick = np.flatnonzero(kept[-1])
    if len(pick) == 0:
        empty = np.zeros((n_bins + 1, n_steps, 5), dtype=np.float64)
        return (
            tile,
            stratum,
            None,
            empty,
            empty,
            empty,
            np.zeros((n_bins + 1, n_steps, 5), dtype=np.int64),
        )

    data_pick = {k: v[pick] for k, v in data.items()}
    branches = [wt.branch(data, br, selection=pick) for br in response.BRANCHES]
    sel = np.array([response.select(b, wt.cuts) for b in branches], dtype=bool)

    sw = np.zeros((n_bins + 1, n_steps, 5), dtype=np.float64)
    swe1 = np.zeros_like(sw)
    swe2 = np.zeros_like(sw)
    cnt = np.zeros((n_bins + 1, n_steps, 5), dtype=np.int64)

    bins_ns = None
    e1_ns = None
    e2_ns = None
    w_ns = None
    step_ns = None
    for br_idx, br in enumerate(response.BRANCHES):
        b_data = branches[br_idx]
        step_br = response.response_cell(
            b_data["psf_area"],
            psf_size_edges,
            b_data["g_share"],
            g_share_edges or None,
            b_data["z_fitted"],
        )
        s_br = sel[br_idx]
        w_br = np.where(
            s_br, table.evaluate(b_data["snr"], b_data["size"]), 0.0
        ).astype(np.float64)
        e1_raw_br = np.asarray(b_data["g1"], dtype=np.float64)
        e2_raw_br = np.asarray(b_data["g2"], dtype=np.float64)
        if not (
            np.all(np.isfinite(e1_raw_br[s_br]))
            and np.all(np.isfinite(e2_raw_br[s_br]))
            and np.all(np.isfinite(w_br[s_br]))
        ):
            raise ValueError(
                f"tile {tile} ({br}): non-finite g1, g2, or w in selected galaxies"
            )
        e1_br = np.nan_to_num(e1_raw_br)
        e2_br = np.nan_to_num(e2_raw_br)
        we1_br = w_br * e1_br
        we2_br = w_br * e2_br

        sw[n_bins, :, br_idx] = np.bincount(step_br, weights=w_br, minlength=n_steps)
        swe1[n_bins, :, br_idx] = np.bincount(
            step_br, weights=we1_br, minlength=n_steps
        )
        swe2[n_bins, :, br_idx] = np.bincount(
            step_br, weights=we2_br, minlength=n_steps
        )
        cnt[n_bins, :, br_idx] = np.bincount(
            step_br, weights=s_br.astype(np.int64), minlength=n_steps
        )

        # Per-image five-band bin assignment on THIS metacal branch
        bins_br = _assign_bins_fiveband_branch(data_pick, br, bin_edges)
        for b in range(n_bins):
            m = (bins_br == b) & s_br
            if np.any(m):
                st = step_br[m]
                sw[b, :, br_idx] = np.bincount(st, weights=w_br[m], minlength=n_steps)
                swe1[b, :, br_idx] = np.bincount(
                    st, weights=we1_br[m], minlength=n_steps
                )
                swe2[b, :, br_idx] = np.bincount(
                    st, weights=we2_br[m], minlength=n_steps
                )
                cnt[b, :, br_idx] = np.bincount(st, minlength=n_steps)

        if br_idx == 0:
            bins_ns = bins_br
            e1_ns = e1_br
            e2_ns = e2_br
            w_ns = w_br
            step_ns = step_br

    ns = sel[0]
    ns_out = dict(
        ra=np.asarray(derived["RA"][pick][ns], dtype=np.float64),
        dec=np.asarray(derived["Dec"][pick][ns], dtype=np.float64),
        e1=e1_ns[ns].astype(np.float32),
        e2=e2_ns[ns].astype(np.float32),
        w=w_ns[ns].astype(np.float32),
        bin=bins_ns[ns],
        step=step_ns[ns].astype(np.int8),
        tile_idx=np.full(int(ns.sum()), tile_idx, dtype=np.int32),
        stratum=stratum,
        has_binned=bool(np.any(bins_ns[ns] >= 0)),
    )
    return tile, stratum, ns_out, sw, swe1, swe2, cnt


def write_release(out, sources, survey_tomo):
    """The binned ``sources`` as ``out/catalogs/`` in a release's layout, which the
    cosmic-shear suite (:mod:`sp_validation.cosmo_val`) reads: the galaxies in a bin
    (``calibrated``, HDF5), their survey record, and a calibration record whose
    responses are the identity, because the shapes are calibrated already."""
    catalogs = Path(out) / "catalogs"
    catalogs.mkdir(exist_ok=True)
    columns = dict(RA="ra", Dec="dec", e1="e1", e2="e2", w_des="w")
    with h5py.File(catalogs / "calibrated", "w") as f:
        for name, key in columns.items():
            f.create_dataset(name, data=sources[key])
        f.create_dataset("TOM_BIN_ID", data=sources["bin"] + np.int8(1))
    one = dict(R=np.eye(2).tolist())
    labels = [str(b + 1) for b in np.unique(sources["bin"])]
    record = dict(
        one,
        weights="des",
        bins=dict(column="TOM_BIN_ID", records={b: one for b in labels}),
    )
    (catalogs / "response.json").write_text(json.dumps(record, indent=1) + "\n")
    (catalogs / "survey_tomo.json").write_text(json.dumps(survey_tomo, indent=1) + "\n")


def build_sources_fiveband(
    products_roots,
    survey_tiles_path,
    out_dir,
    *,
    tile_list=None,
    bin_edges=DEFAULT_FIVEBAND_BIN_EDGES,
    psf_size_edges=DEFAULT_PSF_SIZE_EDGES,
    g_share_edges=DEFAULT_G_SHARE_EDGES,
    blind="unions",
    min_tiles_for_seeing=100,
    min_step_share=0.002,
    r_limit=DEFAULT_R_LIMIT,
    star_light=None,
    workers=8,
):
    """Build calibrated source tables from five-band ``final_cat-*.hdf5`` tiles,
    with per-image five-band redshift bins (no PhotoPipe) and separate calibration
    for tiles whose shapes are fitted in different bands (``r``, ``rz``, ``rgz``),
    each in 32 cells of joint-fit PSF FWHM, g-band S/N^2 share, and whether z is
    fitted. A cell with less than ``min_step_share`` of a bin's galaxies takes its
    row over PSF size, then the bin's mean. ``r_limit`` keeps the galaxies
    brighter than that r magnitude, measured on each metacal image. ``star_light`` is
    the map of the light of faint stars, instead of the selection config's own copy."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    items = _find_fiveband_final_cats(products_roots, tile_list=tile_list)
    if not items:
        raise FileNotFoundError(
            f"no final_cat-*.hdf5 files found under {products_roots}"
        )

    sel_cfg = yaml.safe_load(
        (ROOT / "config/calibration/mask_per_image_detection.yaml").read_text()
    )
    if star_light:
        sel_cfg["maps"]["MASK_STAR_LIGHT"] = str(star_light)
    survey_tiles = Path(survey_tiles_path).read_text().split()
    n_bins = len(bin_edges) - 1
    n_s = len(psf_size_edges) + 1
    n_steps = response.n_response_cells(psf_size_edges, g_share_edges)
    jobs = [
        (
            i,
            t,
            p,
            sel_cfg,
            survey_tiles,
            bin_edges,
            psf_size_edges,
            g_share_edges,
            r_limit,
        )
        for i, (t, p) in enumerate(items)
    ]

    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            results = list(pool.map(_accumulate_one_fiveband_tile, jobs))
    else:
        results = [_accumulate_one_fiveband_tile(j) for j in jobs]

    strata_names = sorted({res[1] for res in results})
    sw = {s: np.zeros((n_bins + 1, n_steps, 5), dtype=np.float64) for s in strata_names}
    swe1 = {s: np.zeros_like(sw[s]) for s in strata_names}
    swe2 = {s: np.zeros_like(sw[s]) for s in strata_names}
    cnt = {s: np.zeros((n_bins + 1, n_steps, 5), dtype=np.int64) for s in strata_names}
    tiles_by_stratum = {s: [] for s in strata_names}
    chunks = []
    tiles_used = []
    tomo_tiles = 0

    for tile, stratum, ns_out, sw_t, swe1_t, swe2_t, cnt_t in results:
        tiles_used.append(tile)
        tiles_by_stratum[stratum].append(tile)
        sw[stratum] += sw_t
        swe1[stratum] += swe1_t
        swe2[stratum] += swe2_t
        cnt[stratum] += cnt_t
        if ns_out is not None:
            if ns_out["has_binned"]:
                tomo_tiles += 1
            chunks.append(ns_out)

    ra = np.concatenate([c["ra"] for c in chunks])
    dec = np.concatenate([c["dec"] for c in chunks])
    e1_raw = np.concatenate([c["e1"] for c in chunks]).astype(np.float64)
    e2_raw = np.concatenate([c["e2"] for c in chunks]).astype(np.float64)
    w = np.concatenate([c["w"] for c in chunks]).astype(np.float64)
    bins = np.concatenate([c["bin"] for c in chunks])
    step = np.concatenate([c["step"] for c in chunks])
    tile_idx = np.concatenate([c["tile_idx"] for c in chunks])
    stratum_arr = np.concatenate(
        [
            np.full(len(c["ra"]), strata_names.index(c["stratum"]), dtype=np.int8)
            for c in chunks
        ]
    )

    cross_dup, same_dup = check_cross_tile_duplicates(ra, dec, tile_idx)

    # Compute response records separately for each set of fitted bands
    labels = [f"bin{b + 1}" for b in range(n_bins)] + ["all"]
    strata_records = {}
    for s_name in strata_names:
        n_t = len(tiles_by_stratum[s_name])
        if n_t == 0:
            continue
        use_seeing = n_t >= min_tiles_for_seeing
        rec_s = {}
        for idx_b, label in enumerate(labels):
            r_bin = _r_joint_from_sums(
                sw[s_name][idx_b].sum(0),
                swe1[s_name][idx_b].sum(0),
                swe2[s_name][idx_b].sum(0),
            )
            c_e = np.array(
                [swe1[s_name][idx_b, :, 0].sum(), swe2[s_name][idx_b, :, 0].sum()]
            ) / max(sw[s_name][idx_b, :, 0].sum(), 1e-30)
            r_steps = np.empty((n_steps, 2, 2), dtype=np.float64)
            fallback_steps = []
            # A cell's own galaxies, then its row over PSF size, then the sample mean.
            widths = [1, n_s] if g_share_edges else [1]
            counts = cnt[s_name][idx_b, :, 0]
            for st in range(n_steps):
                r_steps[st], own = r_bin, False
                for width in widths if use_seeing else []:
                    group = slice(st // width * width, (st // width + 1) * width)
                    if counts[group].sum() < max(min_step_share * counts.sum(), 1):
                        continue
                    r_group = _r_joint_from_sums(
                        *(a[s_name][idx_b, group].sum(0) for a in (sw, swe1, swe2))
                    )
                    if np.all(np.isfinite(r_group)):
                        r_steps[st], own = r_group, width == 1
                        break
                if not own:
                    fallback_steps.append(st)
            cells_entry = dict(
                applied=bool(use_seeing),
                psf_size_edges=list(psf_size_edges),
                R=r_steps.tolist(),
                fallback_steps=fallback_steps,
                counts=cnt[s_name][idx_b, :, 0].tolist(),
                weight=sw[s_name][idx_b, :, 0].tolist(),
            )
            if g_share_edges:
                cells_entry["g_share_edges"] = list(g_share_edges)
            rec_s[label] = dict(
                R=r_bin.tolist(),
                c_e=c_e.tolist(),
                c_g=np.linalg.solve(r_bin, c_e).tolist()
                if np.all(np.isfinite(r_bin))
                else [np.nan, np.nan],
                cells=cells_entry,
                count=int(cnt[s_name][idx_b, :, 0].sum()),
                weight=float(sw[s_name][idx_b, :, 0].sum()),
            )
        strata_records[s_name] = dict(
            n_tiles=n_t,
            cells_applied=bool(use_seeing),
            records=rec_s,
            tiles=tiles_by_stratum[s_name],
        )

    # Calibrate each galaxy using its own stratum and response cell,
    # subtracting additive bias c per stratum so no step appears at the HSC boundary.
    def _calibrate_stratum_sample(mask, label):
        idx = np.flatnonzero(mask)
        g = np.empty((2, len(idx)), dtype=np.float64)
        for s_code, s_name in enumerate(strata_names):
            sm = stratum_arr[idx] == s_code
            if not np.any(sm):
                continue
            r_steps = np.array(
                strata_records[s_name]["records"][label]["cells"]["R"],
                dtype=np.float64,
            )
            sub = idx[sm]
            g_s = response.recalibrate(
                np.array([e1_raw[sub], e2_raw[sub]]), r_steps[step[sub]]
            )
            c_s = response.additive_bias(g_s, w[sub])["c"]
            g[:, sm] = g_s - c_s[:, None]
        return g

    g_all = _calibrate_stratum_sample(np.ones(len(ra), dtype=bool), "all")
    np.savez(
        out / "sources_all.npz",
        ra=ra,
        dec=dec,
        e1=g_all[0].astype(np.float32),
        e2=g_all[1].astype(np.float32),
        w=w.astype(np.float32),
        bin=np.zeros(len(ra), dtype=np.int8),
        blind=np.array(blind),
    )

    in_tomo = bins >= 0
    ra_t, dec_t, w_t, bin_t = ra[in_tomo], dec[in_tomo], w[in_tomo], bins[in_tomo]
    e1_t = np.empty(len(ra_t), dtype=np.float64)
    e2_t = np.empty(len(ra_t), dtype=np.float64)
    for b in range(n_bins):
        m_full = bins == b
        if not np.any(m_full):
            continue
        g_b = _calibrate_stratum_sample(m_full, f"bin{b + 1}")
        m_t = bin_t == b
        e1_t[m_t], e2_t[m_t] = g_b[0], g_b[1]

    sources = dict(
        ra=ra_t,
        dec=dec_t,
        e1=e1_t.astype(np.float32),
        e2=e2_t.astype(np.float32),
        w=w_t.astype(np.float32),
        bin=bin_t.astype(np.int8),
    )
    np.savez(out / "sources.npz", **sources, blind=np.array(blind))

    # Footprints at nside=4096
    pix_all = hp.ang2pix(NSIDE_FOOTPRINT, ra, dec, lonlat=True)
    fp_full = np.zeros(hp.nside2npix(NSIDE_FOOTPRINT), dtype=np.uint8)
    fp_full[pix_all] = 1
    hp.write_map(
        out / "footprint-full-nside4096-ring.fits",
        fp_full,
        dtype=np.uint8,
        overwrite=True,
        nest=False,
    )
    pix_area_deg2 = hp.nside2pixarea(NSIDE_FOOTPRINT, degrees=True)
    full_area_deg2 = float(fp_full.sum() * pix_area_deg2)

    binned_tile_ids = np.unique(tile_idx[in_tomo])
    in_tomo_tile = np.isin(tile_idx, binned_tile_ids)
    fp_tomo = np.zeros(hp.nside2npix(NSIDE_FOOTPRINT), dtype=np.uint8)
    fp_tomo[pix_all[in_tomo_tile]] = 1
    hp.write_map(
        out / "footprint-tomo-nside4096-ring.fits",
        fp_tomo,
        dtype=np.uint8,
        overwrite=True,
        nest=False,
    )
    tomo_area_deg2 = float(fp_tomo.sum() * pix_area_deg2)

    samples = {}
    for b in range(n_bins):
        m = bin_t == b
        samples[f"bin{b + 1}"] = _survey_stats(e1_t[m], e2_t[m], w_t[m], tomo_area_deg2)
    all_stats = _survey_stats(g_all[0], g_all[1], w, full_area_deg2)

    survey_tomo = dict(
        nside=NSIDE_FOOTPRINT,
        area_deg2=tomo_area_deg2,
        full_area_deg2=full_area_deg2,
        tiles=dict(
            all=len(tiles_used),
            tomographic=tomo_tiles,
            strata={s: len(t) for s, t in tiles_by_stratum.items()},
        ),
        binned_weight_in_footprint=1.0,
        samples=samples,
        all=all_stats,
    )
    (out / "survey_tomo.json").write_text(json.dumps(survey_tomo, indent=1) + "\n")
    write_release(out, sources, survey_tomo)

    # Provide top-level `records` from the dominant stratum for tile_chip_means compatibility
    dom = max(strata_names, key=lambda s: len(tiles_by_stratum[s]))
    resp_record = dict(
        blind=blind,
        photometry="own_fiveband_per_image",
        r_limit=r_limit,
        n_tiles=len(tiles_used),
        bin_edges=list(bin_edges),
        psf_size_edges=list(psf_size_edges),
        g_share_edges=list(g_share_edges),
        cross_tile_pairs_lt_0p5arcsec=cross_dup,
        same_tile_pairs_lt_0p5arcsec=same_dup,
        strata=strata_records,
        records=strata_records[dom]["records"],
        tiles=tiles_used,
    )
    (out / "response.json").write_text(json.dumps(resp_record, indent=1) + "\n")
    print(
        f"Built five-band sources in {out}: {len(tiles_used)} tiles "
        f"({', '.join(f'{s}={len(t)}' for s, t in tiles_by_stratum.items())}), "
        f"{len(ra):,} all / {len(ra_t):,} binned galaxies, "
        f"area={tomo_area_deg2:.1f} deg2, cross_dup={cross_dup}"
    )
    return survey_tomo, resp_record


def cut_lenses(lsx_dir, source_footprint, out_dir, recipe_path=None, nside_out=1024):
    """Cut LSx lens catalogue, randoms, and lens mask to ``source_footprint``.

    Writes ``lens_mask.fits`` at ``nside_out`` (default 1024, so
    ``lmax_mask = 3 * nside_out - 1 = 3071 >= lmax = 2600`` for NaMaster).
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lsx = Path(lsx_dir)

    src_fp = hp.read_map(source_footprint, dtype=np.float64)
    lens_mask = hp.read_map(lsx / "lens_mask_nside512.fits", dtype=np.float64)
    nside_l = max(hp.npix2nside(len(lens_mask)), int(nside_out))
    lens_at_out = hp.ud_grade(lens_mask, nside_l)
    src_at_l = hp.ud_grade(src_fp, nside_l)
    # Intersect occupied source pixels with lens coverage fraction
    overlap_mask = np.where(
        src_at_l > 0, lens_at_out * np.clip(src_at_l, 0.0, 1.0), 0.0
    )
    hp.write_map(
        out / "lens_mask.fits",
        overlap_mask.astype(np.float32),
        overwrite=True,
        nest=False,
    )
    area_deg2 = float(overlap_mask.sum() * hp.nside2pixarea(nside_l, degrees=True))

    with np.load(lsx / "lens.npz") as d:
        ra, dec = d["ra"], d["dec"]
        w = d["w"].astype(np.float32)
        shell = d["shell"].astype(np.int8)
    inside = overlap_mask[hp.ang2pix(nside_l, ra, dec, lonlat=True)] > 0
    if not np.any(inside):
        raise ValueError(
            "cut_lenses: 0 lenses fall inside the overlap of lens mask and source footprint"
        )
    lenses = dict(
        ra=ra[inside],
        dec=dec[inside],
        w=w[inside],
        bin=shell[inside],
    )
    np.savez(out / "lenses.npz", **lenses)

    with np.load(lsx / "randoms.npz") as d:
        r_ra, r_dec = d["ra"], d["dec"]
        r_w = (
            d["w"].astype(np.float32)
            if "w" in d.files
            else np.ones(len(r_ra), np.float32)
        )
    r_in = overlap_mask[hp.ang2pix(nside_l, r_ra, r_dec, lonlat=True)] > 0
    if not np.any(r_in):
        raise ValueError(
            "cut_lenses: 0 randoms fall inside the overlap of lens mask and source footprint"
        )
    np.savez(
        out / "randoms.npz",
        ra=r_ra[r_in],
        dec=r_dec[r_in],
        w=r_w[r_in],
    )

    n_lens = int(lenses["bin"].max()) + 1 if len(lenses["bin"]) else 0
    fractions = [int(np.sum(lenses["bin"] == i)) for i in range(n_lens)]
    lens_noise = []
    for i in range(n_lens):
        wi = lenses["w"][lenses["bin"] == i].astype(np.float64)
        lens_noise.append(
            float(len(wi) * np.sum(wi * wi) / (np.sum(wi) ** 2)) if len(wi) else 1.0
        )

    summary = dict(
        area_deg2=area_deg2,
        count=int(len(lenses["ra"])),
        fractions=fractions,
        lens_noise=lens_noise,
        randoms_count=int(r_in.sum()),
    )
    (out / "lenses_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(
        f"Cut LSx lenses in {out}: {summary['count']:,} lenses, "
        f"{summary['randoms_count']:,} randoms, area={area_deg2:.1f} deg2"
    )
    return summary


def cut_v201_to_tiles(v201_sources, tile_list, survey_tiles_path, out_dir):
    """Cut v2.0.1 ``sources.npz`` to the sky that the tiles of ``tile_list`` own among
    those of ``survey_tiles_path``: nearest center, and no farther than a tile's corner."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    all_tiles = Path(survey_tiles_path).read_text().split()
    wanted = set(tile_list)
    ra_t, dec_t = _tile_centers(all_tiles)
    tree = cKDTree(_xyz(ra_t, dec_t))
    # The last entry stands for no center within reach
    keep_idx = np.array([t in wanted for t in all_tiles] + [False])
    corner = 2 * np.sin(np.radians(0.5 / np.sqrt(2)) / 2)

    with np.load(v201_sources) as d:
        ra, dec = d["ra"], d["dec"]
        e1, e2, w, b = d["e1"], d["e2"], d["w"], d["bin"]
        blind = str(d["blind"])

    # Assign in chunks to keep memory low
    n = len(ra)
    keep = np.zeros(n, dtype=bool)
    chunk = 2_000_000
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        _, nearest = tree.query(
            _xyz(ra[start:stop], dec[start:stop]),
            distance_upper_bound=corner,
            workers=4,
        )
        keep[start:stop] = keep_idx[nearest]

    np.savez(
        out / "v201_sources.npz",
        ra=ra[keep],
        dec=dec[keep],
        e1=e1[keep],
        e2=e2[keep],
        w=w[keep],
        bin=b[keep],
        blind=np.array(blind),
    )
    np.savez(
        out / "v201_sources_all.npz",
        ra=ra[keep],
        dec=dec[keep],
        e1=e1[keep],
        e2=e2[keep],
        w=w[keep],
        bin=np.zeros(int(keep.sum()), dtype=np.int8),
        blind=np.array(blind),
    )
    print(f"Cut v2.0.1 to {len(wanted)} tiles in {out}: {int(keep.sum()):,} galaxies")
    return int(keep.sum())


# ---- B-modes: harmonic BB/EB + COSEBIs Bn --------------------------------- #
def _rotate_shapes(e1, e2, rng):
    """Turn every galaxy's shape by a random angle in [0, 2pi)."""
    two_phi = rng.uniform(0.0, 2.0 * np.pi, size=len(e1))
    c, s = np.cos(two_phi), np.sin(two_phi)
    return (e1 * c - e2 * s).astype(np.float32), (e1 * s + e2 * c).astype(np.float32)


def _shear_survey(recipe_path, n_source):
    """Minimal Survey wrapper with ``n_source`` source bins and recipe's bands/lmax."""
    survey = Survey.load(recipe_path)
    return survey


def _harmonic_workspaces(survey, sources, bins, lmax_mask, *, compute_leak=True):
    """Precompute mask norms and (when ``compute_leak``) E->B leakage factors."""
    import pymaster as nmt

    lmax = survey["lmax"]
    lmax_mask = max(int(lmax_mask), lmax)
    B = survey.binning
    nmt_bins = nmt.NmtBin.from_lmax_linear(lmax, lmax // 4)
    shape = (np.arange(lmax + 1) + 30.0) ** -1.2
    shape[:2] = 0

    fields = {i: m3.source_field(survey, sources, i, lmax_mask) for i in bins}
    alms = {i: f.get_mask_alms() for i, f in fields.items()}
    pair_list = [(a, b) for a in bins for b in bins if a <= b]
    meta = {}
    for a, b in pair_list:
        cl_m = hp.alm2cl(alms[a], alms[b])
        if a == b:
            cl_m = cl_m - fields[a].Nw
        ell_m = np.arange(len(cl_m))
        norm = float(np.sum((2 * ell_m + 1) * cl_m) / (4.0 * np.pi))

        if compute_leak:
            ws = nmt.NmtWorkspace.from_fields(fields[a], fields[b], nmt_bins)
            m = ws.get_coupling_matrix()
            n_comp = m.shape[0] // (lmax + 1)
            kept = B @ m[0::n_comp, 0::n_comp]
            leaked = B @ m[3::n_comp, 0::n_comp] @ shape
            leak = leaked / (kept @ shape)
        else:
            leak = np.zeros(len(B), dtype=np.float64)
        meta[(a, b)] = (norm, leak)
    return fields, pair_list, meta


def measure_harmonic_bmodes(
    survey,
    sources,
    *,
    lmax_mask=3 * 1024 - 1,
    workspace_cache=None,
    subtract_close_pairs=True,
):
    """Measure coupled BB (less E->B mask leakage and close pairs) and EB/BE
    for every source pair in ``sources``.

    Never returns EE. Safe for blinded data.
    """
    import pymaster as nmt

    bins = sorted(int(x) for x in np.unique(sources["bin"]) if x >= 0)
    lmax = survey["lmax"]
    B = survey.binning

    if workspace_cache is None:
        fields, pair_list, meta = _harmonic_workspaces(survey, sources, bins, lmax_mask)
    else:
        pair_list, meta = workspace_cache
        fields = {i: m3.source_field(survey, sources, i, lmax_mask) for i in bins}

    # Close pairs on the exact bins present (skip for random shape rotations)
    close = {}
    radius = m3.settings(survey)["close_pair_arcsec"] if subtract_close_pairs else 0
    if radius:
        sub_bins = [m3.source_bin(survey, sources, i) for i in bins]
        ra, dec, w, e1, e2 = (np.concatenate(c) for c in zip(*sub_bins))
        of = np.repeat(np.arange(len(bins)), [len(b[0]) for b in sub_bins])
        tree = cKDTree(_xyz(ra, dec), balanced_tree=False, compact_nodes=False)
        reach = 2.0 * np.sin(np.radians(radius / 3600.0) / 2.0)
        pairs = tree.query_pairs(reach, output_type="ndarray")
        if len(pairs):
            ii, jj = pairs.T
            prod = w[ii] * w[jj] * (e1[ii] * e1[jj] + e2[ii] * e2[jj])
            nb = len(bins)
            tot = np.bincount(of[ii] * nb + of[jj], prod, minlength=nb * nb).reshape(
                nb, nb
            )
            pwr = (tot + tot.T) / (8.0 * np.pi)
            for a_idx, a in enumerate(bins):
                for b_idx, b in enumerate(bins):
                    if a <= b:
                        close[(a, b)] = float(pwr[a_idx, b_idx])

    bb_rows, eb_rows, eb_labels = [], [], []
    for a, b in pair_list:
        norm, leak = meta[(a, b)]
        cl = nmt.compute_coupled_cell(fields[a], fields[b]) @ B.T / norm
        cl[[0, 3]] -= close.get((a, b), 0.0) * B.sum(1) / norm
        bb_rows.append(cl[3] - leak * cl[0])
        eb_rows.append(cl[1])
        eb_labels.append(f"{a}-{b}:EB")
        if a != b:
            eb_rows.append(cl[2])
            eb_labels.append(f"{a}-{b}:BE")

    ell_eff = B @ np.arange(lmax + 1)
    return dict(
        pairs=np.array(pair_list, dtype=np.int32),
        ell=ell_eff,
        BB=np.array(bb_rows, dtype=np.float64),
        EB=np.array(eb_rows, dtype=np.float64),
        eb_labels=np.array(eb_labels),
    )


def _cosebis_b_operators(scale_cuts, nmodes, min_sep=2.0, max_sep=250.0, nbins=200):
    """Precompute the B-mode rows of ``b_modes.cosebis_operator`` once per scale cut."""
    left_edges, right_edges = b_modes.log_bin_edges(min_sep, max_sep, nbins)
    nom_theta = np.sqrt(left_edges * right_edges)
    ops_b = {}
    for cut in scale_cuts:
        op = b_modes.cosebis_operator(nom_theta, left_edges, right_edges, cut, nmodes)
        ops_b[cut] = op[nmodes:]  # B_n rows only!
    return ops_b


def measure_cosebis_bmodes(
    survey,
    sources,
    *,
    scale_cuts=COSEBIS_SCALE_CUTS,
    nmodes=10,
    min_sep=2.0,
    max_sep=250.0,
    nbins=200,
    bin_slop=1.0,
    num_threads=8,
    ops_b_cache=None,
):
    """Measure COSEBIs B-modes ``B_n`` for every source pair in ``sources``.

    Evaluates only the B-mode rows of ``b_modes.cosebis_operator``; never returns
    E-modes or raw xi_+/xi_-. Safe for blinded data.
    """
    import treecorr

    bins = sorted(int(x) for x in np.unique(sources["bin"]) if x >= 0)
    cats = {}
    for i in bins:
        ra, dec, w, e1, e2 = m3.source_bin(survey, sources, i)
        cats[i] = treecorr.Catalog(
            ra=ra,
            dec=dec,
            w=w,
            g1=e1,
            g2=e2,
            ra_units="deg",
            dec_units="deg",
        )

    ops_b = (
        ops_b_cache
        if ops_b_cache is not None
        else _cosebis_b_operators(scale_cuts, nmodes, min_sep, max_sep, nbins)
    )

    pair_list = [(a, b) for a in bins for b in bins if a <= b]
    bn_by_cut = {cut: [] for cut in scale_cuts}
    cov_by_cut = {cut: [] for cut in scale_cuts}
    kw = dict(
        min_sep=min_sep,
        max_sep=max_sep,
        nbins=nbins,
        sep_units="arcmin",
        bin_slop=bin_slop,
        num_threads=int(num_threads),
    )
    for a, b in pair_list:
        gg = treecorr.GGCorrelation(**kw)
        if a == b:
            gg.process(cats[a])
        else:
            gg.process(cats[a], cats[b])
        xi = np.concatenate([gg.xip, gg.xim])
        # Exact analytical shape-noise variance per fine theta bin (zero cosmic variance)
        var_xi = np.concatenate([gg.varxip, gg.varxim])
        for cut, op_b in ops_b.items():
            bn_by_cut[cut].append(op_b @ xi)
            cov_by_cut[cut].append((op_b * var_xi[None, :]) @ op_b.T)

    out = dict(pairs=np.array(pair_list, dtype=np.int32), nmodes=np.int32(nmodes))
    for cut in scale_cuts:
        key = f"Bn_{cut[0]:g}_{cut[1]:g}"
        out[key] = np.array(bn_by_cut[cut], dtype=np.float64)
        out[f"cov_{key}"] = np.array(cov_by_cut[cut], dtype=np.float64)
    return out


def run_bmodes(
    recipe_path,
    sources_path,
    sources_all_path,
    out_path,
    *,
    blind="unions",
    rotate_seeds=0,
    cosebis_rotate_seeds=None,
    rotate_only=False,
    threads=8,
    nmodes=10,
    lmax_mask=3 * 1024 - 1,
):
    """Run harmonic BB/EB + COSEBIs Bn on data (unless ``rotate_only``) and/or
    ``rotate_seeds`` shape-rotated null catalogues."""
    survey = Survey.load(recipe_path)
    src = m3.raw(m3.load(sources_path), blind)
    src_all = m3.raw(m3.load(sources_all_path), blind)

    bins_t = sorted(int(x) for x in np.unique(src["bin"]) if x >= 0)
    bins_a = sorted(int(x) for x in np.unique(src_all["bin"]) if x >= 0)
    _, pairs_t, meta_t = _harmonic_workspaces(
        survey, src, bins_t, lmax_mask, compute_leak=not rotate_only
    )
    _, pairs_a, meta_a = _harmonic_workspaces(
        survey, src_all, bins_a, lmax_mask, compute_leak=not rotate_only
    )
    ws_t = (pairs_t, meta_t)
    ws_a = (pairs_a, meta_a)
    ops_b = _cosebis_b_operators(COSEBIS_SCALE_CUTS, nmodes)
    print("  workspaces and COSEBIs operators ready", flush=True)

    results = {}
    if not rotate_only:
        h_tomo = measure_harmonic_bmodes(
            survey, src, lmax_mask=lmax_mask, workspace_cache=ws_t
        )
        h_all = measure_harmonic_bmodes(
            survey, src_all, lmax_mask=lmax_mask, workspace_cache=ws_a
        )
        c_tomo = measure_cosebis_bmodes(
            survey, src, nmodes=nmodes, num_threads=threads, ops_b_cache=ops_b
        )
        c_all = measure_cosebis_bmodes(
            survey, src_all, nmodes=nmodes, num_threads=threads, ops_b_cache=ops_b
        )
        for prefix, d in [
            ("tomo_harm_", h_tomo),
            ("all_harm_", h_all),
            ("tomo_cosebis_", c_tomo),
            ("all_cosebis_", c_all),
        ]:
            for k, v in d.items():
                results[prefix + k] = v

    n_cos_rot = (
        rotate_seeds if cosebis_rotate_seeds is None else int(cosebis_rotate_seeds)
    )
    if rotate_seeds > 0:
        rot_h_tomo_bb, rot_h_tomo_eb = [], []
        rot_h_all_bb, rot_h_all_eb = [], []
        rot_c_tomo = {f"Bn_{c[0]:g}_{c[1]:g}": [] for c in COSEBIS_SCALE_CUTS}
        rot_c_all = {f"Bn_{c[0]:g}_{c[1]:g}": [] for c in COSEBIS_SCALE_CUTS}
        for seed in range(rotate_seeds):
            rng = np.random.default_rng([20261224, seed])
            e1r, e2r = _rotate_shapes(src["e1"], src["e2"], rng)
            s_rot = dict(src, e1=e1r, e2=e2r)
            e1a, e2a = _rotate_shapes(src_all["e1"], src_all["e2"], rng)
            sa_rot = dict(src_all, e1=e1a, e2=e2a)

            ht = measure_harmonic_bmodes(
                survey,
                s_rot,
                lmax_mask=lmax_mask,
                workspace_cache=ws_t,
                subtract_close_pairs=False,
            )
            ha = measure_harmonic_bmodes(
                survey,
                sa_rot,
                lmax_mask=lmax_mask,
                workspace_cache=ws_a,
                subtract_close_pairs=False,
            )
            rot_h_tomo_bb.append(ht["BB"])
            rot_h_tomo_eb.append(ht["EB"])
            rot_h_all_bb.append(ha["BB"])
            rot_h_all_eb.append(ha["EB"])
            if seed < n_cos_rot:
                ct = measure_cosebis_bmodes(
                    survey, s_rot, nmodes=nmodes, num_threads=threads, ops_b_cache=ops_b
                )
                ca = measure_cosebis_bmodes(
                    survey,
                    sa_rot,
                    nmodes=nmodes,
                    num_threads=threads,
                    ops_b_cache=ops_b,
                )
                for k in rot_c_tomo:
                    rot_c_tomo[k].append(ct[k])
                    rot_c_all[k].append(ca[k])
                if seed == 0 and rotate_only:
                    results["tomo_cosebis_pairs"] = ct["pairs"]
                    for k in rot_c_tomo:
                        results[f"tomo_cosebis_cov_{k}"] = ct[f"cov_{k}"]
                        results[f"all_cosebis_cov_{k}"] = ca[f"cov_{k}"]
            if seed == 0 and rotate_only:
                results["tomo_harm_ell"] = ht["ell"]
                results["tomo_harm_pairs"] = ht["pairs"]
                results["all_harm_ell"] = ha["ell"]
            print(f"  rotation seed {seed + 1}/{rotate_seeds} done", flush=True)

        results["rot_tomo_harm_BB"] = np.array(rot_h_tomo_bb)
        results["rot_tomo_harm_EB"] = np.array(rot_h_tomo_eb)
        results["rot_all_harm_BB"] = np.array(rot_h_all_bb)
        results["rot_all_harm_EB"] = np.array(rot_h_all_eb)
        for k in rot_c_tomo:
            if rot_c_tomo[k]:
                results[f"rot_tomo_cosebis_{k}"] = np.array(rot_c_tomo[k])
                results[f"rot_all_cosebis_{k}"] = np.array(rot_c_all[k])

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **results)
    print(
        f"Wrote B-modes to {out_path} (rotate_seeds={rotate_seeds}, rotate_only={rotate_only})"
    )
    return results


# ---- Tile and chip position mean-shape diagnostics ------------------------ #
def _fit_chip_wcs(starcat_path):
    """Fit affine (RA, DEC) -> (X, Y) per (EXP_ID, CCD_NB) from ``full_starcat``."""
    wcs = {}
    with h5py.File(starcat_path, "r") as f:
        if "exposures" not in f:
            return wcs
        exps = f["exposures"]
        for exp_key in exps.keys():
            ds = exps[exp_key][()]
            exp_id = int(exp_key)
            ccds = np.asarray(ds["CCD_NB"], dtype=np.int32)
            ra = np.asarray(ds["RA"], dtype=np.float64)
            dec = np.asarray(ds["DEC"], dtype=np.float64)
            x = np.asarray(ds["X"], dtype=np.float64)
            y = np.asarray(ds["Y"], dtype=np.float64)
            for ccd in np.unique(ccds):
                m = (
                    (ccds == ccd)
                    & np.isfinite(ra)
                    & np.isfinite(dec)
                    & np.isfinite(x)
                    & np.isfinite(y)
                )
                if m.sum() < 6:
                    continue
                ra0, dec0 = np.median(ra[m]), np.median(dec[m])
                cosd = np.cos(np.radians(dec0))
                A = np.c_[(ra[m] - ra0) * cosd, dec[m] - dec0, np.ones(int(m.sum()))]
                cx, *_ = np.linalg.lstsq(A, x[m], rcond=None)
                cy, *_ = np.linalg.lstsq(A, y[m], rcond=None)
                wcs[(exp_id, int(ccd))] = (ra0, dec0, cosd, cx, cy)
    return wcs


def tile_chip_means(
    products_root,
    rows_dirs,
    response_json,
    out_path,
    *,
    survey_tiles_path=None,
    tile_grid=24,
    chip_nx=8,
    chip_ny=16,
    chip_w=2048.0,
    chip_h=4612.0,
    tile_size=10000.0,
):
    """Weighted mean calibrated (e1, e2) vs position in the tile (24x24) and on
    the MegaCam chip (40 CCDs and 8x16 chip grid), with shape-noise chi2/dof.

    Reads shapes from ``rows_dirs`` when given, else directly from
    ``final_cat-*.hdf5`` using ``mask_per_image_detection.yaml`` and ``survey_tiles_path``.
    """
    rec = json.loads(Path(response_json).read_text())
    psf_size_edges = rec["psf_size_edges"]
    r_limit = rec.get("r_limit")
    allowed_tiles = set(rec.get("tiles", [])) or None
    tile_to_r_steps = {}
    tile_to_g_edges = {}
    if "strata" in rec:
        for s_info in rec["strata"].values():
            s_cells = s_info["records"]["all"]["cells"]
            r_s = np.array(s_cells["R"], dtype=np.float64)
            ge_s = s_cells.get("g_share_edges")
            for t_id in s_info.get("tiles", []):
                tile_to_r_steps[t_id] = r_s
                tile_to_g_edges[t_id] = ge_s
    default_cells = rec["records"]["all"]["cells"]
    default_r_steps = np.array(default_cells["R"], dtype=np.float64)
    default_g_edges = default_cells.get("g_share_edges")
    row_files = dict(_read_row_files(rows_dirs)) if rows_dirs else None
    survey_tiles = (
        Path(survey_tiles_path).read_text().split() if survey_tiles_path else None
    )
    sel_cfg = yaml.safe_load(
        (ROOT / "config/calibration/mask_per_image_detection.yaml").read_text()
    )
    wt = response.Weighting.from_config(sel_cfg["metacal"])
    table = wt.fixed

    # Locate completed shards under products_root
    shards = sorted(
        str(Path(p).parent)
        for p in glob.glob(f"{products_root}/**/COMPLETE.json", recursive=True)
    )
    if not shards:
        shards = [str(products_root)]

    # Accumulators: (sum_w, sum_we1, sum_we2, sum_w2e1^2, sum_w2e2^2)
    tile_acc = np.zeros((tile_grid, tile_grid, 5), dtype=np.float64)
    ccd_acc = np.zeros((40, 5), dtype=np.float64)
    chip_acc = np.zeros((chip_nx, chip_ny, 5), dtype=np.float64)
    n_tiles_done = 0
    n_gals = 0
    n_epochs_mapped = 0

    for shard in shards:
        starcats = glob.glob(f"{shard}/products/full_starcat*.hdf5")
        wcs = {}
        for sc in starcats:
            wcs.update(_fit_chip_wcs(sc))

        for fc in sorted(
            glob.glob(f"{shard}/products/tiles/**/final_cat-*.hdf5", recursive=True)
        ):
            tile = Path(fc).stem.replace("final_cat-", "")
            if allowed_tiles is not None and tile not in allowed_tiles:
                continue
            r_all_steps = tile_to_r_steps.get(tile, default_r_steps)
            g_share_edges = tile_to_g_edges.get(tile, default_g_edges)
            if row_files is not None:
                if tile not in row_files:
                    continue
                with np.load(row_files[tile]) as r:
                    ns = np.asarray(r["sel"][0], dtype=bool)
                    if not np.any(ns):
                        continue
                    number = np.asarray(r["number"][ns], dtype=np.int64)
                    slot = np.asarray(r["ngmix_slot"][ns], dtype=np.int64)
                    w = np.asarray(r["w"][0, ns], dtype=np.float64)
                    e1_raw = np.nan_to_num(np.asarray(r["e1"][0, ns], dtype=np.float64))
                    e2_raw = np.nan_to_num(np.asarray(r["e2"][0, ns], dtype=np.float64))
                    t_psf = np.asarray(
                        r["ngmix_t_psf_orig_noshear"][ns], dtype=np.float64
                    )
                    ra = np.asarray(r["ra"][ns], dtype=np.float64)
                    dec = np.asarray(r["dec"][ns], dtype=np.float64)
                with h5py.File(fc, "r") as f:
                    f_key = f["NUMBER"][()].astype(np.int64) * 10000 + f["NGMIX_SLOT"][
                        ()
                    ].astype(np.int64)
                    r_key = number * 10000 + slot
                    order = np.argsort(f_key)
                    idx_s = np.clip(
                        np.searchsorted(f_key[order], r_key), 0, len(order) - 1
                    )
                    pos = order[idx_s]
                    ok = f_key[pos] == r_key
                    pos = pos[ok]
                    w, e1_raw, e2_raw, t_psf, ra, dec = (
                        w[ok],
                        e1_raw[ok],
                        e2_raw[ok],
                        t_psf[ok],
                        ra[ok],
                        dec[ok],
                    )
                    if g_share_edges:
                        avail_f = set(f.keys())
                        psf_cols = [
                            c
                            for c in (
                                "NGMIX_T_PSF_RECONV_NOSHEAR",
                                "NGMIX_T_PSF_RECONV_G",
                                "NGMIX_T_PSF_RECONV_Z",
                                "NGMIX_SNR_NOSHEAR",
                                "NGMIX_SNR_R_NOSHEAR",
                                "NGMIX_SNR_G_NOSHEAR",
                                "NGMIX_SNR_Z_NOSHEAR",
                            )
                            if c in avail_f
                        ]
                        psf_data = {c: f[c][()][pos] for c in psf_cols}
                        area, g_share, z_fit = response.joint_psf(psf_data)
                        st = response.response_cell(
                            area, psf_size_edges, g_share, g_share_edges, z_fit
                        )
                    else:
                        st = response.response_cell(t_psf, psf_size_edges)
                    g = response.recalibrate(
                        np.array([e1_raw, e2_raw]), r_all_steps[st]
                    )
                    e1, e2 = g[0], g[1]
                    xt = f["XWIN_IMAGE"][()][pos]
                    yt = f["YWIN_IMAGE"][()][pos]
                    ccds = np.stack(
                        [f[f"CCD_{k}"][()][pos] for k in range(1, 13)], axis=1
                    )
                    exps = np.stack(
                        [f[f"EXP_ID_{k}"][()][pos] for k in range(1, 13)], axis=1
                    )
            else:
                if survey_tiles is None:
                    raise ValueError("give either --rows-dir or --survey-tiles")
                with h5py.File(fc, "r") as f:
                    avail = set(f.keys())
                    want = list(
                        sample_pipeline.source_columns(
                            sel_cfg, avail, metacal_only_noshear=True
                        )
                    )
                    want += (
                        ["XWIN_IMAGE", "YWIN_IMAGE"]
                        + [f"CCD_{k}" for k in range(1, 13)]
                        + [f"EXP_ID_{k}" for k in range(1, 13)]
                    )
                    in_hdf5 = nz_inputs.of_each_image(avail)
                    if r_limit is not None:
                        want += (
                            nz_inputs.photometry_columns(avail)
                            if in_hdf5
                            else ["OBJECT_ID", "NGMIX_SLOT"]
                        )
                    want = [c for c in dict.fromkeys(want) if c in avail]
                    data = {c: f[c][()] for c in want}
                if r_limit is not None:
                    if not in_hdf5:
                        beside = Path(fc).name.replace("final_cat", "aperture_phot")
                        nz_inputs.add_photometry_beside(
                            data, Path(fc).with_name(beside).with_suffix(".parquet")
                        )
                    nz_inputs.cut_on_r(data, r_limit, branches=("ns",))
                derived, kept = sample_pipeline.preselect(data, sel_cfg, survey_tiles)
                pick = np.flatnonzero(kept[-1])
                if len(pick) == 0:
                    continue
                b_ns = wt.branch(data, "ns", selection=pick)
                ns = response.select(b_ns, wt.cuts)
                if not np.any(ns):
                    continue
                pos = pick[ns]
                w = table.evaluate(b_ns["snr"][ns], b_ns["size"][ns]).astype(np.float64)
                e1_raw = np.nan_to_num(np.asarray(b_ns["g1"][ns], dtype=np.float64))
                e2_raw = np.nan_to_num(np.asarray(b_ns["g2"][ns], dtype=np.float64))
                ra = np.asarray(derived["RA"][pos], dtype=np.float64)
                dec = np.asarray(derived["Dec"][pos], dtype=np.float64)
                st = response.response_cell(
                    b_ns["psf_area"][ns],
                    psf_size_edges,
                    b_ns["g_share"][ns],
                    g_share_edges,
                    b_ns["z_fitted"][ns],
                )
                g = response.recalibrate(np.array([e1_raw, e2_raw]), r_all_steps[st])
                e1, e2 = g[0], g[1]
                xt = data["XWIN_IMAGE"][pos]
                yt = data["YWIN_IMAGE"][pos]
                ccds = np.stack([data[f"CCD_{k}"][pos] for k in range(1, 13)], axis=1)
                exps = np.stack(
                    [data[f"EXP_ID_{k}"][pos] for k in range(1, 13)], axis=1
                )

            n_tiles_done += 1
            n_gals += len(w)

            # 1. Tile 24x24 grid
            ix = np.clip(
                (xt / tile_size * tile_grid).astype(np.int64), 0, tile_grid - 1
            )
            iy = np.clip(
                (yt / tile_size * tile_grid).astype(np.int64), 0, tile_grid - 1
            )
            cell = ix * tile_grid + iy
            n_cell = tile_grid * tile_grid
            for k, val in enumerate([w, w * e1, w * e2, (w * e1) ** 2, (w * e2) ** 2]):
                tile_acc[:, :, k] += np.bincount(
                    cell, weights=val, minlength=n_cell
                ).reshape(tile_grid, tile_grid)

            # 2. Per-CCD (each galaxy counted once per unique CCD so variance is exact)
            #    and chip (x_ccd, y_ccd) across exposures
            if len(w):
                for cid in range(40):
                    on_ccd = np.any(ccds == cid, axis=1)
                    if not np.any(on_ccd):
                        continue
                    wc, e1c, e2c = w[on_ccd], e1[on_ccd], e2[on_ccd]
                    ccd_acc[cid, 0] += float(np.sum(wc))
                    ccd_acc[cid, 1] += float(np.sum(wc * e1c))
                    ccd_acc[cid, 2] += float(np.sum(wc * e2c))
                    ccd_acc[cid, 3] += float(np.sum((wc * e1c) ** 2))
                    ccd_acc[cid, 4] += float(np.sum((wc * e2c) ** 2))

            if wcs:
                for ep in range(12):
                    c_ep = ccds[:, ep]
                    e_ep = exps[:, ep]
                    valid = (c_ep >= 0) & (c_ep < 40) & (e_ep > 0)
                    if not np.any(valid):
                        continue
                    idx_v = np.flatnonzero(valid)

                    # Group by (exp_id, ccd) for affine WCS
                    pairs_ec = e_ep[idx_v].astype(np.int64) * 64 + c_ep[idx_v].astype(
                        np.int64
                    )
                    uniq = np.unique(pairs_ec)
                    for code in uniq:
                        eid, cid = int(code // 64), int(code % 64)
                        if (eid, cid) not in wcs:
                            continue
                        ra0, dec0, cosd, cx, cy = wcs[(eid, cid)]
                        m = idx_v[pairs_ec == code]
                        dra = (ra[m] - ra0) * cosd
                        ddec = dec[m] - dec0
                        xc = cx[0] * dra + cx[1] * ddec + cx[2]
                        yc = cy[0] * dra + cy[1] * ddec + cy[2]
                        in_chip = (xc >= 0) & (xc < chip_w) & (yc >= 0) & (yc < chip_h)
                        if not np.any(in_chip):
                            continue
                        m = m[in_chip]
                        ixc = np.clip(
                            (xc[in_chip] / chip_w * chip_nx).astype(np.int64),
                            0,
                            chip_nx - 1,
                        )
                        iyc = np.clip(
                            (yc[in_chip] / chip_h * chip_ny).astype(np.int64),
                            0,
                            chip_ny - 1,
                        )
                        ccell = ixc * chip_ny + iyc
                        n_cc = chip_nx * chip_ny
                        n_epochs_mapped += len(m)
                        for k, val in enumerate(
                            [
                                w[m],
                                w[m] * e1[m],
                                w[m] * e2[m],
                                (w[m] * e1[m]) ** 2,
                                (w[m] * e2[m]) ** 2,
                            ]
                        ):
                            chip_acc[:, :, k] += np.bincount(
                                ccell, weights=val, minlength=n_cc
                            ).reshape(chip_nx, chip_ny)

    def _summarize(acc):
        sw = acc[..., 0]
        ok = sw > 0
        m1 = np.where(ok, acc[..., 1] / np.where(ok, sw, 1.0), np.nan)
        m2 = np.where(ok, acc[..., 2] / np.where(ok, sw, 1.0), np.nan)
        # Subtract global weighted mean before chi2
        g1 = float(np.nansum(acc[..., 1]) / max(np.nansum(sw), 1e-30))
        g2 = float(np.nansum(acc[..., 2]) / max(np.nansum(sw), 1e-30))
        v1 = np.where(ok, acc[..., 3] / np.where(ok, sw * sw, 1.0), np.nan)
        v2 = np.where(ok, acc[..., 4] / np.where(ok, sw * sw, 1.0), np.nan)
        chi1 = float(np.nansum(((m1 - g1) ** 2) / v1))
        chi2 = float(np.nansum(((m2 - g2) ** 2) / v2))
        dof = max(int(ok.sum()) - 1, 1)
        p1 = float(stats.chi2.sf(chi1, dof))
        p2 = float(stats.chi2.sf(chi2, dof))
        p_joint = float(stats.chi2.sf(chi1 + chi2, 2 * dof))
        return dict(
            mean_e1=m1,
            mean_e2=m2,
            err_e1=np.sqrt(v1),
            err_e2=np.sqrt(v2),
            chi2_e1=chi1,
            chi2_e2=chi2,
            dof=dof,
            p_e1=p1,
            p_e2=p2,
            p_joint=p_joint,
        )

    t_res = _summarize(tile_acc)
    c_res = _summarize(ccd_acc)
    ch_res = _summarize(chip_acc)
    summary = dict(
        n_tiles=n_tiles_done,
        n_galaxies=n_gals,
        n_epochs_mapped=n_epochs_mapped,
        tile={k: v for k, v in t_res.items() if np.isscalar(v)},
        ccd={k: v for k, v in c_res.items() if np.isscalar(v)},
        chip={k: v for k, v in ch_res.items() if np.isscalar(v)},
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        tile_acc=tile_acc,
        ccd_acc=ccd_acc,
        chip_acc=chip_acc,
        tile_e1=t_res["mean_e1"],
        tile_e2=t_res["mean_e2"],
        ccd_e1=c_res["mean_e1"],
        ccd_e2=c_res["mean_e2"],
        chip_e1=ch_res["mean_e1"],
        chip_e2=ch_res["mean_e2"],
    )
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"Wrote tile/chip means to {out}: {json.dumps(summary)}")
    return summary


def _parse_r_limit(val):
    if str(val).strip().lower() in ("none", "null", "off"):
        return None
    return float(val)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_src = sub.add_parser(
        "build-sources", help="Build calibrated source tables from rows.py"
    )
    p_src.add_argument("--rows-dir", action="append", required=True)
    p_src.add_argument("--out-dir", required=True)
    p_src.add_argument("--tile-list", default=None)
    p_src.add_argument("--bin-edges", default="0.10,0.38,0.55,0.75,1.20")
    p_src.add_argument("--blind", default="unions")
    p_src.add_argument("--min-tiles-for-seeing", type=int, default=100)
    p_src.add_argument("--workers", type=int, default=8)

    p_fb = sub.add_parser(
        "build-sources-fiveband",
        help="Build calibrated source tables from five-band final_cat HDF5s (own per-image bins, r+z separate)",
    )
    p_fb.add_argument(
        "--products-root",
        action="append",
        required=True,
        help="a ShapePipe run's folder, or the fetch manifest of its tiles",
    )
    p_fb.add_argument("--survey-tiles", required=True)
    p_fb.add_argument("--out-dir", required=True, help="a folder, or a .tar of one")
    p_fb.add_argument("--tile-list", default=None)
    p_fb.add_argument("--bin-edges", default="0.10,0.460,0.590,0.834,1.20")
    p_fb.add_argument("--blind", default="unions")
    p_fb.add_argument("--min-tiles-for-seeing", type=int, default=100)
    p_fb.add_argument(
        "--r-limit",
        type=_parse_r_limit,
        default=DEFAULT_R_LIMIT,
        help=f"Keep galaxies brighter than this r magnitude (default: {DEFAULT_R_LIMIT}; 'none' for all)",
    )
    p_fb.add_argument(
        "--no-r-limit",
        dest="r_limit",
        action="store_const",
        const=None,
        help="Keep all magnitudes without the default r < 24.5 cut",
    )
    p_fb.add_argument("--options", help="an options.yaml that gives `r_limit`")
    p_fb.add_argument(
        "--star-light",
        help="the map MASK_STAR_LIGHT is read from, or the fetch manifest of its folder",
    )
    p_fb.add_argument(
        "--select", action="append", default=[], metavar="DECISION=OPTION"
    )
    p_fb.add_argument("--workers", type=int, default=8)

    p_lens = sub.add_parser(
        "cut-lenses", help="Cut LSx lenses and randoms to source footprint"
    )
    p_lens.add_argument("--lsx-dir", required=True, help="a folder or fetch manifest")
    p_lens.add_argument("--source-footprint", required=True)
    p_lens.add_argument("--out-dir", required=True, help="a folder, or a .tar of one")

    p_v2 = sub.add_parser("cut-v201", help="Cut v2.0.1 sources.npz to tile list")
    p_v2.add_argument("--v201-sources", required=True)
    p_v2.add_argument("--tile-list", required=True)
    p_v2.add_argument("--survey-tiles", required=True)
    p_v2.add_argument("--out-dir", required=True)

    p_bm = sub.add_parser("bmodes", help="Compute harmonic BB/EB and COSEBIs Bn")
    p_bm.add_argument("--recipe", required=True)
    p_bm.add_argument("--sources", required=True)
    p_bm.add_argument("--sources-all", required=True)
    p_bm.add_argument("--out", required=True)
    p_bm.add_argument("--blind", default="unions")
    p_bm.add_argument("--rotate-seeds", type=int, default=0)
    p_bm.add_argument("--cosebis-rotate-seeds", type=int, default=None)
    p_bm.add_argument("--rotate-only", action="store_true")
    p_bm.add_argument("--threads", type=int, default=8)
    p_bm.add_argument("--nmodes", type=int, default=10)

    p_tc = sub.add_parser(
        "tile-chip-means", help="Mean shear vs tile and chip position"
    )
    p_tc.add_argument("--products-root", required=True)
    p_tc.add_argument("--rows-dir", action="append", default=None)
    p_tc.add_argument("--survey-tiles", default=None)
    p_tc.add_argument("--response-json", required=True)
    p_tc.add_argument("--out", required=True)

    args = parser.parse_args(argv)
    if args.cmd == "build-sources":
        tlist = Path(args.tile_list).read_text().split() if args.tile_list else None
        edges = tuple(float(x) for x in args.bin_edges.split(","))
        build_sources(
            args.rows_dir,
            args.out_dir,
            tile_list=tlist,
            bin_edges=edges,
            blind=args.blind,
            min_tiles_for_seeing=args.min_tiles_for_seeing,
            workers=args.workers,
        )
    elif args.cmd == "build-sources-fiveband":
        tlist = Path(args.tile_list).read_text().split() if args.tile_list else None
        edges = tuple(float(x) for x in args.bin_edges.split(","))
        if args.options:
            selected = dict(item.split("=", 1) for item in args.select)
            args.r_limit = astra_options.settings(args.options, selected)["r_limit"]
        star_light = args.star_light and fetch.product(args.star_light)
        if star_light and Path(star_light).is_dir():
            (star_light,) = Path(star_light).glob("*.hsp")
        with bundle.writing(args.out_dir) as out:
            build_sources_fiveband(
                args.products_root,
                args.survey_tiles,
                out,
                tile_list=tlist,
                bin_edges=edges,
                blind=args.blind,
                min_tiles_for_seeing=args.min_tiles_for_seeing,
                r_limit=args.r_limit,
                star_light=star_light,
                workers=args.workers,
            )
    elif args.cmd == "cut-lenses":
        with bundle.writing(args.out_dir) as out:
            cut_lenses(fetch.product(args.lsx_dir), args.source_footprint, out)
    elif args.cmd == "cut-v201":
        tlist = Path(args.tile_list).read_text().split()
        cut_v201_to_tiles(args.v201_sources, tlist, args.survey_tiles, args.out_dir)
    elif args.cmd == "bmodes":
        run_bmodes(
            args.recipe,
            args.sources,
            args.sources_all,
            args.out,
            blind=args.blind,
            rotate_seeds=args.rotate_seeds,
            cosebis_rotate_seeds=args.cosebis_rotate_seeds,
            rotate_only=args.rotate_only,
            threads=args.threads,
            nmodes=args.nmodes,
        )
    elif args.cmd == "tile-chip-means":
        tile_chip_means(
            args.products_root,
            args.rows_dir,
            args.response_json,
            args.out,
            survey_tiles_path=args.survey_tiles,
        )


if __name__ == "__main__":
    main()
