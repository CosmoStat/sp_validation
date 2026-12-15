"""Catalogue-level diagnostic products for the UNIONS catalogue paper.

Computes compact, reusable summary products (JSON / NPZ) from the HATS
catalogues, footprint maps, and response records, so figure recipes stay pure
renderers and rerun unchanged on any universe:

``selection``
    Single-cut and cumulative galaxy counts and r-band magnitude histograms
    across the selection cuts (DECADE Fig. 1 & Table 1).
``weight-grid``
    2D (T/T_PSF, SNR) cell counts, mean shear response <R>, shape noise
    sigma_e, and DES shear weights (DECADE Fig. 4).
``sample-summary``
    Per-bin and full-sample number densities, responses, H12 & C13 n_eff and
    sigma_e, and mean shear (DECADE Table 2).
``sky-maps``
    nside-256 RING maps of galaxy density, 10-sigma GAaP limiting magnitudes
    (u g r i z z2), PSF FWHM seeing, exposure counts, extinction, star density,
    and weighted shear (DECADE Figs. 2, 3, 12 and input to Fig. 13).
``psf-focalplane``
    Mean PSF ellipticity and fractional size residuals across the 40 MegaCam
    CCDs oriented North-up, East-left (DECADE Fig. 5).
``brighter-fatter``
    Star-minus-PSF size, fractional size, and ellipticity residuals vs star
    r-band magnitude with spatial jackknife errors (DECADE Fig. 6).
``psf-color``
    PSF size and residuals vs PhotoPipe (r - i) color matched to the
    comprehensive catalogue, plus the calibrated galaxy (r - i) distribution
    (DECADE Fig. 7).
``shear-vs-mcal``
    Bin-by-bin calibrated mean shear (with full R_gamma + R_S response) in 20
    percentile bins of e1_psf, e2_psf, r-i, SNR, T_psf, and T/T_psf, with
    150-patch jackknife linear regressions (DECADE Fig. 8).
``tangential-shear``
    Random-subtracted tangential shear around bright/faint PSF stars and
    reconstructed exposure (field) centers with jackknife covariance and PTEs
    (DECADE Fig. 11).
``shear-vs-sys``
    Weighted linear regression significance of mean shear against every survey
    observing condition map available in the release (DECADE Fig. 13).
"""

import argparse
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import healpy as hp
import numpy as np
import pyarrow.parquet as pq
import treecorr
import yaml
from scipy.cluster.vq import kmeans2
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.stats import chi2 as chi2_dist

from sp_validation import bundle, fetch, masks, response
from sp_validation.dashboard import position_shear
from sp_validation.sample import pipeline, snapshot

MEGACAM_NX = 2048.0
MEGACAM_NY = 4612.0
MEGACAM_PIXEL_ARCSEC = 0.187
# North-up, East-left 4x11 MegaCam layout: (row 0 = North, col 0 = East)
MEGACAM_NORTH_CCDS = frozenset(list(range(18)) + [36, 37])


def megacam_ccd_rc(ccd_nb):
    """Return ``(row, col)`` of MegaCam CCD ``ccd_nb`` in the 4x11 focal plane."""
    ccd = int(ccd_nb)
    if ccd < 9:
        return 0, ccd + 1
    if ccd < 18:
        return 1, ccd - 9 + 1
    if ccd < 27:
        return 2, ccd - 18 + 1
    if ccd < 36:
        return 3, ccd - 27 + 1
    return {36: (1, 0), 37: (1, 10), 38: (2, 0), 39: (2, 10)}[ccd]


def megacam_ccd_to_fp(ccd_nb, x, y):
    """Map raw CCD pixel coordinates ``(x, y)`` to North-up, East-left focal
    plane coordinates in arcsec relative to the mosaic center."""
    ccd = np.asarray(ccd_nb, dtype=np.int32)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    is_north = (ccd < 18) | (ccd == 36) | (ccd == 37)
    x_disp = np.where(is_north, MEGACAM_NX - x, x)
    y_disp = np.where(is_north, MEGACAM_NY - y, y)
    # Row 0 is North (top, +y_fp), row 3 is South (-y_fp)
    # Col 0 is East (left, -x_fp), col 10 is West (right, +x_fp)
    row = np.empty_like(ccd)
    col = np.empty_like(ccd)
    for c in range(40):
        r_c, col_c = megacam_ccd_rc(c)
        m = ccd == c
        row[m] = r_c
        col[m] = col_c
    # Nominal gaps (~70 pix x, ~425 pix y between rows 0-1 and 2-3, ~1000 pix middle)
    step_x = MEGACAM_NX + 70.0
    step_y = MEGACAM_NY + 425.0
    x_fp = ((col - 5.0) * step_x + (x_disp - 0.5 * MEGACAM_NX)) * MEGACAM_PIXEL_ARCSEC
    y_fp = ((1.5 - row) * step_y + (y_disp - 0.5 * MEGACAM_NY)) * MEGACAM_PIXEL_ARCSEC
    return x_fp, y_fp


@contextmanager
def _hats_dir(path):
    """Yield the directory holding a HATS ``dataset/`` from a directory, fetch
    manifest ``.json``, or ``.tar`` bundle."""
    resolved = fetch.product(path) if str(path).endswith(".json") else Path(path)
    with bundle.reading(resolved) as root:
        root = Path(root)
        for cand in (root, root / "catalogs" / "calibrated"):
            if (cand / "dataset").is_dir():
                yield cand
                return
        raise FileNotFoundError(f"no HATS dataset/ found under {path} ({root})")


def _parquet_files(hats_root):
    """Sorted list of HATS parquet partition paths."""
    return sorted((Path(hats_root) / "dataset").glob("Norder=*/Dir=*/*.parquet"))


def _partition_map(hats_root):
    """Map ``Npix=...parquet`` filename to full path."""
    return {p.name: p for p in _parquet_files(hats_root)}


def _read_struct(path, columns):
    """Read parquet columns into a numpy structured array compatible with
    :func:`sp_validation.sample.pipeline.with_derived` and :mod:`response`."""
    tbl = pq.read_table(path, columns=columns)
    arrays = {name: tbl.column(name).to_numpy(zero_copy_only=False) for name in columns}
    n = len(tbl)
    dtype = [(name, arrays[name].dtype) for name in columns]
    out = np.empty(n, dtype=dtype)
    for name in columns:
        out[name] = arrays[name]
    return out


def _unit_xyz(ra_deg, dec_deg):
    ra = np.deg2rad(np.asarray(ra_deg, dtype=np.float64))
    dec = np.deg2rad(np.asarray(dec_deg, dtype=np.float64))
    c = np.cos(dec)
    return np.column_stack([c * np.cos(ra), c * np.sin(ra), np.sin(dec)])


def _make_patch_centers(ra_deg, dec_deg, npatch=150, seed=42):
    """Build deterministic spatial jackknife patch centers on the unit sphere."""
    xyz = _unit_xyz(ra_deg, dec_deg)
    rng = np.random.default_rng(seed)
    n = len(xyz)
    if n > 200_000:
        idx = rng.choice(n, size=200_000, replace=False)
        sample = xyz[idx]
    else:
        sample = xyz
    k = min(npatch, len(sample))
    centers, _ = kmeans2(sample, k, minit="++", iter=30, seed=rng)
    norms = np.linalg.norm(centers, axis=1, keepdims=True)
    return centers / np.maximum(norms, 1e-12)


def _assign_patches(ra_deg, dec_deg, centers):
    """Assign each ``(ra, dec)`` to its nearest patch center."""
    xyz = _unit_xyz(ra_deg, dec_deg)
    tree = cKDTree(centers)
    _, labels = tree.query(xyz, k=1)
    return labels.astype(np.int32)


def _footprint_patch_centers(footprint_path, npatch=150, seed=42):
    """Build spatial jackknife centers from occupied pixels of a footprint map."""
    fp = hp.read_map(str(footprint_path))
    nside = hp.get_nside(fp)
    if nside > 256:
        fp = hp.ud_grade(fp.astype(np.float64), 256)
        nside = 256
    occ = np.flatnonzero(fp > 0)
    theta, phi = hp.pix2ang(nside, occ)
    ra = np.rad2deg(phi)
    dec = 90.0 - np.rad2deg(theta)
    return _make_patch_centers(ra, dec, npatch=npatch, seed=seed)


def _jk_mean_err(patch_sum, patch_count):
    """Delete-one-patch jackknife mean and standard error from per-patch sums.

    Parameters
    ----------
    patch_sum : ndarray, shape ``(npatch, nbin)``
    patch_count : ndarray, shape ``(npatch, nbin)``
    """
    tot_s = patch_sum.sum(axis=0)
    tot_n = patch_count.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(tot_n > 0, tot_s / tot_n, np.nan)
    err = np.full_like(mean, np.nan, dtype=np.float64)
    for b in range(mean.shape[0]):
        occ = patch_count[:, b] > 0
        k = int(occ.sum())
        if k < 2 or tot_n[b] <= 0:
            continue
        loo_n = tot_n[b] - patch_count[occ, b]
        loo_s = tot_s[b] - patch_sum[occ, b]
        valid = loo_n > 0
        if valid.sum() < 2:
            continue
        est = loo_s[valid] / loo_n[valid]
        m = len(est)
        err[b] = np.sqrt((m - 1.0) / m * np.sum((est - est.mean()) ** 2))
    return mean, err


def _workers(n):
    if n and n > 0:
        return int(n)
    return max(1, min(int(os.environ.get("SLURM_CPUS_PER_TASK", 8)), 64))


def _pmap(fn, tasks, workers):
    """Map ``fn`` over ``tasks``, running in-process when ``workers == 1`` and
    using a ``spawn`` process pool otherwise to avoid fork-with-threads deadlocks."""
    n = _workers(workers)
    if n <= 1 or len(tasks) <= 1:
        return [fn(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("spawn")) as ex:
        return list(ex.map(fn, tasks))


# --------------------------------------------------------------------------- #
# 1. Selection cuts & r-band magnitude histogram (DECADE Fig 1 & Table 1)
# --------------------------------------------------------------------------- #
SELECTION_GROUPS = [
    ("se_overlap", "SE flags & tile overlap", ("FLAGS", "overlap")),
    (
        "masks",
        "Masks (star, manual, MaxiMask, r-band)",
        ("MASK_4_Stars", "MASK_8_Manual", "MASK_1024_Maximask", "MASK_64_r"),
    ),
    (
        "epochs_mag",
        "Epochs, magnitude & ngmix fit",
        (
            "N_EPOCH",
            "mag",
            "NGMIX_MCAL_TYPES_FAIL",
            "NGMIX_N_EPOCH",
            "NGMIX_G1_PSF_ORIG_NOSHEAR",
            "NGMIX_G2_PSF_ORIG_NOSHEAR",
        ),
    ),
]


def _selection_worker(args):
    path, selection, tiles, mag_edges = args
    pf = pq.ParquetFile(path)
    cols = pipeline.source_columns(
        selection, available=pf.schema_arrow.names, metacal_only_noshear=True
    )
    data = _read_struct(path, cols)
    n = len(data)
    columns = pipeline.with_derived(data, tiles)
    cut_objs = masks.get_masks_from_config(selection, columns)[0]
    cut_cfg = selection["dat"]

    # Individual masks
    indiv = {}
    for cfg_entry, cut_obj in zip(cut_cfg, cut_objs):
        indiv[cfg_entry["col_name"]] = np.asarray(cut_obj._mask, dtype=bool)

    mc_cuts = response.Cuts.from_config(selection["metacal"])
    ns = response.branch_columns(data, "ns")
    mcal_mask = response.select(ns, mc_cuts)

    # Individual & cumulative counts over all dat cuts + metacal
    n_stages = len(cut_cfg) + 2  # raw + dat cuts + metacal
    single_counts = np.zeros(n_stages, dtype=np.int64)
    cum_counts = np.zeros(n_stages, dtype=np.int64)
    single_counts[0] = n
    cum_counts[0] = n

    cum = np.ones(n, dtype=bool)
    for i, cfg_entry in enumerate(cut_cfg, start=1):
        m = indiv[cfg_entry["col_name"]]
        single_counts[i] = int(m.sum())
        cum = cum & m
        cum_counts[i] = int(cum.sum())
    single_counts[-1] = int(mcal_mask.sum())
    cum_final = cum & mcal_mask
    cum_counts[-1] = int(cum_final.sum())

    # Grouped counts & r-band magnitude histograms (DECADE Fig 1 & Table 1 style)
    mag = np.asarray(columns["mag"], dtype=np.float64)
    n_groups = len(SELECTION_GROUPS) + 2  # raw + 3 groups + metacal
    grp_single = np.zeros(n_groups, dtype=np.int64)
    grp_cum = np.zeros(n_groups, dtype=np.int64)
    grp_hist = np.zeros((n_groups, len(mag_edges) - 1), dtype=np.int64)

    grp_single[0] = n
    grp_cum[0] = n
    grp_hist[0] = np.histogram(mag, bins=mag_edges)[0]

    g_cum = np.ones(n, dtype=bool)
    for gi, (_, _, names) in enumerate(SELECTION_GROUPS, start=1):
        gm = np.ones(n, dtype=bool)
        for col in names:
            if col in indiv:
                gm &= indiv[col]
        grp_single[gi] = int(gm.sum())
        g_cum = g_cum & gm
        grp_cum[gi] = int(g_cum.sum())
        grp_hist[gi] = np.histogram(mag[g_cum], bins=mag_edges)[0]

    grp_single[-1] = int(mcal_mask.sum())
    g_cum = g_cum & mcal_mask
    grp_cum[-1] = int(g_cum.sum())
    grp_hist[-1] = np.histogram(mag[g_cum], bins=mag_edges)[0]
    return single_counts, cum_counts, grp_single, grp_cum, grp_hist


def run_selection(
    comprehensive,
    snapshot_path,
    config_path,
    out,
    *,
    expected=None,
    workers=None,
):
    selection = yaml.safe_load(Path(config_path).read_text())
    snap_dir = (
        fetch.product(snapshot_path)
        if str(snapshot_path).endswith(".json")
        else Path(snapshot_path)
    )
    tiles = sorted(snapshot.read(snap_dir)["objects"])
    mag_edges = np.linspace(15.0, 28.0, 131)

    with _hats_dir(comprehensive) as comp_dir:
        files = _parquet_files(comp_dir)
        tasks = [(f, selection, tiles, mag_edges) for f in files]
        results = _pmap(_selection_worker, tasks, workers)

    single_counts = sum(r[0] for r in results)
    cum_counts = sum(r[1] for r in results)
    grp_single = sum(r[2] for r in results)
    grp_cum = sum(r[3] for r in results)
    grp_hist = sum(r[4] for r in results)

    if expected is not None and int(cum_counts[-1]) != int(expected):
        raise ValueError(
            f"selection retained {int(cum_counts[-1])} rows; expected {int(expected)}"
        )

    total = int(cum_counts[0])

    def _clean_lbl(raw):
        s = str(raw)
        return s[2:-1] if s.startswith('r"') and s.endswith('"') else s

    cut_labels = (
        ["All detections"]
        + [_clean_lbl(c["label"]) for c in selection["dat"]]
        + ["Metacalibration (SNR, size, flags)"]
    )
    group_labels = (
        ["All detections"]
        + [label for _, label, _ in SELECTION_GROUPS]
        + ["+ Metacalibration cuts"]
    )
    payload = {
        "total_rows": total,
        "selected_rows": int(cum_counts[-1]),
        "mag_band": "r",
        "mag_column": "MAG_AUTO",
        "mag_edges": mag_edges.tolist(),
        "stages": [
            {
                "label": lbl,
                "single_count": int(sc),
                "single_pct": 100.0 * float(sc) / total,
                "cumulative_count": int(cc),
                "cumulative_pct": 100.0 * float(cc) / total,
            }
            for lbl, sc, cc in zip(cut_labels, single_counts, cum_counts)
        ],
        "groups": [
            {
                "label": lbl,
                "single_count": int(sc),
                "single_pct": 100.0 * float(sc) / total,
                "cumulative_count": int(cc),
                "cumulative_pct": 100.0 * float(cc) / total,
                "mag_hist": h.tolist(),
            }
            for lbl, sc, cc, h in zip(group_labels, grp_single, grp_cum, grp_hist)
        ],
    }
    Path(out).write_text(json.dumps(payload, indent=2) + "\n")
    return payload


# --------------------------------------------------------------------------- #
# 2. 2D (T/T_PSF, SNR) weight grid diagnostics (DECADE Fig 4)
# --------------------------------------------------------------------------- #
def _weight_grid_worker(args):
    path, selection, tiles, snr_edges, size_edges = args
    pf = pq.ParquetFile(path)
    cols = pipeline.source_columns(selection, available=pf.schema_arrow.names)
    data = _read_struct(path, cols)
    _, kept = pipeline.preselect(data, selection, tiles)
    mc_cuts = response.Cuts.from_config(selection["metacal"])
    ns = response.branch_columns(data, "ns")
    keep = kept[-1] & response.select(ns, mc_cuts)

    n_snr = len(snr_edges) - 1
    n_size = len(size_edges) - 1
    count = np.zeros((n_snr, n_size), dtype=np.int64)
    sum_r = np.zeros((n_snr, n_size), dtype=np.float64)
    sum_ee = np.zeros((n_snr, n_size), dtype=np.float64)
    if not np.any(keep):
        return count, sum_r, sum_ee

    sub = data[keep]
    ns_k = response.branch_columns(sub, "ns")
    i_snr = response.cell_index(ns_k["snr"], snr_edges)
    i_size = response.cell_index(ns_k["size"], size_edges)
    flat = i_snr * n_size + i_size
    ncell = n_snr * n_size

    step = selection["metacal"].get("step", 0.01)
    branch_map = {b: response.branch_columns(sub, b) for b in response.BRANCHES}
    r_mat = response.shear_response(branch_map, step)
    r_gal = 0.5 * (r_mat[0, 0] + r_mat[1, 1])
    ee = 0.5 * (ns_k["g1"] ** 2 + ns_k["g2"] ** 2)

    valid = np.isfinite(r_gal) & np.isfinite(ee)
    flat = flat[valid]
    r_gal = r_gal[valid]
    ee = ee[valid]

    count = np.bincount(flat, minlength=ncell).reshape(n_snr, n_size)
    sum_r = np.bincount(flat, weights=r_gal, minlength=ncell).reshape(n_snr, n_size)
    sum_ee = np.bincount(flat, weights=ee, minlength=ncell).reshape(n_snr, n_size)
    return count, sum_r, sum_ee


def run_weight_grid(
    comprehensive, snapshot_path, weight_table_path, config_path, out, *, workers=None
):
    selection = yaml.safe_load(Path(config_path).read_text())
    snap_dir = (
        fetch.product(snapshot_path)
        if str(snapshot_path).endswith(".json")
        else Path(snapshot_path)
    )
    tiles = sorted(snapshot.read(snap_dir)["objects"])
    table = response.read_table(weight_table_path)
    snr_edges = np.asarray(table.snr_edges, dtype=np.float64)
    size_edges = np.asarray(table.size_edges, dtype=np.float64)

    with _hats_dir(comprehensive) as comp_dir:
        files = _parquet_files(comp_dir)
        tasks = [(f, selection, tiles, snr_edges, size_edges) for f in files]
        results = _pmap(_weight_grid_worker, tasks, workers)

    count = sum(r[0] for r in results)
    sum_r = sum(r[1] for r in results)
    sum_ee = sum(r[2] for r in results)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_r = np.where(count > 0, sum_r / count, np.nan)
        sigma_e = np.where(count > 0, np.sqrt(sum_ee / count), np.nan)

    np.savez_compressed(
        out,
        snr_edges=snr_edges,
        size_edges=size_edges,
        count=count,
        mean_r=mean_r,
        sigma_e=sigma_e,
        weight=np.asarray(table.w, dtype=np.float64),
    )


# --------------------------------------------------------------------------- #
# 3. Per-bin & full-sample summary table with H12 and C13 (DECADE Table 2)
# --------------------------------------------------------------------------- #
def _c13_worker(args):
    cal_path, comp_path, r_by_bin = args
    cal = pq.read_table(
        cal_path, columns=["TILE_ID", "NUMBER", "w_des", "TOM_BIN_ID"]
    ).to_pandas()
    comp = pq.read_table(
        comp_path,
        columns=[
            "TILE_ID",
            "NUMBER",
            "NGMIX_G1_NOSHEAR",
            "NGMIX_G2_NOSHEAR",
            "NGMIX_G1_ERR_NOSHEAR",
            "NGMIX_G2_ERR_NOSHEAR",
        ],
    ).to_pandas()
    merged = cal.merge(comp, on=["TILE_ID", "NUMBER"], how="inner")
    # 6 groups: bins 1..4, tomo union (1..4), full sample (0..4)
    out = {}
    for key, mask in (
        ("bin1", merged["TOM_BIN_ID"] == 1),
        ("bin2", merged["TOM_BIN_ID"] == 2),
        ("bin3", merged["TOM_BIN_ID"] == 3),
        ("bin4", merged["TOM_BIN_ID"] == 4),
        ("tomo", merged["TOM_BIN_ID"] > 0),
        ("all", np.ones(len(merged), dtype=bool)),
    ):
        sub = merged.loc[mask]
        if len(sub) == 0:
            out[key] = np.zeros(5, dtype=np.float64)
            continue
        w = sub["w_des"].to_numpy(dtype=np.float64)
        g1 = sub["NGMIX_G1_NOSHEAR"].to_numpy(dtype=np.float64)
        g2 = sub["NGMIX_G2_NOSHEAR"].to_numpy(dtype=np.float64)
        s1 = sub["NGMIX_G1_ERR_NOSHEAR"].to_numpy(dtype=np.float64)
        s2 = sub["NGMIX_G2_ERR_NOSHEAR"].to_numpy(dtype=np.float64)
        good = (
            np.isfinite(w)
            & np.isfinite(g1)
            & np.isfinite(g2)
            & np.isfinite(s1)
            & np.isfinite(s2)
        )
        w, g1, g2, s1, s2 = w[good], g1[good], g2[good], s1[good], s2[good]
        w2 = w * w
        sig_m2 = 0.5 * (s1 * s1 + s2 * s2)
        e2 = 0.5 * (g1 * g1 + g2 * g2)
        out[key] = np.array(
            [
                float(len(w)),
                float(w.sum()),
                float(w2.sum()),
                float((w2 * (e2 - sig_m2)).sum()),
                float((w2 * sig_m2).sum()),
            ],
            dtype=np.float64,
        )
    # Second-pass denominator for C13 neff needs sigma_e_C13 first; so we also
    # return a small per-galaxy histogram or do two fast passes. We do two passes
    # cleanly via a second tiny helper below.
    return out


def _c13_neff_worker(args):
    cal_path, comp_path, r_by_bin, sigma_c13_by_bin = args
    cal = pq.read_table(
        cal_path, columns=["TILE_ID", "NUMBER", "w_des", "TOM_BIN_ID"]
    ).to_pandas()
    comp = pq.read_table(
        comp_path,
        columns=["TILE_ID", "NUMBER", "NGMIX_G1_ERR_NOSHEAR", "NGMIX_G2_ERR_NOSHEAR"],
    ).to_pandas()
    merged = cal.merge(comp, on=["TILE_ID", "NUMBER"], how="inner")
    out = {}
    for key, mask in (
        ("bin1", merged["TOM_BIN_ID"] == 1),
        ("bin2", merged["TOM_BIN_ID"] == 2),
        ("bin3", merged["TOM_BIN_ID"] == 3),
        ("bin4", merged["TOM_BIN_ID"] == 4),
        ("tomo", merged["TOM_BIN_ID"] > 0),
        ("all", np.ones(len(merged), dtype=bool)),
    ):
        sub = merged.loc[mask]
        if len(sub) == 0:
            out[key] = 0.0
            continue
        w = sub["w_des"].to_numpy(dtype=np.float64)
        s1 = sub["NGMIX_G1_ERR_NOSHEAR"].to_numpy(dtype=np.float64)
        s2 = sub["NGMIX_G2_ERR_NOSHEAR"].to_numpy(dtype=np.float64)
        good = np.isfinite(w) & np.isfinite(s1) & np.isfinite(s2)
        w, s1, s2 = w[good], s1[good], s2[good]
        R = r_by_bin[key]
        sig2 = sigma_c13_by_bin[key] ** 2
        denom = (w * w * (R * R * sig2 + 0.5 * (s1 * s1 + s2 * s2))).sum()
        out[key] = float(denom)
    return out


def run_sample_summary(
    comprehensive,
    tomographic_sample,
    response_path,
    bin_responses_path,
    survey_path,
    survey_tomo_path,
    out,
    *,
    workers=None,
):
    resp_all = json.loads(Path(response_path).read_text())
    resp_bins = json.loads(Path(bin_responses_path).read_text())
    survey = json.loads(Path(survey_path).read_text())
    survey_tomo = json.loads(Path(survey_tomo_path).read_text())

    bin_recs = resp_bins["bins"]["records"]
    r_by_bin = {
        f"bin{b}": 0.5 * (bin_recs[str(b)]["R"][0][0] + bin_recs[str(b)]["R"][1][1])
        for b in (1, 2, 3, 4)
    }
    r_by_bin["all"] = 0.5 * (resp_all["R"][0][0] + resp_all["R"][1][1])
    # Weight-averaged response for tomographic union
    w_bins = np.array(
        [survey_tomo["samples"][f"bin{b}"]["sum_w"] for b in (1, 2, 3, 4)]
    )
    r_by_bin["tomo"] = float(
        np.sum(w_bins * np.array([r_by_bin[f"bin{b}"] for b in (1, 2, 3, 4)]))
        / w_bins.sum()
    )

    with _hats_dir(comprehensive) as comp_dir, _hats_dir(tomographic_sample) as cal_dir:
        comp_map = _partition_map(comp_dir)
        cal_map = _partition_map(cal_dir)
        common = sorted(set(comp_map) & set(cal_map))
        tasks1 = [(cal_map[k], comp_map[k], r_by_bin) for k in common]
        res1 = _pmap(_c13_worker, tasks1, workers)

        sums = {
            k: sum(r[k] for r in res1)
            for k in ("bin1", "bin2", "bin3", "bin4", "tomo", "all")
        }
        sigma_c13 = {}
        for k, arr in sums.items():
            R = r_by_bin[k]
            sig2 = max(arr[3] / (arr[2] * R * R), 0.0) if arr[2] > 0 else np.nan
            sigma_c13[k] = float(np.sqrt(sig2))

        tasks2 = [(cal_map[k], comp_map[k], r_by_bin, sigma_c13) for k in common]
        res2 = _pmap(_c13_neff_worker, tasks2, workers)
        denoms = {
            k: sum(r[k] for r in res2)
            for k in ("bin1", "bin2", "bin3", "bin4", "tomo", "all")
        }

    full_area_arcmin2 = float(survey["area_deg2"]) * 3600.0
    tomo_area_arcmin2 = float(survey_tomo["area_deg2"]) * 3600.0

    rows = {}
    for b in (1, 2, 3, 4):
        key = f"bin{b}"
        rec = bin_recs[str(b)]
        sv = survey_tomo["samples"][key]
        n_count = int(survey["bin_counts"][str(b)])
        R = r_by_bin[key]
        sw = sums[key][1]
        sig2 = sigma_c13[key] ** 2
        neff_c13 = float(sig2 * (sw * R) ** 2 / denoms[key] / tomo_area_arcmin2)
        rows[key] = {
            "label": f"Bin {b}",
            "area_deg2": float(survey_tomo["area_deg2"]),
            "count": n_count,
            "n_raw": n_count / tomo_area_arcmin2,
            "R_gamma_1": float(rec["R_shear"][0][0]),
            "R_S_1": float(rec["R_selection"][0][0]),
            "R_tot_1": float(rec["R"][0][0]),
            "R_gamma_2": float(rec["R_shear"][1][1]),
            "R_S_2": float(rec["R_selection"][1][1]),
            "R_tot_2": float(rec["R"][1][1]),
            "n_eff_C13": neff_c13,
            "sigma_e_C13": sigma_c13[key],
            "n_eff_H12": float(sv["n_eff"]),
            "sigma_e_H12": float(sv["sigma_e"]),
            "mean_gamma_1": float(rec["c_g"][0]),
            "mean_gamma_2": float(rec["c_g"][1]),
        }

    # Tomographic union (bins 1-4)
    n_tomo = sum(int(survey["bin_counts"][str(b)]) for b in (1, 2, 3, 4))
    sw_tomo = sum(
        float(survey_tomo["samples"][f"bin{b}"]["sum_w"]) for b in (1, 2, 3, 4)
    )
    sw2_tomo = sum(
        float(survey_tomo["samples"][f"bin{b}"]["sum_w2"]) for b in (1, 2, 3, 4)
    )
    rows["tomo"] = {
        "label": "Tomographic union (bins 1–4)",
        "area_deg2": float(survey_tomo["area_deg2"]),
        "count": n_tomo,
        "n_raw": n_tomo / tomo_area_arcmin2,
        "n_eff_C13": float(
            (sigma_c13["tomo"] ** 2)
            * (sums["tomo"][1] * r_by_bin["tomo"]) ** 2
            / denoms["tomo"]
            / tomo_area_arcmin2
        ),
        "sigma_e_C13": sigma_c13["tomo"],
        "n_eff_H12": float((sw_tomo**2) / sw2_tomo / tomo_area_arcmin2),
        "sigma_e_H12": float(
            np.sqrt(
                sum(
                    float(survey_tomo["samples"][f"bin{b}"]["sum_w2"])
                    * float(survey_tomo["samples"][f"bin{b}"]["sigma_e"]) ** 2
                    for b in (1, 2, 3, 4)
                )
                / sw2_tomo
            )
        ),
    }

    # Full non-tomographic calibrated sample
    sv_all = survey["samples"]["all"]
    n_all = int(survey["rows"])
    R_all = r_by_bin["all"]
    rows["all"] = {
        "label": "Full sample",
        "area_deg2": float(survey["area_deg2"]),
        "count": n_all,
        "n_raw": n_all / full_area_arcmin2,
        "R_gamma_1": float(resp_all["R_shear"][0][0]),
        "R_S_1": float(resp_all["R_selection"][0][0]),
        "R_tot_1": float(resp_all["R"][0][0]),
        "R_gamma_2": float(resp_all["R_shear"][1][1]),
        "R_S_2": float(resp_all["R_selection"][1][1]),
        "R_tot_2": float(resp_all["R"][1][1]),
        "n_eff_C13": float(
            (sigma_c13["all"] ** 2)
            * (sums["all"][1] * R_all) ** 2
            / denoms["all"]
            / full_area_arcmin2
        ),
        "sigma_e_C13": sigma_c13["all"],
        "n_eff_H12": float(sv_all["n_eff"]),
        "sigma_e_H12": float(sv_all["sigma_e"]),
        "mean_gamma_1": float(resp_all["c_g"][0]),
        "mean_gamma_2": float(resp_all["c_g"][1]),
    }

    payload = {
        "full_area_deg2": float(survey["area_deg2"]),
        "tomo_area_deg2": float(survey_tomo["area_deg2"]),
        "matched_rows_c13": int(sums["all"][0]),
        "samples": rows,
    }
    Path(out).write_text(json.dumps(payload, indent=2) + "\n")
    return payload


# --------------------------------------------------------------------------- #
# 4. Sky maps & 10-sigma depth histograms (DECADE Figs 2, 3, 12, input to 13)
# --------------------------------------------------------------------------- #
MAGLIM_BANDS = ("u", "g", "r", "i", "z", "z2")
MAGLIM_1SIGMA_TO_10SIGMA = (
    2.5  # PhotoPipe MAG_LIM is 1-sigma GAaP; subtract 2.5*log10(10)
)


def _skymap_cal_worker(args):
    path, nside = args
    tbl = pq.read_table(
        path, columns=["RA", "Dec", "e1", "e2", "w_des", "N_EPOCH", "TOM_BIN_ID"]
    )
    ra = tbl.column("RA").to_numpy(zero_copy_only=False)
    dec = tbl.column("Dec").to_numpy(zero_copy_only=False)
    e1 = tbl.column("e1").to_numpy(zero_copy_only=False).astype(np.float64)
    e2 = tbl.column("e2").to_numpy(zero_copy_only=False).astype(np.float64)
    w = tbl.column("w_des").to_numpy(zero_copy_only=False).astype(np.float64)
    ne = tbl.column("N_EPOCH").to_numpy(zero_copy_only=False).astype(np.float64)
    tb = tbl.column("TOM_BIN_ID").to_numpy(zero_copy_only=False)

    pix = hp.ang2pix(nside, ra, dec, lonlat=True)
    upix, inv = np.unique(pix, return_inverse=True)
    m = len(upix)
    return (
        upix,
        np.bincount(inv, minlength=m).astype(np.int64),
        np.bincount(inv, weights=(tb > 0).astype(np.float64), minlength=m).astype(
            np.int64
        ),
        np.bincount(inv, weights=w, minlength=m),
        np.bincount(inv, weights=w * w, minlength=m),
        np.bincount(inv, weights=w * e1, minlength=m),
        np.bincount(inv, weights=w * e2, minlength=m),
        np.bincount(inv, weights=ne, minlength=m),
    )


def _skymap_comp_worker(args):
    path, nside = args
    cols = [
        "XWIN_WORLD",
        "YWIN_WORLD",
        "NGMIX_T_PSF_ORIG_NOSHEAR",
        "EXTINCTION",
        *[f"MAG_LIM_{b}" for b in MAGLIM_BANDS],
    ]
    tbl = pq.read_table(path, columns=cols)
    ra = tbl.column("XWIN_WORLD").to_numpy(zero_copy_only=False)
    dec = tbl.column("YWIN_WORLD").to_numpy(zero_copy_only=False)
    pix = hp.ang2pix(nside, ra, dec, lonlat=True)
    upix, inv = np.unique(pix, return_inverse=True)
    m = len(upix)

    t_psf = (
        tbl.column("NGMIX_T_PSF_ORIG_NOSHEAR")
        .to_numpy(zero_copy_only=False)
        .astype(np.float64)
    )
    ok_t = np.isfinite(t_psf) & (t_psf > 0.01) & (t_psf < 4.0)
    fwhm = np.where(ok_t, 2.354820045 * np.sqrt(np.maximum(t_psf, 0.0) / 2.0), 0.0)
    fwhm_s = np.bincount(inv, weights=fwhm, minlength=m)
    fwhm_n = np.bincount(inv, weights=ok_t.astype(np.float64), minlength=m)

    ext = tbl.column("EXTINCTION").to_numpy(zero_copy_only=False).astype(np.float64)
    ok_e = np.isfinite(ext) & (ext >= 0.0) & (ext < 10.0)
    ext_s = np.bincount(inv, weights=np.where(ok_e, ext, 0.0), minlength=m)
    ext_n = np.bincount(inv, weights=ok_e.astype(np.float64), minlength=m)

    ml_s = np.zeros((len(MAGLIM_BANDS), m), dtype=np.float64)
    ml_n = np.zeros((len(MAGLIM_BANDS), m), dtype=np.float64)
    for bi, b in enumerate(MAGLIM_BANDS):
        v = tbl.column(f"MAG_LIM_{b}").to_numpy(zero_copy_only=False).astype(np.float64)
        ok = np.isfinite(v) & (v > 15.0) & (v < 35.0)
        ml_s[bi] = np.bincount(
            inv, weights=np.where(ok, v - MAGLIM_1SIGMA_TO_10SIGMA, 0.0), minlength=m
        )
        ml_n[bi] = np.bincount(inv, weights=ok.astype(np.float64), minlength=m)
    return upix, fwhm_s, fwhm_n, ext_s, ext_n, ml_s, ml_n


def _skymap_star_worker(args):
    path, nside = args
    tbl = pq.read_table(path, columns=["RA", "DEC", "HSM_FLAG_STAR", "HSM_FLAG_PSF"])
    ra = tbl.column("RA").to_numpy(zero_copy_only=False)
    dec = tbl.column("DEC").to_numpy(zero_copy_only=False)
    ok = (tbl.column("HSM_FLAG_STAR").to_numpy(zero_copy_only=False) == 0) & (
        tbl.column("HSM_FLAG_PSF").to_numpy(zero_copy_only=False) == 0
    )
    if not np.any(ok):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    pix = hp.ang2pix(nside, ra[ok], dec[ok], lonlat=True)
    upix, counts = np.unique(pix, return_counts=True)
    return upix.astype(np.int64), counts.astype(np.int64)


def run_sky_maps(
    comprehensive,
    tomographic_sample,
    stars_path,
    footprint_path,
    footprint_tomo_path,
    out,
    *,
    snapshot_path=None,
    nside=256,
    workers=None,
):
    npix = hp.nside2npix(nside)
    pix_area_arcmin2 = hp.nside2pixarea(nside, degrees=True) * 3600.0

    # Exact fractional coverage per nside-256 pixel from nside-4096 footprint
    fp_hi = hp.read_map(str(footprint_path)).astype(np.float64)
    fp_tomo_hi = hp.read_map(str(footprint_tomo_path)).astype(np.float64)
    f_sky = hp.ud_grade(fp_hi, nside, order_in="RING", order_out="RING")
    f_sky_tomo = hp.ud_grade(fp_tomo_hi, nside, order_in="RING", order_out="RING")

    n_gal = np.zeros(npix, dtype=np.int64)
    n_gal_tomo = np.zeros(npix, dtype=np.int64)
    sum_w = np.zeros(npix, dtype=np.float64)
    sum_w2 = np.zeros(npix, dtype=np.float64)
    sum_we1 = np.zeros(npix, dtype=np.float64)
    sum_we2 = np.zeros(npix, dtype=np.float64)
    sum_ne = np.zeros(npix, dtype=np.float64)

    with _hats_dir(tomographic_sample) as cal_dir:
        tasks = [(f, nside) for f in _parquet_files(cal_dir)]
        for upix, ng, ngt, sw, sw2, se1, se2, sne in _pmap(
            _skymap_cal_worker, tasks, workers
        ):
            n_gal[upix] += ng
            n_gal_tomo[upix] += ngt
            sum_w[upix] += sw
            sum_w2[upix] += sw2
            sum_we1[upix] += se1
            sum_we2[upix] += se2
            sum_ne[upix] += sne

    fwhm_s = np.zeros(npix, dtype=np.float64)
    fwhm_n = np.zeros(npix, dtype=np.float64)
    ext_s = np.zeros(npix, dtype=np.float64)
    ext_n = np.zeros(npix, dtype=np.float64)
    ml_s = np.zeros((len(MAGLIM_BANDS), npix), dtype=np.float64)
    ml_n = np.zeros((len(MAGLIM_BANDS), npix), dtype=np.float64)

    with _hats_dir(comprehensive) as comp_dir:
        tasks = [(f, nside) for f in _parquet_files(comp_dir)]
        for upix, fs, fn, es, en, ms, mn in _pmap(_skymap_comp_worker, tasks, workers):
            fwhm_s[upix] += fs
            fwhm_n[upix] += fn
            ext_s[upix] += es
            ext_n[upix] += en
            ml_s[:, upix] += ms
            ml_n[:, upix] += mn

    n_stars = np.zeros(npix, dtype=np.int64)
    with _hats_dir(stars_path) as star_dir:
        tasks = [(f, nside) for f in _parquet_files(star_dir)]
        for upix, cnt in _pmap(_skymap_star_worker, tasks, workers):
            n_stars[upix] += cnt

    # Optional ShapePipe HealSparse coverage maps (nexp, nflagged)
    nexp_map = np.full(npix, np.nan, dtype=np.float64)
    nflagged_map = np.full(npix, np.nan, dtype=np.float64)
    if snapshot_path is not None:
        import healsparse as hsp

        snap_dir = (
            fetch.product(snapshot_path)
            if str(snapshot_path).endswith(".json")
            else Path(snapshot_path)
        )
        for fname, target in (
            ("nexp_latest.hsp", nexp_map),
            ("nflagged_latest.hsp", nflagged_map),
        ):
            p = Path(snap_dir) / fname
            if p.is_file():
                m_hsp = hsp.HealSparseMap.read(str(p))
                deg = m_hsp.degrade(nside, reduction="mean")
                # HealSparse uses NESTED; convert valid pixels to RING
                valid = deg.valid_pixels
                ring = hp.nest2ring(nside, valid)
                target[ring] = deg[valid]

    with np.errstate(divide="ignore", invalid="ignore"):
        area = pix_area_arcmin2 * f_sky
        n_density = np.where(f_sky > 0.05, n_gal / area, np.nan)
        n_eff_map = np.where(
            (f_sky > 0.05) & (sum_w2 > 0), (sum_w**2) / sum_w2 / area, np.nan
        )
        mean_nepoch = np.where(n_gal > 0, sum_ne / n_gal, np.nan)
        mean_fwhm = np.where(fwhm_n > 0, fwhm_s / fwhm_n, np.nan)
        mean_ext = np.where(ext_n > 0, ext_s / ext_n, np.nan)
        star_density = np.where(f_sky > 0.05, n_stars / area, np.nan)
        maglim = np.where(ml_n > 0, ml_s / ml_n, np.nan)

    # Area-weighted 10-sigma limiting magnitude histograms
    ml_edges = np.linspace(19.5, 26.0, 131)
    ml_hists = np.zeros((len(MAGLIM_BANDS), len(ml_edges) - 1), dtype=np.float64)
    ml_medians = np.full(len(MAGLIM_BANDS), np.nan, dtype=np.float64)
    ml_p16 = np.full(len(MAGLIM_BANDS), np.nan, dtype=np.float64)
    ml_p84 = np.full(len(MAGLIM_BANDS), np.nan, dtype=np.float64)
    for bi in range(len(MAGLIM_BANDS)):
        ok = (f_sky > 0.05) & np.isfinite(maglim[bi])
        if np.any(ok):
            vals = maglim[bi, ok]
            wts = f_sky[ok]
            ml_hists[bi], _ = np.histogram(
                vals, bins=ml_edges, weights=wts, density=True
            )
            order = np.argsort(vals)
            cdf = np.cumsum(wts[order]) / np.sum(wts[order])
            ml_p16[bi] = float(np.interp(0.16, cdf, vals[order]))
            ml_medians[bi] = float(np.interp(0.50, cdf, vals[order]))
            ml_p84[bi] = float(np.interp(0.84, cdf, vals[order]))

    np.savez_compressed(
        out,
        nside=np.int32(nside),
        f_sky=f_sky.astype(np.float32),
        f_sky_tomo=f_sky_tomo.astype(np.float32),
        n_gal=n_gal,
        n_gal_tomo=n_gal_tomo,
        sum_w=sum_w,
        sum_w2=sum_w2,
        sum_we1=sum_we1,
        sum_we2=sum_we2,
        n_density=n_density.astype(np.float32),
        n_eff_map=n_eff_map.astype(np.float32),
        n_epoch=mean_nepoch.astype(np.float32),
        nexp=nexp_map.astype(np.float32),
        nflagged=nflagged_map.astype(np.float32),
        fwhm=mean_fwhm.astype(np.float32),
        extinction=mean_ext.astype(np.float32),
        star_density=star_density.astype(np.float32),
        maglim_bands=np.array(MAGLIM_BANDS),
        maglim=maglim.astype(np.float32),
        maglim_edges=ml_edges,
        maglim_hists=ml_hists,
        maglim_medians=ml_medians,
        maglim_p16=ml_p16,
        maglim_p84=ml_p84,
    )


# --------------------------------------------------------------------------- #
# 5. Mean PSF residuals in the MegaCam focal plane (DECADE Fig 5)
# --------------------------------------------------------------------------- #
def _focalplane_worker(args):
    path, nx_bins, ny_bins = args
    cols = [
        "CCD_NB",
        "X",
        "Y",
        "HSM_G1_STAR",
        "HSM_G2_STAR",
        "HSM_T_STAR",
        "HSM_G1_PSF",
        "HSM_G2_PSF",
        "HSM_T_PSF",
        "HSM_FLAG_STAR",
        "HSM_FLAG_PSF",
    ]
    tbl = pq.read_table(path, columns=cols)
    ccd = tbl.column("CCD_NB").to_numpy(zero_copy_only=False).astype(np.int32)
    x = tbl.column("X").to_numpy(zero_copy_only=False).astype(np.float64)
    y = tbl.column("Y").to_numpy(zero_copy_only=False).astype(np.float64)
    g1s = tbl.column("HSM_G1_STAR").to_numpy(zero_copy_only=False).astype(np.float64)
    g2s = tbl.column("HSM_G2_STAR").to_numpy(zero_copy_only=False).astype(np.float64)
    ts = tbl.column("HSM_T_STAR").to_numpy(zero_copy_only=False).astype(np.float64)
    g1p = tbl.column("HSM_G1_PSF").to_numpy(zero_copy_only=False).astype(np.float64)
    g2p = tbl.column("HSM_G2_PSF").to_numpy(zero_copy_only=False).astype(np.float64)
    tp = tbl.column("HSM_T_PSF").to_numpy(zero_copy_only=False).astype(np.float64)
    fs = tbl.column("HSM_FLAG_STAR").to_numpy(zero_copy_only=False)
    fp = tbl.column("HSM_FLAG_PSF").to_numpy(zero_copy_only=False)

    ok = (
        (fs == 0)
        & (fp == 0)
        & (ccd >= 0)
        & (ccd < 40)
        & np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(g1s)
        & np.isfinite(g1p)
        & np.isfinite(g2s)
        & np.isfinite(g2p)
        & np.isfinite(ts)
        & np.isfinite(tp)
        & (ts > 0.01)
        & (tp > 0.01)
    )
    shape = (40, ny_bins, nx_bins)
    count = np.zeros(shape, dtype=np.int64)
    s_de1 = np.zeros(shape, dtype=np.float64)
    s_de2 = np.zeros(shape, dtype=np.float64)
    s_dt = np.zeros(shape, dtype=np.float64)
    if not np.any(ok):
        return count, s_de1, s_de2, s_dt

    ccd = ccd[ok]
    x = x[ok]
    y = y[ok]
    de1 = g1s[ok] - g1p[ok]
    de2 = g2s[ok] - g2p[ok]
    dt_frac = 1.0 - tp[ok] / ts[ok]
    # Trim extreme >5-sigma single-star outliers in fractional size (blended stars)
    keep = (np.abs(de1) < 0.2) & (np.abs(de2) < 0.2) & (np.abs(dt_frac) < 0.5)
    ccd, x, y = ccd[keep], x[keep], y[keep]
    de1, de2, dt_frac = de1[keep], de2[keep], dt_frac[keep]

    is_north = (ccd < 18) | (ccd == 36) | (ccd == 37)
    x_disp = np.where(is_north, MEGACAM_NX - x, x)
    y_disp = np.where(is_north, MEGACAM_NY - y, y)
    ix = np.clip((x_disp / MEGACAM_NX * nx_bins).astype(np.int64), 0, nx_bins - 1)
    iy = np.clip((y_disp / MEGACAM_NY * ny_bins).astype(np.int64), 0, ny_bins - 1)
    flat = (ccd * ny_bins + iy) * nx_bins + ix
    ncell = 40 * ny_bins * nx_bins
    count = np.bincount(flat, minlength=ncell).reshape(shape)
    s_de1 = np.bincount(flat, weights=de1, minlength=ncell).reshape(shape)
    s_de2 = np.bincount(flat, weights=de2, minlength=ncell).reshape(shape)
    s_dt = np.bincount(flat, weights=dt_frac, minlength=ncell).reshape(shape)
    return count, s_de1, s_de2, s_dt


def run_psf_focalplane(stars_path, out, *, nx_bins=24, ny_bins=54, workers=None):
    with _hats_dir(stars_path) as star_dir:
        tasks = [(f, nx_bins, ny_bins) for f in _parquet_files(star_dir)]
        results = _pmap(_focalplane_worker, tasks, workers)
    count = sum(r[0] for r in results)
    s_de1 = sum(r[1] for r in results)
    s_de2 = sum(r[2] for r in results)
    s_dt = sum(r[3] for r in results)
    with np.errstate(divide="ignore", invalid="ignore"):
        de1 = np.where(count > 0, s_de1 / count, np.nan)
        de2 = np.where(count > 0, s_de2 / count, np.nan)
        dt_frac = np.where(count > 0, s_dt / count, np.nan)
    np.savez_compressed(
        out,
        count=count,
        de1=de1.astype(np.float32),
        de2=de2.astype(np.float32),
        dt_frac=dt_frac.astype(np.float32),
        total_stars=np.int64(count.sum()),
    )


# --------------------------------------------------------------------------- #
# 6. Brighter-fatter effect (DECADE Fig 6)
# --------------------------------------------------------------------------- #
def _bf_worker(args):
    path, mag_edges, centers = args
    cols = [
        "RA",
        "DEC",
        "MAG",
        "HSM_G1_STAR",
        "HSM_G2_STAR",
        "HSM_T_STAR",
        "HSM_G1_PSF",
        "HSM_G2_PSF",
        "HSM_T_PSF",
        "HSM_FLAG_STAR",
        "HSM_FLAG_PSF",
    ]
    tbl = pq.read_table(path, columns=cols)
    ra = tbl.column("RA").to_numpy(zero_copy_only=False)
    dec = tbl.column("DEC").to_numpy(zero_copy_only=False)
    mag = tbl.column("MAG").to_numpy(zero_copy_only=False).astype(np.float64)
    g1s = tbl.column("HSM_G1_STAR").to_numpy(zero_copy_only=False).astype(np.float64)
    g2s = tbl.column("HSM_G2_STAR").to_numpy(zero_copy_only=False).astype(np.float64)
    ts = tbl.column("HSM_T_STAR").to_numpy(zero_copy_only=False).astype(np.float64)
    g1p = tbl.column("HSM_G1_PSF").to_numpy(zero_copy_only=False).astype(np.float64)
    g2p = tbl.column("HSM_G2_PSF").to_numpy(zero_copy_only=False).astype(np.float64)
    tp = tbl.column("HSM_T_PSF").to_numpy(zero_copy_only=False).astype(np.float64)
    fs = tbl.column("HSM_FLAG_STAR").to_numpy(zero_copy_only=False)
    fp = tbl.column("HSM_FLAG_PSF").to_numpy(zero_copy_only=False)

    ok = (
        (fs == 0)
        & (fp == 0)
        & np.isfinite(mag)
        & (mag >= mag_edges[0])
        & (mag < mag_edges[-1])
        & np.isfinite(ts)
        & np.isfinite(tp)
        & (ts > 0.01)
        & (tp > 0.01)
        & np.isfinite(g1s)
        & np.isfinite(g1p)
        & np.isfinite(g2s)
        & np.isfinite(g2p)
    )
    npatch = len(centers)
    nbin = len(mag_edges) - 1
    cnt = np.zeros((npatch, nbin), dtype=np.int64)
    sums = np.zeros((5, npatch, nbin), dtype=np.float64)  # mag, dT, dT_frac, de1, de2
    if not np.any(ok):
        return cnt, sums

    ra, dec, mag = ra[ok], dec[ok], mag[ok]
    dt = ts[ok] - tp[ok]
    dt_frac = 1.0 - tp[ok] / ts[ok]
    de1 = g1s[ok] - g1p[ok]
    de2 = g2s[ok] - g2p[ok]
    keep = (np.abs(de1) < 0.2) & (np.abs(de2) < 0.2) & (np.abs(dt_frac) < 0.5)
    ra, dec, mag = ra[keep], dec[keep], mag[keep]
    dt, dt_frac, de1, de2 = dt[keep], dt_frac[keep], de1[keep], de2[keep]

    pid = _assign_patches(ra, dec, centers)
    bid = np.clip(np.searchsorted(mag_edges, mag, side="right") - 1, 0, nbin - 1)
    flat = pid * nbin + bid
    ncell = npatch * nbin
    cnt = np.bincount(flat, minlength=ncell).reshape(npatch, nbin)
    for k, arr in enumerate((mag, dt, dt_frac, de1, de2)):
        sums[k] = np.bincount(flat, weights=arr, minlength=ncell).reshape(npatch, nbin)
    return cnt, sums


def run_brighter_fatter(stars_path, footprint_path, out, *, npatch=150, workers=None):
    centers = _footprint_patch_centers(footprint_path, npatch=npatch)
    mag_edges = np.linspace(17.6, 22.0, 23)
    with _hats_dir(stars_path) as star_dir:
        tasks = [(f, mag_edges, centers) for f in _parquet_files(star_dir)]
        results = _pmap(_bf_worker, tasks, workers)
    cnt = sum(r[0] for r in results)
    sums = sum(r[1] for r in results)

    mag_mean, _ = _jk_mean_err(sums[0], cnt)
    dt_mean, dt_err = _jk_mean_err(sums[1], cnt)
    dtf_mean, dtf_err = _jk_mean_err(sums[2], cnt)
    de1_mean, de1_err = _jk_mean_err(sums[3], cnt)
    de2_mean, de2_err = _jk_mean_err(sums[4], cnt)

    payload = {
        "band": "r",
        "npatch": int(len(centers)),
        "total_stars": int(cnt.sum()),
        "mag_edges": mag_edges.tolist(),
        "counts": cnt.sum(axis=0).tolist(),
        "mag_mean": mag_mean.tolist(),
        "dT_arcsec2": dt_mean.tolist(),
        "dT_arcsec2_err": dt_err.tolist(),
        "dT_frac": dtf_mean.tolist(),
        "dT_frac_err": dtf_err.tolist(),
        "de1": de1_mean.tolist(),
        "de1_err": de1_err.tolist(),
        "de2": de2_mean.tolist(),
        "de2_err": de2_err.tolist(),
    }
    Path(out).write_text(json.dumps(payload, indent=2) + "\n")
    return payload


# --------------------------------------------------------------------------- #
# 7. PSF color dependence (DECADE Fig 7)
# --------------------------------------------------------------------------- #
def _psf_color_worker(args):
    star_path, comp_path, cal_path, color_edges, gal_edges, centers = args
    st = pq.read_table(
        star_path,
        columns=[
            "RA",
            "DEC",
            "HSM_G1_STAR",
            "HSM_G2_STAR",
            "HSM_T_STAR",
            "HSM_G1_PSF",
            "HSM_G2_PSF",
            "HSM_T_PSF",
            "HSM_FLAG_STAR",
            "HSM_FLAG_PSF",
        ],
    ).to_pandas()
    ok = (
        (st["HSM_FLAG_STAR"] == 0)
        & (st["HSM_FLAG_PSF"] == 0)
        & (st["HSM_T_STAR"] > 0.01)
        & (st["HSM_T_PSF"] > 0.01)
    )
    st = st.loc[ok]

    ct = pq.read_table(
        comp_path,
        columns=[
            "TILE_ID",
            "NUMBER",
            "XWIN_WORLD",
            "YWIN_WORLD",
            "MAG_GAAP_r",
            "MAG_GAAP_i",
        ],
    ).to_pandas()

    npatch = len(centers)
    nbin = len(color_edges) - 1
    cnt = np.zeros((npatch, nbin), dtype=np.int64)
    sums = np.zeros(
        (5, npatch, nbin), dtype=np.float64
    )  # ri, T_star, dT_frac, de1, de2
    n_matched = 0
    n_stars_in = len(st)

    if len(st) > 0 and len(ct) > 0:
        tree = cKDTree(
            _unit_xyz(ct["XWIN_WORLD"].to_numpy(), ct["YWIN_WORLD"].to_numpy())
        )
        dist, idx = tree.query(
            _unit_xyz(st["RA"].to_numpy(), st["DEC"].to_numpy()), k=1
        )
        sep_arcsec = np.rad2deg(dist) * 3600.0
        r_m = ct["MAG_GAAP_r"].to_numpy(dtype=np.float64)[idx]
        i_m = ct["MAG_GAAP_i"].to_numpy(dtype=np.float64)[idx]
        good_m = (
            (sep_arcsec < 1.0)
            & np.isfinite(r_m)
            & np.isfinite(i_m)
            & (r_m > 10.0)
            & (r_m < 30.0)
            & (i_m > 10.0)
            & (i_m < 30.0)
        )
        n_matched = int(good_m.sum())
        if n_matched > 0:
            ri = r_m[good_m] - i_m[good_m]
            ts = st["HSM_T_STAR"].to_numpy(dtype=np.float64)[good_m]
            tp = st["HSM_T_PSF"].to_numpy(dtype=np.float64)[good_m]
            de1 = (
                st["HSM_G1_STAR"].to_numpy(dtype=np.float64)[good_m]
                - st["HSM_G1_PSF"].to_numpy(dtype=np.float64)[good_m]
            )
            de2 = (
                st["HSM_G2_STAR"].to_numpy(dtype=np.float64)[good_m]
                - st["HSM_G2_PSF"].to_numpy(dtype=np.float64)[good_m]
            )
            dtf = 1.0 - tp / ts
            in_range = (
                (ri >= color_edges[0])
                & (ri < color_edges[-1])
                & (np.abs(de1) < 0.2)
                & (np.abs(de2) < 0.2)
                & (np.abs(dtf) < 0.5)
            )
            if np.any(in_range):
                ra = st["RA"].to_numpy()[good_m][in_range]
                dec = st["DEC"].to_numpy()[good_m][in_range]
                ri, ts, dtf, de1, de2 = (
                    ri[in_range],
                    ts[in_range],
                    dtf[in_range],
                    de1[in_range],
                    de2[in_range],
                )
                pid = _assign_patches(ra, dec, centers)
                bid = np.clip(
                    np.searchsorted(color_edges, ri, side="right") - 1, 0, nbin - 1
                )
                flat = pid * nbin + bid
                ncell = npatch * nbin
                cnt = np.bincount(flat, minlength=ncell).reshape(npatch, nbin)
                for k, arr in enumerate((ri, ts, dtf, de1, de2)):
                    sums[k] = np.bincount(flat, weights=arr, minlength=ncell).reshape(
                        npatch, nbin
                    )

    # Calibrated galaxy (r - i) distribution
    gal_hist = np.zeros(len(gal_edges) - 1, dtype=np.int64)
    if cal_path is not None:
        cal = pq.read_table(cal_path, columns=["TILE_ID", "NUMBER"]).to_pandas()
        gm = cal.merge(
            ct[["TILE_ID", "NUMBER", "MAG_GAAP_r", "MAG_GAAP_i"]],
            on=["TILE_ID", "NUMBER"],
            how="inner",
        )
        rm = gm["MAG_GAAP_r"].to_numpy(dtype=np.float64)
        im = gm["MAG_GAAP_i"].to_numpy(dtype=np.float64)
        ok_g = (
            np.isfinite(rm)
            & np.isfinite(im)
            & (rm > 10.0)
            & (rm < 30.0)
            & (im > 10.0)
            & (im < 30.0)
        )
        if np.any(ok_g):
            gal_hist = np.histogram(rm[ok_g] - im[ok_g], bins=gal_edges)[0]

    return cnt, sums, gal_hist, n_stars_in, n_matched


def run_psf_color(
    stars_path,
    comprehensive,
    calibrated_path,
    footprint_path,
    out,
    *,
    npatch=150,
    workers=None,
):
    centers = _footprint_patch_centers(footprint_path, npatch=npatch)
    color_edges = np.linspace(-0.4, 2.0, 25)
    gal_edges = np.linspace(-2.0, 4.0, 601)

    with (
        _hats_dir(stars_path) as star_dir,
        _hats_dir(comprehensive) as comp_dir,
        _hats_dir(calibrated_path) as cal_dir,
    ):
        smap = _partition_map(star_dir)
        cmap = _partition_map(comp_dir)
        calmap = _partition_map(cal_dir)
        common = sorted(set(smap) & set(cmap))
        tasks = [
            (smap[k], cmap[k], calmap.get(k), color_edges, gal_edges, centers)
            for k in common
        ]
        results = _pmap(_psf_color_worker, tasks, workers)

    cnt = sum(r[0] for r in results)
    sums = sum(r[1] for r in results)
    gal_hist = sum(r[2] for r in results)
    n_stars_in = int(sum(r[3] for r in results))
    n_matched = int(sum(r[4] for r in results))

    ri_mean, _ = _jk_mean_err(sums[0], cnt)
    t_mean, t_err = _jk_mean_err(sums[1], cnt)
    dtf_mean, dtf_err = _jk_mean_err(sums[2], cnt)
    de1_mean, de1_err = _jk_mean_err(sums[3], cnt)
    de2_mean, de2_err = _jk_mean_err(sums[4], cnt)

    # Galaxy r - i median & 95% interval
    cdf = np.cumsum(gal_hist) / max(float(gal_hist.sum()), 1.0)
    gal_centers = 0.5 * (gal_edges[:-1] + gal_edges[1:])
    gal_q025 = float(np.interp(0.025, cdf, gal_centers))
    gal_med = float(np.interp(0.50, cdf, gal_centers))
    gal_q975 = float(np.interp(0.975, cdf, gal_centers))

    payload = {
        "color": "r - i (PhotoPipe GAaP)",
        "npatch": int(len(centers)),
        "total_stars": n_stars_in,
        "matched_stars": n_matched,
        "match_fraction": float(n_matched / max(n_stars_in, 1)),
        "color_edges": color_edges.tolist(),
        "counts": cnt.sum(axis=0).tolist(),
        "color_mean": ri_mean.tolist(),
        "T_star_arcsec2": t_mean.tolist(),
        "T_star_arcsec2_err": t_err.tolist(),
        "dT_frac": dtf_mean.tolist(),
        "dT_frac_err": dtf_err.tolist(),
        "de1": de1_mean.tolist(),
        "de1_err": de1_err.tolist(),
        "de2": de2_mean.tolist(),
        "de2_err": de2_err.tolist(),
        "galaxy_ri_median": gal_med,
        "galaxy_ri_p025": gal_q025,
        "galaxy_ri_p975": gal_q975,
        "galaxy_ri_count": int(gal_hist.sum()),
    }
    Path(out).write_text(json.dumps(payload, indent=2) + "\n")
    return payload


# --------------------------------------------------------------------------- #
# 8. Mean calibrated shear vs Metacalibration quantities (DECADE Fig 8)
# --------------------------------------------------------------------------- #
MCAL_QUANTITIES = (
    ("e1_psf", r"$e_{\rm psf}^1$", False),
    ("e2_psf", r"$e_{\rm psf}^2$", False),
    ("r_minus_i", r"$r - i$", False),
    ("snr", r"SNR", True),
    ("T_psf", r"$T_{\rm psf}$ [$\mathrm{arcsec}^2$]", False),
    ("size_ratio", r"$T / T_{\rm psf}$", True),
)


def _extract_mcal_x(data, branch_cols, qname):
    if qname == "e1_psf":
        return np.asarray(data["NGMIX_G1_PSF_ORIG_NOSHEAR"], dtype=np.float64)
    if qname == "e2_psf":
        return np.asarray(data["NGMIX_G2_PSF_ORIG_NOSHEAR"], dtype=np.float64)
    if qname == "T_psf":
        return np.asarray(data["NGMIX_T_PSF_ORIG_NOSHEAR"], dtype=np.float64)
    if qname == "r_minus_i":
        r = np.asarray(data["MAG_GAAP_r"], dtype=np.float64)
        i = np.asarray(data["MAG_GAAP_i"], dtype=np.float64)
        ok = (
            np.isfinite(r)
            & np.isfinite(i)
            & (r > 10.0)
            & (r < 30.0)
            & (i > 10.0)
            & (i < 30.0)
        )
        return np.where(ok, r - i, np.nan)
    if qname == "snr":
        return np.asarray(branch_cols["snr"], dtype=np.float64)
    if qname == "size_ratio":
        return np.asarray(branch_cols["size"], dtype=np.float64)
    raise ValueError(qname)


def _mcal_quantile_worker(args):
    path, selection, tiles = args
    pf = pq.ParquetFile(path)
    cols = sorted(
        set(
            pipeline.source_columns(
                selection, available=pf.schema_arrow.names, metacal_only_noshear=True
            )
            + ["NGMIX_T_PSF_ORIG_NOSHEAR", "MAG_GAAP_r", "MAG_GAAP_i"]
        )
    )
    data = _read_struct(path, cols)
    _, kept = pipeline.preselect(data, selection, tiles)
    mc_cuts = response.Cuts.from_config(selection["metacal"])
    ns = response.branch_columns(data, "ns")
    keep = kept[-1] & response.select(ns, mc_cuts)
    sub = data[keep]
    ns_k = response.branch_columns(sub, "ns")
    out = {}
    for qname, _, _ in MCAL_QUANTITIES:
        v = _extract_mcal_x(sub, ns_k, qname)
        v = v[np.isfinite(v)]
        # Thin to keep memory tiny while preserving >1M samples across sky
        out[qname] = v[::4].astype(np.float32)
    return out


def _mcal_accum_worker(args):
    path, selection, tiles, table, edges_map, centers = args
    pf = pq.ParquetFile(path)
    cols = sorted(
        set(
            pipeline.source_columns(selection, available=pf.schema_arrow.names)
            + ["NGMIX_T_PSF_ORIG_NOSHEAR", "MAG_GAAP_r", "MAG_GAAP_i"]
        )
    )
    data = _read_struct(path, cols)
    _, kept = pipeline.preselect(data, selection, tiles)
    pre = kept[-1]
    data = data[pre]
    n_q = len(MCAL_QUANTITIES)
    npatch = len(centers)
    nbin = 20
    # Channels: 0:sw_ns, 1:swx_ns, 2:swg1_ns, 3:swg2_ns, 4:swR11_ns, 5:swR22_ns,
    #           6:sw_p1, 7:swg1_p1, 8:sw_m1, 9:swg1_m1,
    #           10:sw_p2, 11:swg2_p2, 12:sw_m2, 13:swg2_m2
    acc = np.zeros((n_q, 14, npatch, nbin), dtype=np.float64)
    if len(data) == 0:
        return acc

    mc_cuts = response.Cuts.from_config(selection["metacal"])
    step = selection["metacal"].get("step", 0.01)
    pid_all = _assign_patches(data["XWIN_WORLD"], data["YWIN_WORLD"], centers)

    ns = response.branch_columns(data, "ns")
    sel_ns = response.select(ns, mc_cuts)
    w_ns = np.zeros(len(data), dtype=np.float64)
    if np.any(sel_ns):
        w_ns[sel_ns] = response.weights(table, {k: v[sel_ns] for k, v in ns.items()})

    # Sheared branches (for exact bin-by-bin selection response R_S and R_gamma)
    branches = {}
    branch_map = {"ns": ns}
    for b in ("p1", "m1", "p2", "m2"):
        bc = response.branch_columns(data, b)
        branch_map[b] = bc
        bsel = response.select(bc, mc_cuts)
        bw = np.zeros(len(data), dtype=np.float64)
        if np.any(bsel):
            bw[bsel] = response.weights(table, {k: v[bsel] for k, v in bc.items()})
        branches[b] = (bc, bsel, bw)

    r_mat = response.shear_response(branch_map, step)
    r11 = r_mat[0, 0]
    r22 = r_mat[1, 1]

    ncell = npatch * nbin
    for qi, (qname, _, _) in enumerate(MCAL_QUANTITIES):
        edges = edges_map[qname]
        x_ns = _extract_mcal_x(data, ns, qname)
        ok_ns = sel_ns & np.isfinite(x_ns) & np.isfinite(r11) & np.isfinite(r22)
        if np.any(ok_ns):
            bid = np.clip(
                np.searchsorted(edges, x_ns[ok_ns], side="right") - 1, 0, nbin - 1
            )
            flat = pid_all[ok_ns] * nbin + bid
            w = w_ns[ok_ns]
            acc[qi, 0] = np.bincount(flat, weights=w, minlength=ncell).reshape(
                npatch, nbin
            )
            acc[qi, 1] = np.bincount(
                flat, weights=w * x_ns[ok_ns], minlength=ncell
            ).reshape(npatch, nbin)
            acc[qi, 2] = np.bincount(
                flat, weights=w * ns["g1"][ok_ns], minlength=ncell
            ).reshape(npatch, nbin)
            acc[qi, 3] = np.bincount(
                flat, weights=w * ns["g2"][ok_ns], minlength=ncell
            ).reshape(npatch, nbin)
            acc[qi, 4] = np.bincount(
                flat, weights=w * r11[ok_ns], minlength=ncell
            ).reshape(npatch, nbin)
            acc[qi, 5] = np.bincount(
                flat, weights=w * r22[ok_ns], minlength=ncell
            ).reshape(npatch, nbin)

        # Selection response per bin across the 4 sheared branches
        for b, ch_w, ch_g, gkey in (
            ("p1", 6, 7, "g1"),
            ("m1", 8, 9, "g1"),
            ("p2", 10, 11, "g2"),
            ("m2", 12, 13, "g2"),
        ):
            bc, bsel, bw = branches[b]
            xb = (
                _extract_mcal_x(data, bc, qname)
                if qname in ("snr", "size_ratio")
                else x_ns
            )
            ok_b = bsel & np.isfinite(xb)
            if np.any(ok_b):
                bid = np.clip(
                    np.searchsorted(edges, xb[ok_b], side="right") - 1, 0, nbin - 1
                )
                flat = pid_all[ok_b] * nbin + bid
                w = bw[ok_b]
                acc[qi, ch_w] = np.bincount(flat, weights=w, minlength=ncell).reshape(
                    npatch, nbin
                )
                acc[qi, ch_g] = np.bincount(
                    flat, weights=w * ns[gkey][ok_b], minlength=ncell
                ).reshape(npatch, nbin)
    return acc


def _mcal_calibrated_bin_means(arr, step=0.01):
    """Compute calibrated ``(x_mean, gamma1, gamma2, R1, R2)`` from ``(14, nbin)`` sums."""
    sw = arr[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        x_mean = arr[1] / sw
        g1_ns = arr[2] / sw
        g2_ns = arr[3] / sw
        r11_g = arr[4] / sw
        r22_g = arr[5] / sw
        r11_s = (arr[7] / arr[6] - arr[9] / arr[8]) / (2.0 * step)
        r22_s = (arr[11] / arr[10] - arr[13] / arr[12]) / (2.0 * step)
        r1 = r11_g + r11_s
        r2 = r22_g + r22_s
        gam1 = g1_ns / r1
        gam2 = g2_ns / r2
    # Subtract overall weighted mean across bins (matches mean-subtracted catalog)
    w_tot = np.sum(sw)
    gam1 = gam1 - np.nansum(sw * gam1) / w_tot
    gam2 = gam2 - np.nansum(sw * gam2) / w_tot
    return x_mean, gam1, gam2, r1, r2


def run_shear_vs_mcal(
    comprehensive,
    snapshot_path,
    weight_table_path,
    config_path,
    footprint_path,
    out,
    *,
    npatch=150,
    workers=None,
):
    selection = yaml.safe_load(Path(config_path).read_text())
    snap_dir = (
        fetch.product(snapshot_path)
        if str(snapshot_path).endswith(".json")
        else Path(snapshot_path)
    )
    tiles = sorted(snapshot.read(snap_dir)["objects"])
    table = response.read_table(weight_table_path)
    centers = _footprint_patch_centers(footprint_path, npatch=npatch)
    step = selection["metacal"].get("step", 0.01)

    with _hats_dir(comprehensive) as comp_dir:
        files = _parquet_files(comp_dir)
        # Pass 1: percentile bin edges from every 10th partition (~10% of sky)
        stride = max(1, len(files) // 180)
        q_tasks = [(f, selection, tiles) for f in files[::stride]]
        q_res = _pmap(_mcal_quantile_worker, q_tasks, workers)

        edges_map = {}
        pcts = np.linspace(0.0, 100.0, 21)
        for qname, _, _ in MCAL_QUANTITIES:
            vals = np.concatenate([r[qname] for r in q_res if len(r[qname])])
            edges = np.percentile(vals, pcts)
            edges[0] = -np.inf
            edges[-1] = np.inf
            edges_map[qname] = edges

        # Pass 2: full catalogue 5-branch bin-by-bin sums across 150 patches
        a_tasks = [(f, selection, tiles, table, edges_map, centers) for f in files]
        acc = sum(_pmap(_mcal_accum_worker, a_tasks, workers))

    # Jackknife errors & linear regressions
    results = {}
    k = len(centers)
    for qi, (qname, label, is_log) in enumerate(MCAL_QUANTITIES):
        tot = acc[qi].sum(axis=1)  # (14, 20)
        x_m, g1_m, g2_m, r1_m, r2_m = _mcal_calibrated_bin_means(tot, step=step)

        jk_g1 = np.empty((k, 20), dtype=np.float64)
        jk_g2 = np.empty((k, 20), dtype=np.float64)
        jk_x = np.empty((k, 20), dtype=np.float64)
        for p in range(k):
            loo = tot - acc[qi, :, p, :]
            xp, g1p, g2p, _, _ = _mcal_calibrated_bin_means(loo, step=step)
            jk_x[p], jk_g1[p], jk_g2[p] = xp, g1p, g2p

        def _jk_cov(samples):
            mu = np.nanmean(samples, axis=0)
            d = samples - mu
            return (k - 1.0) / k * (d.T @ d)

        cov1 = _jk_cov(jk_g1)
        cov2 = _jk_cov(jk_g2)
        err1 = np.sqrt(np.diag(cov1))
        err2 = np.sqrt(np.diag(cov2))

        # Weighted linear fit gamma = alpha * x + beta (inverse-variance weights
        # per bin, jackknife-propagated slope uncertainty)
        def _fit_slope(x, y, err, jk_x_arr, jk_y_arr):
            ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(err) & (err > 0)
            w = 1.0 / (err[ok] ** 2)
            A = np.column_stack([x[ok], np.ones(ok.sum())])
            coef = np.linalg.lstsq(
                A * np.sqrt(w)[:, None], y[ok] * np.sqrt(w), rcond=None
            )[0]
            slopes = []
            for p in range(k):
                Ap = np.column_stack([jk_x_arr[p, ok], np.ones(ok.sum())])
                cp = np.linalg.lstsq(
                    Ap * np.sqrt(w)[:, None], jk_y_arr[p, ok] * np.sqrt(w), rcond=None
                )[0]
                slopes.append(cp[0])
            slopes = np.array(slopes)
            sig = float(np.sqrt((k - 1.0) / k * np.sum((slopes - slopes.mean()) ** 2)))
            return (
                float(coef[0]),
                float(coef[1]),
                sig,
                float(coef[0] / sig) if sig > 0 else np.nan,
            )

        a1, b1, s1, sig1 = _fit_slope(x_m, g1_m, err1, jk_x, jk_g1)
        a2, b2, s2, sig2 = _fit_slope(x_m, g2_m, err2, jk_x, jk_g2)
        results[qname] = {
            "label": label,
            "log_x": bool(is_log),
            "x_mean": x_m.tolist(),
            "gamma1": g1_m.tolist(),
            "gamma1_err": err1.tolist(),
            "gamma2": g2_m.tolist(),
            "gamma2_err": err2.tolist(),
            "R1": r1_m.tolist(),
            "R2": r2_m.tolist(),
            "alpha1": a1,
            "beta1": b1,
            "alpha1_err": s1,
            "alpha1_sigma": sig1,
            "alpha2": a2,
            "beta2": b2,
            "alpha2_err": s2,
            "alpha2_sigma": sig2,
        }

    payload = {"npatch": int(k), "quantities": results}
    Path(out).write_text(json.dumps(payload, indent=2) + "\n")
    return payload


# --------------------------------------------------------------------------- #
# 9. Tangential shear around stars & exposure centers (DECADE Fig 11)
# --------------------------------------------------------------------------- #
def _load_stars_for_gammat(stars_path):
    """Load valid HSM stars across all partitions: RA, DEC, MAG, EXPOSURE, CCD_NB, X, Y."""
    cols = [
        "RA",
        "DEC",
        "MAG",
        "EXPOSURE",
        "CCD_NB",
        "X",
        "Y",
        "HSM_FLAG_STAR",
        "HSM_FLAG_PSF",
    ]
    chunks = []
    with _hats_dir(stars_path) as star_dir:
        for f in _parquet_files(star_dir):
            t = pq.read_table(f, columns=cols)
            fs = t.column("HSM_FLAG_STAR").to_numpy(zero_copy_only=False)
            fp = t.column("HSM_FLAG_PSF").to_numpy(zero_copy_only=False)
            ok = (fs == 0) & (fp == 0)
            if np.any(ok):
                chunks.append(
                    {
                        c: t.column(c).to_numpy(zero_copy_only=False)[ok]
                        for c in cols[:7]
                    }
                )
    return {c: np.concatenate([ch[c] for ch in chunks]) for c in cols[:7]}


def _deduplicate_stars(ra, dec, mag, sep_arcsec=1.5):
    """Merge multi-exposure detections of the same star within ``sep_arcsec``."""
    n = len(ra)
    if n == 0:
        return np.empty(0), np.empty(0), np.empty(0)
    ra = np.asarray(ra, dtype=np.float64)
    dec = np.asarray(dec, dtype=np.float64)
    mag = np.asarray(mag, dtype=np.float64)
    xyz = _unit_xyz(ra, dec)
    tree = cKDTree(xyz)
    r_rad = np.deg2rad(sep_arcsec / 3600.0)
    pairs = tree.query_pairs(r=r_rad, output_type="ndarray")
    if len(pairs) == 0:
        return ra, dec, mag
    data = np.ones(len(pairs), dtype=np.int8)
    graph = csr_matrix((data, (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    n_comp, labels = connected_components(graph, directed=False)
    cnt = np.bincount(labels, minlength=n_comp).astype(np.float64)
    # Use unit vectors to avoid RA=0/360 wrap issues when averaging
    vx = np.bincount(labels, weights=xyz[:, 0], minlength=n_comp) / cnt
    vy = np.bincount(labels, weights=xyz[:, 1], minlength=n_comp) / cnt
    vz = np.bincount(labels, weights=xyz[:, 2], minlength=n_comp) / cnt
    norm = np.maximum(np.sqrt(vx * vx + vy * vy + vz * vz), 1e-12)
    out_ra = np.rad2deg(np.arctan2(vy, vx)) % 360.0
    out_dec = np.rad2deg(np.arcsin(np.clip(vz / norm, -1.0, 1.0)))
    out_mag = np.bincount(labels, weights=mag, minlength=n_comp) / cnt
    return out_ra, out_dec, out_mag


def _reconstruct_exposure_centers(
    ra, dec, exposure, ccd_nb, x, y, min_stars=20, min_ccds=4
):
    """Reconstruct MegaCam exposure optical centers ``(RA_0, Dec_0)`` by affine
    tangent-plane regression of star sky coordinates against physical MegaCam
    focal-plane coordinates ``(x_fp, y_fp)``."""
    x_fp, y_fp = megacam_ccd_to_fp(ccd_nb, x, y)
    order = np.argsort(exposure)
    exp_s = exposure[order]
    ra_s, dec_s = ra[order], dec[order]
    ccd_s = ccd_nb[order]
    xfp_s, yfp_s = x_fp[order], y_fp[order]

    _, idx, counts = np.unique(exp_s, return_index=True, return_counts=True)
    cen_ra, cen_dec, resid_arcsec = [], [], []
    for start, cnt in zip(idx, counts):
        if cnt < min_stars:
            continue
        sl = slice(start, start + cnt)
        if len(np.unique(ccd_s[sl])) < min_ccds:
            continue
        r = ra_s[sl]
        d = dec_s[sl]
        # Handle RA wrap near 0/360 cleanly via unit-vector mean
        v = _unit_xyz(r, d).mean(axis=0)
        v /= np.linalg.norm(v)
        ra0 = np.rad2deg(np.arctan2(v[1], v[0])) % 360.0
        dec0 = np.rad2deg(np.arcsin(np.clip(v[2], -1.0, 1.0)))
        cosd = np.cos(np.deg2rad(dec0))
        dra = ((r - ra0 + 180.0) % 360.0 - 180.0) * cosd * 3600.0
        ddec = (d - dec0) * 3600.0
        A = np.column_stack([np.ones(cnt), xfp_s[sl], yfp_s[sl]])
        c_ra, _, _, _ = np.linalg.lstsq(A, dra, rcond=None)
        c_dec, _, _, _ = np.linalg.lstsq(A, ddec, rcond=None)
        res = np.hypot(dra - A @ c_ra, ddec - A @ c_dec)
        # Optical center is (x_fp, y_fp) = (0, 0) -> intercepts (c_ra[0], c_dec[0])
        ra_c = (ra0 + c_ra[0] / (3600.0 * max(cosd, 1e-6))) % 360.0
        dec_c = dec0 + c_dec[0] / 3600.0
        cen_ra.append(float(ra_c))
        cen_dec.append(float(dec_c))
        resid_arcsec.append(float(np.median(res)))
    return np.array(cen_ra), np.array(cen_dec), np.array(resid_arcsec)


def _footprint_randoms(footprint_path, n_random, seed=123):
    """Draw ``n_random`` uniform sky points inside occupied nside-4096 pixels."""
    fp = hp.read_map(str(footprint_path))
    nside = hp.get_nside(fp)
    occ = np.flatnonzero(fp > 0)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(occ, size=n_random, replace=True)
    theta, phi = hp.pix2ang(nside, chosen)
    # Jitter uniformly within ~pixel scale (0.86 arcmin)
    pix_rad = np.sqrt(hp.nside2pixarea(nside))
    dtheta = rng.uniform(-0.5 * pix_rad, 0.5 * pix_rad, size=n_random)
    dphi = rng.uniform(-0.5 * pix_rad, 0.5 * pix_rad, size=n_random) / np.maximum(
        np.sin(theta), 1e-3
    )
    ra = (np.rad2deg(phi + dphi)) % 360.0
    dec = np.clip(90.0 - np.rad2deg(theta + dtheta), -90.0, 90.0)
    return ra, dec


def _hartlap_pte(vals, cov, npatch):
    p = len(vals)
    if npatch <= p + 2:
        return np.nan, p, np.nan
    hartlap = (npatch - p - 2.0) / (npatch - 1.0)
    chi2_val = float(vals @ np.linalg.solve(cov, vals) * hartlap)
    return chi2_val, p, float(chi2_dist.sf(chi2_val, p))


def run_tangential_shear(
    calibrated_path,
    stars_path,
    footprint_path,
    out,
    *,
    npatch=150,
    min_sep=2.5,
    max_sep=250.0,
    nbins=20,
    workers=None,
):
    nthreads = _workers(workers)
    # 1. Load calibrated sources
    ra_s, dec_s, e1_s, e2_s, w_s = [], [], [], [], []
    with _hats_dir(calibrated_path) as cal_dir:
        for f in _parquet_files(cal_dir):
            t = pq.read_table(f, columns=["RA", "Dec", "e1", "e2", "w_des"])
            ra_s.append(t.column("RA").to_numpy(zero_copy_only=False))
            dec_s.append(t.column("Dec").to_numpy(zero_copy_only=False))
            e1_s.append(t.column("e1").to_numpy(zero_copy_only=False))
            e2_s.append(t.column("e2").to_numpy(zero_copy_only=False))
            w_s.append(t.column("w_des").to_numpy(zero_copy_only=False))
    ra_g = np.concatenate(ra_s)
    dec_g = np.concatenate(dec_s)
    e1_g = np.concatenate(e1_s)
    e2_g = np.concatenate(e2_s)
    w_g = np.concatenate(w_s)
    # Mean-subtract calibrated shear
    e1_g = e1_g - np.average(e1_g, weights=w_g)
    e2_g = e2_g - np.average(e2_g, weights=w_g)

    sources = treecorr.Catalog(
        ra=ra_g,
        dec=dec_g,
        g1=e1_g,
        g2=e2_g,
        w=w_g,
        ra_units="deg",
        dec_units="deg",
        npatch=npatch,
        flip_g1=False,
        flip_g2=False,
    )
    centers = sources.patch_centers

    # 2. Load stars -> deduplicated bright/faint stars & exposure centers
    st = _load_stars_for_gammat(stars_path)
    star_ra, star_dec, star_mag = _deduplicate_stars(st["RA"], st["DEC"], st["MAG"])
    mag_split = float(np.median(star_mag))
    bright = star_mag < mag_split
    faint = ~bright

    exp_ra, exp_dec, exp_resid = _reconstruct_exposure_centers(
        st["RA"], st["DEC"], st["EXPOSURE"], st["CCD_NB"], st["X"], st["Y"]
    )

    # 3. Footprint randoms
    n_rand_stars = min(max(5 * len(star_ra), 1_000_000), 4_000_000)
    r_ra_s, r_dec_s = _footprint_randoms(footprint_path, n_rand_stars, seed=123)
    rand_stars = treecorr.Catalog(
        ra=r_ra_s, dec=r_dec_s, ra_units="deg", dec_units="deg", patch_centers=centers
    )

    n_rand_exp = min(max(20 * len(exp_ra), 200_000), 1_000_000)
    r_ra_e, r_dec_e = _footprint_randoms(footprint_path, n_rand_exp, seed=456)
    rand_exp = treecorr.Catalog(
        ra=r_ra_e, dec=r_dec_e, ra_units="deg", dec_units="deg", patch_centers=centers
    )

    def _run_one(lra, ldec, rcat):
        lenses = treecorr.Catalog(
            ra=lra, dec=ldec, ra_units="deg", dec_units="deg", patch_centers=centers
        )
        res = position_shear.measure(
            lenses,
            sources,
            randoms=rcat,
            min_sep=min_sep,
            max_sep=max_sep,
            nbins=nbins,
            num_threads=nthreads,
        )
        n = len(res["theta"])
        cov_t = res["covariance"][:n, :n]
        cov_x = res["covariance"][n:, n:]
        c2_t, nu_t, pte_t = _hartlap_pte(res["xi_t"], cov_t, npatch)
        c2_x, nu_x, pte_x = _hartlap_pte(res["xi_x"], cov_x, npatch)
        return {
            "n_lenses": int(len(lra)),
            "theta": res["theta"].tolist(),
            "gamma_t": res["xi_t"].tolist(),
            "gamma_t_err": res["error_t"].tolist(),
            "gamma_x": res["xi_x"].tolist(),
            "gamma_x_err": res["error_x"].tolist(),
            "chi2_t": c2_t,
            "dof_t": int(nu_t),
            "pte_t": pte_t,
            "chi2_x": c2_x,
            "dof_x": int(nu_x),
            "pte_x": pte_x,
        }

    payload = {
        "npatch": int(npatch),
        "min_sep_arcmin": float(min_sep),
        "max_sep_arcmin": float(max_sep),
        "nbins": int(nbins),
        "star_mag_split": mag_split,
        "exposure_center_median_fit_resid_arcsec": float(np.median(exp_resid)),
        "exposure_center_p90_fit_resid_arcsec": float(np.percentile(exp_resid, 90)),
        "bright_stars": _run_one(star_ra[bright], star_dec[bright], rand_stars),
        "faint_stars": _run_one(star_ra[faint], star_dec[faint], rand_stars),
        "field_centers": _run_one(exp_ra, exp_dec, rand_exp),
    }
    Path(out).write_text(json.dumps(payload, indent=2) + "\n")
    return payload


# --------------------------------------------------------------------------- #
# 10. Mean shear vs survey observing conditions (DECADE Fig 13)
# --------------------------------------------------------------------------- #
def run_shear_vs_sys(sky_maps_path, out, *, npatch=150):
    d = np.load(sky_maps_path)
    nside = int(d["nside"])
    f_sky = d["f_sky"].astype(np.float64)
    sum_w = d["sum_w"].astype(np.float64)
    sum_we1 = d["sum_we1"].astype(np.float64)
    sum_we2 = d["sum_we2"].astype(np.float64)
    bands = [str(b) for b in d["maglim_bands"]]

    occ = (f_sky > 0.2) & (sum_w > 0)
    pix = np.flatnonzero(occ)
    theta, phi = hp.pix2ang(nside, pix)
    ra = np.rad2deg(phi)
    dec = 90.0 - np.rad2deg(theta)
    centers = _make_patch_centers(ra, dec, npatch=npatch, seed=42)
    pid = _assign_patches(ra, dec, centers)
    k = len(centers)

    w = sum_w[pix]
    g1 = sum_we1[pix] / w
    g2 = sum_we2[pix] / w
    g1 = g1 - np.average(g1, weights=w)
    g2 = g2 - np.average(g2, weights=w)

    # Assemble every survey-property map available in v2.0.0
    sys_maps = []
    for bi, b in enumerate(bands):
        sys_maps.append(
            (f"maglim_{b}", f"maglim ({b})", d["maglim"][bi, pix].astype(np.float64))
        )
    sys_maps.extend(
        [
            ("fwhm", "PSF FWHM", d["fwhm"][pix].astype(np.float64)),
            ("n_epoch", r"$N_{\rm epoch}$", d["n_epoch"][pix].astype(np.float64)),
            ("nexp", r"$n_{\rm exp}$ (map)", d["nexp"][pix].astype(np.float64)),
            ("nflagged", r"$n_{\rm flagged}$", d["nflagged"][pix].astype(np.float64)),
            ("extinction", r"$E(B-V)$", d["extinction"][pix].astype(np.float64)),
            ("star_density", "star density", d["star_density"][pix].astype(np.float64)),
        ]
    )

    def _wls_slope(x, y, wt):
        sw = wt.sum()
        xm = np.sum(wt * x) / sw
        ym = np.sum(wt * y) / sw
        dx = x - xm
        var_x = np.sum(wt * dx * dx)
        if var_x <= 0:
            return np.nan
        return float(np.sum(wt * dx * (y - ym)) / var_x)

    entries = []
    for key, label, vals in sys_maps:
        ok = np.isfinite(vals)
        if ok.sum() < 500:
            continue
        x = vals[ok]
        y1, y2, wt, p_ok = g1[ok], g2[ok], w[ok], pid[ok]
        # Standardize x so slope is per-sigma of the systematic (alpha/sigma_alpha is invariant)
        x_std = float(
            np.sqrt(np.average((x - np.average(x, weights=wt)) ** 2, weights=wt))
        )
        if x_std <= 0:
            continue
        a1 = _wls_slope(x, y1, wt)
        a2 = _wls_slope(x, y2, wt)
        jk1, jk2 = [], []
        for p in range(k):
            m = p_ok != p
            if m.sum() < 100:
                continue
            jk1.append(_wls_slope(x[m], y1[m], wt[m]))
            jk2.append(_wls_slope(x[m], y2[m], wt[m]))
        jk1 = np.array(jk1)
        jk2 = np.array(jk2)
        m_jk = len(jk1)
        s1 = float(np.sqrt((m_jk - 1.0) / m_jk * np.sum((jk1 - jk1.mean()) ** 2)))
        s2 = float(np.sqrt((m_jk - 1.0) / m_jk * np.sum((jk2 - jk2.mean()) ** 2)))
        entries.append(
            {
                "key": key,
                "label": label,
                "n_pixels": int(ok.sum()),
                "x_std": x_std,
                "alpha1": a1,
                "alpha1_err": s1,
                "alpha1_sigma": float(a1 / s1) if s1 > 0 else np.nan,
                "alpha2": a2,
                "alpha2_err": s2,
                "alpha2_sigma": float(a2 / s2) if s2 > 0 else np.nan,
            }
        )

    payload = {
        "nside": nside,
        "npatch": int(k),
        "unavailable_in_release": [
            "airmass",
            "dcr_e1",
            "dcr_e2",
            "dcr_dra",
            "dcr_ddec",
            "exptime",
            "skysigma",
            "skybrite",
        ],
        "observing_conditions": entries,
    }
    Path(out).write_text(json.dumps(payload, indent=2) + "\n")
    return payload


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("selection")
    s.add_argument("--comprehensive", required=True)
    s.add_argument("--snapshot", required=True)
    s.add_argument("--config", required=True)
    s.add_argument(
        "--response", default=None, help="response.json to check expected selected rows"
    )
    s.add_argument("--expected", type=int, default=None)
    s.add_argument("--workers", type=int, default=None)
    s.add_argument("--out", required=True)

    s = sub.add_parser("weight-grid")
    s.add_argument("--comprehensive", required=True)
    s.add_argument("--snapshot", required=True)
    s.add_argument("--weight-table", required=True)
    s.add_argument("--config", required=True)
    s.add_argument("--workers", type=int, default=None)
    s.add_argument("--out", required=True)

    s = sub.add_parser("sample-summary")
    s.add_argument("--comprehensive", required=True)
    s.add_argument("--tomographic-sample", required=True)
    s.add_argument("--response", required=True)
    s.add_argument("--bin-responses", required=True)
    s.add_argument("--survey", required=True)
    s.add_argument("--survey-tomo", required=True)
    s.add_argument("--workers", type=int, default=None)
    s.add_argument("--out", required=True)

    s = sub.add_parser("sky-maps")
    s.add_argument("--comprehensive", required=True)
    s.add_argument("--tomographic-sample", required=True)
    s.add_argument("--stars", required=True)
    s.add_argument("--footprint", required=True)
    s.add_argument("--footprint-tomo", required=True)
    s.add_argument("--snapshot", default=None)
    s.add_argument("--nside", type=int, default=256)
    s.add_argument("--workers", type=int, default=None)
    s.add_argument("--out", required=True)

    s = sub.add_parser("psf-focalplane")
    s.add_argument("--stars", required=True)
    s.add_argument("--nx-bins", type=int, default=24)
    s.add_argument("--ny-bins", type=int, default=54)
    s.add_argument("--workers", type=int, default=None)
    s.add_argument("--out", required=True)

    s = sub.add_parser("brighter-fatter")
    s.add_argument("--stars", required=True)
    s.add_argument("--footprint", required=True)
    s.add_argument("--npatch", type=int, default=150)
    s.add_argument("--workers", type=int, default=None)
    s.add_argument("--out", required=True)

    s = sub.add_parser("psf-color")
    s.add_argument("--stars", required=True)
    s.add_argument("--comprehensive", required=True)
    s.add_argument("--calibrated", required=True)
    s.add_argument("--footprint", required=True)
    s.add_argument("--npatch", type=int, default=150)
    s.add_argument("--workers", type=int, default=None)
    s.add_argument("--out", required=True)

    s = sub.add_parser("shear-vs-mcal")
    s.add_argument("--comprehensive", required=True)
    s.add_argument("--snapshot", required=True)
    s.add_argument("--weight-table", required=True)
    s.add_argument("--config", required=True)
    s.add_argument("--footprint", required=True)
    s.add_argument("--npatch", type=int, default=150)
    s.add_argument("--workers", type=int, default=None)
    s.add_argument("--out", required=True)

    s = sub.add_parser("tangential-shear")
    s.add_argument("--calibrated", required=True)
    s.add_argument("--stars", required=True)
    s.add_argument("--footprint", required=True)
    s.add_argument("--npatch", type=int, default=150)
    s.add_argument("--min-sep", type=float, default=2.5)
    s.add_argument("--max-sep", type=float, default=250.0)
    s.add_argument("--nbins", type=int, default=20)
    s.add_argument("--workers", type=int, default=None)
    s.add_argument("--out", required=True)

    s = sub.add_parser("shear-vs-sys")
    s.add_argument("--sky-maps", required=True)
    s.add_argument("--npatch", type=int, default=150)
    s.add_argument("--out", required=True)

    args = p.parse_args(argv)
    if args.cmd == "selection":
        expected = args.expected
        if expected is None and args.response:
            expected = int(json.loads(Path(args.response).read_text())["selected_rows"])
        run_selection(
            args.comprehensive,
            args.snapshot,
            args.config,
            args.out,
            expected=expected,
            workers=args.workers,
        )
    elif args.cmd == "weight-grid":
        run_weight_grid(
            args.comprehensive,
            args.snapshot,
            args.weight_table,
            args.config,
            args.out,
            workers=args.workers,
        )
    elif args.cmd == "sample-summary":
        run_sample_summary(
            args.comprehensive,
            args.tomographic_sample,
            args.response,
            args.bin_responses,
            args.survey,
            args.survey_tomo,
            args.out,
            workers=args.workers,
        )
    elif args.cmd == "sky-maps":
        run_sky_maps(
            args.comprehensive,
            args.tomographic_sample,
            args.stars,
            args.footprint,
            args.footprint_tomo,
            args.out,
            snapshot_path=args.snapshot,
            nside=args.nside,
            workers=args.workers,
        )
    elif args.cmd == "psf-focalplane":
        run_psf_focalplane(
            args.stars,
            args.out,
            nx_bins=args.nx_bins,
            ny_bins=args.ny_bins,
            workers=args.workers,
        )
    elif args.cmd == "brighter-fatter":
        run_brighter_fatter(
            args.stars,
            args.footprint,
            args.out,
            npatch=args.npatch,
            workers=args.workers,
        )
    elif args.cmd == "psf-color":
        run_psf_color(
            args.stars,
            args.comprehensive,
            args.calibrated,
            args.footprint,
            args.out,
            npatch=args.npatch,
            workers=args.workers,
        )
    elif args.cmd == "shear-vs-mcal":
        run_shear_vs_mcal(
            args.comprehensive,
            args.snapshot,
            args.weight_table,
            args.config,
            args.footprint,
            args.out,
            npatch=args.npatch,
            workers=args.workers,
        )
    elif args.cmd == "tangential-shear":
        run_tangential_shear(
            args.calibrated,
            args.stars,
            args.footprint,
            args.out,
            npatch=args.npatch,
            min_sep=args.min_sep,
            max_sep=args.max_sep,
            nbins=args.nbins,
            workers=args.workers,
        )
    elif args.cmd == "shear-vs-sys":
        run_shear_vs_sys(args.sky_maps, args.out, npatch=args.npatch)


if __name__ == "__main__":
    main()
