"""Null test: do galaxy shapes prefer the axes of the cameras' chips?

    python -m sp_validation.preferred_axis SOURCES.npz --out axis.json \\
        [--figure axis.png] [--no-bins]

For pairs of galaxies, each shape in its own frame of north and east,

    D = <e1 e1> - <e2 e2>    and    X = 2 <e1 e2>

vanish once averaged over the direction of the pair, for lensing and for anything
else that has no preferred direction on the sky. The chips of MegaCam and of HSC lie
along north and east: shapes stretched along their rows or columns, by an amount that
varies over the sky, make D positive. X does the same for the diagonals. Neither holds
cosmic shear, so both are read from a blinded catalogue as they are.

SOURCES is the 3x2pt's source catalogue (``ra``, ``dec``, ``e1``, ``e2``, ``w`` and
``bin``, redshift bins counted from 0, negative for none). All its galaxies are
measured together, and then each pair of redshift bins.

Pairs are counted by Fourier transforms on two grids, 5 arcsec out to 20 arcmin and
half an arcminute beyond. The sky is cut into squares; a pair belongs to the square of
its first galaxy, while the second may lie outside. Errors leave out 60 parts of the
sky in turn. A few large lensing modes can point along north and east by luck, and
parts of the sky smaller than such a mode don't see that: on simulated lensing skies
the errors are right out to an eighth of the width of a part, 1.3 times too small at a
fifth, and 1.8 times at the width itself.
"""

import argparse
import json
import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import fft

#: (pixel [arcmin], side of a square [deg], edges of the rings of separation [arcmin])
GRIDS = (
    (5 / 60, 1.5, (1, 2, 3, 5, 8, 12, 20)),
    (0.5, 3.0, (20, 35, 60, 100, 160, 250)),
)
PARTS = 60

_RING_KERNEL_CACHE: OrderedDict = OrderedDict()
_RING_KERNEL_LOCK = threading.Lock()
_RING_KERNEL_MAX = 4
_GRID_LADDER = (
    128,
    192,
    256,
    384,
    512,
    640,
    768,
    960,
    1024,
    1200,
    1440,
    1600,
    1800,
    2048,
    2400,
    2560,
    3072,
    3600,
    4096,
)


def squares(ra, dec, side):
    """Squares of ``side`` degrees that hold galaxies, as (ra of the centre, half the
    width in ra, lowest and highest dec); ``dec`` ascends."""
    out = []
    for lo in np.arange(np.floor(dec[0]), dec[-1], side):
        rows = slice(*np.searchsorted(dec, [lo, lo + side]))
        if rows.start == rows.stop:
            continue
        widest = np.cos(np.radians(min(abs(lo), abs(lo + side))))
        n = max(int(np.ceil(360 * widest / side)), 1)
        for i in np.unique((ra[rows] % 360 * n / 360).astype(int)):
            out.append(((i + 0.5) * 360 / n, 180 / n, lo, lo + side))
    return out


def tangent_plane(dra, dec, dec0):
    """East and north [arcmin] of points ``dra`` degrees from the centre."""
    a, d, d0 = np.radians(dra), np.radians(dec), np.radians(dec0)
    sin_d0, cos_d0 = np.sin(d0), np.cos(d0)
    sin_d, cos_d = np.sin(d), np.cos(d)
    sin_a, cos_a = np.sin(a), np.cos(a)
    depth = sin_d0 * sin_d + cos_d0 * cos_d * cos_a
    scale = (60.0 * np.degrees(1.0)) / np.where(depth > 0.5, depth, np.nan)
    north = cos_d0 * sin_d - sin_d0 * cos_d * cos_a
    return scale * cos_d * sin_a, scale * north


def _ring_kernels_half(nx, ny, pixel, edges_tuple, dtype_name, *, pool=None):
    """Cached half-plane Fourier ring kernels of shape ``(nx // 2 + 1, n_rings, ny // 2 + 1)``.

    Because the ring mask is even in both ``x`` and ``y``, its real 2D FFT is
    real and satisfies ``K[nx - ix, r, iy] == K[ix, r, iy]``. Storing only the
    ``ix <= nx // 2`` half-plane halves kernel memory and bandwidth, while the
    ``(half_x, n_rings, n_ky)`` layout keeps inner-loop ring contractions
    contiguous in L1 cache.
    """
    key = (nx, ny, pixel, edges_tuple, dtype_name)
    with _RING_KERNEL_LOCK:
        cached = _RING_KERNEL_CACHE.get(key)
        if cached is not None:
            _RING_KERNEL_CACHE.move_to_end(key)
            return cached

    edges = np.asarray(edges_tuple, dtype=np.float64)
    ox = np.rint(fft.fftfreq(nx, 1.0 / nx)) * pixel
    oy = np.rint(fft.fftfreq(ny, 1.0 / ny)) * pixel
    r = np.hypot(ox[:, None], oy[None, :])
    n_rings = len(edges) - 1
    n_ky = ny // 2 + 1
    half_x = nx // 2 + 1
    work_dtype = np.dtype(dtype_name)
    mult = np.full(n_ky, 2.0 / (nx * ny), dtype=np.float64)
    mult[0] = 1.0 / (nx * ny)
    if ny % 2 == 0:
        mult[-1] = 1.0 / (nx * ny)
    mult_w = mult.astype(work_dtype, copy=False)

    def _one_ring(m):
        mask = ((r >= edges[m]) & (r < edges[m + 1])).astype(work_dtype)
        return (
            fft.rfft2(mask, workers=1, overwrite_x=True)[:half_x, :].real
            * mult_w[None, :]
        )

    if pool is not None and n_rings > 1:
        ring_planes = list(pool.map(_one_ring, range(n_rings)))
    else:
        ring_planes = [_one_ring(m) for m in range(n_rings)]

    kh = np.empty((half_x, n_rings, n_ky), dtype=work_dtype)
    for m, plane in enumerate(ring_planes):
        kh[:, m, :] = plane
    result = np.ascontiguousarray(kh)

    with _RING_KERNEL_LOCK:
        _RING_KERNEL_CACHE[key] = result
        _RING_KERNEL_CACHE.move_to_end(key)
        while len(_RING_KERNEL_CACHE) > _RING_KERNEL_MAX:
            _RING_KERNEL_CACHE.popitem(last=False)
    return result


def _normalize_pairs(pairs):
    """Normalize ``pairs`` into tuples of ``(core_idx, all_idx, weight)`` triples."""
    norm = []
    for item in pairs:
        if (
            isinstance(item, (tuple, list))
            and len(item) == 2
            and isinstance(item[0], (int, np.integer))
            and isinstance(item[1], (int, np.integer))
        ):
            norm.append(((int(item[0]), int(item[1]), 1.0),))
        else:
            norm.append(tuple((int(i), int(j), float(w)) for i, j, w in item))
    return norm


def _chunk_bounds(n, n_workers):
    n_chunks = max(1, min(int(n_workers), int(n)))
    return [(i * n // n_chunks, (i + 1) * n // n_chunks) for i in range(n_chunks)]


def _rfft2_list(grids, *, pool=None):
    """Run independent 2D ``rfft2(..., workers=1)`` across ``pool`` threads.

    Dispatching one 2D transform per thread avoids ``scipy.fft`` batched-worker
    cache contention and large temporary ``mmap`` allocations (~3x faster per
    transform on multi-core nodes).
    """
    if pool is None or len(grids) <= 1:
        return [fft.rfft2(g, workers=1) for g in grids]
    return list(pool.map(lambda g: fft.rfft2(g, workers=1), grids))


def ring_cross_correlations(
    core_fields,
    all_fields,
    pairs,
    pixel,
    edges,
    *,
    dtype=np.float64,
    workers=1,
    _pool=None,
    _k_half=None,
):
    """Sum gridded 2D pair cross-correlations in concentric separation rings.

    Computes real-to-complex 2D FFTs (``scipy.fft.rfft2``) of each field once
    and projects onto cached half-plane Fourier ring kernels via Parseval's
    theorem (no inverse 2D FFT per pair).

    Parameters
    ----------
    core_fields : sequence of 2D ndarray or ndarray of shape ``(n_core, nx, ny)``
        Gridded fields restricted to core objects in a sky square.
    all_fields : sequence of 2D ndarray or ndarray of shape ``(n_all, nx, ny)``
        Gridded fields over all objects (core + buffer halo) in a sky square.
    pairs : sequence of ``(int, int)`` or sequence of sequence of ``(int, int, float)``
        Each entry is either ``(i, j)`` for the cross-correlation of
        ``core_fields[i]`` with ``all_fields[j]``, or a sequence of
        ``(i, j, coeff)`` triples whose cross-correlations are linearly combined
        before ring projection.
    pixel : float
        Grid pixel size in arcmin.
    edges : array_like
        Monotonically increasing ring separation edges in arcmin (``n_rings + 1``).
    dtype : numpy dtype, optional
        Working floating precision for FFTs (``np.float64`` default; pass
        ``np.float32`` when single precision suffices). Output is always float64.
    workers : int, optional
        Thread count when no external thread pool is provided.

    Returns
    -------
    numpy.ndarray, shape ``(len(pairs), len(edges) - 1)``, dtype float64
        Ring-summed pair cross-correlations for each requested pair/combination.
    """
    from . import _preferred_axis_kernels as _kern

    work_dtype = np.dtype(dtype)
    core_list = [np.asarray(f, dtype=work_dtype) for f in core_fields]
    all_list = [np.asarray(f, dtype=work_dtype) for f in all_fields]
    n_rings = len(edges) - 1
    if not core_list or not all_list or not pairs:
        return np.zeros((len(pairs), n_rings), dtype=np.float64)
    nx, ny = core_list[0].shape
    n_ky = ny // 2 + 1
    norm_pairs = _normalize_pairs(pairs)
    used_core = sorted({ci for terms in norm_pairs for ci, _, _ in terms})
    used_all = sorted({ai for terms in norm_pairs for _, ai, _ in terms})

    active_core = [ci for ci in used_core if np.any(core_list[ci])]
    active_all = [ai for ai in used_all if np.any(all_list[ai])]
    if not active_core or not active_all:
        return np.zeros((len(pairs), n_rings), dtype=np.float64)

    core_pos = {ci: idx for idx, ci in enumerate(active_core)}
    all_pos = {ai: idx for idx, ai in enumerate(active_all)}

    n_workers = max(1, int(workers or 1))
    own_pool = _pool is None and n_workers > 1
    pool = ThreadPoolExecutor(max_workers=n_workers) if own_pool else _pool
    try:
        grids_to_fft = [core_list[ci] for ci in active_core] + [
            all_list[ai] for ai in active_all
        ]
        ffts = _rfft2_list(grids_to_fft, pool=pool)
        n_c = len(active_core)
        n_a = len(active_all)
        complex_dtype = np.complex64 if work_dtype == np.float32 else np.complex128
        f_core_arr = np.empty((n_c, nx, n_ky), dtype=complex_dtype)
        for k in range(n_c):
            f_core_arr[k] = ffts[k]
        f_all_arr = np.empty((n_a, nx, n_ky), dtype=complex_dtype)
        for k in range(n_a):
            f_all_arr[k] = ffts[n_c + k]
        del ffts

        if _k_half is None:
            edges_tuple = tuple(float(e) for e in edges)
            k_half = _ring_kernels_half(
                nx, ny, float(pixel), edges_tuple, work_dtype.name, pool=pool
            )
        else:
            k_half = _k_half

        offsets = [0]
        term_c: list[int] = []
        term_a: list[int] = []
        term_w: list[float] = []
        for terms in norm_pairs:
            for ci, ai, w in terms:
                c_idx = core_pos.get(ci)
                a_idx = all_pos.get(ai)
                if c_idx is not None and a_idx is not None:
                    term_c.append(c_idx)
                    term_a.append(a_idx)
                    term_w.append(w)
            offsets.append(len(term_c))

        if not term_c:
            return np.zeros((len(norm_pairs), n_rings), dtype=np.float64)

        off_arr = np.asarray(offsets, dtype=np.int32)
        tc_arr = np.asarray(term_c, dtype=np.int32)
        ta_arr = np.asarray(term_a, dtype=np.int32)
        tw_arr = np.asarray(term_w, dtype=np.float64)
        half_x = nx // 2 + 1
        if pool is None:
            return _kern.contract_general_chunk(
                0,
                half_x,
                f_core_arr,
                f_all_arr,
                k_half,
                off_arr,
                tc_arr,
                ta_arr,
                tw_arr,
            )
        bounds = _chunk_bounds(half_x, getattr(pool, "_max_workers", n_workers))
        futs = [
            pool.submit(
                _kern.contract_general_chunk,
                i0,
                i1,
                f_core_arr,
                f_all_arr,
                k_half,
                off_arr,
                tc_arr,
                ta_arr,
                tw_arr,
            )
            for i0, i1 in bounds
        ]
        return sum(f.result() for f in futs)
    finally:
        if own_pool and pool is not None:
            pool.shutdown(wait=True)


def _fast_grid_len(span, pixel):
    raw = int(np.ceil(span / pixel)) + 5
    for cand in _GRID_LADDER:
        if cand >= raw:
            return cand
    return fft.next_fast_len(((raw + 255) // 256) * 256)


def _scan_square_shapes(ra, dec, sqs, pixel, r_max):
    """Determine ``(orig_idx, sq, nx, ny)`` for every non-empty square without halo I/O."""
    info = []
    for sq in sqs:
        ra0, half, lo, hi = sq
        i0, i1 = np.searchsorted(dec, [lo, hi])
        if i0 == i1:
            continue
        dec_sl = dec[i0:i1]
        dra = (ra[i0:i1] - ra0 + 180.0) % 360.0 - 180.0
        core = (dec_sl >= lo) & (dec_sl < hi) & (dra >= -half) & (dra < half)
        if not core.any():
            continue
        xc, yc = tangent_plane(dra[core], dec_sl[core], 0.5 * (lo + hi))
        nx = _fast_grid_len(float(xc.max() - xc.min()) + 2.0 * r_max, pixel)
        ny = _fast_grid_len(float(yc.max() - yc.min()) + 2.0 * r_max, pixel)
        info.append((len(info), sq, nx, ny))
    return info


def _project_square(ra, dec, sq, pixel, r_max, nx=None, ny=None):
    """Select core + halo rows of one square and project onto its tangent plane."""
    ra0, half, lo, hi = sq
    reach = r_max / 60.0 * 1.02
    i0, i1 = np.searchsorted(dec, [lo - reach, hi + reach])
    if i0 == i1:
        return None
    dec_sl = dec[i0:i1]
    dra = (ra[i0:i1] - ra0 + 180.0) % 360.0 - 180.0
    poleward = min(max(abs(lo), abs(hi)) + reach, 89.0)
    keep = np.abs(dra) < half + reach / np.cos(np.radians(poleward))
    if not keep.any():
        return None
    near = np.arange(i0, i1, dtype=np.intp)[keep]
    dra = dra[keep]
    dec_k = dec_sl[keep]
    core = (dec_k >= lo) & (dec_k < hi) & (dra >= -half) & (dra < half)
    if not core.any():
        return None

    x, y = tangent_plane(dra, dec_k, 0.5 * (lo + hi))
    xc, yc = x[core], y[core]
    x_min = float(xc.min())
    y_min = float(yc.min())
    x0 = x_min - r_max - 2.0 * pixel
    y0 = y_min - r_max - 2.0 * pixel
    if nx is None:
        nx = _fast_grid_len(float(xc.max()) - x_min + 2.0 * r_max, pixel)
    if ny is None:
        ny = _fast_grid_len(float(yc.max()) - y_min + 2.0 * r_max, pixel)
    ix = np.floor((x - x0) / pixel).astype(np.int64)
    iy = np.floor((y - y0) / pixel).astype(np.int64)
    on = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    cell = ix[on] * ny + iy[on]
    return near[on], core[on], cell, nx, ny


def sky_ring_sums(
    ra,
    dec,
    fields,
    pairs,
    grids,
    *,
    dtype=np.float64,
    workers=None,
    per_square=False,
):
    """Accumulate gridded pair-ring cross-correlations across sky squares.

    Projects ``(ra, dec)`` (degrees) onto tangent-plane grids for each
    ``(pixel, side, edges)`` in ``grids``, grids ``fields`` (shape
    ``(n_fields, n_obj)`` or sequence of 1D arrays) for core and halo objects,
    and evaluates :func:`ring_cross_correlations` grouped by grid shape so
    Fourier ring kernels are computed once per unique ``(nx, ny)``.

    Returns shape ``(len(pairs), total_rings)`` if ``per_square=False``, or a
    list (one per grid) of arrays of shape ``(n_squares, len(pairs), n_rings)``
    when ``per_square=True``.
    """
    ra = np.asarray(ra, dtype=np.float64)
    dec = np.asarray(dec, dtype=np.float64)
    order = np.argsort(dec, kind="stable")
    ra, dec = ra[order], dec[order]
    field_arrs = [np.asarray(f, dtype=np.float64)[order] for f in fields]
    norm_pairs = _normalize_pairs(pairs)
    work_dtype = np.dtype(dtype)
    n_workers = max(1, int(workers or len(os.sched_getaffinity(0))))

    per_grid = []
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for pixel, side, edges in grids:
            edges_tuple = tuple(float(e) for e in edges)
            n_rings = len(edges_tuple) - 1
            r_max = edges_tuple[-1]
            sqs = squares(ra, dec, side)
            sq_info = _scan_square_shapes(ra, dec, sqs, float(pixel), r_max)
            arr_s = np.zeros((len(sq_info), len(norm_pairs), n_rings), dtype=np.float64)
            by_shape: dict[tuple[int, int], list[tuple[int, tuple]]] = {}
            for orig_idx, sq, nx, ny in sq_info:
                by_shape.setdefault((nx, ny), []).append((orig_idx, sq))

            for (nx, ny), items in by_shape.items():
                k_half = _ring_kernels_half(
                    nx, ny, float(pixel), edges_tuple, work_dtype.name, pool=pool
                )
                ncells = nx * ny
                for orig_idx, sq in items:
                    proj = _project_square(
                        ra, dec, sq, float(pixel), r_max, nx=nx, ny=ny
                    )
                    if proj is None:
                        continue
                    near, core, cell, _, _ = proj
                    cell_core = cell[core]
                    c_grids = []
                    a_grids = []
                    for arr in field_arrs:
                        vals = arr[near]
                        a_grids.append(
                            np.bincount(cell, vals, ncells)
                            .reshape(nx, ny)
                            .astype(work_dtype, copy=False)
                        )
                        c_grids.append(
                            np.bincount(cell_core, vals[core], ncells)
                            .reshape(nx, ny)
                            .astype(work_dtype, copy=False)
                        )
                    arr_s[orig_idx] = ring_cross_correlations(
                        c_grids,
                        a_grids,
                        norm_pairs,
                        float(pixel),
                        edges_tuple,
                        dtype=work_dtype,
                        workers=n_workers,
                        _pool=pool,
                        _k_half=k_half,
                    )
            per_grid.append(arr_s)

    if per_square:
        return per_grid
    return np.concatenate([g.sum(axis=0) for g in per_grid], axis=-1)


def measure(sources, *, by_bin=True, grids=GRIDS, parts=PARTS, workers=None):
    """D and X of ``sources``, with their covariances from leaving out ``parts`` of the sky.

    The weighted mean of each shape component is taken off, over all galaxies for the
    pairs of all and over the bin for the pairs of bins. Returns ``edges`` [arcmin] and
    ``pairs``, one entry for all galaxies (``bins`` None) and one per pair of redshift
    bins: ``weight``, ``D``, ``X``, ``covariance_D`` and ``covariance_X``.
    """
    from . import _preferred_axis_kernels as _kern

    order = np.argsort(sources["dec"], kind="stable")
    ra, dec, w, e1, e2 = (
        np.asarray(sources[k], float)[order] for k in ("ra", "dec", "w", "e1", "e2")
    )
    label = (
        np.asarray(sources["bin"]).astype(int)[order]
        if by_bin
        else np.full(len(ra), -1)
    )
    bins = [int(b) for b in np.unique(label[label >= 0])]
    has_bins = len(bins) > 1
    n_bins = len(bins) if has_bins else 0
    bin_pairs = (
        [(i, j) for i in range(n_bins) for j in range(i, n_bins)] if has_bins else []
    )

    w_tot = max(float(w.sum()), 1e-300)
    mean_all_1 = float(np.dot(w, e1)) / w_tot
    mean_all_2 = float(np.dot(w, e2)) / w_tot

    if has_bins:
        bin_map = np.full(max(bins) + 1, -1, dtype=np.int32)
        for idx_b, b_val in enumerate(bins):
            bin_map[b_val] = idx_b
        b_idx = np.where(label >= 0, bin_map[np.maximum(label, 0)], -1)
        has_unbinned = bool(np.any(b_idx < 0))
        w_bin = np.maximum(np.bincount(b_idx + 1, w, minlength=n_bins + 1), 1e-300)
        mean_b_1 = np.bincount(b_idx + 1, w * e1, minlength=n_bins + 1)[1:] / w_bin[1:]
        mean_b_2 = np.bincount(b_idx + 1, w * e2, minlength=n_bins + 1)[1:] / w_bin[1:]
        dm1 = (mean_b_1 - mean_all_1).astype(np.float32)
        dm2 = (mean_b_2 - mean_all_2).astype(np.float32)
        we1_bin = w * (e1 - mean_b_1[np.maximum(b_idx, 0)])
        we2_bin = w * (e2 - mean_b_2[np.maximum(b_idx, 0)])
        we1_all = w * (e1 - mean_all_1) if has_unbinned else None
        we2_all = w * (e2 - mean_all_2) if has_unbinned else None
        pair_a = np.array([-1] + [i for i, _ in bin_pairs], dtype=np.int32)
        pair_b = np.array([-1] + [j for _, j in bin_pairs], dtype=np.int32)
    else:
        b_idx = None
        has_unbinned = False
        we1_all = w * (e1 - mean_all_1)
        we2_all = w * (e2 - mean_all_2)
        dm1 = dm2 = we1_bin = we2_bin = pair_a = pair_b = None

    n_out_pairs = 1 + len(bin_pairs)
    n_workers = max(1, int(workers or len(os.sched_getaffinity(0))))
    edges = np.unique(np.concatenate([g[2] for g in grids])).tolist()
    sums_list, left_list = [], []

    def _zero_3d(arr, pool):
        if pool is None or arr.shape[0] <= 1:
            arr.fill(0.0)
            return
        bounds = _chunk_bounds(arr.shape[0], n_workers)
        futs = [pool.submit(_kern.zero_3d_chunk, arr, i0, i1) for i0, i1 in bounds]
        for f in futs:
            f.result()

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for pixel, side, rings in grids:
            edges_tuple = tuple(float(e) for e in rings)
            n_rings = len(edges_tuple) - 1
            r_max = edges_tuple[-1]
            sqs = squares(ra, dec, side)
            sq_info = _scan_square_shapes(ra, dec, sqs, float(pixel), r_max)
            by_shape: dict[tuple[int, int], list[tuple[int, tuple]]] = {}
            for orig_idx, sq, nx, ny in sq_info:
                by_shape.setdefault((nx, ny), []).append((orig_idx, sq))

            s = np.zeros((len(sq_info), n_out_pairs, 3, n_rings), dtype=np.float64)

            for (nx, ny), items in by_shape.items():
                k_half = _ring_kernels_half(
                    nx, ny, float(pixel), edges_tuple, "float32", pool=pool
                )
                n_ky = ny // 2 + 1
                half_x = nx // 2 + 1
                x_bounds = _chunk_bounds(half_x, n_workers)

                if not has_bins:
                    g_six = np.empty((6, nx, ny), dtype=np.float32)
                    for orig_idx, sq in items:
                        proj = _project_square(
                            ra, dec, sq, float(pixel), r_max, nx=nx, ny=ny
                        )
                        if proj is None:
                            continue
                        near, core, cell, _, _ = proj
                        _zero_3d(g_six, pool)
                        _kern.scatter_single_f32(
                            cell, core, w[near], g_six[0], g_six[1], nx, ny
                        )
                        _kern.scatter_single_f32(
                            cell, core, we1_all[near], g_six[2], g_six[3], nx, ny
                        )
                        _kern.scatter_single_f32(
                            cell, core, we2_all[near], g_six[4], g_six[5], nx, ny
                        )
                        faw, fcw, fa1, fc1, fa2, fc2 = _rfft2_list(
                            [g_six[k] for k in range(6)], pool=pool
                        )
                        if n_workers <= 1:
                            s[orig_idx, 0] = _kern.contract_single_wdx_chunk(
                                0, half_x, fcw, faw, fc1, fa1, fc2, fa2, k_half
                            )
                        else:
                            futs = [
                                pool.submit(
                                    _kern.contract_single_wdx_chunk,
                                    i0,
                                    i1,
                                    fcw,
                                    faw,
                                    fc1,
                                    fa1,
                                    fc2,
                                    fa2,
                                    k_half,
                                )
                                for i0, i1 in x_bounds
                            ]
                            s[orig_idx, 0] = sum(f.result() for f in futs)
                    del g_six
                    continue

                # Tomographic path: FFT only the n_bins bin grids; group 0 ("all")
                # is reconstructed on the fly via Fourier linearity inside Numba.
                n_slots = 2 * n_bins + (2 if has_unbinned else 0)
                g_work = np.empty((n_slots, nx, ny), dtype=np.float32)
                fa_w = np.empty((n_bins, nx, n_ky), dtype=np.complex64)
                fc_w = np.empty((n_bins, nx, n_ky), dtype=np.complex64)
                # Reuse Pass-1 weight FFT buffers for Pass-2 e1 FFTs to cut peak RSS
                fa1, fc1 = fa_w, fc_w
                fa2 = np.empty((n_bins, nx, n_ky), dtype=np.complex64)
                fc2 = np.empty((n_bins, nx, n_ky), dtype=np.complex64)
                shift_c1 = np.empty((nx, n_ky), dtype=np.complex64)
                shift_a1 = np.empty((nx, n_ky), dtype=np.complex64)
                shift_c2 = np.empty((nx, n_ky), dtype=np.complex64)
                shift_a2 = np.empty((nx, n_ky), dtype=np.complex64)
                dummy_u = np.empty((1, 1), dtype=np.complex64)

                def _fft_bins(dst_a, dst_c, g_arr, extra_unbin):
                    def _do_one(slot):
                        f = fft.rfft2(g_arr[slot], workers=1)
                        if slot < n_bins:
                            dst_a[slot] = f
                            return None
                        if slot < 2 * n_bins:
                            dst_c[slot - n_bins] = f
                            return None
                        return f

                    slots = range(2 * n_bins + (2 if extra_unbin else 0))
                    if n_workers <= 1:
                        res = [_do_one(sl) for sl in slots]
                    else:
                        res = list(pool.map(_do_one, slots))
                    if extra_unbin:
                        return res[-2], res[-1]
                    return dummy_u, dummy_u

                for orig_idx, sq in items:
                    proj = _project_square(
                        ra, dec, sq, float(pixel), r_max, nx=nx, ny=ny
                    )
                    if proj is None:
                        continue
                    near, core, cell, _, _ = proj
                    bn = b_idx[near]
                    sq_unbin = has_unbinned and bool(np.any(bn < 0))

                    # Pass 1: weights + mean-shift spectra for group 0
                    _zero_3d(g_work, pool)
                    wn = w[near]
                    _kern.scatter_bins_f32(
                        cell,
                        core,
                        bn,
                        wn,
                        g_work[:n_bins],
                        g_work[n_bins : 2 * n_bins],
                        n_bins,
                        nx,
                        ny,
                    )
                    if sq_unbin:
                        _kern.scatter_unbinned_f32(
                            cell,
                            core,
                            bn,
                            wn,
                            g_work[2 * n_bins],
                            g_work[2 * n_bins + 1],
                            nx,
                            ny,
                        )
                    fa_u, fc_u = _fft_bins(fa_w, fc_w, g_work, sq_unbin)

                    if n_workers <= 1:
                        s[orig_idx, :, 0, :] = _kern.contract_weights_and_shifts_chunk(
                            0,
                            half_x,
                            fc_w,
                            fa_w,
                            sq_unbin,
                            fc_u,
                            fa_u,
                            k_half,
                            pair_a,
                            pair_b,
                            dm1,
                            dm2,
                            shift_c1,
                            shift_a1,
                            shift_c2,
                            shift_a2,
                        )
                    else:
                        futs = [
                            pool.submit(
                                _kern.contract_weights_and_shifts_chunk,
                                i0,
                                i1,
                                fc_w,
                                fa_w,
                                sq_unbin,
                                fc_u,
                                fa_u,
                                k_half,
                                pair_a,
                                pair_b,
                                dm1,
                                dm2,
                                shift_c1,
                                shift_a1,
                                shift_c2,
                                shift_a2,
                            )
                            for i0, i1 in x_bounds
                        ]
                        s[orig_idx, :, 0, :] = sum(f.result() for f in futs)

                    # Pass 2: e1
                    _zero_3d(g_work, pool)
                    _kern.scatter_bins_f32(
                        cell,
                        core,
                        bn,
                        we1_bin[near],
                        g_work[:n_bins],
                        g_work[n_bins : 2 * n_bins],
                        n_bins,
                        nx,
                        ny,
                    )
                    if sq_unbin:
                        _kern.scatter_unbinned_f32(
                            cell,
                            core,
                            bn,
                            we1_all[near],
                            g_work[2 * n_bins],
                            g_work[2 * n_bins + 1],
                            nx,
                            ny,
                        )
                    fa1_u, fc1_u = _fft_bins(fa1, fc1, g_work, sq_unbin)
                    if sq_unbin:
                        shift_a1 += fa1_u
                        shift_c1 += fc1_u

                    # Pass 3: e2
                    _zero_3d(g_work, pool)
                    _kern.scatter_bins_f32(
                        cell,
                        core,
                        bn,
                        we2_bin[near],
                        g_work[:n_bins],
                        g_work[n_bins : 2 * n_bins],
                        n_bins,
                        nx,
                        ny,
                    )
                    if sq_unbin:
                        _kern.scatter_unbinned_f32(
                            cell,
                            core,
                            bn,
                            we2_all[near],
                            g_work[2 * n_bins],
                            g_work[2 * n_bins + 1],
                            nx,
                            ny,
                        )
                    fa2_u, fc2_u = _fft_bins(fa2, fc2, g_work, sq_unbin)
                    if sq_unbin:
                        shift_a2 += fa2_u
                        shift_c2 += fc2_u

                    if n_workers <= 1:
                        rd, rx = _kern.contract_dx_bins_chunk(
                            0,
                            half_x,
                            fc1,
                            fa1,
                            fc2,
                            fa2,
                            shift_c1,
                            shift_a1,
                            shift_c2,
                            shift_a2,
                            k_half,
                            pair_a,
                            pair_b,
                        )
                        s[orig_idx, :, 1, :] = rd
                        s[orig_idx, :, 2, :] = rx
                    else:
                        futs = [
                            pool.submit(
                                _kern.contract_dx_bins_chunk,
                                i0,
                                i1,
                                fc1,
                                fa1,
                                fc2,
                                fa2,
                                shift_c1,
                                shift_a1,
                                shift_c2,
                                shift_a2,
                                k_half,
                                pair_a,
                                pair_b,
                            )
                            for i0, i1 in x_bounds
                        ]
                        parts_dx = [f.result() for f in futs]
                        s[orig_idx, :, 1, :] = sum(p[0] for p in parts_dx)
                        s[orig_idx, :, 2, :] = sum(p[1] for p in parts_dx)

                del g_work, fa_w, fc_w, fa1, fc1, fa2, fc2
                del shift_c1, shift_a1, shift_c2, shift_a2

            part = np.arange(len(s)) * parts // len(s)
            total_g = s.sum(0)
            sums_list.append(total_g)
            part_sums = np.zeros((parts, *total_g.shape), dtype=np.float64)
            np.add.at(part_sums, part, s)
            left_list.append(total_g[None] - part_sums)

    sums = np.concatenate(sums_list, axis=-1)
    left = np.concatenate(left_list, axis=-1)
    value = sums[:, 1:] / sums[:, :1]
    each = left[:, :, 1:] / left[:, :, :1]
    away = each - each.mean(0)
    cov = (parts - 1) / parts * np.einsum("pkci,pkcj->kcij", away, away)

    out = [
        {
            "bins": None,
            "weight": sums[0, 0].tolist(),
            "D": value[0, 0].tolist(),
            "X": value[0, 1].tolist(),
            "covariance_D": cov[0, 0].tolist(),
            "covariance_X": cov[0, 1].tolist(),
        }
    ]
    for k, (i, j) in enumerate(bin_pairs, start=1):
        out.append(
            {
                "bins": [bins[i], bins[j]],
                "weight": sums[k, 0].tolist(),
                "D": value[k, 0].tolist(),
                "X": value[k, 1].tolist(),
                "covariance_D": cov[k, 0].tolist(),
                "covariance_X": cov[k, 1].tolist(),
            }
        )
    return {"edges": edges, "parts": parts, "pairs": out}


def table(result):
    """The measurement as text, in 1e-6."""
    edges = result["edges"]
    rings = "".join(f"{f'{a:g}-{b:g}':>15s}" for a, b in zip(edges[:-1], edges[1:]))
    lines = [f"{'arcmin, 1e-6':14s}{rings}"]
    for p in result["pairs"]:
        name = "all" if p["bins"] is None else "{} x {}".format(*p["bins"])
        for c in "DX":
            error = np.sqrt(np.diag(p[f"covariance_{c}"]))
            row = "".join(
                f"{1e6 * v:+8.2f} +- {1e6 * e:4.2f}" for v, e in zip(p[c], error)
            )
            lines.append(f"{name:8s}{c:6s}{row}")
    return "\n".join(lines)


def figure(result, path):
    """Separation times D and X of all galaxies, and D of each pair of redshift bins
    over its error."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    edges = np.asarray(result["edges"], float)
    theta = np.sqrt(edges[1:] * edges[:-1])
    everyone, *pairs = result["pairs"]
    bins = sorted({b for p in pairs for b in p["bins"]})
    n = max(len(bins), 1)
    with plt.rc_context({"text.usetex": False}):
        fig = plt.figure(
            figsize=(7 + (2 * n if pairs else 0), 4.6), layout="constrained"
        )
        left, *right = (
            fig.subfigures(1, 2, width_ratios=(7, 2 * n)) if pairs else (fig,)
        )
        ax = left.subplots()
        for c, shift, style in (
            ("D", 1, dict(color="C0", label="⟨e₁e₁⟩ − ⟨e₂e₂⟩")),
            ("X", 1.07, dict(color="C1", mfc="w", label="2⟨e₁e₂⟩")),
        ):
            error = np.sqrt(np.diag(everyone[f"covariance_{c}"]))
            ax.errorbar(
                theta * shift,
                1e6 * theta * np.array(everyone[c]),
                1e6 * theta * error,
                fmt="o",
                ms=5,
                lw=1.4,
                **style,
            )
        ax.axhline(0, color="0.5", lw=0.8)
        ax.set(xscale="log", xlabel="separation [arcmin]", title="All galaxies")
        ax.set_ylabel("separation × correlation [$10^{-6}$ arcmin]; zero for lensing")
        ax.legend(frameon=False, loc="upper left")
        if right:
            axes = right[0].subplots(n, n, sharex=True, sharey=True, squeeze=False)
            for p in pairs:
                i, j = (bins.index(b) for b in p["bins"])
                ax = axes[i, j]
                ax.plot(
                    theta, p["D"] / np.sqrt(np.diag(p["covariance_D"])), "o", ms=3.5
                )
                ax.axhline(0, color="0.5", lw=0.8)
                ax.axhspan(-2, 2, color="0.9", zorder=0)
                ax.set(xscale="log", ylim=(-5, 5))
                ax.set_title("bins {} and {}".format(*p["bins"]), fontsize=8)
            for i in range(n):
                axes[i, i].set_ylabel("σ", fontsize=8)
                axes[i, i].tick_params(labelleft=True, labelbottom=True)
                for j in range(i):
                    axes[i, j].set_axis_off()
            right[0].suptitle(
                "⟨e₁e₁⟩ − ⟨e₂e₂⟩ of pairs of redshift bins, over its error"
            )
        fig.savefig(path, dpi=150)
        plt.close(fig)


def main(argv=None):
    from . import measure_3x2pt as m3

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sources", help="source catalogue, .npz")
    parser.add_argument("--out", required=True, help="the measurement to write, .json")
    parser.add_argument("--figure", help="a figure of it")
    parser.add_argument(
        "--no-bins", action="store_true", help="all galaxies together only"
    )
    args = parser.parse_args(argv)
    result = measure(m3.load(args.sources), by_bin=not args.no_bins)
    Path(args.out).write_text(json.dumps(result))
    print(table(result), flush=True)
    if args.figure:
        figure(result, args.figure)


if __name__ == "__main__":
    main()
