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
_RING_KERNEL_MAX = 24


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


def _ring_kernels(nx, ny, pixel, edges_tuple, dtype_name):
    """Cached real Fourier-space ring kernels of shape ``(nx, ny // 2 + 1, n_rings)``.

    Weighted by the ``rfft2`` half-plane multiplicity divided by ``nx * ny``, so
    ``sum_k K[k, m] * Re(conj(F_a[k]) * F_b[k])`` equals the exact spatial sum
    of ``irfft2(conj(F_a) * F_b)`` over all pixels in separation ring ``m``.
    """
    key = (nx, ny, pixel, edges_tuple, dtype_name)
    with _RING_KERNEL_LOCK:
        cached = _RING_KERNEL_CACHE.get(key)
        if cached is not None:
            _RING_KERNEL_CACHE.move_to_end(key)
            return cached

    edges = np.asarray(edges_tuple, dtype=np.float64)
    ox = fft.fftfreq(nx, 1.0 / nx) * pixel
    oy = fft.fftfreq(ny, 1.0 / ny) * pixel
    r = np.hypot(ox[:, None], oy[None, :])
    n_rings = len(edges) - 1
    n_ky = ny // 2 + 1
    mult = np.full(n_ky, 2.0 / (nx * ny), dtype=np.float64)
    mult[0] = 1.0 / (nx * ny)
    if ny % 2 == 0:
        mult[-1] = 1.0 / (nx * ny)
    kernels = np.empty((nx, n_ky, n_rings), dtype=np.float64)
    for m in range(n_rings):
        mask = ((r >= edges[m]) & (r < edges[m + 1])).astype(np.float64)
        kernels[:, :, m] = fft.rfft2(mask, workers=1).real * mult[None, :]
    result = np.ascontiguousarray(kernels.astype(dtype_name, copy=False))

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


def _contract_fourier_pairs(f_core, f_all, norm_pairs, kernels, dtype):
    """Project Fourier cross-spectra onto ring kernels in cache-sized row strips."""
    nx, n_ky, n_rings = kernels.shape
    n_out = len(norm_pairs)
    out = np.zeros((n_out, n_rings), dtype=np.float64)
    if not n_out:
        return out

    # Strip size ~64 rows keeps working buffer well inside L2/L3 cache per thread.
    strip_rows = max(1, min(64, nx))
    buf = np.empty((n_out, strip_rows * n_ky), dtype=dtype)
    for r0 in range(0, nx, strip_rows):
        r1 = min(r0 + strip_rows, nx)
        m = (r1 - r0) * n_ky
        bview = buf[:, :m]
        for p, terms in enumerate(norm_pairs):
            row = bview[p]
            first = True
            for ci, ai, w in terms:
                fc = f_core[ci]
                fa = f_all[ai]
                if fc is None or fa is None:
                    continue
                fc_s = fc[r0:r1].ravel()
                fa_s = fa[r0:r1].ravel()
                prod = fc_s.real * fa_s.real + fc_s.imag * fa_s.imag
                if w == 1.0:
                    if first:
                        row[...] = prod
                        first = False
                    else:
                        row += prod
                elif w == -1.0:
                    if first:
                        np.negative(prod, out=row)
                        first = False
                    else:
                        row -= prod
                else:
                    if first:
                        np.multiply(prod, w, out=row)
                        first = False
                    else:
                        row += w * prod
            if first:
                row.fill(0)
        k_strip = kernels[r0:r1].reshape(m, n_rings)
        out += bview @ k_strip
    return out


def ring_cross_correlations(
    core_fields,
    all_fields,
    pairs,
    pixel,
    edges,
    *,
    dtype=np.float64,
):
    """Sum gridded 2D pair cross-correlations in concentric separation rings.

    Computes real-to-complex 2D FFTs (``scipy.fft.rfft2``) of each field once
    and projects onto cached Fourier-space ring kernels via Parseval's theorem
    (no inverse 2D FFT per pair).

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

    Returns
    -------
    numpy.ndarray, shape ``(len(pairs), len(edges) - 1)``, dtype float64
        Ring-summed pair cross-correlations for each requested pair/combination.
    """
    work_dtype = np.dtype(dtype)
    core_list = [np.asarray(f, dtype=work_dtype) for f in core_fields]
    all_list = [np.asarray(f, dtype=work_dtype) for f in all_fields]
    if not core_list or not all_list:
        return np.zeros((len(pairs), len(edges) - 1), dtype=np.float64)
    nx, ny = core_list[0].shape
    norm_pairs = _normalize_pairs(pairs)
    used_core = {ci for terms in norm_pairs for ci, _, _ in terms}
    used_all = {ai for terms in norm_pairs for _, ai, _ in terms}

    f_core = [None] * len(core_list)
    for ci in used_core:
        if np.any(core_list[ci]):
            f_core[ci] = fft.rfft2(core_list[ci], workers=1)
    f_all = [None] * len(all_list)
    for ai in used_all:
        if np.any(all_list[ai]):
            f_all[ai] = fft.rfft2(all_list[ai], workers=1)

    edges_tuple = tuple(float(e) for e in edges)
    kernels = _ring_kernels(nx, ny, float(pixel), edges_tuple, work_dtype.name)
    return _contract_fourier_pairs(f_core, f_all, norm_pairs, kernels, work_dtype)


def _fast_grid_len(span, pixel):
    raw = int(np.ceil(span / pixel)) + 5
    if raw > 128:
        raw = ((raw + 63) // 64) * 64
    return fft.next_fast_len(raw)


def _project_square(ra, dec, sq, pixel, r_max):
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
    nx = _fast_grid_len(float(xc.max()) - x_min + 2.0 * r_max, pixel)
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
    and evaluates :func:`ring_cross_correlations` across parallel threads.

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
    n_workers = workers or len(os.sched_getaffinity(0))

    per_grid = []
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for pixel, side, edges in grids:
            edges_tuple = tuple(float(e) for e in edges)
            r_max = edges_tuple[-1]
            sqs = squares(ra, dec, side)

            def _run_sq(sq, px=float(pixel), ed=edges_tuple, rm=r_max):
                proj = _project_square(ra, dec, sq, px, rm)
                if proj is None:
                    return None
                near, core, cell, nx, ny = proj
                ncells = nx * ny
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
                return ring_cross_correlations(
                    c_grids, a_grids, norm_pairs, px, ed, dtype=work_dtype
                )

            if n_workers <= 1 or len(sqs) <= 1:
                s = [v for v in (_run_sq(sq) for sq in sqs) if v is not None]
            else:
                s = [v for v in pool.map(_run_sq, sqs) if v is not None]
            n_rings = len(edges_tuple) - 1
            arr_s = (
                np.asarray(s, dtype=np.float64)
                if s
                else np.zeros((0, len(norm_pairs), n_rings), dtype=np.float64)
            )
            per_grid.append(arr_s)

    if per_square:
        return per_grid
    return np.concatenate([g.sum(axis=0) for g in per_grid], axis=-1)


def _pair_spec_dx(bin_pairs, n_groups):
    """Build normalized pair specs for W, D, X of ``all`` (group 0) and bin pairs.

    Each group ``g`` occupies 3 field slots: ``3*g`` = w, ``3*g + 1`` = w*e1,
    ``3*g + 2`` = w*e2. Group 0 is ``all`` (always included); groups ``1..B``
    are tomographic bins when ``n_groups > 1``.
    """
    specs = []
    # For each output pair (a_idx, b_idx) we emit 3 specs: W, D, X
    all_pairs = [(0, 0)] + [(i + 1, j + 1) for i, j in bin_pairs]
    for i, j in all_pairs:
        ordered = [(i, j)] if i == j else [(i, j), (j, i)]
        w_terms = tuple((3 * a, 3 * b, 1.0) for a, b in ordered)
        d_terms = tuple(
            term
            for a, b in ordered
            for term in ((3 * a + 1, 3 * b + 1, 1.0), (3 * a + 2, 3 * b + 2, -1.0))
        )
        x_terms = tuple(
            term
            for a, b in ordered
            for term in ((3 * a + 1, 3 * b + 2, 1.0), (3 * a + 2, 3 * b + 1, 1.0))
        )
        specs.extend((w_terms, d_terms, x_terms))
    return specs


def measure(sources, *, by_bin=True, grids=GRIDS, parts=PARTS, workers=None):
    """D and X of ``sources``, with their covariances from leaving out ``parts`` of the sky.

    The weighted mean of each shape component is taken off, over all galaxies for the
    pairs of all and over the bin for the pairs of bins. Returns ``edges`` [arcmin] and
    ``pairs``, one entry for all galaxies (``bins`` None) and one per pair of redshift
    bins: ``weight``, ``D``, ``X``, ``covariance_D`` and ``covariance_X``.
    """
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

    # Weighted mean subtraction: global for "all", per-bin for tomographic pairs.
    w_tot = max(float(w.sum()), 1e-300)
    mean_all_1 = float(np.dot(w, e1)) / w_tot
    mean_all_2 = float(np.dot(w, e2)) / w_tot

    if has_bins:
        bin_map = np.full(max(bins) + 1, -1, dtype=np.int32)
        for idx_b, b_val in enumerate(bins):
            bin_map[b_val] = idx_b
        b_idx = np.where(label >= 0, bin_map[np.maximum(label, 0)], -1)
        w_bin = np.maximum(np.bincount(b_idx + 1, w, minlength=n_bins + 1), 1e-300)
        mean_b_1 = np.bincount(b_idx + 1, w * e1, minlength=n_bins + 1)[1:] / w_bin[1:]
        mean_b_2 = np.bincount(b_idx + 1, w * e2, minlength=n_bins + 1)[1:] / w_bin[1:]
        # Per-object centered shapes: bin-centered for binned rows, all-centered for unbinned
        d1 = mean_b_1 - mean_all_1
        d2 = mean_b_2 - mean_all_2
        c1 = np.where(b_idx >= 0, e1 - mean_b_1[np.maximum(b_idx, 0)], e1 - mean_all_1)
        c2 = np.where(b_idx >= 0, e2 - mean_b_2[np.maximum(b_idx, 0)], e2 - mean_all_2)
    else:
        b_idx = np.full(len(ra), -1, dtype=np.int32)
        d1 = d2 = np.empty(0, dtype=np.float64)
        c1 = e1 - mean_all_1
        c2 = e2 - mean_all_2

    we1 = w * c1
    we2 = w * c2
    work_dtype = np.dtype(np.float32)
    norm_pairs = _pair_spec_dx(bin_pairs, 1 + n_bins)
    n_out_pairs = 1 + len(bin_pairs)
    n_workers = workers or len(os.sched_getaffinity(0))

    edges = np.unique(np.concatenate([g[2] for g in grids])).tolist()
    sums_list, left_list = [], []

    def _grid_rfft(cell, vals, ncells, nx, ny):
        if not len(cell):
            return None
        g = np.bincount(cell, vals, ncells).reshape(nx, ny).astype(work_dtype)
        return fft.rfft2(g, workers=1)

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for pixel, side, rings in grids:
            edges_tuple = tuple(float(e) for e in rings)
            r_max = edges_tuple[-1]
            sqs = squares(ra, dec, side)

            def _run_square(sq, px=float(pixel), ed=edges_tuple, rm=r_max):
                proj = _project_square(ra, dec, sq, px, rm)
                if proj is None:
                    return None
                near, core, cell, nx, ny = proj
                ncells = nx * ny
                wn = w[near]
                e1n = we1[near]
                e2n = we2[near]

                n_slots = 3 * (1 + n_bins)
                f_core = [None] * n_slots
                f_all = [None] * n_slots

                if not has_bins:
                    cell_c = cell[core]
                    f_all[0] = _grid_rfft(cell, wn, ncells, nx, ny)
                    f_all[1] = _grid_rfft(cell, e1n, ncells, nx, ny)
                    f_all[2] = _grid_rfft(cell, e2n, ncells, nx, ny)
                    f_core[0] = _grid_rfft(cell_c, wn[core], ncells, nx, ny)
                    f_core[1] = _grid_rfft(cell_c, e1n[core], ncells, nx, ny)
                    f_core[2] = _grid_rfft(cell_c, e2n[core], ncells, nx, ny)
                else:
                    bn = b_idx[near]
                    for side_core, f_arr in ((False, f_all), (True, f_core)):
                        sum_w = sum_e1 = sum_e2 = None
                        for b in range(n_bins):
                            m = (bn == b) & core if side_core else (bn == b)
                            if not m.any():
                                continue
                            cm = cell[m]
                            fw = _grid_rfft(cm, wn[m], ncells, nx, ny)
                            fe1 = _grid_rfft(cm, e1n[m], ncells, nx, ny)
                            fe2 = _grid_rfft(cm, e2n[m], ncells, nx, ny)
                            slot = 3 * (b + 1)
                            f_arr[slot] = fw
                            f_arr[slot + 1] = fe1
                            f_arr[slot + 2] = fe2
                            # Exact linear combination for "all" without extra FFTs
                            shift1 = fe1 + np.float32(d1[b]) * fw
                            shift2 = fe2 + np.float32(d2[b]) * fw
                            if sum_w is None:
                                sum_w = fw.copy()
                                sum_e1 = shift1
                                sum_e2 = shift2
                            else:
                                sum_w += fw
                                sum_e1 += shift1
                                sum_e2 += shift2
                        mu = (bn < 0) & core if side_core else (bn < 0)
                        if mu.any():
                            cm = cell[mu]
                            fw = _grid_rfft(cm, wn[mu], ncells, nx, ny)
                            fe1 = _grid_rfft(cm, e1n[mu], ncells, nx, ny)
                            fe2 = _grid_rfft(cm, e2n[mu], ncells, nx, ny)
                            if sum_w is None:
                                sum_w, sum_e1, sum_e2 = fw, fe1, fe2
                            else:
                                sum_w += fw
                                sum_e1 += fe1
                                sum_e2 += fe2
                        f_arr[0] = sum_w
                        f_arr[1] = sum_e1
                        f_arr[2] = sum_e2

                kernels = _ring_kernels(nx, ny, px, ed, work_dtype.name)
                flat = _contract_fourier_pairs(
                    f_core, f_all, norm_pairs, kernels, work_dtype
                )
                return flat.reshape(n_out_pairs, 3, len(ed) - 1)

            if n_workers <= 1 or len(sqs) <= 1:
                s = np.array(
                    [v for v in (_run_square(sq) for sq in sqs) if v is not None]
                )
            else:
                s = np.array([v for v in pool.map(_run_square, sqs) if v is not None])
            part = np.arange(len(s)) * parts // len(s)
            total_g = s.sum(0)
            sums_list.append(total_g)
            # Vectorized delete-one-part sums: total - sum(part == p)
            part_sums = np.zeros((parts, *total_g.shape), dtype=np.float64)
            np.add.at(part_sums, part, s)
            left_list.append(total_g[None] - part_sums)

    sums = np.concatenate(sums_list, axis=-1)
    left = np.concatenate(left_list, axis=-1)
    value = sums[:, 1:] / sums[:, :1]
    each = left[:, :, 1:] / left[:, :, :1]
    away = each - each.mean(0)
    cov = (parts - 1) / parts * np.einsum("pkci,pkcj->kcij", away, away)

    out = []
    out.append(
        {
            "bins": None,
            "weight": sums[0, 0].tolist(),
            "D": value[0, 0].tolist(),
            "X": value[0, 1].tolist(),
            "covariance_D": cov[0, 0].tolist(),
            "covariance_X": cov[0, 1].tolist(),
        }
    )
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
    fig = plt.figure(figsize=(7 + (2 * n if pairs else 0), 4.6), layout="constrained")
    left, *right = fig.subfigures(1, 2, width_ratios=(7, 2 * n)) if pairs else (fig,)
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
            ax.plot(theta, p["D"] / np.sqrt(np.diag(p["covariance_D"])), "o", ms=3.5)
            ax.axhline(0, color="0.5", lw=0.8)
            ax.axhspan(-2, 2, color="0.9", zorder=0)
            ax.set(xscale="log", ylim=(-5, 5))
            ax.set_title("bins {} and {}".format(*p["bins"]), fontsize=8)
        for i in range(n):
            axes[i, i].set_ylabel("σ", fontsize=8)
            axes[i, i].tick_params(labelleft=True, labelbottom=True)
            for j in range(i):
                axes[i, j].set_axis_off()
        right[0].suptitle("⟨e₁e₁⟩ − ⟨e₂e₂⟩ of pairs of redshift bins, over its error")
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
