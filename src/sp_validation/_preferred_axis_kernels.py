"""Top-level Numba kernels for :mod:`sp_validation.preferred_axis`.

Kept in a lazily-imported helper module so ``import sp_validation.preferred_axis``
stays lightweight while ``@numba.njit(nogil=True, cache=True)`` compiles once
and caches on disk for GIL-free multi-threaded execution via
:class:`concurrent.futures.ThreadPoolExecutor`.
"""

import numba
import numpy as np


@numba.njit(nogil=True, cache=True)
def scatter_bins_f32(cell, core, bn, v_bin, g_all, g_core, n_bins, nx, ny):
    """Scatter per-bin values into ``(n_bins, nx, ny)`` float32 all/core grids."""
    n = len(cell)
    ncells = nx * ny
    ga = g_all.reshape(n_bins, ncells)
    gc = g_core.reshape(n_bins, ncells)
    for i in range(n):
        b = bn[i]
        if b >= 0:
            c = cell[i]
            val = np.float32(v_bin[i])
            ga[b, c] += val
            if core[i]:
                gc[b, c] += val


@numba.njit(nogil=True, cache=True)
def scatter_single_f32(cell, core, vals, g_all, g_core, nx, ny):
    """Scatter one field into ``(nx, ny)`` float32 all/core grids."""
    n = len(cell)
    ncells = nx * ny
    ga = g_all.reshape(ncells)
    gc = g_core.reshape(ncells)
    for i in range(n):
        c = cell[i]
        val = np.float32(vals[i])
        ga[c] += val
        if core[i]:
            gc[c] += val


@numba.njit(nogil=True, cache=True)
def scatter_unbinned_f32(cell, core, bn, vals, g_all, g_core, nx, ny):
    """Scatter unbinned (``bn < 0``) rows into ``(nx, ny)`` float32 grids."""
    n = len(cell)
    ncells = nx * ny
    ga = g_all.reshape(ncells)
    gc = g_core.reshape(ncells)
    for i in range(n):
        if bn[i] < 0:
            c = cell[i]
            val = np.float32(vals[i])
            ga[c] += val
            if core[i]:
                gc[c] += val


@numba.njit(nogil=True, cache=True)
def zero_3d_chunk(arr, i0, i1):
    """Zero ``arr[i0:i1]`` in place without holding the GIL."""
    n1 = arr.shape[1]
    n2 = arr.shape[2]
    for i in range(i0, i1):
        for j in range(n1):
            for k in range(n2):
                arr[i, j, k] = 0.0


@numba.njit(nogil=True, cache=True)
def contract_weights_and_shifts_chunk(
    ix0,
    ix1,
    fc_b,
    fa_b,
    has_unbin,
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
):
    """Contract weight cross-correlations (all + bin pairs) and fill mean shifts.

    Computes group-0 (all galaxies) on the fly by summing ``fc_b``/``fa_b``
    (+ unbinned slice if present), eliminating group-0 FFTs and full-array
    copies. Simultaneously fills ``shift_{c,a}{1,2}`` for rows ``ix0..ix1``
    (and their conjugate mirrors ``nx - ix``) while ``fc_b``/``fa_b`` are hot
    in L1 cache.
    """
    n_bins = fc_b.shape[0]
    nx = fc_b.shape[1]
    n_ky = fc_b.shape[2]
    n_pairs = len(pair_a)  # pair 0 is (all, all); pairs 1.. are bin pairs (0-based)
    n_rings = k_half.shape[1]
    res = np.zeros((n_pairs, n_rings), dtype=np.float64)
    re_row = np.empty(n_ky, dtype=np.float64)

    for ix in range(ix0, ix1):
        ix2 = nx - ix
        has_pair = (ix > 0) and (ix2 != ix)

        # Pair 0: all x all (computed from sum of bins + optional unbinned)
        # Also populate shift_c1, shift_a1, shift_c2, shift_a2 for ix (and ix2).
        for iy in range(n_ky):
            c0r = 0.0
            c0i = 0.0
            a0r = 0.0
            a0i = 0.0
            sc1r = 0.0
            sc1i = 0.0
            sa1r = 0.0
            sa1i = 0.0
            sc2r = 0.0
            sc2i = 0.0
            sa2r = 0.0
            sa2i = 0.0
            for b in range(n_bins):
                cb = fc_b[b, ix, iy]
                ab = fa_b[b, ix, iy]
                cbr = np.float64(cb.real)
                cbi = np.float64(cb.imag)
                abr = np.float64(ab.real)
                abi = np.float64(ab.imag)
                c0r += cbr
                c0i += cbi
                a0r += abr
                a0i += abi
                d1 = np.float64(dm1[b])
                d2 = np.float64(dm2[b])
                sc1r += d1 * cbr
                sc1i += d1 * cbi
                sa1r += d1 * abr
                sa1i += d1 * abi
                sc2r += d2 * cbr
                sc2i += d2 * cbi
                sa2r += d2 * abr
                sa2i += d2 * abi
            if has_unbin:
                cu = fc_u[ix, iy]
                au = fa_u[ix, iy]
                c0r += np.float64(cu.real)
                c0i += np.float64(cu.imag)
                a0r += np.float64(au.real)
                a0i += np.float64(au.imag)
            shift_c1[ix, iy] = np.complex64(complex(sc1r, sc1i))
            shift_a1[ix, iy] = np.complex64(complex(sa1r, sa1i))
            shift_c2[ix, iy] = np.complex64(complex(sc2r, sc2i))
            shift_a2[ix, iy] = np.complex64(complex(sa2r, sa2i))
            val = c0r * a0r + c0i * a0i

            if has_pair:
                c0r = 0.0
                c0i = 0.0
                a0r = 0.0
                a0i = 0.0
                sc1r = 0.0
                sc1i = 0.0
                sa1r = 0.0
                sa1i = 0.0
                sc2r = 0.0
                sc2i = 0.0
                sa2r = 0.0
                sa2i = 0.0
                for b in range(n_bins):
                    cb = fc_b[b, ix2, iy]
                    ab = fa_b[b, ix2, iy]
                    cbr = np.float64(cb.real)
                    cbi = np.float64(cb.imag)
                    abr = np.float64(ab.real)
                    abi = np.float64(ab.imag)
                    c0r += cbr
                    c0i += cbi
                    a0r += abr
                    a0i += abi
                    d1 = np.float64(dm1[b])
                    d2 = np.float64(dm2[b])
                    sc1r += d1 * cbr
                    sc1i += d1 * cbi
                    sa1r += d1 * abr
                    sa1i += d1 * abi
                    sc2r += d2 * cbr
                    sc2i += d2 * cbi
                    sa2r += d2 * abr
                    sa2i += d2 * abi
                if has_unbin:
                    cu = fc_u[ix2, iy]
                    au = fa_u[ix2, iy]
                    c0r += np.float64(cu.real)
                    c0i += np.float64(cu.imag)
                    a0r += np.float64(au.real)
                    a0i += np.float64(au.imag)
                shift_c1[ix2, iy] = np.complex64(complex(sc1r, sc1i))
                shift_a1[ix2, iy] = np.complex64(complex(sa1r, sa1i))
                shift_c2[ix2, iy] = np.complex64(complex(sc2r, sc2i))
                shift_a2[ix2, iy] = np.complex64(complex(sa2r, sa2i))
                val += c0r * a0r + c0i * a0i
            re_row[iy] = val

        for r in range(n_rings):
            acc = 0.0
            for iy in range(n_ky):
                acc += re_row[iy] * np.float64(k_half[ix, r, iy])
            res[0, r] += acc

        # Pairs 1..n_pairs-1: bin pairs (pair_a[p], pair_b[p]) are 0-based bin indices
        for p in range(1, n_pairs):
            a = pair_a[p]
            b = pair_b[p]
            if a == b:
                if has_pair:
                    for iy in range(n_ky):
                        c1 = fc_b[a, ix, iy]
                        f1 = fa_b[a, ix, iy]
                        c2 = fc_b[a, ix2, iy]
                        f2 = fa_b[a, ix2, iy]
                        re_row[iy] = (
                            np.float64(c1.real) * f1.real
                            + np.float64(c1.imag) * f1.imag
                            + np.float64(c2.real) * f2.real
                            + np.float64(c2.imag) * f2.imag
                        )
                else:
                    for iy in range(n_ky):
                        c1 = fc_b[a, ix, iy]
                        f1 = fa_b[a, ix, iy]
                        re_row[iy] = (
                            np.float64(c1.real) * f1.real
                            + np.float64(c1.imag) * f1.imag
                        )
            else:
                if has_pair:
                    for iy in range(n_ky):
                        ca1 = fc_b[a, ix, iy]
                        fb1 = fa_b[b, ix, iy]
                        cb1 = fc_b[b, ix, iy]
                        fa1 = fa_b[a, ix, iy]
                        ca2 = fc_b[a, ix2, iy]
                        fb2 = fa_b[b, ix2, iy]
                        cb2 = fc_b[b, ix2, iy]
                        fa2 = fa_b[a, ix2, iy]
                        re_row[iy] = (
                            np.float64(ca1.real) * fb1.real
                            + np.float64(ca1.imag) * fb1.imag
                            + np.float64(cb1.real) * fa1.real
                            + np.float64(cb1.imag) * fa1.imag
                            + np.float64(ca2.real) * fb2.real
                            + np.float64(ca2.imag) * fb2.imag
                            + np.float64(cb2.real) * fa2.real
                            + np.float64(cb2.imag) * fa2.imag
                        )
                else:
                    for iy in range(n_ky):
                        ca1 = fc_b[a, ix, iy]
                        fb1 = fa_b[b, ix, iy]
                        cb1 = fc_b[b, ix, iy]
                        fa1 = fa_b[a, ix, iy]
                        re_row[iy] = (
                            np.float64(ca1.real) * fb1.real
                            + np.float64(ca1.imag) * fb1.imag
                            + np.float64(cb1.real) * fa1.real
                            + np.float64(cb1.imag) * fa1.imag
                        )
            for r in range(n_rings):
                acc = 0.0
                for iy in range(n_ky):
                    acc += re_row[iy] * np.float64(k_half[ix, r, iy])
                res[p, r] += acc
    return res


@numba.njit(nogil=True, cache=True)
def contract_dx_bins_chunk(
    ix0,
    ix1,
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
):
    """Contract ``D`` and ``X`` for all galaxies (pair 0) and every bin pair."""
    n_bins = fc1.shape[0]
    nx = fc1.shape[1]
    n_ky = fc1.shape[2]
    n_pairs = len(pair_a)
    n_rings = k_half.shape[1]
    rd = np.zeros((n_pairs, n_rings), dtype=np.float64)
    rx = np.zeros((n_pairs, n_rings), dtype=np.float64)
    d_row = np.empty(n_ky, dtype=np.float64)
    x_row = np.empty(n_ky, dtype=np.float64)

    for ix in range(ix0, ix1):
        ix2 = nx - ix
        has_pair = (ix > 0) and (ix2 != ix)

        # Pair 0: all x all (sum bins + mean-shift [+ optional unbinned folded in shift])
        for iy in range(n_ky):
            c1r = np.float64(shift_c1[ix, iy].real)
            c1i = np.float64(shift_c1[ix, iy].imag)
            a1r = np.float64(shift_a1[ix, iy].real)
            a1i = np.float64(shift_a1[ix, iy].imag)
            c2r = np.float64(shift_c2[ix, iy].real)
            c2i = np.float64(shift_c2[ix, iy].imag)
            a2r = np.float64(shift_a2[ix, iy].real)
            a2i = np.float64(shift_a2[ix, iy].imag)
            for b in range(n_bins):
                v = fc1[b, ix, iy]
                c1r += v.real
                c1i += v.imag
                v = fa1[b, ix, iy]
                a1r += v.real
                a1i += v.imag
                v = fc2[b, ix, iy]
                c2r += v.real
                c2i += v.imag
                v = fa2[b, ix, iy]
                a2r += v.real
                a2i += v.imag
            d = (c1r * a1r + c1i * a1i) - (c2r * a2r + c2i * a2i)
            x = (c1r * a2r + c1i * a2i) + (c2r * a1r + c2i * a1i)

            if has_pair:
                c1r = np.float64(shift_c1[ix2, iy].real)
                c1i = np.float64(shift_c1[ix2, iy].imag)
                a1r = np.float64(shift_a1[ix2, iy].real)
                a1i = np.float64(shift_a1[ix2, iy].imag)
                c2r = np.float64(shift_c2[ix2, iy].real)
                c2i = np.float64(shift_c2[ix2, iy].imag)
                a2r = np.float64(shift_a2[ix2, iy].real)
                a2i = np.float64(shift_a2[ix2, iy].imag)
                for b in range(n_bins):
                    v = fc1[b, ix2, iy]
                    c1r += v.real
                    c1i += v.imag
                    v = fa1[b, ix2, iy]
                    a1r += v.real
                    a1i += v.imag
                    v = fc2[b, ix2, iy]
                    c2r += v.real
                    c2i += v.imag
                    v = fa2[b, ix2, iy]
                    a2r += v.real
                    a2i += v.imag
                d += (c1r * a1r + c1i * a1i) - (c2r * a2r + c2i * a2i)
                x += (c1r * a2r + c1i * a2i) + (c2r * a1r + c2i * a1i)
            d_row[iy] = d
            x_row[iy] = x

        for r in range(n_rings):
            ad = 0.0
            ax = 0.0
            for iy in range(n_ky):
                kv = np.float64(k_half[ix, r, iy])
                ad += d_row[iy] * kv
                ax += x_row[iy] * kv
            rd[0, r] += ad
            rx[0, r] += ax

        # Pairs 1..n_pairs-1: bin pairs
        for p in range(1, n_pairs):
            a = pair_a[p]
            b = pair_b[p]
            if a == b:
                if has_pair:
                    for iy in range(n_ky):
                        c1 = fc1[a, ix, iy]
                        f1 = fa1[a, ix, iy]
                        c2 = fc2[a, ix, iy]
                        f2 = fa2[a, ix, iy]
                        d = (
                            np.float64(c1.real) * f1.real
                            + np.float64(c1.imag) * f1.imag
                            - np.float64(c2.real) * f2.real
                            - np.float64(c2.imag) * f2.imag
                        )
                        x = (
                            np.float64(c1.real) * f2.real
                            + np.float64(c1.imag) * f2.imag
                            + np.float64(c2.real) * f1.real
                            + np.float64(c2.imag) * f1.imag
                        )
                        c1 = fc1[a, ix2, iy]
                        f1 = fa1[a, ix2, iy]
                        c2 = fc2[a, ix2, iy]
                        f2 = fa2[a, ix2, iy]
                        d += (
                            np.float64(c1.real) * f1.real
                            + np.float64(c1.imag) * f1.imag
                            - np.float64(c2.real) * f2.real
                            - np.float64(c2.imag) * f2.imag
                        )
                        x += (
                            np.float64(c1.real) * f2.real
                            + np.float64(c1.imag) * f2.imag
                            + np.float64(c2.real) * f1.real
                            + np.float64(c2.imag) * f1.imag
                        )
                        d_row[iy] = d
                        x_row[iy] = x
                else:
                    for iy in range(n_ky):
                        c1 = fc1[a, ix, iy]
                        f1 = fa1[a, ix, iy]
                        c2 = fc2[a, ix, iy]
                        f2 = fa2[a, ix, iy]
                        d_row[iy] = (
                            np.float64(c1.real) * f1.real
                            + np.float64(c1.imag) * f1.imag
                            - np.float64(c2.real) * f2.real
                            - np.float64(c2.imag) * f2.imag
                        )
                        x_row[iy] = (
                            np.float64(c1.real) * f2.real
                            + np.float64(c1.imag) * f2.imag
                            + np.float64(c2.real) * f1.real
                            + np.float64(c2.imag) * f1.imag
                        )
            else:
                if has_pair:
                    for iy in range(n_ky):
                        c1a = fc1[a, ix, iy]
                        f1b = fa1[b, ix, iy]
                        c2a = fc2[a, ix, iy]
                        f2b = fa2[b, ix, iy]
                        c1b = fc1[b, ix, iy]
                        f1a = fa1[a, ix, iy]
                        c2b = fc2[b, ix, iy]
                        f2a = fa2[a, ix, iy]
                        d = (
                            np.float64(c1a.real) * f1b.real
                            + np.float64(c1a.imag) * f1b.imag
                            - np.float64(c2a.real) * f2b.real
                            - np.float64(c2a.imag) * f2b.imag
                            + np.float64(c1b.real) * f1a.real
                            + np.float64(c1b.imag) * f1a.imag
                            - np.float64(c2b.real) * f2a.real
                            - np.float64(c2b.imag) * f2a.imag
                        )
                        x = (
                            np.float64(c1a.real) * f2b.real
                            + np.float64(c1a.imag) * f2b.imag
                            + np.float64(c2a.real) * f1b.real
                            + np.float64(c2a.imag) * f1b.imag
                            + np.float64(c1b.real) * f2a.real
                            + np.float64(c1b.imag) * f2a.imag
                            + np.float64(c2b.real) * f1a.real
                            + np.float64(c2b.imag) * f1a.imag
                        )
                        c1a = fc1[a, ix2, iy]
                        f1b = fa1[b, ix2, iy]
                        c2a = fc2[a, ix2, iy]
                        f2b = fa2[b, ix2, iy]
                        c1b = fc1[b, ix2, iy]
                        f1a = fa1[a, ix2, iy]
                        c2b = fc2[b, ix2, iy]
                        f2a = fa2[a, ix2, iy]
                        d += (
                            np.float64(c1a.real) * f1b.real
                            + np.float64(c1a.imag) * f1b.imag
                            - np.float64(c2a.real) * f2b.real
                            - np.float64(c2a.imag) * f2b.imag
                            + np.float64(c1b.real) * f1a.real
                            + np.float64(c1b.imag) * f1a.imag
                            - np.float64(c2b.real) * f2a.real
                            - np.float64(c2b.imag) * f2a.imag
                        )
                        x += (
                            np.float64(c1a.real) * f2b.real
                            + np.float64(c1a.imag) * f2b.imag
                            + np.float64(c2a.real) * f1b.real
                            + np.float64(c2a.imag) * f1b.imag
                            + np.float64(c1b.real) * f2a.real
                            + np.float64(c1b.imag) * f2a.imag
                            + np.float64(c2b.real) * f1a.real
                            + np.float64(c2b.imag) * f1a.imag
                        )
                        d_row[iy] = d
                        x_row[iy] = x
                else:
                    for iy in range(n_ky):
                        c1a = fc1[a, ix, iy]
                        f1b = fa1[b, ix, iy]
                        c2a = fc2[a, ix, iy]
                        f2b = fa2[b, ix, iy]
                        c1b = fc1[b, ix, iy]
                        f1a = fa1[a, ix, iy]
                        c2b = fc2[b, ix, iy]
                        f2a = fa2[a, ix, iy]
                        d_row[iy] = (
                            np.float64(c1a.real) * f1b.real
                            + np.float64(c1a.imag) * f1b.imag
                            - np.float64(c2a.real) * f2b.real
                            - np.float64(c2a.imag) * f2b.imag
                            + np.float64(c1b.real) * f1a.real
                            + np.float64(c1b.imag) * f1a.imag
                            - np.float64(c2b.real) * f2a.real
                            - np.float64(c2b.imag) * f2a.imag
                        )
                        x_row[iy] = (
                            np.float64(c1a.real) * f2b.real
                            + np.float64(c1a.imag) * f2b.imag
                            + np.float64(c2a.real) * f1b.real
                            + np.float64(c2a.imag) * f1b.imag
                            + np.float64(c1b.real) * f2a.real
                            + np.float64(c1b.imag) * f2a.imag
                            + np.float64(c2b.real) * f1a.real
                            + np.float64(c2b.imag) * f1a.imag
                        )
            for r in range(n_rings):
                ad = 0.0
                ax = 0.0
                for iy in range(n_ky):
                    kv = np.float64(k_half[ix, r, iy])
                    ad += d_row[iy] * kv
                    ax += x_row[iy] * kv
                rd[p, r] += ad
                rx[p, r] += ax
    return rd, rx


@numba.njit(nogil=True, cache=True)
def contract_single_wdx_chunk(ix0, ix1, fcw, faw, fc1, fa1, fc2, fa2, k_half):
    """Contract ``(W, D, X)`` for the unbinned (single-group) case in one pass."""
    nx = fcw.shape[0]
    n_ky = fcw.shape[1]
    n_rings = k_half.shape[1]
    out = np.zeros((3, n_rings), dtype=np.float64)
    w_row = np.empty(n_ky, dtype=np.float64)
    d_row = np.empty(n_ky, dtype=np.float64)
    x_row = np.empty(n_ky, dtype=np.float64)

    for ix in range(ix0, ix1):
        ix2 = nx - ix
        has_pair = (ix > 0) and (ix2 != ix)
        for iy in range(n_ky):
            cw = fcw[ix, iy]
            aw = faw[ix, iy]
            c1 = fc1[ix, iy]
            a1 = fa1[ix, iy]
            c2 = fc2[ix, iy]
            a2 = fa2[ix, iy]
            wv = np.float64(cw.real) * aw.real + np.float64(cw.imag) * aw.imag
            dv = (
                np.float64(c1.real) * a1.real
                + np.float64(c1.imag) * a1.imag
                - np.float64(c2.real) * a2.real
                - np.float64(c2.imag) * a2.imag
            )
            xv = (
                np.float64(c1.real) * a2.real
                + np.float64(c1.imag) * a2.imag
                + np.float64(c2.real) * a1.real
                + np.float64(c2.imag) * a1.imag
            )
            if has_pair:
                cw = fcw[ix2, iy]
                aw = faw[ix2, iy]
                c1 = fc1[ix2, iy]
                a1 = fa1[ix2, iy]
                c2 = fc2[ix2, iy]
                a2 = fa2[ix2, iy]
                wv += np.float64(cw.real) * aw.real + np.float64(cw.imag) * aw.imag
                dv += (
                    np.float64(c1.real) * a1.real
                    + np.float64(c1.imag) * a1.imag
                    - np.float64(c2.real) * a2.real
                    - np.float64(c2.imag) * a2.imag
                )
                xv += (
                    np.float64(c1.real) * a2.real
                    + np.float64(c1.imag) * a2.imag
                    + np.float64(c2.real) * a1.real
                    + np.float64(c2.imag) * a1.imag
                )
            w_row[iy] = wv
            d_row[iy] = dv
            x_row[iy] = xv
        for r in range(n_rings):
            aw_acc = 0.0
            ad_acc = 0.0
            ax_acc = 0.0
            for iy in range(n_ky):
                kv = np.float64(k_half[ix, r, iy])
                aw_acc += w_row[iy] * kv
                ad_acc += d_row[iy] * kv
                ax_acc += x_row[iy] * kv
            out[0, r] += aw_acc
            out[1, r] += ad_acc
            out[2, r] += ax_acc
    return out


@numba.njit(nogil=True, cache=True)
def contract_general_chunk(
    ix0, ix1, f_core, f_all, k_half, pair_offsets, term_c, term_a, term_w
):
    """Contract arbitrary linear combinations of ``(core_i, all_j, coeff)`` terms.

    Works for both complex64/float32 and complex128/float64 inputs, accumulating
    in float64.
    """
    nx = f_core.shape[1]
    n_ky = f_core.shape[2]
    n_pairs = len(pair_offsets) - 1
    n_rings = k_half.shape[1]
    res = np.zeros((n_pairs, n_rings), dtype=np.float64)
    re_row = np.empty(n_ky, dtype=np.float64)

    for ix in range(ix0, ix1):
        ix2 = nx - ix
        has_pair = (ix > 0) and (ix2 != ix)
        for p in range(n_pairs):
            t0 = pair_offsets[p]
            t1 = pair_offsets[p + 1]
            if t0 == t1:
                continue
            for iy in range(n_ky):
                val = 0.0
                for t in range(t0, t1):
                    ci = term_c[t]
                    ai = term_a[t]
                    w = term_w[t]
                    c1 = f_core[ci, ix, iy]
                    a1 = f_all[ai, ix, iy]
                    val += w * (
                        np.float64(c1.real) * np.float64(a1.real)
                        + np.float64(c1.imag) * np.float64(a1.imag)
                    )
                    if has_pair:
                        c2 = f_core[ci, ix2, iy]
                        a2 = f_all[ai, ix2, iy]
                        val += w * (
                            np.float64(c2.real) * np.float64(a2.real)
                            + np.float64(c2.imag) * np.float64(a2.imag)
                        )
                re_row[iy] = val
            for r in range(n_rings):
                acc = 0.0
                for iy in range(n_ky):
                    acc += re_row[iy] * np.float64(k_half[ix, r, iy])
                res[p, r] += acc
    return res
