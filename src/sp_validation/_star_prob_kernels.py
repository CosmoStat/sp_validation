"""Top-level Numba kernels for :mod:`sp_validation.star_probability`.

Kept in a separate lazily-imported module so ``import sp_validation.star_probability``
does not pay ``import numba`` unless :func:`probability` is called, while top-level
``@numba.njit(cache=True)`` allows Numba's on-disk cache to eliminate repeated
LLVM compilation across worker processes.
"""

import numba
import numpy as np

N_FEATURES = 14


@numba.njit(cache=True)
def eval_packed_f32(x, baseline, roots, feat, thr, child, val):
    """Evaluate the sibling-packed float32 tree ensemble in cache-friendly blocks."""
    n = len(x)
    out = np.empty(n, dtype=np.float64)
    n_trees = len(roots)
    block = 256
    xb = np.empty((block, 2 * N_FEATURES), dtype=np.float32)
    acc = np.empty(block, dtype=np.float64)
    valid_pos = np.empty(block, dtype=np.intp)

    i = 0
    while i < n:
        b_len = 0
        while i < n and b_len < block:
            if np.isnan(x[i, 4]):
                out[i] = np.nan
            else:
                valid_pos[b_len] = i
                for k in range(N_FEATURES):
                    v = x[i, k]
                    xb[b_len, k] = v
                    xb[b_len, k + N_FEATURES] = -v
                acc[b_len] = baseline
                b_len += 1
            i += 1
        if b_len == 0:
            continue

        for t in range(n_trees):
            root = roots[t]
            for r in range(b_len):
                u = root
                c = child[u]
                while c >= 0:
                    u = c + (1 if xb[r, feat[u]] <= thr[u] else 0)
                    c = child[u]
                acc[r] += val[u]

        for r in range(b_len):
            out[valid_pos[r]] = 1.0 / (1.0 + np.exp(-acc[r]))
    return out


@numba.njit(cache=True)
def eval_generic(x, baseline, feature, threshold, left, right, nan_left, value):
    """Fallback tree walk for non-float32 feature arrays."""
    n = len(x)
    out = np.empty(n, dtype=np.float64)
    n_trees = len(feature)
    for i in range(n):
        if np.isnan(x[i, 4]):
            out[i] = np.nan
            continue
        acc = baseline
        for t in range(n_trees):
            node = 0
            while left[t, node] != node:
                v = x[i, feature[t, node]]
                go = nan_left[t, node] if np.isnan(v) else v <= threshold[t, node]
                node = left[t, node] if go else right[t, node]
            acc += value[t, node]
        out[i] = 1.0 / (1.0 + np.exp(-acc))
    return out
