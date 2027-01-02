"""Probability that a detection is a star, from its size, magnitude and colors.

Boosted trees trained on Euclid's stars and galaxies read the size over the PSF
area of the joint fit, the error of that size, S/N, and aperture magnitudes and
colors. Every metacalibrated image has its own probability, from what was measured
on that image, so that a cut on it is part of the selection response. The function
is the same for every row of the survey.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL = Path(__file__).resolve().parents[2] / "config/calibration/star_trees.npz"
#: Aperture bands: ``z`` is Subaru's, ``z2`` Pan-STARRS's, read where ``z`` is missing.
BANDS = ("u", "g", "r", "i", "z", "z2")
#: The trees know no labels beyond this *r* magnitude.
MAG_MAX = 24.5
MICROJANSKY = 23.9
N_FEATURES = 14

_LOG10_COLOR_FAC = -2.5 / np.log(10.0)
_KERNEL_CACHE = {}


@lru_cache(maxsize=2)
def read_model(path=MODEL):
    """The trees, one row a tree, padded: ``value`` of the leaves is in log odds."""
    with np.load(path) as f:
        return {name: f[name] for name in f.files}


@lru_cache(maxsize=2)
def _packed_model(path=MODEL):
    """Pack the tree ensemble into compact contiguous sibling-adjacent 1D arrays.

    Every internal node's two children sit at ``(c, c + 1)`` so each tree step
    is a single branchless ``u = child[u] + (row[feat[u]] <= thr[u])``. Nodes
    with ``nan_left=True`` test ``(-v) <= -nextafter(thr, +inf)`` on negated
    feature slot ``feat + N_FEATURES``, which is bit-for-bit identical to
    ``v > thr`` for every IEEE-754 float32 value (including NaN and inf). Leaf
    nodes self-loop with ``thr = NaN`` (so ``v <= NaN`` is always False).
    """
    m = read_model(path)
    feat_m = m["feature"]
    thr_m = m["threshold"]
    left_m = m["left"]
    right_m = m["right"]
    nan_left_m = m["nan_left"]
    val_m = m["value"]
    n_trees = len(feat_m)

    roots = np.empty(n_trees, dtype=np.int32)
    depths = np.empty(n_trees, dtype=np.int32)
    feat_list: list[int] = []
    thr_list: list[np.float32] = []
    child_list: list[int] = []
    val_list: list[np.float32] = []
    nan_f32 = np.float32(np.nan)
    zero_f32 = np.float32(0.0)
    pos_inf = np.float32(np.inf)

    for t in range(n_trees):
        root_idx = len(feat_list)
        roots[t] = root_idx
        feat_list.append(0)
        thr_list.append(nan_f32)
        child_list.append(root_idx)
        val_list.append(zero_f32)

        stack = [(0, root_idx, 0)]
        max_d = 0
        while stack:
            u, idx, d = stack.pop()
            if d > max_d:
                max_d = d
            l_u = int(left_m[t, u])
            if l_u == u:
                feat_list[idx] = 0
                thr_list[idx] = nan_f32
                child_list[idx] = idx
                val_list[idx] = np.float32(val_m[t, u])
            else:
                r_u = int(right_m[t, u])
                c = len(feat_list)
                feat_list.extend((0, 0))
                thr_list.extend((nan_f32, nan_f32))
                child_list.extend((c, c + 1))
                val_list.extend((zero_f32, zero_f32))

                f_u = int(feat_m[t, u])
                t_u = np.float32(thr_m[t, u])
                child_list[idx] = c
                if bool(nan_left_m[t, u]):
                    feat_list[idx] = f_u + N_FEATURES
                    thr_list[idx] = -np.nextafter(t_u, pos_inf)
                    stack.append((l_u, c, d + 1))
                    stack.append((r_u, c + 1, d + 1))
                else:
                    feat_list[idx] = f_u
                    thr_list[idx] = t_u
                    stack.append((r_u, c, d + 1))
                    stack.append((l_u, c + 1, d + 1))
        depths[t] = max_d

    return (
        float(m["baseline"]),
        roots,
        depths,
        np.asarray(feat_list, dtype=np.int8),
        np.asarray(thr_list, dtype=np.float32),
        np.asarray(child_list, dtype=np.int32),
        np.asarray(val_list, dtype=np.float32),
    )


def photometry_columns(suffix):
    """The columns of one metacal image that the shear selection does not read."""
    return [
        *(f"EXTINCTION_{q}" for q in BANDS),
        *(f"{k}_{q}_{suffix}" for k in ("FLUX_AP", "FLUXERR_AP") for q in BANDS),
        f"NGMIX_T_ERR_{suffix}",
    ]


def features(size, size_err, snr, flux, flux_err, extinction):
    """What the trees read, ``[n, 14]``; a row beyond :data:`MAG_MAX` is all NaN.

    ``size`` and ``size_err`` are over the PSF area; ``flux``, ``flux_err``
    [microjansky] and ``extinction`` [mag] have one row for each of :data:`BANDS`.
    A flux of 0 or NaN is a missing band.
    """
    size_arr = np.asarray(size)
    n = len(size_arr)
    x = np.full((n, N_FEATURES), np.nan, dtype=np.float32)
    if not n:
        return x
    with np.errstate(all="ignore"):
        bright = MICROJANSKY - 2.5 * np.log10(flux[2]) < MAG_MAX
        idx = np.flatnonzero(bright)
        if not len(idx):
            return x
        fl = flux[:, idx]
        fe = flux_err[:, idx]
        ex = extinction[:, idx]
        missing = (fl == 0) | ~np.isfinite(fl) | ~(fe > 0) | np.isinf(fe)
        dust = 10.0 ** (0.4 * ex)
        f = np.where(missing, np.nan, fl * dust)
        sn = np.where(missing, np.nan, fl / fe)
        r = f[2]
        denom = 0.1 * np.abs(r)
        subaru = np.isfinite(f[4])
        s_b = size_arr[idx]
        se_b = np.asarray(size_err)[idx]
        x[idx, 0] = s_b
        x[idx, 1] = se_b
        x[idx, 2] = s_b / se_b
        x[idx, 3] = np.asarray(snr)[idx]
        x[idx, 4] = MICROJANSKY - 2.5 * np.log10(np.maximum(r, 1e-3))
        x[idx, 5] = _LOG10_COLOR_FAC * np.arcsinh(f[0] / denom)
        x[idx, 6] = _LOG10_COLOR_FAC * np.arcsinh(f[1] / denom)
        x[idx, 7] = _LOG10_COLOR_FAC * np.arcsinh(f[3] / denom)
        x[idx, 8] = _LOG10_COLOR_FAC * np.arcsinh(np.where(subaru, f[4], f[5]) / denom)
        x[idx, 9] = sn[0]
        x[idx, 10] = sn[1]
        x[idx, 11] = sn[2]
        x[idx, 12] = sn[3]
        x[idx, 13] = np.where(subaru, sn[4], sn[5])
    return x


def _get_kernels():
    """Compile numba tree-evaluation kernels lazily on first use."""
    if _KERNEL_CACHE:
        return _KERNEL_CACHE["packed_f32"], _KERNEL_CACHE["generic"]

    import numba

    @numba.njit(cache=True)
    def _eval_packed_f32(x, baseline, roots, depths, feat, thr, child, val):
        n = len(x)
        out = np.empty(n, dtype=np.float64)
        n_trees = len(roots)
        block = 256
        xb = np.empty((block, 2 * N_FEATURES), dtype=np.float32)
        nodes = np.empty(block, dtype=np.int32)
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
                depth = depths[t]
                for r in range(b_len):
                    nodes[r] = root
                for _ in range(depth):
                    for r in range(b_len):
                        u = nodes[r]
                        nodes[r] = child[u] + (1 if xb[r, feat[u]] <= thr[u] else 0)
                for r in range(b_len):
                    acc[r] += val[nodes[r]]

            for r in range(b_len):
                out[valid_pos[r]] = 1.0 / (1.0 + np.exp(-acc[r]))
        return out

    @numba.njit(cache=True)
    def _eval_generic(x, baseline, feature, threshold, left, right, nan_left, value):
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

    _KERNEL_CACHE["packed_f32"] = _eval_packed_f32
    _KERNEL_CACHE["generic"] = _eval_generic
    return _eval_packed_f32, _eval_generic


def probability(x):
    """Probability of a star for each row of :func:`features`, NaN beyond
    :data:`MAG_MAX`."""
    arr = np.asarray(x)
    if not len(arr):
        return np.empty(0, dtype=np.float64)
    eval_f32, eval_generic = _get_kernels()
    if arr.dtype == np.float32:
        return eval_f32(np.ascontiguousarray(arr), *_packed_model())
    m = read_model()
    names = ("feature", "threshold", "left", "right", "nan_left", "value")
    return eval_generic(arr, float(m["baseline"]), *(m[k] for k in names))
