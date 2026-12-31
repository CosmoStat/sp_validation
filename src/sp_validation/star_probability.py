"""Probability that a detection is a star, on each metacalibrated image.

Size against the PSF of the joint fit with its error, magnitude and aperture
colors go through boosted trees trained on Euclid's stars and galaxies. Their
output is a likelihood ratio at the training fields' mix of stars and galaxies;
the mix of the tile at hand, in cells of magnitude and g - i, comes from its own
detections. A field crowded with stars is so cut more strictly by itself.

Only quantities measured on an image enter that image's probability. The local
mix is one number per tile and cell, from the unsheared image.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np

from . import response

MODEL = Path(response.ROOT) / "config/calibration/star_trees.npz"
MAG_EDGES = np.array([18, 21, 22, 23, 23.5, 24, 24.5])
COLOR_EDGES = np.array([0.6, 0.9, 1.2, 1.6, 2.2])
BANDS = ("u", "g", "r", "i", "z", "z2")
N_CELLS = (len(MAG_EDGES) - 1) * (len(COLOR_EDGES) + 1)
SNR_MIN, MAG_MAX, SIZE_RANGE = 7, 24.5, (-2, 9)


@lru_cache(maxsize=2)
def read_model(path=MODEL):
    """The trees (one row a tree, padded) and the training mix ``share`` per cell."""
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def columns(branches=response.BRANCHES):
    """Catalogue columns read here, beside those of :func:`response.joint_psf`."""
    names = [f"EXTINCTION_{q}" for q in BANDS]
    for b in branches:
        s = response.SUFFIX[b]
        names += [f"{k}_{q}_{s}" for k in ("FLUX_AP", "FLUXERR_AP") for q in BANDS]
        names += [f"NGMIX_{k}_{s}" for k in ("T", "T_ERR", "SNR", "FLAGS")]
    return names


def _measured(rows, branch):
    """features [n, 14], cell [n] and whether the trees were trained for the row"""
    s = response.SUFFIX[branch]
    get = lambda name: np.asarray(rows[name], dtype=float)
    snr, area = get(f"NGMIX_SNR_{s}"), response.psf_area(rows, branch)
    absent = np.full(len(snr), np.nan)
    band = lambda k, q: get(f"{k}_{q}_{s}") if f"{k}_{q}_{s}" in rows else absent
    with np.errstate(all="ignore"):
        size, err = get(f"NGMIX_T_{s}") / area, get(f"NGMIX_T_ERR_{s}") / area
        raw, noise = (np.array([band(k, q) for q in BANDS]) for k in ("FLUX_AP", "FLUXERR_AP"))
        dust = 10 ** (0.4 * np.array([get(f"EXTINCTION_{q}") for q in BANDS]))
        bad = (raw == 0) | ~np.isfinite(raw) | ~np.isfinite(noise) | (noise <= 0)
        f, e = np.where(bad, np.nan, raw * dust), np.where(bad, np.nan, noise * dust)
        color = -2.5 / np.log(10) * np.arcsinh(f / (0.1 * np.abs(f[2])))
        sn, z = f / e, np.isfinite(f[4])  # Subaru z, else Pan-STARRS z
        x = np.stack([
            size, err, size / err, snr, 23.9 - 2.5 * np.log10(np.maximum(f[2], 1e-3)),
            color[0], color[1], color[3], np.where(z, color[4], color[5]),
            sn[0], sn[1], sn[2], sn[3], np.where(z, sn[4], sn[5]),
        ], 1).astype(np.float32)
        mag = 23.9 - 2.5 * np.log10(raw[2])
        gi = -2.5 * np.log10(f[1] / f[3])
    c = np.where(np.isfinite(gi), np.digitize(gi, COLOR_EDGES), 3)
    cell = np.clip(np.digitize(mag, MAG_EDGES) - 1, 0, len(MAG_EDGES) - 2) * (len(COLOR_EDGES) + 1) + c
    known = (get(f"NGMIX_FLAGS_{s}") == 0) & (snr > SNR_MIN) & (mag < MAG_MAX) & (size > SIZE_RANGE[0]) & (size < SIZE_RANGE[1])
    return x, cell, known


def _log_odds(x, model):
    out = np.full(len(x), float(model["baseline"]))
    row = np.arange(len(x))
    for feature, threshold, left, right, nan_left, value in zip(
        *(model[k] for k in ("feature", "threshold", "left", "right", "nan_left", "value"))
    ):
        node = np.zeros(len(x), dtype=np.int32)
        while True:  # a leaf is its own child
            v = x[row, feature[node]]
            go = np.where(np.isnan(v), nan_left[node], v <= threshold[node])
            new = np.where(go, left[node], right[node])
            if np.array_equal(new, node):
                break
            node = new
        out += value[node]
    return out


def local_share(log_odds, cell, share, min_count=40):
    """Share of stars per cell among these detections: expectation maximization
    with the trees' likelihood ratio held fixed."""
    out = share.copy()
    for j in np.unique(cell):
        ratio = np.exp(log_odds[cell == j]) * (1 - share[j]) / share[j]
        q = share[j]
        if len(ratio) < min_count:
            continue
        for _ in range(200):
            new = np.mean(q * ratio / (q * ratio + 1 - q))
            done, q = abs(new - q) < 1e-6, new
            if done:
                break
        out[j] = q
    return np.clip(out, 1e-4, 0.999)


def probability(rows, keep, branches=response.BRANCHES, model=None):
    """``{branch: probability of a star}`` for the rows of ONE tile.

    ``keep`` marks the rows the local mix is taken from (the survey's masks). A row
    outside the trees' range on an image has NaN there.
    """
    model = read_model() if model is None else model
    out, shift = {}, None
    for branch in ("ns", *(b for b in branches if b != "ns")):
        x, cell, known = _measured(rows, branch)
        i = np.flatnonzero(known)
        odds = np.clip(_log_odds(x[i], model), -13.8, 13.8)
        if shift is None:
            k = keep[i]
            share, q = model["share"], local_share(odds[k], cell[i][k], model["share"])
            shift = np.log(q / (1 - q)) - np.log(share / (1 - share))
        p = np.full(len(known), np.nan)
        p[i] = 1 / (1 + np.exp(-(odds + shift[cell[i]])))
        out[branch] = p
    return out
