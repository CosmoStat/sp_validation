"""Share of each source bin beyond z = 1.5 for galaxies with all five bands and for those missing u, g or z.

Each draw has new noise and new calibration galaxies, shared by the four fields. Divide a class's share by the
`all` share of the same draw and field to get its factor. See README.md for the inputs.
"""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.cluster import AgglomerativeClustering

from ..cosmos_depth import template_photoz as tp
from ..cosmos_depth.depth_mock import (
    EDGES,
    N_CALIBRATORS,
    N_CELLS,
    SIGMA_MAG,
    gold_cells,
    recalibration,
)

CLASSES = {
    "all": [0, 1, 2, 3, 4],
    "no u": [1, 2, 3, 4],
    "no g": [0, 2, 3, 4],
    "no z": [0, 1, 2, 3],
}
Z_LIMIT = 1.4
R_LIMIT = 24.1
N_FIELDS = 4


def features(mag, bands):
    colors = [
        mag[:, a] - mag[:, b] for i, a in enumerate(bands) for b in bands[i + 1 :]
    ]
    return np.column_stack([mag[:, 2]] + colors)


def classify(flux, weight, z_spec, z_ref, r, bands, grid, types, zp, rng):
    """Source bin (0 if none) and gold flag of every galaxy, with photo-z from `bands` alone."""
    sigma = 10 ** (0.4 * (23.9 - SIGMA_MAG))
    det = (flux[:, bands] > sigma[bands]).all(1)
    mag = 23.9 - 2.5 * np.log10(np.clip(flux, 1e-9, None))
    err = np.broadcast_to(sigma, flux.shape)
    raw = tp.photoz(
        flux[det][:, bands],
        err[det][:, bands],
        mag[det, 2],
        grid[..., bands],
        types,
        zp[bands],
    )
    has_spec = ((z_spec >= 0.02) & (z_spec <= Z_LIMIT) & (r < R_LIMIT))[det]
    fix = recalibration(raw[has_spec], z_spec[det][has_spec])
    z_phot = np.full(len(flux), -1.0)
    z_phot[det] = fix(raw) + 1e-4 * rng.normal(size=len(raw))
    tomo = np.digitize(z_phot, EDGES)
    use = det & (tomo > 0) & (tomo < 5)
    x = features(mag, bands)
    x = (x - x[use].mean(0)) / x[use].std(0)
    pool = np.flatnonzero((z_ref < Z_LIMIT) & (r < R_LIMIT) & det)
    cal = rng.choice(pool, min(N_CALIBRATORS, len(pool) // 2), replace=False)
    label = AgglomerativeClustering(N_CELLS, linkage="ward").fit_predict(x[cal])
    cell = np.zeros(len(flux), int)
    cell[use] = label[cKDTree(x[cal]).query(x[use], workers=2)[1]]
    cell[cal] = label
    gold = gold_cells(cell, tomo, use, z_phot, weight, cal, z_ref[cal])
    tomo = np.where(use, tomo, 0)
    return tomo, use & gold[tomo, cell]


def distant_share(tomo, gold, weight, beyond, field):
    """Weighted share beyond z = 1.5, [bin, field]."""
    k = np.where(gold, tomo, 0) * N_FIELDS + field
    total = np.bincount(k, weight, 5 * N_FIELDS)
    far = np.bincount(k, weight * beyond, 5 * N_FIELDS)
    return (far / np.maximum(total, 1e-12)).reshape(5, N_FIELDS)[1:]


def run(galaxies, weight_hist, sed_dir, filter_files, seeds, flux_offset=0.0):
    t = galaxies
    r, field = t.r.to_numpy(), t.field.to_numpy()
    z_spec, z_ref = t.z_spec.to_numpy(), t.z_ref.to_numpy()
    if "p_beyond" in t:
        beyond = t.p_beyond.to_numpy()
    else:
        beyond = (t[[f"n{i}" for i in range(10)]].to_numpy() > 1.5).mean(1)
    flux0 = t[[f"f_{b}" for b in tp.BANDS]].to_numpy()
    grid, types = tp.flux_grid(sed_dir, filter_files)
    bright = (z_spec >= 0.02) & (z_spec <= 1.2) & (r < 23.5)
    zp = tp.fit_zero_points(flux0[bright], z_spec[bright], grid)
    gold_hist = np.asarray(weight_hist["gold"], float)
    gold_hist = gold_hist / gold_hist.sum()
    k = np.clip(
        np.digitize(r + flux_offset, weight_hist["grid"]) - 1, 0, len(gold_hist) - 1
    )
    weight0 = (gold_hist / np.bincount(k, minlength=len(gold_hist)).clip(1))[k]
    weight0 /= weight0.mean()
    sigma = 10 ** (0.4 * (23.9 - SIGMA_MAG))
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        flux = flux0 * 10 ** (-0.4 * flux_offset) + sigma * rng.normal(size=flux0.shape)
        found = {
            name: classify(flux, weight0, z_spec, z_ref, r, bands, grid, types, zp, rng)
            for name, bands in CLASSES.items()
        }
        # The survey's histogram is of gold sources, so rescale until the mock's gold sources match it.
        weight, gold = weight0, found["all"][1]
        for _ in range(2):
            got = np.bincount(k[gold], weight[gold], len(gold_hist))
            ratio = gold_hist / np.maximum(got / got.sum(), 1e-6)
            weight = weight * np.clip(ratio, 0.2, 5)[k]
        for name, (tomo, gold) in found.items():
            share = distant_share(tomo, gold, weight, beyond, field)
            rows += [
                dict(seed=seed, missing=name, bin=b + 1, field=f, share=share[b, f])
                for b in range(4)
                for f in range(N_FIELDS)
            ]
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("galaxies", "weights", "sed_dir", "filters", "out"):
        p.add_argument(name)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    p.add_argument("--flux-offset", type=float, default=0.0)
    a = p.parse_args()
    with open(a.weights) as f, open(a.filters) as g:
        weights, filters = json.load(f), json.load(g)
    galaxies = pd.read_parquet(a.galaxies)
    run(galaxies, weights, a.sed_dir, filters, a.seeds, a.flux_offset).to_csv(
        a.out, index=False
    )


if __name__ == "__main__":
    main()
