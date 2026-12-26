"""Error of each source bin's mean redshift when the calibrating spectra stop at z = 1.4, after the gold cut.

Calibrators come from a random half of the galaxies and the scores from the whole other half. Dropping only the
calibrators from the scored sample would bias it: they all lie below z = 1.4, so the distant share would rise.

Usage as depth_mock.py. Writes one row per realization and bin.
"""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.cluster import AgglomerativeClustering

from . import template_photoz as tp
from .depth_mock import (
    EDGES,
    N_CALIBRATORS,
    N_CELLS,
    SIGMA_MAG,
    gold_cells,
    recalibration,
    weight_function,
)
from .z_offset_drift import features, magnitudes

Z_LIMIT = 1.4
R_LIMIT = 24.1


def run(truth, weight_hist, sed_dir, filter_files, n_real=4, flux_offset=0.0, seed=500):
    t = truth[truth.rmag.between(18, 24.9)].reset_index(drop=True)
    z, z_spec, r = t.ztrue.to_numpy(), t.zspec.to_numpy(), t.rmag.to_numpy()
    flux0 = t[[f"f_{b}" for b in tp.BANDS]].to_numpy() * 10 ** (-0.4 * flux_offset)
    weight = weight_function(
        r + flux_offset, np.asarray(weight_hist["grid"]), weight_hist["all"]
    )(r + flux_offset)
    grid, types = tp.flux_grid(sed_dir, filter_files)
    bright = (z_spec > 0.02) & (z_spec < 1.2) & (r < 23.5)
    zp = tp.fit_zero_points(flux0[bright], z_spec[bright], grid)
    has_spec = (z_spec > 0.02) & (z_spec < Z_LIMIT) & (r < R_LIMIT)
    sigma = 10 ** (0.4 * (23.9 - SIGMA_MAG))
    rows = []
    for real in range(n_real):
        rng = np.random.default_rng(seed + real)
        flux = flux0 + sigma * rng.normal(size=flux0.shape)
        det = (flux > sigma).all(1)
        m = magnitudes(flux)
        err = np.broadcast_to(sigma, flux.shape)
        raw = tp.photoz(flux[det], err[det], m[det, 2], grid, types, zp)
        fix = recalibration(raw[has_spec[det]], z_spec[det & has_spec])
        z_phot = np.full(len(t), -1.0)
        z_phot[det] = fix(raw) + 1e-4 * rng.normal(size=det.sum())
        tomo = np.digitize(z_phot, EDGES)
        use = det & (tomo > 0) & (tomo < 5)
        half = rng.random(len(t)) < 0.5
        pool = np.flatnonzero(use & half & (z < Z_LIMIT) & (r < R_LIMIT))
        cal = rng.choice(pool, min(N_CALIBRATORS, len(pool)), replace=False)
        x = features(m)
        x = (x - x[use].mean(0)) / x[use].std(0)
        label = AgglomerativeClustering(N_CELLS, linkage="ward").fit_predict(x[cal])
        cell = np.zeros(len(t), int)
        cell[use] = label[cKDTree(x[cal]).query(x[use])[1]]
        cell[cal] = label
        score = use & ~half
        # gold_cells reads the calibrators and the scored galaxies from the same arrays
        gold = gold_cells(cell, tomo, score, z_phot, weight, cal, z[cal])
        for b in range(1, 5):
            c = tomo[cal] == b
            n = np.bincount(label[c], minlength=N_CELLS)
            mean = np.bincount(label[c], z[cal][c], N_CELLS) / n.clip(1)
            a = score & (tomo == b)
            kept = a & gold[b][cell]
            w, zk = weight[kept], z[kept]
            est, low = np.average(mean[cell[kept]], weights=w), zk < Z_LIMIT
            rows.append(
                dict(
                    realization=real,
                    bin=b,
                    kept=w.sum() / weight[a].sum(),
                    error=est - np.average(zk, weights=w),
                    error_below_limit=est - np.average(zk[low], weights=w[low]),
                    share_beyond_1p5=np.average(zk > 1.5, weights=w),
                    tail_removed=1 - w[~low].sum() / weight[a & (z >= Z_LIMIT)].sum(),
                )
            )
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("truth", "weights", "sed_dir", "filters", "out"):
        p.add_argument(name)
    p.add_argument("--realizations", type=int, default=4)
    p.add_argument("--flux-offset", type=float, default=0.0)
    a = p.parse_args()
    with open(a.weights) as f, open(a.filters) as g:
        weights, filters = json.load(f), json.load(g)
    result = run(
        pd.read_parquet(a.truth),
        weights,
        a.sed_dir,
        filters,
        a.realizations,
        a.flux_offset,
    )
    result.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
