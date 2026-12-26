"""depth_mock.py with the z filter swapped: Pan-STARRS z minus a fixed offset in place of HSC z, as over part of the survey.

Usage as depth_mock.py, with the Pan-STARRS z curve under the key "z2" of the filter file.
"""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.cluster import AgglomerativeClustering
from sklearn.isotonic import IsotonicRegression

from . import template_photoz as tp
from .window_shift import WINDOWS, window_shift

EDGES = np.array([0.10, 0.37, 0.55, 0.76, 1.20])
SIGMA_MAG = np.array([25.83, 26.73, 26.53, 25.48, 25.43])  # 1-sigma limits in ugriz
Z_GRID = np.arange(0, 2.001, 0.02)
N_CELLS = 2000
N_CALIBRATORS = 9900
N_SIDE = 5


def scenarios():
    n = np.zeros(5); d = np.array([0, 0, 0, 0, .5]); 
    # name -> (depth lost, z filter swapped?, extra z offset, photo-z told about the filter?)
    return {"base": (n, 0, 0., 1), "z 0.5 shallower, same filter": (d, 0, 0., 1), "z2, same depth": (n, 1, 0., 1), "z2, real depth": (d, 1, 0., 1),
            "z2, real depth, photo-z uses HSC curve": (d, 1, 0., 0), "z2, real depth, offset +0.08": (d, 1, .08, 1), "z2, real depth, offset -0.08": (d, 1, -.08, 1)}


def weight_function(mag, grid, hist):
    """Mean shear weight per galaxy against r, so that the mock has the survey's weighted counts."""
    k = np.clip(np.digitize(mag, grid) - 1, 0, len(hist) - 1)
    n = np.bincount(k, minlength=len(hist))
    ok = n > 50
    centers = np.asarray(grid)[: len(hist)] + 0.5 * (grid[1] - grid[0])
    logw = np.log(np.asarray(hist)[ok] / n[ok] + 1e-9)
    return lambda m: np.exp(np.interp(m, centers[ok], logw))


def sky_blocks(ra, dec):
    x = pd.qcut(ra, N_SIDE, labels=False).to_numpy()
    y = np.zeros(len(ra), int)
    for a in range(N_SIDE):
        y[x == a] = pd.qcut(dec[x == a], N_SIDE, labels=False).to_numpy()
    return x * N_SIDE + y


def recalibration(z_raw, z_spec):
    """Monotone running median of z_spec against the raw photo-z, applied below 1.35."""
    x = np.arange(0.05, 1.35, 0.05)
    near = [np.abs(z_raw - q) < 0.05 for q in x]
    ok = np.array([s.sum() > 20 for s in near])
    y = np.array([np.median(z_spec[s]) for s, good in zip(near, ok) if good])
    x = x[ok]
    y = IsotonicRegression().fit_transform(x, y)
    return lambda z: z + np.interp(z, x, y - x) * (z < 1.35)


def gold_cells(cell, tomo, use, z_phot, weight, cal, z_cal):
    """Cells kept in each bin: a calibrator inside it, and mean z_spec close to mean photo-z."""
    gold = np.zeros((5, N_CELLS), bool)
    for b in range(1, 5):
        a = use & (tomo == b)
        c = tomo[cal] == b
        n_cal = np.bincount(cell[cal][c], minlength=N_CELLS)
        mean_cal = np.bincount(cell[cal][c], z_cal[c], N_CELLS) / np.maximum(n_cal, 1)
        w = np.bincount(cell[a], weight[a], N_CELLS)
        mean_phot = np.bincount(cell[a], (weight * z_phot)[a], N_CELLS) / np.maximum(
            w, 1e-12
        )
        diff, both = mean_cal - mean_phot, (n_cal > 0) & (w > 0)
        nmad = 1.4826 * np.median(np.abs(diff[both] - np.median(diff[both])))
        gold[b] = both & (np.abs(diff) < max(5 * nmad, 0.4))
    return gold


def run(truth, weight_hist, sed_dir, filter_files, n_real=3, flux_offset=0.0, seed=900):
    """Weighted n(z) per bin and sky block [scenario][realization, bin, block, z], and number counts."""
    t = truth[truth.rmag.between(18, 24.9)].reset_index(drop=True)
    z = t.ztrue.to_numpy()
    flux0 = t[[f"f_{b}" for b in tp.BANDS]].to_numpy() * 10 ** (-0.4 * flux_offset)
    mag = t.rmag.to_numpy() + flux_offset
    weight_of = weight_function(
        mag, np.asarray(weight_hist["grid"]), weight_hist["all"]
    )
    grid, types = tp.flux_grid(sed_dir, filter_files)
    bright = (t.zspec.between(0.02, 1.2) & (t.rmag < 23.5)).to_numpy()
    zp = tp.fit_zero_points(flux0[bright], t.zspec.to_numpy()[bright], grid)
    f2 = dict(filter_files, z=filter_files['z2']); grid2, _ = tp.flux_grid(sed_dir, f2)
    zi = np.clip(np.round((z - tp.Z[0]) / .02).astype(int), 0, len(tp.Z) - 1); T = grid[:, zi, :]; f = flux0 * zp; wt = 1 / (.05 * np.abs(f) + 1e-3) ** 2
    A = (wt * f * T).sum(2) / (wt * T**2).sum(2); best = (wt * (f - A[..., None] * T) ** 2).sum(2).argmin(0)
    ratio = grid2[best, zi, 4] / grid[best, zi, 4].clip(1e-9); col = -2.5 * np.log10(ratio.clip(.05, 20)); sel = (mag > 19) & (mag < 24)
    OFF = np.median(col[sel]); print('z2 - z in the mock: median', OFF.round(3), '16-84', np.percentile(col[sel], [16, 84]).round(3), 'z<0.55 median', np.median(col[sel & (z < .55)]).round(3))
    swapped = flux0.copy(); swapped[:, 4] *= ratio
    has_spec = (t.zspec.between(0.02, 1.4) & (t.rmag < 24.1)).to_numpy()
    block = sky_blocks(t.ra, t.dec)
    names = scenarios()
    n_block = N_SIDE**2
    hist = {s: np.zeros((n_real, 4, n_block, len(Z_GRID) - 1)) for s in names}
    count = {s: np.zeros(n_real) for s in names}
    mean = {s: np.zeros((n_real, 4)) for s in names}
    for real in range(n_real):
        rng = np.random.default_rng(seed + real)
        noise = rng.normal(size=flux0.shape)
        jitter = 1e-4 * rng.normal(size=len(t))
        pick = rng.random(len(t))
        for name, (lost, swap, extra, told) in names.items():
            base = name == "base"
            sigma = 10 ** (0.4 * (23.9 - SIGMA_MAG + lost))
            f = (swapped if swap else flux0) + sigma * noise
            weight = weight_of(mag + lost[2])
            det = (f > sigma).all(1)
            m = 23.9 - 2.5 * np.log10(np.where(det[:, None], f, 1).clip(1e-9))
            err = np.broadcast_to(sigma, f.shape)
            if swap: m[:, 4] -= OFF + extra
            fp = f.copy(); fp[:, 4] *= 10 ** (.4 * (extra + (0 if told else OFF))) if swap else 1.
            raw = tp.photoz(fp[det], err[det], m[det, 2], grid2 if swap and told else grid, types, zp)
            if base:
                recalibrate = recalibration(
                    raw[has_spec[det]], t.zspec.to_numpy()[det & has_spec]
                )
            z_phot = np.full(len(t), -1.0)
            z_phot[det] = recalibrate(raw) + jitter[det]
            tomo = np.digitize(z_phot, EDGES)
            use = det & (tomo > 0) & (tomo < 5)
            x = np.column_stack(
                [m[:, 2]]
                + [m[:, a] - m[:, b] for a in range(5) for b in range(a + 1, 5)]
            )
            if base:
                mu, sd = x[use].mean(0), x[use].std(0)
                pool = np.flatnonzero((t.rmag.to_numpy() < 24.1) & (z < 1.4) & use)
                cal = pool[np.argsort(pick[pool])[:N_CALIBRATORS]]
                x_cal = (x[cal] - mu) / sd
                label = AgglomerativeClustering(N_CELLS, linkage="ward").fit_predict(
                    x_cal
                )
                tree = cKDTree(x_cal)
            cell = np.zeros(len(t), int)
            cell[use] = label[tree.query((x[use] - mu) / sd)[1]]
            if base:
                gold = gold_cells(cell, tomo, use, z_phot, weight, cal, z[cal])
            keep = use & gold[np.clip(tomo, 0, 4), cell]
            count[name][real] = keep.sum()
            for b in range(4):
                a = keep & (tomo == b + 1)
                mean[name][real, b] = np.average(z[a], weights=weight[a])
                hist[name][real, b] = np.histogram2d(
                    block[a],
                    z[a],
                    [np.arange(n_block + 1) - 0.5, Z_GRID],
                    weights=weight[a],
                )[0]
    return hist, count, mean


def summarize(hist, count, mean):
    """Per scenario: change of number density, and per bin the true and the fitted change of redshift."""
    rows = []
    for name in hist:
        if name == "base":
            continue
        dn = count[name].mean() / count["base"].mean() - 1
        for b in range(4):
            fits = [
                window_shift(h[b].sum(0), h0[b].sum(0), Z_GRID[1], WINDOWS[b])
                for h, h0 in zip(hist[name], hist["base"])
            ]
            rows.append(
                dict(
                    scenario=name,
                    bin=b + 1,
                    density_change=dn,
                    true_mean_change=(mean[name][:, b] - mean["base"][:, b]).mean(),
                    fitted_shift=np.mean(fits),
                )
            )
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "truth",
        help="parquet: ra, dec, rmag, ztrue, zspec and deep fluxes f_u ... f_z in uJy",
    )
    p.add_argument(
        "weights",
        help="JSON: 'grid' (r edges) and 'all' (summed shear weight per r bin)",
    )
    p.add_argument("sed_dir", help="SED folder of desc-bpz")
    p.add_argument(
        "filters", help="JSON: path of each filter curve, keyed u, g, r, i, z"
    )
    p.add_argument("out", help="CSV to write")
    p.add_argument("--realizations", type=int, default=3)
    p.add_argument(
        "--flux-offset",
        type=float,
        default=0.0,
        help="aperture r minus total r, in magnitudes",
    )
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
    summarize(*result).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
