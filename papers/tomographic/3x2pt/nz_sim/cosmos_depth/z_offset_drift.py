"""Calibration error of the source bins where Pan-STARRS z stands in for HSC z, for several ways of converting it.

The color cells and their calibrators use HSC z. On Pan-STARRS sky the cells get a converted magnitude, while the
photo-z uses the Pan-STARRS curve. For each conversion this gives the color-cell estimate of each bin's mean redshift
minus the true mean, relative to the same number on HSC sky.

Usage as z_filter_mock.py. Writes OUT.csv (one row per conversion, realization and bin) and OUT_drift.csv (the residual of
the fixed offset against i magnitude, as an overlap area would show it).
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

DEPTH_LOST = 0.5  # magnitudes, Pan-STARRS z against HSC z
I_BINS = np.arange(19, 25.01, 0.5)
DRIFT = 0.08  # total drift of the real residual with i magnitude
DRIFT_RANGE = (20.0, 24.0)
ZERO_POINT = 0.07  # a zero-point error of Pan-STARRS z that the fixed offset hides from the cells but not from the photo-z


def magnitudes(flux):
    return 23.9 - 2.5 * np.log10(np.clip(flux, 1e-9, None))


def features(m):
    return np.column_stack(
        [m[:, 2]] + [m[:, a] - m[:, b] for a in range(5) for b in range(a + 1, 5)]
    )


def filter_ratio(flux, z, grid, grid2, zp):
    """Pan-STARRS over HSC z flux of each galaxy, from its best template at its known redshift."""
    k = np.clip(np.round((z - tp.Z[0]) / 0.02).astype(int), 0, len(tp.Z) - 1)
    t, f = grid[:, k, :], flux * zp
    w = 1 / (0.05 * np.abs(f) + 1e-3) ** 2
    amp = (w * f * t).sum(2) / (w * t**2).sum(2)
    best = (w * (f - amp[..., None] * t) ** 2).sum(2).argmin(0)
    return np.clip(grid2[best, k, 4] / grid[best, k, 4].clip(1e-9), 0.05, 20)


def color_terms(m):
    ri = np.clip(m[:, 2] - m[:, 3], -0.2, 1.6)
    iz = np.clip(m[:, 3] - m[:, 4], -0.3, 1.2)
    return np.column_stack([np.ones(len(m)), ri, iz, ri**2, ri * iz, iz**2])


def drift(mag_i):
    lo, hi = DRIFT_RANGE
    return DRIFT * (np.clip((mag_i - lo) / (hi - lo), 0, 1) - 0.5)


def run(truth, weight_hist, sed_dir, filter_files, n_real=3, flux_offset=0.0, seed=900):
    t = truth[truth.rmag.between(18, 24.9)].reset_index(drop=True)
    z, z_spec = t.ztrue.to_numpy(), t.zspec.to_numpy()
    flux0 = t[[f"f_{b}" for b in tp.BANDS]].to_numpy() * 10 ** (-0.4 * flux_offset)
    weight = weight_function(
        t.rmag.to_numpy() + flux_offset,
        np.asarray(weight_hist["grid"]),
        weight_hist["all"],
    )(t.rmag.to_numpy() + flux_offset)
    grid, types = tp.flux_grid(sed_dir, filter_files)
    grid2, _ = tp.flux_grid(sed_dir, dict(filter_files, z=filter_files["z2"]))
    bright = ((z_spec > 0.02) & (z_spec < 1.2) & (t.rmag < 23.5)).to_numpy()
    zp = tp.fit_zero_points(flux0[bright], z_spec[bright], grid)
    color = -2.5 * np.log10(filter_ratio(flux0, z, grid, grid2, zp))  # true z2 - z
    flux2 = flux0.copy()
    flux2[:, 4] *= 10 ** (-0.4 * color)
    has_spec = ((z_spec > 0.02) & (z_spec < 1.4) & (t.rmag < 24.1)).to_numpy()
    sigma = 10 ** (0.4 * (23.9 - SIGMA_MAG))
    sigma2 = sigma * 10 ** (0.4 * DEPTH_LOST * (np.arange(5) == 4))
    rows, drifts = [], []
    for real in range(n_real):
        rng = np.random.default_rng(seed + real)
        noise = rng.normal(size=flux0.shape)
        jitter, pick = 1e-4 * rng.normal(size=len(t)), rng.random(len(t))
        fh, fp = flux0 + sigma * noise, flux2 + sigma2 * noise
        det_h, det_p = (fh > sigma).all(1), (fp > sigma2).all(1)
        mh, mp = magnitudes(fh), magnitudes(fp)

        # an overlap area: the same galaxies in both filters, with independent noise in the two z images
        f_both = fp.copy()
        f_both[:, 4] = flux2[:, 4] + sigma2[4] * rng.normal(size=len(t))
        both = det_h & (f_both > sigma2).all(1)
        m_both = magnitudes(f_both)
        seen = m_both[:, 4] - mh[:, 4]
        offset = np.median(seen[both])
        train = both & (mh[:, 3] > 19) & (mh[:, 3] < 22.5)
        coef = np.linalg.lstsq(color_terms(m_both[train]), seen[train], rcond=None)[0]
        k = np.digitize(mh[:, 3], I_BINS) - 1
        centers, trend = I_BINS[:-1] + 0.25, np.full(len(I_BINS) - 1, np.nan)
        for b in range(len(centers)):
            a, a0 = both & (k == b), k == b
            if a.sum() < 30:
                continue
            trend[b] = np.median(seen[a])
            strict = {}
            for cut in (3, 5, 10):
                s = a & (fh[:, 4] > cut * sigma[4]) & (f_both[:, 4] > cut * sigma2[4])
                strict[f"seen_snr{cut}"] = np.median(seen[s]) if s.sum() > 30 else np.nan
            drifts.append(
                dict(
                    realization=real,
                    i=centers[b],
                    n=a.sum(),
                    offset=offset,
                    seen=trend[b],
                    color_all=np.median(color[a0]),
                    color_detected=np.median(color[a]),
                    **strict,
                )
            )
        ok = np.isfinite(trend)

        def photoz(flux, sig, det, m, templates):
            return tp.photoz(
                flux[det],
                np.broadcast_to(sig, flux.shape)[det],
                m[det, 2],
                templates,
                types,
                zp,
            )

        raw = photoz(fh, sigma, det_h, mh, grid)
        s = has_spec[det_h]
        recalibrate = recalibration(raw[s], z_spec[det_h & has_spec])

        def bins(raw, det):
            z_phot = np.full(len(t), -1.0)
            z_phot[det] = recalibrate(raw) + jitter[det]
            tomo = np.digitize(z_phot, EDGES)
            return z_phot, tomo, det & (tomo > 0) & (tomo < 5)

        z_phot, tomo_h, use_h = bins(raw, det_h)
        x = features(mh)
        mu, sd = x[use_h].mean(0), x[use_h].std(0)
        pool = np.flatnonzero((t.rmag.to_numpy() < 24.1) & (z < 1.4) & use_h)
        cal = pool[np.argsort(pick[pool])[:N_CALIBRATORS]]
        x_cal = (x[cal] - mu) / sd
        label = AgglomerativeClustering(N_CELLS, linkage="ward").fit_predict(x_cal)
        tree = cKDTree(x_cal)
        n_cal = np.zeros((5, N_CELLS))
        z_cell = np.zeros((5, N_CELLS))
        for b in range(1, 5):
            c = tomo_h[cal] == b
            n_cal[b] = np.bincount(label[c], minlength=N_CELLS)
            z_cell[b] = np.bincount(label[c], z[cal][c], N_CELLS) / n_cal[b].clip(1)

        def assign(m, use):
            cell = np.zeros(len(t), int)
            cell[use] = label[tree.query((features(m)[use] - mu) / sd)[1]]
            return cell

        cell_h = assign(mh, use_h)
        gold = gold_cells(cell_h, tomo_h, use_h, z_phot, weight, cal, z[cal])

        def score(name, m, tomo, use):
            cell = cell_h if name == "HSC z" else assign(m, use)
            for b in range(1, 5):
                a = use & (tomo == b) & gold[b][cell]
                est = np.average(z_cell[b][cell[a]], weights=weight[a])
                true = np.average(z[a], weights=weight[a])
                low = a & (z < 1.4)
                rows.append(
                    dict(
                        conversion=name,
                        realization=real,
                        bin=b,
                        n=a.sum(),
                        estimate=est,
                        true=true,
                        error=est - true,
                        error_below_1p4=est - np.average(z[low], weights=weight[low]),
                    )
                )

        score("HSC z", mh, tomo_h, use_h)
        shallow = flux0 + sigma2 * noise
        det_s = (shallow > sigma2).all(1)
        ms = magnitudes(shallow)
        _, tomo, use = bins(photoz(shallow, sigma2, det_s, ms, grid), det_s)
        score("HSC z, 0.5 mag shallower", ms, tomo, use)

        _, tomo, use = bins(photoz(fp, sigma2, det_p, mp, grid2), det_p)
        conversions = {
            "exact": color,
            "fixed offset": np.full(len(t), offset),
            "fixed offset, tile error +0.035": np.full(len(t), offset + 0.035),
            "fixed offset, tile error -0.035": np.full(len(t), offset - 0.035),
            "fixed offset, extra drift +": offset - drift(mp[:, 3]),
            "fixed offset, extra drift -": offset + drift(mp[:, 3]),
            "by i magnitude": np.interp(mp[:, 3], centers[ok], trend[ok]),
            "by color": color_terms(mp) @ coef,
        }
        for name, shift in conversions.items():
            m = mp.copy()
            m[:, 4] -= shift
            score(name, m, tomo, use)
        for name, sign in (("fault +", 1), ("fault -", -1)):
            f = fp.copy()
            f[:, 4] *= 10 ** (-0.4 * sign * drift(mp[:, 3]))
            m = magnitudes(f)
            _, tomo_f, use_f = bins(photoz(f, sigma2, det_p, m, grid2), det_p)
            m[:, 4] -= offset
            score(f"fixed offset, {name} in the photometry", m, tomo_f, use_f)
        for sign, word in ((1, "faint"), (-1, "bright")):
            f, e = fp.copy(), sigma2.copy()
            f[:, 4] *= 10 ** (-0.4 * sign * ZERO_POINT)
            e[4] *= 10 ** (-0.4 * sign * ZERO_POINT)
            _, tomo_f, use_f = bins(photoz(f, e, det_p, mp, grid2), det_p)
            m = mp.copy()
            m[:, 4] -= offset
            score(f"fixed offset, z2 {ZERO_POINT} mag too {word}", m, tomo_f, use_f)
    return pd.DataFrame(rows), pd.DataFrame(drifts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("truth", "weights", "sed_dir", "filters", "out"):
        p.add_argument(name)
    p.add_argument("--realizations", type=int, default=3)
    p.add_argument("--flux-offset", type=float, default=0.0)
    a = p.parse_args()
    with open(a.weights) as f, open(a.filters) as g:
        weights, filters = json.load(f), json.load(g)
    result, drifts = run(
        pd.read_parquet(a.truth),
        weights,
        a.sed_dir,
        filters,
        a.realizations,
        a.flux_offset,
    )
    result.to_csv(a.out + ".csv", index=False)
    drifts.to_csv(a.out + "_drift.csv", index=False)


if __name__ == "__main__":
    main()
