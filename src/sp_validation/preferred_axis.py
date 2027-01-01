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
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy import fft

#: (pixel [arcmin], side of a square [deg], edges of the rings of separation [arcmin])
GRIDS = (
    (5 / 60, 1.5, (1, 2, 3, 5, 8, 12, 20)),
    (0.5, 3.0, (20, 35, 60, 100, 160, 250)),
)
PARTS = 60
_sky = {}  # the catalogue, shared with the worker processes by forking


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
    depth = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a)
    scale = 60 * np.degrees(1) / np.where(depth > 0.5, depth, np.nan)
    north = np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a)
    return scale * np.cos(d) * np.sin(a), scale * north


def _mirror(f):
    return np.roll(f[::-1, ::-1], 1, (0, 1))  # f(-k)


def _square(job):
    """Sums over the pairs of one square: weight, and weight times D and X, of every
    pair of bins in every ring."""
    (ra0, half, lo, hi), pixel, edges = job
    edges = np.asarray(edges, float)
    reach = edges[-1] / 60 * 1.02
    near = np.arange(*np.searchsorted(_sky["dec"], [lo - reach, hi + reach]))
    dra = (_sky["ra"][near] - ra0 + 180) % 360 - 180
    poleward = min(max(abs(lo), abs(hi)) + reach, 89.0)
    keep = np.abs(dra) < half + reach / np.cos(np.radians(poleward))
    near, dra = near[keep], dra[keep]
    dec = _sky["dec"][near]
    core = (dec >= lo) & (dec < hi) & (dra >= -half) & (dra < half)
    if not core.any():
        return None

    x, y = tangent_plane(dra, dec, (lo + hi) / 2)
    x0, y0 = (v[core].min() - edges[-1] - 2 * pixel for v in (x, y))
    size = max(np.ptp(x[core]), np.ptp(y[core])) + 2 * edges[-1]
    n = fft.next_fast_len(int(np.ceil(size / pixel)) + 5)
    ix, iy = np.floor((x - x0) / pixel), np.floor((y - y0) / pixel)
    on = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
    cell = (ix[on] * n + iy[on]).astype(np.int64)
    near, core = near[on], core[on]
    w, e1, e2, label = (_sky[k][near] for k in ("w", "e1", "e2", "bin"))

    def transforms(rows):
        def grid(v):
            return np.bincount(cell[rows], v[rows], n * n).reshape(n, n)

        shapes = (grid(w * e1) + 1j * grid(w * e2)).astype(np.complex64)
        return fft.fft2(shapes), fft.rfft2(grid(w).astype(np.float32))

    offset = fft.fftfreq(n, 1 / n) * pixel
    r = np.hypot(offset[:, None], offset).ravel()
    at = np.flatnonzero((r >= edges[0]) & (r < edges[-1]))
    ring = np.digitize(r[at], edges) - 1
    members = [
        np.ones(len(near), bool) if b is None else label == b for b in _sky["bins"]
    ]
    everywhere = [transforms(m) for m in members]
    inside = [transforms(m & core) for m in members]
    out = np.zeros((len(_sky["pairs"]), 3, len(edges) - 1))
    for k, (i, j) in enumerate(_sky["pairs"]):
        for a, b in {(i, j), (j, i)}:  # the first galaxy may be of either bin
            ee = fft.ifft2(_mirror(inside[a][0]) * everywhere[b][0]).ravel()[at]
            ww = fft.irfft2(np.conj(inside[a][1]) * everywhere[b][1], (n, n)).ravel()[
                at
            ]
            for c, v in enumerate((ww, ee.real, ee.imag)):
                out[k, c] += np.bincount(ring, v, len(edges) - 1)
    return out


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
    numbers = range(len(bins))
    jobs = [([None], [(0, 0)], np.zeros(len(ra), int))]
    if len(bins) > 1:
        jobs.append(
            (bins, [(i, j) for i in numbers for j in range(i, len(bins))], label)
        )

    out, edges = [], np.unique(np.concatenate([g[2] for g in grids])).tolist()
    for names, pairs, group in jobs:
        shift = np.maximum(group, -1) + 1  # galaxies without a bin are in no pair
        total = np.maximum(np.bincount(shift, w), 1e-300)
        less = [e - (np.bincount(shift, w * e) / total)[shift] for e in (e1, e2)]
        _sky.update(ra=ra, dec=dec, w=w, e1=less[0], e2=less[1], bin=label)
        _sky.update(bins=names, pairs=pairs)
        sums, left = [], []
        for pixel, side, rings in grids:
            work = [(s, pixel, rings) for s in squares(ra, dec, side)]
            with ProcessPoolExecutor(
                workers or len(os.sched_getaffinity(0)), mp_context=get_context("fork")
            ) as pool:
                s = np.array([v for v in pool.map(_square, work) if v is not None])
            part = np.arange(len(s)) * parts // len(s)
            sums.append(s.sum(0))
            left.append([s[part != p].sum(0) for p in range(parts)])
        sums, left = np.concatenate(sums, -1), np.concatenate(left, -1)
        value, each = sums[:, 1:] / sums[:, :1], left[:, :, 1:] / left[:, :, :1]
        away = each - each.mean(0)
        cov = (parts - 1) / parts * np.einsum("pkci,pkcj->kcij", away, away)
        for k, (i, j) in enumerate(pairs):
            out.append(
                {
                    "bins": None if names[i] is None else [names[i], names[j]],
                    "weight": sums[k, 0].tolist(),
                    "D": value[k, 0].tolist(),
                    "X": value[k, 1].tolist(),
                    "covariance_D": cov[k, 0].tolist(),
                    "covariance_X": cov[k, 1].tolist(),
                }
            )
    _sky.clear()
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
