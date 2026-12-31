"""Shared flux error of star pairs against separation, by PSF grid, band and galaxy size."""
import glob, json, re, sys
import numpy as np, pandas as pd
from scipy.spatial import cKDTree

nm = lambda x: 1.4826 * np.nanmedian(abs(x - np.nanmedian(x)))
BIN = np.array([0, 1, 2, 4, 8, 16.])
rng = np.random.default_rng(3)


def load(b, gmax=18.5):
    T = []
    for f in sorted(glob.glob(f'out/*_{b}.parquet')):
        o = pd.read_parquet(f)
        o['sc'] = re.search(r'out/([\d.]+)_', f)[1]
        o = o[(o.G < gmax) & (o.off < .75) & (o.w12 > 0)]
        c = np.log(o.w8 / o.w16)
        o = o[abs(c - c.median()) < 4 * max(nm(c), .01)]
        for k in [c for c in o if re.match(r'C?(star|psf|g35|g60)_', c)]:
            r = np.log(o[k] / o.w12)
            o['r_' + k] = r - r.median()
        T.append(o)
    return pd.concat(T, ignore_index=True)


def pairs(t, col, clip=.4, shuffle=False):
    """covariance of ln-flux errors for pairs in one skycell; returns per-skycell sums"""
    S = np.zeros((t.sc.nunique(), len(BIN) - 1, 2))
    for a, (_, g) in enumerate(t.groupby('sc')):
        g = g[abs(g[col]) < clip]
        v = g[col].values
        if shuffle:
            v = rng.permutation(v)
        p = cKDTree(g[['x', 'y']].values).query_pairs(BIN[-1] * 240, output_type='ndarray')
        d = np.hypot(*(g[['x', 'y']].values[p[:, 0]] - g[['x', 'y']].values[p[:, 1]]).T) / 240
        w = v[p[:, 0]] * v[p[:, 1]]
        i = np.digitize(d, BIN) - 1
        ok = i < len(BIN) - 1
        S[a, :, 0] = np.bincount(i[ok], w[ok], len(BIN) - 1)
        S[a, :, 1] = np.bincount(i[ok], None, len(BIN) - 1)
    return S


def summ(S, n=400):
    f = lambda s: s[..., 0].sum(0) / np.maximum(s[..., 1].sum(0), 1)
    c = f(S)
    b = np.array([f(S[rng.integers(0, len(S), len(S))]) for _ in range(n)])
    r = lambda x: np.sign(x) * np.sqrt(abs(x))
    return r(c), r(b).std(0), S[..., 1].sum(0)


if __name__ == '__main__':
    R = {}
    for b in 'iz':
        t = load(b)
        print(f'== {b}: {len(t)} stars, {t.sc.nunique()} skycells; shared rms in % by separation', BIN, "arcmin")
        for k in ('Cstar_3', 'Cpsf_3', 'Cg35_3', 'Cg60_3', 'star_3', 'star_1', 'star_6', 'g60_3'):
            m, e, n = summ(pairs(t, 'r_' + k))
            R[f'{b}_{k}'] = dict(m=m.tolist(), e=e.tolist(), n=n.tolist(), nmad=nm(t['r_' + k]), rms=float(t['r_' + k].clip(-.4, .4).std()))
            print(f'{k:7s} nmad {100*nm(t["r_"+k]):.1f} |', '  '.join(f'{100*x:5.1f}±{100*y:.1f}' for x, y in zip(m, e)))
        m, e, n = summ(pairs(t, 'r_Cstar_3', shuffle=True))
        print('shuffled         |', '  '.join(f'{100*x:5.1f}±{100*y:.1f}' for x, y in zip(m, e)), '| pairs', n.astype(int))
        q = t.groupby('sc').agg(n=('G', 'size'), nmad=('r_Cstar_3', nm), cen=('r_star_3', nm), dx=('dx','median'), dy=('dy','median'), sdx=('dx',nm), sdy=('dy',nm), fwhm=('fwhm', 'first'), m2=('m2', lambda x: nm(np.log(x))),
                                num=('num', 'median') if 'num' in t else ('G', 'size'))
        print(q.round(3).to_string())
    json.dump(R, open('pairs.json', 'w'))
