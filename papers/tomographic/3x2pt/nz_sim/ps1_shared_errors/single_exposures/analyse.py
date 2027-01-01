"""ana.py: flux error of the stack against the combined single exposures, per star and shared by neighbors, and noise on blank sky."""
import sys, glob, json, numpy as np, pandas as pd
from scipy.spatial import cKDTree
mad = lambda a: 1.4826 * np.nanmedian(abs(a - np.nanmedian(a)))
MISS = .1; res = {}; pairs = {}
BINS = [(0, 15), (30, 60), (120, 240)]


def combine(W, B, col, tr, half, w12s, weights='noise', keep=None):
    """weighted mean over exposures; each is scaled on one half of the stars and applied to the other"""
    num = np.zeros(len(tr)); den = np.zeros(len(tr)); nb = db = 0; n = np.zeros(len(tr)); tot = 0
    for im in W.columns.levels[1] if keep is None else keep:
        f = W[col, im].reindex(tr.index).values; f = np.where(W['miss_' + col[:-2], im].reindex(tr.index).values < MISS, f, np.nan)
        b = B[col, im].values; b = np.where(B['miss_' + col[:-2], im].values < MISS, b, np.nan)
        sc = np.zeros(len(tr)); s = [np.nanmedian((w12s / f)[(half == 1 - h) & bright]) for h in (0, 1)]
        for h in (0, 1): sc[half == h] = s[h]
        s0 = np.mean(s); w = 1 / (mad(b) * s0) ** 2 if weights == 'noise' else 1.
        ok = np.isfinite(f); num[ok] += (w * sc * f)[ok]; den[ok] += w; n[ok] += 1; tot += w
        bb = np.isfinite(b); nb = nb + np.where(bb, w * s0 * b, 0); db = db + np.where(bb, w, 0)
    good = den > .5 * tot
    return np.where(good, num / np.where(den > 0, den, 1), np.nan), np.where(db > .5 * tot, nb / np.where(db > 0, db, 1), np.nan), n


def shared(t, d, lo, hi):
    """covariance of pairs in a separation range (arcsec), as an rms; clipped at 4 sigma"""
    d = d - np.nanmedian(d); ok = np.isfinite(d) & (abs(d) < 5 * mad(d)); xy = np.c_[t.x, t.y][ok] * .25; d = d[ok]
    T = cKDTree(xy); p = T.query_pairs(hi, output_type='ndarray'); s = np.hypot(*(xy[p[:, 0]] - xy[p[:, 1]]).T); p = p[s > lo]
    return d[p[:, 0]] * d[p[:, 1]]


rng = np.random.default_rng(5)
for f in sorted(glob.glob('out/*.parquet')):
    sc = f[4:-8]; o = pd.read_parquet(f); st = o[o.im == 'stack']; wa = o[o.im != 'stack']; wa = wa[wa.hasmask]
    t = st[(st.kind == 'star') & (st.miss12 == 0)].set_index('i'); bl = st[st.kind == 'blank'].set_index('i')
    bright = (t.G < 18.5).values; half = rng.integers(0, 2, len(t)); w12 = t.w12.values
    cols = ['star_1', 'star_3', 'g60_1', 'g60_3', 'miss_star', 'miss_g60', 'w12', 'miss12']
    W = wa[wa.kind == 'star'].pivot(index='i', columns='im', values=cols); B = wa[wa.kind == 'blank'].pivot(index='i', columns='im', values=cols)
    u = wa.drop_duplicates('im'); r = dict(n=len(u), fwhm_stack=st.fwhm.iloc[0], fwhm=np.percentile(u.fwhm, [0, 50, 100]).round(2).tolist(), off_stack=[st.dx.iloc[0], st.dy.iloc[0]],
        off=[u.dx.median(), u.dy.median()], off_sd=[u.dx.std(), u.dy.std()], clip=int(u['clip'].sum()))
    for k in ('star', 'g60'):
        V = {'stack 3x3': (t[f'{k}_3'].values, bl[f'{k}_3'].values), 'stack 6x6': (t[f'{k}_6'].values, bl[f'{k}_6'].values)}
        for n in (1, 3): a, b, nn = combine(W, B, f'{k}_{n}', t, half, w12); V[f'warps {n}x{n}'] = (a, b)
        r[k] = {}
        common = bright & np.all([np.isfinite(a) for a, _ in V.values()], 0)
        for v, (a, b) in V.items():
            d = np.where(common, np.log(np.where(a > 0, a, np.nan) / w12), np.nan); z = np.nanmedian(d)
            r[k][v] = dict(rms=mad(d), noise=mad(b) * np.exp(-z), N=int(common.sum()))
            for q in BINS: pairs.setdefault((k, v, q), []).append(shared(t, d, *q))
            e = d.copy(); m = np.isfinite(e); e[m] = rng.permutation(e[m]); pairs.setdefault((k, v, 'shuffled'), []).append(shared(t, e, 0, 60))
            if k == 'star': t['d_' + v] = d
        one = []
        for im in u.im:
            a = W[f'{k}_3', im].reindex(t.index).values; a = np.where(W['miss_' + k, im].reindex(t.index).values < MISS, a, np.nan); one.append(mad(np.log(np.where(a > 0, a, np.nan) / w12)[bright]))
        r[k]['single'] = float(np.median(one))
    # truth from the exposures instead of the stack
    W2 = W.copy(); a = []
    for im in u.im:
        q = np.where(W['miss12', im].reindex(t.index).values < .02, W['w12', im].reindex(t.index).values, np.nan); a.append(q * np.nanmedian((w12 / q)[bright]))
    w12w = np.nanmean(a, 0); common = bright & np.isfinite(t['d_warps 1x1'].values)
    r['truth_warps'] = {v: mad((t['d_' + v].values + np.log(w12 / w12w))[common]) for v in ('stack 3x3', 'warps 1x1', 'warps 3x3')}; r['truth_diff'] = mad(np.log(w12 / w12w)[common])
    vb = common & (t.G < 17).values; r['G<17'] = {v: mad(t['d_' + v].values[vb]) for v in ('stack 3x3', 'warps 1x1', 'warps 3x3')}
    r['corr'] = float(pd.Series(t['d_stack 3x3'].values[common]).corr(pd.Series(t['d_warps 3x3'].values[common]), method='spearman'))
    t.to_parquet(f'res_{sc}.parquet'); res[sc] = r
    print(sc, json.dumps(r, default=float, indent=None)[:3000], '\n')
print('mean over skycells'); S = {}
for k in ('star', 'g60'):
    for v in res[sc][k]:
        if v == 'single': print(k, 'single exposure', np.mean([r[k][v] for r in res.values()]).round(4)); continue
        rms = np.array([r[k][v]['rms'] for r in res.values()]); nz = np.array([r[k][v]['noise'] / r[k]['stack 3x3']['noise'] for r in res.values()])
        line = {}
        for q in BINS + ['shuffled']:
            a = np.concatenate(pairs[k, v, q]); bs = [rng.choice(a, len(a)).mean() for _ in range(300)]; line[str(q)] = (np.sign(a.mean()) * abs(a.mean()) ** .5 * 100, np.std(bs) / (2 * abs(a.mean()) ** .5) * 100, len(a))
        S[f'{k}|{v}'] = dict(rms=rms.tolist(), noise=nz.tolist(), shared=line)
        print(f'{k:5s}{v:11s} rms {100*rms.mean():.2f}% {np.round(100*rms,2)} noise/stack {nz.mean():.3f} {nz.round(3)} shared', {a: '%.2f+-%.2f (%d)' % b for a, b in line.items()})
json.dump(dict(res=res, S=S), open('res.json', 'w'), default=float)
