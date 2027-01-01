"""ana.py DIR: neighbor bias of the forced Pan-STARRS GAaP fluxes, from zero-flux fakes and from real sources against Legacy z and HSC i."""
import sys, json, glob, numpy as np, pandas as pd
from astropy.io import fits
from scipy.spatial import cKDTree
d = sys.argv[1]; rng = np.random.default_rng(1); NB = 300; res = {}
K, R = [], []
for f in sorted(glob.glob(d + '/fake_*')):
    s = f.split('fake_')[1][:-8]; r = pd.read_parquet(f'{d}/real_{s}.parquet'); k = pd.read_parquet(f)
    j = k.nb.where(k.nb >= 0, 0).values; k['nmr'] = np.where(k.nb >= 0, r.mr.values[j], np.nan); k['npt'] = r.pt.values[j]; k['nre'] = r.re.values[j]
    for c in ('L_flux_r', 'L_flux_z'): k[c] = r[c].values[k.src]
    ac = json.load(open(f'{d}/meta_{s}.json'))['apcorr']
    for a in (k, r): a['cell'] = s; a['ac_i'], a['ac_z'] = ac; a['blk'] = [f'{s}_{int(u//700)}_{int(v//700)}' for u, v in zip(a.x, a.y)]
    dd = np.where(r.dom >= 0, np.hypot(r.x - r.x.values[r.dom.clip(0).astype(int)], r.y - r.y.values[r.dom.clip(0).astype(int)]) * .25, np.nan); r['sep'] = dd; r['npt'] = r.pt.values[r.dom.clip(0).astype(int)]
    r['farmr'] = np.where(r.far >= 0, r.mr.values[r.far.clip(0).astype(int)], np.nan)
    K.append(k); R.append(r)
K, R = pd.concat(K, ignore_index=True), pd.concat(R, ignore_index=True)
# deep HSC i
h = fits.open('/Users/cm280186/data/public/clauds-hsc/ELAIS-N1_6bands-SExtractor-Lephare.fits', memmap=True)[1].data
hr, hd = np.array(h['RA'], float), np.array(h['DEC'], float); c0 = np.cos(np.radians(55)); m = np.array(h['MAG_APER_2s_i'], float) < 26
hT = cKDTree(np.c_[hr[m] * c0, hd[m]]); q, j = hT.query(np.c_[R.L_ra * c0, R.L_dec]); R['H_i'] = np.where(q < .6 / 3600, 10 ** (-.4 * (np.array(h['MAG_APER_2s_i'], float)[m][j] - 22.5)), np.nan)
# expected GAaP flux of a source: Legacy flux times a factor in size, from isolated sources (nbr < 1%)
for a in (R, K): a['E_z'] = a.L_flux_z.clip(1e-3); a['E_i'] = np.sqrt(a.L_flux_z.clip(1e-3) * a.L_flux_r)
sb = np.r_[0, .1, 1, 1.5, 2, 2.5, 3, 4, 5, 7, 10, 99]
for b in 'iz':
    R['ok_' + b] = (R[f'fm_{b}'] < .25) & ~R[f'bad_{b}']; K['ok_' + b] = (K[f'fm_{b}'] < .25) & ~K[f'bad_{b}']
    iso = R['ok_' + b] & (R[f'nbr_{b}'].abs() < .01 * R['E_' + b]) & R.mr.between(20, 23)
    for a in (R, K):
        g = np.digitize(a.re, sb); gi = np.digitize(R.re[iso], sb)
        fac = {u: R.loc[iso, f'gaap_{b}'][gi == u].sum() / R.loc[iso, 'E_' + b][gi == u].sum() if (gi == u).sum() > 20 else np.nan for u in range(1, len(sb))}
        a['F_' + b] = a['E_' + b] * pd.Series(g).map(fac).values
    R['c_' + b], K['c_' + b] = R[f'nbr_{b}'] / R['F_' + b], K[f'nbr_{b}'] / K['F_' + b]
    K['ff_' + b] = K[f's0_{b}'] * K['ac_' + b] / (K['E_' + b] * K[f'tt_{b}'])
    R['ff_' + b] = R[f's0_{b}'] * R['ac_' + b] / (R[f'flux_{b}'].clip(1e-30) * R[f'tt_{b}'])
for b in 'iz':
    K['fm_ff_' + b] = K[f's0_{b}'] * K['ac_' + b] / ((K['E_' + b] + K['flux_' + b]).clip(1e-30) * K[f'tt_{b}'])
def boot(df, fn):
    bl = df.blk.unique(); ix = {u: np.flatnonzero(df.blk.values == u) for u in bl}; v = []
    for _ in range(NB): v.append(fn(df.iloc[np.concatenate([ix[u] for u in rng.choice(bl, len(bl))])]))
    return float(fn(df)), float(np.nanstd(v))
say = lambda *a: print(*a, flush=True)
for b in 'iz':
    say(f'\n== {b}: fakes'); k = K[K['ok_' + b]]; x = k[k.near == 0]
    say('control mean flux [nMgy], in sigma', boot(x, lambda t: t[f'gaap_{b}'].clip(-5 * t[f'err_{b}'], 5 * t[f'err_{b}']).mean()), (x[f'gaap_{b}'] / x[f'err_{b}']).median().round(3))
    k = k[k.near == 1]
    kap = lambda t: t[f'gaap_{b}'].sum() / t[f'nbr_{b}'].sum()
    med = lambda t: np.median(t[f'gaap_{b}'] / t[f'nbr_{b}'])
    for nm, t in (('stars', True), ('galaxies', False)):
        for lo, hi in ((1.2, 2), (2, 3), (3, 4), (4, 6), (6, 12)):
            z = k[(k.npt == t) & k.sep.between(lo, hi) & (k[f'nbr_{b}'] > 3 * k[f'err_{b}']) & (k.nmr > 17)]
            if len(z) > 25: res[f'kappa_{b}_{nm}_{lo}_{hi}'] = (*boot(z, kap), *boot(z, med), len(z)); say(nm, lo, hi, 'n', len(z), 'kappa sum-ratio %.3f +- %.3f, median %.3f +- %.3f' % res[f'kappa_{b}_{nm}_{lo}_{hi}'][:4])
    say('fakes: bias as a fraction of the real target flux, r 21-23.5, by neighbor light over target flux')
    for flag in (0, 1, 2):
        kk = k[k.mr.between(21, 23.5) & (k['F_' + b] > 0) & ((k['ff_' + b] < .25) if flag == 1 else (k['fm_ff_' + b] < .25) if flag == 2 else True)]
        for lo, hi in ((.01, .05), (.05, .15), (.15, .3), (.3, .6), (.6, 1.5), (1.5, 10)):
            z = kk[kk['c_' + b].between(lo, hi)]
            if len(z) > 25: w = boot(z, lambda t: t[f'gaap_{b}'].sum() / t['F_' + b].sum()); res[f'fake_{b}_{("all", "cuttrue", "cut")[flag]}_{lo}_{hi}'] = (*w, len(z)); say(('no cut             ', 'cut on true flux   ', 'cut on measured flux')[flag], f'c {lo}-{hi} n {len(z)} bias {w[0]:+.3f} +- {w[1]:.3f}')
    say('unmodeled bright neighbor outside the stamp')
    k2 = K[K['ok_' + b] & (K.near == 2) & (K['F_' + b] > 0) & K.mr.between(21, 23.5)]
    for lo, hi in ((10, 16), (16, 18), (18, 19), (19, 20), (20, 21.5)):
        for a0, a1 in ((3.5, 5), (5, 7), (7, 10)):
            z = k2[k2.nmr.between(lo, hi) & k2.sep.between(a0, a1)]
            if len(z) > 25:
                w = boot(z, lambda t: t[f'gaap_{b}'].sum() / t['F_' + b].sum()); w1 = boot(z, lambda t: np.median(t[f'gaap_{b}'])); rq = rr0 = R[R['ok_' + b] & R.mr.between(21, 23.5)]; nr = ((rq.far >= 0) & rq.fsep.between(a0, a1) & rq.farmr.between(lo, hi)).mean()
                res[f'far_{b}_{lo}_{hi}_{a0}_{a1}'] = (*w, *w1, len(z), nr); say(f'neighbor r {lo}-{hi} at {a0}-{a1} arcsec n {len(z)} bias {w[0]:+.3f} +- {w[1]:.3f}, median flux {w1[0]:+.3f} +- {w1[1]:.3f} nMgy; {nr:.2%} of real sources')
    say(f'== {b}: real sources, r 21-23.5, flux over expectation minus isolated')
    rr = R[R['ok_' + b] & R.mr.between(21, 23.5) & (R['F_' + b] > 0)]
    for flag in (0, 1):
        q = rr if not flag else rr[~(rr['ff_' + b] > .25)]
        for lo, hi in ((-.01, .01), (.01, .05), (.05, .15), (.15, .3), (.3, .6), (.6, 1.5), (1.5, 10)):
            z = q[q['c_' + b].between(lo, hi)]
            if len(z) > 25:
                w = boot(z, lambda t: t[f'gaap_{b}'].sum() / t['F_' + b].sum() - 1); res[f'real_{b}_{"cut" if flag else "all"}_{lo}_{hi}'] = (*w, len(z), len(z) / len(rr))
                e = ''
                if b == 'i':
                    zz = z[z.H_i > 0]; r0 = rr[rr['c_i'].abs().lt(.01) & (rr.H_i > 0)]; u = lambda t: (t.gaap_i.sum() / t.H_i.sum()) / (r0.gaap_i.sum() / r0.H_i.sum()) - 1; w2 = boot(zz, u); e = f' | against HSC i {w2[0]:+.3f} +- {w2[1]:.3f}'; res[f'hsc_{"cut" if flag else "all"}_{lo}_{hi}'] = (*w2, len(zz))
                say('fracflux cut' if flag else 'no cut      ', f'c {lo}-{hi} n {len(z)} ({len(z)/len(rr):.1%}) bias {w[0]:+.3f} +- {w[1]:.3f}{e}')
json.dump(res, open(d + '/ana.json', 'w'), indent=0); K.to_parquet(d + '/K.pq'); R.to_parquet(d + '/R.pq')
