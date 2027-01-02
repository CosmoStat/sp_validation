"""fake28.py SKYCELL [FITSDIR] [OUTDIR]: the sources and fakes of run 27, fitted after bright sources (r < LIM) are taken out of the image."""
import sys, os, json, time, numpy as np, pandas as pd
from pathlib import Path
H0 = Path(__file__).resolve().parent
sys.path.insert(0, str(H0 / '../run23/repo/ps1_forced_photometry'))
import ps1_tractor_jax as P
from ps1_tractor_jax import jax, jnp, jaxfit, scenes, cKDTree, WCS, ensure_hankel_table
s = sys.argv[1]; FD = Path(sys.argv[2] if len(sys.argv) > 2 else H0 / '../run27/fits') / s; OD = Path(sys.argv[3] if len(sys.argv) > 3 else H0 / 'out')
B = 'iz'; rng = np.random.default_rng(int(s.replace('.', ''))); t00 = time.time(); SKY = True; NP = int(os.environ.get('PSF_PIX', 21))

L = pd.read_csv(H0 / f'../run27/legacy_{s}.csv'); t = L.type.str.strip()
re = np.clip(L.shape_r.fillna(.3) / .25, .05, 60).values.astype('f4')
ns = np.where(t == 'DEV', 4., np.where(t == 'SER', np.clip(L.sersic.fillna(1.), .5, 6), 1.)).astype('f4')
pt = t.isin(['PSF', 'DUP']).values
mr = (22.5 - 2.5 * np.log10(np.maximum(L.flux_r, 1e-12))).values.astype('f4')
gaia = L.gaia_phot_g_mean_mag.fillna(0).values
star = pt & (((gaia > 15) & (gaia < 19.5)) | ((mr > 15.5) & (mr < 19.5)))
SG = float(os.environ.get('SIGN', -1)); g1, g2 = SG * L.shape_e1.fillna(0).values.astype('f4'), SG * L.shape_e2.fillna(0).values.astype('f4')  # pixel x runs west: sky angles change sign

ims, ivs = [], []
for b in B:
    f = FD / f'rings.v3.skycell.{s}.stk.{b}.unconv'
    im, iv, h, _ = P.load_ps1_band(Path(f'{f}.fits'), Path(f'{f}.wt.fits'), Path(f'{f}.mask.fits')); ims.append(im); ivs.append(iv)
    if b == 'i': W = WCS(h)
Hh, Ww = ims[0].shape
x, y = W.world_to_pixel_values(L.ra.values, L.dec.values); x = x + P.STACK_OFFSET_PIX[0]; y = y + P.STACK_OFFSET_PIX[1]
k = np.isfinite(x) & np.isfinite(y) & (x > 12) & (x < Ww - 12) & (y > 12) & (y < Hh - 12)
L = L[k].reset_index(drop=True); x, y, re, ns, pt, mr, star, g1, g2 = (a[k] for a in (x, y, re, ns, pt, mr, star, g1, g2)); n = len(x)
tree = cKDTree(np.c_[x, y]); iso = tree.query(np.c_[x, y], k=2)[0][:, 1] > 16
sel = star & iso
if sel.sum() < 20: sel = pt & (mr > 15.5) & (mr < 19.5) & iso
xs, ys = x[sel], y[sel]
if len(xs) < 25: xs, ys = P.find_stack_stars(ims[0], ivs[0], max_stars=250)
psf, fw, ac = [], [], []
for im, iv in zip(ims, ivs):
    p, f, _ = P.build_psf_grid(im, iv, xs, ys, P=NP, grid_n=3); psf.append(p); fw.append(f); ac.append(P.measure_ap_corr(im, iv, p[4], xs, ys))
psf = np.stack(psf, 1); img = np.stack(ims); ivar = np.stack(ivs); del ims, ivs
print(s, 'sources', n, 'psf stars', len(xs), 'fwhm', np.round(fw, 3), 'apcorr', np.round(ac, 4), f'{time.time()-t00:.0f}s', flush=True)
sigp = np.array(fw) / 2.35482
LIM = float(os.environ.get('LIM', 20)); from clean import clean
cx, cy, cm, cr, c1, c2, cp = x, y, mr, re, g1, g2, pt
if os.environ.get('INJ'):   # point sources of known flux at the fakes beside bright neighbors, added before the cleaning and masked in it like cataloged ones
    from scipy.ndimage import shift
    k_ = pd.read_parquet('../run27/out/K.pq'); k_ = k_[(k_.cell.astype(str) == s) & (k_.near == 2) & k_.mr.between(21, 23.5)]; h_ = NP // 2
    for b in range(2):
        for u, v, F in zip(k_.x, k_.y, k_[f'F_{B[b]}']):
            if not F > 0: continue
            a_, b_ = int(round(v)), int(round(u))
            img[b, a_ - h_:a_ + h_ + 1, b_ - h_:b_ + h_ + 1] += (F / ac[b] * shift(psf[4, b], (v - a_, u - b_), order=3) * (ivar[b, a_ - h_:a_ + h_ + 1, b_ - h_:b_ + h_ + 1] > 0)) if h_ <= a_ < Hh - h_ and h_ <= b_ < Ww - h_ else 0
    if os.environ['INJ'] == '2': q_ = len(k_); cx, cy, cm, cr, c1, c2, cp = (np.r_[a, b] for a, b in ((x, k_.x), (y, k_.y), (mr, k_.mr), (re, np.full(q_, .5)), (g1, np.zeros(q_)), (g2, np.zeros(q_)), (pt, np.ones(q_, bool))))
for b in range(2 if LIM > 0 else 0): img[b], ivar[b], tot = clean(img[b], ivar[b], cx, cy, cm, cr, c1, c2, cp, LIM, sigp[b] / P.PIXEL_SCALE)
print('cleaned', (mr < LIM).sum(), f'{time.time()-t00:.0f}s', flush=True)
if os.environ.get('SAVE'): np.savez_compressed(OD / f'img_{s}.npz', img=img[0, 2000:3200, 2000:3200], x=x, y=y, mr=mr)
gone = mr < LIM

def one(theta, x0, y0, point, active, ps, d, w, sigw, kx, ky, tbl, S, F):
    pk = jaxfit.psf_to_k(ps, F)
    o = jaxfit._final(theta, x0, y0, point, active, pk, d.reshape(d.shape[0], -1), w.reshape(w.shape[0], -1), kx, ky, tbl, S, F, SKY)
    T = jax.vmap(lambda th, a, b, p: jaxfit._template_one(th, a, b, p, pk, kx, ky, tbl, S, F))(theta, x0, y0, point) * active[:, None, None, None]
    p0 = jaxfit._template_one(theta[0], x0[0], y0[0], True, pk, kx, ky, tbl, S, F)
    f = o['nbr_flux']; tg = f[:, 0][:, None, None] * T[0]
    clean = jnp.where(w > 0, d - (o['model'] - tg), tg)
    yy = jnp.arange(S, dtype=jnp.float32)[:, None]; xx = jnp.arange(S, dtype=jnp.float32)[None]
    G = jnp.exp(-.5 * ((xx - x0[0]) ** 2 + (yy - y0[0]) ** 2)[None] / sigw[:, None, None] ** 2)
    nm = jnp.maximum(jnp.sum(G * p0, (-2, -1)), 1e-12)
    ck = jnp.einsum('bij,kbij->bk', G, T) * f / nm[:, None]
    t0 = jnp.maximum(T[0], 0.); oth = jnp.einsum('bk,kbij->bij', f.at[:, 0].set(0.), T)
    return dict(flux=f[:, 0], gaap=jnp.sum(G * clean, (-2, -1)) / nm, gvar=jnp.sum(jnp.where(w > 0, G * G / jnp.maximum(w, 1e-30), 0.), (-2, -1)) / nm ** 2,
                self=ck[:, 0], ck=ck.at[:, 0].set(0.), s0=jnp.sum(t0 * oth, (-2, -1)), tt=jnp.sum(t0 * t0, (-2, -1)), fm=o['fracmasked'], rchisq=o['rchisq'], skyl=o['sky'])
fns = {}
def fit(x, y, re, ns, pt, mr, g1, g2, targets, nreal):
    """Fluxes of `targets`; sources with index >= nreal are never used as neighbors."""
    sa = P.gaap_aperture(re); sw2 = sa[:, None] ** 2 - sigp[None] ** 2
    sw = (np.sqrt(np.maximum(sw2, P.GAAP_MIN_SIGW ** 2)) / P.PIXEL_SCALE).astype('f4')
    S = np.maximum(P.ps1_stamp_size(mr, re), int(os.environ.get('STAMP_MIN', 24))); cell = P.cell_index_grid(x, y, (Hh, Ww), 3)
    order = np.where((np.arange(len(x)) < nreal) & ~np.r_[gone, np.zeros(len(x) - nreal, bool)], mr, 99.).astype('f4')
    out = {}; m = len(x)
    for sc in scenes.build_scenes(img, ivar, x, y, order, S, targets=targets, margin=2., kmax=P.PS1_K_BUCKETS[-1]):
        act = sc['active'].copy(); act[:, 1:] &= (sc['nbr'][:, 1:] < nreal) & ~np.r_[gone, np.zeros(len(x) - nreal, bool)][sc['nbr'][:, 1:]]
        ee = np.minimum(np.hypot(g1, g2), .85); rc = re * np.sqrt((1 - ee) / (1 + ee)) if os.environ.get('CIRC', '1') == '1' else re
        th, p = P.build_theta_from_seed(sc, rc, ns, g1, g2, pt); S_, K = sc['S'], sc['K']; F = jaxfit.fft_size(S_); N = len(act); C = 32 if S_ > 40 or K > 8 else 128
        if (S_, K) not in fns:
            kx, ky = jaxfit.kgrid(F); tb = jnp.asarray(ensure_hankel_table()['s_hat'], jnp.float32)
            fns[S_, K] = jax.jit(jax.vmap(lambda *a, kx=kx, ky=ky, tb=tb, S_=S_, F=F: one(*a, kx, ky, tb, S_, F)))
        for i in range(0, N, C):
            j = np.minimum(np.arange(i, i + C), N - 1); q = min(C, N - i); I = sc['idx'][j]
            o = fns[S_, K](*(jnp.asarray(a) for a in (th[j], sc['x0'][j], sc['y0'][j], p[j], act[j], psf[cell[I]].astype('f4'), sc['data'][j].astype('f4'), sc['ivar'][j].astype('f4'), sw[I])))
            o = {a: np.asarray(v)[:q] for a, v in o.items()}; ck = o.pop('ck'); o['nbr'] = ck.sum(2)
            dom = np.argmax(np.abs(ck[:, 0]), 1); o['dom'] = np.where(np.abs(ck[:, 0]).max(1) > 0, sc['nbr'][j[:q], dom], -1)
            o['dfrac'] = ck[np.arange(q), 0, dom]
            for a, v in o.items(): out.setdefault(a, np.full((m,) + v.shape[1:], np.nan, 'f8'))[I[:q]] = v
    r = pd.DataFrame(dict(dom=out['dom'], domc=out['dfrac'] * ac[0], sigma_a=sa))
    for b in range(2):
        for a in ('flux', 'gaap', 'self', 'nbr'): r[f'{a}_{B[b]}'] = out[a][:, b] * ac[b]
        r[f'err_{B[b]}'] = np.sqrt(out['gvar'][:, b]) * ac[b]; r[f'bad_{B[b]}'] = sw2[:, b] < P.GAAP_MIN_SIGW ** 2
        for a in ('s0', 'tt', 'fm', 'rchisq', 'skyl'): r[f'{a}_{B[b]}'] = out[a][:, b]
    return r.iloc[targets].reset_index(drop=True)


OLD = H0 / '../run27/out'; r0 = pd.read_parquet(OLD / f'real_{s}.parquet'); assert len(r0) == n and np.allclose(r0.x, x)
OD.mkdir(exist_ok=True, parents=True)
R = fit(x, y, re, ns, pt, mr, g1, g2, np.flatnonzero(~gone), n); R.index = np.flatnonzero(~gone); R.reindex(np.arange(n)).to_parquet(OD / f'real_{s}.parquet')
print('real done', f'{time.time()-t00:.0f}s', flush=True)
K = pd.read_parquet(OLD / f'fake_{s}.parquet'); q = K.src.values; c = lambda a, b: np.r_[a, b]
M = fit(c(x, K.x), c(y, K.y), c(re, re[q]), c(ns, ns[q]), c(pt, pt[q]), c(mr, mr[q]), c(g1, g1[q]), c(g2, g2[q]), np.arange(n, n + len(K)), n)
M.to_parquet(OD / f'fake_{s}.parquet'); print('fakes done', f'{time.time()-t00:.0f}s', flush=True)
