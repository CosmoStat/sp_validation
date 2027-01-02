"""fake.py SKYCELL [FITSDIR] [OUTDIR]: forced Pan-STARRS i and z fluxes of real sources and of zero-flux fakes beside their neighbors.

Uses the functions of ps1_tractor_jax.py.  Extra output per source and band: nbr = neighbor light taken out of the GAaP
aperture (same unit as the GAaP flux), s0 and tt from which fracflux follows for any assumed target flux.
Fakes are targets only; no other source sees them, and they are added after the PSF is built.
"""
import sys, os, json, time, numpy as np, pandas as pd
from pathlib import Path
H0 = Path(__file__).resolve().parent
sys.path.insert(0, str(H0 / '../run23/repo/ps1_forced_photometry'))
import ps1_tractor_jax as P
from ps1_tractor_jax import jax, jnp, jaxfit, scenes, cKDTree, WCS, ensure_hankel_table
s = sys.argv[1]; FD = Path(sys.argv[2] if len(sys.argv) > 2 else H0 / 'fits') / s; OD = Path(sys.argv[3] if len(sys.argv) > 3 else H0 / 'out')
B = 'iz'; rng = np.random.default_rng(int(s.replace('.', ''))); t00 = time.time(); SKY = True; NP = int(os.environ.get('PSF_PIX', 21))

L = pd.read_csv(H0 / f'legacy_{s}.csv'); t = L.type.str.strip()
re = np.clip(L.shape_r.fillna(.3) / .25, .05, 60).values.astype('f4')
ns = np.where(t == 'DEV', 4., np.where(t == 'SER', np.clip(L.sersic.fillna(1.), .5, 6), 1.)).astype('f4')
pt = t.isin(['PSF', 'DUP']).values
mr = (22.5 - 2.5 * np.log10(np.maximum(L.flux_r, 1e-12))).values.astype('f4')
gaia = L.gaia_phot_g_mean_mag.fillna(0).values
star = pt & (((gaia > 15) & (gaia < 19.5)) | ((mr > 15.5) & (mr < 19.5)))
g1, g2 = -L.shape_e1.fillna(0).values.astype('f4'), -L.shape_e2.fillna(0).values.astype('f4')  # sky angles to pixel axes: x runs west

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
    order = np.where(np.arange(len(x)) < nreal, mr, 99.).astype('f4')
    out = {}; m = len(x)
    for sc in scenes.build_scenes(img, ivar, x, y, order, S, targets=targets, margin=2., kmax=P.PS1_K_BUCKETS[-1]):
        act = sc['active'].copy(); act[:, 1:] &= sc['nbr'][:, 1:] < nreal
        ee = np.minimum(np.hypot(g1, g2), .85); th, p = P.build_theta_from_seed(sc, re * np.sqrt((1 - ee) / (1 + ee)), ns, g1, g2, pt)  # circularized radius; S_, K = sc['S'], sc['K']; F = jaxfit.fft_size(S_); N = len(act); C = 32 if S_ > 40 or K > 8 else 128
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

R = fit(x, y, re, ns, pt, mr, g1, g2, np.arange(n), n); print('real done', f'{time.time()-t00:.0f}s', flush=True)
R = pd.concat([L.add_prefix('L_'), R], axis=1); R['x'], R['y'], R['mr'], R['re'], R['pt'] = x, y, mr, re, pt
OD.mkdir(exist_ok=True, parents=True); R.to_parquet(OD / f'real_{s}.parquet')

# Fakes: the real target turned about its dominant neighbor, by 180 degrees or the next free angle; at least 1.2 arcsec from every other source.
rows = []
for i in np.flatnonzero((R.dom >= 0) & (mr > 20)):
    j = int(R.dom[i]); dx, dy = x[i] - x[j], y[i] - y[j]
    for a in np.radians([180, 90, 270, 135, 225, 45, 315]):
        u, v = x[j] + dx * np.cos(a) - dy * np.sin(a), y[j] + dx * np.sin(a) + dy * np.cos(a)
        if not (12 < u < Ww - 12 and 12 < v < Hh - 12): continue
        if all(q == j for q in tree.query_ball_point([u, v], 4.8)): rows.append((u, v, i, j, np.hypot(dx, dy) * .25, 1)); break
# near = 2: a source at least 2 mag brighter than the target, outside the target's stamp (so never modeled) but within 10 arcsec.
Sz = P.ps1_stamp_size(mr, re); far = np.full(n, -1); fsep = np.full(n, np.nan)
for i in np.flatnonzero(mr > 20):
    nb = [j for j in tree.query_ball_point([x[i], y[i]], 40) if mr[j] < mr[i] - 2 and max(abs(x[i] - x[j]), abs(y[i] - y[j])) > Sz[i] / 2 + 2]
    if not nb: continue
    ds = np.hypot(x[nb] - x[i], y[nb] - y[i]); j = nb[int(np.argmin(mr[nb] + 5 * np.log10(ds)))]; far[i] = j; fsep[i] = np.hypot(x[j] - x[i], y[j] - y[i]) * .25
    dx, dy = x[i] - x[j], y[i] - y[j]
    for a in np.radians([180, 90, 270]):
        u, v = x[j] + dx * np.cos(a) - dy * np.sin(a), y[j] + dx * np.sin(a) + dy * np.cos(a)
        if 12 < u < Ww - 12 and 12 < v < Hh - 12 and tree.query([u, v])[0] > 8: rows.append((u, v, i, j, fsep[i], 2)); break
R['far'], R['fsep'] = far, fsep; R.to_parquet(OD / f'real_{s}.parquet')
z = np.c_[rng.uniform(12, Ww - 12, 30000), rng.uniform(12, Hh - 12, 30000)]; z = z[tree.query(z)[0] > 16][:2500]
draw = rng.choice(np.flatnonzero(mr > 20), len(z))
rows += [(u, v, i, -1, np.nan, 0) for (u, v), i in zip(z, draw)]
K = pd.DataFrame(rows, columns='x y src nb sep near'.split()); q = K.src.values; c = lambda a, b: np.r_[a, b]
M = fit(c(x, K.x), c(y, K.y), c(re, re[q]), c(ns, ns[q]), c(pt, pt[q]), c(mr, mr[q]), c(g1, g1[q]), c(g2, g2[q]), np.arange(n, n + len(K)), n)
K = pd.concat([K, M], axis=1); K['ra'], K['dec'] = W.pixel_to_world_values(K.x - P.STACK_OFFSET_PIX[0], K.y - P.STACK_OFFSET_PIX[1]); K['mr'], K['re'] = mr[q], re[q]
K.to_parquet(OD / f'fake_{s}.parquet'); json.dump(dict(apcorr=list(map(float, ac)), fwhm=list(map(float, fw)), n=n, fakes=len(K)), open(OD / f'meta_{s}.json', 'w'))
print('fakes', K.near.value_counts().to_dict(), f'{time.time()-t00:.0f}s', flush=True)
