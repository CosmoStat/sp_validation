"""measure.py SKYCELL BAND: pipeline GAaP flux over wide-aperture flux for isolated Gaia stars on one PS1 stack."""
import ast, os, sys, glob
import numpy as np, pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import shift as nd_shift, zoom as nd_zoom
from scipy.spatial import cKDTree

SRC = os.path.expanduser('~/nibi_mirror/project/6001537/cmurray/panstarrs_forced_phot/code/ps1_tractor_jax.py')
WANT = {'linearize_ps1_asinh', 'subtract_sky_mesh', 'measure_psf_fwhm', 'build_psf_grid', 'measure_ap_corr',
        'cell_index_grid', 'gaap_aperture'}
CONST = {'ASINH_A', 'PIXEL_SCALE', 'GAAP_MIN_AP', 'GAAP_AP_RANGE', 'GAAP_MIN_SIGW', 'SIGMA_PSF_UNIONS_R', 'GAAP_A_SCALE'}
tree = ast.parse(open(SRC).read())
keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in WANT)
        or (isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') in CONST)]
exec(compile(ast.Module(keep, []), SRC, 'exec'))

sc, b = sys.argv[1:3]
use_wt = len(sys.argv) > 3 and sys.argv[3] == 'wt'
D = os.path.expanduser('~/data/public/ps1/dr2-stacks/skycell-2192.005/') if sc == '2192.005' else 'fits/'
fn = lambda e: f'{D}rings.v3.skycell.{sc}.stk.{b}.unconv{e}.fits'


def lin(path):
    with fits.open(path, memmap=False) as h:
        hdr, raw = h[1].header, h[1].data
    out = np.empty(raw.shape, np.float32)
    for j in range(0, raw.shape[0], 512):
        out[j:j + 512] = linearize_ps1_asinh(raw[j:j + 512], hdr)
    return out, hdr


img, hdr = lin(fn(''))
zp, expt = float(hdr.get('FPA.ZP', 25.)), float(hdr['EXPTIME'])
scale = 10 ** (-0.4 * (zp + 2.5 * np.log10(expt) - 22.5))
with fits.open(fn('.mask'), memmap=False) as h:
    good = (h[1].data == 0) & np.isfinite(img)
img = np.where(good, img * np.float32(scale), 0).astype(np.float32)
img = subtract_sky_mesh(img, good)
img[~good] = 0
if use_wt:
    var, _ = lin(fn('.wt'))
    good &= var > 0
    iv = np.where(good, 1 / np.maximum(var * scale ** 2, 1e-30), 0).astype(np.float32)
    del var
else:
    iv = good.astype(np.float32)
hi = img > 5e5
iv[hi] = 0
img[hi] = 0
H, W = img.shape

g = pd.read_csv(f'gaia/{sc}.csv')
dt = 2012.5 - 2016.
g['ra1'] = g.ra + g.pmra.fillna(0) * dt / 3.6e6 / np.cos(np.radians(g.dec))
g['dec1'] = g.dec + g.pmdec.fillna(0) * dt / 3.6e6
x, y = WCS(hdr).world_to_pixel_values(g.ra1.values, g.dec1.values)
nn = cKDTree(np.c_[x, y]).query(np.c_[x, y], k=2)[0][:, 1]
g['x'], g['y'], g['nn'] = x, y, nn
s = g[(g.x > 45) & (g.x < W - 45) & (g.y > 45) & (g.y < H - 45) & (g.phot_g_mean_mag > 15) & (g.phot_g_mean_mag < 19.5)
      & (g.nn > 16)].reset_index(drop=True)
rng = np.random.default_rng(1)
s['half'] = rng.integers(0, 2, len(s))

xs, ys = s.x.values, s.y.values
grids = {n: build_psf_grid(img, iv, xs, ys, 21, n) for n in (3, 1, 6)}
fwhm = grids[3][1]
hold = [build_psf_grid(img, iv, xs[s.half == 1 - h], ys[s.half == 1 - h], 21, 3)[0] for h in (0, 1)]
ac = measure_ap_corr(img, iv, grids[3][0][4], xs, ys)
sp = fwhm / 2.35482

RE = {'star': 0.0, 'g35': 0.35, 'g60': 0.60}
wid = {}
for k, re in RE.items():
    sa = float(gaap_aperture(np.array([re / PIXEL_SCALE]))[0])
    sw2 = max(sa ** 2 - sp ** 2, GAAP_MIN_SIGW ** 2)
    wid[k] = np.sqrt(sw2 + (re / 1.1774) ** 2) / PIXEL_SCALE

R = 34
yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
rows = []
for t in s.itertuples():
    ix, iy = int(round(t.x)), int(round(t.y))
    c = img[iy - R:iy + R + 1, ix - R:ix + R + 1].astype(float)
    v = iv[iy - R:iy + R + 1, ix - R:ix + R + 1]
    cx, cy = t.x - ix, t.y - iy
    for _ in range(4):
        w = np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / 2.2 ** 2) * np.maximum(c, 0)
        cx, cy = (w * xx).sum() / w.sum(), (w * yy).sum() / w.sum()
    r2 = (xx - cx) ** 2 + (yy - cy) ** 2
    ann = (r2 > 26 ** 2) & (r2 < 34 ** 2) & (v > 0)
    row = dict(ra=t.ra, dec=t.dec, x=t.x, y=t.y, G=t.phot_g_mean_mag, bprp=t.bp_rp, ruwe=t.ruwe, half=t.half,
               dx=cx - t.x + ix, dy=cy - t.y + iy, off=np.hypot(cx - t.x + ix, cy - t.y + iy) * PIXEL_SCALE,
               bad=int((v[r2 < 16 ** 2] <= 0).sum()), cell=0, fwhm=fwhm, ac=ac)
    if ann.sum() < 300 or row['bad'] > 0:
        continue
    d = c - np.median(c[ann])
    row['skyrms'] = 1.4826 * np.median(abs(d[ann]))
    for rad in (8, 12, 16, 24):
        row[f'w{rad}'] = (d * np.clip(rad + .5 - np.sqrt(r2), 0, 1)).sum()
    hs = (38 if t.phot_g_mean_mag < 17.5 else 26)
    hs = min(hs, R)
    st = slice(R - hs, R + hs + 1)
    wm = np.exp(-0.5 * r2 / 2.5 ** 2) * d
    row['m2'] = (wm * r2).sum() / wm.sum()
    for n, (cube, _, _) in list(grids.items()) + [('h', (hold[t.half], 0, 0))]:
        gn = 3 if n == 'h' else n
        ci = int(cell_index_grid(np.array([t.x]), np.array([t.y]), (H, W), gn)[0])
        if n == 3:
            row['cell'] = ci
        p = np.zeros_like(c)
        p[R - 10:R + 11, R - 10:R + 11] = cube[ci]
        p = nd_shift(p, (cy, cx), order=3)
        A = np.c_[p[st, st].ravel(), np.ones(p[st, st].size)]
        q = v[st, st].ravel()
        sol = np.linalg.solve((A * q[:, None]).T @ A, (A * q[:, None]).T @ c[st, st].ravel())
        row[f'psf_{n}'] = sol[0]
        for k, sig in wid.items():
            ww = np.exp(-0.5 * r2[st, st] / sig ** 2)
            row[f'{k}_{n}'] = (ww * (c[st, st] - sol[1])).sum() / (ww * p[st, st]).sum()
        # the pipeline measures at the catalogue position, not at the centroid
        ex, ey = t.x - ix, t.y - iy
        e2 = (xx - ex) ** 2 + (yy - ey) ** 2
        p = np.zeros_like(c)
        p[R - 10:R + 11, R - 10:R + 11] = cube[ci]
        p = nd_shift(p, (ey, ex), order=3)
        A = np.c_[p[st, st].ravel(), np.ones(p[st, st].size)]
        sol = np.linalg.solve((A * q[:, None]).T @ A, (A * q[:, None]).T @ c[st, st].ravel())
        row[f'Cpsf_{n}'] = sol[0]
        for k, sig in wid.items():
            ww = np.exp(-0.5 * e2[st, st] / sig ** 2)
            row[f'C{k}_{n}'] = (ww * (c[st, st] - sol[1])).sum() / (ww * p[st, st]).sum()
    rows.append(row)
o = pd.DataFrame(rows)
nf = fn('.num')
if os.path.exists(nf):
    with fits.open(nf, memmap=False) as h:
        num = h[1].data
        o['num'] = num[o.y.round().astype(int), o.x.round().astype(int)]
os.makedirs('out', exist_ok=True)
o.to_parquet(f'out/{sc}_{b}{"_wt" if use_wt else ""}.parquet')
q = o[(o.G < 18.5)]
r = np.log(q.star_3 / q.w12)
print(sc, b, 'psf stars', grids[3][2], 'test', len(q), 'fwhm %.2f ac %.3f' % (fwhm, ac), 'rms(ln gaap/wide) %.4f' % (1.4826 * np.median(abs(r - np.median(r)))),
      'med %.3f' % np.median(r), flush=True)
