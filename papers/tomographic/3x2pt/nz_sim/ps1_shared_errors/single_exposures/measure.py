"""meas.py SKYCELL: pipeline GAaP fluxes of Gaia stars and blank positions on the PS1 i stack and on every single exposure (warp)."""
import ast, glob, os, sys, numpy as np, pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import shift as nd_shift, zoom as nd_zoom
from scipy.spatial import cKDTree
SRC = os.path.expanduser('~/nibi_mirror/project/6001537/cmurray/panstarrs_forced_phot/code/ps1_tractor_jax.py')
WANT = {'linearize_ps1_asinh', 'subtract_sky_mesh', 'measure_psf_fwhm', 'build_psf_grid', 'cell_index_grid', 'gaap_aperture'}
CONST = {'ASINH_A', 'PIXEL_SCALE', 'GAAP_MIN_AP', 'GAAP_AP_RANGE', 'GAAP_MIN_SIGW', 'SIGMA_PSF_UNIONS_R', 'GAAP_A_SCALE'}
tree = ast.parse(open(SRC).read())
exec(compile(ast.Module([n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in WANT)
     or (isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') in CONST)], []), SRC, 'exec'))
sc = sys.argv[1]
WARPBAD = sum(1 << b for b in (0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11))  # real defects; not SUSPECT, STARCORE or the CONV bits
R = 34
yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
RE = {'star': 0., 'g60': .6}
g = pd.read_csv(f'../run21/gaia/{sc}.csv')
g['pmra'], g['pmdec'] = g.pmra.fillna(0), g.pmdec.fillna(0)


def load(f, stack):
    with fits.open(f, memmap=False) as h:
        hdr, raw = h[1].header, h[1].data
    img = np.empty(raw.shape, np.float32)
    for j in range(0, raw.shape[0], 512):
        img[j:j + 512] = linearize_ps1_asinh(raw[j:j + 512], hdr)
    mf = f.replace('.fits', '.mask.fits')
    good = np.isfinite(img)
    has = os.path.exists(mf)
    if has:
        with fits.open(mf, memmap=False) as h:
            m = h[1].data.astype(np.int32)
        good &= (m == 0) if stack else ((m & WARPBAD) == 0)
    img *= np.float32(10 ** (-.4 * (float(hdr['FPA.ZP']) + 2.5 * np.log10(float(hdr['EXPTIME'])) - 22.5)))
    img[~good] = 0
    img = subtract_sky_mesh(img, good)
    img[~good] = 0
    return img, good, hdr, has


def pos(w, mjd):
    dt = (mjd - 57388.5) / 365.25
    return w.world_to_pixel_values((g.ra + g.pmra * dt / 3.6e6 / np.cos(np.radians(g.dec))).values, (g.dec + g.pmdec * dt / 3.6e6).values)


def stamp(img, good, x, y):
    ix, iy = int(round(x)), int(round(y))
    s = np.s_[iy - R:iy + R + 1, ix - R:ix + R + 1]
    return img[s].astype(float), good[s], x - ix, y - iy


def measure(f, stack, blank):
    img, good, hdr, has = load(f, stack)
    H, W = img.shape
    x, y = pos(WCS(hdr), hdr['MJD-OBS'])
    iv = good.astype(np.float32)
    c0 = []
    for k in np.where(use)[0]:                       # offset of the star images from Gaia in this image
        if G[k] > 18: continue
        c, v, ex, ey = stamp(img, good, x[k], y[k])
        if not v[R - 5:R + 6, R - 5:R + 6].all(): continue
        c = c - np.median(c[v & (np.hypot(xx, yy) > 11)]); cx, cy = ex, ey
        for _ in range(8):
            w = np.exp(-.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / 2.2 ** 2) * np.maximum(c, 0)
            cx, cy = (w * xx).sum() / w.sum(), (w * yy).sum() / w.sum()
        c0.append((cx - ex, cy - ey))
    c0 = np.array(c0)
    if len(c0) < 20: return None
    off = np.median(c0, 0)
    px, py = x[use] + off[0], y[use] + off[1]
    grids = {n: build_psf_grid(img, iv, px, py, 21, n) for n in ((1, 3, 6) if stack else (1, 3))}
    fw = grids[3][1]; sp = fw / 2.35482; wid = {}
    for k, re in RE.items():
        sa = float(gaap_aperture(np.array([re / PIXEL_SCALE]))[0])
        wid[k] = np.sqrt(max(sa ** 2 - sp ** 2, GAAP_MIN_SIGW ** 2) + (re / 1.1774) ** 2) / PIXEL_SCALE
    clip = sa0 ** 2 - sp ** 2 < GAAP_MIN_SIGW ** 2
    rows = []
    for kind, P, ids in (('star', np.c_[px, py], np.where(use)[0]), ('blank', blank + off, np.arange(len(blank)))):
        for (a, b), i in zip(P, ids):
            c, v, ex, ey = stamp(img, good, a, b)
            e2 = (xx - ex) ** 2 + (yy - ey) ** 2; r = np.sqrt(e2)
            ann = (r > 26) & (r < 34) & v
            if ann.sum() < 300 or not v[R, R]: continue
            bg = np.median(c[ann]); row = dict(kind=kind, i=i, x=a, y=b)
            ap = np.clip(12.5 - r, 0, 1); row['miss12'] = (ap * ~v).sum() / ap.sum(); row['w12'] = ((c - bg) * ap * v).sum()
            ap = np.clip(8.5 - r, 0, 1); row['w8'] = ((c - bg) * ap * v).sum()
            for n, (cube, _, _) in grids.items():
                p = np.zeros_like(c); p[R - 10:R + 11, R - 10:R + 11] = cube[int(cell_index_grid(np.array([a]), np.array([b]), (H, W), n)[0])]
                p = nd_shift(p, (ey, ex), order=3)
                A = np.c_[p[v], np.ones(v.sum())]; sky = np.linalg.solve(A.T @ A, A.T @ c[v])[1]
                for k, sig in wid.items():
                    ww = np.exp(-.5 * e2 / sig ** 2)
                    row[f'{k}_{n}'] = (ww * (c - sky))[v].sum() / (ww * p)[v].sum(); row[f'miss_{k}'] = 1 - (ww * p)[v].sum() / (ww * p).sum()
            rows.append(row)
    o = pd.DataFrame(rows)
    o['im'], o['mjd'], o['fwhm'], o['dx'], o['dy'], o['expt'], o['hasmask'], o['clip'], o['npsf'] = 'stack' if stack else f.split('wrp.i.')[1][:-5], hdr['MJD-OBS'], fw, off[0], off[1], hdr['EXPTIME'], has, clip, grids[3][2]
    print(sc, o.im[0], 'fwhm %.2f off %.2f %.2f stars %d of %d good %.2f' % (fw, *off, (o.kind == 'star').sum(), use.sum(), good.mean()), flush=True)
    return o


sa0 = float(gaap_aperture(np.array([0.]))[0])
S = f'fits/rings.v3.skycell.{sc}.stk.i.unconv.fits'
h = fits.open(S)[1]; H, W = h.shape; G = g.phot_g_mean_mag.values
X, Y = pos(WCS(h.header), h.header['MJD-OBS']); T = cKDTree(np.c_[X, Y])
nn = T.query(np.c_[X, Y], k=2)[0][:, 1]
use = (X > 45) & (X < W - 45) & (Y > 45) & (Y < H - 45) & (G > 15) & (G < 19.5) & (nn > 16)
rng = np.random.default_rng(3); blank = rng.uniform(60, [W - 60, H - 60], (6000, 2)); blank = blank[T.query(blank)[0] > 30]
im, good, _, _ = load(S, True)                       # blank also in the stack itself: no peak above 5 sigma within 6 pixels
sd = 1.4826 * np.median(abs(im[::7, ::7][good[::7, ::7]]))
ok = [good[int(b) - 6:int(b) + 7, int(a) - 6:int(a) + 7].all() and im[int(b) - 6:int(b) + 7, int(a) - 6:int(a) + 7].max() < 5 * sd for a, b in blank]
blank = blank[ok][:1200]; del im, good
out = [measure(S, True, blank)] + [measure(f, False, blank) for f in sorted(glob.glob(f'fits/*{sc}.wrp*.fits')) if 'mask' not in f]
o = pd.concat([a for a in out if a is not None]); o['G'] = np.where(o.kind == 'star', G[np.minimum(o.i, len(G) - 1)], np.nan)
os.makedirs('out', exist_ok=True); o.to_parquet(f'out/{sc}.parquet')
