"""offs.py SKYCELL...: offset of star images on PS1 i stacks from Gaia (moved to the image epoch), and of 2MASS from Gaia."""
import sys, warnings, numpy as np, pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from scipy.spatial import cKDTree
warnings.filterwarnings('ignore')
R = 14
yy, xx = np.mgrid[-R:R + 1, -R:R + 1]


def centroid(c, cx, cy, s=2.2):
    for _ in range(8):
        w = np.exp(-.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / s ** 2) * np.maximum(c, 0)
        cx, cy = (w * xx).sum() / w.sum(), (w * yy).sum() / w.sum()
    return cx, cy


def gaussfit(c):
    """log-parabola through the 5x5 pixels at the peak: a second, independent center"""
    j, i = np.unravel_index(np.argmax(np.where(np.hypot(xx, yy) < 6, c, -1)), c.shape)
    p = c[j - 2:j + 3, i - 2:i + 3]
    if p.shape != (5, 5) or p.min() <= 0:
        return np.nan, np.nan
    v, u = np.mgrid[-2:3, -2:3]
    A = np.c_[np.ones(25), u.ravel(), v.ravel(), u.ravel() ** 2, v.ravel() ** 2, (u * v).ravel()] * p.ravel()[:, None]
    q = np.linalg.lstsq(A, np.log(p.ravel()) * p.ravel(), rcond=None)[0]
    d = np.linalg.solve([[2 * q[3], q[5]], [q[5], 2 * q[4]]], [-q[1], -q[2]])
    return i - R + d[0], j - R + d[1]


def selftest():
    rng = np.random.default_rng(0)
    r = []
    for _ in range(300):
        a, b = rng.uniform(-1.5, 1.5, 2)
        # flux integrated over pixels whose centers are at integer coordinates
        k = np.arange(-R - .4, R + .5, .2)
        X, Y = np.meshgrid(k, k)
        g = np.exp(-.5 * ((X - a) ** 2 + (Y - b) ** 2) / 1.9 ** 2).reshape(2 * R + 1, 5, 2 * R + 1, 5).sum((1, 3)) * 100 + rng.normal(0, 3, xx.shape)
        r.append(np.r_[np.subtract(centroid(g, 0, 0), (a, b)), np.subtract(gaussfit(g), (a, b))])
    print('synthetic stars, recovered minus true [pix]:', np.round(np.nanmean(r, 0), 4), 'scatter', np.round(np.nanstd(r, 0), 3))


def moved(g, mjd):
    dt = (mjd - 57388.5) / 365.25   # Gaia DR3 epoch 2016.0
    return g.ra + g.pmra * dt / 3.6e6 / np.cos(np.radians(g.dec)), g.dec + g.pmdec * dt / 3.6e6


def one(s):
    g = pd.read_csv(f'gaia/{s}.csv').dropna(subset=['pmra']).reset_index(drop=True)
    t = pd.read_csv(f'tmass/{s}.csv')
    h = fits.open(f'fits/{s}.fits')[1]
    H, W = h.shape
    # tiles are single rows: find how many whole rows the fetched bytes cover
    full = 24_900_000
    import struct
    raw = open(f'fits/{s}.fits', 'rb')
    info = fits.open(f'fits/{s}.fits', disable_image_compression=True)[1]
    start = info._data_offset
    n1, pc = info.header['NAXIS1'], info.header.get('THEAP', info.header['NAXIS1'] * info.header['NAXIS2'])
    names = [info.header[f'TTYPE{k}'] for k in range(1, info.header['TFIELDS'] + 1)]
    forms = [info.header[f'TFORM{k}'] for k in range(1, info.header['TFIELDS'] + 1)]
    assert names[0] == 'COMPRESSED_DATA' and forms[0].startswith('1P'), (names, forms)
    raw.seek(start)
    tab = np.frombuffer(raw.read(n1 * info.header['NAXIS2']), np.uint8).reshape(-1, n1)
    d = tab[:, :8].copy().view('>i4').reshape(-1, 2)
    ok = start + pc + d[:, 1] + d[:, 0] < full
    tile = info.header['ZTILE2'] if 'ZTILE2' in info.header else 1
    nrow = int(np.argmin(ok)) * tile if not ok.all() else H
    im = h.section[:nrow].astype(np.float64)
    hd = h.header
    a = 2.5 / np.log(10)
    x = im / a
    im = hd['BOFFSET'] + hd['BSOFTEN'] * (np.exp(x) - np.exp(-x))   # same asinh scaling as the pipeline
    mjd = hd['MJD-OBS']
    w = WCS(hd)
    gx, gy = w.world_to_pixel_values(*[np.asarray(v) for v in moved(g, mjd)])
    nn = cKDTree(np.c_[gx, gy]).query(np.c_[gx, gy], k=2)[0][:, 1]
    use = (gx > 40) & (gx < W - 40) & (gy > 40) & (gy < nrow - 40) & (nn > 16) & g.phot_g_mean_mag.between(15.5, 19.3) & (g.ruwe < 1.4)
    rows = []
    for k in np.where(use)[0]:
        ix, iy = int(round(gx[k])), int(round(gy[k]))
        c = im[iy - R:iy + R + 1, ix - R:ix + R + 1]
        if not np.isfinite(c).all():
            continue
        c = c - np.median(c[np.hypot(xx, yy) > 11])
        e = centroid(c, 0, 0)
        f = gaussfit(c)
        rows.append((e[0] - gx[k] + ix, e[1] - gy[k] + iy, f[0] - gx[k] + ix, f[1] - gy[k] + iy))
    o = np.array(rows)
    # 2MASS against Gaia, in pixels of this image so that the axes match
    ep = np.median(t.jdate) - 2400000.5
    g2 = np.c_[w.world_to_pixel_values(*[np.asarray(v) for v in moved(g, ep)])]
    tx = np.c_[w.world_to_pixel_values(t.ra.values, t.dec.values)]
    q = np.isfinite(tx).all(1) & (t.j_m < 16)
    dd, jj = cKDTree(g2).query(tx[q])
    m = dd < 4
    tie = np.median((tx[q] - g2[jj])[m], 0)
    now = np.median((tx[q] - np.c_[gx, gy][jj])[m], 0)
    # frame positions near the measured strip only
    ny = m & (tx[q][:, 1] < nrow + 1000) & (tx[q][:, 1] > -1000)
    near = np.median((tx[q] - np.c_[gx, gy][jj])[ny], 0)
    b = g.phot_g_mean_mag < 17
    ny2 = (g.pmra * 0).values
    p1 = np.c_[w.world_to_pixel_values(*[np.asarray(v) for v in moved(g, ep)])] - np.c_[gx, gy]
    pm = np.median(p1[b], 0)
    med, med2 = np.nanmedian(o[:, :2], 0), np.nanmedian(o[:, 2:], 0)
    sc = 1.4826 * np.nanmedian(abs(o[:, :2] - med), 0)
    return dict(s=s, ra=g.ra.median(), dec=g.dec.median(), mjd=mjd, ep2m=ep, nrow=nrow, n=len(o), dx=med[0], dy=med[1], ex=1.25 * sc[0] / len(o) ** .5,
                ey=1.25 * sc[1] / len(o) ** .5, fx=med2[0], fy=med2[1], pmx=pm[0], pmy=pm[1], n2=int(m.sum()), tx=now[0], ty=now[1],
                nx=near[0], ny=near[1], tie_x=tie[0], tie_y=tie[1])


if __name__ == '__main__':
    if sys.argv[1] == 'test':
        selftest()
    else:
        for s in sys.argv[1:]:
            r = one(s)
            pd.DataFrame([r]).to_csv(f'out/{s}.csv', index=False)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
