"""clean.py: take bright sources out of an image with their own ring profiles.

Each source keeps its position and ellipse from the catalog.  Its profile is the median in elliptical rings with every other
source masked, so no PSF or galaxy model is assumed.  Two rounds: in the second, each profile is measured with all others removed.
"""
import numpy as np


def ellipse(re, e1, e2, pt, sig):
    """2x2 matrix Q with unit determinant: rho^2 = d Q d; the galaxy ellipse is rounded by the seeing (sig, pixels)."""
    C = np.eye(2) * (1.5 * sig) ** 2
    e = np.hypot(e1, e2)
    if not pt and e > 0:
        q = (1 - e) / (1 + e); ph = .5 * np.arctan2(e2, e1); c, s = np.cos(ph), np.sin(ph); R = np.array([[c, -s], [s, c]])
        C = C + R @ np.diag([1., q * q]) @ R.T * re ** 2
    return np.linalg.inv(C) * np.sqrt(np.linalg.det(C))


def clean(img, ivar, x, y, mr, re, e1, e2, pt, limit, sig, soft=.1, rounds=2):
    """Return the image without sources brighter than `limit`, its inverse variance, and the summed model."""
    H, W = img.shape; out = img.astype('f4').copy(); tot = np.zeros_like(out)
    rm = np.where(mr < limit, np.clip(8 + 4 * (20 - mr), 8, 30), np.where(pt, 5, np.clip(1.5 * re + 3, 5, 10)))
    near = np.zeros(img.shape, 'i2')                                          # number of masks that cover each pixel

    def disk(i, r):
        a, b = max(int(y[i] - r), 0), min(int(y[i] + r) + 2, H); c, d = max(int(x[i] - r), 0), min(int(x[i] + r) + 2, W)
        yy, xx = np.mgrid[a:b, c:d]; return slice(a, b), slice(c, d), np.hypot(xx - x[i], yy - y[i]) < r
    for i in range(len(x)):
        a, b, m = disk(i, rm[i]); near[a, b] += m
    br = np.flatnonzero(mr < limit); br = br[np.argsort(mr[br])]; models = {}
    for it in range(rounds):
        for i in br:
            Rm = 160 if mr[i] < 15 else 100 if mr[i] < 17 else 60; Rm = int(min(max(Rm, 0 if pt[i] else 6 * re[i]), 160)); Ro = int(1.25 * Rm)
            a, b, _ = disk(i, Ro); yy, xx = np.mgrid[a, b]; dx, dy = xx - x[i], yy - y[i]
            Q = ellipse(re[i], e1[i], e2[i], pt[i], sig); rho = np.sqrt(Q[0, 0] * dx ** 2 + 2 * Q[0, 1] * dx * dy + Q[1, 1] * dy ** 2)
            if i in models: out[a, b] += models[i]; tot[a, b] -= models[i]
            d = out[a, b]; own = np.hypot(dx, dy) < rm[i]; ok = (ivar[a, b] > 0) & (near[a, b] - own <= 0)
            far = ok & (rho > Rm) & (rho < Ro); sky = np.median(d[far]) if far.sum() > 50 else 0.
            ed = np.r_[np.arange(0, 12, 1.), np.geomspace(12, Rm, 1 + int(np.ceil(np.log(Rm / 12) / .12)))]
            g = np.digitize(rho, ed) - 1; rc, pv = [], []
            for u in range(len(ed) - 1):
                v = ok & (g == u)
                if v.sum() >= max(3, .1 * (g == u).sum()): rc.append(rho[v].mean()); pv.append(np.median(d[v]) - sky)
            if len(rc) < 4: models[i] = np.zeros(d.shape, 'f4'); continue
            mod = np.interp(rho, np.r_[rc, Rm], np.r_[pv, 0.]).astype('f4'); mod[rho > Rm] = 0
            models[i] = mod; out[a, b] -= mod; tot[a, b] += mod
    iv = np.where(ivar > 0, 1 / (1 / np.maximum(ivar, 1e-30) + (soft * tot) ** 2), 0).astype('f4')
    core = np.zeros(img.shape, bool)
    for i in br: a, b, m = disk(i, 3); core[a, b] |= m
    iv[core] = 0
    return np.where(ivar > 0, out, img), iv, tot
