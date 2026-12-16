"""Measure a MagLim-type photometric lens sample on UNIONS ugriz with frostz redshifts.

Selection is the DES one, 17.5 < i < 18 + 4 z, in the DES Y6 lens-bin edges, with z = frostz z50
(catalogue p3_deep_akl_mix50). i is the dereddened GAaP magnitude, also shifted by the median
GAaP-minus-total offset measured against Legacy r, because DES cuts on a total magnitude.

The parent is the v2 shape catalogue, the only UNIONS sample with frostz redshifts. The share of LSx
galaxies that the shape catalogue holds, per magnitude, says how incomplete that parent is.

Writes results/unions_maglim.json and results/unions_maglim_nz.npz.
"""
import glob
import json
import sys
from pathlib import Path

import fitsio
import healpy as hp
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

OUT = Path(__file__).resolve().parent / "results"
ZU = Path("/project/6001537/cmurray/zsed_unions")
CAIL = Path("/project/6001537/cdaley/cosmo-val-v2-tomo-alltiles/catalogue")  # read only
LSX = Path("/project/6001537/cmurray/spherex-allsky/release/LSx_v0.92")
MATCHED = "/project/6001537/cmurray/zsed_vs_bpz/products/matched.parquet"
EDGES = np.array([0.20, 0.40, 0.55, 0.70, 0.85, 0.95, 1.05])
ZH = np.arange(0.0, 3.0001, 0.01)
A_LSX = 4099.284  # deg^2, UNIONS tomographic footprint x LSx (lens_bins.json)
Q = ("z025", "z16", "z50", "z84", "z975")
rng = np.random.default_rng(15122026)


def log(*a):
    print(*a, flush=True)


def mag(f):
    return np.where(f > 0, 23.9 - 2.5 * np.log10(np.maximum(f, 1e-30)), np.nan)


def select(i, z):
    return (i > 17.5) & (i < 18.0 + 4.0 * z) & (z >= EDGES[0]) & (z < EDGES[-1])


def draw(q):
    """One draw per galaxy from the piecewise-linear CDF through its five posterior quantiles."""
    lo = np.maximum(q[:, 0] - (q[:, 1] - q[:, 0]), 0.0)
    hi = q[:, 4] + (q[:, 4] - q[:, 3])
    k = np.column_stack([lo, q, hi])
    c = np.array([0.0, 0.025, 0.16, 0.5, 0.84, 0.975, 1.0])
    u = rng.random(len(q))
    j = np.clip(np.searchsorted(c, u, side="right") - 1, 0, 5)
    r = np.arange(len(q))
    return k[r, j] + (u - c[j]) / (c[j + 1] - c[j]) * (k[r, j + 1] - k[r, j])


def stats(z, zt):
    if len(z) < 20:
        return dict(n=int(len(z)))
    d = (z - zt) / (1 + zt)
    med = np.median(d)
    return dict(n=int(len(z)), sigma_nmad=float(1.4826 * np.median(np.abs(d - med))), bias=float(med),
                outliers=float(np.mean(np.abs(d) > 0.15)), mean_ztrue=float(zt.mean()), std_ztrue=float(zt.std()))


foot = hp.read_map(CAIL / "footprint-tomo-nside4096-ring.fits", dtype=np.float32)
foot = np.where(np.isfinite(foot) & (foot > 0), foot, 0)
area = float(foot.sum() * hp.nside2pixarea(4096, degrees=True))
inf = foot > 0
log("footprint", area, "max value", foot.max())

N = np.load(ZU / "data/phot_full/ok.npy", mmap_mode="r").shape[0]
f = np.load(ZU / "data/phot_full/f.npy", mmap_mode="r")
ok = np.load(ZU / "data/phot_full/ok.npy", mmap_mode="r")
imag, rmag = np.empty(N, np.float32), np.empty(N, np.float32)
for s in range(0, N, 10_000_000):
    e = min(s + 10_000_000, N)
    ff, oo = np.asarray(f[s:e]), np.asarray(ok[s:e])
    imag[s:e] = np.where(oo[:, 3], mag(ff[:, 3]), np.nan)
    rmag[s:e] = np.where(oo[:, 2], mag(ff[:, 2]), np.nan)
qz = np.full((N, 5), np.nan, np.float32)
for p in sorted(glob.glob(str(ZU / "catalogue/p3_deep_akl_mix50/phot_full_*[0-9].parquet"))):
    t = pq.read_table(p, columns=["row", "fail", *Q])
    row, good = t["row"].to_numpy(), ~t["fail"].to_numpy(zero_copy_only=False)
    qz[row[good]] = np.column_stack([t[c].to_numpy() for c in Q])[good]
log("photometry and frostz loaded", N, "with z", np.isfinite(qz[:, 2]).mean())

F = fitsio.FITS(CAIL / "shape_catalog_tomo.fits")[1]
infoot = np.empty(N, bool)
for s in range(0, N, 20_000_000):
    e = min(s + 20_000_000, N)
    d = F.read(columns=["RA", "Dec"], rows=np.arange(s, e))
    infoot[s:e] = inf[hp.ang2pix(4096, d["RA"], d["Dec"], lonlat=True)]
log("in footprint", infoot.mean())

# LSx clustering galaxies in the footprint, and which of them the shape catalogue holds
w = pq.read_table(LSX / "LSx_v0.92_weights_r2.parquet", columns=["targetid", "shell"]).to_pandas().set_index("targetid")
c = pq.read_table(LSX / "LSx_v0.92.parquet", columns=["targetid", "ra", "dec", "mag_r"], filters=[("dec", ">", 20.0)]).to_pandas()
c = c[inf[hp.ang2pix(4096, c.ra.to_numpy(), c.dec.to_numpy(), lonlat=True)]]
c = c.join(w, on="targetid", how="inner")
m = pd.read_parquet(MATCHED, columns=["row", "lsx_targetid", "lsx_mag_r", "sep"]).sort_values("sep")
m = m.drop_duplicates("lsx_targetid").drop_duplicates("row")
m = m[m.lsx_targetid.isin(c.targetid)].join(w, on="lsx_targetid")
c["inshape"] = c.targetid.isin(m.lsx_targetid)
res = dict(definition=__doc__, argv=sys.argv, area_deg2=area, area_lsx_deg2=A_LSX, edges=EDGES.tolist())
rb = np.arange(17.0, 20.51, 0.5)
g = np.digitize(c.mag_r, rb)
res["lsx_in_shape_catalogue"] = dict(
    n_lsx=len(c), share=float(c.inshape.mean()), r_edges=rb.tolist(),
    share_by_r=[float(c.inshape[g == k].mean()) for k in range(1, len(rb))],
    share_by_shell=[float(c.inshape[c.shell == k].mean()) for k in range(10)],
    density_by_shell=[float((c.shell == k).sum() / A_LSX / 3600) for k in range(10)])
log(res["lsx_in_shape_catalogue"])

# GAaP minus total r, against Legacy
dr = rmag[m.row] - m.lsx_mag_r.to_numpy()
gm = np.digitize(m.lsx_mag_r, rb)
res["gaap_minus_total_r"] = [float(np.nanmedian(dr[gm == k])) for k in range(1, len(rb))]
ap = res["gaap_minus_total_r"][-1]
log("GAaP - total r by r:", res["gaap_minus_total_r"])

shell = np.full(N, -1, np.int8)
shell[m.row.to_numpy()] = m["shell"].to_numpy()

# held-out spectra
S = np.load(ZU / "data/spec.npz", allow_pickle=True)
t = pd.read_parquet(ZU / "bank/p3_deep_akl/fits/spec_learnt_mix50.parquet").set_index("row")
keep = np.isin(S["pop"], ("desi", "deep", "other")) & (S["split"] == "val") & (S["mask_flag"] == 0) & S["ok"][:, 3] & (S["z_true"] > 0.01) & (S["z_true"] < 3)
r_ = np.flatnonzero(keep)
tt = t.reindex(r_)
sz = np.where(tt["fail"].fillna(True).to_numpy(bool), np.nan, tt["z50"].to_numpy(float))
sq = tt[list(Q)].to_numpy(float)
si, szt, spop = mag(S["f"][r_, 3]), S["z_true"][r_].astype(float), S["pop"][r_].astype(str)

zmid = 0.5 * (ZH[1:] + ZH[:-1])
save = dict(z=zmid)
z = qz[:, 2]
for name, off in (("gaap", 0.0), ("total", ap)):
    i_ = imag - off
    sel = select(i_, z) & infoot
    out = []
    dm = 0.02
    sp, sm = select(i_ - dm, z) & infoot, select(i_ + dm, z) & infoot
    nz = []
    for b in range(6):
        inb = (z >= EDGES[b]) & (z < EDGES[b + 1])
        k = sel & inb
        n = int(k.sum())
        h = np.histogram(draw(qz[k].astype(float)), ZH)[0].astype(float)
        nz.append(h / h.sum() / 0.01)
        sb = select(si - off, sz) & (sz >= EDGES[b]) & (sz < EDGES[b + 1])
        zs = draw(sq[sb & (spop == "deep")]) if (sb & (spop == "deep")).sum() > 20 else np.array([])
        sh = np.bincount(shell[k & (shell >= 0)], minlength=10)
        out.append(dict(
            bin=b + 1, n=n, density_arcmin2=n / area / 3600, i_median=float(np.median(i_[k])),
            mean_z=float((zmid * nz[-1]).sum() * 0.01), std_z=float(np.sqrt((zmid**2 * nz[-1]).sum() * 0.01 - ((zmid * nz[-1]).sum() * 0.01) ** 2)),
            width68=float(np.median((qz[k, 3] - qz[k, 1]) / 2 / (1 + z[k]))),
            alpha_fluxlimit=float(np.log(sp[inb].sum() / sm[inb].sum()) / (2 * dm) * 2.5 / np.log(10)),
            shared_by_lsx_shell=sh.tolist(), shared_share=float(sh.sum() / n),
            spec={p: stats(sz[sb & (spop == p)], szt[sb & (spop == p)]) for p in ("deep", "desi", "other")},
            posterior_draws_on_deep=dict(mean=float(zs.mean()), std=float(zs.std())) if len(zs) else None))
        log(name, json.dumps(out[-1]))
        hd = np.histogram(szt[sb & (spop == "deep")], ZH)[0]
        save[f"deep_{name}_{b + 1}"] = hd
    res[name] = dict(i_offset=off, density_total=float(sel.sum() / area / 3600), bins=out)
    save[f"nz_{name}"] = np.array(nz)
(OUT / "unions_maglim.json").write_text(json.dumps(res, indent=1))
np.savez(OUT / "unions_maglim_nz.npz", **save)
log("done")
