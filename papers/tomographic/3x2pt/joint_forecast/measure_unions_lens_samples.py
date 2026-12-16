"""Measure the UNIONS photometric lens samples on a parent that is not shape-selected.

Input: zsed_unions/catalogue/lens_sample/unions_lens_candidates.parquet (spherex-allsky, branch unions-lens-parent-2026-12-16:
lens_catalogue.py), every usable detection of the v2 comprehensive catalogue near one of the cuts below, with frostz redshifts
(p3_deep_akl, mix50 prior), per-object total magnitudes, a star score trained on Euclid, held-out spectra and LSx matches.

Samples, in the DES Y6 lens-bin edges with z = frostz z50:
  shape_const   shape catalogue, one GAaP-to-total shift of 0.34 mag, no star cut: the forecast's first UNIONS sample
  shape_total   shape catalogue, a total magnitude per object
  maglim        full parent, stars removed, 17.5 < i < 18 + 4 z with i as UNIONS measures it (Pan-STARRS filter)
  maglim_des    the same cut with i put on DES Y6's scale (filter and total-magnitude definition), so the same galaxies DES would pick
  maglim_des_near  the same with the step between the surveys' magnitudes as measured 0.35-0.6 mag above the limit, not carried to it: an upper value
  deepopt       River 2's: 17.5 < i_GAaP < 22.5, posterior width <= 0.035 (1 + z), odds >= 0.7, 0.2 < z < 0.85, stars removed
  deepopt_shape the same on the shape catalogue, without the star cut
Density is N / (footprint area), the convention of the forecast, so masked sky counts as empty.  `usable` is the share of LSx
galaxies in the footprint that the parent could use (lens_area.py); density / usable is what a masked density would be.

Writes results/unions_lens_samples.json and results/unions_lens_samples_nz.npz.
"""
import json
import sys
from pathlib import Path

import healpy as hp
import numpy as np
import pyarrow.parquet as pq

OUT = Path(__file__).resolve().parent / "results"
ZU = Path("/project/6001537/cmurray/zsed_unions")
CAND = ZU / "catalogue/lens_sample/unions_lens_candidates.parquet"
FOOT = "/project/6001537/cdaley/cosmo-val-v2-tomo-alltiles/catalogue/footprint-tomo-nside4096-ring.fits"  # read only
EDGES = np.array([0.20, 0.40, 0.55, 0.70, 0.85, 0.95, 1.05])
ZH = np.arange(0.0, 3.0001, 0.01)
zmid = 0.5 * (ZH[1:] + ZH[:-1])
Q = ["z025", "z16", "z50", "z84", "z975"]
STAR = 0.1
DM = 0.02
rng = np.random.default_rng(16122026)


def draw(q):
    """One draw per galaxy from the piecewise-linear CDF through its five posterior quantiles."""
    lo, hi = np.maximum(q[:, 0] - (q[:, 1] - q[:, 0]), 0.0), q[:, 4] + (q[:, 4] - q[:, 3])
    k, c = np.column_stack([lo, q, hi]), np.array([0.0, 0.025, 0.16, 0.5, 0.84, 0.975, 1.0])
    u = rng.random(len(q))
    j = np.clip(np.searchsorted(c, u, side="right") - 1, 0, 5)
    r = np.arange(len(q))
    return k[r, j] + (u - c[j]) / (c[j + 1] - c[j]) * (k[r, j + 1] - k[r, j])


def stats(z, zt):
    if len(z) < 20:
        return dict(n=int(len(z)))
    d = (z - zt) / (1 + zt)
    med = np.median(d)
    return dict(n=int(len(z)), sigma_nmad=float(1.4826 * np.median(np.abs(d - med))), bias=float(med), outliers=float(np.mean(np.abs(d) > 0.15)),
                mean_ztrue=float(zt.mean()), mean_ztrue_err=float(zt.std() / np.sqrt(len(zt))), std_ztrue=float(zt.std()))


foot = np.nan_to_num(hp.read_map(FOOT, dtype=np.float32)) > 0
area = float(foot.sum() * hp.nside2pixarea(4096, degrees=True))
usable = json.loads((ZU / "data/lens_parent_deep/area.json").read_text())
cols = ["ra", "dec", "mask", "ext_r", "lim_i", "shape_row", "m_i", "i_tot", "i_des", "i_des_near", "odds", "star_score", "in_foot", "spec_z_true", "spec_pop", "spec_split", "lsx_shell", "lsx_z", *Q]
t = pq.read_table(CAND, columns=cols, filters=[("in_foot", "==", True)]).to_pandas()
print("candidates in the footprint", len(t), "area", area, flush=True)
z = t.z50.to_numpy()
star, shape = t.star_score.to_numpy() >= STAR, t.shape_row.to_numpy() >= 0
width, odds, shell = ((t.z84 - t.z16) / 2 / (1 + t.z50)).to_numpy(), t.odds.to_numpy(), t.lsx_shell.to_numpy()
qz = t[Q].to_numpy(float)
pop, val, zt = t.spec_pop.to_numpy(str), (t.spec_split == "val").to_numpy(), t.spec_z_true.to_numpy(float)
val = val & (zt > 0.01) & (zt < 3)

maglim = lambda i: lambda d: (i + d > 17.5) & (i + d < 18.0 + 4.0 * z) & (z < EDGES[-1]) & (z >= EDGES[0])
deep = lambda d: (t.m_i.to_numpy() + d > 17.5) & (t.m_i.to_numpy() + d < 22.5) & (width <= 0.035) & (odds >= 0.7) & (z >= 0.20) & (z < 0.85)
SAMPLES = {
    "shape_const": (maglim(t.m_i.to_numpy() - 0.34), shape),
    "shape_total": (maglim(t.i_tot.to_numpy()), shape),
    "maglim": (maglim(t.i_tot.to_numpy()), ~star),
    "maglim_des": (maglim(t.i_des.to_numpy()), ~star),
    "maglim_des_near": (maglim(t.i_des_near.to_numpy()), ~star),
    "deepopt": (deep, ~star),
    "deepopt_shape": (deep, shape),
}

# coarse pixels, for density against depth, dust and latitude
NS = 32
a32 = np.bincount(hp.ang2pix(NS, *hp.pix2ang(4096, np.flatnonzero(foot))), minlength=hp.nside2npix(NS)) * hp.nside2pixarea(4096, degrees=True)
p32 = hp.ang2pix(NS, t.ra.to_numpy(), t.dec.to_numpy(), lonlat=True)
good = np.flatnonzero(a32 > 1.0)
code = np.full(len(a32), -1); code[good] = np.arange(len(good))
pc = code[p32]
med = t[["lim_i", "ext_r", "dec"]].groupby(p32).median().reindex(good)
gl, gb = hp.Rotator(coord=["C", "G"])(*hp.pix2ang(NS, good, lonlat=True), lonlat=True)
prop = dict(depth_i=med.lim_i.to_numpy(), extinction_r=med.ext_r.to_numpy(), abs_b=np.abs(gb), dec=med.dec.to_numpy())
quint = {k: np.digitize(v, np.nanquantile(v, [0.2, 0.4, 0.6, 0.8])) for k, v in prop.items()}

res = dict(definition=__doc__, argv=sys.argv, area_deg2=area, edges=EDGES.tolist(), star_score_max=STAR, usable=usable["all"], usable_by_shell=usable["by_shell"],
           property_quintile_medians={k: [float(np.nanmedian(v[quint[k] == q])) for q in range(5)] for k, v in prop.items()}, samples={})
save = dict(z=zmid)
for name, (cut, keep) in SAMPLES.items():
    sel = cut(0.0) & keep
    up, dn = cut(-DM) & keep, cut(DM) & keep
    bins, nz = [], []
    for b, (lo, hi) in enumerate(zip(EDGES[:-1], EDGES[1:])):
        inb = (z >= lo) & (z < hi)
        k = sel & inb
        n = int(k.sum())
        if n == 0:
            continue
        zd = draw(qz[k])
        h = np.histogram(zd, ZH)[0].astype(float)
        nz.append(h / h.sum() / 0.01)
        sh = np.bincount(shell[k & (shell >= 0)], minlength=10)
        v = k & val
        dp = v & (pop == "deep")
        cnt = np.bincount(pc[k & (pc >= 0)], minlength=len(good)) / a32[good] / 3600
        bins.append(dict(
            bin=b + 1, n=n, density_arcmin2=n / area / 3600, i_tot_median=float(np.median(t.i_tot.to_numpy()[k])), shape_share=float(shape[k].mean()), star_score_mean=float(t.star_score.to_numpy()[k].mean()),
            mean_z=float(zd.mean()), std_z=float(zd.std()), width68=float(np.median(width[k])),
            alpha_fluxlimit=float(np.log(up[inb].sum() / dn[inb].sum()) / (2 * DM) * 2.5 / np.log(10)),
            shared_by_lsx_shell=sh.tolist(), shared_share=float(sh.sum() / n),
            spec={p: stats(z[v & (pop == p)], zt[v & (pop == p)]) for p in ("deep", "desi", "other")},
            posterior_on_deep=float(draw(qz[dp]).mean()) if dp.sum() > 20 else None,
            lsx=stats(z[k & (shell >= 0)], t.lsx_z.to_numpy(float)[k & (shell >= 0)]),
            halo_share={str(m): float(((t["mask"].to_numpy()[k] & m) > 0).mean()) for m in (1, 2)},
            density_by={p: [float(cnt[quint[p] == q].mean()) for q in range(5)] for p in quint},
            density_by_err={p: [float(cnt[quint[p] == q].std() / np.sqrt((quint[p] == q).sum())) for q in range(5)] for p in quint}))
        save[f"deep_{name}_{b + 1}"] = np.histogram(zt[dp], ZH)[0]
        save[f"desi_{name}_{b + 1}"] = np.histogram(zt[v & (pop == "desi")], ZH)[0]
    tot = sum(b["density_arcmin2"] for b in bins)
    res["samples"][name] = dict(density_total=tot, density_usable=tot / usable["all"]["usable"], bins=bins)
    save[f"nz_{name}"] = np.array(nz)
    print(f"{name:14s} {tot:.4f} per usable area {tot / usable['all']['usable']:.4f}", [round(b["density_arcmin2"], 4) for b in bins], "alpha", [round(b["alpha_fluxlimit"], 2) for b in bins],
          "\n    nmad deep", [(b["spec"]["deep"].get("n"), round(b["spec"]["deep"].get("sigma_nmad", np.nan), 4), round(b["spec"]["deep"].get("outliers", np.nan), 3)) for b in bins],
          "\n    <z> stack / posterior on deep / true deep", [(round(b["mean_z"], 3), b["posterior_on_deep"] and round(b["posterior_on_deep"], 3), round(b["spec"]["deep"].get("mean_ztrue", np.nan), 3)) for b in bins],
          "\n    max/min over fifths of the sky", {p: [round(max(b["density_by"][p]) / min(b["density_by"][p]), 3) for b in bins] for p in prop}, flush=True)
(OUT / "unions_lens_samples.json").write_text(json.dumps(res, indent=1))
np.savez(OUT / "unions_lens_samples_nz.npz", **save)
