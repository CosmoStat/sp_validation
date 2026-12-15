#!/usr/bin/env python3
"""8-band frostz (UNIONS ugrizz2 + unWISE W1/W2) with rest-frame NIR template learning.

Extends zsed_unions/model.py from 6 optical bands (LMAX_REST = 1.2 um) to 8 bands
(u, g, r, i, z, z2, W1, W2) with rest-frame template corrections out to LMAX_REST = 5.5 um
(83 log-wavelength hat-basis knots at spacing d(ln lam) = 0.05), jointly learning:
  - global & per-template rest-frame SED corrections a0(lam), a_k(lam) across 0.0912 - 5.5 um
  - per-band zero-point offsets g_b (absorbing UNIONS GAaP vs Legacy forced W1/W2 aperture offsets)
  - per-band error scales alpha_b and fractional error floors s_b
  - template weights ln w_k and magnitude-dependent colour-group redshift priors pi(z, k | m_r)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ZSED_ROOT = Path(os.environ.get("ZU_ROOT", "/project/6001537/cmurray/zsed_unions"))
OUT_ROOT = Path(os.environ.get("HZU_ROOT", "/project/6001537/cmurray/highz_frostz_unwise"))
WISE_FILT_DIR = Path("/home/cmurray/spherex-allsky/src/stellarmass/filters")

BANDS = ("u", "g", "r", "i", "z", "z2", "w1", "w2")
FILTERS_OPT = dict(
    u="CFHT_MegaCam.u",
    g="Subaru_HSC.g",
    r="CFHT_MegaCam.r",
    i="PAN-STARRS_PS1.i",
    z="Subaru_HSC.z",
    z2="PAN-STARRS_PS1.z",
)
LMAX_REST = 5.5
LN_KNOT = 0.05
M0 = 22.0
MCLIP = (17.0, 26.5)


def zgrid(zmax: float = 3.5, step: float = 0.008) -> np.ndarray:
    return np.expm1(np.arange(np.log(1.005), np.log1p(zmax), step))


def trap_weights(z: np.ndarray) -> np.ndarray:
    w = np.empty_like(z)
    w[1:-1] = 0.5 * (z[2:] - z[:-2])
    w[0], w[-1] = 0.5 * (z[1] - z[0]), 0.5 * (z[-1] - z[-2])
    return w


def igm(lam_obs_um: np.ndarray, z: float) -> np.ndarray:
    lo = lam_obs_um * 1e4
    tau = np.zeros_like(lo)
    for lj, aj in ((1216.0, 0.0036), (1026.0, 0.0017), (973.0, 0.0012), (950.0, 0.00093)):
        tau += np.where(lo < lj * (1 + z), aj * (lo / lj) ** 3.46, 0.0)
    return np.exp(-tau)


def load_library():
    f = np.load(ZSED_ROOT / "data" / "library_lib1000uv_flux.npy")
    m = np.load(ZSED_ROOT / "data" / "library_lib1000uv_meta.npz")
    w = m["wave_um"].astype(float)
    keep = w <= LMAX_REST
    w, f = w[keep], f[:, keep].astype(np.float64)
    ref = np.median(f[:, (w > 0.4) & (w < 1.0)], axis=1, keepdims=True)
    return w, np.maximum(f / np.maximum(ref, 1e-30), 1e-8).astype(np.float32), m


def load_ecsv_filter(path: Path) -> tuple[np.ndarray, np.ndarray]:
    waves, resps = [], []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#") or s.startswith("wavelength"):
                continue
            parts = s.split()
            waves.append(float(parts[0]) / 1e4)
            resps.append(max(float(parts[1]), 0.0))
    return np.asarray(waves, dtype=np.float64), np.asarray(resps, dtype=np.float64)


def response(wave_um: np.ndarray, zg: np.ndarray) -> np.ndarray:
    dln = np.gradient(np.log(wave_um))
    R = np.zeros((len(zg), len(BANDS), len(wave_um)), np.float32)
    curves = []
    for name in ("u", "g", "r", "i", "z", "z2"):
        d = np.loadtxt(ZSED_ROOT / "filters" / f"{FILTERS_OPT[name]}.dat")
        curves.append((d[:, 0] / 1e4, np.clip(d[:, 1], 0, None)))
    curves.append(load_ecsv_filter(WISE_FILT_DIR / "wise-W1.ecsv"))
    curves.append(load_ecsv_filter(WISE_FILT_DIR / "wise-W2.ecsv"))

    for b, (lam, s) in enumerate(curves):
        norm = np.trapz(s / lam, lam)
        for i, z in enumerate(zg):
            lo = wave_um * (1.0 + z)
            R[i, b] = np.interp(lo, lam, s, left=0.0, right=0.0) * igm(lo, z) * dln / norm
    return R


def hat_basis(wave_um: np.ndarray, step: float = LN_KNOT):
    x = np.log(wave_um)
    knots = np.arange(np.log(0.0912), np.log(LMAX_REST) + step, step)
    H = np.zeros((len(x), len(knots)), np.float32)
    i = np.clip(np.searchsorted(knots, x) - 1, 0, len(knots) - 2)
    t = np.clip((x - knots[i]) / step, 0, 1)
    H[np.arange(len(x)), i] = 1 - t
    H[np.arange(len(x)), i + 1] = t
    return H, np.exp(knots)


def colour_groups(wave_um: np.ndarray, T0: np.ndarray, G: int):
    def band(lo, hi):
        return T0[:, (wave_um > lo) & (wave_um < hi)].mean(1)
    c = -2.5 * np.log10(band(0.33, 0.39) / band(0.56, 0.68))
    rank = np.argsort(np.argsort(c))
    return (rank * G // len(c)).astype(np.int64), c


def load_ds(path_or_name: str):
    p = Path(path_or_name)
    if not p.exists():
        p = OUT_ROOT / "data" / path_or_name
    if p.is_dir():
        return {q.stem: np.load(q, mmap_mode="r") for q in sorted(p.glob("*.npy"))}
    if p.suffix != ".npz" and p.with_suffix(".npz").exists():
        p = p.with_suffix(".npz")
    z = np.load(p, allow_pickle=False)
    return {k: z[k] for k in z.files}


def ref_mag(ds, rows=None) -> np.ndarray:
    f = (ds["f"] if rows is None else ds["f"][rows]).astype(float)
    ok = ds["ok"] if rows is None else ds["ok"][rows]
    m = np.full(len(f), np.nan)
    for b in (2, 3, 1):
        use = np.isnan(m) & ok[:, b]
        m[use] = 23.9 - 2.5 * np.log10(np.maximum(f[use, b], 1e-3))
    return np.clip(np.nan_to_num(m, nan=M0), *MCLIP).astype(np.float32)


class Model:
    def __init__(self, dev: str, learn=(), K: int = 0, G: int = 6, sig0: float = 0.03, nz_step: float = 0.008, zmax: float = 3.5):
        import torch
        self.torch, self.dev = torch, dev
        wave, T0, meta = load_library()
        self.sel = np.arange(len(T0)) if not K else np.arange(K)
        T0 = T0[self.sel]
        self.wave, self.zg = wave, zgrid(zmax, nz_step)
        self.lnT0 = torch.as_tensor(np.log(T0), device=dev)
        Hn, self.knots = hat_basis(wave)
        self.H = torch.as_tensor(Hn, device=dev)
        self.R = torch.as_tensor(response(wave, self.zg), device=dev)
        self.K, self.nb, self.B, self.nz, self.G = len(T0), Hn.shape[1], len(BANDS), len(self.zg), G
        grp, self.colour = colour_groups(wave, T0, G)
        self.grp = torch.as_tensor(grp, device=dev)
        self.zt = torch.as_tensor(self.zg, device=dev, dtype=torch.float32)
        self.lntw = torch.as_tensor(trap_weights(self.zg), device=dev, dtype=torch.float32).log()
        L = set(learn)
        kw = dict(device=dev, dtype=torch.float32)
        P = lambda v, name: v.to(dev).requires_grad_(name in L)
        self.a = P(torch.zeros((self.K, self.nb), **kw), "ak")
        self.a0 = P(torch.zeros(self.nb, **kw), "a0")
        self.g = P(torch.zeros(self.B, **kw), "g")
        self.lnalpha = P(torch.zeros(self.B, **kw), "err")
        self.lnsig = P(torch.full((self.B,), float(np.log(sig0)), **kw), "err")
        self.lnw = P(torch.zeros(self.K, **kw), "w")
        self.pc = P(torch.zeros(G, **kw), "prior")
        self.pd = P(torch.zeros(G, **kw), "prior")
        self.pal = P(torch.full((G,), float(np.log(2.0)), **kw), "prior")
        self.pz0 = P(torch.full((G,), 0.5, **kw), "prior")
        self.pzk = P(torch.full((G,), 0.1, **kw), "prior")
        self.pdb = P(torch.zeros(G, **kw), "tail")

    def params(self):
        return dict(
            a=self.a, a0=self.a0, g=self.g, lnalpha=self.lnalpha, lnsig=self.lnsig, lnw=self.lnw,
            pc=self.pc, pd=self.pd, pal=self.pal, pz0=self.pz0, pzk=self.pzk, pdb=self.pdb,
        )

    def state(self):
        return {k: v.detach().cpu().numpy() for k, v in self.params().items()}

    def load(self, path, only=None):
        """Load full 8-band checkpoint or warm-start optical prefix from 6-band zsed_unions checkpoint."""
        z = np.load(path)
        with self.torch.no_grad():
            for k, v in self.params().items():
                if k not in z.files or (only is not None and k not in only):
                    continue
                arr = z[k]
                if arr.shape == tuple(v.shape):
                    v.copy_(self.torch.as_tensor(arr, device=self.dev))
                elif k == "a" and arr.ndim == 2 and arr.shape[0] == v.shape[0] and arr.shape[1] < v.shape[1]:
                    v[:, :arr.shape[1]].copy_(self.torch.as_tensor(arr, device=self.dev))
                elif k in ("a0", "g", "lnalpha", "lnsig") and arr.ndim == 1 and arr.shape[0] < v.shape[0]:
                    v[:arr.shape[0]].copy_(self.torch.as_tensor(arr, device=self.dev))
                else:
                    print(f"WARNING: skipping shape mismatch for {k}: ckpt={arr.shape} vs model={tuple(v.shape)}", flush=True)

    def phi(self):
        T = (self.lnT0 + (self.a + self.a0) @ self.H.T).exp()
        return (self.R @ T.T).transpose(1, 2) * self.g.exp()

    def data_tensors(self, f, e, ok):
        t = self.torch
        ft = t.as_tensor(f, device=self.dev, dtype=t.float32)
        et = t.as_tensor(e, device=self.dev, dtype=t.float32)
        okt = t.as_tensor(ok, device=self.dev)
        v = (et * self.lnalpha.exp()) ** 2 + (ft.clamp_min(0) * self.lnsig.exp()) ** 2
        v = t.where(okt, v, t.ones_like(v))
        w = t.where(okt, 1.0 / v, t.zeros_like(v))
        ff = t.where(okt, ft, t.zeros_like(ft))
        return w * ff, w, (w * ff * ff).sum(1), (t.log(v) * okt).sum(1)

    def lnl_zk(self, Phi, wf, w, q):
        t = self.torch
        num = Phi @ wf.T
        den = ((Phi * Phi) @ w.T).clamp_min(1e-30)
        sA = den.rsqrt()
        A = t.maximum(num / den, sA)
        chi2 = q[None, None] - 2 * A * num + A * A * den
        return (-0.5 * chi2 + t.log((sA / A).clamp(1e-5, 1.0))).permute(2, 0, 1)

    def lnprior(self, m, kind: str):
        t = self.torch
        if kind == "flat":
            return t.log_softmax(self.lnw, 0)[None, None, :]
        mt = t.as_tensor(m, device=self.dev, dtype=t.float32)[:, None] - M0
        lnPg = t.log_softmax(self.pc[None] + self.pd[None] * mt, 1)
        al = self.pal.exp()[None, None]
        z0 = t.nn.functional.softplus(self.pz0[None] + self.pzk[None] * mt)[:, None, :].clamp_min(0.02)
        zz = self.zt[None, :, None]
        lnpz = al * t.log(zz) - (zz / z0) ** (al * self.pdb.exp()[None, None])
        lnpz = lnpz - t.logsumexp(lnpz + self.lntw[None, :, None], 1, keepdim=True)
        oh = t.nn.functional.one_hot(self.grp, self.G).to(t.float32)
        lnw = self.lnw - t.logsumexp(self.lnw[:, None] + t.log(oh.clamp_min(1e-30)), 0)[self.grp]
        return (lnPg[:, None, :] + lnpz)[:, :, self.grp] + lnw[None, None, :]


def write_json(path: Path, obj: dict):
    obj = dict(obj, _argv=sys.argv)
    path.write_text(json.dumps(obj, indent=1, default=float))


def nz_weights(zt: np.ndarray, cap: float, zmax: float = 1.6, step: float = 0.05) -> np.ndarray:
    b = np.clip((np.log1p(zt) / step).astype(int), 0, int(np.log1p(zmax) / step))
    n = np.bincount(b, minlength=b.max() + 1).astype(float)
    w = np.minimum(cap, n.max() / np.maximum(n[b], 1.0))
    return w / w.mean()


def summaries(lnp: np.ndarray, zg: np.ndarray, zs=None) -> dict:
    tw = trap_weights(zg)
    p = np.exp(lnp - lnp.max(1, keepdims=True)) * tw
    tot = p.sum(1, keepdims=True)
    fail = ~np.isfinite(tot[:, 0]) | (tot[:, 0] <= 0)
    p = np.where(fail[:, None], 1.0 / len(zg), p / np.where(fail[:, None], 1.0, tot))
    c = np.cumsum(p, 1) - 0.5 * p
    out = {}
    for name, qv in (("z16", 0.16), ("z50", 0.5), ("z84", 0.84), ("z025", 0.025), ("z975", 0.975)):
        j = np.clip((c < qv).sum(1), 1, len(zg) - 1)
        r = np.arange(len(c))
        c0, c1 = c[r, j - 1], c[r, j]
        out[name] = (zg[j - 1] + (qv - c0) / np.maximum(c1 - c0, 1e-12) * (zg[j] - zg[j - 1])).astype(np.float32)
    jm = (p / tw).argmax(1)
    out["z_ml"] = zg[jm].astype(np.float32)
    out["zmean"] = (p @ zg).astype(np.float32)
    zm = zg[jm][:, None]
    out["odds"] = ((np.abs(zg[None] - zm) <= 0.06 * (1 + zm)) * p).sum(1).astype(np.float32)
    out["fail"] = fail
    if zs is not None:
        j = np.clip(np.searchsorted(zg, zs), 1, len(zg) - 1)
        r = np.arange(len(c))
        out["pit"] = np.clip(c[r, j - 1] + (zs - zg[j - 1]) / (zg[j] - zg[j - 1]) * (c[r, j] - c[r, j - 1]), 0, 1).astype(np.float32)
    return out


def select_rows(ds, a, split: str) -> np.ndarray:
    ok = ds["ok"].copy()
    if getattr(a, "optical_only", False):
        ok[:, 6:] = False
    keep = (
        (ds["split"] == split)
        & np.isfinite(ds["z_true"])
        & (ds["z_true"] >= a.zmin)
        & (ds["z_true"] < a.zmax)
        & ds["use"]
        & (ok[:, :6].sum(1) >= a.min_bands)
    )
    if getattr(a, "require_wise", False):
        keep &= ok[:, 6] | ok[:, 7]
    f = np.where(ok, ds["f"], 0.0).astype(float)
    e = np.where(ok, ds["e"], 1.0).astype(float)
    sane = np.isfinite(f).all(1) & np.isfinite(e).all(1) & (np.abs(f).max(1) < 1e7) & (e.min(1) > 1e-5)
    print(f"{split}: {int(keep.sum())} rows, {int((keep & ~sane).sum())} dropped for extreme fluxes/errors", flush=True)
    return np.flatnonzero(keep & sane)


def cmd_train(a):
    import torch
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = "cuda" if torch.cuda.is_available() and a.device == "cuda" else "cpu"
    learn = [s for s in a.learn.split(",") if s]
    M = Model(dev, learn=learn, K=a.k, G=a.groups, sig0=a.sig0)
    if a.init:
        M.load(a.init)
    ds = load_ds(a.data)
    tr, ho = select_rows(ds, a, "train"), select_rows(ds, a, "val")
    if a.pops:
        tr = tr[np.isin(ds["pop"][tr], a.pops.split(","))]
    if a.n:
        tr = rng.choice(tr, min(a.n, len(tr)), replace=False)
    ho = rng.choice(ho, min(a.hold_n, len(ho)), replace=False)
    f = ds["f"]
    e = ds["e"]
    ok = ds["ok"].copy()
    if a.optical_only:
        ok[:, 6:] = False
    zt = ds["z_true"].astype(float)
    mref = ref_mag(dict(f=f, ok=ok))

    wts = nz_weights(zt[tr], a.cap) if a.flatten else np.ones(len(tr))
    if a.highz_boost > 1.0:
        hz = (zt[tr] >= 0.7) & (zt[tr] <= 1.4)
        wts = np.where(hz, wts * a.highz_boost, wts)
        wts = wts / wts.mean()
    if a.lensing_r:
        ph = np.load(ZSED_ROOT / "data" / "phot.npz", allow_pickle=False)
        eb = np.arange(MCLIP[0], MCLIP[1] + 0.01, 0.25)
        hl = np.histogram(ref_mag(ph), eb, weights=ph["w"].astype(float))[0]
        bb = np.clip(np.digitize(mref[tr], eb) - 1, 0, len(eb) - 2)
        hs = np.bincount(bb, weights=wts, minlength=len(eb) - 1)
        wl = wts * hl[bb] / np.maximum(hs[bb], 1e-9)
        wl = np.minimum(wl / wl.mean(), a.cap_mag)
        wts = wl / wl.mean()
        print("lensing-r weights: eff rows", float(wts.sum() ** 2 / (wts**2).sum()), "of", len(tr), flush=True)

    od = OUT_ROOT / "bank" / a.tag
    od.mkdir(parents=True, exist_ok=True)
    u = np.log1p(M.zg)
    groups = []
    if any(k in learn for k in ("ak", "a0")):
        groups.append(dict(params=[p for k, p in (("ak", M.a), ("a0", M.a0)) if k in learn], lr=a.lr))
    if any(k in learn for k in ("g", "err")):
        groups.append(dict(params=([M.g] if "g" in learn else []) + ([M.lnalpha, M.lnsig] if "err" in learn else []), lr=a.lr))
    if "w" in learn:
        groups.append(dict(params=[M.lnw], lr=a.lr * 3))
    if "prior" in learn:
        groups.append(dict(params=[M.pc, M.pd, M.pal, M.pz0, M.pzk] + ([M.pdb] if "tail" in learn else []), lr=a.lr * 3))
    opt = torch.optim.Adam(groups)
    nstep = a.epochs * max(1, len(tr) // a.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + np.cos(np.pi * min(s, nstep) / nstep)))
    Ntr = len(tr)
    pk = "learnt" if "prior" in learn or a.prior == "learnt" else "flat"

    def batch_loss(idx, w_i):
        wf, wv, q, ld = M.data_tensors(f[idx], e[idx], ok[idx])
        Lzk = M.lnl_zk(M.phi(), wf, wv, q) + M.lnprior(mref[idx], pk)
        L = torch.logsumexp(Lzk, 2)
        ut = np.log1p(zt[idx])
        j = np.clip(np.searchsorted(u, ut) - 1, 0, M.nz - 2)
        fr = torch.as_tensor((ut - u[j]) / (u[j + 1] - u[j]), device=dev, dtype=torch.float32).clamp(0, 1)
        rows = torch.arange(len(idx), device=dev)
        jt = torch.as_tensor(j, device=dev)
        Lz = (1 - fr) * L[rows, jt] + fr * L[rows, jt + 1]
        cond = (Lz - torch.logsumexp(L + M.lntw[None], 1)).clamp_min(-a.clip_cond)
        nb = torch.as_tensor(ok[idx].sum(1), device=dev, dtype=torch.float32)
        gen = ((Lz - 0.5 * ld) / nb).clamp_min(-a.clip_gen)
        wt = torch.as_tensor(w_i, device=dev, dtype=torch.float32)
        return -(wt * cond).mean() * a.lam_cond - a.lam_gen * (wt * gen).mean(), cond.detach(), gen.detach()

    def prior_pen():
        da = M.a[:, 2:] - 2 * M.a[:, 1:-1] + M.a[:, :-2]
        d0 = M.a0[2:] - 2 * M.a0[1:-1] + M.a0[:-2]
        p = 0.5 * (M.a**2).sum() / a.tau**2 + 0.5 * (da**2).sum() / a.tau_s**2
        p = p + 0.5 * (M.a0**2).sum() / a.tau0**2 + 0.5 * (d0**2).sum() / a.tau_s0**2 + 0.5 * (M.g**2).sum() / a.tau_g**2
        return p / Ntr

    def hold_eval():
        Ls = []
        with torch.no_grad():
            Phi = M.phi()
            for s in range(0, len(ho), 512):
                idx = ho[s:s + 512]
                wf, wv, q, _ = M.data_tensors(f[idx], e[idx], ok[idx])
                Ls.append(torch.logsumexp(M.lnl_zk(Phi, wf, wv, q) + M.lnprior(mref[idx], pk), 2).cpu().numpy())
        sm = summaries(np.concatenate(Ls).astype(float), M.zg, zt[ho])
        dz = (sm["z50"] - zt[ho]) / (1 + zt[ho])
        hz = (zt[ho] >= 0.8) & (zt[ho] < 1.2)
        dz_hz = dz[hz]
        return dict(
            sigma=float(1.4826 * np.median(np.abs(dz - np.median(dz)))),
            bias=float(np.median(dz)),
            eta15=float(np.mean(np.abs(dz) > 0.15)),
            sigma_08_12=float(1.4826 * np.median(np.abs(dz_hz - np.median(dz_hz)))) if len(dz_hz) > 50 else np.nan,
            bias_08_12=float(np.median(dz_hz)) if len(dz_hz) > 50 else np.nan,
            eta10_08_12=float(np.mean(np.abs(dz_hz) > 0.10)) if len(dz_hz) > 50 else np.nan,
            cov68=float(np.mean((sm["z16"] <= zt[ho]) & (zt[ho] <= sm["z84"]))),
        )

    hist, t0, step, bad = [], time.time(), 0, 0
    print(f"start hold {hold_eval()} K={M.K} knots={M.nb} B={M.B} nz={M.nz} train={len(tr)} hold={len(ho)} dev={dev} learn={learn} prior={pk}", flush=True)
    for ep in range(a.epochs):
        perm = rng.permutation(len(tr))
        run = [0.0, 0.0, 0]
        for s in range(0, len(perm) - a.batch + 1, a.batch):
            b = perm[s:s + a.batch]
            opt.zero_grad(set_to_none=True)
            loss, cond, gen = batch_loss(tr[b], wts[b])
            total = loss + prior_pen()
            if not np.isfinite(total.item()):
                bad += 1
                print("non-finite loss, batch skipped; rows", tr[b][:8].tolist(), flush=True)
                if bad > 20:
                    raise RuntimeError("loss is not finite in >20 batches")
                continue
            total.backward()
            opt.step()
            sched.step()
            run[0] += cond.mean().item(); run[1] += gen.mean().item(); run[2] += 1
            step += 1
            if step == 20:
                mem = torch.cuda.max_memory_allocated() / 1e9 if dev != "cpu" else 0
                print(f"step 20: {(time.time() - t0) / 20:.3f} s/step, peak {mem:.1f} GB", flush=True)
        with torch.no_grad():
            rec = dict(
                epoch=ep, cond=run[0] / max(run[2], 1), gen=run[1] / max(run[2], 1),
                hold=hold_eval(), sec=time.time() - t0,
                a_rms=float(M.a.std()), a0_rms=float(M.a0.std()),
                zp=np.round(M.g.exp().cpu().numpy(), 4).tolist(),
                alpha=np.round(M.lnalpha.exp().cpu().numpy(), 3).tolist(),
                sig=np.round(M.lnsig.exp().cpu().numpy(), 4).tolist(),
                neff=float(torch.exp(-(torch.softmax(M.lnw, 0) * torch.log_softmax(M.lnw, 0)).sum())),
            )
        hist.append(rec)
        print(json.dumps(rec), flush=True)
        np.savez(od / "params.npz", **M.state())
    np.savez(od / "params.npz", **M.state())
    write_json(od / "train.json", dict(args={k: v for k, v in vars(a).items() if k != "fn"}, hist=hist, n_train=len(tr), n_hold=len(ho), seconds=time.time() - t0, K=M.K, knots=M.knots.tolist(), prior=pk))


def cmd_fit(a):
    import torch
    dev = "cuda" if torch.cuda.is_available() and a.device == "cuda" else "cpu"
    M = Model(dev, K=a.k, G=a.groups, sig0=a.sig0)
    bd = OUT_ROOT / "bank" / a.tag
    M.load(bd / "params.npz")
    lnprior = lambda m: M.lnprior(m, a.prior)
    if a.prior_mix:
        mtag, fmix = a.prior_mix.split(":")
        M2 = Model(dev, K=a.k, G=a.groups, sig0=a.sig0)
        M2.load(OUT_ROOT / "bank" / mtag / "params.npz")
        lf, l1f = float(np.log(float(fmix))), float(np.log1p(-float(fmix)))
        lnprior = lambda m: torch.logaddexp(l1f + M.lnprior(m, "learnt"), lf + M2.lnprior(m, "learnt"))

    ds = load_ds(a.data)
    N = len(ds["f"])
    if a.split and "split" in ds:
        idx = np.flatnonzero(ds["split"] == a.split)
    else:
        idx = np.arange(N)
    if a.ntasks > 1:
        lo, hi = len(idx) * a.task // a.ntasks, len(idx) * (a.task + 1) // a.ntasks
        idx = idx[lo:hi]
    if a.n:
        idx = idx[:a.n]

    zs = ds["z_true"].astype(float) if "z_true" in ds else None
    cols = {}
    t0 = time.time()
    with torch.no_grad():
        Phi = M.phi()
        for s in range(0, len(idx), a.batch):
            j = idx[s:s + a.batch]
            fj = np.asarray(ds["f"][j], dtype=np.float32)
            ej = np.asarray(ds["e"][j], dtype=np.float32)
            okj = np.asarray(ds["ok"][j], dtype=bool).copy()
            if a.optical_only:
                okj[:, 6:] = False
            # sanitize extreme fluxes
            bad_f = (~np.isfinite(fj)) | (~np.isfinite(ej)) | (np.abs(fj) >= 1e7) | (ej <= 1e-5)
            okj &= ~bad_f
            mj = ref_mag(dict(f=fj, ok=okj))
            wf, wv, q, _ = M.data_tensors(fj, ej, okj)
            Lzk = M.lnl_zk(Phi, wf, wv, q)
            best = Lzk.reshape(len(j), -1).max(1)
            Lp = Lzk + lnprior(mj)
            L = torch.logsumexp(Lp, 2)
            kbest = Lp.max(1).values.argmax(1)
            sm = summaries(L.cpu().numpy().astype(float), M.zg, None if zs is None else zs[j])
            sm["chi2_min"] = (-2 * best.values).cpu().numpy().astype(np.float32)
            sm["k_best"] = kbest.cpu().numpy().astype(np.int16)
            sm["grp_best"] = M.grp[kbest].cpu().numpy().astype(np.int8)
            sm["nband"] = okj.sum(1).astype(np.int8)
            sm["nband_opt"] = okj[:, :6].sum(1).astype(np.int8)
            sm["has_w1"] = okj[:, 6]
            sm["has_w2"] = okj[:, 7]
            sm["mref"] = mj
            for k, v in sm.items():
                cols.setdefault(k, []).append(v)

    sec = time.time() - t0
    od = Path(a.out) if a.out else bd / "fits"
    od.mkdir(parents=True, exist_ok=True)
    tag = f"_{a.task:03d}" if a.ntasks > 1 else ""
    t = pd.DataFrame({k: np.concatenate(v) for k, v in cols.items()})
    if "row" in ds:
        t.insert(0, "row", np.asarray(ds["row"][idx]))
    else:
        t.insert(0, "row", idx)
    dname = Path(a.data).stem
    name = f"{dname}_{a.prior}{a.suffix}{tag}"
    t.to_parquet(od / f"{name}.parquet", index=False)
    write_json(od / f"{name}.json", dict(args={k: v for k, v in vars(a).items() if k != "fn"}, n=len(idx), K=M.K, seconds=sec, ms_per_object=sec / max(len(idx), 1) * 1e3, device=dev))
    print(f"{a.tag} {dname} prior={a.prior}: {len(idx)} objects, {sec:.1f}s ({sec / max(len(idx), 1) * 1e3:.3f} ms/obj)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    def add_common(p):
        p.add_argument("--tag", required=True)
        p.add_argument("--k", type=int, default=0)
        p.add_argument("--groups", type=int, default=6)
        p.add_argument("--device", default="cuda")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--n", type=int, default=0)
        p.add_argument("--min-bands", type=int, default=3)
        p.add_argument("--sig0", type=float, default=0.03)
        p.add_argument("--optical-only", action="store_true")

    p = sub.add_parser("train"); add_common(p)
    p.add_argument("--data", default="spec_unwise.npz")
    p.add_argument("--learn", default="a0,ak,g,err,w")
    p.add_argument("--init", default="")
    p.add_argument("--prior", default="flat")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--lam-cond", type=float, default=1.0)
    p.add_argument("--lam-gen", type=float, default=1.0)
    p.add_argument("--tau", type=float, default=0.3)
    p.add_argument("--tau0", type=float, default=0.5)
    p.add_argument("--tau-s", type=float, default=0.05)
    p.add_argument("--tau-s0", type=float, default=0.2)
    p.add_argument("--tau-g", type=float, default=0.1)
    p.add_argument("--clip-cond", type=float, default=8.0)
    p.add_argument("--clip-gen", type=float, default=30.0)
    p.add_argument("--lensing-r", action="store_true")
    p.add_argument("--pops", default="")
    p.add_argument("--cap-mag", type=float, default=30.0)
    p.add_argument("--cap", type=float, default=10.0)
    p.add_argument("--highz-boost", type=float, default=1.0)
    p.add_argument("--no-flatten", dest="flatten", action="store_false")
    p.add_argument("--require-wise", action="store_true")
    p.add_argument("--zmin", type=float, default=0.01)
    p.add_argument("--zmax", type=float, default=3.0)
    p.add_argument("--hold-n", type=int, default=30000)
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("fit"); add_common(p)
    p.add_argument("--data", default="spec_unwise.npz")
    p.add_argument("--prior", default="learnt")
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--suffix", default="")
    p.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    p.add_argument("--ntasks", type=int, default=1)
    p.add_argument("--prior-mix", default="")
    p.add_argument("--out", default="")
    p.add_argument("--split", default="val")
    p.set_defaults(fn=cmd_fit)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
