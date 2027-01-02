#!/usr/bin/env python
"""LSx lens kernels for the 3x2pt at several radial resolutions, and the clustering correction
that the CLOE JAX theory (Limber, no RSD) lacks.

For each configuration (five 0.1 bins, 0.05 / 0.025 / 0.0125 shells, 0.025 shells x 3 photo-z
precision groups) the true-z kernels are the parent thread's photo-z model
(spherex-allsky lsx3d `cl.Model.tracers`: class counts in z_est convolved with each class's
measured Gaussian core plus outliers spread as the release n(z)). The correction to the galaxy
spectra is

    dC_ab = C_ab^exact(density + RSD; P_lin) - C_ab^Limber(density; P_lin)

    C^exact = (2/pi) int k^2 dk P_lin(k) Delta_a Delta_b,
    Delta_a = int dz n_a D [b_a j_l(k chi) - A_f f j_l''(k chi)],

so that CLOE's Limber C_ab(P_nl) + dC_ab carries non-Limber projection and linear Kaiser RSD on
the linear scales the lens cut keeps (k < 0.2 h/Mpc). Stored per component (DD exact - DD Limber,
DR, RR, each without bias), so bias and A_f derivatives are exact; the derivatives in the
cosmology (omch2, ombh2, h, n_s; logA is exact: dC is proportional to A_s) and in each 0.1 bin's
n(z) shift and stretch are central differences of the total at the fiducial biases.

Cosmology: the recipe's (unions_v2_lsx.yaml). Units Mpc/h, h/Mpc. Bands: the recipe's 40 bands
uniform in sqrt(l), (2l+1)-weighted; l > LMAX here gets no correction (the GG cut is l < 0.2
chi(<z>) <= 290).

  python rsd_correction.py OUT.npz   (spherex-allsky env, PYTHONPATH=<lsx3d worktree>/src)
"""

from __future__ import annotations

import sys
from multiprocessing import Pool

import numpy as np

COSMO = dict(logA=3.044, omch2=0.12057, ombh2=0.0219961, h=0.67, n_s=0.96, m_nu=0.06)
STEPS = dict(omch2=0.003, ombh2=0.0005, h=0.01, n_s=0.01)
DZ_STEP, STRETCH_STEP = 0.003, 0.03

# Cail's recipe (unions_v2_lsx.yaml): per 0.1 bin bias, relative counts, total count, area
BIAS5 = [1.05, 1.19, 1.37, 1.35, 1.53]
FRAC5 = np.array([0.092, 0.154, 0.152, 0.118, 0.061])
COUNT, AREA = 8530000, 4099.0
GROUPS3 = [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
CONFIGS = [
    ("bins5", 0.1, None),
    ("shells10", 0.05, None),
    ("shells20", 0.025, None),
    ("shells40", 0.0125, None),
    ("split20x3", 0.025, GROUPS3),
]
import os

LMIN, LMAX = 10, int(os.environ.get("DC_LMAX", 330))
KMAX, DK = 0.6, 1e-4


def bands():
    root = np.linspace(np.sqrt(10), np.sqrt(2000), 41)
    e = np.round(root**2).astype(int)
    ell = np.arange(2601)
    out = np.zeros((40, 2601))
    for i in range(40):
        s = slice(e[i], e[i + 1])
        out[i, s] = (2 * ell[s] + 1) / np.sum(2 * ell[s] + 1)
    return out


class Bg:
    def __init__(self, c):
        import pyccl

        h = c["h"]
        self.h = h
        self.cosmo = pyccl.Cosmology(
            Omega_c=c["omch2"] / h**2,
            Omega_b=c["ombh2"] / h**2,
            h=h,
            n_s=c["n_s"],
            A_s=1e-10 * np.exp(c["logA"]),
            m_nu=c["m_nu"],
            transfer_function="boltzmann_camb",
        )
        a = 1 / (1 + ZG)
        self.chi = pyccl.comoving_radial_distance(self.cosmo, a) * h
        self.D = pyccl.growth_factor(self.cosmo, a)
        self.f = pyccl.growth_rate(self.cosmo, a)
        self.dzdchi = np.gradient(ZG, self.chi)
        self.k = np.arange(DK, KMAX + DK / 2, DK)
        self.p = pyccl.linear_matter_power(self.cosmo, self.k * h, 1.0) * h**3
        kl = np.geomspace(1e-4, 5, 2000)
        self.kl, self.pl = kl, pyccl.linear_matter_power(self.cosmo, kl * h, 1.0) * h**3


ZG = None
_W: dict = {}


def kernel_variants(K, gmap):
    """{name: kernels}: the fiducial, and each 0.1 bin's n(z) shifted / stretched (+/-)."""
    out = {"fid": K}
    zbar = (K * ZG).sum(1) / K.sum(1)
    for g in range(5):
        on = gmap == g
        for sgn in (1, -1):
            for kind in ("dz", "st"):
                Kv = K.copy()
                for t in np.flatnonzero(on):
                    d = sgn * DZ_STEP if kind == "dz" else 0.0
                    s = 1 + sgn * STRETCH_STEP if kind == "st" else 1.0
                    Kv[t] = (
                        np.interp(
                            (ZG - zbar[t] - d) / s + zbar[t], ZG, K[t], left=0, right=0
                        )
                        / s
                    )
                    Kv[t] /= Kv[t].sum()
                out[f"{kind}{g}{'+' if sgn > 0 else '-'}"] = Kv
    return out


def _one(ell):
    from scipy.special import spherical_jn

    res = {}
    for cname, bg in _W["bgs"].items():
        Kall = _W["kern"]
        on = np.flatnonzero(np.max([K.max(0) for K in Kall.values()], 0) > 0)
        chi, D, f = bg.chi[on], bg.D[on], bg.f[on]
        x = np.outer(bg.k, chi)
        j = spherical_jn(ell, x)
        jp = spherical_jn(ell, x, derivative=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            jpp = -2.0 / x * jp - (1.0 - ell * (ell + 1.0) / x**2) * j
        jpp[~np.isfinite(jpp)] = 0.0
        w = (2 / np.pi) * bg.k**2 * bg.p * DK
        kl = (ell + 0.5) / chi
        plim = (
            np.exp(np.interp(np.log(kl), np.log(bg.kl), np.log(bg.pl)))
            * D**2
            * bg.dzdchi[on]
            / chi**2
        )
        jD, jR = j * D, -jpp * (f * D)
        fid = {}
        for kname, K in Kall.items():
            if cname != "fid" and not kname.endswith(":fid"):
                continue
            Kn = K[:, on]  # normalised to sum 1 (dz = DZG)
            dens, rsd = jD @ Kn.T, jR @ Kn.T  # (nk, ntr)
            KL = Kn / _W["dzg"]  # n(z) per unit z
            if kname.endswith(":fid"):
                fid[kname.split(":")[0]] = (dens, rsd, KL)
                DD = (dens * w[:, None]).T @ dens
                DR = (dens * w[:, None]).T @ rsd
                RR = (rsd * w[:, None]).T @ rsd
                LIM = (KL * plim) @ KL.T * _W["dzg"]
                res[(cname, kname)] = (DD - LIM, DR, RR)
            elif kname.endswith(
                (":Ddz", ":Dst")
            ):  # per-tracer derivative kernels x fiducial
                d0, r0, K0 = fid[kname.split(":")[0]]
                XDD = (dens * w[:, None]).T @ d0 - (KL * plim) @ K0.T * _W["dzg"]
                XDR = (dens * w[:, None]).T @ r0
                XRD = (rsd * w[:, None]).T @ d0
                XRR = (rsd * w[:, None]).T @ r0
                res[(cname, kname)] = (XDD, XDR, XRD, XRR)
            else:
                DD = (dens * w[:, None]).T @ dens
                DR = (dens * w[:, None]).T @ rsd
                RR = (rsd * w[:, None]).T @ rsd
                LIM = (KL * plim) @ KL.T * _W["dzg"]
                res[(cname, kname)] = (DD - LIM, DR, RR)
    return ell, res


def main(out):
    global ZG
    from lsx3d import cl as CL

    ZG = CL.ZG
    M = CL.Model()
    kern, meta = {}, {}
    for name, dz, grp in CONFIGS:
        K, N, B, S = M.tracers(dz, grp if grp else [list(range(9))])
        K = K * CL.DZG  # sum 1
        S = np.asarray(S)
        gmap = S // 2  # 0.1 bin of each tracer
        # densities: each 0.1 bin carries Cail's recipe count; tracers share it as the model's counts
        dens5 = COUNT * FRAC5 / FRAC5.sum() / (AREA * (np.pi / 180) ** 2)
        Nn = np.array(N, float)
        for g in range(5):
            m = gmap == g
            Nn[m] *= dens5[g] / Nn[m].sum()
        zbar = (K * ZG).sum(1)
        meta[name] = dict(
            n_sr=Nn,
            slice=S,
            bin=gmap,
            bias=np.array([BIAS5[g] for g in gmap]),
            zbar=zbar,
            K=K,
        )
        for kv, Kv in kernel_variants(K, gmap).items():
            kern[f"{name}:{kv}"] = Kv
        # d K_t / d(shift) and d K_t / d(stretch) at 0 and 1, each tracer about its own mean
        dK = np.gradient(K, CL.DZG, axis=1)
        kern[f"{name}:Ddz"] = -dK
        kern[f"{name}:Dst"] = -(ZG[None, :] - ((K * ZG).sum(1))[:, None]) * dK - K
        print(
            f"[kern] {name}: {len(K)} tracers, n/sr per bin {[float(Nn[gmap == g].sum()) for g in range(5)]}",
            flush=True,
        )
    bgs = {"fid": Bg(COSMO)}
    for p, s in STEPS.items():
        for sgn, tag in ((1, "+"), (-1, "-")):
            bgs[f"{p}{tag}"] = Bg({**COSMO, p: COSMO[p] + sgn * s})
    _W.update(bgs=bgs, kern=kern, dzg=CL.DZG)
    ells = np.arange(LMIN, LMAX + 1)
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 32) as pool:
        res = dict(pool.map(_one, list(ells), chunksize=2))
    W = bands()[:, LMIN : LMAX + 1]  # (40, nl): weight of each l in each band
    save = dict(ZG=ZG, bands_lmax=LMAX)
    for name, *_ in CONFIGS:
        m = meta[name]
        b = m["bias"]
        for k, v in m.items():
            save[f"{name}/{k}"] = v

        def band(cname, kname, comp=None):
            arr = np.array(
                [
                    res[ell][(cname, kname)][comp]
                    if comp is not None
                    else (
                        np.outer(b, b) * res[ell][(cname, kname)][0]
                        + b[:, None] * res[ell][(cname, kname)][1]
                        + b[None, :] * res[ell][(cname, kname)][1].T
                        + res[ell][(cname, kname)][2]
                    )
                    for ell in ells
                ]
            )
            return np.einsum("bl,lij->bij", W, arr)

        save[f"{name}/DD"] = band("fid", f"{name}:fid", 0)
        save[f"{name}/DR"] = band("fid", f"{name}:fid", 1)
        save[f"{name}/RR"] = band("fid", f"{name}:fid", 2)
        save[f"{name}/tot"] = band("fid", f"{name}:fid")
        for p, s in STEPS.items():
            save[f"{name}/d_{p}"] = (
                band(f"{p}+", f"{name}:fid") - band(f"{p}-", f"{name}:fid")
            ) / (2 * s)
        for g in range(5):
            for kind, st in (("dz", DZ_STEP), ("st", STRETCH_STEP)):
                save[f"{name}/d_{kind}{g}"] = (
                    band("fid", f"{name}:{kind}{g}+")
                    - band("fid", f"{name}:{kind}{g}-")
                ) / (2 * st)
        for kind in ("dz", "st"):  # X_tb = d dC_tb / d theta_t (row t only)
            arr = np.array(
                [
                    (
                        lambda XDD, XDR, XRD, XRR: (
                            np.outer(b, b) * XDD
                            + b[:, None] * XDR
                            + b[None, :] * XRD
                            + XRR
                        )
                    )(*res[ell][("fid", f"{name}:D{kind}")])
                    for ell in ells
                ]
            )
            save[f"{name}/X_{kind}"] = np.einsum("bl,lij->bij", W, arr)
        rel = np.abs(save[f"{name}/tot"]).max()
        print(f"[dC] {name}: max |dC| {rel:.3e}", flush=True)
    np.savez_compressed(out, **save)


if __name__ == "__main__":
    main(sys.argv[1])
