#!/usr/bin/env python
"""Projected columns for a one-loop template and an N-body-emulated truth of the LSx galaxy spectra.

Everything is a difference from what fisher3d.py already has (CLOE's Limber b_a b_b P_HM plus the exact
linear-Kaiser dC), projected flat-sky and non-Limber exactly as in nl_truth.py:

    C_ab(l) = int dchi1 dchi2 W_a W_b / chibar^2 (1/pi) int dk_par cos(k_par dchi) P(k_perp, k_par; z(chibar)).

Template (velocileptors REPT, IR-resummed one-loop EPT, no FoG damping: the counterterms carry it):
    Delta_T = sum_c coef_c(a, b) T_c(k, mu) - b_a b_b T_b1b1^real - [(b_a + b_b) f mu^2 + f^2 mu^4] P_lin,
    columns 1, b1, b1^2, b2, b1b2, b2^2, bs, b1bs, b2bs, bs^2, b3, b1b3, a0, a2, a4 (k^2 mu^{0,2,4} P_lin).
  Groups rept, rept_fp/_fm (f x 1.02/0.98), rept_Ap/_Am (A_s x e^{+-0.02}) give the template's derivatives in
  A_f and logA; each carries its own P_lin, f mu^2 P_lin, f^2 mu^4 P_lin, T_b1b1^real, then three FoG columns
  k^2 mu^2 {f^2 mu^4, 2 f mu^2, 1} P_lin: the leading term of any FoG damping, -c_v k^2 mu^2 (b1 + f mu^2)^2 P_lin.
  (A k^4 mu^4 version, the EFT c~ term, was tried: in 0.025 shells its columns are 1e-7 of the others, since the
  projection sees only small k_par.)
  For the sampler (sample3d.py): rept_f<x> on a grid of f x 0.4-1.6, rept_A+-0.1, and rept_oc / h / ns
  variants (omch2, h, n_s shifted, CAMB rerun, f from that cosmology), to tabulate or check the template's
  cosmology dependence. Damped groups <variant>@g<s> / @l<s>: the 15 power columns times exp(-k_par^2 s) or
  1 / (1 + k_par^2 s), s = sigma_v^2 on DAMP_S (Mpc/h)^2, for a FoG factor that holds where the k^2 term does not.

Truth (baccoemu Lbias_expansion_RSD, Pellejero-Ibanez et al. 2023: the 15 hybrid Lagrangian-bias terms
P_pq in redshift space emulated from N-body, basis 1, delta, delta^2, s^2, nabla^2 delta; P(k, mu) from its
l = 0, 2, 4 multipoles) times a satellite FoG factor [(1 - f_sat) + f_sat lam^2 / (lam^2 + k^2 mu^2)]^2:
    Delta_true = sum_pq c_pq(a, b) P_pq(k, mu) D_FoG - b_a b_b P_11^real - [(b_a + b_b) f mu^2 + f^2 mu^4] P_lin,
  with P_11^real from the real-space emulator (so the truth and template share the b1^2 matter piece, which
  CLOE's HMcode carries in both) and the Kaiser terms on baccoemu's own linear cold-matter spectrum (its terms
  are cold-matter spectra: CCL's total-matter P_lin would leave a +0.9 % Kaiser residual at low k for m_nu 0.06).
  Below the emulator's k_min each column is continued as its ratio to P_lin. Groups bacco_nofog, bacco_fid
  (f_sat 0.15, lam 0.3 h/Mpc), bacco_strong (f_sat 0.3, lam 0.2 h/Mpc), each 15 terms then P_11^real,
  f mu^2 P_cb, f^2 mu^4 P_cb.

Galaxy-lensing tables (real space, per node, for fisher3d.py's Limber): REPT b1b2, b1bs, b1b3, a0 and
baccoemu P_11, P_1delta, P_1delta2, P_1s2, P_1lap.

  python nl_truth2.py DC.npz OUT.npz     (velocileptors, baccoemu, pyccl, camb)
"""

from __future__ import annotations

import sys
import time

import numpy as np

COSMO = dict(logA=3.044, omch2=0.12057, ombh2=0.0219961, h=0.67, n_s=0.96, m_nu=0.06)
CONFIGS = ["bins5", "shells10", "shells20"]
NCOL = 15
COLS = [
    "1",
    "b1",
    "b1b1",
    "b2",
    "b1b2",
    "b2b2",
    "bs",
    "b1bs",
    "b2bs",
    "bsbs",
    "b3",
    "b1b3",
    "a0",
    "a2",
    "a4",
]
KAI = [
    "Plin",
    "fmu2Plin",
    "f2mu4Plin",
    "Treal_b1b1",
    "k2mu2_f2mu4Plin",
    "k2mu2_2fmu2Plin",
    "k2mu2Plin",
]
# name -> (f factor, d logA, d omch2, d h, d n_s)
REPT_VAR = {
    "rept": (1.0, 0.0),
    "rept_fp": (1.02, 0.0),
    "rept_fm": (0.98, 0.0),
    "rept_Ap": (1.0, 0.02),
    "rept_Am": (1.0, -0.02),
}
REPT_VAR = {k: v + (0.0, 0.0, 0.0) for k, v in REPT_VAR.items()}
FGRID = [0.4, 0.6, 0.8, 1.2, 1.4, 1.6]
REPT_VAR.update({f"rept_f{x:.1f}": (x, 0.0, 0.0, 0.0, 0.0) for x in FGRID})
REPT_VAR.update(
    {
        "rept_A+0.1": (1.0, 0.1, 0, 0, 0),
        "rept_A-0.1": (1.0, -0.1, 0, 0, 0),
        "rept_oc+": (1.0, 0, 0.006, 0, 0),
        "rept_oc-": (1.0, 0, -0.006, 0, 0),
        "rept_oc++": (1.0, 0, 0.018, 0, 0),
        "rept_h+": (1.0, 0, 0, 0.02, 0),
        "rept_h-": (1.0, 0, 0, -0.02, 0),
        "rept_ns+": (1.0, 0, 0, 0, 0.02),
        "rept_ns-": (1.0, 0, 0, 0, -0.02),
    }
)
FOG = {"bacco_nofog": (0.0, 1.0), "bacco_fid": (0.15, 0.3), "bacco_strong": (0.3, 0.2)}
# FoG damping for the template, a function of k_par = k mu alone, so applied inside the projection: each REPT variant's
# 15 power columns times D(k_par; s), s = sigma_v^2 in (Mpc/h)^2 (both forms are 1 - k_par^2 s to leading order, the c_v
# term). Groups "<variant>@<form><s>"; the DAMP_CHECK values (fiducial variant only) test the sampler's spline in s.
DAMP_FORMS = {
    "g": lambda kp, s: np.exp(-(kp**2) * s),
    "l": lambda kp, s: 1 / (1 + kp**2 * s),
}
DAMP_S = [1.0, 2.5, 5.0, 10.0, 20.0, 40.0]
DAMP_CHECK = [3.5, 7.0, 15.0, 30.0]
PAIRS = [(p, q) for p in range(5) for q in range(p, 5)]  # baccoemu's term order
DCHI, KPMAX, DKP = 2.0, 0.64, 0.001
KTAPER = (0.45, 0.62)
NNODE = 36
ELLS = np.unique(np.round(np.geomspace(10, 340, 44)).astype(int))
MUS = np.linspace(0, 1, 21)


def bands():
    root = np.linspace(np.sqrt(10), np.sqrt(2000), 41)
    e = np.round(root**2).astype(int)
    ell = np.arange(2601)
    out = np.zeros((40, 2601))
    for i in range(40):
        s = slice(e[i], e[i + 1])
        out[i, s] = (2 * ell[s] + 1) / np.sum(2 * ell[s] + 1)
    return out


def main(dcpath, out):
    import baccoemu
    import pyccl
    from scipy.special import legendre
    from velocileptors.EPT.ept_fullresum_fftw import REPT

    t0 = time.time()
    h = COSMO["h"]
    As = 1e-10 * np.exp(COSMO["logA"])

    def mk(A, doc=0.0, dh=0.0, dns=0.0):
        hh = h + dh
        return pyccl.Cosmology(
            Omega_c=(COSMO["omch2"] + doc) / hh**2,
            Omega_b=COSMO["ombh2"] / hh**2,
            h=hh,
            n_s=COSMO["n_s"] + dns,
            A_s=A,
            m_nu=COSMO["m_nu"],
            transfer_function="boltzmann_camb",
        )

    cosmo = mk(As)
    cvar = {v[2:]: mk(As, *v[2:]) for v in REPT_VAR.values() if any(v[2:])}
    dc = np.load(dcpath)
    ZG = dc["ZG"]
    dzg = ZG[1] - ZG[0]
    zf = np.linspace(0, 1.2, 4000)
    chif = pyccl.comoving_radial_distance(cosmo, 1 / (1 + zf)) * h
    chi = np.arange(DCHI, np.interp(ZG[-1] + dzg, zf, chif), DCHI)
    zc = np.interp(chi, chif, zf)
    N = len(chi)
    nodes = np.linspace(chi[0], chi[-1], NNODE)
    zn = np.interp(nodes, chif, zf)
    kl = np.geomspace(1e-4, 10, 3000)

    groups = {}  # name -> dict(k, tab (node, nk, nmu, ncol))
    gm_rept, gm_bacco = [], []
    rtabs = {v: [] for v in REPT_VAR}
    for z in zn:
        a = 1 / (1 + z)
        p0 = pyccl.linear_matter_power(cosmo, kl * h, a) * h**3
        f0 = float(pyccl.growth_rate(cosmo, a))
        for v, (fx, dlA, *dc_) in REPT_VAR.items():
            if any(dc_):  # P(k) in h/Mpc of the shifted cosmology, f its own
                cv = cvar[tuple(dc_)]
                hv = h + dc_[1]
                p = pyccl.linear_matter_power(cv, kl * hv, a) * hv**3
                f = float(pyccl.growth_rate(cv, a)) * fx
            else:
                p = p0 * np.exp(dlA)
                f = f0 * fx
            rept = REPT(kl, p, kmin=1e-3, kmax=KPMAX + 0.05, nk=220, threads=1)
            kv = rept.kv
            T = np.stack(
                [
                    rept.compute_redshift_space_power_table_at_mu(f, m)[:, :NCOL]
                    for m in MUS
                ],
                1,
            )
            R = rept.compute_redshift_space_power_table_at_mu(0.0, 0.0)[:, :NCOL]
            for c in (5, 8, 9):  # shot-noise-like constants out
                T[:, :, c] -= R[0, c]
                R[:, c] -= R[0, c]
            pl = np.interp(kv, kl, p)
            kai = np.stack(
                [
                    np.broadcast_to(pl[:, None], (len(kv), len(MUS))),
                    f * MUS[None] ** 2 * pl[:, None],
                    f**2 * MUS[None] ** 4 * pl[:, None],
                    np.broadcast_to(R[:, 2][:, None], (len(kv), len(MUS))),
                ],
                -1,
            )
            k2 = (kv[:, None] * MUS[None]) ** 2 * pl[:, None]
            kai = np.concatenate(
                [
                    kai,
                    np.stack(
                        [k2 * f**2 * MUS[None] ** 4, k2 * 2 * f * MUS[None] ** 2, k2],
                        -1,
                    ),
                ],
                -1,
            )
            rtabs[v].append(np.concatenate([T, kai], -1))
            if v == "rept":
                gm_rept.append(np.stack([R[:, 4], R[:, 7], R[:, 11], R[:, 12]]))
    for v in REPT_VAR:
        groups[v] = dict(k=kv, tab=np.array(rtabs[v]))
    print(
        f"[rept] {NNODE} nodes x {len(REPT_VAR)} variants, {time.time() - t0:.0f}s",
        flush=True,
    )

    ez = baccoemu.Lbias_expansion_RSD(verbose=False)
    er = baccoemu.Lbias_expansion(verbose=False)
    elin = baccoemu.Matter_powerspectrum(
        linear=True,
        smeared_bao=False,
        nonlinear_boost=False,
        baryonic_boost=False,
        verbose=False,
    )
    par = dict(
        omega_cold=(COSMO["omch2"] + COSMO["ombh2"]) / h**2,
        omega_baryon=COSMO["ombh2"] / h**2,
        A_s=As,
        hubble=h,
        ns=COSMO["n_s"],
        neutrino_mass=COSMO["m_nu"],
        w0=-1.0,
        wa=0.0,
    )
    kb = np.geomspace(0.0105, 0.64, 140)
    klo = np.geomspace(1e-3, 0.0105, 25)[:-1]
    kball = np.r_[klo, kb]
    L = np.array([legendre(ell)(MUS) for ell in (0, 2, 4)])  # (3, nmu)
    bz = {g: [] for g in FOG}
    print(f"[bacco] emulators loaded {time.time() - t0:.0f}s", flush=True)
    for z in zn:
        a = 1 / (1 + z)
        _, pz = ez.get_nonlinear_pnn(k=kb, expfactor=a, **par)
        _, pr = er.get_nonlinear_pnn(k=kb, expfactor=a, **par)
        pz, pr = np.array(pz), np.array(pr)  # (3, 15, nk), (15, nk)
        P2 = np.einsum("lm,lck->kmc", L, pz)  # (nk, nmu, 15)
        pl = pyccl.linear_matter_power(cosmo, kball * h, a) * h**3

        def ext(x):
            return np.concatenate(
                [
                    x[:1]
                    * (pl[: len(klo)] / pl[len(klo)]).reshape(
                        (-1,) + (1,) * (x.ndim - 1)
                    ),
                    x,
                ],
                0,
            )

        P2 = ext(P2)
        r11 = ext(pr[0])
        _, pcb = elin.get_linear_pk(k=kball, expfactor=a, cold=True, **par)
        f = float(pyccl.growth_rate(cosmo, a))
        kcb = np.stack(
            [f * MUS[None] ** 2 * pcb[:, None], f**2 * MUS[None] ** 4 * pcb[:, None]],
            -1,
        )
        for g, (fs, lam) in FOG.items():
            D = (
                (1 - fs) + fs * lam**2 / (lam**2 + (kball[:, None] * MUS[None]) ** 2)
            ) ** 2
            bz[g].append(
                np.concatenate(
                    [
                        P2 * D[..., None],
                        np.broadcast_to(r11[:, None, None], (len(kball), len(MUS), 1)),
                        kcb,
                    ],
                    -1,
                )
            )
        gm_bacco.append(ext(pr[:5].T).T)  # P_11, P_1d, P_1d2, P_1s2, P_1lap: (5, nk)
    for g in FOG:
        groups[g] = dict(
            k=kball, tab=np.array(bz[g])
        )  # 15 terms, P_11^real, f mu^2 P_cb, f^2 mu^4 P_cb
    for fm in DAMP_FORMS:
        for v in REPT_VAR:
            for sv in DAMP_S + (DAMP_CHECK if v == "rept" else []):
                groups[f"{v}@{fm}{sv:g}"] = dict(parent=v, form=fm, s=sv)
    print(f"[bacco] {NNODE} nodes, {time.time() - t0:.0f}s", flush=True)

    names = list(groups)
    ncols = {
        g: NCOL if "parent" in groups[g] else groups[g]["tab"].shape[-1] for g in names
    }
    offs = np.cumsum([0] + [ncols[g] for g in names])
    ncol = int(offs[-1])

    kp = np.arange(0, KPMAX + DKP / 2, DKP)
    wk = np.full(len(kp), DKP)
    wk[0] /= 2
    dgrid = np.arange(N) * DCHI
    COS = np.cos(np.outer(kp, dgrid)) * (wk / np.pi)[:, None]
    lo, hi = KTAPER

    def taper(k):
        return np.where(
            k < lo,
            1.0,
            np.where(k > hi, 0.0, 0.5 * (1 + np.cos(np.pi * (k - lo) / (hi - lo)))),
        )

    def xi_cols(n, ell):
        kperp = (ell + 0.5) / nodes[n]
        k = np.hypot(kperp, kp)
        mu = kp / k
        tp = taper(k)
        y = np.clip(mu * (len(MUS) - 1), 0, len(MUS) - 1.000001)
        j0 = y.astype(int)
        fy = y - j0
        rows, base = [], {}
        for g in names:
            if "parent" in groups[g]:
                gd = groups[g]
                rows.append(
                    base[gd["parent"]][:, :NCOL]
                    * DAMP_FORMS[gd["form"]](kp, gd["s"])[:, None]
                )
                continue
            kv, T = groups[g]["k"], groups[g]["tab"][n]
            x = np.clip(
                np.interp(np.log(k), np.log(kv), np.arange(len(kv))),
                0,
                len(kv) - 1.000001,
            )
            i0 = x.astype(int)
            fx = x - i0
            Tk = (
                ((1 - fx) * (1 - fy))[:, None] * T[i0, j0]
                + ((1 - fx) * fy)[:, None] * T[i0, j0 + 1]
                + (fx * (1 - fy))[:, None] * T[i0 + 1, j0]
                + (fx * fy)[:, None] * T[i0 + 1, j0 + 1]
            )
            base[g] = Tk * tp[:, None]
            rows.append(base[g])
        return np.concatenate(rows, 1).T @ COS

    ii, jj = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    dab = np.abs(ii - jj).ravel()
    cbar = (chi[ii] + chi[jj]).ravel() / 2
    pos = np.interp(cbar, nodes, np.arange(NNODE))
    n0 = np.clip(pos.astype(int), 0, NNODE - 2)
    w1 = pos - n0
    w0 = 1 - w1
    inv2 = 1 / cbar**2
    conf = {}
    for name in CONFIGS:
        K = dc[f"{name}/K"]
        W = (
            np.array([np.interp(zc, ZG, k / dzg, left=0, right=0) for k in K])
            * np.gradient(zc, chi)
            * DCHI
        )
        W /= W.sum(1, keepdims=True)
        nt = len(W)
        prs = [(a, b) for a in range(nt) for b in range(a, nt)]
        A = np.zeros((len(prs), NNODE, N))
        for p, (a, b) in enumerate(prs):
            m = np.outer(W[a], W[b]).ravel() * inv2
            A[p] = (
                np.bincount(n0 * N + dab, m * w0, NNODE * N)
                + np.bincount((n0 + 1) * N + dab, m * w1, NNODE * N)
            ).reshape(NNODE, N)
        conf[name] = dict(W=W, prs=prs, A=A)

    Cc = {name: np.zeros((len(ELLS), ncol, len(conf[name]["prs"]))) for name in CONFIGS}
    for il, ell in enumerate(ELLS):
        X = np.array([xi_cols(n, ell) for n in range(NNODE)])
        for name in CONFIGS:
            Cc[name][il] = np.einsum("pnd,ncd->cp", conf[name]["A"], X, optimize=True)
        if il % 10 == 0:
            print(
                f"[l] {ell} ({il + 1}/{len(ELLS)}) {time.time() - t0:.0f}s", flush=True
            )

    W5 = bands()[:, : ELLS[-1] + 1]
    ell_all = np.arange(ELLS[-1] + 1)
    damp = [
        (g, groups[g]["parent"], groups[g]["form"], groups[g]["s"])
        for g in names
        if "parent" in groups[g]
    ]
    save = dict(
        ELLS=ELLS,
        groups=np.array(names),
        offs=offs,
        rept_var=np.array([REPT_VAR[g] for g in names if g in REPT_VAR], float),
        cols=np.array(COLS),
        kai=np.array(KAI),
        nodes_z=zn,
        damp_group=np.array([d[0] for d in damp]),
        damp_parent=np.array([d[1] for d in damp]),
        damp_form=np.array([d[2] for d in damp]),
        damp_s=np.array([d[3] for d in damp]),
        damp_grid=np.array(DAMP_S),
        gm_k_rept=groups["rept"]["k"],
        gm_rept=np.array(gm_rept),
        gm_k_bacco=kball,
        gm_bacco=np.array(gm_bacco),
        fog=np.array([FOG[g] for g in FOG]),
        ZG=ZG,
        bands_lmax=ELLS[-1],
    )
    li = np.interp(np.log(np.maximum(ell_all, 1)), np.log(ELLS), np.arange(len(ELLS)))
    i0 = np.clip(li.astype(int), 0, len(ELLS) - 2)
    fx = li - i0
    on = ell_all >= ELLS[0]
    for name in CONFIGS:
        prs = conf[name]["prs"]
        nt = len(conf[name]["W"])
        Cband = np.zeros((ncol, W5.shape[0], nt, nt))
        for c0 in range(0, ncol, 128):  # in chunks: all columns at every l is ~10 GB
            cs = slice(c0, min(c0 + 128, ncol))
            full = np.zeros((cs.stop - c0, nt, nt, len(ELLS)))
            for p, (a, b) in enumerate(prs):
                full[:, a, b] = full[:, b, a] = Cc[name][:, cs, p].T
            allc = full[..., i0] * (1 - fx) + full[..., i0 + 1] * fx
            allc[..., ~on] = 0
            Cband[cs] = np.einsum("bl,cijl->cbij", W5, allc)
        save[f"{name}/Cband"] = Cband
    np.savez_compressed(out, **save)
    print(f"[done] {out} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
