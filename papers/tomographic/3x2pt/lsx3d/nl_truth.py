#!/usr/bin/env python
"""A nonlinear 'truth' for the LSx galaxy spectra, as a difference from the linear template.

The template the 3x2pt fits (fisher3d.py) is, for galaxy tracers a, b,

    P_T(k, mu) = b_a b_b P_HM(k) + [(b_a + b_b) f mu^2 + f^2 mu^4] P_lin(k)

(CLOE's Limber C(b^2 P_HM) plus the linear-Kaiser part of dC). The truth replaces the bias and
the redshift-space part by one-loop EPT with IR resummation (velocileptors REPT): b2, bs, b3,
the counterterm alpha0, Fingers of God. Its b1^2 one-loop matter part is taken to be what HMcode
already gives, so the truth is

    P_true - P_T = sum_c coef_c(a, b) T_c(k, mu) D_FoG(k mu)
                   - b_a b_b T_b1^2(k; f=0) - [(b_a + b_b) f mu^2 + f^2 mu^4] P_lin(k),

with T_c the REPT bias table (cross spectra take the symmetrised bilinear coefficients). The
k -> 0 constants of the b2^2, b2 bs, bs^2 columns are subtracted (they are shot noise).

Projection: flat-sky, non-Limber, any P(k, mu):

    C_ab(l) = int dchi1 dchi2 W_a W_b / chibar^2 (1/pi) int_0^inf dk_par cos(k_par dchi) P(k_perp, k_par; z(chibar)),
    k_perp = (l + 1/2) / chibar,

on a uniform chi grid, P interpolated linearly in chibar between REPT nodes. Each table column is
projected without its coefficient (C_c,ab), so any truth is a cheap combination afterwards.
Galaxy-lensing: the real-space g-m tables T_b1b2 and T_b1bs per node are saved for fisher3d.py to
project in Limber (Delta P_gm = b2/2 T_b1b2 + bs/2 T_b1bs + alpha0/2 T_alpha0).

Validation columns: P_lin, f mu^2 P_lin, f^2 mu^4 P_lin, and the Limber P_lin, so the linear-Kaiser
correction can be checked against rsd_correction.py's exact dC.

  python nl_truth.py DC.npz OUT.npz      (needs velocileptors, pyccl, camb)
"""

from __future__ import annotations

import sys
import time

import numpy as np

COSMO = dict(logA=3.044, omch2=0.12057, ombh2=0.0219961, h=0.67, n_s=0.96, m_nu=0.06)
CONFIGS = ["bins5", "shells10", "shells20"]
SIGV = [0.0, 4.0, 7.0]  # FoG dispersions, Mpc/h (Lorentzian in k_par)
NCOL = 13  # REPT columns kept: 1, b1, b1^2, b2, b1b2, b2^2, bs, b1bs, b2bs, bs^2, b3, b1b3, alpha0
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
]
EXTRA = ["Plin", "fmu2Plin", "f2mu4Plin", "Treal_b1b1"]
DCHI, KPMAX, DKP = 2.0, 0.7, 0.001
KTAPER = (0.5, 0.7)
NNODE = 36
ELLS = np.unique(np.round(np.geomspace(10, 340, 44)).astype(int))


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
    import pyccl
    from velocileptors.EPT.ept_fullresum_fftw import REPT

    t0 = time.time()
    h = COSMO["h"]
    cosmo = pyccl.Cosmology(
        Omega_c=COSMO["omch2"] / h**2,
        Omega_b=COSMO["ombh2"] / h**2,
        h=h,
        n_s=COSMO["n_s"],
        A_s=1e-10 * np.exp(COSMO["logA"]),
        m_nu=COSMO["m_nu"],
        transfer_function="boltzmann_camb",
    )
    dc = np.load(dcpath)
    ZG = dc["ZG"]
    dzg = ZG[1] - ZG[0]
    zf = np.linspace(0, 1.2, 4000)
    chif = pyccl.comoving_radial_distance(cosmo, 1 / (1 + zf)) * h
    chi = np.arange(
        DCHI, np.interp(ZG[-1] + dzg, zf, chif), DCHI
    )  # uniform chi grid, Mpc/h
    zc = np.interp(chi, chif, zf)
    N = len(chi)

    # REPT tables at nodes in chi
    nodes = np.linspace(chi[0], chi[-1], NNODE)
    zn = np.interp(nodes, chif, zf)
    kl = np.geomspace(1e-4, 10, 3000)
    mus = np.linspace(0, 1, 21)
    tabs, treal, gm, plin_n, fn = [], [], [], [], []
    for z in zn:
        a = 1 / (1 + z)
        p = pyccl.linear_matter_power(cosmo, kl * h, a) * h**3
        f = float(pyccl.growth_rate(cosmo, a))
        rept = REPT(kl, p, kmin=1e-3, kmax=KPMAX + 0.05, nk=220, threads=1)
        kv = rept.kv
        T = np.stack(
            [
                rept.compute_redshift_space_power_table_at_mu(f, m)[:, :NCOL]
                for m in mus
            ],
            1,
        )  # (nk, nmu, ncol)
        R = rept.compute_redshift_space_power_table_at_mu(0.0, 0.0)[:, :NCOL]
        for c in (5, 8, 9):  # shot-noise-like constants out
            T[:, :, c] -= R[0, c]
            R[:, c] -= R[0, c]
        tabs.append(T)
        treal.append(R[:, 2])
        plin_n.append(np.interp(kv, kl, p))
        fn.append(f)
        gm.append(np.stack([R[:, 4], R[:, 7], R[:, 12]]))  # b1b2, b1bs, alpha0 at f = 0
    tabs, treal, plin_n, fn, gm = map(np.array, (tabs, treal, plin_n, fn, gm))
    print(
        f"[rept] {NNODE} nodes z {zn[0]:.3f}-{zn[-1]:.3f}, {time.time() - t0:.0f}s",
        flush=True,
    )

    kp = np.arange(0, KPMAX + DKP / 2, DKP)
    wk = np.full(len(kp), DKP)
    wk[0] /= 2
    dgrid = np.arange(N) * DCHI
    COS = np.cos(np.outer(kp, dgrid)) * (wk / np.pi)[:, None]  # (nkp, N)
    lkv = np.log(kv)

    def taper(k):
        lo, hi = KTAPER
        return np.where(
            k < lo,
            1.0,
            np.where(k > hi, 0.0, 0.5 * (1 + np.cos(np.pi * (k - lo) / (hi - lo)))),
        )

    def xi_cols(n, ell):
        """xi_c(d) for every projected column at node n: (ncol_total, N)."""
        kperp = (ell + 0.5) / nodes[n]
        k = np.hypot(kperp, kp)
        mu = kp / k
        x = np.clip(
            np.interp(np.log(k), lkv, np.arange(len(kv))), 0, len(kv) - 1.000001
        )
        i0 = x.astype(int)
        fx = x - i0
        y = np.clip(mu * (len(mus) - 1), 0, len(mus) - 1.000001)
        j0 = y.astype(int)
        fy = y - j0
        T = tabs[n]
        Tk = (
            ((1 - fx) * (1 - fy))[:, None] * T[i0, j0]
            + ((1 - fx) * fy)[:, None] * T[i0, j0 + 1]
            + (fx * (1 - fy))[:, None] * T[i0 + 1, j0]
            + (fx * fy)[:, None] * T[i0 + 1, j0 + 1]
        )  # (nkp, ncol)
        tp = taper(k)
        pl = (1 - fx) * plin_n[n][i0] + fx * plin_n[n][i0 + 1]
        tr = (1 - fx) * treal[n][i0] + fx * treal[n][i0 + 1]
        f = fn[n]
        rows = []
        for sv in SIGV:
            D = 1.0 / (1 + 0.5 * (kp * sv) ** 2)
            rows.append(Tk * (D * tp)[:, None])
        ext = np.stack([pl, f * mu**2 * pl, f**2 * mu**4 * pl, tr], 1) * tp[:, None]
        M = np.concatenate(rows + [ext], 1)  # (nkp, ncol_total)
        return M.T @ COS

    ncol = NCOL * len(SIGV) + len(EXTRA)

    # pair-separation weights per configuration: A_ab(node, |d|)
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
        K = dc[f"{name}/K"]  # sum 1 over ZG cells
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
        # Limber of P_lin for the validation: sum_i W_a W_b / (chi^2 dchi) P_lin(l/chi, z)
        conf[name] = dict(W=W, prs=prs, A=A)
        print(
            f"[A] {name}: {nt} tracers, {len(prs)} pairs, {time.time() - t0:.0f}s",
            flush=True,
        )

    Cc = {name: np.zeros((len(ELLS), ncol, len(conf[name]["prs"]))) for name in CONFIGS}
    for il, ell in enumerate(ELLS):
        X = np.array([xi_cols(n, ell) for n in range(NNODE)])  # (node, ncol, N)
        for name in CONFIGS:
            Cc[name][il] = np.einsum("pnd,ncd->cp", conf[name]["A"], X, optimize=True)
        if il % 10 == 0:
            print(
                f"[l] {ell} ({il + 1}/{len(ELLS)}) {time.time() - t0:.0f}s", flush=True
            )

    # Limber P_lin per config, at ELLS
    plin_chi = np.array(
        [
            pyccl.linear_matter_power(
                cosmo, np.clip((ELLS + 0.5) / c, 1e-4, 50) * h, 1 / (1 + z)
            )
            * h**3
            for c, z in zip(chi, zc)
        ]
    )  # (N, nl)
    W5 = bands()[:, : ELLS[-1] + 1]
    ell_all = np.arange(ELLS[-1] + 1)
    save = dict(
        ELLS=ELLS,
        cols=np.array(COLS),
        extra=np.array(EXTRA),
        sigv=np.array(SIGV),
        nodes_z=zn,
        gm_k=kv,
        gm_tab=gm,
        ZG=ZG,
        bands_lmax=ELLS[-1],
    )
    for name in CONFIGS:
        W, prs = conf[name]["W"], conf[name]["prs"]
        lim = np.array(
            [
                np.einsum(
                    "i,i,il->l", W[a], W[b], plin_chi / (chi[:, None] ** 2 * DCHI)
                )
                for a, b in prs
            ]
        )  # (pairs, nl)
        nt = len(W)
        full = np.zeros((ncol + 1, nt, nt, len(ELLS)))
        for p, (a, b) in enumerate(prs):
            full[:ncol, a, b] = full[:ncol, b, a] = Cc[name][:, :, p].T
            full[ncol, a, b] = full[ncol, b, a] = lim[p]
        # band averages: interpolate in log l onto every l, then the recipe's bands (l < 10 -> 0)
        li = np.interp(
            np.log(np.maximum(ell_all, 1)), np.log(ELLS), np.arange(len(ELLS))
        )
        i0 = np.clip(li.astype(int), 0, len(ELLS) - 2)
        fx = li - i0
        on = ell_all >= ELLS[0]
        allc = full[..., i0] * (1 - fx) + full[..., i0 + 1] * fx
        allc[..., ~on] = 0
        save[f"{name}/Cband"] = np.einsum(
            "bl,cijl->cbij", W5, allc
        )  # (ncol+1, 40, nt, nt)
        for k in ("bias", "bin", "zbar", "n_sr"):
            save[f"{name}/{k}"] = dc[f"{name}/{k}"]
    np.savez_compressed(out, **save)
    print(f"[done] {out} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
