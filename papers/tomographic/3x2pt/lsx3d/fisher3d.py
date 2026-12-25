#!/usr/bin/env python
"""UNIONS v2 x LSx 3x2pt Fisher with the lens clustering at several radial resolutions.

Theory: sp_validation's CLOE JAX `Theory` (cosmopower HMcode-2020 + feedback, NLA, Limber,
magnification, n(z) shift and stretch) on the recipe of the magnification thread with the measured
lens n(z) (forecast_nz/lsx/recipe.yaml), the lens tracers replaced by the kernels of
rsd_correction.py, plus that file's correction dC to the galaxy spectra (non-Limber projection
and linear Kaiser RSD, with a growth-rate amplitude A_f). Cuts: the recipe's `first` (shear
300 < l < 1600; lenses 20 < l < k_max chi(<z>), k_max 0.2 GG, 0.15 GL; the recipe's lens-source
pairs, by each tracer's 0.1 bin), with every galaxy cross spectrum kept unless `autos`.

Covariance: Gaussian per band (Knox), noise 1/n for counts and sigma_e^2/n_eff for shear, the
lens footprint for any spectrum with a lens leg and the source one otherwise (overlap f_min /
(f_ab f_cd)). Priors as forecast.fisher: Gaussian widths, flat (max - min)/sqrt 12.

Parameters are tied per 0.1 bin (Delta z, stretch, magnification slope; bias per 0.1 bin, or
per 0.05 slice as a variant); A_f only enters dC.

  python fisher3d.py DC.npz OUT.json   (spv env)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

_MAGNIFICATION = Path(__file__).resolve().parent.parent / "magnification"
RECIPE = str(_MAGNIFICATION / "results_nz" / "lsx" / "recipe.yaml")
SLOPES = str(_MAGNIFICATION / "lsx_bin_slopes.json")
ARCMIN2_PER_SR = (180 * 60 / np.pi) ** 2
CONFIGS = ["cail5", "bins5", "shells10", "shells20", "shells40", "split20x3"]
COSMO = ["logA", "omch2", "ombh2", "h", "n_s", "HMCode_logT_AGN"]


def setup(dc, name, sv):
    """Tracer kernels on one uniform grid, densities, the tracer -> bin/slice maps."""
    z = np.arange(0.001, 4.0, 0.001)
    nz = {}
    for i in range(sv.n_source):
        nz[f"L{i}"] = (z, np.interp(z, sv.z, sv.nz[f"l{i}"], left=0, right=0))
    if name == "cail5":  # the recipe's measured lens n(z)
        for i in range(5):
            nz[f"G{i}"] = (z, np.interp(z, sv.z, sv.nz[f"g{i}"], left=0, right=0))
        n_sr = sv.lens_density * ARCMIN2_PER_SR
        bins = np.arange(5)
        slices = 2 * bins
        zbar = np.array(
            [
                np.trapezoid(z * nz[f"G{i}"][1], z) / np.trapezoid(nz[f"G{i}"][1], z)
                for i in range(5)
            ]
        )
    else:
        ZG, K = dc["ZG"], dc[f"{name}/K"]
        for i, k in enumerate(K):
            nz[f"G{i}"] = (z, np.interp(z, ZG, k, left=0, right=0))
        n_sr, bins, slices, zbar = (
            dc[f"{name}/{x}"] for x in ("n_sr", "bin", "slice", "zbar")
        )
    return (
        nz,
        np.asarray(n_sr, float),
        np.asarray(bins, int),
        np.asarray(slices, int),
        np.asarray(zbar),
    )


def run(dc, name, sv, autos=False, nl=None):
    import jax
    import jax.numpy as jnp
    import pyccl
    from sp_validation.cloe.vector import Block, Theory, Vector

    jax.config.update("jax_enable_x64", True)
    nz, n_sr, bins, slices, zbar = setup(dc, name, sv)
    nG, nL = len(n_sr), sv.n_source
    ref = sv.reference
    cosmo = pyccl.Cosmology(
        Omega_c=ref["Omega_c"],
        Omega_b=ref["Omega_b"],
        h=ref["h"],
        n_s=ref["n_s"],
        A_s=ref["A_s"],
        m_nu=ref["m_nu"],
    )
    chi = pyccl.comoving_radial_distance(cosmo, 1 / (1 + zbar)) * ref["h"]  # Mpc/h
    op = sv.binning
    leff = op @ np.arange(op.shape[1])
    nb = len(leff)
    cuts = sv["cuts"]["first"]
    allowed = {tuple(p) for p in cuts["lens_source_pairs"]}
    kG, kL = cuts["lens_k_max"]["GG"], cuts["lens_k_max"]["GL"]
    lo, hi = cuts["shear"]

    # the data vector: pairs and kept bands
    GG = [(i, j) for i in range(nG) for j in range(i, nG) if (i == j or not autos)]
    GL = [(i, s) for i in range(nG) for s in range(nL) if (int(bins[i]), s) in allowed]
    LL = [(s, t) for s in range(nL) for t in range(s, nL)]
    keepGG = np.array([(leff > 20) & (leff < kG * min(chi[i], chi[j])) for i, j in GG])
    keepGL = np.array([(leff > 20) & (leff < kL * chi[i]) for i, _ in GL])
    keepLL = np.array([(leff > lo) & (leff < hi) for _ in LL])
    blocks = [
        Block("gg", [(f"G{i}", f"G{j}") for i, j in GG], op, keepGG),
        Block("gl", [(f"G{i}", f"L{s}") for i, s in GL], op, keepGL),
        Block("ll", [(f"L{s}", f"L{t}") for s, t in LL], op, keepLL),
    ]
    probe = sv["probe"]
    vec = Vector(
        blocks,
        nz,
        ia_z_pivot=probe["ia_z_pivot"],
        magnification=probe["magnification"],
        engine=probe["engine"],
    )
    elems = (
        [("gg", p, b) for p, k in zip(GG, keepGG) for b in np.flatnonzero(k)]
        + [("gl", p, b) for p, k in zip(GL, keepGL) for b in np.flatnonzero(k)]
        + [("ll", p, b) for p, k in zip(LL, keepLL) for b in np.flatnonzero(k)]
    )
    assert len(elems) == len(vec.indices)

    # parameters: tracer level (what Theory reads) and the tied ones (what the Fisher varies)
    sl = json.loads(Path(SLOPES).read_text())["bins_overlap"]
    s_eff = np.array([sl[f"L{g + 1}"]["s_eff"] for g in range(5)])
    s_err = np.array([sl[f"L{g + 1}"]["s_eff_err"] for g in range(5)])
    bias5 = np.asarray(sv["lenses"]["bias"], float)
    truth = sv.truth
    tracer_names = (
        COSMO
        + ["A_IA", "eta_IA"]
        + [f"m_{s}" for s in range(nL)]
        + [f"delta_z_L_{s}" for s in range(nL)]
    )
    tracer_names += [
        f"{p}_{i}"
        for p in ("bias", "mag_slope", "delta_z_G", "stretch_G")
        for i in range(nG)
    ]
    t0 = {n: truth[n] for n in COSMO + ["A_IA", "eta_IA"]}
    t0.update(
        {f"m_{s}": 0.0 for s in range(nL)}, **{f"delta_z_L_{s}": 0.0 for s in range(nL)}
    )
    for i in range(nG):
        t0[f"bias_{i}"] = bias5[bins[i]]
        t0[f"mag_slope_{i}"] = s_eff[bins[i]]
        t0[f"delta_z_G_{i}"] = 0.0
        t0[f"stretch_G_{i}"] = 1.0
    group = (
        COSMO
        + ["A_IA", "eta_IA"]
        + [f"m_{s}" for s in range(nL)]
        + [f"delta_z_L_{s}" for s in range(nL)]
    )
    group += (
        [f"bias_s{k}" for k in range(10)]
        + [f"mag_b{g}" for g in range(5)]
        + [f"dzG_b{g}" for g in range(5)]
        + [f"stG_b{g}" for g in range(5)]
        + [f"dzG_t{i}" for i in range(nG)]
        + [f"stG_t{i}" for i in range(nG)]
        + ["A_f"]
    )  # A_f last
    T = np.zeros((len(tracer_names), len(group)))
    ti = {n: a for a, n in enumerate(tracer_names)}
    gi = {n: a for a, n in enumerate(group)}
    for n in group[: 6 + 2 + 2 * nL]:
        T[ti[n], gi[n]] = 1
    for i in range(nG):
        T[ti[f"bias_{i}"], gi[f"bias_s{slices[i]}"]] = 1
        T[ti[f"mag_slope_{i}"], gi[f"mag_b{bins[i]}"]] = 1
        T[ti[f"delta_z_G_{i}"], gi[f"dzG_b{bins[i]}"]] = 1
        T[ti[f"stretch_G_{i}"], gi[f"stG_b{bins[i]}"]] = 1
        T[ti[f"delta_z_G_{i}"], gi[f"dzG_t{i}"]] = (
            1  # per tracer, each about its own mean
        )
        T[ti[f"stretch_G_{i}"], gi[f"stG_t{i}"]] = 1
    base = np.array([t0[n] for n in tracer_names])
    th = Theory(
        vec, tracer_names, fixed=dict(m_nu=truth["m_nu"]), correction_reference=ref
    )
    Tj = jnp.asarray(T[:, :-1])  # A_f is not a Theory parameter

    def model(g):
        return th.model(jnp.asarray(base) + Tj @ g)

    g0 = jnp.zeros(len(group) - 1)
    jvp = jax.jit(
        lambda v: jax.jvp(model, (g0,), (v,))[1]
    )  # one tangent at a time: bounded memory
    J = np.stack([np.asarray(jvp(jnp.eye(len(g0))[a])) for a in range(len(g0))], axis=1)
    J = np.c_[J, np.zeros(len(J))]
    dder = np.asarray(jax.jacfwd(lambda g: th.derived(jnp.asarray(base) + Tj @ g))(g0))
    dder = np.c_[dder, np.zeros(3)]
    if nl is not None:  # one-loop nuisances, filled by nl_shifts / loop_shifts
        extra = [
            f"{q}_b{g}"
            for g in range(5)
            for q in (NUIS if "groups" in nl.files else ("b2", "bs"))
        ]
        group += extra
        J = np.c_[J, np.zeros((len(J), len(extra)))]
        dder = np.c_[dder, np.zeros((3, len(extra)))]
        gi = {n: a for a, n in enumerate(group)}

    # the covariance's spectra: every pair at every band, at the fiducial
    allpairs = [(a, b) for a in range(nG + nL) for b in range(a, nG + nL)]

    def lab(a):
        return f"G{a}" if a < nG else f"L{a - nG}"

    vall = Vector(
        [Block("cl", [(lab(a), lab(b)) for a, b in allpairs], op)],
        nz,
        ia_z_pivot=probe["ia_z_pivot"],
        magnification=probe["magnification"],
        engine=probe["engine"],
    )
    tall = Theory(
        vall, tracer_names, fixed=dict(m_nu=truth["m_nu"]), correction_reference=ref
    )
    Call = np.asarray(tall.model(jnp.asarray(base))).reshape(len(allpairs), nb)
    C = np.zeros((nb, nG + nL, nG + nL))
    for (a, b), c in zip(allpairs, Call):
        C[:, a, b] = C[:, b, a] = c
    Clim = C.copy()
    noise = np.r_[1 / n_sr, sv.sigma_e**2 / (sv.n_eff * ARCMIN2_PER_SR)]
    m = sv.masks()
    fg, fl = float(m["g"].mean()), float(m["l"].mean())
    ells = np.arange(op.shape[1])
    nmodes = np.array([((row > 0) * (2 * ells + 1)).sum() for row in op])

    # the 3D correction: dC and its derivatives in the tied parameters
    has_dc = name != "cail5"
    dC, ddC = np.zeros((nb, nG, nG)), {}
    if has_dc:
        lmaxdc = int(dc["bands_lmax"])
        DD, DR, RR = dc[f"{name}/DD"], dc[f"{name}/DR"], dc[f"{name}/RR"]
        b = np.array([t0[f"bias_{i}"] for i in range(nG)])
        dC = dc[f"{name}/tot"]
        ddC["logA"] = dC
        for p in ("omch2", "ombh2", "h", "n_s"):
            ddC[p] = dc[f"{name}/d_{p}"]
        for g in range(5):
            ddC[f"dzG_b{g}"] = dc[f"{name}/d_dz{g}"]
            ddC[f"stG_b{g}"] = dc[f"{name}/d_st{g}"]
        ddC["A_f"] = b[:, None] * DR + b[None, :] * np.swapaxes(DR, 1, 2) + 2 * RR
        for k in range(10):
            on = (slices == k).astype(float)
            if not on.any():
                continue
            X = on[:, None] * (b[None, :] * DD + DR)  # d/db_a of the a row
            ddC[f"bias_s{k}"] = X + np.swapaxes(X, 1, 2)
        for kind in ("dz", "st"):  # per tracer: d dC_ab = d_at X_tb + d_bt X_ta
            X = dc[f"{name}/X_{kind}"]
            for i in range(nG):
                arr = np.zeros_like(X)
                arr[:, i, :] += X[:, i, :]
                arr[:, :, i] += X[:, i, :]
                ddC[f"{kind}G_t{i}"] = arr
        upper = np.array([np.max(np.flatnonzero(row)) for row in op])
        # bands the correction does not cover (l > LMAX), or where its k integral (k < 0.6 h/Mpc) is
        # truncated (l > 0.4 chi): none is kept (GG l < 0.2 chi); zero them so the covariance is clean
        part = (upper[:, None, None] > lmaxdc) | (
            leff[:, None, None] > 0.4 * np.minimum.outer(chi, chi)[None]
        )
        dC = np.where(part, 0.0, dC)
        for n in ddC:
            ddC[n] = np.where(part, 0.0, ddC[n])
        C[:, :nG, :nG] += dC

    Ctot = C + np.diag(noise)[None]

    def f_pair(a, b):
        return fg if (a < nG or b < nG) else fl

    def idx(kind, p):
        return (
            (p[0], p[1])
            if kind == "gg"
            else ((p[0], nG + p[1]) if kind == "gl" else (nG + p[0], nG + p[1]))
        )

    Jdc = np.zeros_like(J)
    data_dc = np.zeros(len(elems))
    for e, (kind, p, b) in enumerate(elems):
        if kind == "gg" and has_dc:
            data_dc[e] = dC[b, p[0], p[1]]
            for n, arr in ddC.items():
                Jdc[e, gi[n]] = arr[b, p[0], p[1]]
    byband = {}
    for e, (kind, p, b) in enumerate(elems):
        byband.setdefault(b, []).append((e, idx(kind, p)))

    def fisher(Jm, sel=None, D=None):
        """F, and with a data shift D also J^T C^-1 D and D^T C^-1 D, over the elements in sel."""
        F = np.zeros((Jm.shape[1],) * 2)
        bv, chi2 = np.zeros(Jm.shape[1]), 0.0
        for b, lst in byband.items():
            if sel is not None:
                lst = [x for x in lst if sel[x[0]]]
                if not lst:
                    continue
            es = np.array([e for e, _ in lst])
            ab = [x for _, x in lst]
            A = np.array([x[0] for x in ab])
            B = np.array([x[1] for x in ab])
            Cb = Ctot[b]
            cov = (
                Cb[np.ix_(A, A)] * Cb[np.ix_(B, B)]
                + Cb[np.ix_(A, B)] * Cb[np.ix_(B, A)]
            ) / nmodes[b]
            fab = np.array([f_pair(x, y) for x, y in ab])
            cov *= np.minimum.outer(fab, fab) / np.outer(fab, fab)
            Jb = Jm[es]
            F += Jb.T @ np.linalg.solve(cov, Jb)
            if D is not None:
                y = np.linalg.solve(cov, D[es])
                bv += Jb.T @ y
                chi2 += float(D[es] @ y)
        return F if D is None else (F, bv, chi2)

    out = {}
    Jtot = J + Jdc
    F_on = fisher(Jtot)
    F_off = fisher(J)
    priors = sv.priors

    def width(p):
        return p["scale"] if p["dist"] == "norm" else (p["max"] - p["min"]) / 12**0.5

    def prior_diag(stretch, bias_per, opt):
        w = []
        for n in group:
            if n in priors:
                w.append(width(priors[n]))
            elif n.startswith("bias_s"):
                w.append(width(priors["bias_0"]))
            elif n.startswith("mag_b"):
                w.append(s_err[int(n[-1])])
            elif n.startswith("dzG_b"):
                w.append(width(priors["delta_z_G_0"]))
            elif n.startswith("stG_b"):
                w.append(stretch)
            elif n.startswith("dzG_t"):
                w.append(opt.get("dz_tr") or np.inf)
            elif n.startswith("stG_t"):
                w.append(opt.get("st_tr") or np.inf)
            elif n.split("_")[0] in NUIS:
                w.append(
                    NPRIOR[n.split("_")[0]]
                    if "groups" in (nl.files if nl is not None else ())
                    else np.inf
                )
            elif n == "A_f":
                w.append(np.inf)
            else:
                raise KeyError(n)
        return np.array(w, float)

    def errors(
        F,
        stretch=None,
        Af=False,
        bias_per="bin",
        dz_tr=None,
        st_tr=None,
        dz_bin=True,
        bv=None,
        nlb=False,
        pull=None,
        base=None,
        stepw=1.0,
    ):
        opt = dict(dz_tr=dz_tr, st_tr=st_tr)

        def use(n):
            if n == "A_f":
                return Af
            if n.startswith("stG_b"):
                return bool(stretch)
            if n.startswith("dzG_b"):
                return dz_bin
            if n.startswith("dzG_t"):
                return bool(dz_tr)
            if n.startswith("stG_t"):
                return bool(st_tr)
            if n.split("_")[0] in NUIS:
                return nlb is True or (
                    bool(nlb) and not isinstance(nlb, bool) and n.split("_")[0] in nlb
                )
            return True

        keep = [k for k, n in enumerate(group) if use(n)]
        names = [group[k] for k in keep]
        Fk = F[np.ix_(keep, keep)].copy()
        Dk = dder[:, keep]
        bk = None if bv is None else bv[keep]
        if bias_per == "bin":  # tie the two slices of each 0.1 bin
            M = np.eye(len(keep))
            cols, newnames = [], []
            for a, n in enumerate(names):
                if n.startswith("bias_s") and int(n[6:]) % 2 == 1:
                    continue
                v = np.zeros(len(keep))
                v[a] = 1
                if n.startswith("bias_s"):
                    k = int(n[6:])
                    if f"bias_s{k + 1}" in names:
                        v[names.index(f"bias_s{k + 1}")] = 1
                cols.append(v)
                newnames.append(n)
            M = np.array(cols).T
            Fk, Dk, names = M.T @ Fk @ M, Dk @ M, newnames
            bk = None if bk is None else M.T @ bk
        w = prior_diag(stretch or 1.0, bias_per, opt)
        wk = np.array([w[group.index(n)] for n in names])
        P = np.diag(np.where(np.isfinite(wk), wk**-2.0, 0.0))
        live = np.flatnonzero((np.abs(Fk).sum(1) > 0) | (np.diag(P) > 0))
        Fk, Dk, P = Fk[np.ix_(live, live)], Dk[:, live], P[np.ix_(live, live)]
        bk = None if bk is None else bk[live]
        names = [names[a] for a in live]
        cov = np.linalg.inv(Fk + P)
        sd = np.sqrt(np.diag(Dk @ cov @ Dk.T))
        r = dict(zip(("sigma8", "S8", "Omega_m"), sd.tolist()))
        if "A_f" in names:
            r["A_f"] = float(np.sqrt(cov[names.index("A_f"), names.index("A_f")]))
        for g in range(5):
            n = f"bias_s{2 * g}"
            if n in names:
                r[f"b{g}"] = float(np.sqrt(cov[names.index(n), names.index(n)]))
        if bk is not None:  # best-fit shift of the linear template, in sigma
            if pull:  # prior centred away from the linearisation point
                bk = bk - np.diag(P) * np.array([pull.get(n, 0.0) for n in names])
            dth = cov @ bk
            r["dth"] = {n: float(dth[a]) for a, n in enumerate(names)}
            if (
                base is not None
            ):  # shifts of the accumulated point plus stepw x this step
                dth = stepw * dth + np.array([base.get(n, 0.0) for n in names])
            dd = Dk @ dth
            for a, n in enumerate(("sigma8", "S8", "Omega_m")):
                r[f"shift_{n}"] = float(dd[a] / sd[a])
            if "A_f" in names:
                a = names.index("A_f")
                r["shift_A_f"] = float(dth[a] / np.sqrt(cov[a, a]))
            for g in range(5):
                n = f"bias_s{2 * g}"
                if n in names:
                    a = names.index(n)
                    r[f"shift_b{g}"] = float(dth[a] / np.sqrt(cov[a, a]))
        return r

    for tag, F in (("rsd_off", F_off), ("rsd_on", F_on)):
        if tag == "rsd_on" and not has_dc:
            continue
        out[tag] = errors(F)
        if has_dc and tag == "rsd_on":
            out["rsd_on|Af_free"] = errors(F, Af=True)
            for st in (0.02, 0.05, 0.2):
                out[f"rsd_on|stretch{st}"] = errors(F, stretch=st)
                out[f"rsd_on|stretch{st}|Af_free"] = errors(F, stretch=st, Af=True)
            if name != "bins5":
                out["rsd_on|bias_slice"] = errors(F, bias_per="slice")
                out["rsd_on|bias_slice|Af_free"] = errors(F, bias_per="slice", Af=True)
            out["rsd_on|stretch0.05|bias_slice|Af_free"] = errors(
                F, stretch=0.05, bias_per="slice", Af=True
            )
            for lab, kw in (
                ("dztr0.008", dict(dz_tr=0.008, dz_bin=False)),
                ("dztr0.003", dict(dz_tr=0.003, dz_bin=False)),
                ("dzbin+dztr0.003", dict(dz_tr=0.003)),
                ("sttr0.05", dict(st_tr=0.05)),
                ("sttr0.2", dict(st_tr=0.2)),
                ("dztr0.003+sttr0.05", dict(dz_tr=0.003, dz_bin=False, st_tr=0.05)),
                ("dztr0.008+sttr0.2", dict(dz_tr=0.008, dz_bin=False, st_tr=0.2)),
            ):
                out[f"rsd_on|{lab}"] = errors(F, **kw)
                out[f"rsd_on|{lab}|Af_free"] = errors(F, Af=True, **kw)
            out["rsd_off|dztr0.008+sttr0.2"] = errors(
                F_off, dz_tr=0.008, dz_bin=False, st_tr=0.2
            )
    if nl is not None and has_dc:
        args = (
            nl,
            name,
            dc,
            sv,
            cosmo,
            nz,
            elems,
            chi,
            leff,
            bins,
            n_sr,
            t0,
            Jtot,
            fisher,
            errors,
            part,
            op,
            nG,
            nL,
            kG,
            kL,
            autos,
            gi,
        )
        if os.environ.get("SAMPLE"):  # sampled posterior instead of the Fisher fits
            import sample3d

            out["post"] = sample3d.posterior(
                dict(
                    locals(),
                    parts=loop_shifts(*args, prior_diag, group, parts_only=True),
                )
            )
            return out
        out["nl"] = (
            loop_shifts(*args, prior_diag, group)
            if "groups" in nl.files
            else nl_shifts(*args)
        )
    out["n_data"] = int(len(elems))
    out["n_gg"] = int(sum(k == "gg" for k, _, _ in elems))
    chi2 = 0.0
    for b, lst in byband.items():
        es = np.array([e for e, _ in lst])
        A = np.array([x[0] for _, x in lst])
        B = np.array([x[1] for _, x in lst])
        Cb = Ctot[b]
        cov = (
            Cb[np.ix_(A, A)] * Cb[np.ix_(B, B)] + Cb[np.ix_(A, B)] * Cb[np.ix_(B, A)]
        ) / nmodes[b]
        fab = np.array([f_pair(*x) for _, x in lst])
        cov *= np.minimum.outer(fab, fab) / np.outer(fab, fab)
        chi2 += float(data_dc[es] @ np.linalg.solve(cov, data_dc[es]))
    out["dC_chi2"] = chi2
    out["fsky"] = dict(lens=fg, source=fl)
    out["ntracer"] = int(nG)
    return out


NUIS = (
    "b2",
    "bs",
    "b3",
    "a0",
    "a2",
    "a4",
    "sn",
)  # one-loop template nuisances, per 0.1 bin
NPRIOR = dict(
    b2=5.0, bs=5.0, b3=5.0, a0=25.0, a2=25.0, a4=25.0, sn=1.0
)  # Gaussian widths (alpha in (Mpc/h)^2, sn in 1/n)


def LAZ(b):
    return (
        0.412 - 2.143 * b + 0.929 * b**2 + 0.008 * b**3
    )  # Lazeyras et al. 2016, b2(b1)


TRUTHS = {  # sigma_v index (0, 4, 7 Mpc/h), b2 & bs scale, b1-RSD loops, alpha0
    "bias": dict(sv=0, bscale=1, b1=False, a0=0),
    "rsd": dict(sv=0, bscale=0, b1=True, a0=0),
    "fog4": dict(sv=1, bscale=0, b1=True, a0=0),
    "fid": dict(sv=1, bscale=1, b1=True, a0=0),
    "strong": dict(sv=2, bscale=2, b1=True, a0=0),
    "ct5": dict(sv=0, bscale=0, b1=False, a0=5.0),
}
KSCAN = [0.06, 0.08, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2]


def nl_shifts(
    nl,
    name,
    dc,
    sv,
    cosmo,
    nz,
    elems,
    chi,
    leff,
    bins,
    n_sr,
    t0,
    Jtot,
    fisher,
    errors,
    part,
    op,
    nG,
    nL,
    kG,
    kL,
    autos,
    gi,
):
    """Shifts of the linear template under nonlinear truths (nl_truth.py), for GG cuts k_max in KSCAN
    (GL at k_max * kL / kG), in units of each parameter's marginal sigma."""
    import pyccl

    NC = len(nl["cols"])
    ns = len(nl["sigv"])
    Cb = nl[f"{name}/Cband"]
    iT, iF1, iF2, iL = NC * ns + 3, NC * ns + 1, NC * ns + 2, NC * ns + 4
    iP = NC * ns
    b = np.array([t0[f"bias_{i}"] for i in range(nG)])

    def m(x, y):
        return (x[:, None] + x[None, :]) / 2

    def sym(x, y):
        return (np.outer(x, y) + np.outer(y, x)) / 2

    def gg(t, db2=0.0, dbs=0.0):
        b2 = LAZ(b) * t["bscale"] + db2
        bs = -2 / 7 * (b - 1) * t["bscale"] + dbs
        a0 = np.full(nG, t["a0"])
        one = np.ones(nG)
        coef = [
            np.outer(one, one),
            m(b, b),
            np.outer(b, b),
            m(b2, b2),
            sym(b, b2),
            np.outer(b2, b2),
            m(bs, bs),
            sym(b, bs),
            sym(b2, bs),
            np.outer(bs, bs),
            0 * m(b, b),
            0 * m(b, b),
            m(a0, a0),
        ]
        use = (
            [t["b1"]] * 3
            + [t["bscale"] != 0 or np.any(db2) or np.any(dbs)] * 9
            + [t["a0"] != 0]
        )
        o = t["sv"] * NC
        D = sum(coef[c][None] * Cb[o + c] for c in range(NC) if use[c])
        if t["b1"]:
            D = (
                D
                - np.outer(b, b)[None] * Cb[iT]
                - (b[:, None] + b[None, :])[None] * Cb[iF1]
                - Cb[iF2]
            )
        return np.where(part, 0.0, D)

    # galaxy-lensing: Limber of Delta P_gm = b2/2 T_b1b2 + bs/2 T_b1bs + alpha0/2 T_a0, real space
    h = sv.reference["h"]
    kk = np.r_[1e-5, nl["gm_k"], 1.0, 50.0]
    zn = np.r_[0.0, nl["nodes_z"][1:], 3.0]  # first node (z 0.001) stands at z 0
    a_arr = 1 / (1 + zn[::-1])
    ells = np.arange(op.shape[1]).astype(float)
    GLC = {}
    for r, lab in enumerate(("b1b2", "b1bs", "a0")):
        tab = np.zeros((len(zn), len(kk)))
        tab[:-1, 1:-2] = nl["gm_tab"][:, r, :]
        tab[:-1, 1:-2] *= np.clip((0.7 - nl["gm_k"]) / 0.2, 0, 1)[
            None
        ]  # taper as the GG projection
        pk = pyccl.Pk2D(
            a_arr=a_arr, lk_arr=np.log(kk * h), pk_arr=tab[::-1] / h**3, is_logp=False
        )
        out = np.zeros((nG, nL, op.shape[0]))
        src = [pyccl.WeakLensingTracer(cosmo, dndz=nz[f"L{s}"]) for s in range(nL)]
        for i in range(nG):
            if not any(e[0] == "gl" and e[1][0] == i for e in elems):
                continue
            zg, ng = nz[f"G{i}"]
            lt = pyccl.NumberCountsTracer(
                cosmo, has_rsd=False, dndz=(zg, ng), bias=(zg, np.ones_like(zg))
            )
            for s in range(nL):
                cl = np.zeros(len(ells))
                cl[2:] = pyccl.angular_cl(cosmo, lt, src[s], ells[2:], p_of_k_a=pk)
                out[i, s] = op @ cl
        GLC[lab] = out

    def gl(t, db2=0.0, dbs=0.0):
        b2 = LAZ(b) * t["bscale"] + db2
        bs = -2 / 7 * (b - 1) * t["bscale"] + dbs
        return (
            (b2 / 2)[:, None, None] * GLC["b1b2"]
            + (bs / 2)[:, None, None] * GLC["b1bs"]
            + t["a0"] / 2 * GLC["a0"]
        )

    def vec(Dgg, Dgl):
        v = np.zeros(len(elems))
        for e, (kind, p, bb) in enumerate(elems):
            if kind == "gg":
                v[e] = Dgg[bb, p[0], p[1]]
            elif kind == "gl":
                v[e] = Dgl[p[0], p[1], bb]
        return v

    vecs = {k: vec(gg(t), gl(t)) for k, t in TRUTHS.items()}
    # stochasticity 10 % above Poisson in every auto spectrum
    vecs["sn10"] = np.array(
        [
            0.1 / n_sr[p[0]] if (kind == "gg" and p[0] == p[1]) else 0.0
            for kind, p, bb in elems
        ]
    )
    # the projection's own error: flat-sky linear Kaiser minus the exact dC it approximates
    B = np.outer(b, b)[None]
    flat = B * Cb[iP] + (b[:, None] + b[None, :])[None] * Cb[iF1] + Cb[iF2] - B * Cb[iL]
    vecs["flatcheck"] = vec(
        np.where(part, 0.0, flat - dc[f"{name}/tot"]), np.zeros((nG, nL, op.shape[0]))
    )
    # derivatives in b2, bs per 0.1 bin about the fiducial truth (central differences; exact, the model is quadratic)
    Jaug = Jtot.copy()
    tf = TRUTHS["fid"]
    for g in range(5):
        on = (bins == g).astype(float)
        for q in ("b2", "bs"):

            def kw(e):
                return {f"d{q}": e * on}

            d = (
                vec(gg(tf, **kw(0.1)), gl(tf, **kw(0.1)))
                - vec(gg(tf, **kw(-0.1)), gl(tf, **kw(-0.1)))
            ) / 0.2
            Jaug[:, gi[f"{q}_b{g}"]] = d
    # what a template with free b2, bs (at the truth's values) still misses: the fid truth without its bias loops
    vecs["fid-bias"] = vecs["fid"] - vecs["bias"]

    def select(kv):
        kv = np.asarray(kv)
        return np.array(
            [
                (leff[bb] < min(kv[bins[p[0]]] * chi[p[0]], kv[bins[p[1]]] * chi[p[1]]))
                if kind == "gg"
                else (
                    (leff[bb] < kv[bins[p[0]]] * kL / kG * chi[p[0]])
                    if kind == "gl"
                    else True
                )
                for kind, p, bb in elems
            ]
        )

    def evaluate(kv, labs, Jm=None, nlb=False):
        sel = select(kv)
        row = {"k_max": [float(x) for x in kv], "n_data": int(sel.sum())}
        for lab in labs:
            F, bv, chi2 = fisher(Jtot if Jm is None else Jm, sel, vecs[lab])
            row[lab] = dict(
                chi2=chi2,
                lcdm=errors(F, bv=bv, nlb=nlb),
                Af_free=errors(F, Af=True, bv=bv, nlb=nlb),
                pz=errors(
                    F, Af=True, dz_tr=0.008, dz_bin=False, st_tr=0.2, bv=bv, nlb=nlb
                ),
                pz_lcdm=errors(F, dz_tr=0.008, dz_bin=False, st_tr=0.2, bv=bv, nlb=nlb),
            )
        return row

    def ok(row, lab, Af):
        keys = [
            ("Af_free" if Af else "lcdm", "shift_S8"),
            ("Af_free" if Af else "lcdm", "shift_Omega_m"),
            ("pz" if Af else "pz_lcdm", "shift_S8"),
            ("pz" if Af else "pz_lcdm", "shift_Omega_m"),
        ]
        if Af:
            keys += [("Af_free", "shift_A_f"), ("pz", "shift_A_f")]
        return all(abs(row[lab][a][b]) < 0.3 for a, b in keys)

    def greedy(lab, Af, Jm=None, nlb=False, start=0):
        """Raise one 0.1 bin's k_max (by one or two KSCAN steps) at a time, the move that most tightens
        sigma(Omega_m) while every shift stays under 0.3 sigma; stop when no move does."""
        lev = [start] * 5
        cur = evaluate([KSCAN[x] for x in lev], [lab], Jm, nlb)
        path = [dict(k_max=cur["k_max"], ok=ok(cur, lab, Af))]
        if not path[0]["ok"]:
            return dict(start_fails=True, row=cur)
        tag = "Af_free" if Af else "lcdm"
        while True:
            best = None
            for g in range(5):
                for step in (1, 2):
                    if lev[g] + step >= len(KSCAN):
                        continue
                    trial = list(lev)
                    trial[g] += step
                    r = evaluate([KSCAN[x] for x in trial], [lab], Jm, nlb)
                    if ok(r, lab, Af) and (
                        best is None
                        or r[lab][tag]["Omega_m"] < best[1][lab][tag]["Omega_m"]
                    ):
                        best = (trial, r)
            if best is None:
                break
            lev, cur = best
            path.append(dict(k_max=cur["k_max"], sigma_Om=cur[lab][tag]["Omega_m"]))
            print(
                f"[greedy] {name} {lab} Af={Af} nlb={nlb}: k_max {cur['k_max']} sigma(Om) {cur[lab][tag]['Omega_m']:.4f}",
                flush=True,
            )
        return dict(path=path, k_max=cur["k_max"])

    res = {}
    for lab, Af, Jm, nlb in (
        ("fid", False, None, False),
        ("fid", True, None, False),
        ("fid-bias", False, Jaug, True),
        ("fid-bias", True, Jaug, True),
    ):
        key = f"greedy|{lab}|{'Af' if Af else 'lcdm'}"
        gres = greedy(lab, Af, Jm, nlb)
        res[key] = gres
        if "k_max" in gres:
            res[key]["at_cut"] = evaluate(gres["k_max"], list(vecs), Jm, nlb)
    for k in KSCAN:  # free b2, bs: precision at uniform cuts
        res[f"nlb|{k:.2f}"] = evaluate([k] * 5, ["fid-bias", "ct5", "sn10"], Jaug, True)
    for k in KSCAN:
        sel = np.array(
            [
                (leff[bb] < k * min(chi[p[0]], chi[p[1]]))
                if kind == "gg"
                else ((leff[bb] < k * kL / kG * chi[p[0]]) if kind == "gl" else True)
                for kind, p, bb in elems
            ]
        )
        row = {"n_data": int(sel.sum())}
        for lab, D in vecs.items():
            F, bv, chi2 = fisher(Jtot, sel, D)
            row[lab] = dict(
                chi2=chi2,
                lcdm=errors(F, bv=bv),
                Af_free=errors(F, Af=True, bv=bv),
                pz=errors(F, Af=True, dz_tr=0.008, dz_bin=False, st_tr=0.2, bv=bv),
            )
        res[f"{k:.2f}"] = row
        print(
            f"[nl] {name} k_max {k:.2f}: n {row['n_data']} "
            + " ".join(
                f"{lab} S8 {row[lab]['lcdm']['shift_S8']:+.2f} Om {row[lab]['lcdm']['shift_Omega_m']:+.2f} Af {row[lab]['Af_free'].get('shift_A_f', 0):+.2f};"
                for lab in vecs
            ),
            flush=True,
        )
    return res


# hybrid-Lagrangian truth (baccoemu, nl_truth2.py): galaxy coevolution relations of Zennaro et al. 2022 (arXiv 2110.05408)
def GB2(x):
    return 0.01677 * x**3 - 0.005116 * x**2 + 0.4279 * x - 0.1635


def GBS(x):
    return -0.3605 * x**3 + 0.5649 * x**2 - 0.1412 * x - 0.01318


def GBL(x):
    return 0.2298 * x**3 - 2.096 * x**2 + 0.7816 * x - 0.1545


LTRUTHS = {
    "fid": ("bacco_fid", 1.0),
    "nofog": ("bacco_nofog", 1.0),
    "strong": ("bacco_strong", 2.0),
    "b1only": ("bacco_nofog", 0.0),
    "strongbias": ("bacco_nofog", 2.0),
    "strongfog": ("bacco_strong", 1.0),
}
# FoG group, scale of b2L, bsL, blL
PAIRS = [(p, q) for p in range(5) for q in range(p, 5)]
SETTINGS = {
    "lcdm": {},
    "Af_free": dict(Af=True),
    "pz": dict(Af=True, dz_tr=0.008, dz_bin=False, st_tr=0.2),
    "pz_lcdm": dict(dz_tr=0.008, dz_bin=False, st_tr=0.2),
}


def loop_shifts(
    nl,
    name,
    dc,
    sv,
    cosmo,
    nz,
    elems,
    chi,
    leff,
    bins,
    n_sr,
    t0,
    Jtot,
    fisher,
    errors,
    part,
    op,
    nG,
    nL,
    kG,
    kL,
    autos,
    gi,
    prior_diag,
    group,
    parts_only=False,
):
    """Best-fit shifts of the one-loop template (REPT, nuisances NUIS free per 0.1 bin, fitted by Gauss-Newton)
    and of the linear template, under the baccoemu truths, at uniform GG cuts k_max (GL at k_max kL / kG)."""
    import pyccl

    Cb = nl[f"{name}/Cband"]
    G = {str(g): int(o) for g, o in zip(nl["groups"], nl["offs"])}
    b = np.array([t0[f"bias_{i}"] for i in range(nG)])
    one = np.ones(nG)

    def m(x, y):
        return (x[:, None] + y[None, :]) / 2

    def sym(x, y):
        return (np.outer(x, y) + np.outer(y, x)) / 2

    def kai(o, bb):
        return (
            np.outer(bb, bb)[None] * Cb[o + 18]
            + (bb[:, None] + bb[None, :])[None] * Cb[o + 16]
            + Cb[o + 17]
        )

    G["rept"]

    def rept_gg(grp, th, b=b):
        o = G[grp]
        coef = [
            np.outer(one, one),
            m(b, b),
            np.outer(b, b),
            m(th["b2"], th["b2"]),
            sym(b, th["b2"]),
            np.outer(th["b2"], th["b2"]),
            m(th["bs"], th["bs"]),
            sym(b, th["bs"]),
            sym(th["b2"], th["bs"]),
            np.outer(th["bs"], th["bs"]),
            m(th["b3"], th["b3"]),
            sym(b, th["b3"]),
            m(th["a0"], th["a0"]),
            m(th["a2"], th["a2"]),
            m(th["a4"], th["a4"]),
        ]
        return sum(c[None] * Cb[o + i] for i, c in enumerate(coef)) - kai(o, b)

    def bacco_gg(grp, bL):
        o = G[grp]
        D = sum(
            (
                np.outer(bL[:, p], bL[:, q])
                + (np.outer(bL[:, q], bL[:, p]) if p != q else 0)
            )[None]
            * Cb[o + i]
            for i, (p, q) in enumerate(PAIRS)
        )
        return (
            D
            - np.outer(b, b)[None] * Cb[o + 15]
            - (b[:, None] + b[None, :])[None] * Cb[o + 16]
            - Cb[o + 17]
        )

    # galaxy-lensing, Limber, real space
    h = sv.reference["h"]
    zn = np.r_[0.0, nl["nodes_z"][1:], 3.0]
    a_arr = 1 / (1 + zn[::-1])
    ells = np.arange(op.shape[1]).astype(float)
    src = [pyccl.WeakLensingTracer(cosmo, dndz=nz[f"L{s}"]) for s in range(nL)]
    lts = {}
    for i in range(nG):
        if any(e[0] == "gl" and e[1][0] == i for e in elems):
            zg, ng = nz[f"G{i}"]
            lts[i] = pyccl.NumberCountsTracer(
                cosmo, has_rsd=False, dndz=(zg, ng), bias=(zg, np.ones_like(zg))
            )

    def limber(k, tab):  # tab (node, nk) -> (nG, nL, nband)
        kk = np.r_[1e-5, k, 1.0, 50.0]
        T = np.zeros((len(zn), len(kk)))
        T[:-1, 1:-2] = tab * np.clip((0.62 - k) / 0.17, 0, 1)[None]
        pk = pyccl.Pk2D(
            a_arr=a_arr, lk_arr=np.log(kk * h), pk_arr=T[::-1] / h**3, is_logp=False
        )
        out = np.zeros((nG, nL, op.shape[0]))
        for i, lt in lts.items():
            for s in range(nL):
                cl = np.zeros(len(ells))
                cl[2:] = pyccl.angular_cl(cosmo, lt, src[s], ells[2:], p_of_k_a=pk)
                out[i, s] = op @ cl
        return out

    gr, gb = nl["gm_rept"], nl["gm_bacco"]
    GLT = {
        lab: limber(nl["gm_k_rept"], gr[:, r])
        for r, lab in enumerate(("b2", "bs", "b3", "a0"))
    }
    GLB = {
        "d1": limber(nl["gm_k_bacco"], gb[:, 1] - gb[:, 0]),
        **{
            lab: limber(nl["gm_k_bacco"], gb[:, r])
            for r, lab in ((2, "d2"), (3, "s2"), (4, "lap"))
        },
    }

    eg = np.array(
        [[e, bb, p[0], p[1]] for e, (kind, p, bb) in enumerate(elems) if kind == "gg"]
    ).T
    el = np.array(
        [[e, bb, p[0], p[1]] for e, (kind, p, bb) in enumerate(elems) if kind == "gl"]
    ).T
    auto = eg[2] == eg[3]

    def vec(Dgg, Dgl, sn=None):
        v = np.zeros(len(elems))
        v[eg[0]] = Dgg[eg[1], eg[2], eg[3]]
        if sn is not None:
            v[eg[0][auto]] += sn[eg[2][auto]] / n_sr[eg[2][auto]]
        if np.ndim(Dgl):
            v[el[0]] = Dgl[el[2], el[3], el[1]]
        return v

    def truth(lab):
        grp, sc = LTRUTHS[lab]
        x = b - 1
        bL = np.stack([one, x, sc * GB2(x), sc * GBS(x), sc * GBL(x)], 1)
        Dgl = sum(
            c[:, None, None] * GLB[k]
            for c, k in zip(bL[:, 1:].T, ("d1", "d2", "s2", "lap"))
        )
        return vec(np.where(part, 0.0, bacco_gg(grp, bL)), Dgl)

    GLA = {
        "rept_Ap": 0.02,
        "rept_Am": -0.02,
    }  # g-m loops scale as A_s^2, the a0 term as A_s

    def tmpl(thb, grp="rept", bb=b):
        th = {q: thb[q][bins] for q in NUIS}
        dl = GLA.get(grp, 0.0)
        Dgl = sum(
            (th[q] / 2 * np.exp((1 if q == "a0" else 2) * dl))[:, None, None] * GLT[q]
            for q in ("b2", "bs", "b3", "a0")
        )
        return vec(np.where(part, 0.0, rept_gg(grp, th, bb)), Dgl, th["sn"])

    slc = np.asarray(dc[f"{name}/slice"], int)

    TH0 = dict(
        b2=LAZ(np.asarray([b[bins == g][0] for g in range(5)])),
        bs=-2 / 7 * (np.asarray([b[bins == g][0] for g in range(5)]) - 1),
    )
    TH0.update({q: np.zeros(5) for q in ("b3", "a0", "a2", "a4", "sn")})

    def jac(thb):
        Jm = Jtot.copy()
        Jm[:, gi["A_f"]] += (tmpl(thb, "rept_fp") - tmpl(thb, "rept_fm")) / 0.04
        Jm[:, gi["logA"]] += (tmpl(thb, "rept_Ap") - tmpl(thb, "rept_Am")) / 0.04
        for g in range(5):
            for q in NUIS:
                up = {k: v.copy() for k, v in thb.items()}
                dn = {k: v.copy() for k, v in thb.items()}
                up[q][g] += 0.1
                dn[q][g] -= 0.1
                Jm[:, gi[f"{q}_b{g}"]] = (tmpl(up) - tmpl(dn)) / 0.2
        for k in np.unique(slc):  # the loops' own b1 dependence, per bias slice
            on = (slc == k) * 0.01
            Jm[:, gi[f"bias_s{k}"]] += (
                tmpl(thb, bb=b + on) - tmpl(thb, bb=b - on)
            ) / 0.02
        return Jm

    def select(k):  # k: one GG k_max, or one per 0.1 bin
        kv = np.broadcast_to(np.asarray(k, float), (5,))
        return np.array(
            [
                (leff[bb] < min(kv[bins[p[0]]] * chi[p[0]], kv[bins[p[1]]] * chi[p[1]]))
                if kind == "gg"
                else (
                    (leff[bb] < kv[bins[p[0]]] * kL / kG * chi[p[0]])
                    if kind == "gl"
                    else True
                )
                for kind, p, bb in elems
            ]
        )

    def fit(D, sel, setting, nlb):
        """Gauss-Newton with a backtracking line search on the full objective (residual chi^2 plus priors), over
        every Fisher parameter (linear, the point thc carried between iterations) and the nuisances (through the
        template). Full steps alone cycle: loose nuisance priors leave flat directions curved by b2^2, bs^2."""
        opt = SETTINGS[setting]
        w = prior_diag(
            opt.get("stretch") or 1.0,
            "bin",
            dict(dz_tr=opt.get("dz_tr"), st_tr=opt.get("st_tr")),
        )
        wd = {n: w[a] for a, n in enumerate(group)}

        def col(n, Jm):  # a tied bias name moves both slices of its bin
            c = Jm[:, gi[n]].copy()
            if n.startswith("bias_s") and f"bias_s{int(n[6:]) + 1}" in gi:
                c += Jm[:, gi[f"bias_s{int(n[6:]) + 1}"]]
            return c

        def resid(th, thc, Jm=None):
            if Jm is None:  # only the A_f, logA columns depend on th
                Jm = Jtot.copy()
                Jm[:, gi["A_f"]] += (tmpl(th, "rept_fp") - tmpl(th, "rept_fm")) / 0.04
                Jm[:, gi["logA"]] += (tmpl(th, "rept_Ap") - tmpl(th, "rept_Am")) / 0.04
            return (
                D
                - tmpl(th)
                - sum((v * col(n, Jm) for n, v in thc.items()), np.zeros(len(D)))
            )

        def pulls(th, thc):
            p = {f"{q}_b{g}": th[q][g] - TH0[q][g] for q in NUIS for g in range(5)}
            p.update(thc)
            return p

        def phi(th, thc):
            chi2 = fisher(Jtot[:, :1], sel, resid(th, thc))[2]
            return chi2 + sum(
                v**2 / wd[n] ** 2
                for n, v in pulls(th, thc).items()
                if np.isfinite(wd.get(n, np.inf))
            )

        th = {q: v.copy() for q, v in TH0.items()}
        thc = {}
        hist = []
        f0 = phi(th, thc)
        for it in range(40):
            Jm = jac(th)
            F, bv, chi2 = fisher(Jm, sel, resid(th, thc, Jm))
            r = errors(F, bv=bv, nlb=nlb, pull=pulls(th, thc), base=thc, **opt)
            step = r.pop("dth")
            for alpha in (1.0, 0.5, 0.25, 0.1, 0.03):
                th2 = {q: v.copy() for q, v in th.items()}
                thc2 = dict(thc)
                for key, v in step.items():
                    if key.split("_")[0] in NUIS:
                        q, g = key.split("_b")
                        th2[q][int(g)] += alpha * v
                    else:
                        thc2[key] = thc2.get(key, 0.0) + alpha * v
                f1 = phi(th2, thc2)
                if f1 <= f0:
                    break
            accepted = f1 <= f0
            if accepted:
                th, thc, f0 = th2, thc2, f1
            mstep = max((abs(v) for v in step.values()), default=0)
            hist.append(
                [
                    mstep,
                    alpha if accepted else 0.0,
                    f0,
                    r["shift_S8"],
                    r["shift_Omega_m"],
                    r.get("shift_A_f", 0.0),
                ]
            )
            if (
                mstep < 1e-3
                or not accepted
                or (len(hist) > 1 and hist[-2][2] - f0 < 1e-6)
            ):
                break
        # report the fit at the final point (its own step should be ~0)
        Jm = jac(th)
        F, bv, chi2 = fisher(Jm, sel, resid(th, thc, Jm))
        r = errors(
            F, bv=bv, nlb=nlb, pull=pulls(th, thc), base=thc, stepw=0.0, **opt
        )  # shifts of the accepted point
        r["last_step"] = max((abs(v) for v in r.pop("dth").values()), default=0)
        r.update(
            chi2=chi2,
            objective=f0,
            iters=it + 1,
            theta={q: th[q].tolist() for q in NUIS},
            history=hist,
        )
        return r

    if parts_only:  # for sample3d.py
        return dict(
            truth=truth,
            tmpl=tmpl,
            GLT=GLT,
            eg=eg,
            el=el,
            TH0=TH0,
            select=select,
            G=G,
            Cb=Cb,
        )
    D = {lab: truth(lab) for lab in LTRUTHS}
    res = {}
    for k in KSCAN:
        sel = select(k)
        row = {"n_data": int(sel.sum())}
        for lab in LTRUTHS:
            row[lab] = {}
            for st in ("lcdm", "Af_free", "pz"):
                F, bv, chi2 = fisher(Jtot, sel, D[lab])
                lin = errors(F, bv=bv, **SETTINGS[st])
                lin.pop("dth", None)
                lin["chi2"] = chi2
                row[lab][st] = dict(linear=lin, loop=fit(D[lab], sel, st, True))
                if lab in ("fid", "strong"):
                    row[lab][st]["loop_b3fix"] = fit(
                        D[lab], sel, st, ("b2", "bs", "a0", "a2", "a4", "sn")
                    )
            q = row[lab]["Af_free"]
            print(
                f"[loop] {name} k {k:.2f} {lab}: loop S8 {q['loop']['shift_S8']:+.2f} Om {q['loop']['shift_Omega_m']:+.2f} "
                f"Af {q['loop']['shift_A_f']:+.2f} (sig Om {q['loop']['Omega_m']:.4f} Af {q['loop']['A_f']:.3f}, it {q['loop']['iters']}) | "
                f"lin S8 {q['linear']['shift_S8']:+.2f} Om {q['linear']['shift_Omega_m']:+.2f} Af {q['linear']['shift_A_f']:+.2f}",
                flush=True,
            )
        res[f"{k:.2f}"] = row
    return res


def main(dcpath, outpath, which=None):
    from sp_validation.cloe.survey import Survey

    sv = Survey.load(RECIPE)
    dc = np.load(dcpath)
    nl = np.load(os.environ["NL"]) if os.environ.get("NL") else None
    res = {}
    for name in which or CONFIGS:
        for autos in (True, False) if name in ("cail5", "bins5") else (False,):
            key = name + ("|autos" if autos else "")
            if nl is not None and (autos or f"{name}/Cband" not in nl):
                continue
            res[key] = run(dc, name, sv, autos=autos, nl=nl)
            print(key, json.dumps(res[key]), flush=True)
            Path(outpath).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(
        sys.argv[1], sys.argv[2], sys.argv[3].split(",") if len(sys.argv) > 3 else None
    )
