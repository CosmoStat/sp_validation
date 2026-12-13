#!/usr/bin/env python
"""Sampled posterior of the LSx-shell 3x2pt with the one-loop template, against fisher3d.py's Fisher fits.

Called from fisher3d.run() when SAMPLE is set (SAMPLE=<truth>[,<truth>...]; NL an nl_truth2.py file with the
sampler's REPT variants). The model is fisher3d's, made exact where the Fisher linearised it:

  model(x) = Theory(x)                       CLOE JAX (HMcode, Limber, IA, magnification, n(z) shifts): exact
           + dC(x)                           non-Limber + linear-Kaiser correction: exact in b, A_f and A_s
                                             (b_a b_b DD + A_f (b_a DR_ab + b_b DR_ba) + A_f^2 RR, all x A_s),
                                             linear in omch2, ombh2, h, n_s and the n(z) shifts, as in the Fisher
           + T(x)                            one-loop REPT template minus its own Kaiser: exact in the biases and
                                             nuisances; in A_f a degree-4 polynomial through the rept_f* grid; in
                                             A_s tree x e^dlogA + loop x e^2dlogA from rept_Ap/_Am; linear in
                                             omch2, h, n_s (rept_oc/h/ns); the errors of each are measured below

  data = Theory(x0) + dC(x0) + Delta_truth,  Delta_truth from loop_shifts' truths (baccoemu) or "self" (the
                                             template at x0: no misfit, projection effects alone)

Parameters as fisher3d's Af_free setting: cosmology (6), A_IA, eta_IA, m and delta_z per source bin, bias,
magnification slope and delta_z per 0.1 lens bin, A_f, and NUIS (+ c_v, the leading FoG term -c_v k^2 mu^2 (b1 + f mu^2)^2 P_lin, when FOG=1) per 0.1
bin (+ s = sigma_v^2 per 0.1 bin, flat on [0, SMAX], when DAMP=g|l: the REPT power damped by exp(-k_par^2 s_ab) or
1 / (1 + k_par^2 s_ab), from nl_truth2's damped columns through a cubic spline in s). Priors are the recipe's own distributions (flat ones flat, not the Fisher's width / sqrt 12 Gaussians),
the nuisances Gaussian about loop_shifts' TH0 with widths NPRIOR x PSCALE; A_f flat on [0.4, 1.6].

Steps: Gauss-Newton MAP (as loop_shifts' fit, in JAX), the Gauss-Newton Fisher there (the Laplace
approximation, in loop_shifts' convention), then NUTS in coordinates whitened by it. A gradient through Theory
costs ~2 s, so NUTS samples with Theory replaced by its second-order Taylor expansion about x0 in the parameters
it reads (exact Jacobian and Hessian by nested jvp), and every sample is then importance-weighted by
exp(-(chi2_exact - chi2_taylor) / 2) with the exact Theory: the reported posterior is exact, the weights'
spread says how good the expansion was.
"""

from __future__ import annotations

import os
import time

import numpy as np

AF_RANGE = (0.4, 1.6)
CV_PRIOR = 20.0  # (Mpc/h)^2, FoG c_v
SV_START = 2.0  # (Mpc/h)^2, sigma_v^2 of the damped template at x0


def posterior(ctx):
    import jax
    import jax.numpy as jnp
    from fisher3d import NPRIOR, NUIS

    jax.config.update("jax_enable_x64", True)
    t_start = time.time()
    nl, dc, name, parts = ctx["nl"], ctx["dc"], ctx["name"], ctx["parts"]
    th, base, tnames = ctx["th"], np.asarray(ctx["base"]), ctx["tracer_names"]
    bins, nG, nL, elems = ctx["bins"], ctx["nG"], ctx["nL"], ctx["elems"]
    priors, s_eff, s_err, part, n_sr = (
        ctx["priors"],
        ctx["s_eff"],
        ctx["s_err"],
        ctx["part"],
        ctx["n_sr"],
    )
    b0 = np.array([ctx["t0"][f"bias_{i}"] for i in range(nG)])
    fog = os.environ.get("FOG") == "1"
    pscale = float(os.environ.get("PSCALE", "1"))
    kmax = [
        float(v) for v in os.environ.get("KMAX", "0.2").split(",")
    ]  # one GG k_max, or one per 0.1 bin
    kmax = kmax[0] if len(kmax) == 1 else kmax
    linear = (
        os.environ.get("LINEAR") == "1"
    )  # linear template: no loop terms, no nuisances
    nuis = [] if linear else list(NUIS) + (["cv"] if fog else [])
    # DAMP=g|l: the REPT power times a FoG factor exp(-k_par^2 s_ab) or 1 / (1 + k_par^2 s_ab), s_ab = (s_a + s_b) / 2,
    # one s = sigma_v^2 per 0.1 bin, flat on [0, SMAX]; from nl_truth2's damped columns, cubic spline in s
    damp = "" if linear else os.environ.get("DAMP", "")
    smax = float(os.environ.get("SMAX", "40"))
    sprior = (
        [float(v) for v in os.environ["SPRIOR"].split(",")]
        if os.environ.get("SPRIOR")
        else None
    )  # "mu,sd" on s
    # NPW="b2=1,bs=0.5,...": absolute prior widths per nuisance (before PSCALE); HPRIOR: Gaussian sd on h
    npw = dict(
        NPRIOR,
        cv=CV_PRIOR,
        **{
            k: float(v)
            for k, v in (kv.split("=") for kv in os.environ["NPW"].split(","))
        }
        if os.environ.get("NPW")
        else {},
    )
    hprior = float(os.environ.get("HPRIOR", "0"))
    # BPHYS: b1 flat in b1 sigma8 (Maus et al. 2024) rather than in b1: p(b1) ~ sigma8 ~ A_s^1/2 per 0.1 bin, so
    # -2 log p gains -5 dlogA over the five bins (the flat range stays in b1)
    bphys = os.environ.get("BPHYS") == "1"

    # ---- the sampled parameters ---------------------------------------------------------------------------
    names, x0, lo, hi, pmu, psd = [], [], [], [], [], []

    def add(n, v, p):
        names.append(n)
        x0.append(v)
        if p["dist"] == "truncnorm":  # Gaussian inside flat bounds
            lo.append(p["min"])
            hi.append(p["max"])
            pmu.append(p["loc"])
            psd.append(p["scale"])
        elif p["dist"] == "norm":
            lo.append(-np.inf)
            hi.append(np.inf)
            pmu.append(p["loc"])
            psd.append(p["scale"])
        else:
            lo.append(p["min"])
            hi.append(p["max"])
            pmu.append(np.nan)
            psd.append(np.nan)

    def norm(m, s):
        return dict(dist="norm", loc=m, scale=s)

    for n in [
        "logA",
        "omch2",
        "ombh2",
        "h",
        "n_s",
        "HMCode_logT_AGN",
        "A_IA",
        "eta_IA",
    ]:
        add(
            n,
            ctx["t0"][n],
            norm(ctx["t0"]["h"], hprior) if n == "h" and hprior else priors[n],
        )
    for s in range(nL):
        add(f"m_{s}", 0.0, priors[f"m_{s}"])
    for s in range(nL):
        add(f"delta_z_L_{s}", 0.0, priors[f"delta_z_L_{s}"])
    for g in range(5):
        add(f"bias_b{g}", float(b0[bins == g][0]), priors["bias_0"])
    for g in range(5):
        add(f"mag_b{g}", float(s_eff[g]), norm(float(s_eff[g]), float(s_err[g])))
    for g in range(5):
        add(f"dzG_b{g}", 0.0, priors["delta_z_G_0"])
    add("A_f", 1.0, dict(dist="flat", min=AF_RANGE[0], max=AF_RANGE[1]))
    TH0 = parts["TH0"]
    for q in nuis:
        for g in range(5):
            mu = 0.0 if q == "cv" else float(TH0[q][g])
            add(f"{q}_b{g}", mu, norm(mu, npw[q] * pscale))
    if damp:
        for g in range(5):
            add(
                f"sv_b{g}",
                sprior[0] if sprior else SV_START,
                dict(dist="flat", min=0.0, max=smax)
                if not sprior
                else dict(
                    dist="truncnorm", min=0.0, max=smax, loc=sprior[0], scale=sprior[1]
                ),
            )
    x0, lo, hi, pmu, psd = (np.array(v, float) for v in (x0, lo, hi, pmu, psd))
    ix = {n: a for a, n in enumerate(names)}
    nx = len(names)
    gauss = np.isfinite(psd)

    # tracer-level Theory parameters from x: a 0/1 map, stretch fixed at 1
    S = np.zeros((len(tnames), nx))
    for t, n in enumerate(tnames):
        if n in ix:
            S[t, ix[n]] = 1
        elif n.startswith(("bias_", "mag_slope_", "delta_z_G_")) and not n.startswith(
            "delta_z_L"
        ):
            i = int(n.rsplit("_", 1)[1])
            S[
                t,
                ix[
                    {"bias": "bias_b", "mag": "mag_b", "delta": "dzG_b"}[
                        n.split("_")[0]
                    ]
                    + str(bins[i])
                ],
            ] = 1
    tied = S.sum(1) > 0
    assert np.allclose((S @ x0)[tied], base[tied]), (
        "tied map does not reproduce the fiducial"
    )
    Sj, basej, x0j = (
        jnp.asarray(S),
        jnp.asarray(np.where(tied, 0.0, base)),
        jnp.asarray(x0),
    )

    # ---- data elements, selection, covariance ------------------------------------------------------------
    sel = parts["select"](kmax)
    eg, el = parts["eg"], parts["el"]
    xsep = int(
        os.environ.get("XSEP", "-1")
    )  # XSEP=n: drop gg crosses of shells more than n apart
    if xsep >= 0:
        far = np.asarray(eg[0], int)[
            np.abs(np.asarray(eg[2], int) - np.asarray(eg[3], int)) > xsep
        ]
        sel = sel.copy()
        sel[far] = False
    Ctot, nmodes, f_pair, byband = (
        ctx["Ctot"],
        ctx["nmodes"],
        ctx["f_pair"],
        ctx["byband"],
    )
    ne = len(elems)
    Cinv = np.zeros((ne, ne))
    blocks = []
    for bnd, lst in byband.items():
        lst = [x for x in lst if sel[x[0]]]
        if not lst:
            continue
        es = np.array([e for e, _ in lst])
        A = np.array([x[0] for _, x in lst])
        B = np.array([x[1] for _, x in lst])
        Cb = Ctot[bnd]
        cov = (
            Cb[np.ix_(A, A)] * Cb[np.ix_(B, B)] + Cb[np.ix_(A, B)] * Cb[np.ix_(B, A)]
        ) / nmodes[bnd]
        fab = np.array([f_pair(*x) for _, x in lst])
        cov *= np.minimum.outer(fab, fab) / np.outer(fab, fab)
        Cinv[np.ix_(es, es)] = np.linalg.inv(cov)
        blocks.append((jnp.asarray(es), jnp.asarray(np.linalg.inv(cov))))
    print(
        f"[post] covariance: {len(blocks)} band blocks, largest {max(len(e) for e, _ in blocks)}",
        flush=True,
    )

    def cinv(v):  # C^-1 v (v: (ne,) or (ne, k)) band by band
        out = jnp.zeros_like(v)
        for es, Ci in blocks:
            out = out.at[es].set(Ci @ v[es])
        return out

    def chi2(r):
        return r @ cinv(r)

    # ---- dC at the gg elements ------------------------------------------------------------------------------
    ge, gb, ga, gc = (np.asarray(v, int) for v in eg)
    keep = ~part[gb, ga, gc]

    def take(arr):
        return jnp.asarray(np.where(keep, arr[gb, ga, gc], 0.0))

    DD, DR, RR = (dc[f"{name}/{k}"] for k in ("DD", "DR", "RR"))
    DDe, DRab, DRba, RRe = take(DD), take(DR), take(np.swapaxes(DR, 1, 2)), take(RR)
    recon = np.where(
        keep,
        (
            b0[ga] * b0[gc] * DD[gb, ga, gc]
            + b0[ga] * DR[gb, ga, gc]
            + b0[gc] * DR[gb, gc, ga]
            + RR[gb, ga, gc]
        ),
        0.0,
    )
    tot = np.where(keep, dc[f"{name}/tot"][gb, ga, gc], 0.0)
    dc_recon_err = float(np.max(np.abs(recon - tot)) / np.max(np.abs(tot)))
    print(
        f"[post] dC reconstruction max |err| / max |dC| = {dc_recon_err:.2e}",
        flush=True,
    )
    dlin = [(ix[p], take(dc[f"{name}/d_{p}"])) for p in ("omch2", "ombh2", "h", "n_s")]
    dlin += [(ix[f"dzG_b{g}"], take(dc[f"{name}/d_dz{g}"])) for g in range(5)]

    # ---- template columns at the gg elements, and their cosmology dependence -------------------------------
    G, Cbnd = parts["G"], parts["Cb"]
    var = {str(g): v for g, v in zip(nl["groups"], nl["rept_var"])}
    ncg = int(np.diff(nl["offs"])[list(nl["groups"]).index("rept")])

    def col(grp):
        return np.where(
            keep[None], Cbnd[G[grp] : G[grp] + ncg][:, gb, ga, gc], 0.0
        )  # (ncg, ngg)

    c0 = col("rept")
    fgrps = [g for g, v in var.items() if not any(v[1:])]
    fx = np.array([var[g][0] for g in fgrps])
    V = np.vander(fx - 1.0, 5, increasing=True)  # degree 4 in A_f - 1
    coef_f = np.linalg.lstsq(
        V, np.stack([col(g) for g in fgrps]).reshape(len(fgrps), -1), rcond=None
    )[0]
    coef_f = coef_f.reshape(5, ncg, -1)
    eA = np.array(
        [[np.expm1(0.02), np.expm1(0.04)], [np.expm1(-0.02), np.expm1(-0.04)]]
    )
    cA = np.linalg.solve(
        eA, np.stack([col("rept_Ap") - c0, col("rept_Am") - c0]).reshape(2, -1)
    ).reshape(2, ncg, -1)
    dcol = {
        "omch2": (col("rept_oc+") - col("rept_oc-")) / 0.012,
        "h": (col("rept_h+") - col("rept_h-")) / 0.04,
        "n_s": (col("rept_ns+") - col("rept_ns-")) / 0.04,
    }
    coef_fj, cAj = jnp.asarray(coef_f), jnp.asarray(cA)
    dcolj = [(ix[p], jnp.asarray(v)) for p, v in dcol.items()]

    if damp:  # the same structure on each s node, 15 power columns
        from scipy.interpolate import CubicSpline

        NC = 15
        sgrid = np.r_[0.0, np.asarray(nl["damp_grid"], float)]
        assert sgrid[-1] >= smax, f"SMAX {smax} beyond the damped grid {sgrid[-1]}"

        def colp(grp):
            return np.where(keep[None], Cbnd[G[grp] : G[grp] + NC][:, gb, ga, gc], 0.0)

        def dname(grp, sv):
            return grp if sv == 0 else f"{grp}@{damp}{sv:g}"

        dcf, dcA, ddc = [], [], []
        for sv in sgrid:

            def cd(grp):
                return colp(dname(grp, sv))

            d0 = cd("rept")
            cf = np.linalg.lstsq(
                V, np.stack([cd(g) for g in fgrps]).reshape(len(fgrps), -1), rcond=None
            )[0]
            dcf.append(cf.reshape(5, NC, -1))
            dcA.append(
                np.linalg.solve(
                    eA,
                    np.stack([cd("rept_Ap") - d0, cd("rept_Am") - d0]).reshape(2, -1),
                ).reshape(2, NC, -1)
            )
            ddc.append(
                [
                    (cd("rept_oc+") - cd("rept_oc-")) / 0.012,
                    (cd("rept_h+") - cd("rept_h-")) / 0.04,
                    (cd("rept_ns+") - cd("rept_ns-")) / 0.04,
                ]
            )
        dcfj, dcAj = (
            jnp.asarray(np.array(dcf)),
            jnp.asarray(np.array(dcA)),
        )  # (ns, 5, NC, ngg), (ns, 2, NC, ngg)
        ddcj = jnp.asarray(np.array(ddc))  # (ns, 3, NC, ngg)
        dpar = jnp.array([ix[p] for p in ("omch2", "h", "n_s")])
        spl = CubicSpline(
            sgrid, np.eye(len(sgrid))
        )  # not-a-knot cardinal basis: weights linear in node values
        splc, sgj = jnp.asarray(spl.c), jnp.asarray(sgrid)  # (4, nint, ns)
        svix = jnp.array([ix[f"sv_b{g}"] for g in range(5)])

        def swts(sab):  # (ngg,) -> (ns, ngg)
            i = jnp.clip(
                jnp.searchsorted(sgj, sab, side="right") - 1, 0, len(sgrid) - 2
            )
            t = sab - sgj[i]
            cc = splc[:, i, :]  # (4, ngg, ns)
            return (
                ((cc[0] * t[:, None] + cc[1]) * t[:, None] + cc[2]) * t[:, None] + cc[3]
            ).T

        # DAMPPOLY=P: the damping increment (damped - undamped columns) as a degree-P polynomial in s fitted through
        # the nodes <= SMAX, with the f polynomial, A_s scaling and linear omch2 / h / n_s steps; ~P / len(nodes) of
        # the spline's cost.
        dpoly = int(os.environ.get("DAMPPOLY", "0"))
        if dpoly:
            nd = np.flatnonzero((sgrid > 0) & (sgrid <= smax))
            M = sgrid[nd, None] ** np.arange(1, dpoly + 1)[None]

            def fitp(arr):
                return np.linalg.lstsq(
                    M, (arr[nd] - arr[0:1]).reshape(len(nd), -1), rcond=None
                )[0].reshape((dpoly,) + arr.shape[1:])

            Epf, EpA = (
                jnp.asarray(fitp(np.array(dcf))),
                jnp.asarray(fitp(np.array(dcA))),
            )  # (P, 5, NC, ngg), (P, 2, NC, ngg)
            Epc = jnp.asarray(fitp(np.array(ddc)))  # (P, 3, NC, ngg)

        def dcolumns_poly(x, c0):
            u = x[ix["A_f"]] - 1.0
            dl = x[ix["logA"]] - x0j[ix["logA"]]
            e = Epf[:, 4]
            for k in (3, 2, 1, 0):
                e = e * u + Epf[:, k]
            e = (
                e + jnp.expm1(dl) * EpA[:, 0] + jnp.expm1(2 * dl) * EpA[:, 1]
            )  # (P, NC, ngg)
            e = e + jnp.einsum("p,qpcg->qcg", x[dpar] - x0j[dpar], Epc)
            sv = x[svix]
            sab = (sv[gbin_a] + sv[gbin_c]) / 2
            out = e[dpoly - 1]
            for p in range(dpoly - 2, -1, -1):  # Horner in s, no constant term
                out = out * sab + e[p]
            return c0[:NC] + out * sab

        def dcolumns(x, c0=None):
            """The 15 damped power columns at each element's s_ab: (NC, ngg)."""
            if dpoly:
                return dcolumns_poly(x, columns(x) if c0 is None else c0)
            u = x[ix["A_f"]] - 1.0
            dl = x[ix["logA"]] - x0j[ix["logA"]]
            c = dcfj[:, 4]
            for k in (3, 2, 1, 0):
                c = c * u + dcfj[:, k]
            c = c + jnp.expm1(dl) * dcAj[:, 0] + jnp.expm1(2 * dl) * dcAj[:, 1]
            c = c + jnp.einsum("p,spcg->scg", x[dpar] - x0j[dpar], ddcj)
            sv = x[svix]
            sab = (sv[gbin_a] + sv[gbin_c]) / 2
            return jnp.einsum("sg,scg->cg", swts(sab), c)

    def columns(x):
        u = x[ix["A_f"]] - 1.0
        dl = x[ix["logA"]] - x0j[ix["logA"]]
        c = coef_fj[4]
        for k in (3, 2, 1, 0):  # Horner: u ** 0 has a NaN derivative at u = 0
            c = c * u + coef_fj[k]
        c = c + jnp.expm1(dl) * cAj[0] + jnp.expm1(2 * dl) * cAj[1]
        for a, d in dcolj:
            c = c + (x[a] - x0j[a]) * d
        return c

    GLT = {
        q: jnp.asarray(
            parts["GLT"][q][
                np.asarray(el[2], int), np.asarray(el[3], int), np.asarray(el[1], int)
            ]
        )
        for q in ("b2", "bs", "b3", "a0")
    }
    le, lt = np.asarray(el[0], int), np.asarray(el[2], int)
    auto = ga == gc
    gbin_a, gbin_c, lbin = (
        jnp.asarray(bins[ga]),
        jnp.asarray(bins[gc]),
        jnp.asarray(bins[lt]),
    )
    inv_n = jnp.asarray(np.where(auto, 1 / n_sr[ga], 0.0))
    gaj, gcj = jnp.asarray(ga), jnp.asarray(gc)

    def template(x, cols=None, dcols=None):
        """Delta_T at every element (gg: REPT minus its Kaiser, + shot noise; gl: real-space loops, Limber)."""
        if linear:
            return jnp.zeros(ne)
        c = columns(x) if cols is None else cols
        if damp:  # damped power, undamped Kaiser subtracted
            c = jnp.concatenate([dcolumns(x, c) if dcols is None else dcols, c[15:]], 0)
        bb = x[jnp.array([ix[f"bias_b{g}"] for g in range(5)])]
        bt = bb[jnp.asarray(bins)]
        Ba, Bc = bt[gaj], bt[gcj]
        nu = {q: x[jnp.array([ix[f"{q}_b{g}"] for g in range(5)])] for q in nuis}
        qa = {q: v[gbin_a] for q, v in nu.items()}
        qc = {q: v[gbin_c] for q, v in nu.items()}

        def m(q):
            return (qa[q] + qc[q]) / 2

        mb = (Ba + Bc) / 2

        def sym(xa, xc, ya, yc):
            return (xa * yc + ya * xc) / 2

        coef = [
            1.0,
            mb,
            Ba * Bc,
            m("b2"),
            sym(Ba, Bc, qa["b2"], qc["b2"]),
            qa["b2"] * qc["b2"],
            m("bs"),
            sym(Ba, Bc, qa["bs"], qc["bs"]),
            sym(qa["b2"], qc["b2"], qa["bs"], qc["bs"]),
            qa["bs"] * qc["bs"],
            m("b3"),
            sym(Ba, Bc, qa["b3"], qc["b3"]),
            m("a0"),
            m("a2"),
            m("a4"),
        ]
        gg = sum(k * c[i] for i, k in enumerate(coef))
        gg = gg - (Ba * Bc * c[18] + (Ba + Bc) * c[16] + c[17])
        if fog:
            gg = gg - m("cv") * (c[19] + mb * c[20] + Ba * Bc * c[21])
        gg = gg + jnp.where(auto, qa["sn"], 0.0) * inv_n
        dl = x[ix["logA"]] - x0j[ix["logA"]]
        gl = sum(
            nu[q][lbin] / 2 * jnp.exp((1 if q == "a0" else 2) * dl) * GLT[q]
            for q in ("b2", "bs", "b3", "a0")
        )
        return jnp.zeros(ne).at[ge].set(gg).at[le].set(gl)

    def dcorr(x):
        bb = x[jnp.array([ix[f"bias_b{g}"] for g in range(5)])][jnp.asarray(bins)]
        Ba, Bc, af = bb[gaj], bb[gcj], x[ix["A_f"]]
        dl = x[ix["logA"]] - x0j[ix["logA"]]
        d = jnp.exp(dl) * (Ba * Bc * DDe + af * (Ba * DRab + Bc * DRba) + af**2 * RRe)
        for a, arr in dlin:
            d = d + (x[a] - x0j[a]) * arr
        return jnp.zeros(ne).at[ge].set(d)

    def theta(x):
        return basej + Sj @ x

    selj = jnp.asarray(sel.astype(float))

    def model(x):
        return th.model(theta(x)) + dcorr(x) + template(x)

    derived = jax.jit(lambda x: th.derived(theta(x)))
    modelj = jax.jit(model)
    m0 = np.asarray(modelj(x0j))

    # second-order Taylor expansion of Theory in the x it reads, about a centre xc
    tix = np.flatnonzero(S.any(0))
    nt = len(tix)
    tixj = jnp.asarray(tix)

    def thm(y):
        return th.model(theta(y))

    j1 = jax.jit(lambda y, u: jax.jvp(thm, (y,), (u,))[1])
    j2 = jax.jit(
        lambda y, u, v: jax.jvp(lambda w: jax.jvp(thm, (w,), (u,))[1], (y,), (v,))[1]
    )
    E = np.eye(nx)[tix]

    def expand(xc):
        t1 = time.time()
        xcj = jnp.asarray(xc)
        T0 = thm(xcj)
        TJ = jnp.asarray(
            np.stack([np.asarray(j1(xcj, jnp.asarray(e))) for e in E], 1)
        )  # (ne, nt)
        TH = np.zeros((ne, nt, nt))
        for a in range(nt):
            for c in range(a, nt):
                TH[:, a, c] = TH[:, c, a] = np.asarray(
                    j2(xcj, jnp.asarray(E[a]), jnp.asarray(E[c]))
                )
        TH = jnp.asarray(TH)
        print(
            f"[post] Theory Taylor expansion in {nt} parameters: {time.time() - t1:.0f}s",
            flush=True,
        )

        def model_q(x):
            d = x[tixj] - xcj[tixj]
            return (
                T0
                + TJ @ d
                + 0.5 * jnp.einsum("eab,a,b->e", TH, d, d)
                + dcorr(x)
                + template(x)
            )

        return model_q

    model_q = expand(x0)

    # ---- the cheap-template errors: approximation vs the exact REPT variant, as chi^2 ------------------------
    tmpl_np = parts["tmpl"]
    th0b = {q: np.asarray(TH0[q]) for q in NUIS}
    errs = {}
    for grp, setx in (
        []
        if linear
        else [(g, {"A_f": var[g][0]}) for g in fgrps if g != "rept"]
        + [
            ("rept_A+0.1", {"logA": x0[ix["logA"]] + 0.1}),
            ("rept_A-0.1", {"logA": x0[ix["logA"]] - 0.1}),
            ("rept_oc++", {"omch2": x0[ix["omch2"]] + 0.018}),
        ]
    ):
        x = x0.copy()
        if damp:  # s = 0: the undamped node, against loop_shifts' tmpl
            x[np.asarray(svix)] = 0.0
        for k, v in setx.items():
            x[ix[k]] = v
        exact = tmpl_np(th0b, grp)
        if grp.startswith(
            "rept_A"
        ):  # tmpl's GL piece scales by GLA, not by dl: compare gg only
            exact = np.where(np.isin(np.arange(ne), ge), exact, 0.0)
        approx = np.asarray(template(jnp.asarray(x)))
        if grp.startswith("rept_A"):
            approx = np.where(np.isin(np.arange(ne), ge), approx, 0.0)
        r = (exact - approx) * sel
        errs[grp] = float(r @ Cinv @ r)
    for sv in (
        np.asarray(nl["damp_s"])[
            (np.asarray(nl["damp_parent"]) == "rept")
            & (np.asarray(nl["damp_form"]) == damp)
        ]
        if damp
        else []
    ):
        if sv in sgrid or sv > smax:
            continue
        x = x0.copy()
        x[np.asarray(svix)] = sv  # the spline in s against an exact off-grid column set
        r = (
            np.asarray(
                template(jnp.asarray(x), dcols=jnp.asarray(colp(f"rept@{damp}{sv:g}")))
                - template(jnp.asarray(x))
            )
            * sel
        )
        errs[f"spline_s{sv:g}"] = float(r @ Cinv @ r)
    for grp, setx in (
        [
            ("rept_oc+", {"omch2": x0[ix["omch2"]] + 0.006}),
            ("rept_h+", {"h": x0[ix["h"]] + 0.02}),
            ("rept_f1.2", {"A_f": 1.2}),
        ]
        if damp
        else []
    ):
        for sv in (5.0, 10.0):  # the damped columns away from the fiducial cosmology
            if sv > smax:
                continue
            x = x0.copy()
            x[np.asarray(svix)] = sv
            for k, v in setx.items():
                x[ix[k]] = v
            xj = jnp.asarray(x)
            r = (
                np.asarray(
                    template(xj, dcols=jnp.asarray(colp(f"{grp}@{damp}{sv:g}")))
                    - template(xj)
                )
                * sel
            )
            errs[f"{grp}_s{sv:g}"] = float(r @ Cinv @ r)
    print(
        "[post] template approximation chi^2 vs exact REPT variants: "
        + " ".join(f"{k} {v:.3g}" for k, v in errs.items()),
        flush=True,
    )
    x00 = x0j.at[svix].set(0.0) if damp else x0j
    assert linear or np.allclose(
        np.asarray(template(x00)),
        tmpl_np(th0b) * 1.0,
        rtol=1e-6,
        atol=1e-12 * np.abs(m0).max(),
    ), "JAX template at x0 differs from loop_shifts' tmpl"

    # ---- log posterior -----------------------------------------------------------------------------------
    lo_j, hi_j = (
        jnp.asarray(np.where(np.isfinite(lo), lo, -1e30)),
        jnp.asarray(np.where(np.isfinite(hi), hi, 1e30)),
    )
    mu_j, sd_j, g_j = (
        jnp.asarray(np.nan_to_num(pmu)),
        jnp.asarray(np.where(gauss, psd, 1.0)),
        jnp.asarray(gauss),
    )

    bterm = (
        (lambda x: -5.0 * (x[ix["logA"]] - x0j[ix["logA"]]))
        if bphys
        else (lambda x: 0.0)
    )

    def make(data, mdl=model):
        dj = jnp.asarray(data)

        def lp(x):
            r = (dj - mdl(x)) * selj
            pr = jnp.where(g_j, ((x - mu_j) / sd_j) ** 2, 0.0).sum() + bterm(x)
            inside = jnp.all((x >= lo_j) & (x <= hi_j))
            return jnp.where(inside, -0.5 * (chi2(r) + pr), -jnp.inf)

        return lp

    # the nuisances that enter linearly (b3, the counterterms, shot noise, c_v) are marginalised analytically: with
    # Gaussian priors and a fixed covariance the integral is exact, and its log det is the prior-volume term
    lin = np.array(
        [ix[f"{q}_b{g}"] for q in nuis if q not in ("b2", "bs") for g in range(5)], int
    )
    sv = np.setdiff1d(np.arange(nx), lin)
    linj, svj = jnp.asarray(lin), jnp.asarray(sv)
    mul, Pl = jnp.asarray(x0[lin]), jnp.asarray(psd[lin] ** -2.0)
    assert np.allclose(x0[lin], pmu[lin])

    def full(t):
        return x0j.at[svj].set(t)  # linear nuisances at their prior means

    phys = os.environ.get("PHYS") == "1"
    physl = jnp.asarray(np.array([names[a].split("_")[0] != "sn" for a in lin]))
    physx = jnp.asarray(np.array([n.split("_")[0] in ("b2", "bs") for n in names]))

    def make_marg(data, mdl=model):
        dj = jnp.asarray(data)

        def lpm(t):
            x = full(t)
            if linear:  # nothing to marginalise
                r = (dj - mdl(x)) * selj
                pr = jnp.where(g_j, ((x - mu_j) / sd_j) ** 2, 0.0).sum() + bterm(x)
                return jnp.where(
                    jnp.all((x >= lo_j) & (x <= hi_j)), -0.5 * (chi2(r) + pr), -jnp.inf
                )
            # PHYS: priors on the loop nuisances times s = A_s / A_s,fid (sigma8^2 at a fixed shape), with the
            # Jacobian: lambda ~ N(mu / s, sd / s) for the marginalised ones, s N(q s; mu, sd) for b2, bs
            s = jnp.exp(x[ix["logA"]] - x0j[ix["logA"]]) if phys else 1.0
            sl = jnp.where(physl, s, 1.0)
            l0 = mul / sl
            x = x.at[linj].set(l0)
            r = (dj - mdl(x)) * selj
            A = jax.jacfwd(lambda lv: template(x.at[linj].set(lv)))(l0) * selj[:, None]
            CA = cinv(A)
            F = A.T @ CA + jnp.diag(Pl * sl**2)
            bb = CA.T @ r
            c = (
                chi2(r)
                - bb @ jnp.linalg.solve(F, bb)
                + jnp.linalg.slogdet(F)[1]
                - 2 * jnp.log(sl).sum()
            )
            xs = jnp.where(physx, x * s, x)
            pr = (
                jnp.where(g_j, ((xs - mu_j) / sd_j) ** 2, 0.0)[svj].sum()
                - 2 * jnp.where(physx, jnp.log(s), 0.0)[svj].sum()
                + bterm(x)
            )
            inside = jnp.all((x >= lo_j) & (x <= hi_j))
            return jnp.where(inside, -0.5 * (c + pr), -jnp.inf)

        return lpm

    jvp = jax.jit(
        lambda x, v: jax.jvp(model, (x,), (v,))[1]
    )  # one tangent at a time: bounded memory
    eye = np.eye(nx)

    def jac(x):
        return np.stack(
            [np.asarray(jvp(x, jnp.asarray(eye[a]))) for a in range(nx)], axis=1
        )

    # the Fisher convention of fisher3d: flat priors as Gaussians of width (max - min) / sqrt 12
    wfis = np.where(gauss, psd, (hi - lo) / 12**0.5)
    Pfis = np.diag(wfis**-2.0)
    Pgauss = np.diag(np.where(gauss, psd, np.inf) ** -2.0)

    def gn_fit(data, lp):
        """Gauss-Newton on chi^2 + Gaussian priors with a backtracking line search (loop_shifts' fit)."""
        x = x0.copy()
        f0 = -2 * float(lp(jnp.asarray(x)))
        for it in range(60):
            J = np.asarray(jac(jnp.asarray(x))) * sel[:, None]
            r = (data - np.asarray(modelj(jnp.asarray(x)))) * sel
            F = J.T @ Cinv @ J
            g = J.T @ Cinv @ r - Pgauss @ np.nan_to_num(x - pmu)
            step = np.linalg.solve(F + Pfis, g)
            for alpha in (1.0, 0.5, 0.25, 0.1, 0.03):
                x2 = x + alpha * step
                f1 = -2 * float(lp(jnp.asarray(x2)))
                if f1 <= f0:
                    break
            if not f1 <= f0:
                break
            x, f0 = x2, f1
            if np.max(np.abs(step) / wfis) < 1e-4:
                break
        J = np.asarray(jac(jnp.asarray(x))) * sel[:, None]
        return x, f0, it + 1, J.T @ Cinv @ J

    # ---- profile in A_f: chi^2 + the Gaussian priors as penalties (in the physical basis when PHYS), no Jacobians
    # and no BPHYS term, minimised over the other parameters by Gauss-Newton at each A_f on a grid --------------
    physn = jnp.asarray(
        np.array(
            [n.rsplit("_", 1)[0] in nuis and n.split("_")[0] != "sn" for n in names]
        )
    )

    def pres(x):
        sc = jnp.exp(x[ix["logA"]] - x0j[ix["logA"]]) if phys else 1.0
        return jnp.where(g_j, (jnp.where(physn, x * sc, x) - mu_j) / sd_j, 0.0)

    presj, Jpres = jax.jit(pres), jax.jit(jax.jacfwd(pres))

    def pobj(data, x):
        xj = jnp.asarray(x)
        if not np.all((x >= lo) & (x <= hi)):
            return np.inf
        r = (data - np.asarray(modelj(xj))) * sel
        return float(r @ Cinv @ r + np.sum(np.asarray(presj(xj)) ** 2))

    def prof_fit(data, x, fixed=()):
        free = np.setdiff1d(np.arange(nx), np.asarray(fixed, int))
        D = np.diag(
            np.where(gauss, 0.0, wfis**-2.0)
        )  # damping on the flat ones; the fixed point is unchanged
        x = x.copy()
        f0 = pobj(data, x)
        for it in range(60):
            xj = jnp.asarray(x)
            J = np.asarray(jac(xj)) * sel[:, None]
            r = (data - np.asarray(modelj(xj))) * sel
            Jp, rp = np.asarray(Jpres(xj)), np.asarray(presj(xj))
            F = J.T @ Cinv @ J + Jp.T @ Jp + D
            g = J.T @ Cinv @ r - Jp.T @ rp
            step = np.zeros(nx)
            step[free] = np.linalg.solve(F[np.ix_(free, free)], g[free])
            for alpha in (1.0, 0.5, 0.25, 0.1, 0.03):
                f1 = pobj(data, x + alpha * step)
                if f1 <= f0:
                    break
            if not f1 <= f0:
                break
            x, f0 = x + alpha * step, f1
            if np.max(np.abs(step) / wfis) < 1e-4:
                break
        return x, f0, it + 1

    def profile(data, xm, sig):
        """Profile -2 log L of A_f on MAP +- 3 sigma, walking outward from the MAP; its minimum and Delta chi^2 = 1 interval."""
        from scipy.interpolate import CubicSpline

        t1 = time.time()
        xh, fh, ith = prof_fit(data, xm)  # the profile objective's own minimum
        a = ix["A_f"]
        grid = xh[a] + sig * np.arange(-3, 3.01, 0.5)
        grid = grid[(grid > AF_RANGE[0]) & (grid < AF_RANGE[1])]
        val, der, its = {}, {}, {}
        for side in (grid[grid >= xh[a]], grid[grid < xh[a]][::-1]):
            x = xh.copy()
            for af in side:
                x[a] = af
                x, f, n = prof_fit(data, x, fixed=[a])
                d = np.asarray(derived(jnp.asarray(x)))
                val[af], der[af], its[af] = (
                    f,
                    dict(S8=float(d[1]), Omega_m=float(d[2])),
                    n,
                )
        g_ = np.array(sorted(val))
        v = np.array([val[k] for k in g_]) - fh
        cs = CubicSpline(g_, v)
        fine = np.linspace(g_[0], g_[-1], 4001)
        vf = cs(fine)
        amin = float(fine[np.argmin(vf)])
        lo_ = fine[: np.argmin(vf) + 1][vf[: np.argmin(vf) + 1] >= 1]
        hi_ = fine[np.argmin(vf) :][vf[np.argmin(vf) :] >= 1]
        lo_, hi_ = (
            (float(lo_[-1]) if len(lo_) else np.nan),
            (float(hi_[0]) if len(hi_) else np.nan),
        )
        sp = (hi_ - lo_) / 2
        out = dict(
            af_hat=float(xh[a]),
            af_min_spline=amin,
            lo=lo_,
            hi=hi_,
            sigma=sp,
            shift=(float(xh[a]) - 1.0) / sp,
            shift_mid=((lo_ + hi_) / 2 - 1.0) / sp,
            grid=g_.tolist(),
            dchi2=v.tolist(),
            iters=[its[k] for k in g_],
            derived=[der[k] for k in g_],
            hat_iters=ith,
            seconds=time.time() - t1,
        )
        print(
            f"[post] profile A_f: min {xh[a]:.4f} ({ith} it), 68% [{lo_:.4f}, {hi_:.4f}], sigma {sp:.4f}, "
            f"shift {out['shift']:+.3f} (interval midpoint {out['shift_mid']:+.3f}); dchi2 "
            + " ".join(f"{k:.3f}:{w:.2f}" for k, w in zip(g_, v))
            + f" ({time.time() - t1:.0f}s)",
            flush=True,
        )
        return out

    def summary(x, cov):
        Jd = np.asarray(jax.jacfwd(lambda y: th.derived(theta(y)))(jnp.asarray(x)))
        sd = np.sqrt(np.diag(Jd @ cov @ Jd.T))
        return dict(
            S8=float(sd[1]),
            Omega_m=float(sd[2]),
            A_f=float(np.sqrt(cov[ix["A_f"], ix["A_f"]])),
        )

    der0 = np.asarray(derived(x0j))
    truth_vals = dict(S8=float(der0[1]), Omega_m=float(der0[2]), A_f=1.0)
    nchain = int(os.environ.get("NCHAIN", "4"))
    nwarm, nsamp = (
        int(os.environ.get("NWARM", "1000")),
        int(os.environ.get("NSAMP", "1000")),
    )
    res = dict(
        names=names,
        x0=x0.tolist(),
        truth=truth_vals,
        dc_recon_err=dc_recon_err,
        template_chi2_err=errs,
        fog=fog,
        pscale=pscale,
        kmax=kmax,
        phys=os.environ.get("PHYS") == "1",
        n_data=int(sel.sum()),
        linear=linear,
        npw=npw,
        hprior=hprior,
        bphys=bphys,
        damp=damp,
        smax=smax,
        xsep=xsep,
        sprior=sprior,
    )
    for lab in os.environ["SAMPLE"].split(","):
        t1 = time.time()
        Dt = np.asarray(template(x0j)) if lab == "self" else parts["truth"](lab)
        data = m0 - np.asarray(template(x0j)) + Dt
        lp = jax.jit(make(data))
        lpq = jax.jit(make(data, model_q))
        xm, fm, its, F = gn_fit(data, lp)
        cov_fis = np.linalg.inv(F + Pfis)
        lap = summary(xm, cov_fis)
        dm = np.asarray(derived(jnp.asarray(xm)))
        mapv = dict(S8=float(dm[1]), Omega_m=float(dm[2]), A_f=float(xm[ix["A_f"]]))
        out = dict(
            map=mapv,
            laplace_sigma=lap,
            gn_iters=its,
            map_chi2=float(fm),
            map_x=xm.tolist(),
            map_shift={k: (mapv[k] - truth_vals[k]) / lap[k] for k in mapv},
        )
        print(
            f"[post] {lab}: MAP shifts "
            + " ".join(f"{k} {v:+.3f}" for k, v in out["map_shift"].items())
            + " | Laplace sigma "
            + " ".join(f"{k} {v:.4f}" for k, v in lap.items())
            + f" ({its} it, {time.time() - t1:.0f}s)",
            flush=True,
        )

        if os.environ.get("PROFILE") == "1":
            out["profile"] = profile(data, xm, lap["A_f"])
        if os.environ.get("NOSAMPLE"):
            res[lab] = out
            continue
        # NUTS on the non-linear parameters t = x[sv] (linear nuisances marginalised), in whitened coordinates
        # y = c + L z: a pilot about the MAP (Laplace whitening, Taylor about x0), then the main run with Theory
        # re-expanded about the pilot's mean and whitened by the pilot's covariance
        from numpyro.infer import MCMC, NUTS

        ns_ = len(sv)
        lps, lpq = jax.jit(make_marg(data)), jax.jit(make_marg(data, model_q))
        # flat-prior parameters through a logistic map (no walls for NUTS to diverge on), Jacobian included
        los, his = lo[sv], hi[sv]
        bnd = np.isfinite(los) & np.isfinite(his)
        bj, loj, wj = (
            jnp.asarray(bnd),
            jnp.asarray(np.where(bnd, los, 0.0)),
            jnp.asarray(np.where(bnd, his - los, 1.0)),
        )

        def to_t(y):
            return jnp.where(bj, loj + wj * jax.nn.sigmoid(y), y)

        def logjac(y):
            return jnp.where(
                bj, jnp.log(wj) + jax.nn.log_sigmoid(y) + jax.nn.log_sigmoid(-y), 0.0
            ).sum()

        def to_y(t):
            u = np.clip(
                (t - np.where(bnd, los, 0.0)) / np.where(bnd, his - los, 1.0),
                1e-12,
                1 - 1e-12,
            )
            return np.where(bnd, np.log(u / (1 - u)), t)

        def dtdy(y):
            sg = 1 / (1 + np.exp(-y))
            return np.where(bnd, (his - los) * sg * (1 - sg), 1.0)

        def nuts(lpfn, c, L, nw, ns, nc, seed):
            """NUTS on z, y = c + L z, t = to_t(y); returns full x samples (chain, n, nx) and the extras."""
            Lj, cj = jnp.asarray(L), jnp.asarray(c)

            def pot(z):
                y = cj + Lj @ z
                return -(lpfn(to_t(y)) + logjac(y))

            gp = jax.jit(jax.grad(pot))
            gz = gp(jnp.zeros(ns_)).block_until_ready()
            tg = time.time()
            [gp(jnp.full(ns_, 0.01 * k)).block_until_ready() for k in range(10)]
            print(
                f"[post] potential at the centre {float(pot(jnp.zeros(ns_))):.3f}, |grad| {float(jnp.linalg.norm(gz)):.3g}, "
                f"finite {bool(jnp.all(jnp.isfinite(gz)))}, {(time.time() - tg) * 100:.1f} ms per gradient",
                flush=True,
            )
            kern = NUTS(
                potential_fn=jax.jit(pot),
                dense_mass=True,
                target_accept_prob=0.9,
                max_tree_depth=10,
            )
            mc = MCMC(
                kern,
                num_warmup=nw,
                num_samples=ns,
                num_chains=nc,
                chain_method="parallel"
                if jax.local_device_count() >= nc
                else "sequential",
                progress_bar=False,
            )
            z0 = 0.3 * np.random.default_rng(seed).standard_normal((nc, ns_))
            mc.run(
                jax.random.PRNGKey(seed),
                init_params=jnp.asarray(z0 if nc > 1 else z0[0]),
                extra_fields=("num_steps", "diverging"),
            )
            Z = np.asarray(mc.get_samples(group_by_chain=True))
            ex = mc.get_extra_fields(group_by_chain=True)
            T = np.asarray(to_t(jnp.asarray(c + np.einsum("ij,cnj->cni", L, Z))))
            X = np.broadcast_to(x0, T.shape[:2] + (nx,)).copy()
            X[..., sv] = T
            return X, c + np.einsum("ij,cnj->cni", L, Z), ex

        t2 = time.time()
        ym = to_y(xm[sv])
        Lp0 = dtdy(ym)[:, None] ** -1 * np.linalg.cholesky(
            cov_fis[np.ix_(sv, sv)]
        )  # marginal Laplace, in y
        Xp, Yp, exp_ = nuts(
            lpq,
            ym,
            Lp0,
            int(os.environ.get("PWARM", "400")),
            int(os.environ.get("PSAMP", "400")),
            2,
            11,
        )
        Xpf, Ypf = Xp.reshape(-1, nx), Yp.reshape(-1, ns_)
        xc, Cp = Xpf.mean(0), np.cov(Xpf[:, sv].T)
        yc, Cy = Ypf.mean(0), np.cov(Ypf.T)
        print(
            f"[post] {lab}: pilot steps {np.mean(exp_['num_steps']):.1f}, div {int(np.sum(exp_['diverging']))}, "
            f"{time.time() - t2:.0f}s; pilot width / Laplace, largest: "
            + ", ".join(
                f"{names[sv[a]]} {v:.1f}"
                for a, v in sorted(
                    enumerate(np.sqrt(np.diag(Cp) / np.diag(cov_fis)[sv])),
                    key=lambda t: -t[1],
                )[:6]
            ),
            flush=True,
        )
        out["pilot"] = dict(
            mean=xc.tolist(),
            std=np.sqrt(np.diag(Cp)).tolist(),
            steps=float(np.mean(exp_["num_steps"])),
            divergences=int(np.sum(exp_["diverging"])),
        )
        out["rounds"] = []
        for rnd in range(int(os.environ.get("ROUNDS", "3"))):
            # main run: Theory expanded about xc, whitened by Cy; if the weights collapse, re-expand about this
            # run's (weighted, when the weights allow) mean and run again
            mq = expand(xc)
            lpq2 = jax.jit(make_marg(data, mq))
            t2 = time.time()
            X, Y, ex = nuts(
                lpq2,
                yc,
                np.linalg.cholesky(Cy + 1e-12 * np.diag(np.diag(Cy))),
                nwarm,
                nsamp,
                nchain,
                rnd,
            )
            Z = Y
            Xf, Yf = X.reshape(-1, nx), Y.reshape(-1, ns_)
            t4 = time.time()  # importance weights: exact Theory / Taylor
            lw = np.array(
                [float(lps(jnp.asarray(x[sv])) - lpq2(jnp.asarray(x[sv]))) for x in Xf]
            )
            lw = np.where(np.isfinite(lw), lw, -np.inf)
            w = np.exp(lw - lw.max())
            w /= w.sum()
            ess = float(1 / np.sum(w**2))
            zs = (Xf[:, sv] - Xf[:, sv].mean(0)) / Xf[:, sv].std(0)
            top = np.argsort(-w)[:5]
            diag = [
                dict(
                    w=float(w[i]),
                    lw=float(lw[i]),
                    worst={
                        names[sv[a]]: float(zs[i, a])
                        for a in np.argsort(-np.abs(zs[i]))[:3]
                    },
                )
                for i in top
            ]
            out["rounds"].append(
                dict(
                    ess=ess,
                    centre=xc.tolist(),
                    top=diag,
                    steps=float(np.mean(ex["num_steps"])),
                    divergences=int(np.sum(ex["diverging"])),
                    seconds=time.time() - t2,
                )
            )
            print(
                f"[post] {lab}: round {rnd} weights ESS {ess:.0f}/{len(w)}, std dlogw {np.std(lw[np.isfinite(lw)]):.2f}; "
                f"heaviest samples' most extreme parameters (z): "
                + "; ".join(
                    ", ".join(f"{k} {v:+.1f}" for k, v in d["worst"].items())
                    for d in diag[:3]
                ),
                flush=True,
            )
            if ess >= 0.15 * len(w):
                break
            wc = w if ess >= 50 else np.full(len(w), 1 / len(w))
            xc = X.reshape(-1, nx).T @ wc
            yc, Cy = Yf.mean(0), np.cov(Yf.T)
        D3 = np.asarray(jax.vmap(derived)(jnp.asarray(Xf))).reshape(nchain, nsamp, 3)
        ch = dict(S8=D3[..., 1], Omega_m=D3[..., 2], A_f=X[..., ix["A_f"]])
        out["weights"] = dict(
            ess=ess,
            n=len(w),
            dlogw_std=float(np.std(lw[np.isfinite(lw)])),
            seconds=time.time() - t4,
        )

        def stats(flat, wt, k):
            mean = float(np.sum(wt * flat))
            std = float(np.sqrt(np.sum(wt * (flat - mean) ** 2)))
            o = np.argsort(flat)
            cw = np.cumsum(wt[o])
            q16, q50, q84 = (
                float(flat[o][np.searchsorted(cw, q)]) for q in (0.16, 0.5, 0.84)
            )
            return dict(
                mean=mean,
                std=std,
                q16=q16,
                q50=q50,
                q84=q84,
                mean_shift=(mean - truth_vals[k]) / std,
                median_shift=(q50 - truth_vals[k]) / std,
                proj=(mean - mapv[k]) / std,
                width_ratio=std / lap[k],
            )

        post, post_q = {}, {}
        for k, v in ch.items():
            flat = v.ravel()
            wv = v.mean(1).var(ddof=1) * nsamp
            bv = v.var(1, ddof=1).mean()  # Gelman-Rubin (unweighted)
            post[k] = dict(
                stats(flat, w, k),
                rhat=float(np.sqrt(((nsamp - 1) / nsamp * bv + wv / nsamp) / bv))
                if nchain > 1
                else None,
            )
            post_q[k] = stats(flat, np.full(len(flat), 1 / len(flat)), k)
        out["post"], out["post_taylor"] = post, post_q
        out["nuts"] = dict(
            steps_mean=float(np.mean(ex["num_steps"])),
            divergences=int(np.sum(ex["diverging"])),
            seconds=time.time() - t2,
            y_std=Z.reshape(-1, ns_).std(0).tolist(),
            sampled=[names[a] for a in sv],
            x_mean=X.reshape(-1, nx).mean(0).tolist(),
            x_std=X.reshape(-1, nx).std(0).tolist(),
        )
        np.savez_compressed(
            os.environ.get("CHAINS", "chains") + f"_{lab}.npz",
            X=X.astype(np.float32),
            D3=D3,
            names=names,
            lw=lw,
        )
        print(
            f"[post] {lab}: "
            + " | ".join(
                f"{k} mean shift {v['mean_shift']:+.3f} proj {v['proj']:+.3f} width x{v['width_ratio']:.2f} "
                f"rhat {v['rhat'] or 0:.3f}"
                for k, v in post.items()
            )
            + f" | weights ESS {out['weights']['ess']:.0f}/{len(w)}, std dlogw {out['weights']['dlogw_std']:.3f}"
            + f" | steps {out['nuts']['steps_mean']:.1f}, div {out['nuts']['divergences']}, {out['nuts']['seconds']:.0f}s",
            flush=True,
        )
        res[lab] = out
    res["seconds"] = time.time() - t_start
    return res
