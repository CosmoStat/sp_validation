"""Intra-CCD shear power from single-epoch refits: PSF error that varies across a CCD.

A stack run with ``SP_SINGLE_EPOCH_DIR`` set writes, per tile, metacal refits
of each selected galaxy on each of its epochs alone
(``single_epoch/ngmix_1ep-<tile>_<n>.fits``). A galaxy's epoch shear minus the
weighted mean of its other epochs (the leave-one-out residual ``r``) cancels
intrinsic shape and true shear, leaving noise and whatever the epoch's PSF
model got wrong where the galaxy fell on that exposure's CCD.

Within each (exposure, CCD), the residuals of distinct galaxy pairs are
projected onto spatial modes: a constant, or the zero-mean first- and
second-order polynomials in CCD position. The estimator ``A`` is the
per-epoch variance of that mode amplitude in units of ``SIG_CONST²`` (0 when
the PSF error has no such component), with an exposure jackknife error and a
null from random rotations of ``r``. Only distinct pairs enter, so noise
gives no bias. v2.0.1 carries no single-epoch shapes, so this is read stack
against stack.
"""

import glob
import math
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

from sp_validation import ccds
from sp_validation.assembly.object_id import object_id

TYPES = ("noshear", "1p", "1m", "2p", "2m")
STEP = 0.01
# Per-epoch rms per component of a CCD-constant and of a zero-mean 1st+2nd
# order intra-CCD polynomial PSF error (single-epoch-ngmix-origin), which
# scale the two mode families' prior.
SIG_CONST = 0.0045
SIG_POLY = 0.0067
MODES = {
    "poly_all": ("poly", None),
    "linear_xy": ("poly", [0, 1]),
    "quad_x2_xy_y2": ("poly", [2, 3, 4]),
    "const": ("const", None),
}
S2N_EDGES = np.array([0, 3, 5, 7, 10, 15, 20, 30, 50, 100, 1e9])


def load(runs, tiles, object_ids):
    """Epoch refits of the galaxies ``object_ids`` on ``tiles``, under the
    run directories: one row per galaxy and epoch, with all five metacal
    fits unflagged and finite. ``None`` if the runs hold no refits."""
    tiles = set(tiles)
    seen, parts = set(), []
    for run in runs:
        for p in sorted(
            glob.glob(f"{run}/**/single_epoch/ngmix_1ep-*.fits", recursive=True)
        ):
            name = Path(p).name
            t = name[len("ngmix_1ep-") :].rsplit("_", 1)[0].replace("-", ".")
            if t not in tiles or name in seen:
                continue
            seen.add(name)
            d = fits.getdata(p)
            ok = np.all([d[f"flags_{k}"] == 0 for k in TYPES], axis=0)
            for k in TYPES:
                ok &= np.isfinite(d[f"g1_{k}"]) & np.isfinite(d[f"g2_{k}"])
            d = d[ok]
            parts.append(
                pd.DataFrame(
                    dict(
                        OBJECT_ID=np.asarray(object_id(np.full(len(d), float(t)), d["id"])),
                        EXPOSURE=d["exp"].astype(np.int64),
                        CCD=d["ccd"].astype(np.int16),
                        X=d["x"].astype(float),
                        Y=d["y"].astype(float),
                        S2N=d["s2n_noshear"].astype(float),
                        SIZE_RATIO=(d["T_noshear"] / d["T_psf_reconv"]).astype(float),
                        G1=d["g1_noshear"].astype(float),
                        G2=d["g2_noshear"].astype(float),
                        R=0.5
                        * (d["g1_1p"] - d["g1_1m"] + d["g2_2p"] - d["g2_2m"])
                        / (2 * STEP),
                        VAR=0.5 * (d["g1g1_cov_noshear"] + d["g2g2_cov_noshear"]),
                        P1=d["g1_psf_orig"].astype(float),
                        P2=d["g2_psf_orig"].astype(float),
                    )
                )
            )
    if not parts:
        return None
    ep = pd.concat(parts, ignore_index=True)
    return ep[np.isin(ep["OBJECT_ID"].to_numpy(), np.asarray(object_ids))].reset_index(
        drop=True
    )


def _groups(keys):
    o = np.argsort(keys, kind="stable")
    k = keys[o]
    cut = np.flatnonzero(k[1:] != k[:-1]) + 1
    return o, np.concatenate([[0], cut]), np.concatenate([cut, [len(k)]])


def _modes(x, y, kind):
    if kind == "const":
        return np.ones((len(x), 1))
    x = (x - x.mean()) / max(x.std(), 0.5)
    y = (y - y.mean()) / max(y.std(), 0.5)
    return np.stack(
        [x, y, x * x - np.mean(x * x), x * y - np.mean(x * y), y * y - np.mean(y * y)],
        axis=1,
    )


def _drop_pairs(idx, x, y, within, labels):
    """Local index pairs (i < j) of one unit to leave out of the estimator:
    closer than ``within`` pixels, or sharing a ``labels`` value ≥ 0."""
    from scipy.spatial import cKDTree

    pairs = set()
    if within:
        pairs |= cKDTree(np.c_[x[idx], y[idx]]).query_pairs(within)
    if labels is not None:
        lab = labels[idx]
        o = np.argsort(lab, kind="stable")
        ls = lab[o]
        for k in np.flatnonzero((ls[1:] == ls[:-1]) & (ls[1:] >= 0)):
            j = k + 1
            while j < len(ls) and ls[j] == ls[k]:
                pairs.add(tuple(sorted((int(o[k]), int(o[j])))))
                j += 1
    if not pairs:
        return None
    pa = np.array(sorted(pairs))
    return pa[:, 0], pa[:, 1]


def _units(exp, ccd, x, y, w, kind, cols, min_rows=10, drop_within=None, drop_labels=None):
    """Per-(exposure, CCD) mode projectors of the distinct-pair estimator,
    for units of at least ``min_rows`` rows, and the pairs each leaves out
    (:func:`_drop_pairs`)."""
    sig = SIG_POLY if kind == "poly" else SIG_CONST
    o, a, b = _groups(exp.astype(np.int64) * 100 + ccd.astype(np.int64))
    pre, u_exp, u_F = [], [], []
    for i0, i1 in zip(a, b):
        if i1 - i0 < min_rows:
            continue
        idx = o[i0:i1]
        B = _modes(x[idx], y[idx], kind)
        if cols is not None:
            B = B[:, cols]
        tr = float(np.trace(B.T @ B) / len(idx))
        if tr <= 0:
            continue
        P = sig**2 * np.eye(B.shape[1]) / tr
        Bw = B * w[idx, None]
        CP = B.T @ Bw @ P
        dg = np.sum((Bw @ P) * Bw, axis=1)
        drop = (
            _drop_pairs(idx, x, y, drop_within, drop_labels)
            if drop_within or drop_labels is not None
            else None
        )
        # Expectation of the distinct-pair sum: self-pairs (and dropped
        # pairs) carry no signal term, which matters for sparse units.
        F = 2.0 * (float(np.trace(CP @ CP)) - float(np.sum((dg / w[idx]) ** 2)))
        if drop is not None:
            ia, ib = drop
            K = np.sum((Bw[ia] @ P) * Bw[ib], axis=1)
            F -= 4.0 * float(np.sum(K**2 / (w[idx][ia] * w[idx][ib])))
        if F <= 0:
            continue
        pre.append((idx, Bw, P, dg, drop))
        u_exp.append(int(exp[idx[0]]))
        u_F.append(F)
    return pre, np.array(u_exp), np.array(u_F), (sig / SIG_CONST) ** 2


def _T(pre, e1, e2):
    t = np.empty(len(pre))
    for i, (idx, Bw, P, dg, drop) in enumerate(pre):
        a1, a2 = e1[idx], e2[idx]
        u1, u2 = Bw.T @ a1, Bw.T @ a2
        t[i] = u1 @ P @ u1 - dg @ a1**2 + u2 @ P @ u2 - dg @ a2**2
        if drop is not None:
            ia, ib = drop
            K = np.sum((Bw[ia] @ P) * Bw[ib], axis=1)
            t[i] -= 2 * np.sum(K * (a1[ia] * a1[ib] + a2[ia] * a2[ib]))
    return t


def _jackknife(t, u_exp, u_F, scale):
    exps = np.unique(u_exp)
    jk = np.array(
        [
            (t.sum() - t[u_exp == e].sum()) / (u_F.sum() - u_F[u_exp == e].sum())
            for e in exps
        ]
    ) * scale
    return float(math.sqrt((len(exps) - 1) / len(exps) * np.sum((jk - jk.mean()) ** 2)))


def amplitude(exp, ccd, x, y, w, r1, r2, kind, cols=None, nrot=60, seed=401, ref=None,
              min_rows=10, drop_within=None, drop_labels=None):
    """Distinct-pair intra-CCD mode power ``A`` of residuals ``r`` (units of
    ``SIG_CONST²`` per epoch), its exposure-jackknife and rotation-null
    errors. Given ``ref = (s1, s2)`` on the same rows, also ``A − A_ref``
    with the exposure jackknife of the difference (``delta_A``, ``se_delta``).
    ``drop_within`` (pixels) and ``drop_labels`` leave pairs out
    (:func:`_drop_pairs`); the normalisation keeps them, which matters only
    if they are a sizeable share of a CCD's pairs."""
    pre, u_exp, u_F, scale = _units(exp, ccd, x, y, w, kind, cols, min_rows, drop_within, drop_labels)
    if len(pre) < 5:
        return dict(n_units=len(pre))
    t = _T(pre, r1, r2)
    A = float(t.sum() / u_F.sum()) * scale
    rng = np.random.default_rng(seed)
    nulls = []
    for _ in range(nrot):
        ang = rng.uniform(0, 2 * np.pi, len(r1))
        c, s = np.cos(ang), np.sin(ang)
        nulls.append(_T(pre, c * r1 - s * r2, s * r1 + c * r2).sum() / u_F.sum() * scale)
    se_rot = float(np.std(nulls, ddof=1))
    out = dict(
        n_units=len(pre),
        n_exposures=int(len(np.unique(u_exp))),
        n_rows=int(len(r1)),
        A=A,
        se_jk=_jackknife(t, u_exp, u_F, scale),
        se_rot=se_rot,
        z_rot=A / se_rot if se_rot > 0 else None,
        sigma_epoch=math.sqrt(max(A, 0)) * SIG_CONST,
    )
    if ref is not None:
        d = t - _T(pre, *ref)
        out["delta_A"] = float(d.sum() / u_F.sum()) * scale
        out["se_delta"] = _jackknife(d, u_exp, u_F, scale)
    return out


def cross_amplitude(gal, star, kind, cols=None, min_gal=10, min_star=3):
    """Intra-CCD mode power shared by two sets on the same CCD-exposures:
    galaxy residuals ``gal`` and star residuals ``star``, each a dict of
    EXPOSURE, CCD, X, Y, w, r1, r2. Per unit, ``u_g P u_s`` over the
    galaxies' mode basis (stars projected on it), normalised as
    :func:`amplitude` is, so that two sets carrying the same pattern give
    the auto ``A`` of either; no pair is shared, so noise gives no bias.
    Exposure-jackknife error."""
    sig = SIG_POLY if kind == "poly" else SIG_CONST
    gk = gal["EXPOSURE"].astype(np.int64) * 100 + gal["CCD"].astype(np.int64)
    sk = star["EXPOSURE"].astype(np.int64) * 100 + star["CCD"].astype(np.int64)
    og, ag, bg = _groups(gk)
    os_, as_, bs = _groups(sk)
    skeys = {int(sk[os_[i0]]): os_[i0:i1] for i0, i1 in zip(as_, bs)}
    t, F, u_exp = [], [], []
    for i0, i1 in zip(ag, bg):
        if i1 - i0 < min_gal:
            continue
        ig = og[i0:i1]
        js = skeys.get(int(gk[ig[0]]))
        if js is None or len(js) < min_star:
            continue
        x, y = gal["X"][ig], gal["Y"][ig]
        xs, ys = star["X"][js], star["Y"][js]
        if kind == "const":
            Bg, Bs = np.ones((len(ig), 1)), np.ones((len(js), 1))
        else:
            mx, my = x.mean(), y.mean()
            sx, sy = max(x.std(), 0.5), max(y.std(), 0.5)
            def basis(a, b):
                a, b = (a - mx) / sx, (b - my) / sy
                return np.stack([a, b, a * a, a * b, b * b], axis=1)
            Bg, Bs = basis(x, y), basis(xs, ys)
            mean = Bg.mean(axis=0)
            Bg[:, 2:] -= mean[2:]
            Bs[:, 2:] -= mean[2:]
            if cols is not None:
                Bg, Bs = Bg[:, cols], Bs[:, cols]
        tr = float(np.trace(Bg.T @ Bg) / len(ig))
        P = sig**2 * np.eye(Bg.shape[1]) / tr
        Bwg, Bws = Bg * gal["w"][ig, None], Bs * star["w"][js, None]
        Cg, Cs = Bg.T @ Bwg, Bs.T @ Bws
        f = 2.0 * float(np.trace(Cg @ P @ Cs @ P))
        if f <= 0:
            continue
        ug1, ug2 = Bwg.T @ gal["r1"][ig], Bwg.T @ gal["r2"][ig]
        us1, us2 = Bws.T @ star["r1"][js], Bws.T @ star["r2"][js]
        t.append(ug1 @ P @ us1 + ug2 @ P @ us2)
        F.append(f)
        u_exp.append(int(gal["EXPOSURE"][ig[0]]))
    t, F, u_exp = np.array(t), np.array(F), np.array(u_exp)
    if len(t) < 5:
        return dict(n_units=len(t))
    scale = (sig / SIG_CONST) ** 2
    return dict(
        n_units=int(len(t)),
        A=float(t.sum() / F.sum()) * scale,
        se_jk=_jackknife(t, u_exp, F, scale),
    )


def residuals(ep):
    """Each epoch's calibrated shear minus its galaxy's other epochs, with
    weights: epochs are calibrated by the mean response in (S/N, size) cells,
    their formal variance rescaled per S/N bin by the scatter of same-galaxy
    epoch pairs. Galaxies with fewer than two epochs drop out."""
    s2n, rel = ep["S2N"].to_numpy(), ep["SIZE_RATIO"].to_numpy()
    r_edges = np.quantile(rel[np.isfinite(rel)], [0, 1 / 3, 2 / 3, 1])
    r_edges[0], r_edges[-1] = -np.inf, np.inf
    sb = np.clip(np.digitize(s2n, S2N_EDGES) - 1, 0, len(S2N_EDGES) - 2)
    cell = sb * 3 + np.clip(np.digitize(rel, r_edges) - 1, 0, 2)
    ncell = (len(S2N_EDGES) - 1) * 3
    n = np.bincount(cell, minlength=ncell)
    Rc = np.bincount(cell, ep["R"].to_numpy(), ncell) / np.maximum(n, 1)
    R = np.where(n[cell] > 0, Rc[cell], np.nan)
    keep = np.isfinite(R) & (R >= 0.05)
    ep, R, sb = ep[keep].reset_index(drop=True), R[keep], sb[keep]
    g1, g2 = ep["G1"].to_numpy() / R, ep["G2"].to_numpy() / R
    var = ep["VAR"].to_numpy() / R**2
    key = ep["OBJECT_ID"].to_numpy()

    o, a, b = _groups(key)
    ia, ib = [], []
    for i0, i1 in zip(a, b):
        idx = o[i0:i1]
        for m in range(len(idx)):
            ia.extend(idx[m] for _ in range(m + 1, len(idx)))
            ib.extend(idx[m + 1 :])
    ia, ib = np.array(ia, int), np.array(ib, int)
    vp = var[ia] + var[ib]
    sbp = np.minimum(sb[ia], sb[ib])
    nsc = np.ones(len(S2N_EDGES) - 1)
    for k in range(len(nsc)):
        m = sbp == k
        if m.sum() >= 50:
            z = np.concatenate([g1[ia[m]] - g1[ib[m]], g2[ia[m]] - g2[ib[m]]])
            z /= np.sqrt(np.concatenate([vp[m], vp[m]]))
            nsc[k] = 1.4826 * np.median(np.abs(z - np.median(z)))
    var = var * nsc[sb] ** 2

    _, gi = np.unique(key, return_inverse=True)
    multi = np.bincount(gi)[gi] >= 2
    ep, g1, g2, var, R = ep[multi].reset_index(drop=True), g1[multi], g2[multi], var[multi], R[multi]
    _, gi = np.unique(ep["OBJECT_ID"].to_numpy(), return_inverse=True)
    w = 1 / var
    Wo = np.bincount(gi, w)[gi] - w
    r1 = g1 - (np.bincount(gi, w * g1)[gi] - w * g1) / Wo
    r2 = g2 - (np.bincount(gi, w * g2)[gi] - w * g2) / Wo
    if "P1" in ep:
        for c in ("P1", "P2"):
            p = ep[c].to_numpy()
            ep[c.replace("P", "PO")] = (np.bincount(gi, w * p)[gi] - w * p) / Wo
    return ep, r1, r2, 1 / (var + 1 / Wo), gi, float(np.mean(R))


def calibrated(gal, ep):
    """The single-exposure shears of the galaxies ``gal``, as the arguments of
    :class:`sp_validation.correlation.SingleExposureShapes`.

    Each shape is divided by the mean response of the shapes in its cell of the
    galaxy's joint S/N (8 quantiles) and size ratio (3). A galaxy's weight ``w``
    is shared over its exposures in proportion to the depth of each CCD-exposure:
    the mean over its galaxies of their inverse variance there relative to their
    other exposures. A fit's own variance must not set its weight: it depends on
    the fitted shape, and a weight that follows it gives all faint galaxies of an
    exposure a common shear. Galaxies with fewer than two shapes drop out; the
    weighted mean shear is subtracted.
    """
    galaxy = pd.Series(np.arange(len(gal)), index=gal["OBJECT_ID"].to_numpy())
    galaxy = galaxy.reindex(ep["OBJECT_ID"].to_numpy()).to_numpy()
    keep = np.isfinite(galaxy) & (ep["VAR"].to_numpy() > 0)
    keep[keep] = np.bincount(galaxy[keep].astype(int))[galaxy[keep].astype(int)] >= 2
    ep, galaxy = ep[keep], galaxy[keep].astype(int)

    def quantile_cell(x, n):
        return np.digitize(x, np.quantile(x, np.linspace(0, 1, n + 1)[1:-1]))

    cell = quantile_cell(gal["SNR"].to_numpy(), 8) * 3
    cell = (cell + quantile_cell(gal["SIZE_RATIO"].to_numpy(), 3))[galaxy]
    count = np.maximum(np.bincount(cell, minlength=24), 1)
    R = (np.bincount(cell, ep["R"].to_numpy(), 24) / count)[cell]
    iv = R**2 / ep["VAR"].to_numpy()

    def share(x):
        return x / np.bincount(galaxy, x, len(gal))[galaxy]

    n = np.bincount(galaxy, minlength=len(gal))[galaxy]
    w = gal["w"].to_numpy()[galaxy] * share(iv)
    _, unit = np.unique(
        ep["EXPOSURE"].to_numpy(np.int64) * 100 + ep["CCD"].to_numpy(np.int64),
        return_inverse=True,
    )
    depth = np.bincount(unit, w * share(iv) * n) / np.bincount(unit, w)
    w = gal["w"].to_numpy()[galaxy] * share(depth[unit])
    g1, g2 = (ep[c].to_numpy() / R for c in ("G1", "G2"))
    return dict(
        galaxy=galaxy,
        exposure=ep["EXPOSURE"].to_numpy(),
        w=w,
        g1=g1 - np.average(g1, weights=w),
        g2=g2 - np.average(g2, weights=w),
    )


def _unit_means(key, w, cols):
    """Weighted means of ``cols`` per unit ``key`` and, for the first two
    columns, the variance of each mean from the weighted scatter inside the
    unit."""
    o, a, b = _groups(key)
    rows = []
    for i0, i1 in zip(a, b):
        idx = o[i0:i1]
        ww = w[idx]
        W = ww.sum()
        m = [float(ww @ c[idx] / W) for c in cols]
        v = [float(np.sum(ww**2 * (c[idx] - mc) ** 2) / W**2) * len(idx) / max(len(idx) - 1, 1)
             for c, mc in zip(cols[:2], m[:2])]
        rows.append((int(key[idx[0]]), len(idx), *m, *v))
    return rows


def listed_alpha(ep, r1, r2, w, listed_keys, min_epochs=10, neighbours=3):
    """PSF leakage of single epochs on listed CCD-exposures, one CCD-exposure
    at a time, against controls.

    A galaxy's leave-one-out residual on an epoch (:func:`residuals`) is
    ``α_i p_i − α_o p̄_o + noise``: its PSF ellipticity ``p`` there, times the
    leakage of that CCD-exposure, less the leakage of its other epochs. The
    second term is removed with one global ``b`` (fitted on ``p̄_o`` within
    CCD-exposures, where it varies galaxy to galaxy). The PSF barely varies
    across one CCD, so a CCD-exposure's α is read from its mean offset
    ``s̄ = ⟨r + b p̄_o⟩`` against its mean PSF ``p̄``: ``α = s̄·p̄/|p̄|²``,
    and ``s̄ × p̄/|p̄|²`` is the part no leakage explains. Errors come from
    the scatter of the residuals inside each CCD-exposure; the χ² of the
    non-listed CCD-exposures' α about their mean checks them, and its excess
    scales every group's error (``se_alpha_scaled``).

    Groups: ``listed`` (``listed_keys``, ``100 × exposure + ccd``), the
    other CCDs of the same exposures, the same CCDs in the ``neighbours``
    nearest exposures on either side, and every other CCD-exposure."""
    exp = ep["EXPOSURE"].to_numpy(np.int64)
    ccd = ep["CCD"].to_numpy(np.int64)
    key = exp * 100 + ccd
    p1, p2 = ep["P1"].to_numpy(), ep["P2"].to_numpy()
    po1, po2 = ep["PO1"].to_numpy(), ep["PO2"].to_numpy()
    ok = np.isfinite(p1) & np.isfinite(p2) & np.isfinite(po1) & np.isfinite(po2)
    key, exp, ccd = key[ok], exp[ok], ccd[ok]
    r1, r2, w, p1, p2, po1, po2 = (x[ok] for x in (r1, r2, w, p1, p2, po1, po2))

    _, ui = np.unique(key, return_inverse=True)
    W = np.bincount(ui, w)

    def demean(x):
        return x - (np.bincount(ui, w * x) / W)[ui]

    d1, d2, q1, q2 = demean(r1), demean(r2), demean(po1), demean(po2)
    b = -float(np.sum(w * (d1 * q1 + d2 * q2)) / np.sum(w * (q1**2 + q2**2)))
    se_b = float(np.sqrt(np.sum(w**2 * (d1**2 + d2**2) * (q1**2 + q2**2)) / 2)
                 / np.sum(w * (q1**2 + q2**2)))
    s1, s2 = r1 + b * po1, r2 + b * po2

    t = pd.DataFrame(
        _unit_means(key, w, [s1, s2, p1, p2]),
        columns=["key", "n", "s1", "s2", "p1", "p2", "v1", "v2"],
    )
    t = t[t["n"] >= min_epochs].reset_index(drop=True)
    pp = t["p1"] ** 2 + t["p2"] ** 2
    t["alpha"] = (t["s1"] * t["p1"] + t["s2"] * t["p2"]) / pp
    t["se_alpha"] = np.sqrt(t["p1"] ** 2 * t["v1"] + t["p2"] ** 2 * t["v2"]) / pp
    t["perp"] = (t["s2"] * t["p1"] - t["s1"] * t["p2"]) / pp
    t["se_perp"] = np.sqrt(t["p2"] ** 2 * t["v1"] + t["p1"] ** 2 * t["v2"]) / pp
    t["chi2_offset"] = t["s1"] ** 2 / t["v1"] + t["s2"] ** 2 / t["v2"]
    t["exp"], t["ccd"] = t["key"] // 100, t["key"] % 100

    lk = np.asarray(sorted(set(int(k) for k in listed_keys)), np.int64)
    is_listed = np.isin(t["key"], lk) | np.isin(t["exp"] * 100 - 1, lk)
    lexp = np.unique(t.loc[is_listed, "exp"])
    same_exp = np.isin(t["exp"], lexp) & ~is_listed
    exps = np.unique(t["exp"])
    near = set()
    for k in t.loc[is_listed, "key"]:
        e, c = int(k) // 100, int(k) % 100
        i = np.searchsorted(exps, e)
        for e2 in exps[max(i - neighbours, 0) : i + neighbours + 1]:
            if e2 != e:
                near.add(int(e2) * 100 + c)
    neighbour = np.isin(t["key"], list(near)) & ~is_listed & ~same_exp
    other = ~(is_listed | same_exp | neighbour)

    def stack(m, scale=1.0):
        u = t[m]
        if len(u) == 0:
            return dict(n_ccd_exposures=0)
        iv = 1 / u["se_alpha"] ** 2
        a = float(np.sum(iv * u["alpha"]) / iv.sum())
        ivp = 1 / u["se_perp"] ** 2
        return dict(
            se_alpha_scaled=float(scale / math.sqrt(iv.sum())),
            n_ccd_exposures=int(len(u)),
            n_exposures=int(u["exp"].nunique()),
            n_epochs=int(u["n"].sum()),
            alpha=a,
            se_alpha=float(1 / math.sqrt(iv.sum())),
            chi2_alpha=float(np.sum(iv * (u["alpha"] - a) ** 2)),
            perp=float(np.sum(ivp * u["perp"]) / ivp.sum()),
            se_perp=float(1 / math.sqrt(ivp.sum())),
            chi2_offset=float(u["chi2_offset"].sum()),
            dof_offset=int(2 * len(u)),
            median_abs_p=float(np.median(np.sqrt(u["p1"] ** 2 + u["p2"] ** 2))),
        )

    cols = ["exp", "ccd", "n", "p1", "p2", "s1", "s2", "alpha", "se_alpha",
            "perp", "se_perp", "chi2_offset"]
    ref = stack(other)
    # The other CCD-exposures scatter beyond their errors (their per-CCD
    # offsets are the intra-CCD constant mode); that excess scales every
    # group's error in se_alpha_scaled.
    scale = math.sqrt(max(ref["chi2_alpha"] / max(ref["n_ccd_exposures"] - 1, 1), 1.0))
    on_patch = lk[np.isin(lk // 100, exps)]
    return dict(
        b_other_epochs=b,
        se_b=se_b,
        error_scale=scale,
        listed=stack(is_listed, scale),
        same_exposures=stack(same_exp, scale),
        neighbour_exposures=stack(neighbour, scale),
        other=stack(other, scale),
        listed_units=t.loc[is_listed, cols].to_dict("records"),
        listed_without_epochs=sorted(int(k) for k in on_patch if k not in set(t["key"])),
    )


# Exposure seeing splits (FWHM, arcsec): sharp seeing is the main suspect
# for an intra-CCD floor fp_global leaves (unions/v2-1-0-run/bmode-targets).
SEEING_SPLITS = (("seeing_lt_0.55", 0.0, 0.55), ("seeing_ge_0.65", 0.65, np.inf))


def exposure_seeing(stars):
    """Each exposure's seeing, FWHM in arcsec from the median PSF size T of
    its stars: ``{exposure: fwhm}``."""
    e = stars["EXPOSURE"].to_numpy(np.int64)
    t = pd.Series(stars["HSM_T_PSF"].to_numpy(float)).groupby(e).median()
    return {int(k): 2.355 * math.sqrt(v / 2) for k, v in t.items()}


def star_modes(stars, seeing=None):
    """The same intra-CCD mode power on PSF-star residuals δe = e_star − e_PSF
    (:func:`measure.select_stars`, unit weights), for all stars and, given
    ``seeing``, in sharp and poor seeing: the share of the galaxies' terms a
    PSF model error would carry, before the T_PSF/T_gal factor. The size cut
    matters: a stack's star catalogue holds a few hundred stars with
    |δe| > 0.2 that dominate the exposure jackknife otherwise."""
    from .measure import select_stars

    st = select_stars(stars)
    d1 = (st["HSM_G1_STAR"] - st["HSM_G1_PSF"]).to_numpy(float)
    d2 = (st["HSM_G2_STAR"] - st["HSM_G2_PSF"]).to_numpy(float)
    cols = [st[c].to_numpy() for c in ("EXPOSURE", "CCD_NB", "X", "Y")]
    out = dict(
        n_stars=int(len(st)),
        per_ccd_median=float(st.groupby(["EXPOSURE", "CCD_NB"]).size().median()),
        modes={},
    )
    splits = [("all", np.ones(len(st), bool))]
    if seeing:
        fwhm = np.array([seeing.get(int(e), np.nan) for e in cols[0]])
        splits += [(n, (fwhm >= lo) & (fwhm < hi)) for n, lo, hi in SEEING_SPLITS]
    for sname, m in splits:
        if m.sum() < 1000:
            continue
        out["modes"][sname] = {
            name: amplitude(
                *(c[m] for c in cols), np.ones(m.sum()), d1[m], d2[m], kind, sl,
                min_rows=4 if kind == "const" or sl == [0, 1] else 6,
            )
            for name, (kind, sl) in MODES.items()
        }
    return out


def intra_ccd(ep, seeing=None):
    """Intra-CCD mode power of the leave-one-out residuals, for all galaxies
    with ≥ 2 epochs, for those with median epoch S/N ≥ 22, for the epochs on
    v2.0.1's broken-PSF CCDs (``listed_ccds``) and, given ``seeing``
    (:func:`exposure_seeing`), for epochs in sharp and in poor seeing
    (:data:`SEEING_SPLITS`), per mode family (:data:`MODES`). Residuals are
    calibrated shears, so catalogues with different responses compare
    directly; ``mean_R_epoch`` is the epochs' weighted mean response."""
    ep, r1, r2, w, gi, _ = residuals(ep)
    s2n_gal = pd.Series(ep["S2N"].to_numpy()).groupby(gi).transform("median").to_numpy()
    out = dict(
        n_epochs=int(len(ep)),
        n_galaxies=int(gi.max() + 1),
        n_exposures=int(ep["EXPOSURE"].nunique()),
        mean_R_epoch=float(np.average(ep["R"].to_numpy(), weights=w)),
        r_loo={},
    )
    cols = [ep[c].to_numpy() for c in ("EXPOSURE", "CCD", "X", "Y")]
    listed = ccds.listed(ccds.read(ccds.RUN1), cols[0], cols[1])
    splits = [
        ("all", np.ones(len(ep), bool)),
        ("bright_s2n_ge22", s2n_gal >= 22),
        ("listed_ccds", listed),
    ]
    if seeing:
        fwhm = np.array([seeing.get(int(e), np.nan) for e in cols[0]])
        out["seeing_coverage"] = float(np.isfinite(fwhm).mean())
        splits += [(n, (fwhm >= lo) & (fwhm < hi)) for n, lo, hi in SEEING_SPLITS]
    if "PO1" in ep:
        out["listed_alpha"] = listed_alpha(ep, r1, r2, w, ccds.read(ccds.RUN1))
    for sname, m in splits:
        if m.sum() < 1000:
            continue
        out["r_loo"][sname] = {
            name: amplitude(
                *(c[m] for c in cols), w[m], r1[m], r2[m], kind, sl
            )
            for name, (kind, sl) in MODES.items()
        }
    return out
