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


def _units(exp, ccd, x, y, w, kind, cols):
    """Per-(exposure, CCD) mode projectors of the distinct-pair estimator."""
    sig = SIG_POLY if kind == "poly" else SIG_CONST
    o, a, b = _groups(exp.astype(np.int64) * 100 + ccd.astype(np.int64))
    pre, u_exp, u_F = [], [], []
    for i0, i1 in zip(a, b):
        if i1 - i0 < 10:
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
        F = 2.0 * float(np.trace(CP @ CP))
        if F <= 0:
            continue
        pre.append((idx, Bw, P, np.sum((Bw @ P) * Bw, axis=1)))
        u_exp.append(int(exp[idx[0]]))
        u_F.append(F)
    return pre, np.array(u_exp), np.array(u_F), (sig / SIG_CONST) ** 2


def _T(pre, e1, e2):
    t = np.empty(len(pre))
    for i, (idx, Bw, P, dg) in enumerate(pre):
        u1, u2 = Bw.T @ e1[idx], Bw.T @ e2[idx]
        t[i] = u1 @ P @ u1 - dg @ e1[idx] ** 2 + u2 @ P @ u2 - dg @ e2[idx] ** 2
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


def amplitude(exp, ccd, x, y, w, r1, r2, kind, cols=None, nrot=60, seed=401, ref=None):
    """Distinct-pair intra-CCD mode power ``A`` of residuals ``r`` (units of
    ``SIG_CONST²`` per epoch), its exposure-jackknife and rotation-null
    errors. Given ``ref = (s1, s2)`` on the same rows, also ``A − A_ref``
    with the exposure jackknife of the difference (``delta_A``, ``se_delta``)."""
    pre, u_exp, u_F, scale = _units(exp, ccd, x, y, w, kind, cols)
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
    return ep, r1, r2, 1 / (var + 1 / Wo), gi, float(np.mean(R))


# Exposure seeing splits (FWHM, arcsec): sharp seeing is the main suspect
# for an intra-CCD floor fp_global leaves (unions/v2-1-0-run/bmode-targets).
SEEING_SPLITS = (("seeing_lt_0.55", 0.0, 0.55), ("seeing_ge_0.65", 0.65, np.inf))


def exposure_seeing(stars):
    """Each exposure's seeing, FWHM in arcsec from the median PSF size T of
    its stars: ``{exposure: fwhm}``."""
    e = stars["EXPOSURE"].to_numpy(np.int64)
    t = pd.Series(stars["HSM_T_PSF"].to_numpy(float)).groupby(e).median()
    return {int(k): 2.355 * math.sqrt(v / 2) for k, v in t.items()}


def intra_ccd(ep, seeing=None):
    """Intra-CCD mode power of the leave-one-out residuals, for all galaxies
    with ≥ 2 epochs, for those with median epoch S/N ≥ 22, for the epochs on
    v2.0.1's broken-PSF CCDs (``listed_ccds``) and, given ``seeing``
    (:func:`exposure_seeing`), for epochs in sharp and in poor seeing
    (:data:`SEEING_SPLITS`), per mode family (:data:`MODES`). Residuals are
    put back on the epochs' mean response."""
    ep, r1, r2, w, gi, Rm = residuals(ep)
    s2n_gal = pd.Series(ep["S2N"].to_numpy()).groupby(gi).transform("median").to_numpy()
    out = dict(
        n_epochs=int(len(ep)),
        n_galaxies=int(gi.max() + 1),
        n_exposures=int(ep["EXPOSURE"].nunique()),
        mean_R_epoch=Rm,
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
    for sname, m in splits:
        if m.sum() < 1000:
            continue
        out["r_loo"][sname] = {
            name: amplitude(
                *(c[m] for c in cols), w[m], r1[m] * Rm, r2[m] * Rm, kind, sl
            )
            for name, (kind, sl) in MODES.items()
        }
    return out
