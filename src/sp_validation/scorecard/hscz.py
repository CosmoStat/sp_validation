"""PSF leakage from the same galaxies seen in two bands: CFIS r against HSC z.

The HSC-z pilot (``analyses/hsc-z-pilot``) measured metacal shapes of the
v2 galaxies on HSC z-band images, tile by tile, as
``<tile>.npz`` files holding ``gal_key`` (tile × 10⁷ + ``NUMBER``) and
``z_fit`` (columns 8–17: flag, g₁, g₂, R₁₁, R₂₂, S/N, T, T_PSF, PSF g₁, g₂).
For a galaxy in both, ``Δg = g_r − g_z`` carries the difference of the two
bands' PSF leakage while the shear and much of the intrinsic shape cancel.
Regressing ``Δg = c + α_r e_PSF,r − α_z e_PSF,z`` (components pooled, one
intercept each) separates leakage in the r catalogue from leakage in z, with
a delete-one-tile jackknife. The z side is the same for every r catalogue, so
α_z is a control: it should agree between the release and a stack.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sp_validation import ccds

from . import catalogues, measure, single_epoch

# MegaCam CCD science area (pixels).
CCD_NX, CCD_NY = 2048, 4612
# z_fit columns of the pilot's per-tile arrays.
FLAG, G1, G2, R11, R22, SNR, PSF_G1, PSF_G2 = 8, 9, 10, 11, 12, 13, 16, 17


def load_reference(directory, tiles):
    """HSC-z shapes of the patch's tiles that the pilot measured, keyed by
    ``OBJECT_ID``; ``None`` when it measured none of them."""
    keys, rows = [], []
    for t in tiles:
        p = Path(directory) / f"{t}.npz"
        if not p.exists():
            continue
        d = np.load(p)
        if len(d["gal_key"]) == 0:
            continue
        keys.append(d["gal_key"].astype(np.int64))
        rows.append(d["z_fit"][:, FLAG : PSF_G2 + 1].astype(np.float64))
    if not keys:
        return None
    gk, z = np.concatenate(keys), np.concatenate(rows)
    z = {
        k: z[:, c - FLAG]
        for k, c in dict(
            flag=FLAG, g1=G1, g2=G2, R11=R11, R22=R22, snr=SNR, p1=PSF_G1, p2=PSF_G2
        ).items()
    }
    ok = (
        (z["flag"] == 0)
        & np.isfinite(z["g1"] + z["g2"] + z["R11"] + z["R22"] + z["p1"] + z["p2"])
        & (np.hypot(z["g1"], z["g2"]) < 1.5)
        & (z["snr"] > 5)
    )
    # gal_key = tile × 10⁷ + NUMBER; OBJECT_ID = tile × 10⁶ + NUMBER.
    oid = gk // 10_000_000 * 1_000_000 + gk % 10_000_000
    return dict(OBJECT_ID=oid[ok], **{k: v[ok] for k, v in z.items() if k != "flag"})


def _fit(dg, pr, pz, w, tile):
    """Weighted least squares of Δg on (1 per component, e_PSF,r, −e_PSF,z),
    pooled over components, with a delete-one-tile jackknife of α_r, α_z."""
    _, g = np.unique(tile, return_inverse=True)
    ntile = g.max() + 1
    xtx = np.zeros((ntile, 4, 4))
    xty = np.zeros((ntile, 4))
    for c in range(2):
        X = np.zeros((len(w), 4))
        X[:, c] = 1
        X[:, 2] = pr[c]
        X[:, 3] = -pz[c]
        for i in range(4):
            xty[:, i] += np.bincount(g, w * X[:, i] * dg[c], ntile)
            for j in range(i, 4):
                xtx[:, i, j] += np.bincount(g, w * X[:, i] * X[:, j], ntile)
    iu = np.triu_indices(4, 1)
    xtx[:, iu[1], iu[0]] = xtx[:, iu[0], iu[1]]
    A, b = xtx.sum(0), xty.sum(0)
    try:
        beta = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None, None, None, None
    if ntile < 2:
        return float(beta[2]), None, float(beta[3]), None
    try:
        loo = np.linalg.solve(A - xtx, (b - xty)[..., None])[..., 0][:, 2:]
    except np.linalg.LinAlgError:
        return float(beta[2]), None, float(beta[3]), None
    sig = np.sqrt((ntile - 1) / ntile * np.sum((loo - loo.mean(0)) ** 2, axis=0))
    return float(beta[2]), float(sig[0]), float(beta[3]), float(sig[1])


def leakage(gal, ref):
    """α_r and α_z per sample (``all`` on ``e``, ``binK`` on ``g`` of the
    catalogue's own bin K) from the galaxies of ``gal`` in ``ref``."""
    gal = gal[gal["OBJECT_ID"] >= 0]
    order = np.argsort(ref["OBJECT_ID"])
    rid = ref["OBJECT_ID"][order]
    oid = gal["OBJECT_ID"].to_numpy()
    pos = np.minimum(np.searchsorted(rid, oid), len(rid) - 1)
    hit = rid[pos] == oid
    r = gal[hit]
    z = {k: v[order][pos[hit]] for k, v in ref.items()}
    w = _weights(z["snr"], r["SNR"].to_numpy(float))
    Rz = float(np.average(0.5 * (z["R11"] + z["R22"]), weights=w))
    gz = np.array([z["g1"], z["g2"]]) / Rz
    pz = np.array([z["p1"], z["p2"]])
    pr = np.array([r["e1_PSF"].to_numpy(float), r["e2_PSF"].to_numpy(float)])
    tile, tb = r["TILE_KEY"].to_numpy(), r["TOM_BIN_ID"].to_numpy()
    out = dict(n_reference=int(len(rid)), n_matched=int(hit.sum()), R_z=Rz, samples={})
    for name in measure.SAMPLES:
        c = ("e1", "e2") if name == "all" else ("g1", "g2")
        m = np.ones(len(r), bool) if name == "all" else tb == int(name[3:])
        dg = np.array([r[c[0]].to_numpy(float), r[c[1]].to_numpy(float)]) - gz
        m &= np.hypot(*dg) < 2
        if m.sum() < 500:
            continue
        ar, sr, az, sz = _fit(dg[:, m], pr[:, m], pz[:, m], w[m], tile[m])
        if ar is None:
            continue
        out["samples"][name] = dict(
            n=int(m.sum()), alpha_r=ar, sigma_alpha_r=sr, alpha_z=az, sigma_alpha_z=sz
        )
    return out


def _weights(snr_z, snr_r):
    return np.clip(
        1 / (0.04 + (2 / np.maximum(snr_z, 3)) ** 2 + (2 / np.maximum(snr_r, 10)) ** 2),
        0.1,
        25,
    )


def rz_bmodes(old, new, ref, nrot=20, lmax=4096):
    """Pseudo-Cℓ BB of ``g_r − g_z`` for the galaxies in both r catalogues
    and in ``ref``: HSC knows nothing of MegaCam's CCDs, so the BB of the
    difference is MegaCam's (and HSC's) PSF-model field without shape noise
    or shear. ``old``/``new`` hold each r catalogue's own, ``delta`` the
    change, ``diff_field`` the BB of g_r,new − g_r,old
    (:func:`measure.paired_pseudo_cl`)."""
    ids, o, d_old, d_new, w = _matched(old, new, ref)
    if len(ids) < 1000:
        return None
    out = measure.paired_pseudo_cl(
        o["RA"].to_numpy(float), o["Dec"].to_numpy(float), w, d_old, d_new, lmax, nrot
    )
    out["n"] = int(len(ids))
    return out


def chip_wcs(tiles, stars):
    """A linear (RA, Dec) → CCD (x, y) map per MegaCam (exposure, CCD) from the
    stars of the HATS catalogue ``stars`` (v2.0.0's, which keeps every CCD):
    ``{exposure × 100 + CCD: (ra0, dec0, cos δ0, cx, cy)}``, chips whose
    median residual is under 5 px."""
    ra, dec = catalogues.patch_points(tiles)
    st = catalogues.hats_rows(
        stars, ra, dec, ["RA", "DEC", "X", "Y", "EXPOSURE", "CCD_NB"]
    ).to_pandas()
    key = st["EXPOSURE"].to_numpy(np.int64) * 100 + st["CCD_NB"].to_numpy(np.int64)
    out = {}
    for k, g in st.groupby(key):
        if len(g) < 5:
            continue
        ra0, dec0 = g["RA"].mean(), g["DEC"].mean()
        cosd = np.cos(np.radians(dec0))
        A = np.c_[np.ones(len(g)), (g["RA"] - ra0) * cosd, g["DEC"] - dec0]
        cx = np.linalg.lstsq(A, g["X"].to_numpy(float), rcond=None)[0]
        cy = np.linalg.lstsq(A, g["Y"].to_numpy(float), rcond=None)[0]
        if np.median(np.hypot(A @ cx - g["X"], A @ cy - g["Y"])) < 5:
            out[int(k)] = (ra0, dec0, cosd, cx, cy)
    return out


def epoch_rows(ids, ra, dec, tiles, epochs, wcs):
    """Each galaxy's used epochs placed on their MegaCam chips: arrays
    (galaxy index, exposure, CCD, x, y). Epochs come from the HATS
    catalogue ``epochs`` (v2.0.0's comprehensive, by ``OBJECT_ID``)."""
    pr, pd_ = catalogues.patch_points(tiles)
    t = catalogues.hats_rows(
        epochs, pr, pd_, ["TILE_ID", "NUMBER", *ccds.EPOCH_COLUMNS]
    ).to_pandas()
    oid = np.asarray(catalogues.object_id(t["TILE_ID"], t["NUMBER"]).fill_null(-1))
    t = t[~pd.Index(oid).duplicated()].set_index(oid[~pd.Index(oid).duplicated()])
    t = t.reindex(ids)
    rows = []
    for k in ccds.EPOCHS:
        e = t[f"EXP_ID_{k}"].to_numpy()
        c = t[f"CCD_{k}"].to_numpy()
        ok = np.isfinite(e) & np.isfinite(c) & (t[f"HSM_FLAG_PSF_{k}"].to_numpy() == 0)
        ok[ok] &= e[ok] > 0
        gi = np.flatnonzero(ok)
        key = e[ok].astype(np.int64) * 100 + c[ok].astype(np.int64)
        for kk in np.unique(key):
            if int(kk) not in wcs:
                continue
            ra0, dec0, cosd, cx, cy = wcs[int(kk)]
            g = gi[key == kk]
            dr, dd = (ra[g] - ra0) * cosd, dec[g] - dec0
            x = cx[0] + cx[1] * dr + cx[2] * dd
            y = cy[0] + cy[1] * dr + cy[2] * dd
            inb = (x >= 0) & (x <= CCD_NX) & (y >= 0) & (y <= CCD_NY)
            n = int(inb.sum())
            rows.append((g[inb], np.full(n, kk // 100), np.full(n, kk % 100), x[inb], y[inb]))
    return tuple(np.concatenate(c) for c in zip(*rows))


def _matched(old, new, ref):
    """Galaxies in both r catalogues and in ``ref``: (old rows, new rows,
    z values, weights, g_z) on common ``OBJECT_ID``s."""
    o = old[old["OBJECT_ID"] >= 0].set_index("OBJECT_ID")
    n = new[new["OBJECT_ID"] >= 0].set_index("OBJECT_ID")
    ids = np.intersect1d(np.intersect1d(o.index, n.index), ref["OBJECT_ID"])
    order = np.argsort(ref["OBJECT_ID"])
    zi = order[np.searchsorted(ref["OBJECT_ID"], ids, sorter=order)]
    z = {k: v[zi] for k, v in ref.items()}
    o, n = o.loc[ids], n.loc[ids]
    w = _weights(z["snr"], np.minimum(o["SNR"].to_numpy(float), n["SNR"].to_numpy(float)))
    Rz = float(np.average(0.5 * (z["R11"] + z["R22"]), weights=w))
    gz = np.array([z["g1"], z["g2"]]) / Rz
    d = []
    for c in (o, n):
        x = np.array([c["e1"].to_numpy(float), c["e2"].to_numpy(float)]) - gz
        d.append(x - np.average(x, axis=1, weights=w)[:, None])
    keep = (np.hypot(*d[0]) < 2) & (np.hypot(*d[1]) < 2)
    return ids[keep], o[keep], d[0][:, keep], d[1][:, keep], w[keep]


def rz_intra_ccd(old, new, ref, tiles, epochs, stars):
    """Intra-CCD polynomial power of ``g_r − g_z`` in MegaCam chip coordinates
    (each galaxy on each of its used epochs' chips; distinct-galaxy pairs,
    :func:`single_epoch.amplitude`), for each r catalogue, the change old −
    new with its exposure jackknife, and the power of g_r,new − g_r,old."""
    ids, o, d_old, d_new, w = _matched(old, new, ref)
    gi, exp, ccd, x, y = epoch_rows(
        ids, o["RA"].to_numpy(float), o["Dec"].to_numpy(float), tiles, epochs,
        chip_wcs(tiles, stars),
    )
    out = dict(n_galaxies=int(len(ids)), n_rows=int(len(gi)), modes={})
    for name, (kind, sl) in single_epoch.MODES.items():
        args = (exp, ccd, x, y, w[gi])
        r = dict(
            old=single_epoch.amplitude(*args, *d_old[:, gi], kind, sl, ref=tuple(d_new[:, gi])),
            new=single_epoch.amplitude(*args, *d_new[:, gi], kind, sl),
            diff_field=single_epoch.amplitude(*args, *(d_new - d_old)[:, gi], kind, sl),
        )
        out["modes"][name] = r
    return out


def score(cats, directory, tiles, nrot=20, epochs=None, stars=None):
    """The r-versus-z leakage of each catalogue in ``cats`` (name to
    galaxies) and the BB of ``g_r − g_z`` old against new
    (:func:`rz_bmodes`), or ``None`` when the pilot measured none of the
    tiles."""
    ref = load_reference(directory, tiles)
    if ref is None:
        return None
    out = {k: leakage(gal, ref) for k, gal in cats.items()}
    out["rz_bmodes"] = rz_bmodes(cats["old"], cats["new"], ref, nrot)
    if epochs and stars:
        out["rz_intra_ccd"] = rz_intra_ccd(cats["old"], cats["new"], ref, tiles, epochs, stars)
    return out
