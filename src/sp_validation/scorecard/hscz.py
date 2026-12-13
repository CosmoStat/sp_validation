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

from . import measure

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
    beta = np.linalg.solve(A, b)
    loo = np.linalg.solve(A - xtx, (b - xty)[..., None])[..., 0][:, 2:]
    sig = np.sqrt((ntile - 1) / ntile * np.sum((loo - loo.mean(0)) ** 2, axis=0))
    return beta[2], sig[0], beta[3], sig[1]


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
    snr_r = r["SNR"].to_numpy(float)
    w = np.clip(
        1 / (0.04 + (2 / np.maximum(z["snr"], 3)) ** 2 + (2 / np.maximum(snr_r, 10)) ** 2),
        0.1,
        25,
    )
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
        out["samples"][name] = dict(
            n=int(m.sum()), alpha_r=ar, sigma_alpha_r=sr, alpha_z=az, sigma_alpha_z=sz
        )
    return out


def score(cats, directory, tiles):
    """The r-versus-z leakage of each catalogue in ``cats`` (name to
    galaxies), or ``None`` when the pilot measured none of the tiles."""
    ref = load_reference(directory, tiles)
    if ref is None:
        return None
    return {k: leakage(gal, ref) for k, gal in cats.items()}
