"""DES Year 6's public files as the inputs of the 3x2pt pipeline.

    python convert.py catalogues --public P --staged S --out O
    python convert.py tables     --public P --out O
    python convert.py vector RECIPE --public P --out O

``P`` holds DES's small products (the 3x2pt FITS file, the joint mask, the clustering
debias, ``y6key_products/`` and ``chains_release/``), ``S`` its catalogues: ``raw/`` the
MagLim lenses and randoms, ``sources/bin<i>/`` the columns of the metadetection
catalogue with the weighted response of each bin in ``sources/response.json``.
``O`` is the data root ``des_y6``, which ``config/des_y6.yaml`` reads:

- ``catalogues``: ``sources.npz``, ``lenses.npz``, ``randoms.npz``, ``lens_mask.fits``,
  the four files of a run, and ``survey.json``, the sources' densities and shape noise.
  Shears are divided by their bin's mean response. The lenses carry DES's weights and
  each bin has its own randoms.
- ``tables``: ``nz_source.txt``, ``nz_lens.txt``; ``nz_modes.npz``, DES's redshift modes
  with the joint prior of their amplitudes and the shear biases; ``w_correction.txt``
  and ``cl_correction.txt``, what DES adds to the clustering for the signal its lens
  weights removed, at an angular separation and as a power spectrum.
- ``vector``: ``public.sacc``, DES's data vector and covariance on the recipe's points.
"""

import argparse
import json
from pathlib import Path

import numpy as np

FITS = "3x2pt_2025-07-28-20h_UNBLINDED_wmask_nob2.fits"
MASK = "maglim_joint_lss-shear_mask_nside16384_NEST_v4.1.hsp"
DEBIAS = "maglimpp_wtheta_add_debias_enet_dv5.fits"
#: The chain whose columns give the prior shared by redshift modes and shear biases.
CHAIN = "chains_release/32pt_wolensbin2_lin_lcdm_DV0723_R0723.txt"
N_LENS, N_SOURCE = 6, 4
NSIDE = 4096


def catalogues(public, staged, out):
    import gzip
    import shutil

    import h5py
    import healpy as hp
    import healsparse

    response = json.loads((staged / "sources/response.json").read_text())["bins"]
    parts = []
    for b in range(N_SOURCE):
        c = {
            k: np.load(staged / f"sources/bin{b}/{k}.npy")
            for k in ("ra", "dec", "gauss_g_1", "gauss_g_2", "w")
        }
        r = response[str(b)]["R"]
        e1, e2 = c["gauss_g_1"] / r, c["gauss_g_2"] / r
        parts.append(dict(ra=c["ra"], dec=c["dec"], e1=e1, e2=e2, w=c["w"]))
    sources = _join(parts)

    def tables(name, columns):
        with h5py.File(staged / "raw" / name) as f:
            return _join(
                {k: f[f"tomo_bin_{b}"][c][:].astype("f8") for k, c in columns.items()}
                for b in range(N_LENS)
            )

    lenses = tables("maglim_2024-11-07.hdf5", dict(ra="RA", dec="DEC", w="weight"))
    randoms = tables("randoms_maglim_2024-11-07.hdf5", dict(ra="ra", dec="dec"))
    randoms["w"] = np.ones(len(randoms["ra"]))
    np.savez(out / "sources.npz", blind="none", **sources)
    np.savez(out / "lenses.npz", **lenses)
    np.savez(out / "randoms.npz", **randoms)

    raw = out / MASK
    with gzip.open(public / f"{MASK}.gz") as a, open(raw, "wb") as b:
        shutil.copyfileobj(a, b)
    # each fine pixel holds the fraction of it the survey covers
    fraction = healsparse.HealSparseMap.read(str(raw))
    pixels = fraction.valid_pixels
    raw.unlink()
    per = (16384 // NSIDE) ** 2
    cover = np.bincount(pixels // per, fraction[pixels], minlength=12 * NSIDE**2) / per
    cover = hp.reorder(cover, n2r=True).astype("f4")
    hp.write_map(out / "lens_mask.fits", cover, overwrite=True, dtype=np.float32)

    area = cover.sum(dtype=float) * hp.nside2pixarea(NSIDE, degrees=True) * 3600
    samples = {}
    for b, p in enumerate(parts):
        w2 = np.sum(p["w"] ** 2)
        variance = np.sum(p["w"] ** 2 * (p["e1"] ** 2 + p["e2"] ** 2)) / w2 / 2
        samples[f"bin{b + 1}"] = dict(
            n_eff=p["w"].sum() ** 2 / w2 / area, sigma_e_per_component=variance**0.5
        )
    (out / "survey.json").write_text(json.dumps(dict(samples=samples), indent=1))
    counts = np.bincount(lenses["bin"]).tolist()
    print("sources", samples, "\nlenses", counts, sum(counts), "area", area / 3600)


def _join(parts):
    parts = list(parts)
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    n = [len(p["ra"]) for p in parts]
    return dict(out, bin=np.repeat(np.arange(len(n), dtype=np.int8), n))


def tables(public, out):
    from astropy.io import fits

    with fits.open(public / FITS) as f:
        # the tables' Z_LOW and Z_HIGH straddle the nodes z = 0, 0.01, ... 2.99
        z = np.arange(300) * 0.01
        for name, n in (("nz_lens", N_LENS), ("nz_source", N_SOURCE)):
            t = f[name].data
            columns = [np.asarray(t[f"BIN{i + 1}"], float) for i in range(n)]
            np.savetxt(out / f"{name}.txt", np.column_stack([z, *columns]))
        edges = np.unique([f["wtheta"].data[k] for k in ("ANGLEMIN", "ANGLEMAX")])
    edges = edges[np.r_[True, np.diff(edges) > 1e-6 * edges[1:]]]
    theta = np.sqrt(edges[1:] * edges[:-1])
    with fits.open(public / DEBIAS) as f:
        w = f[1].data["wtheta_add_debias"].reshape(N_LENS, -1)
    np.savetxt(out / "w_correction.txt", np.column_stack([theta, *w]))
    ell = np.arange(3001)
    np.savetxt(
        out / "cl_correction.txt",
        np.column_stack([ell, *(spectrum(theta, x, ell) for x in w)]),
    )
    modes(public, out, z)


def spectrum(theta, w, ell):
    """``C_ell = 2 pi int w(theta) P_ell(cos theta) sin(theta) dtheta`` of a correlation
    function at ``theta`` (arcmin): constant below the first separation, and brought
    linearly to zero at twice the last."""
    x = np.r_[0, theta, 2 * theta[-1]]
    t = np.linspace(0, x[-1], 400001)
    f = np.interp(t, x, np.r_[w[0], w, 0])
    t = np.radians(t / 60)
    weight = f * np.sin(t) * (t[1] - t[0]) * 2 * np.pi
    c = np.cos(t)
    out, last, now = np.zeros(len(ell)), np.ones_like(c), c.copy()
    out[0], out[1] = weight.sum(), weight @ c
    for n in range(2, len(ell)):
        last, now = now, ((2 * n - 1) * c * now - (n - 1) * last) / n
        out[n] = weight @ now
    return out


def modes(public, out, z):
    """DES's redshift modes: seven that move the source bins together and three per
    lens bin, whose Gaussian amplitudes map to the modes' own through a table. The
    source amplitudes share a Gaussian prior with the shear biases ``m``, recovered
    from the released chain, which lists each parameter with its unit-Gaussian latent."""
    products = public / "y6key_products"
    source = np.load(products / "U_source_v3d1.npz")["U"]
    lens = np.load(products / "U_lens_sompzwz.npz")
    grid = np.arange(-5, 5.05, 0.1)
    names, directions, percentiles = [], [], []

    def add(name, table):
        names.append(name)
        percentiles.append(table)
        directions.append(np.zeros((N_LENS + N_SOURCE, len(z))))
        return directions[-1]

    for k, u in enumerate(source):
        add(f"u_{k}", grid)[N_LENS:, 1:] = u
    for i in range(N_LENS):
        for k in range(3):
            add(f"u_{i}_{k}", lens["pctile"][k, i])[i, 1:] = lens["U"][k, i]

    n = len(names)
    shared = [f"m{i + 1}" for i in range(N_SOURCE)] + [
        f"u_{k}" for k in range(len(source))
    ]
    with open(public / CHAIN) as f:
        columns = [c.lower().split("--")[-1] for c in f.readline().strip("#\n").split()]
    chain = np.loadtxt(public / CHAIN, usecols=range(len(columns)))
    chain = chain[np.isfinite(chain).all(1)]
    x = chain[:, [columns.index(c) for c in shared]]
    u = chain[:, [columns.index(f"{c}_uncorr") for c in shared]]
    fit = np.linalg.lstsq(np.column_stack([np.ones(len(u)), u]), x, rcond=None)[0]
    print("prior: largest residual", np.abs(fit[0] + u @ fit[1:] - x).max())
    order = list(range(n, n + N_SOURCE)) + list(range(len(source)))
    mean, cov = np.zeros(n + N_SOURCE), np.eye(n + N_SOURCE)
    mean[order] = fit[0]
    cov[np.ix_(order, order)] = fit[1:].T @ fit[1:]
    np.savez(
        out / "nz_modes.npz",
        param_names=names + [f"m_{i}" for i in range(N_SOURCE)],
        bins=[f"g{i}" for i in range(N_LENS)] + [f"l{i}" for i in range(N_SOURCE)],
        z=z,
        directions=directions,
        gauss_grid=grid,
        percentiles=percentiles,
        prior_mean=mean,
        prior_cov=cov,
    )


def public_vector(survey, public):
    """DES's vector on ``survey``'s real-space points: ``values`` and ``theta``
    ``(n_block, n_theta)``, and the covariance."""
    from astropy.io import fits

    tables = dict(xip="xip", xim="xim", gammat="gammat", w="wtheta")
    n = len(survey.theta_nom)
    rows, values, theta = [], [], []
    with fits.open(public / FITS) as f:
        cov = f["COVMAT"]
        start = {
            cov.header[f"NAME_{k}"]: cov.header[f"STRT_{k}"] for k in range(len(tables))
        }
        for _, stat, a, b in survey.real_blocks:
            t = f[tables[stat]].data
            pair = (t["BIN1"] == int(a[1:]) + 1) & (t["BIN2"] == int(b[1:]) + 1)
            k = np.flatnonzero(pair & (t["ANGBIN"] < n))
            k = k[np.argsort(t["ANGBIN"][k])]
            centre = np.sqrt(t["ANGLEMIN"][k] * t["ANGLEMAX"][k])
            np.testing.assert_allclose(centre, survey.theta_nom, rtol=1e-4)
            rows.append(start[tables[stat]] + k)
            values.append(t["VALUE"][k])
            theta.append(t["ANG"][k])
        rows = np.concatenate(rows)
        cov = np.asarray(cov.data, float)[np.ix_(rows, rows)]
    return np.array(values), np.array(theta), cov


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("catalogues", "tables", "vector"))
    p.add_argument("recipe", nargs="?")
    p.add_argument("--public", type=Path, required=True)
    p.add_argument("--staged", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.step == "catalogues":
        catalogues(a.public, a.staged, a.out)
    elif a.step == "tables":
        tables(a.public, a.out)
    else:
        from sp_validation import blinding, sacc_io
        from sp_validation.cloe.survey import Survey

        survey = Survey.load(a.recipe)
        values, theta, cov = public_vector(survey, a.public)
        meta = dict(origin="DES Year 6 public vector and covariance", space="real")
        s = survey.sacc_real(values, theta, cov, meta)
        sacc_io.save(s, a.out / "public.sacc", blind=blinding.NONE)


if __name__ == "__main__":
    main()
