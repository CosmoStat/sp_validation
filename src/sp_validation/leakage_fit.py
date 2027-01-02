"""PSF-leakage fit of the τ statistics by their star-only templates.

    python -m sp_validation.leakage_fit INPUTS.npz --method lsq --out fit.json

Each sample ``<s>`` (a tomographic bin, the full sample) is fitted on its
data vector ``τ = X θ`` (ξ+ of τ_0, τ_2 and τ_5, concatenated) with
parameters θ such as α, β, η and the constants c1, c2. ``INPUTS`` holds, per
sample:

- ``<s>__tau`` (ndata,): the τ data vector;
- ``<s>__design`` (ndata, nparam): one template column per parameter;
- ``<s>__params`` (nparam,): the parameter names;
- ``<s>__v0`` (ndata, ndata) and ``<s>__w`` (k, k, ndata, ndata): the terms of
  the residual covariance ``V(θ) = V0 + Σ θ_b θ_b' W[b, b']``
  (``shear_psf_leakage.rho_tau_cov.CovTauTh.residual_cov_terms``). ``V0`` is
  the τ covariance of galaxies uncorrelated with the PSF, ``W`` the noise of
  the first k templates, which are star-star ρ statistics;
- optionally ``<s>__m_cen`` (3, 3, nbins) and ``<s>__theta`` (nbins,): the
  centred 3×3 star-star ρ matrix (weighted on both legs by ``n_gal / n_star``
  for galaxy-matched cosmic-shear ``ξ_sys+``) and angular bin centres.

Methods:

- ``lsq``: least squares with the residual covariance ``V(θ)``, which carries
  the noise of the ρ templates as well as that of τ;
- ``gls``: least squares with the templates held fixed, ``V = V0``.

The output JSON gives, per sample, each parameter and its error
(``<name>`` and ``sigma_<name>``), the parameter covariance, the χ² at the
minimum, the degrees of freedom, the probability to exceed, and (when
``m_cen`` is provided) ``xi_sys_plus``, ``sigma_xi_sys_plus`` and
``xi_sys_noise_bias``.
"""

import argparse
import json

import numpy as np
import treecorr
from scipy import stats
from shear_psf_leakage.rho_tau_cov import CovTauTh, fit_leakage, star_sky_weights

METHODS = ("lsq", "gls")
PARAM_NAMES = ("alpha", "beta", "eta", "c1", "c2")
_FIELDS = ("0", "2", "5")


def xi_sys_plus(theta, cov, m_cen):
    """Propagate ``(alpha, beta, eta)`` and their covariance into ``ξ_sys+(θ)``."""
    t = np.asarray(theta[:3], dtype=float)
    c3 = np.asarray(cov[:3, :3], dtype=float)
    m = np.asarray(m_cen, dtype=float)
    xi_sys = np.einsum("i,ijb,j->b", t, m, t)
    jac = 2.0 * np.einsum("ijb,j->bi", m, t)
    sigma = np.sqrt(np.maximum(np.einsum("bi,ij,bj->b", jac, c3, jac), 0.0))
    noise_bias = np.einsum("ijb,ji->b", m, c3)
    return xi_sys, sigma, noise_bias


def fit(tau, design, v0, w, method="lsq"):
    """Fit one sample; ``w`` is ignored by ``gls``."""
    f = fit_leakage(design, tau, v0, w if method == "lsq" else None)
    f["pte"] = float(stats.chi2.sf(f["chi2"], f["dof"]))
    return f


def fit_inputs(inputs, method="lsq"):
    """Fit every sample of ``inputs`` (a mapping in the INPUTS layout)."""
    out = {}
    for key in sorted(k for k in inputs if k.endswith("__tau")):
        s = key[: -len("__tau")]
        names = [str(n) for n in inputs[f"{s}__params"]]
        f = fit(
            inputs[key],
            inputs[f"{s}__design"],
            inputs[f"{s}__v0"],
            inputs[f"{s}__w"],
            method,
        )
        rec = {}
        for name, value, sigma in zip(names, f["theta"], f["sigma"], strict=True):
            rec[name] = float(value)
            rec[f"sigma_{name}"] = float(sigma)
        rec.update(
            chi2=f["chi2"],
            dof=int(f["dof"]),
            pte=f["pte"],
            params=names,
            cov=f["cov"].tolist(),
        )
        if f"{s}__m_cen" in inputs:
            xs, xs_sig, xs_bias = xi_sys_plus(
                f["theta"], f["cov"], inputs[f"{s}__m_cen"]
            )
            rec["xi_sys_plus"] = xs.tolist()
            rec["sigma_xi_sys_plus"] = xs_sig.tolist()
            rec["xi_sys_noise_bias"] = xs_bias.tolist()
        if f"{s}__theta" in inputs:
            rec["theta"] = np.asarray(inputs[f"{s}__theta"], dtype=float).tolist()
        out[s] = rec
    return out


def measure_sample_inputs(
    cat_gal,
    cat_psf,
    treecorr_config,
    params=None,
    *,
    xi_plus,
    xi_minus,
    match_rho_sky=True,
    nside=128,
):
    """Measure one sample's star-only leakage-fit inputs and centred ``M_cen``.

    Galaxy shapes are weighted-mean-subtracted (and divided by the weighted mean
    response when ``R11``/``R22`` are column names in ``params``); star fields
    ``p``, ``δe`` and ``q`` enter raw, with explicit ``(c1, c2)`` constant
    galaxy-shear columns in ``design``. When ``match_rho_sky`` is True, one star
    of each template pair is weighted by ``n_gal / n_star`` at ``nside`` so all
    three templates share τ's ``n_gal * n_star`` sky pair density, and both
    stars of ``m_cen`` are weighted so ``ξ_sys+`` matches cosmic shear's
    ``n_gal^2`` sky pair density.
    """
    col = CovTauTh.PARAMS if params is None else params
    _unit_map = {
        "deg": "deg",
        "degree": "deg",
        "degrees": "deg",
        "rad": "rad",
        "radian": "rad",
        "radians": "rad",
    }
    raw_ra_units = treecorr_config.get("ra_units", col.get("ra_units", "deg"))
    raw_dec_units = treecorr_config.get("dec_units", col.get("dec_units", "deg"))
    ra_units = _unit_map.get(str(raw_ra_units).strip().lower(), raw_ra_units)
    dec_units = _unit_map.get(str(raw_dec_units).strip().lower(), raw_dec_units)
    if ra_units != dec_units:
        raise ValueError(
            f"ra_units ({raw_ra_units!r}) and dec_units ({raw_dec_units!r}) must match."
        )
    tc_cfg = {
        k: v for k, v in treecorr_config.items() if k not in ("ra_units", "dec_units")
    }

    ra_g = np.asarray(cat_gal[col["ra_col"]], dtype=float)
    dec_g = np.asarray(cat_gal[col["dec_col"]], dtype=float)
    w_g = np.asarray(cat_gal[col["w_col"]], dtype=float)

    def _calibrated(e_key, r_key):
        g = np.asarray(cat_gal[col[e_key]], dtype=float)
        g = g - np.average(g, weights=w_g)
        resp = col.get(r_key)
        if isinstance(resp, str):
            resp = np.average(np.asarray(cat_gal[resp], dtype=float), weights=w_g)
        return g if resp is None else g / resp

    e1_g, e2_g = _calibrated("e1_col", "R11"), _calibrated("e2_col", "R22")

    ra_s = np.asarray(cat_psf[col["ra_PSF_col"]], dtype=float)
    dec_s = np.asarray(cat_psf[col["dec_PSF_col"]], dtype=float)
    p = np.array(
        [
            np.asarray(cat_psf[col["e1_PSF_col"]], dtype=float),
            np.asarray(cat_psf[col["e2_PSF_col"]], dtype=float),
        ]
    )
    st = np.array(
        [
            np.asarray(cat_psf[col["e1_star_col"]], dtype=float),
            np.asarray(cat_psf[col["e2_star_col"]], dtype=float),
        ]
    )
    t_psf = np.asarray(cat_psf[col["PSF_size"]], dtype=float)
    t_star = np.asarray(cat_psf[col["star_size"]], dtype=float)
    raw_fields = {"0": p, "2": st - p, "5": st * (1.0 - t_psf / t_star)}

    w_s = (
        star_sky_weights(ra_g, dec_g, w_g, ra_s, dec_s, nside=nside, units=ra_units)
        if match_rho_sky
        else None
    )

    pos_g = {"ra": ra_g, "dec": dec_g, "ra_units": ra_units, "dec_units": dec_units}
    pos_s = {"ra": ra_s, "dec": dec_s, "ra_units": ra_units, "dec_units": dec_units}

    gal_cat = treecorr.Catalog(**pos_g, w=w_g, g1=e1_g, g2=e2_g)
    gal_unit = treecorr.Catalog(
        **pos_g, w=w_g, g1=np.ones_like(w_g), g2=np.zeros_like(w_g)
    )
    raw_cats = {
        f: treecorr.Catalog(**pos_s, g1=v[0], g2=v[1]) for f, v in raw_fields.items()
    }
    first_cats = (
        {
            f: treecorr.Catalog(**pos_s, w=w_s, g1=v[0], g2=v[1])
            for f, v in raw_fields.items()
        }
        if match_rho_sky
        else raw_cats
    )

    def _gg(c1, c2=None):
        gg = treecorr.GGCorrelation(tc_cfg)
        if c2 is None:
            gg.process(c1)
        else:
            gg.process(c1, c2)
        return gg

    tau_blocks, c1_blocks, c2_blocks = [], [], []
    meanr = None
    for f in _FIELDS:
        gg_t = _gg(gal_cat, raw_cats[f])
        if meanr is None:
            meanr = gg_t.meanr.copy()
        tau_blocks.append(gg_t.xip)
        gg_c = _gg(gal_unit, raw_cats[f])
        c1_blocks.append(gg_c.xip)
        c2_blocks.append(-gg_c.xip_im)

    tpl_cols = []
    for b in _FIELDS:
        col_blocks = []
        for c in _FIELDS:
            if not match_rho_sky and b == c:
                col_blocks.append(_gg(raw_cats[b]).xip)
            else:
                col_blocks.append(_gg(first_cats[b], raw_cats[c]).xip)
        tpl_cols.append(np.concatenate(col_blocks))

    tau = np.concatenate(tau_blocks)
    design = np.column_stack(
        tpl_cols + [np.concatenate(c1_blocks), np.concatenate(c2_blocks)]
    )

    # Centred star-star matrix M_cen for cosmic-shear xi_sys+ (two-leg n_gal^2
    # when match_rho_sky is True, unweighted otherwise).
    cen_cats = {}
    for f, v in raw_fields.items():
        if match_rho_sky:
            g1 = v[0] - np.average(v[0], weights=w_s)
            g2 = v[1] - np.average(v[1], weights=w_s)
            cen_cats[f] = treecorr.Catalog(**pos_s, w=w_s, g1=g1, g2=g2)
        else:
            cen_cats[f] = treecorr.Catalog(
                **pos_s, g1=v[0] - v[0].mean(), g2=v[1] - v[1].mean()
            )
    nbins = len(meanr)
    m_cen = np.zeros((3, 3, nbins))
    for i, a in enumerate(_FIELDS):
        for j, b in enumerate(_FIELDS[i:], start=i):
            xip = _gg(cen_cats[a], None if a == b else cen_cats[b]).xip
            m_cen[i, j] = m_cen[j, i] = xip

    cov = CovTauTh(
        cat_gal,
        cat_psf,
        1,
        treecorr_config,
        params=col,
        xi_plus=xi_plus,
        xi_minus=xi_minus,
        center_stars=False,
        nside=nside,
        match_rho_sky=match_rho_sky,
    )
    v0, w = cov.residual_cov_terms()

    return {
        "tau": tau,
        "design": design,
        "params": np.array(PARAM_NAMES),
        "v0": v0,
        "w": w,
        "m_cen": m_cen,
        "theta": meanr,
    }


def pack_sample_inputs(samples):
    """Flatten ``{sample: {field: array}}`` into the ``<s>__<field>`` npz layout."""
    return {
        f"{sample}__{field}": value
        for sample, record in samples.items()
        for field, value in record.items()
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("inputs", help="npz of per-sample tau, design, params, v0, w")
    p.add_argument("--method", choices=METHODS, default="lsq")
    p.add_argument("--out", required=True, help="output JSON")
    a = p.parse_args(argv)
    with np.load(a.inputs) as inputs:
        samples = fit_inputs(inputs, a.method)
    with open(a.out, "w") as f:
        json.dump({"method": a.method, "samples": samples}, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
