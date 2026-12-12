"""PSF-leakage fit inputs and object-wise leakage regression entry points.

Two subcommands:

- ``inputs``: measure per-sample star-only leakage-fit inputs (``tau``,
  ``design``, ``params``, ``v0``, ``w``, ``m_cen``, ``theta``) for every
  tomographic bin and the full sample, using blind-safe fiducial theory
  ``xi_pm`` from ``config/analysis_cosmology.json``, and save them as an
  ``.npz`` consumed by ``python -m sp_validation.leakage_fit``.
- ``objectwise``: weighted object-wise regression of calibrated galaxy shear
  on PSF ellipticity (``a11``, ``a22``, ``aii_mean``) together with
  scale-dependent ``alpha(theta) = tau_0 / rho_0`` summaries (``alpha_mean``,
  ``alpha_1``, ``alpha_0``) read directly from a ``rho_tau`` SACC file.
"""

import argparse
import inspect
import json
from pathlib import Path

import numpy as np
from uncertainties import ufloat

from .. import blinding, fetch, io, leakage_fit, rho_tau, sacc_io
from . import recipe
from .core import CosmologyValidation
from .psf_systematics import PSFSystematicsMixin


def _dict_table(catalogue, columns):
    """Read ``columns`` from ``catalogue`` into a plain ``{col: ndarray}`` dict."""
    return {c: np.asarray(catalogue[c]) for c in columns}


def measure_leakage_inputs(
    ver,
    cat_config,
    out,
    *,
    min_sep,
    max_sep,
    nbins,
    b_target=0.01,
    full_sample="every_calibrated_galaxy",
    nside=128,
    output_dir=None,
    cv_params=None,
):
    """Build the multi-sample ``leakage_fit_inputs.npz`` for ``ver``.

    Measures every tomographic bin (``bin1``..``binN``) plus the full sample
    (``all``, respecting ``full_sample``) with
    :func:`sp_validation.leakage_fit.measure_sample_inputs`.
    """
    accepted = set(inspect.signature(CosmologyValidation).parameters)
    extra = {k: v for k, v in (cv_params or {}).items() if k in accepted}
    cv = CosmologyValidation(
        **{
            **extra,
            "versions": [ver],
            "catalog_config": str(cat_config),
            "output_dir": str(output_dir or Path(out).parent),
            "theta_min": float(min_sep),
            "theta_max": float(max_sep),
            "nbins": int(nbins),
            "npatch": 1,
            "b_target": float(b_target),
            "full_sample": full_sample,
        }
    )
    entry = cv.cc[ver]
    shear_cfg = entry["shear"]
    psf_cfg = entry["psf"]
    match_rho_sky = bool(psf_cfg.get("match_rho_sky", False))

    star_mask = cv._get_star_mask(ver)
    psf_raw = io.open_entry(psf_cfg)
    psf_cols = [
        psf_cfg["ra_col"],
        psf_cfg["dec_col"],
        psf_cfg["e1_PSF_col"],
        psf_cfg["e2_PSF_col"],
        psf_cfg["e1_star_col"],
        psf_cfg["e2_star_col"],
        psf_cfg["PSF_size"],
        psf_cfg["star_size"],
    ]
    cat_psf = {c: np.asarray(psf_raw[c])[star_mask] for c in psf_cols}

    # Open the un-filtered catalogue so tomographic bins and the full sample
    # are both available in one pass.
    gal_raw = io.open_catalogue(
        shear_cfg["path"],
        hdu=shear_cfg.get("hdu"),
        column_map=shear_cfg.get("column_map"),
    )
    ra_col, dec_col = shear_cfg["ra_col"], shear_cfg["dec_col"]
    w_col = shear_cfg["w_col"]
    e1_col, e2_col = shear_cfg["e1_col"], shear_cfg["e2_col"]
    ra_all = np.asarray(gal_raw[ra_col], dtype=float)
    dec_all = np.asarray(gal_raw[dec_col], dtype=float)
    w_all = (
        np.ones(len(ra_all), dtype=float)
        if w_col == "one"
        else np.asarray(gal_raw[w_col], dtype=float)
    )

    params = {
        "ra_col": ra_col,
        "dec_col": dec_col,
        "w_col": w_col,
        "e1_col": e1_col,
        "e2_col": e2_col,
        "ra_PSF_col": psf_cfg["ra_col"],
        "dec_PSF_col": psf_cfg["dec_col"],
        "e1_PSF_col": psf_cfg["e1_PSF_col"],
        "e2_PSF_col": psf_cfg["e2_PSF_col"],
        "e1_star_col": psf_cfg["e1_star_col"],
        "e2_star_col": psf_cfg["e2_star_col"],
        "PSF_size": psf_cfg["PSF_size"],
        "star_size": psf_cfg["star_size"],
        "ra_units": "deg",
        "dec_units": "deg",
    }

    samples = {}
    has_tomo = "tomo_bin_col" in shear_cfg
    if has_tomo:
        tomo_ids, _ = cv._get_tomo_bins(ver)
        nz_tomo = cv.sacc_nz(ver, tomography=True)
        g_tomo = cv._calibrated_g(ver, gal_raw, tomography=True)
        tb = np.asarray(gal_raw[shear_cfg["tomo_bin_col"]])
        for idx, b in enumerate(sorted(tomo_ids)):
            sel = tb == b
            xi_p, xi_m = rho_tau.fiducial_xi_pm(*nz_tomo[idx], cosmo=cv.cosmo)
            cat_gal = {
                ra_col: ra_all[sel],
                dec_col: dec_all[sel],
                w_col: w_all[sel],
                e1_col: g_tomo[0, sel],
                e2_col: g_tomo[1, sel],
            }
            samples[f"bin{int(b)}"] = leakage_fit.measure_sample_inputs(
                cat_gal,
                cat_psf,
                cv.treecorr_config,
                params=params,
                xi_plus=xi_p,
                xi_minus=xi_m,
                match_rho_sky=match_rho_sky,
                nside=nside,
            )

    # Full sample (respecting full_sample: every_calibrated_galaxy or union_of_bins)
    gal_full = io.open_entry(shear_cfg)
    g_full = cv._calibrated_g(ver, gal_full, tomography=False)
    w_full = (
        np.ones(g_full.shape[1], dtype=float)
        if w_col == "one"
        else np.asarray(gal_full[w_col], dtype=float)
    )
    nz_full = cv.sacc_nz(ver, tomography=False)[0]
    xi_p_full, xi_m_full = rho_tau.fiducial_xi_pm(*nz_full, cosmo=cv.cosmo)
    cat_gal_full = {
        ra_col: np.asarray(gal_full[ra_col], dtype=float),
        dec_col: np.asarray(gal_full[dec_col], dtype=float),
        w_col: w_full,
        e1_col: g_full[0],
        e2_col: g_full[1],
    }
    samples["all"] = leakage_fit.measure_sample_inputs(
        cat_gal_full,
        cat_psf,
        cv.treecorr_config,
        params=params,
        xi_plus=xi_p_full,
        xi_minus=xi_m_full,
        match_rho_sky=match_rho_sky,
        nside=nside,
    )

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **leakage_fit.pack_sample_inputs(samples))
    print(f"Wrote leakage-fit inputs ({sorted(samples)}): {out}")
    return samples


def alpha_summaries_from_sacc(rho_tau_sacc, *, bin_index=0, n_samples=10_000, seed=0):
    """Scale-dependent ``alpha(theta) = tau_0 / rho_0`` summaries from a SACC part."""
    s = sacc_io.load(rho_tau_sacc) if not hasattr(rho_tau_sacc, "mean") else rho_tau_sacc
    theta, rho_0, _ = sacc_io.get_rho(s, 0)
    _, tau_0, _ = sacc_io.get_tau(s, (bin_index,), 0)
    r_rows = np.asarray(
        s.indices(sacc_io.RHO_PLUS.format(k=0), (sacc_io.PSF_TRACER,) * 2), int
    )
    t_rows = np.asarray(
        s.indices(
            sacc_io.TAU_PLUS.format(k=0),
            (sacc_io.source_name(bin_index), sacc_io.PSF_TRACER),
        ),
        int,
    )
    dense = s.covariance.dense
    cov_rho = dense[np.ix_(r_rows, r_rows)]
    cov_tau = dense[np.ix_(t_rows, t_rows)]
    alpha = tau_0 / rho_0
    rng = np.random.default_rng(seed)
    rho_draws = rng.multivariate_normal(mean=rho_0, cov=cov_rho, size=n_samples)
    tau_draws = rng.multivariate_normal(mean=tau_0, cov=cov_tau, size=n_samples)
    alpha_err = np.std(tau_draws / rho_draws, axis=0)
    return PSFSystematicsMixin._alpha_summaries(theta, alpha, alpha_err)


def _alpha_summaries_combined(s, n_samples=10_000, seed=0):
    """Scale-dependent alpha summaries from a 1-bin or multi-bin ``rho_tau`` SACC."""
    n_bins = sum(name.startswith("source_") for name in s.tracers)
    if n_bins <= 1:
        return alpha_summaries_from_sacc(s, bin_index=0, n_samples=n_samples, seed=seed)
    # Combine tomographic bins by inverse-variance weighting per angular bin.
    theta, rho_0, _ = sacc_io.get_rho(s, 0)
    r_rows = np.asarray(
        s.indices(sacc_io.RHO_PLUS.format(k=0), (sacc_io.PSF_TRACER,) * 2), int
    )
    dense = s.covariance.dense
    cov_rho = dense[np.ix_(r_rows, r_rows)]
    inv_var_sum = np.zeros_like(theta)
    weighted_tau = np.zeros_like(theta)
    for idx in range(n_bins):
        _, t0, _ = sacc_io.get_tau(s, (idx,), 0)
        t_rows = np.asarray(
            s.indices(
                sacc_io.TAU_PLUS.format(k=0),
                (sacc_io.source_name(idx), sacc_io.PSF_TRACER),
            ),
            int,
        )
        var = np.diag(dense[np.ix_(t_rows, t_rows)])
        w = 1.0 / np.maximum(var, 1e-30)
        inv_var_sum += w
        weighted_tau += w * t0
    tau_0 = weighted_tau / inv_var_sum
    cov_tau = np.diag(1.0 / inv_var_sum)
    alpha = tau_0 / rho_0
    rng = np.random.default_rng(seed)
    rho_draws = rng.multivariate_normal(mean=rho_0, cov=cov_rho, size=n_samples)
    tau_draws = rng.multivariate_normal(mean=tau_0, cov=cov_tau, size=n_samples)
    alpha_err = np.std(tau_draws / rho_draws, axis=0)
    return PSFSystematicsMixin._alpha_summaries(theta, alpha, alpha_err)


def _regress_2d_linear(e1_psf, e2_psf, g1, g2, weights, chunk_size=10_000_000):
    """Weighted 2D linear regression of ``(g1, g2)`` on ``(e1_psf, e2_psf)``.

    Solves the coupled affine model ``g1 = a11 e1_psf + a12 e2_psf + c1``,
    ``g2 = a21 e1_psf + a22 e2_psf + c2`` via chunked normal equations, matching
    ``shear_psf_leakage.leakage.corr_2d(..., order="lin", mix=True)`` in closed
    form without MINPACK's 32-bit integer Jacobian overflow above ~179M objects.
    """
    n_total = len(e1_psf)
    n = 0
    M = np.zeros((3, 3), dtype=np.float64)
    b1 = np.zeros(3, dtype=np.float64)
    b2 = np.zeros(3, dtype=np.float64)

    for start in range(0, n_total, chunk_size):
        stop = min(start + chunk_size, n_total)
        p1 = np.asarray(e1_psf[start:stop], dtype=np.float64)
        p2 = np.asarray(e2_psf[start:stop], dtype=np.float64)
        y1 = np.asarray(g1[start:stop], dtype=np.float64)
        y2 = np.asarray(g2[start:stop], dtype=np.float64)
        wt = np.asarray(weights[start:stop], dtype=np.float64)
        fin = (
            np.isfinite(p1)
            & np.isfinite(p2)
            & np.isfinite(y1)
            & np.isfinite(y2)
            & np.isfinite(wt)
            & (wt > 0)
        )
        if not np.all(fin):
            p1, p2, y1, y2, wt = p1[fin], p2[fin], y1[fin], y2[fin], wt[fin]
        n += len(wt)
        if len(wt) == 0:
            continue
        wp1 = wt * p1
        wp2 = wt * p2
        M[0, 0] += float(np.dot(wp1, p1))
        M[0, 1] += float(np.dot(wp1, p2))
        M[0, 2] += float(np.sum(wp1))
        M[1, 1] += float(np.dot(wp2, p2))
        M[1, 2] += float(np.sum(wp2))
        M[2, 2] += float(np.sum(wt))
        b1[0] += float(np.dot(wp1, y1))
        b1[1] += float(np.dot(wp2, y1))
        b1[2] += float(np.dot(wt, y1))
        b2[0] += float(np.dot(wp1, y2))
        b2[1] += float(np.dot(wp2, y2))
        b2[2] += float(np.dot(wt, y2))

    M[1, 0] = M[0, 1]
    M[2, 0] = M[0, 2]
    M[2, 1] = M[1, 2]

    beta1 = np.linalg.solve(M, b1)  # [a11, a12, c1]
    beta2 = np.linalg.solve(M, b2)  # [a21, a22, c2]

    chi2 = 0.0
    for start in range(0, n_total, chunk_size):
        stop = min(start + chunk_size, n_total)
        p1 = np.asarray(e1_psf[start:stop], dtype=np.float64)
        p2 = np.asarray(e2_psf[start:stop], dtype=np.float64)
        y1 = np.asarray(g1[start:stop], dtype=np.float64)
        y2 = np.asarray(g2[start:stop], dtype=np.float64)
        wt = np.asarray(weights[start:stop], dtype=np.float64)
        fin = (
            np.isfinite(p1)
            & np.isfinite(p2)
            & np.isfinite(y1)
            & np.isfinite(y2)
            & np.isfinite(wt)
            & (wt > 0)
        )
        if not np.all(fin):
            p1, p2, y1, y2, wt = p1[fin], p2[fin], y1[fin], y2[fin], wt[fin]
        if len(wt) == 0:
            continue
        r1 = y1 - (beta1[0] * p1 + beta1[1] * p2 + beta1[2])
        r2 = y2 - (beta2[0] * p1 + beta2[1] * p2 + beta2[2])
        chi2 += float(np.dot(wt, r1 * r1) + np.dot(wt, r2 * r2))

    redchi = chi2 / max(2 * n - 6, 1)
    cov = redchi * np.linalg.inv(M)
    a11 = ufloat(float(beta1[0]), float(np.sqrt(cov[0, 0])))
    a22 = ufloat(float(beta2[1]), float(np.sqrt(cov[1, 1])))
    return {"a11": a11, "a22": a22, "aii_mean": 0.5 * (a11 + a22)}


def measure_objectwise(
    ver,
    cat_config,
    rho_tau_sacc,
    out,
    *,
    full_sample="every_calibrated_galaxy",
    blind=None,
    output_dir=None,
):
    """Object-wise regression and scale-dependent alpha summaries as JSON."""
    cv = CosmologyValidation(
        versions=[ver],
        catalog_config=str(cat_config),
        output_dir=str(output_dir or Path(out).parent),
        full_sample=full_sample,
    )
    shear_cfg = cv.cc[ver]["shear"]
    dat = io.open_entry(shear_cfg)
    g = cv._calibrated_g(ver, dat, tomography=False)
    w = (
        np.ones(g.shape[1], dtype=float)
        if shear_cfg["w_col"] == "one"
        else np.asarray(dat[shear_cfg["w_col"]], dtype=float)
    )
    e1_psf = np.asarray(dat[shear_cfg["e1_PSF_col"]], dtype=float)
    e2_psf = np.asarray(dat[shear_cfg["e2_PSF_col"]], dtype=float)
    coeff = _regress_2d_linear(e1_psf, e2_psf, g[0], g[1], w)

    s = sacc_io.load(rho_tau_sacc, blind=blind)
    coeff.update(_alpha_summaries_combined(s))

    payload = {
        ver: {
            "tomo_bin_all": {
                k: [float(v.nominal_value), float(v.std_dev)] for k, v in coeff.items()
            }
        }
    }
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote object-wise leakage coefficients: {out}")
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_in = sub.add_parser("inputs", help="measure leakage_fit_inputs.npz")
    recipe.add_catalogue_arguments(p_in)
    recipe.add_settings_arguments(p_in)
    p_in.add_argument("--stars", required=True, help="star catalogue manifest or path")
    p_in.add_argument("--masks", required=True, help="structural masks manifest or path")
    p_in.add_argument("--footprint", help="tomographic footprint FITS")
    p_in.add_argument("--footprint-full", help="full-sample footprint FITS")
    p_in.add_argument("--nside", type=int, default=128)
    p_in.add_argument("--out", required=True, help="output .npz")

    p_obj = sub.add_parser("objectwise", help="object-wise leakage regression JSON")
    recipe.add_catalogue_arguments(p_obj)
    recipe.add_settings_arguments(p_obj)
    p_obj.add_argument(
        "--rho-tau", required=True, help="full-sample rho_tau SACC part"
    )
    p_obj.add_argument("--out", required=True, help="output .json")

    args = parser.parse_args(argv)
    suite = recipe.suite(args)
    ver = recipe.version(args)

    if args.cmd == "inputs":
        with recipe.catalogue_entry(
            args,
            stars=args.stars,
            masks=args.masks,
            footprint=args.footprint,
            footprint_full=args.footprint_full,
        ) as (config_path, tmp):
            measure_leakage_inputs(
                ver,
                config_path,
                args.out,
                min_sep=suite["theta_min"],
                max_sep=suite["theta_max"],
                nbins=suite["nbins"],
                b_target=suite.get("b_target", 0.01),
                full_sample=suite.get("full_sample", "every_calibrated_galaxy"),
                nside=args.nside,
                output_dir=tmp,
                cv_params=suite,
            )
    else:
        with recipe.catalogue_entry(args) as (config_path, tmp):
            measure_objectwise(
                ver,
                config_path,
                args.rho_tau,
                args.out,
                full_sample=suite.get("full_sample", "every_calibrated_galaxy"),
                blind=blinding.name_of(fetch.product(args.blind)),
                output_dir=tmp,
            )


if __name__ == "__main__":
    main()
