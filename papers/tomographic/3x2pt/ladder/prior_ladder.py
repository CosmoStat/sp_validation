#!/usr/bin/env python
"""Rung 1 of the realism ladder: changes that touch only priors and scale cuts.

Runs on the products sp_validation#502 made for the LSx recipe (masks, Gaussian + SSC covariance,
forecast.sacc), so each variant costs one Fisher. The Jacobian does not depend on the priors, so it
is computed once per cut and every prior variant reuses it.

    python prior_ladder.py FORECAST_DIR NZ_MEAN_ERRORS OUT.json

Priors follow #502's forecast.fisher: Gaussian widths as given, flat priors as (max - min)/sqrt 12,
except where a variant replaces a block with a full (correlated) prior covariance.
"""

import json
import sys
from pathlib import Path

import numpy as np

src, nzerr, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])


def width(p):
    return p["scale"] if p["dist"] == "norm" else (p["max"] - p["min"]) / 12**0.5


def main():
    import jax
    import jax.numpy as jnp

    from sp_validation import sacc_io
    from sp_validation.cloe.probe import theory as build
    from sp_validation.cloe.survey import Survey

    sv = Survey.load(src / "recipe.yaml")
    s = sacc_io.load(src / "forecast.sacc", blind="none")
    priors = sv.priors
    e = json.loads(nzerr.read_text())
    floor = np.outer(e["sigma"], e["sigma"]) * np.array(
        e["corr"]
    )  # #474 realisation floor, correlated
    pr486 = np.diag(np.array([0.050, 0.010, 0.017, 0.018]) ** 2)  # sp_validation #486

    def precision(names, dz=None, m=None, fix=()):
        P = np.diag([width(priors[n]) ** -2 for n in names])
        idx = {n: i for i, n in enumerate(names)}
        if dz is not None:
            k = [idx["delta_z_L_%d" % i] for i in range(4)]
            P[np.ix_(k, k)] = np.linalg.inv(dz)
        if m is not None:
            for i in range(4):
                P[idx["m_%d" % i], idx["m_%d" % i]] = m**-2
        for n in fix:
            P[idx[n], idx[n]] = 1e12
        return P

    variants = {
        "base (recipe: dz 0.024, m 0.01)": {},
        "1  source dz -> #474 floor, correlated": dict(dz=floor),
        "1' source dz -> #486": dict(dz=pr486),
        "14 m 0.01 -> 0.005": dict(m=0.005),
        "3  T_AGN fixed (bound)": dict(fix=["HMCode_logT_AGN"]),
        "1+14 floor and m 0.005": dict(dz=floor, m=0.005),
        "1'+14 #486 and m 0.005": dict(dz=pr486, m=0.005),
    }
    res = {}
    for cut in ("first", "wide"):
        model = build(
            sv.probe(),
            dict(sv["cuts"][cut], families=["GG", "GL", "LL"]),
            s,
            list(priors),
            dict(m_nu=sv["cosmology"]["m_nu"]),
        )
        theta = jnp.asarray([sv.truth[n] for n in model.names])
        jac = np.asarray(jax.jacfwd(model.model)(theta))
        d = np.asarray(jax.jacobian(model.derived)(theta))
        F = jac.T @ np.asarray(model.icov) @ jac
        for name, kw in variants.items():
            C = np.linalg.inv(F + precision(model.names, **kw))
            sd = dict(zip(model.DERIVED, np.sqrt(np.diag(d @ C @ d.T)).tolist()))
            res["%s | %s" % (cut, name)] = dict(sd, bands=int(jac.shape[0]))
            print(
                "%-5s %-42s S8 %.4f  Om %.4f" % (cut, name, sd["S8"], sd["Omega_m"]),
                flush=True,
            )
    out.write_text(json.dumps(res, indent=1))


main()
