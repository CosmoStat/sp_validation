"""How often DES Y6's consistency tests fail on data with nothing wrong.

    python des_y6_false_alarms.py PRODUCTS --fits FITS --out false_alarms.json

Every test of ``des_y6.py`` on vectors drawn from DES's own model, linearised at
its fiducial, with the likelihood's covariance (:func:`~sp_validation.consistency.
clean_tests`), and the scores of DES's data read against them
(:func:`~sp_validation.consistency.calibrate`). Clean vectors are drawn at the
fiducial and, for the fit without lens bin 2, at points of its posterior, there
also with noise 5% above and below the covariance the tests assume.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from des_y6 import (
    FAMILY,
    LIKELIHOODS,
    cuts,
    linear_model,
    point_mass,
    read_data,
    tracer_pairs,
)

from sp_validation.consistency import calibrate, clean_tests, linear_tests, splits
from sp_validation.linear_posterior import LinearPosterior


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("products", type=Path)
    p.add_argument("--fits", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--vectors", type=int, default=2000)
    p.add_argument("--processes", type=int, default=1)
    p.add_argument("--fit", nargs="*", default=("no lens bin 2", "all"))
    a = p.parse_args()
    results = a.products / "results"
    rows, data, cov = read_data(a.fits)
    model = linear_model(
        results / "inject" / "jac.npz", results / "ini_A" / "priors.ini"
    )
    dv = np.load(results / "gate1" / "dv.npz")
    keep = {
        k: cuts(results / "ini_A" / "params.ini", s, rows)
        for k, s in LIKELIHOODS.items()
    }
    masses = {
        k: point_mass(dv[f"inv_{s}"], cov, keep[k]) for k, s in LIKELIHOODS.items()
    }
    family = np.array([FAMILY[r[0]] for r in rows])
    pairs, scale = tracer_pairs(rows), np.array([r[3] for r in rows])
    k = "no lens bin 2"
    drawn = LinearPosterior(model, cov, keep[k], masses[k]).sample(data, a.vectors, 7)
    truths = {
        "fiducial": (np.tile(model.theta0, (a.vectors, 1)), 1.0),
        "posterior": (drawn, 1.0),
        "posterior, noise +5%": (drawn, 1.05),
        "posterior, noise -5%": (drawn, 0.95),
    }
    out, raw = {}, {}
    for k in a.fit:
        m = keep[k]
        tests = splits(family[m], [q for q, u in zip(pairs, m) if u], scale[m])
        kw = dict(rows=m, templates=masses[k])
        observed = linear_tests(model, cov, data, tests, n=8000, n_draw=20000, **kw)
        out[k] = {}
        for name, (truth, noise) in truths.items():
            if k == "all" and name != "fiducial":
                continue
            clean = clean_tests(
                model,
                cov,
                truth,
                tests,
                noise=noise,
                seed=100,
                processes=a.processes,
                **kw,
            )
            raw |= {
                f"{k}|{name}|{t}|{q}": x for t, v in clean.items() for q, x in v.items()
            }
            out[k][name] = calibrate(observed, clean)
            print(f"\n{k}, clean vectors at {name}", flush=True)
            for t, r in out[k][name].items():
                print(f"  {t:18s}", {q: round(v, 4) for q, v in r.items()}, flush=True)
            a.out.write_text(json.dumps(out, indent=1))
            np.savez(a.out.with_suffix(".npz"), **raw)


if __name__ == "__main__":
    main()
