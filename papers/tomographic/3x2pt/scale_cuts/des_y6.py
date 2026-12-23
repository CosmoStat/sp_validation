"""DES Y6's own scale-cut and goodness-of-fit decisions, remade with
:mod:`sp_validation.scale_cuts` and :mod:`sp_validation.consistency`.

    python des_y6.py PRODUCTS --fits FITS --out des_y6.json

``PRODUCTS`` is the ``validation/`` folder of Calum Murray's DES Y6 redo: DES's
CosmoSIS theory at its methodology fiducial (``results/gate1/dv.npz``: the
baseline, the baryon and nonlinear-bias contaminations, the likelihood's inverse
covariance), its derivatives there (``results/inject/jac.npz``), and theory
vectors along two posteriors: all six lens bins (``results/s2_A_theory.npz``) and
the released chain, which has no lens bin 2 (``results/is1_A``). ``FITS`` is
DES's public data vector.

Published numbers: contamination shifts, arXiv:2601.14859 Table 4 (3x2pt, LCDM,
linear bias); Delta_PPD and S8, arXiv:2601.14559 Appendix A.
"""

import argparse
import configparser
import json
from glob import glob
from pathlib import Path

import numpy as np

from sp_validation.consistency import ppd, prior_pulls, splits
from sp_validation.linear_posterior import LinearModel, LinearPosterior
from sp_validation.scale_cuts import shifts

PUBLISHED = {
    "shifts_2d": {"nonlinear bias": 0.13, "high baryons": 0.30, "low baryons": 0.10},
    "shifts_S8alpha": {
        "nonlinear bias": 0.03,
        "high baryons": 0.66,
        "low baryons": 0.22,
    },
    "ppd": {"all": 0.006, "no lens bin 2": 0.059},
    "ppd_gammat_given_rest": {"all": 0.000, "no lens bin 2": 0.053},
    "projection": {"S8": -0.65, "Omega_m": 0.91},
}
FAMILY = {"xip": "LL", "xim": "LL", "gammat": "GL", "wtheta": "GG"}
LIKELIHOODS = {"all": "2pt_like", "no lens bin 2": "2pt_like_nob2"}


def read_data(path):
    """Points below 250 arcmin, clustering autos only: type, bins, angle; data; cov."""
    from astropy.io import fits

    with fits.open(path) as f:
        rows, values = [], []
        for t in FAMILY:
            d = f[t].data
            for a, b, x, v in zip(d["BIN1"], d["BIN2"], d["ANG"], d["VALUE"]):
                rows.append((t, int(a), int(b), float(x)))
                values.append(float(v))
        keep = np.array([x < 250 and (t != "wtheta" or a == b) for t, a, b, x in rows])
        cov = np.array(f["COVMAT"].data, float)[np.ix_(keep, keep)]
    return [r for r, k in zip(rows, keep) if k], np.array(values)[keep], cov


def tracer_pairs(rows):
    """The tracer pair of each point: ``("G2", "L3")`` for lens bin 2, source bin 3."""
    return [
        (
            ("L%d" if t[0] == "x" else "G%d") % a,
            ("G%d" if t[0] == "w" else "L%d") % b,
        )
        for t, a, b, _ in rows
    ]


def cuts(ini, section, rows):
    """The points a CosmoSIS likelihood section keeps."""
    cp = configparser.RawConfigParser()
    cp.read(ini)
    out = []
    for t, a, b, x in rows:
        key = f"angle_range_{t}_{a}_{b}"
        lo, hi = (
            map(float, cp.get(section, key).split())
            if cp.has_option(section, key)
            else (np.inf, 0)
        )
        out.append(lo <= x <= hi)
    return np.array(out)


def point_mass(icov, cov, keep):
    """The point-mass templates the likelihood marginalised: its inverse covariance
    is that of ``cov`` plus a wide prior on one amplitude per lens bin."""
    extra = np.linalg.inv(icov) - cov[np.ix_(keep, keep)]
    e, v = np.linalg.eigh(0.5 * (extra + extra.T))
    big = e > 1e-3 * e.max()
    out = np.zeros((len(cov), int(big.sum())))
    out[keep] = v[:, big]
    return out


def linear_model(path, priors_ini):
    """DES's model linearised at its fiducial."""
    z = np.load(path)
    cp = configparser.RawConfigParser()
    cp.read(priors_ini)
    mean, sd = [], []
    for name in z["names"]:
        section, key = str(name).split("--")
        spec = cp.get(section, key).split() if cp.has_option(section, key) else []
        gauss = spec and spec[0] == "gaussian"
        mean.append(float(spec[1]) if gauss else 0.0)
        sd.append(float(spec[2]) if gauss else np.inf)
    return LinearModel(
        tuple(map(str, z["names"])),
        z["p0"],
        z["t_A"],
        z["J"],
        z["lo"],
        z["hi"],
        np.array(mean),
        np.array(sd),
        ("S8", "sigma8", "Omega_m"),
        z["D0"],
        z["dD"],
    )


def alpha_shifts(post, extra, n=40000, alpha=0.636):
    """Shifts of the mean of sigma8 (Omega_m / 0.3)^alpha, in sigma, computed from
    the samples' S8 and Omega_m."""
    model = post.model
    pick = [model.derived_names.index(k) for k in ("S8", "Omega_m")]

    def draw(data):
        s8, om = model.derived(post.sample(data, n, 0))[:, pick].T
        return s8 * (om / 0.3) ** (alpha - 0.5)

    base = draw(model.model0)
    return {
        k: float((draw(model.model0 + v).mean() - base.mean()) / base.std())
        for k, v in extra.items()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("products", type=Path)
    p.add_argument("--fits", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--samples", type=int, default=4000)
    a = p.parse_args()
    results = a.products / "results"
    ini = results / "ini_A" / "params.ini"
    rows, data, cov = read_data(a.fits)
    dv = np.load(results / "gate1" / "dv.npz")
    model = linear_model(
        results / "inject" / "jac.npz", results / "ini_A" / "priors.ini"
    )
    out = {"published": PUBLISHED}

    keep = {k: cuts(ini, s, rows) for k, s in LIKELIHOODS.items()}
    for k, s in LIKELIHOODS.items():
        assert np.allclose(data[keep[k]], dv[f"data_{s}"], rtol=1e-6)
    masses = {
        k: point_mass(dv[f"inv_{s}"], cov, keep[k]) for k, s in LIKELIHOODS.items()
    }

    # --- the shifts behind the scale cuts
    base = {"nl": "base150", "high": "base100", "low": "base100"}
    names = {"nl": "nonlinear bias", "high": "high baryons", "low": "low baryons"}
    extra = {names[k]: dv[f"t_{k}"] - dv[f"t_{b}"] for k, b in base.items()}
    post = LinearPosterior(model, cov, keep["all"], masses["all"])
    out["scale cuts"] = shifts(post, extra)
    out["scale cuts S8alpha"] = alpha_shifts(post, extra)
    for k in extra:
        print(
            k,
            "2D %.2f (DES %.2f)"
            % (
                out["scale cuts"]["shifts"][k]["marginal"]["2d"],
                PUBLISHED["shifts_2d"][k],
            ),
            "S8alpha %.2f (DES %.2f)"
            % (
                out["scale cuts S8alpha"][k],
                PUBLISHED["shifts_S8alpha"][k],
            ),
            "box-free 2D %.2f" % out["scale cuts"]["shifts"][k]["box_free"]["2d"],
            flush=True,
        )
    print("projection", out["scale cuts"]["baseline"]["projection"], flush=True)

    # --- goodness of fit and consistency on the data
    rng = np.random.default_rng(0)
    theory = {
        "all": np.load(results / "s2_A_theory.npz")["theory"],
        "no lens bin 2": np.concatenate(
            [np.load(f) for f in sorted(glob(f"{results}/is1_A/out_*_theory.npy"))]
        ),
    }
    family = np.array([FAMILY[r[0]] for r in rows])
    pairs = tracer_pairs(rows)
    scale = np.array([r[3] for r in rows])
    for k, t in theory.items():
        t = t[np.all(np.isfinite(t), axis=1)]
        t = t[rng.choice(len(t), min(len(t), a.samples), replace=False)].astype(float)
        m = keep[k]
        cc, u = cov[np.ix_(m, m)], masses[k][m]
        r = {
            "file covariance": ppd(t[:, m], data[m], cc, rng=1),
            "likelihood covariance": ppd(t[:, m], data[m], cc, templates=u, rng=1),
        }
        print(k, {c: v["delta_ppd"] for c, v in r.items()}, flush=True)
        tests = splits(family[m], [p for p, q in zip(pairs, m) if q], scale[m])
        # each test's posterior from the conditioning points alone, in the linear model
        for name, test in tests.items():
            rest = np.flatnonzero(m)[~test]
            alone = LinearPosterior(model, cov, rest, masses[k])
            exact = model.predict(alone.sample(data, a.samples, 2))[:, m]
            r[name] = {
                "all-data posterior": ppd(
                    t[:, m], data[m], cc, test, templates=u, rng=1
                ),
                "rest-only posterior": ppd(
                    exact, data[m], cc, test, templates=u, rng=1
                ),
                "rest-only, file covariance": ppd(exact, data[m], cc, test, rng=1),
            }
            print(
                "  ",
                name,
                {c: round(v["delta_ppd"], 4) for c, v in r[name].items()},
                flush=True,
            )
        linear = LinearPosterior(model, cov, m, masses[k])
        x = linear.sample(data, a.samples, 2)
        r["linear model, goodness of fit"] = ppd(
            model.predict(x)[:, m], data[m], cc, templates=u, rng=1
        )
        pulls = prior_pulls(
            x, model.names, model.lo, model.hi, model.prior_mean, model.prior_sd
        )
        r["pulls that fire"] = {n: v for n, v in pulls.items() if v["fires"]}
        r["linear S8"] = [
            float(v)
            for v in (model.derived(x)[:, 0].mean(), model.derived(x)[:, 0].std())
        ]
        r["profile S8"] = {
            q: v
            for q, v in linear.profile(data, "S8").items()
            if q in ("best", "interval")
        }
        print(
            "  linear",
            r["linear model, goodness of fit"]["delta_ppd"],
            r["linear S8"],
            r["profile S8"],
            list(r["pulls that fire"]),
            flush=True,
        )
        out[k] = r
    Path(a.out).write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
