"""Parameter recovery on the 3x2pt mocks: what their chains should return, and
what they return. Run from this directory, on the products of ``forecast.py``
and :mod:`sp_validation.mocks.glass_3x2pt`::

    python recovery.py expectation RECIPE --sacc F --gls G --clip K --out expectation.npz
    python recovery.py predict     RECIPE --sacc F --covariance C --ssc X \\
        --expectation E --cut first [--families LL] [--noiseless N] --out predict.json
    python recovery.py collect     RECIPE --spectra S CHAIN ... --out chains.npz
    python recovery.py score       RECIPE --spectra S --chains chains.npz --out score.json

``expectation`` is the catalogue mocks' mean vector through the windows of SACC
``F``: the spectra their fields realise, lens fields clipped at zero (``clip``,
the ratio of clipped to unclipped spectra of one full sky, smoothed over 41
multipoles). It has the layout of a mock ensemble with the one seed 0, so
``forecast.py chain --mocks`` fits it.

``predict`` linearises the posterior about the input. With ``J`` the model's
derivatives, ``C`` the likelihood's covariance, ``P`` the posterior covariance
(flat priors as Gaussians of their variance) and ``K = P J^T C^-1``, a vector
``model + d`` moves the posterior mean by ``K d`` and vectors of covariance
``S`` scatter it by ``K S K^T``. Per parameter: the width ``P``; the shift from
the expectation; the scatter over width of mocks whose covariance is
``--covariance`` plus ``--ssc`` (``full``) or ``--covariance`` alone
(``gaussian``), which need not be the likelihood's ``C``; and the fraction of seeds whose 68% and 95% intervals then hold the input. The input is
fixed and sits at the centre of the Gaussian priors, so a parameter its prior
constrains scatters less than its width and is covered more often than 68%,
with a perfect likelihood. ``--noiseless``, the chain on the model's own
vector, adds that chain's offset (the priors' volume) to the shift.

``collect`` reduces chains to one row each: per parameter the posterior mean,
standard deviation, quantiles (:data:`QUANTILES`) and the posterior mass below
the input (``rank``), with the smallest chi2 sampled, the effective sample size
and the wall time. ``score`` is the ensemble's verdict: the mean offset in
posterior widths with its error, coverage of the central 68% and 95%
intervals, and the scatter of the posterior means over the mean width.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from forecast import DERIVED, measured_windows

from sp_validation import sacc_io
from sp_validation.cloe.survey import Survey

QUANTILES = (0.025, 0.16, 0.5, 0.84, 0.975)


def expectation(survey, s, field_cl, clip):
    """(n_pair, n_band) mean of the catalogue mocks through ``s``'s windows."""
    ratio = {f: np.ones(survey["lmax"] + 1) for f in survey.fields}
    for i in range(survey.n_lens):
        x = clip[f"g{i}_g{i}"].copy()
        x[:2] = 1
        ratio[f"g{i}"] = np.convolve(
            np.pad(x, 20, mode="edge"), np.ones(41) / 41, "valid"
        )
    index = {f: k for k, f in enumerate(survey.fields)}
    out = []
    for op, (a, b) in zip(measured_windows(survey, s), survey.pairs):
        out.append(op @ (field_cl[index[a], index[b]] * np.sqrt(ratio[a] * ratio[b])))
    return np.array(out)


def numbered(s):
    """SACC ``s`` with each point's value its index, to read a cut's rows."""
    out = s.copy()
    for k, point in enumerate(out.data):
        point.value = float(k)
    return out


def predict(survey, s, cut, families, mocks, expected, noiseless=None):
    """See the module docstring; ``mocks`` holds candidates for the mocks' own
    covariance by name, over every band of ``s``."""
    import jax
    import jax.numpy as jnp
    from scipy.stats import norm

    from sp_validation.cloe.probe import build_model

    priors = survey.priors
    args = (
        survey.probe(),
        dict(survey["cuts"][cut], families=families),
    )
    rest = (list(priors), dict(m_nu=survey["cosmology"]["m_nu"]))
    model = build_model(*args, s, *rest)
    rows = np.rint(build_model(*args, numbered(s), *rest).data).astype(int)
    theta = jnp.asarray([survey.truth[n] for n in model.names])

    def width(p):
        return p["scale"] if p["dist"] == "norm" else (p["max"] - p["min"]) / 12**0.5

    jac = np.asarray(jax.jacfwd(model.model)(theta))
    prior = np.diag([width(priors[n]) ** -2 for n in model.names])
    post = np.linalg.inv(jac.T @ model.icov @ jac + prior)
    d = np.vstack([np.eye(len(theta)), np.asarray(jax.jacobian(model.derived)(theta))])
    gain = d @ post @ jac.T @ model.icov
    sd = np.sqrt(np.einsum("pi,ij,pj->p", d, post, d))
    shift = gain @ (expected.ravel()[rows] - np.asarray(model.model(theta))) / sd
    scatter = {
        name: np.sqrt(np.einsum("pi,ij,pj->p", gain, c[np.ix_(rows, rows)], gain)) / sd
        for name, c in mocks.items()
    }
    names = model.names + list(model.derived_names)
    volume = np.zeros(len(names))
    if noiseless is not None:
        at = [list(noiseless["names"]).index(n) for n in names]
        volume = ((noiseless["mean"][0] - noiseless["truth"]) / noiseless["sd"][0])[at]
    total = shift + volume

    def covered(level, spread):
        half = norm.ppf(0.5 + level / 2)
        return norm.cdf((half - total) / spread) - norm.cdf((-half - total) / spread)

    out = dict(bands=len(rows), parameters={})
    for k, n in enumerate(names):
        row = dict(width=sd[k], shift=shift[k], volume=volume[k])
        for name, spread in scatter.items():
            row[f"scatter_{name}"] = spread[k]
            row[f"cov68_{name}"] = covered(0.68, spread)[k]
            row[f"cov95_{name}"] = covered(0.95, spread)[k]
        out["parameters"][n] = {a: float(b) for a, b in row.items()}
    return out


def truths(survey, spectra):
    """The input of every sampled and derived parameter; ``spectra`` is
    ``forecast.py spectra``'s file, with the derived ones."""
    return dict(survey.truth, **{k: float(spectra[k]) for k in DERIVED})


def reduce(path, truth):
    """One chain's row of ``collect``."""
    d = np.load(path)
    columns = list(d["columns"])
    samples = d["samples"]
    lw = samples[:, columns.index("logweight")]
    w = np.exp(lw - lw.max())
    w /= w.sum()
    names = [c for c in columns if c in truth]
    x = samples[:, [columns.index(n) for n in names]]
    t = np.array([truth[n] for n in names])
    mean = w @ x
    quantiles = []
    for col in x.T:
        order = np.argsort(col)
        cdf = np.cumsum(w[order]) - w[order] / 2
        quantiles.append(np.interp(QUANTILES, cdf, col[order]))
    like = next(c for c in columns if c.startswith("loglike"))
    return dict(
        names=names,
        truth=t,
        mean=mean,
        sd=np.sqrt(w @ (x - mean) ** 2),
        quantiles=np.array(quantiles),
        rank=w @ (x < t),
        chi2=-2 * samples[:, columns.index(like)].max(),
        n_eff=1 / np.sum(w**2),
        wall=float(d["wall"]),
    )


def collect(survey, spectra, paths):
    truth = truths(survey, spectra)
    rows = [reduce(p, truth) for p in paths]
    out = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    return dict(
        out,
        names=rows[0]["names"],
        truth=rows[0]["truth"],
        chains=list(map(str, paths)),
    )


def score(c):
    """The ensemble's verdict from ``collect``'s arrays ``c``."""
    n = len(c["mean"])
    pull = (c["mean"] - c["truth"]) / c["sd"]
    q = c["quantiles"]
    out = dict(n_seed=n, chi2=float(np.mean(c["chi2"])), parameters={})
    for k, name in enumerate(c["names"]):
        t = c["truth"][k]
        inside = {
            "cov68": (q[:, k, 1] < t) & (t < q[:, k, 3]),
            "cov95": (q[:, k, 0] < t) & (t < q[:, k, 4]),
        }
        out["parameters"][str(name)] = dict(
            input=float(t),
            mean=float(c["mean"][:, k].mean()),
            width=float(c["sd"][:, k].mean()),
            offset=float(pull[:, k].mean()),
            offset_err=float(pull[:, k].std(ddof=1) / np.sqrt(n)),
            scatter=float(c["mean"][:, k].std(ddof=1) / c["sd"][:, k].mean()),
            **{a: float(b.mean()) for a, b in inside.items()},
        )
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python recovery.py")
    ap.add_argument("step", choices=("expectation", "predict", "collect", "score"))
    ap.add_argument("recipe")
    ap.add_argument("files", nargs="*", help="collect: the chains")
    ap.add_argument("--out", type=Path, required=True)
    for name in ("nz", "survey", "sacc", "gls", "clip", "covariance", "ssc"):
        ap.add_argument(f"--{name}")
    for name in ("expectation", "noiseless", "spectra", "chains"):
        ap.add_argument(f"--{name}")
    ap.add_argument("--cut", default="first")
    ap.add_argument("--families", default="GG,GL,LL")
    a = ap.parse_args(argv)
    survey = Survey.load(a.recipe, nz=a.nz, survey=a.survey)
    if a.step == "expectation":
        s = sacc_io.load(a.sacc, blind="none")
        x = expectation(survey, s, np.load(a.gls)["field_cl"], dict(np.load(a.clip)))
        np.savez(a.out, seeds=[0], cl=x[None])
    elif a.step == "predict":
        gauss = np.load(a.covariance)["gauss"]
        result = predict(
            survey,
            sacc_io.load(a.sacc, blind="none"),
            a.cut,
            a.families.split(","),
            dict(full=gauss + np.load(a.ssc)["ssc"], gaussian=gauss),
            np.load(a.expectation)["cl"][0],
            np.load(a.noiseless) if a.noiseless else None,
        )
        a.out.write_text(json.dumps(result, indent=1))
    elif a.step == "collect":
        np.savez(a.out, **collect(survey, np.load(a.spectra), a.files))
    else:
        a.out.write_text(json.dumps(score(np.load(a.chains)), indent=1))


if __name__ == "__main__":
    main()
