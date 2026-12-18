#!/usr/bin/env python
"""Lens magnification in the UNIONS v2 x LSx 3x2pt forecast, through sp_validation's CLOE JAX
pipeline (CosmoStat/sp_validation#502 at 065a4c86, plus eada9309: per-bin slopes in the recipe).

    recipes  SLOPES.json OUT [LENS_NZ]   the recipe with the LSx slopes, and Cail's (s = 0.4, no signal)
    sacc_gauss OUT              OUT/lsx/forecast_gauss.sacc: the forecast vector with the Gaussian covariance only
    deltas   OUT [SACC]         each pair's magnification signal in Gaussian sigma, and the bias in
                                S8, Omega_m from fitting the LSx-magnified vector without magnification
    fishers  OUT [SACC]         sigma(S8), sigma(Omega_m) for the slopes fixed, at the measured prior,
                                at Cail's N(., 0.2) width, and with no magnification in model or data

The forecast products (masks, spectra, Gaussian and SSC covariance, forecast.sacc) are made by
sp_validation's own CLI on OUT/lsx (recipe lsx.yaml); OUT/c0 holds only the spectra at s = 0.4,
whose 5s - 2 = 0 switches every magnification term off. The covariance is the LSx one throughout.

Slopes are CCL's s (mag_slope_<i>): s = (c + 2) / 5, c = d ln N / d kappa of lsx_bin_slopes.py.
"""

import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml

CUT = os.environ.get(
    "MAG_CUT", "first"
)  # first, or first_x: first with the galaxy cross spectra kept
DERIVED = ("S8", "Omega_m", "sigma8")


def recipes(slopes_json, out, lens_nz=None):
    from sp_validation.cloe.survey import (
        Survey,  # noqa: F401  (fails early if the env is wrong)
    )

    base = yaml.safe_load(Path(__file__).with_name("unions_v2_lsx.yaml").read_text())
    b = json.loads(Path(slopes_json).read_text())["bins_overlap"]
    s = [b[f"L{i + 1}"]["s_eff"] for i in range(5)]
    e = [b[f"L{i + 1}"]["s_eff_err"] for i in range(5)]
    out = Path(out)
    for name in ("lsx", "c0"):
        (out / name).mkdir(parents=True, exist_ok=True)
    if (
        lens_nz
    ):  # the measured lens n(z) in both recipes, so they differ only in the slopes
        base["lenses"]["nz"] = str(Path(lens_nz).resolve())
    r = copy.deepcopy(base)
    r["lenses"]["mag_slope"] = s
    del r["priors"]["lenses"]["mag_slope_{i}"]
    for i in range(5):
        r["priors"]["lenses"][f"mag_slope_{i}"] = dict(
            dist="norm", loc=s[i], scale=e[i]
        )
    (out / "lsx" / "recipe.yaml").write_text(yaml.safe_dump(r, sort_keys=False))
    (out / "c0" / "recipe.yaml").write_text(yaml.safe_dump(base, sort_keys=False))
    print("slopes", np.round(s, 3), "errors", np.round(e, 3))


def sacc_gauss(out):
    from sp_validation.cloe.forecast import data_vector
    from sp_validation.cloe.survey import Survey

    from sp_validation import blinding, sacc_io

    out = Path(out)
    sv = Survey.load(out / "lsx" / "recipe.yaml")
    g = np.load(out / "lsx" / "gaussian.npz")
    bands = np.einsum("pbl,pl->pb", g["op"], np.load(out / "lsx" / "spectra.npz")["cl"])
    s = data_vector(
        sv,
        bands,
        g["op"],
        g["gauss"],
        dict(origin="noiseless forecast", covariance="Gaussian iNKA"),
    )
    sacc_io.save(s, out / "lsx" / "forecast_gauss.sacc", blind=blinding.NONE)


SACC = "forecast.sacc"


def _setup(out):
    from sp_validation.cloe.survey import Survey

    from sp_validation import sacc_io

    out = Path(out)
    sv = Survey.load(out / "lsx" / "recipe.yaml")
    sv.recipe["cuts"]["first_x"] = dict(sv["cuts"]["first"], lens_gg_cross=True)
    s_lsx = sacc_io.load(out / "lsx" / SACC, blind="none")
    g = np.load(out / "lsx" / "gaussian.npz")
    cl0 = np.load(out / "c0" / "spectra.npz")["cl"]
    bands0 = np.einsum("pbl,pl->pb", g["op"], cl0)
    return sv, s_lsx, bands0


def _model(sv, s, sampled, fixed_extra=None):
    from sp_validation.cloe.probe import theory as build

    fixed = dict(m_nu=sv["cosmology"]["m_nu"], **(fixed_extra or {}))
    return build(
        sv.probe(),
        dict(sv["cuts"][CUT], families=["GG", "GL", "LL"]),
        s,
        sampled,
        fixed,
    )


def _width(p):
    return p["scale"] if p["dist"] == "norm" else (p["max"] - p["min"]) / 12**0.5


def fisher(sv, s, priors, fixed_extra=None, truth=None):
    """sigma of DERIVED and the pieces for a bias: Jacobian, Fisher inverse, model."""
    import jax
    import jax.numpy as jnp

    truth = truth or sv.truth
    model = _model(sv, s, list(priors), fixed_extra)
    theta = jnp.asarray([truth[n] for n in model.names])
    jac = np.asarray(jax.jacfwd(model.model)(theta))
    prior = np.diag([_width(priors[n]) ** -2 for n in model.names])
    cov = np.linalg.inv(jac.T @ np.asarray(model.icov) @ jac + prior)
    d = np.asarray(jax.jacobian(model.derived)(theta))
    sd = np.sqrt(np.diag(d @ cov @ d.T))
    names = list(model.DERIVED)
    return dict(zip(names, sd.tolist())), dict(
        jac=jac, cov=cov, d=d, model=model, theta=theta, names=names
    )


def deltas(out):
    """Per pair: chi2 of (LSx magnified - unmagnified) under the 'first' cut's bands and covariance."""
    from sp_validation.cloe.vector import cut, tracer

    sv, s_lsx, bands0 = _setup(out)
    kw = dict(sv["cuts"][CUT], families=["GG", "GL", "LL"])
    kept = cut(s_lsx, reference=sv.probe()["reference"], **kw)
    # The unmagnified vector on the same points: rebuild the SACC with bands0, then cut alike.
    from sp_validation.cloe.forecast import data_vector

    g = np.load(Path(out) / "lsx" / "gaussian.npz")
    cov = s_lsx.covariance.dense
    s0 = data_vector(sv, bands0, g["op"], cov, dict(origin="s = 0.4, no magnification"))
    kept0 = cut(s0, reference=sv.probe()["reference"], **kw)
    d1, d0 = kept.mean, kept0.mean
    C = kept.covariance.dense
    diff = d1 - d0
    pairs = {}
    for i, p in enumerate(kept.data):
        pairs.setdefault(tuple(sorted(map(tracer, p.tracers))), []).append(i)
    per = {}
    for k, idx in pairs.items():
        idx = np.array(idx)
        Ci = np.linalg.inv(C[np.ix_(idx, idx)])
        per["x".join(k)] = dict(
            n=len(idx),
            chi2=float(diff[idx] @ Ci @ diff[idx]),
            max_frac=float(np.max(np.abs(diff[idx] / d0[idx]))),
            max_sigma=float(np.max(np.abs(diff[idx]) / np.sqrt(np.diag(C)[idx]))),
        )
    total = float(diff @ np.linalg.solve(C, diff))

    # Bias: fit the magnified vector with magnification off (slopes fixed at 0.4: 5s - 2 = 0).
    priors = {k: v for k, v in sv.priors.items() if not k.startswith("mag_slope")}
    t0 = dict(sv.truth, **{f"mag_slope_{i}": 0.4 for i in range(sv.n_lens)})
    sig, P = fisher(
        sv, kept0, priors, {f"mag_slope_{i}": 0.4 for i in range(sv.n_lens)}, truth=t0
    )
    # Both vectors in the model's own data order: the same cut and build on each SACC.
    m1 = _model(
        sv, s_lsx, list(priors), {f"mag_slope_{i}": 0.4 for i in range(sv.n_lens)}
    )
    dm = np.asarray(m1.data) - np.asarray(P["model"].data)
    assert m1.names == P["model"].names and np.isclose(
        dm @ np.asarray(P["model"].icov) @ dm, total, rtol=1e-3
    ), (dm @ np.asarray(P["model"].icov) @ dm, total)
    dtheta = P["cov"] @ P["jac"].T @ np.asarray(P["model"].icov) @ dm
    shift = P["d"] @ dtheta
    bias = {
        n: dict(shift=float(x), sigma=float(sig[n]), in_sigma=float(x / sig[n]))
        for n, x in zip(P["names"], shift)
    }
    res = dict(
        cut=CUT, total_chi2=total, n_bands=len(diff), pairs=per, bias_if_ignored=bias
    )
    (Path(out) / f"deltas_{Path(SACC).stem}_{CUT}.json").write_text(
        json.dumps(res, indent=1)
    )
    print("total chi2", round(total, 2), "over", len(diff), "bands")
    for k, v in sorted(per.items(), key=lambda kv: -kv[1]["chi2"])[:12]:
        print(
            f"  {k:10s} chi2 {v['chi2']:8.2f}  max {v['max_sigma']:.2f} sigma  max frac {v['max_frac']:.3f}"
        )
    print("bias if ignored", {n: round(b["in_sigma"], 2) for n, b in bias.items()})


def fishers(out):

    sv, s_lsx, _ = _setup(out)
    pri = sv.priors
    nomag = {k: v for k, v in pri.items() if not k.startswith("mag_slope")}
    fixed = {f"mag_slope_{i}": sv.truth[f"mag_slope_{i}"] for i in range(sv.n_lens)}
    wide = dict(
        pri,
        **{
            f"mag_slope_{i}": dict(
                dist="norm", loc=sv.truth[f"mag_slope_{i}"], scale=0.2
            )
            for i in range(sv.n_lens)
        },
    )
    flat = dict(
        pri,
        **{
            f"mag_slope_{i}": dict(dist="flat", min=-1.0, max=2.0)
            for i in range(sv.n_lens)
        },
    )
    res = {}
    res["lsx_fixed"] = fisher(sv, s_lsx, nomag, fixed)[0]
    res["lsx_measured_prior"] = fisher(sv, s_lsx, pri)[0]
    res["lsx_prior_0.2"] = fisher(sv, s_lsx, wide)[0]
    res["lsx_flat_-1_2"] = fisher(sv, s_lsx, flat)[0]
    # Cail's set-up: s = 0.4 everywhere, N(0.4, 0.2); and no magnification signal, slopes fixed.
    t0 = dict(sv.truth, **{f"mag_slope_{i}": 0.4 for i in range(sv.n_lens)})
    cail = dict(
        pri,
        **{
            f"mag_slope_{i}": dict(dist="norm", loc=0.4, scale=0.2)
            for i in range(sv.n_lens)
        },
    )
    res["cail_s0.4_prior_0.2"] = fisher(sv, s_lsx, cail, truth=t0)[0]
    res["c0_fixed"] = fisher(
        sv, s_lsx, nomag, {f"mag_slope_{i}": 0.4 for i in range(sv.n_lens)}, truth=t0
    )[0]
    (Path(out) / f"fishers_{Path(SACC).stem}_{CUT}.json").write_text(
        json.dumps(res, indent=1)
    )
    for k, v in res.items():
        print(f"{k:22s}  S8 {v['S8']:.4f}  Om {v['Omega_m']:.4f}  s8 {v['sigma8']:.4f}")


if __name__ == "__main__":
    step = sys.argv[1]
    if step in ("deltas", "fishers") and len(sys.argv) > 3:
        SACC = sys.argv[3]
    {
        "recipes": lambda: recipes(
            sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None
        ),
        "deltas": lambda: deltas(sys.argv[2]),
        "sacc_gauss": lambda: sacc_gauss(sys.argv[2]),
        "fishers": lambda: fishers(sys.argv[2]),
    }[step]()
