"""DES Year 6's posterior with one ingredient at a time replaced by the pipeline's.

    python compare.py RECIPE RUN --public P --des public.sacc [--vector V] \\
        [--gaussian G --terms T] --out swaps.json

DES's released chains hold its posterior for its own vector, covariance and theory. Each
chain is reweighted by the change in likelihood when the vector (``--vector``, a run's
``vector.sacc``), the covariance (``--gaussian`` and ``--terms``, the run's files) or both
are replaced. The theory at the chain's points is the pipeline's, in both likelihoods.
``RUN`` is the run file whose ``chains`` name each fit's cut, families and model.

For each fit and swap: the shift of S8 and Omega_m in units of DES's error, the change in
their widths, and the effective sample size left after reweighting.
"""

import argparse
import json
from pathlib import Path

import numpy as np

CHAINS = {
    "shear": "shear_nla_wolensbin2_lcdm_DV0723_R0723",
    "lensing_clustering": "22pt_wolensbin2_lin_lcdm_DV0723_R0723",
    "all": "32pt_wolensbin2_lin_lcdm_DV0723_R0723",
    "all_nonlinear": "fiducial32pt_wolensbin2_nonlin_lcdm_DV0728_R0820",
}
NAMES = {
    "omega_m": "Omega_m",
    "omega_b": "Omega_b",
    "h0": "h",
    "n_s": "n_s",
    "a_s_1e9": "A_s_1e9",
    "mnu": "m_nu",
    "a1": "A_IA",
    "a2": "A2_IA",
    "alpha1": "eta_IA",
    "alpha2": "eta2_IA",
}


def read_chain(path):
    """``(columns, weights)`` of a released chain, by DES's lower-case names."""
    with open(path) as f:
        names = [c.lower().split("--")[-1] for c in f.readline().strip("#\n").split()]
    table = np.loadtxt(path, usecols=range(len(names)))
    c = dict(zip(names, table.T))
    ok = np.isfinite(c["s_8"]) & np.isfinite(c["log_weight"])
    w = np.exp(c["log_weight"][ok] - c["log_weight"][ok].max())
    return {k: v[ok] for k, v in c.items()}, w / w.sum()


def parameters(c, survey):
    """The chain's points by the likelihood's names. The amplitudes and shear biases
    that share a Gaussian prior are given as its latent parameters."""
    out = {ours: c[des] for des, ours in NAMES.items() if des in c}
    for i in range(survey.n_lens):
        for des, ours, scale in (
            (f"b{i + 1}", f"bias_{i}", 1),
            (f"b1e_bin{i + 1}", f"bias_{i}", 1),
            (f"b2e_bin{i + 1}", f"b2_{i}", 1),
            (f"alpha_{i + 1}", f"mag_slope_{i}", 2.5),
        ):
            if des in c:
                out[ours] = c[des] / scale
    for t in survey.correlated:
        n = len(c["omega_m"])
        x = np.zeros((n, len(t.parameters)))
        for k, name in enumerate(t.parameters):
            des = f"m{int(name[2:]) + 1}" if name[0] == "m" else name
            x[:, k] = c.get(des, np.zeros(n))
        out.update(zip(t.latent, t.inverse(x).T))
    return out


def moments(x, w):
    mean = w @ x
    return mean, np.sqrt(w @ (x - mean) ** 2)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("recipe")
    p.add_argument("run", type=Path)
    p.add_argument("--public", type=Path, required=True)
    p.add_argument("--des", required=True)
    p.add_argument("--vector")
    p.add_argument("--gaussian")
    p.add_argument("--terms")
    p.add_argument("--samples", type=int, default=8000)
    p.add_argument("--fits", default=",".join(CHAINS))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    import jax
    import jax.numpy as jnp
    import yaml

    from sp_validation import sacc_io
    from sp_validation.cloe.covariance import total
    from sp_validation.cloe.probe import build_model
    from sp_validation.cloe.survey import Survey
    from sp_validation.pipeline_3x2pt import FAMILIES, _cut_config, _probe_config

    base = Survey.load(a.recipe)
    runs = yaml.safe_load(a.run.read_text())["threextwopt"]["runs"]
    des = sacc_io.load(a.des, blind="none")
    vectors, covariances = {"DES": des.mean}, {"DES": des.covariance.dense}
    if a.vector:
        vectors["ours"] = sacc_io.load(a.vector, blind="none").mean
    if a.gaussian:
        covariances["ours"] = total(a.gaussian, a.terms)

    out = {}
    for fit in a.fits.split(","):
        chain = runs["des_y6"]["chains"][fit]
        survey = base.model(chain["model"]) if "model" in chain else base
        columns, weights = read_chain(
            a.public / "chains_release" / f"{CHAINS[fit]}.txt"
        )
        rng = np.random.default_rng(0)
        pick = rng.choice(len(weights), a.samples, p=weights)
        families = chain.get("families", ",".join(FAMILIES)).split(",")

        def model_of(vector, cov):
            s = des.copy()
            for point, value in zip(s.data, vectors[vector]):
                point.value = float(value)
            s.add_covariance(covariances[cov], overwrite=True)
            return build_model(
                _probe_config(survey, "real", xi_lmax=chain["xi_lmax"]),
                _cut_config(survey, chain["cut"], families, "real"),
                s,
                list(survey.priors),
                survey.fixed,
            )

        models = {(v, c): model_of(v, c) for v in vectors for c in covariances}
        reference = models["DES", "DES"]
        points = parameters({k: x[pick] for k, x in columns.items()}, survey)
        theta = jnp.asarray(np.stack([points[n] for n in reference.names], axis=1))
        theory = np.asarray(jax.lax.map(reference.model, theta, batch_size=16))

        def chi2(m):
            r = theory - np.asarray(m.data)
            return np.einsum("si,ij,sj->s", r, np.asarray(m.icov), r)

        start = chi2(reference)
        flat = np.full(a.samples, 1 / a.samples)
        used = {"S8": columns["s_8"][pick], "Omega_m": columns["omega_m"][pick]}
        released = {k: moments(x, flat) for k, x in used.items()}
        chi2_released = columns["2pt_chi2"][pick]
        gap = start - chi2_released
        out[fit] = dict(
            released=released,
            theory_check=dict(mean=float(gap.mean()), sd=float(gap.std())),
        )
        print(fit, released, "our chi2 less theirs", gap.mean(), gap.std())
        for key, m in models.items():
            if key == ("DES", "DES"):
                continue
            change = -0.5 * (chi2(m) - start)
            w = np.exp(change - change.max())
            w /= w.sum()
            result = dict(n_eff=float(1 / np.sum(w**2)))
            for k, x in used.items():
                mean, sd = moments(x, w)
                result[k] = dict(
                    mean=float(mean),
                    sd=float(sd),
                    shift=float((mean - released[k][0]) / released[k][1]),
                    width=float(sd / released[k][1] - 1),
                )
            name = " and ".join(
                [n for n, who in zip(("vector", "covariance"), key) if who == "ours"]
            )
            out[fit][name] = result
            print("  our", name, result, flush=True)
    a.out.write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
