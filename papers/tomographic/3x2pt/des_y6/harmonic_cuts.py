"""Harmonic cuts for DES Year 6 that trust the same scales as DES's angular cuts.

    python harmonic_cuts.py RECIPE --run OUT/des_y6 --out cuts.json

DES chose its cuts in angle. A physical effect the model leaves out adds some chi^2
to the points they keep; the harmonic cut is the smallest scale at which the same
effect adds no more than that. Shear: a stronger baryon feedback, one largest
multipole per pair of bins, against that pair's xi_+ and xi_- together. Clustering
and lensing: one-loop galaxy bias, one largest k per family, against all of its kept
points, with the likelihood's free templates (point mass, white spectra) fitted on
each. That k stops at K_ONE_LOOP, beyond which one-loop bias is no yardstick.
``--run`` is the run's folder, with both spaces' covariances.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

FEEDBACK = 8.0  # log10 T_AGN of the strong feedback, BAHAMAS's highest
LMIN = 10
K_ONE_LOOP = 0.3  # h/Mpc


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("recipe")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    import jax
    from fisher_bias.perturbations import lazeyras_b2

    from sp_validation.cloe.covariance import total
    from sp_validation.cloe.data import _lens_chi_bar
    from sp_validation.cloe.probe import build_model
    from sp_validation.cloe.survey import Survey
    from sp_validation.pipeline_3x2pt import _cut_config, _probe_config

    survey = Survey.load(a.recipe)
    used = [
        i
        for i in range(survey.n_lens)
        if f"{i}-{i}" in survey["real_cuts"]["linear"]["w"]
    ]
    n_ell, n_theta = survey["bands"]["n"], len(survey.theta_nom)
    covariance = {
        s: total(a.run / s / "gaussian.npz", a.run / s / "super_sample.npz")
        for s in ("harmonic", "real")
    }
    op = np.load(a.run / "harmonic" / "gaussian.npz")["op"]
    # each value is its own row, so that a model's data name the points it kept
    data = {
        "harmonic": survey.sacc(
            np.arange(len(survey.pairs) * n_ell, dtype=float).reshape(-1, n_ell),
            op,
            covariance["harmonic"],
        ),
        "real": survey.sacc_real(
            np.arange(len(survey.real_blocks) * n_theta, dtype=float).reshape(
                -1, n_theta
            ),
            cov=covariance["real"],
        ),
    }
    everything = dict(
        shear=[LMIN, 1e5],
        lens_ell_min=LMIN,
        lens_k_max={"GG": 1e3, "GL": 1e3},
        lens_bins=used,
        lens_source_pairs=[[i, j] for i in used for j in range(survey.n_source)],
    )

    def vector(space, cut, families, model=None, b2=False, feedback=None):
        """(points, vector, (covariance, marginalized templates)) of a cut, a point as
        ``((tracer, tracer), index of its band or angle)``."""
        s = survey.model(model) if model else survey
        joint = {n for t in s.correlated for n in t.parameters}
        point = {n: v for n, v in s.point.items() if n not in joint}
        if feedback:
            point["HMCode_logT_AGN"] = feedback
        if b2:
            for i, b in enumerate(s["lenses"]["bias"]):
                point[f"b2_{i}"] = lazeyras_b2(b)
        m = build_model(
            _probe_config(s, space, xi_lmax=40000 if space == "real" else None),
            dict(everything, families=families)
            if space == "harmonic"
            else _cut_config(s, cut, families, "real"),
            data[space],
            list(point),
            {},
        )
        x = np.asarray(jax.jit(m.model)(np.array([point[n] for n in m.names])))
        v = m.vector
        free = [t for t in (v.point_mass_templates, v.white_templates) if t is not None]
        pairs = (
            survey.pairs
            if space == "harmonic"
            else [(a, b) for *_, a, b in survey.real_blocks]
        )
        rows = np.rint(np.asarray(m.data)).astype(int)
        points = [
            (tuple(sorted(t.upper() for t in pairs[i])), n)
            for i, n in zip(*np.divmod(rows, n_ell if space == "harmonic" else n_theta))
        ]
        return points, x, (v.cov, np.hstack([np.zeros((len(x), 0)), *free]))

    def chi2(d, noise, rows):
        """chi^2 of ``d`` on ``rows``, the free templates fitted there."""
        cov, free = noise
        white = np.linalg.cholesky(cov[np.ix_(rows, rows)])
        y = np.linalg.solve(white, d[rows])
        u = np.linalg.solve(white, free[rows])
        u = u[:, np.any(u != 0, axis=0)]
        u = u / np.linalg.norm(u, axis=0)
        r = y - u @ np.linalg.lstsq(u, y, rcond=None)[0]
        return float(r @ r)

    leff = survey.binning @ np.arange(survey["lmax"] + 1.0)
    top = survey.edges[1:]
    out = {}

    # shear: DES's cuts for shear alone and for the combinations
    points, x, cov = vector("harmonic", None, ["LL"])
    d = vector("harmonic", None, ["LL"], feedback=FEEDBACK)[1] - x
    for cut in ("shear", "linear"):
        r_points, r_x, r_cov = vector("real", cut, ["LL"])
        r_d = vector("real", cut, ["LL"], feedback=FEEDBACK)[1] - r_x
        out[cut] = {"shear": {}, "chi2": {}}
        for k in dict.fromkeys(p for p, _ in points):
            mine = [i for i, (p, _) in enumerate(points) if p == k]
            theirs = [i for i, (p, _) in enumerate(r_points) if p == k]
            budget = chi2(r_d, r_cov, theirs)
            grow = [chi2(d, cov, mine[: n + 1]) for n in range(len(mine))]
            n = int(np.searchsorted(grow, budget, side="right"))
            name = f"{k[0][1:]}-{k[1][1:]}"
            out[cut]["shear"][name] = [
                LMIN,
                int(round(top[points[mine[n - 1]][1]])) if n else 0,
            ]
            out[cut]["chi2"][name] = [budget, grow[n - 1] if n else 0.0]

    # clustering and lensing: DES's cuts for linear and for one-loop bias
    chi = _lens_chi_bar(data["harmonic"], survey.reference)
    h = survey.reference["h"]
    for family in ("GG", "GL"):
        points, x, cov = vector("harmonic", None, [family])
        d = vector("harmonic", None, [family], "nonlinear", True)[1] - x
        k = np.array([leff[n] / (h * chi[p[0]]) for p, n in points])
        for cut in ("linear", "nonlinear"):
            r_x, r_cov = vector("real", cut, [family])[1:]
            r_d = vector("real", cut, [family], "nonlinear", True)[1] - r_x
            budget = chi2(r_d, r_cov, np.arange(len(r_d)))
            edges = np.linspace(0.03, K_ONE_LOOP, 55)
            grow = [chi2(d, cov, np.flatnonzero(k < e)) for e in edges]
            n = int(np.searchsorted(grow, budget, side="right"))
            entry = out.setdefault(cut, {})
            entry.setdefault("lens_k_max", {})[family] = round(float(edges[n - 1]), 3)
            entry.setdefault("chi2", {})[family] = [budget, grow[n - 1]]
    out["nonlinear"]["shear"] = out["linear"]["shear"]
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
