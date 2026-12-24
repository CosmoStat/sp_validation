"""Scale cuts from contaminated data vectors.

A cut passes when physics the model leaves out, added to a noiseless vector,
moves the parameters by less than a stated fraction of their error. :func:`shifts`
measures that move for one cut; :func:`choose` takes the tightest-constraining
cut that passes for every contaminant. :func:`angular_cuts` proposes shear cuts
pair by pair, from the chi^2 a contaminant adds.

Three moves are reported, because the marginal mean of a broad posterior is
partly set by where the prior box ends:

- ``marginal``: of the posterior mean, the number DES Y6 quotes (arXiv:2601.14859);
- ``box_free``: of the posterior mean with the prior box taken away;
- ``best_fit``: of the maximum of the posterior inside the box.

``from_truth`` is where the contaminated mean lies from the input: the shift plus
the projection offset the baseline already has. ``chi2`` is what the contaminant
adds at the input point and ``chi2_refit`` what remains at the best fit: large with
small shifts, it says that a wrong model would show in the goodness of fit.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def contour_sigma(distance):
    """The 2D Gaussian contour at Mahalanobis ``distance``, as the ``n`` for which
    +-n sigma holds the same probability in 1D: a distance of 1.52 is 1 sigma."""
    return float(norm.ppf(0.5 * (1 - np.expm1(-0.5 * float(distance) ** 2))))


def _distance(step, cov):
    return float(np.sqrt(step @ np.linalg.solve(cov, step)))


def _score(step, cov, names):
    sd = np.sqrt(np.diag(cov))
    return {
        **{n: float(s) for n, s in zip(names, step / sd)},
        "2d": contour_sigma(_distance(step, cov)),
    }


def shifts(
    posterior, contaminations, *, plane=("Omega_m", "S8"), n=40000, seed=0, truth=None
):
    """Shifts of the parameters ``plane`` that each contamination causes.

    ``posterior`` is a :class:`~sp_validation.linear_posterior.LinearPosterior`;
    ``contaminations`` maps a name to a vector added to the model at its expansion
    point, over all the model's points. Units are the baseline's marginal errors;
    ``2d`` is the contour of ``plane`` the shift reaches (:func:`contour_sigma`).
    Returns ``{"baseline": ..., "shifts": {name: ...}}``.
    """
    model = posterior.model
    pick = [model.derived_names.index(p) for p in plane]
    truth = model.derived0[pick] if truth is None else np.asarray(truth, float)

    def fit(data):
        x = model.derived(posterior.sample(data, n, np.random.default_rng(seed)))
        free = model.derived(posterior.mean(data))[pick]
        theta, chi2 = posterior.best_fit(data)
        return x[:, pick], free, model.derived(theta)[pick], chi2

    base, base_free, base_best, base_chi2 = fit(model.model0)
    cov, mean = np.cov(base.T), base.mean(0)
    out = {}
    for name, extra in contaminations.items():
        x, free, best, chi2 = fit(model.model0 + extra)
        kept = np.asarray(extra)[posterior.rows]
        out[name] = {
            "marginal": _score(x.mean(0) - mean, cov, plane),
            "box_free": _score(free - base_free, cov, plane),
            "best_fit": _score(best - base_best, cov, plane),
            "from_truth": _score(x.mean(0) - truth, cov, plane),
            "chi2": float(kept @ posterior.icov @ kept),
            "chi2_refit": chi2 - base_chi2,
        }
    jac = model.derived_jacobian[pick]
    return {
        "baseline": {
            "sigma": dict(zip(plane, np.sqrt(np.diag(cov)).tolist())),
            "sigma_box_free": dict(
                zip(
                    plane,
                    np.sqrt(np.diag(jac @ posterior.param_cov @ jac.T)).tolist(),
                )
            ),
            "projection": _score(mean - truth, cov, plane),
            "points": len(posterior.rows),
        },
        "shifts": out,
    }


def passes(result, limits, *, metrics=("marginal", "box_free"), chi2=np.inf):
    """Whether every contaminant of :func:`shifts`'s ``result`` stays under its
    limit, in each parameter and in the plane, on every metric, and leaves less than
    ``chi2`` after the refit. ``limits`` maps a contaminant to its largest shift in
    sigma."""
    return all(r["chi2_refit"] < chi2 for r in result["shifts"].values()) and all(
        abs(v) < limits[name]
        for name, r in result["shifts"].items()
        for metric in metrics
        for v in r[metric].values()
    )


def choose(results, limits, *, parameter="S8", **rule):
    """The passing cut with the smallest error on ``parameter`` among ``results``
    (cut name -> :func:`shifts` result), or ``None``. ``rule`` goes to :func:`passes`."""
    good = {
        k: r["baseline"]["sigma"][parameter]
        for k, r in results.items()
        if passes(r, limits, **rule)
    }
    return min(good, key=good.get) if good else None


def angular_cuts(extra, cov, groups, scales, limit):
    """Smallest scale to keep in each group of points (one shear pair of xi+ or
    xi-), so that ``extra`` adds less than ``limit`` to the group's chi^2.

    The rule of DES Y3 and Y6 for shear, whose ``limit`` is the total Delta chi^2
    allowed divided by the number of groups. Returns ``{group: scale}``, infinite
    where even the largest scale fails.
    """
    groups, scales = np.asarray(groups), np.asarray(scales, float)
    out = {}
    for g in dict.fromkeys(groups.tolist()):
        idx = np.flatnonzero(groups == g)
        idx = idx[np.argsort(scales[idx])]
        out[g] = np.inf
        for k in range(len(idx)):
            keep = idx[k:]
            d = np.asarray(extra)[keep]
            if d @ np.linalg.solve(np.asarray(cov)[np.ix_(keep, keep)], d) < limit:
                out[g] = float(scales[keep[0]])
                break
    return out


#: Measured UNIONS additive B-mode template normalization and Gaussian roll-off
#: scale (Calum Murray, ``calumhrmurray/unions_validation:scale_cuts/engine.py``).
BMODE_TEMPLATE_AMP = 2.6e-11
BMODE_TEMPLATE_L0 = 2000.0

#: Standard B-mode-derived additive shear contaminants as ``(ee_amp, bb_amp)``
#: multiples of :func:`bmode_template` (Calum Murray,
#: ``calumhrmurray/unions_validation:scale_cuts/contaminants.py``):
#: ``bmode_E`` is the measured E-mode counterpart (A = 0.79), ``bmode_E_h1`` the
#: protocol H1(2) upper envelope (0.76 + 2 * 0.20 = 1.16), ``bmode_EB`` an equal
#: E = B spin-2 field, and ``bmode_B`` the B-mode excess alone (invisible to E
#: bandpowers, opposite signs in xi+ and xi-).
BMODE_CONTAMINANTS: dict[str, tuple[float, float]] = {
    "bmode_E": (0.79, 0.0),
    "bmode_E_h1": (1.16, 0.0),
    "bmode_EB": (0.79, 0.79),
    "bmode_B": (0.0, 0.79),
}


def bmode_template(ell, amplitude=0.79):
    """Additive B-mode excess template ``A * 2.6e-11 * exp(-(ell / 2000)^2)``.

    Applied uniformly to every tomographic shear bin pair ``(i, j)``.
    """
    ell = np.asarray(ell, float)
    return float(amplitude) * BMODE_TEMPLATE_AMP * np.exp(-((ell / BMODE_TEMPLATE_L0) ** 2))


def bmode_data_vector(like, *, ee=0.79, bb=0.0):
    """Project additive ``(ee, bb)`` :func:`bmode_template` shear power through
    ``like``'s exact harmonic or real-space operators.

    In harmonic space (``statistic == "cl"``), ``ee`` enters every ``LL`` pair's
    E-mode bandpowers and ``bb`` is zero. In real space (``statistic == "xi"``),
    ``xi_+`` receives ``ee + bb`` and ``xi_-`` receives ``ee - bb`` via
    ``like.theory._bb_sign``. Non-shear probes (``GG``, ``GL``) receive zero.
    """
    theory = like.theory
    ells = np.asarray(theory.ells, float)
    cl_e = bmode_template(ells, ee) if ee else np.zeros_like(ells)
    cl_b = bmode_template(ells, bb) if bb else np.zeros_like(ells)
    cls = np.zeros((len(theory._slots), len(ells)), dtype=float)
    for k, ((family, _i, _j), bb_sign) in enumerate(
        zip(theory._slots, theory._bb_sign)
    ):
        if family == "LL":
            cls[k] = cl_e + float(bb_sign) * cl_b
    bands = np.einsum("pbl,pl->pb", np.asarray(theory._operators, float), cls)
    return bands.reshape(-1)[np.asarray(theory._selection)]


def bmode_contaminations(like, names=("bmode_E", "bmode_E_h1")):
    """Dictionary of named B-mode-derived additive shear vectors for ``like``."""
    out = {}
    for name in names:
        if name not in BMODE_CONTAMINANTS:
            raise ValueError(
                f"unknown B-mode contaminant {name!r}; choose from {sorted(BMODE_CONTAMINANTS)}"
            )
        ee, bb = BMODE_CONTAMINANTS[name]
        out[name] = bmode_data_vector(like, ee=ee, bb=bb)
    return out
