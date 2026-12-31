"""Goodness of fit and internal consistency of a data vector, blind or not.

:func:`ppd` is the posterior-predictive test of DES Y6 (arXiv:2610.03447, public
code des-science/y6-ppd-public): the predictive distribution of some of the data
is a mixture of Gaussians, one per posterior sample, and Delta_PPD is the fraction
of it less probable than what was measured. Tested on the data that were fitted
it is a goodness of fit; tested on one probe, bin or range of scales given the
rest (:func:`splits`) it is a consistency test.

Delta_PPD is not a p-value: on data the model describes, some tests fall below
0.01 far more often than one time in a hundred, because the prior box shapes the
posterior of the conditioning data. :func:`linear_tests` runs every test on one
vector in a linearised model, :func:`clean_tests` on many vectors the model did
make, and :func:`calibrate` turns a measured Delta_PPD into the fraction of those
that score as low.

The covariance must be the one of the likelihood. Shapes that likelihood
marginalises analytically (the point mass of gamma_t) go in ``templates``:
their amplitudes are fitted from the conditioning data where it reaches them,
and the directions it cannot fix are projected out of data and replicates alike.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.special import logsumexp


def ppd(
    theory,
    data,
    cov,
    test=None,
    *,
    weights=None,
    templates=None,
    n_draw=15000,
    rng=None,
):
    """Delta_PPD of the points ``test`` (a mask; ``None`` for the goodness of fit of
    all) given the others.

    ``theory`` holds one data vector per posterior sample, ``weights`` the samples'
    weights. For a consistency test the samples should come from the posterior of
    the conditioning points alone; from the posterior of all the data the test
    still runs but sees a failure less well. ``depth`` is how far the data's log
    density lies below the predictive mean, in standard deviations of the
    predictive draws: it orders data that no draw is less probable than, where
    Delta_PPD is zero for all.
    """
    rng = np.random.default_rng(rng)
    theory, data, cov = (np.asarray(v, float) for v in (theory, data, cov))
    w = np.ones(len(theory)) if weights is None else np.asarray(weights, float)
    use = (w > 0) & np.all(np.isfinite(theory), axis=1)
    theory, w = theory[use], w[use] / w[use].sum()
    test = np.ones(len(data), bool) if test is None else np.asarray(test, bool)
    given = ~test
    mean, spread = theory[:, test], cov[np.ix_(test, test)]
    lost = None
    if templates is not None:
        lost = np.asarray(templates, float)[test]
    if given.any():
        cc = cho_factor(cov[np.ix_(given, given)])
        gain = cho_solve(cc, cov[np.ix_(given, test)]).T
        resid = data[given] - theory[:, given]
        mean = mean + resid @ gain.T
        spread = spread - gain @ cov[np.ix_(given, test)]
        if templates is not None:
            u = np.asarray(templates, float)[given]
            cu = cho_solve(cc, u)
            fisher = u.T @ cu
            reach = lost - gain @ u
            own = lost.T @ np.linalg.solve(cov[np.ix_(test, test)], lost)
            e, v = np.linalg.eigh(fisher)
            seen = e > 1e-8 * (np.linalg.norm(own) + np.linalg.norm(fisher))
            inv = (v[:, seen] / e[seen]) @ v[:, seen].T
            mean = mean + (resid @ cu) @ inv @ reach.T
            spread = spread + reach @ inv @ reach.T
            lost = reach @ v[:, ~seen]
    chol = np.linalg.cholesky(0.5 * (spread + spread.T))
    mean = solve_triangular(chol, mean.T, lower=True).T
    measured = solve_triangular(chol, data[test], lower=True)
    noise = rng.standard_normal((n_draw, mean.shape[1]))
    projected = 0
    if lost is not None and lost.size and np.any(lost):
        u, s, _ = np.linalg.svd(
            solve_triangular(chol, lost, lower=True), full_matrices=False
        )
        q = u[:, s > 1e-8 * s[0]]
        projected = q.shape[1]
        mean = mean - (mean @ q) @ q.T
        measured = measured - q @ (q.T @ measured)
        noise = noise - (noise @ q) @ q.T
    logw, norm = np.log(w), np.sum(mean**2, axis=1)

    def density(y):
        out = np.empty(len(y))
        for s in range(0, len(y), 500):
            block = y[s : s + 500]
            d2 = np.sum(block**2, axis=1)[:, None] + norm - 2 * block @ mean.T
            out[s : s + 500] = logsumexp(logw - 0.5 * d2, axis=1)
        return out

    draws = density(mean[rng.choice(len(w), size=n_draw, p=w)] + noise)
    at_data = density(measured[None])[0]
    p = float(np.mean(draws < at_data))
    return {
        "delta_ppd": p,
        "depth": float((draws.mean() - at_data) / draws.std()),
        "error": float(np.sqrt(max(p * (1 - p), 1 / n_draw) / n_draw)),
        "n_test": int(test.sum()),
        "n_given": int(given.sum()),
        "n_projected": projected,
        "samples": int(len(w)),
        "effective_samples": float(1 / np.sum(w**2)),
    }


def splits(families, tracers, scales=None, *, lens="G", source="L", space="real"):
    """The points of each consistency test, as masks: every probe, lens bin and
    source bin, and (with ``scales``, the points' theta or ell) the small-scale
    half of each probe.

    ``space`` is ``"real"`` (default, ``scales`` is angular separation theta, so
    small scales are ``scales < median``) or ``"harmonic"`` (``scales`` is
    multipole ell, so small scales are ``scales > median``).

    ``families`` and ``tracers`` name each point's probe (``LL``, ``GL``, ``GG``)
    and tracer pair (``("G1", "L3")``). A lens bin's points are its gamma_t with
    every source and its clustering; a source bin's, its shear pairs and the
    gamma_t onto it. A test whose complement is empty is left out.
    """
    if space not in ("real", "harmonic"):
        raise ValueError(f"space must be 'real' or 'harmonic', got {space!r}")
    families = np.asarray(families)
    pairs = [tuple(p) for p in tracers]
    out = {f"probe {f}": families == f for f in dict.fromkeys(families.tolist())}
    names = sorted({t for p in pairs for t in p})
    for t in names:
        if t[0] in (lens, source):
            out[f"bin {t}"] = np.array([t in p for p in pairs])
    if scales is not None:
        scales = np.asarray(scales, float)
        for f in dict.fromkeys(families.tolist()):
            here = families == f
            small = np.zeros(len(here), bool)
            for p in set(pairs):
                own = here & np.array([q == p for q in pairs])
                if own.any():
                    med = np.median(scales[own])
                    pick = (scales > med) if space == "harmonic" else (scales < med)
                    small |= own & pick
            out[f"small scales {f}"] = small
    return {k: m for k, m in out.items() if m.any() and not m.all()}


def linear_tests(
    model, cov, data, tests, *, rows=None, templates=None, n=2000, n_draw=5000, seed=0
):
    """:func:`ppd` of each test in ``tests`` (name -> mask over the points ``rows``),
    each with the posterior of its conditioning points alone in the
    :class:`~sp_validation.linear_posterior.LinearModel` ``model``, and of all
    ``rows`` given their own posterior (``"all"``). ``data``, ``cov`` and
    ``templates`` cover all the model's points."""
    from .linear_posterior import LinearPosterior

    rows = np.arange(len(model.model0)) if rows is None else np.asarray(rows)
    rows = np.flatnonzero(rows) if rows.dtype == bool else rows
    cov, data = np.asarray(cov, float), np.asarray(data, float)
    kept = cov[np.ix_(rows, rows)]
    shapes = None if templates is None else np.asarray(templates)[rows]
    out = {}
    for name, test in {"all": None, **tests}.items():
        fitted = rows if test is None else rows[~np.asarray(test, bool)]
        post = LinearPosterior(model, cov, fitted, templates)
        theory = model.predict(post.sample(data, n, seed))[:, rows]
        out[name] = ppd(
            theory, data[rows], kept, test, templates=shapes, n_draw=n_draw, rng=seed
        )
    return out


def clean_tests(
    model, cov, truths, tests, *, noise=1.0, offset=0.0, seed=0, processes=1, **kw
):
    """:func:`linear_tests` on one vector per row of ``truths`` (parameters), each
    the model there plus Gaussian noise of covariance ``noise * cov``: the scores of
    data with nothing wrong. ``noise`` other than 1 is a covariance the analysis
    gets wrong, and ``offset`` a vector added to every one, something the data hold and
    the model lacks. Returns ``{test: {"delta_ppd": scores, "depth": scores}}``."""
    from multiprocessing import get_context

    chol = np.linalg.cholesky(noise * np.asarray(cov, float))
    signal = model.predict(np.atleast_2d(truths)) + offset
    draws = np.random.default_rng(seed).standard_normal(signal.shape)
    jobs = [
        (model, cov, v, tests, {**kw, "seed": seed + i})
        for i, v in enumerate(signal + draws @ chol.T)
    ]
    if processes == 1:
        scores = [_linear_tests(j) for j in jobs]
    else:
        with get_context("fork").Pool(processes) as pool:
            scores = pool.map(_linear_tests, jobs, chunksize=1)
    return {
        t: {q: np.array([s[t][q] for s in scores]) for q in ("delta_ppd", "depth")}
        for t in scores[0]
    }


def _linear_tests(job):
    model, cov, data, tests, kw = job
    return linear_tests(model, cov, data, tests, **kw)


def calibrate(observed, clean, level=0.01):
    """Read ``observed`` (:func:`linear_tests`) against ``clean`` (:func:`clean_tests`).

    Per test: ``p``, the fraction of clean vectors at least as deep in the tail
    (counting the observed one, so never zero); ``false_alarm``, how often a clean
    vector has Delta_PPD below ``level``; ``threshold``, the Delta_PPD that
    ``level`` of them fall below. ``"any"`` holds the same for the whole set of
    tests: the fraction of clean vectors whose lowest ``p`` is as low as the
    observed one's, how often some test falls below ``level`` before and after
    calibration, and the ``p`` each test must stay above for ``level`` of clean
    vectors to fail any.
    """
    names = [k for k in clean if k in observed]
    depth = np.array([clean[k]["depth"] for k in names])
    score = np.array([clean[k]["delta_ppd"] for k in names])
    n = depth.shape[1]
    out = {}
    for k, d, x in zip(names, depth, score):
        out[k] = {
            "delta_ppd": observed[k]["delta_ppd"],
            "p": float((1 + np.sum(d >= observed[k]["depth"])) / (n + 1)),
            "false_alarm": float(np.mean(x < level)),
            "threshold": float(np.quantile(x, level)),
        }
    # a clean vector's own p: its rank among the clean vectors
    own = 1 - np.argsort(np.argsort(depth, axis=1), axis=1) / n
    lowest = min(out[k]["p"] for k in names)
    out["any"] = {
        "p": float((1 + np.sum(own.min(0) <= lowest)) / (n + 1)),
        "false_alarm": float(np.mean(np.any(score < level, axis=0))),
        "false_alarm_calibrated": float(np.mean(np.any(own <= level, axis=0))),
        "threshold_p": float(np.quantile(own.min(0), level)),
    }
    return out


def prior_pulls(samples, names, lo, hi, prior_mean, prior_sd, weights=None):
    """Each parameter's posterior against its prior: the mean's offset in prior
    widths, and the density piled at a hard edge as a fraction of the peak (both in
    strips a quarter of a posterior width wide). ``fires`` marks an offset above 3
    or a pile above one half."""
    samples = np.asarray(samples, float)
    w = np.ones(len(samples)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    out = {}
    for i, name in enumerate(names):
        x = samples[:, i]
        mean = float(w @ x)
        sd = float(np.sqrt(w @ (x - mean) ** 2))
        strip = 0.25 * sd
        edges = np.arange(x.min(), x.max() + 2 * strip, strip)
        peak = np.histogram(x, edges, weights=w)[0].max()
        pile = max(w[x < lo[i] + strip].sum(), w[x > hi[i] - strip].sum()) / peak
        pull = (mean - prior_mean[i]) / prior_sd[i] if np.isfinite(prior_sd[i]) else 0.0
        out[name] = {
            "mean": mean,
            "sd": sd,
            "pull": float(pull),
            "pile": float(pile),
            "fires": bool(abs(pull) > 3 or pile > 0.5),
        }
    return out
