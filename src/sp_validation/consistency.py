"""Goodness of fit and internal consistency of a data vector, blind or not.

:func:`ppd` is the posterior-predictive test of DES Y6 (arXiv:2610.03447, public
code des-science/y6-ppd-public): the predictive distribution of some of the data
is a mixture of Gaussians, one per posterior sample, and Delta_PPD is the fraction
of it less probable than what was measured. Tested on the data that were fitted
it is a goodness of fit; tested on one probe, bin or range of scales given the
rest (:func:`splits`) it is a consistency test.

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
    still runs but sees a failure less well.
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
    p = float(np.mean(draws < density(measured[None])[0]))
    return {
        "delta_ppd": p,
        "error": float(np.sqrt(max(p * (1 - p), 1 / n_draw) / n_draw)),
        "n_test": int(test.sum()),
        "n_given": int(given.sum()),
        "n_projected": projected,
        "samples": int(len(w)),
        "effective_samples": float(1 / np.sum(w**2)),
    }


def splits(families, tracers, scales=None, *, lens="G", source="L"):
    """The points of each consistency test, as masks: every probe, lens bin and
    source bin, and (with ``scales``, the points' theta or ell) the small-scale
    half of each probe.

    ``families`` and ``tracers`` name each point's probe (``LL``, ``GL``, ``GG``)
    and tracer pair (``("G1", "L3")``). A lens bin's points are its gamma_t with
    every source and its clustering; a source bin's, its shear pairs and the
    gamma_t onto it. A test whose complement is empty is left out.
    """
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
                    small |= own & (scales < np.median(scales[own]))
            out[f"small scales {f}"] = small
    return {k: m for k, m in out.items() if m.any() and not m.all()}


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
