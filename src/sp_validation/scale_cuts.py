"""Scale cuts from contaminated data vectors.

A cut passes when physics the model leaves out, added to a noiseless vector,
moves the parameters by less than a stated fraction of their error. :func:`shifts`
measures that move for one cut; :func:`choose` takes the tightest-constraining
cut that passes for every contaminant. :func:`angular_cuts` and
:func:`multipole_cuts` propose per-bin shear, lensing, and clustering cuts from
the chi^2 a contaminant (or multi-model envelope) adds in real and harmonic space.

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

import math

import numpy as np
from scipy.special import ndtri_exp

from .linear_posterior import precision


def contour_sigma(distance):
    """The 2D Gaussian contour at Mahalanobis ``distance``, as the ``n`` for which
    +-n sigma holds the same probability in 1D: a distance of 1.52 is 1 sigma."""
    d = float(distance)
    if d == 0.0:
        return 0.0
    return float(-ndtri_exp(-math.log(2.0) - 0.5 * d * d))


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


def _as_contaminant_rows(extra) -> np.ndarray:
    """Normalise one contaminant vector ``(n,)`` or a stack ``(m, n)`` to 2D."""
    arr = np.asarray(extra, float)
    return arr[None, :] if arr.ndim == 1 else arr


def _group_dchi2(
    extras: np.ndarray, cov: np.ndarray, keep: np.ndarray, templates=None
) -> float:
    """Maximum ``d^T C_marg^{-1} d`` across rows of ``extras`` on subset ``keep``."""
    sub_cov = cov[np.ix_(keep, keep)]
    sub_u = None if templates is None else templates[keep]
    icov = precision(sub_cov, sub_u)
    d = extras[:, keep]
    return float(np.max(np.einsum("mi,ij,mj->m", d, icov, d)))


def angular_cuts(extra, cov, groups, scales, limit, *, templates=None, midpoint=False):
    """Smallest scale to keep in each group of points (one shear pair of xi+ or
    xi-, or one lens bin of w(theta) / gamma_t), so that ``extra`` adds less than
    ``limit`` to the group's chi^2.

    The rule of DES Y3 (Krause et al. 2021, arXiv:2105.13548) and DES Y6
    (Sanchez-Cid et al. 2026, arXiv:2601.14859), whose ``limit`` is the total
    Delta chi^2 allowed divided by the number of groups. ``extra`` may be a single
    vector ``(n,)`` or a stack ``(m, n)`` of contaminants (the worst case governs).
    When ``templates`` is given, marginalized linear nuisance modes (e.g. point
    mass, ``w_constant``) are projected out of the group's precision matrix before
    evaluating Delta chi^2. Steps over unique sorted scale levels so a lens-bin
    group spanning several source bins drops all pairs at a given angle together.
    When ``midpoint=True``, returns the geometric midpoint between the last
    dropped and first kept scale (or ``0.999 * levels[0]`` if all pass). Returns
    ``{group: scale}``, infinite where even the largest scale fails.
    """
    extras = _as_contaminant_rows(extra)
    cov = np.asarray(cov, float)
    tmpl = None if templates is None else np.asarray(templates, float)
    groups, scales = np.asarray(groups), np.asarray(scales, float)
    out = {}
    for g in dict.fromkeys(groups.tolist()):
        idx = np.flatnonzero(groups == g)
        levels = np.unique(scales[idx])
        out[g] = np.inf
        for k, level in enumerate(levels):
            keep = idx[scales[idx] >= level]
            if _group_dchi2(extras, cov, keep, tmpl) < limit:
                if midpoint:
                    out[g] = (
                        float(0.999 * levels[0])
                        if k == 0
                        else float(np.sqrt(levels[k - 1] * level))
                    )
                else:
                    out[g] = float(level)
                break
    return out


def multipole_cuts(extra, cov, groups, ells, limit, *, templates=None, midpoint=False):
    """Largest multipole to keep in each group of points (one shear pair of
    ``C_ell^{EE}``, or one lens bin of ``C_ell^{gg}`` / ``C_ell^{gE}``), so that
    ``extra`` adds less than ``limit`` to the group's chi^2.

    Harmonic-space counterpart of :func:`angular_cuts`: steps down over unique
    sorted multipole levels until ``max_m d_m^T C_marg^{-1} d_m < limit``. When
    ``midpoint=True``, returns the arithmetic midpoint between the highest kept
    and lowest dropped multipole (or ``levels[-1] + 1.0`` when all pass) so
    strict ``lo < ell < hi`` selection keeps the exact same bandpowers. Returns
    ``{group: ell_max}``, ``0.0`` where even the lowest multipole fails.
    """
    extras = _as_contaminant_rows(extra)
    cov = np.asarray(cov, float)
    tmpl = None if templates is None else np.asarray(templates, float)
    groups, ells = np.asarray(groups), np.asarray(ells, float)
    out = {}
    for g in dict.fromkeys(groups.tolist()):
        idx = np.flatnonzero(groups == g)
        levels = np.unique(ells[idx])
        out[g] = 0.0
        for k in range(len(levels) - 1, -1, -1):
            level = levels[k]
            keep = idx[ells[idx] <= level]
            if _group_dchi2(extras, cov, keep, tmpl) < limit:
                if midpoint:
                    out[g] = (
                        float(levels[-1] + 1.0)
                        if k == len(levels) - 1
                        else float(0.5 * (level + levels[k + 1]))
                    )
                else:
                    out[g] = float(level)
                break
    return out


def per_bin_shear_cuts(
    extra,
    cov,
    stat_pairs,
    scales,
    total_budget,
    *,
    space="real",
    lo=None,
    hi=None,
    midpoint=True,
):
    """DES Y3/Y6 per-bin-pair shear scale cuts for a total Delta chi^2 budget.

    Allocates ``limit = total_budget / n_groups`` uniformly across all shear
    groups (``(stat, "i-j")`` for real-space ``xi_plus`` / ``xi_minus``;
    ``"i-j"`` for harmonic ``C_ell^{EE}``). ``lo`` and ``hi`` enforce outer
    scale bounds (e.g. ``lo=2.0, hi=250.0`` arcmin in real space, or
    ``lo=20.0, hi=2000.0`` in harmonic space) before applying the budget.
    Returns a ``cloe.cut``-compatible dictionary (``{"xi_plus": ..., "xi_minus": ...}``
    or ``{"shear": ...}``).
    """
    if space not in ("real", "harmonic"):
        raise ValueError(f"unknown space {space!r}; choose 'real' or 'harmonic'")
    extras = _as_contaminant_rows(extra)
    cov = np.asarray(cov, float)
    scales = np.asarray(scales, float)
    mask = np.ones(len(scales), dtype=bool)
    if lo is not None:
        mask &= scales >= float(lo) if space == "real" else scales > float(lo)
    if hi is not None:
        mask &= scales <= float(hi) if space == "real" else scales < float(hi)
    keep_idx = np.flatnonzero(mask)
    if not len(keep_idx):
        raise ValueError("no shear points inside [lo, hi]")

    groups = [stat_pairs[i] for i in keep_idx]
    unique_groups = list(dict.fromkeys(groups))
    limit = float(total_budget) / len(unique_groups)
    sub_extras = extras[:, keep_idx]
    sub_cov = cov[np.ix_(keep_idx, keep_idx)]
    sub_scales = scales[keep_idx]

    if space == "real":
        # Group labels are "xi_plus:0-0" or ("xi_plus", "0-0")
        keys = [f"{g[0]}:{g[1]}" if isinstance(g, tuple) else str(g) for g in groups]
        cuts = angular_cuts(
            sub_extras, sub_cov, keys, sub_scales, limit, midpoint=midpoint
        )
        hi_val = float(hi) if hi is not None else float(np.max(sub_scales) * 1.001)
        out = {"xi_plus": {}, "xi_minus": {}}
        for key, th_min in cuts.items():
            stat, pair = key.split(":", 1)
            if np.isfinite(th_min) and th_min <= hi_val:
                lo_bound = max(th_min, float(lo)) if lo is not None else th_min
                lo_out = (
                    round(float(lo_bound), 3)
                    if midpoint
                    else float(np.floor(lo_bound * 1000.0) / 1000.0)
                )
                hi_out = (
                    round(hi_val, 3)
                    if hi is not None
                    else float(np.ceil(hi_val * 1000.0) / 1000.0)
                )
                out[stat][pair] = [lo_out, hi_out]
        return out

    keys = [str(g) for g in groups]
    cuts = multipole_cuts(
        sub_extras, sub_cov, keys, sub_scales, limit, midpoint=midpoint
    )
    lo_val = float(lo) if lo is not None else 0.0
    hi_cap = float(hi) if hi is not None else float(np.max(sub_scales) + 1.0)
    shear = {}
    for pair, ell_max in cuts.items():
        if ell_max > lo_val:
            upper = float(ell_max) if midpoint else float(ell_max) + 0.5
            shear[pair] = [round(lo_val, 1), round(min(upper, hi_cap), 1)]
    return {"shear": shear}


def per_bin_lens_cuts(
    extra,
    cov,
    lens_bins,
    scales,
    total_budget,
    chi_h,
    *,
    space="real",
    templates=None,
    lo=None,
    hi=None,
    r_floor=None,
    k_ceiling=None,
    midpoint=True,
):
    """Per-lens-bin clustering (``GG``) or GGL (``GL``) physical scale cuts
    (``R_min(z_l)`` [Mpc/h] in real space, ``k_max(z_l)`` [h/Mpc] in harmonic
    space) from a total Delta chi^2 budget allocated across lens bins.

    ``chi_h`` maps lens bin index ``l`` (int) to ``h * chi(z_bar_l)`` [Mpc/h].
    When ``templates`` is provided, analytically marginalized modes (point mass,
    ``w_constant``, harmonic white spectra) are projected out of each lens bin's
    precision matrix so only unabsorbable residuals drive the scale cut.
    Returns ``{"physical": [val_0, ...], "angular": [val_0, ...]}`` indexed by
    lens bin number (``None`` for bins with no passing points).
    """
    from .cloe.operators import ARCMIN

    if space not in ("real", "harmonic"):
        raise ValueError(f"unknown space {space!r}; choose 'real' or 'harmonic'")
    extras = _as_contaminant_rows(extra)
    cov = np.asarray(cov, float)
    scales = np.asarray(scales, float)
    bins = np.asarray(lens_bins, int)
    tmpl = None if templates is None else np.asarray(templates, float)

    mask = np.ones(len(scales), dtype=bool)
    if lo is not None:
        mask &= scales >= float(lo) if space == "real" else scales > float(lo)
    if hi is not None:
        mask &= scales <= float(hi) if space == "real" else scales < float(hi)
    keep_idx = np.flatnonzero(mask)
    if not len(keep_idx):
        raise ValueError("no lens points inside [lo, hi]")

    sub_bins = bins[keep_idx]
    unique_bins = sorted(set(sub_bins.tolist()))
    n_slots = max(max(unique_bins), max(chi_h)) + 1
    limit = float(total_budget) / len(unique_bins)
    sub_extras = extras[:, keep_idx]
    sub_cov = cov[np.ix_(keep_idx, keep_idx)]
    sub_scales = scales[keep_idx]
    sub_tmpl = None if tmpl is None else tmpl[keep_idx]

    phys = [None] * n_slots
    ang = [None] * n_slots
    if space == "real":
        th_cuts = angular_cuts(
            sub_extras,
            sub_cov,
            sub_bins,
            sub_scales,
            limit,
            templates=sub_tmpl,
            midpoint=midpoint,
        )
        for b in unique_bins:
            th = th_cuts[b]
            if not np.isfinite(th):
                continue
            if lo is not None:
                th = max(float(th), float(lo))
            if hi is not None and th > float(hi):
                continue
            r_min = float(th * ARCMIN * chi_h[b])
            if r_floor is not None:
                r_min = max(r_min, float(r_floor))
                th = r_min / (ARCMIN * chi_h[b])
            phys[b] = round(r_min, 3)
            ang[b] = round(float(th), 3)
        return {"physical": phys, "angular": ang}

    ell_cuts = multipole_cuts(
        sub_extras,
        sub_cov,
        sub_bins,
        sub_scales,
        limit,
        templates=sub_tmpl,
        midpoint=midpoint,
    )
    for b in unique_bins:
        ell_max = ell_cuts[b]
        if ell_max <= 0:
            continue
        if hi is not None:
            ell_max = min(float(ell_max), float(hi))
        if lo is not None and ell_max <= float(lo):
            continue
        k_max = float(ell_max / chi_h[b])
        if k_ceiling is not None:
            k_max = min(k_max, float(k_ceiling))
            ell_max = k_max * chi_h[b]
        phys[b] = round(k_max, 4)
        ang[b] = round(float(ell_max), 1)
    return {"physical": phys, "angular": ang}


def chain_shifts(
    baseline_samples,
    contam_samples,
    *,
    baseline_weights=None,
    contam_weights=None,
    plane=("Omega_m", "S8"),
    truth=None,
):
    """Exact full-chain shift metrics in ``plane`` matching :func:`shifts`.

    ``baseline_samples`` and ``contam_samples`` are mappings ``{param: array}``
    (e.g. weighted ``nautilus`` chain columns). Returns ``{"sigma", "sigma_contam",
    "marginal", "n_eff_baseline", "n_eff_contam"}`` (plus ``"projection"`` and
    ``"from_truth"`` when ``truth`` is provided) with 1D shifts per parameter and
    the 2D Gaussian-equivalent contour shift :func:`contour_sigma`.
    """

    def _moments(samples, weights):
        x = np.column_stack([np.asarray(samples[p], float) for p in plane])
        if weights is None:
            w = np.full(len(x), 1.0 / len(x))
        else:
            w = np.asarray(weights, float)
            w = w / np.sum(w)
        mean = w @ x
        dx = x - mean
        cov = (dx * w[:, None]).T @ dx
        n_eff = float(1.0 / np.sum(w**2))
        return mean, cov, n_eff

    mean0, cov0, neff0 = _moments(baseline_samples, baseline_weights)
    mean1, cov1, neff1 = _moments(contam_samples, contam_weights)
    out = {
        "sigma": dict(zip(plane, np.sqrt(np.diag(cov0)).tolist())),
        "sigma_contam": dict(zip(plane, np.sqrt(np.diag(cov1)).tolist())),
        "marginal": _score(mean1 - mean0, cov0, plane),
        "n_eff_baseline": neff0,
        "n_eff_contam": neff1,
    }
    if truth is not None:
        t = np.asarray([float(truth[p]) for p in plane], float)
        out["projection"] = _score(mean0 - t, cov0, plane)
        out["from_truth"] = _score(mean1 - t, cov0, plane)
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
    return (
        float(amplitude)
        * BMODE_TEMPLATE_AMP
        * np.exp(-((ell / BMODE_TEMPLATE_L0) ** 2))
    )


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
