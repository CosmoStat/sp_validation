"""Parameter recovery on the 3x2pt mocks: what their chains should return, and
what they return, on the products of :mod:`sp_validation.pipeline_3x2pt`
and :mod:`sp_validation.mocks.threextwopt`::

    python -m sp_validation.recovery_3x2pt expectation RECIPE --sacc F --gls G --clip K [--space real] --out expectation.npz
    python -m sp_validation.recovery_3x2pt predict     RECIPE --sacc F --covariance C --ssc X \\
        --expectation E --cut first [--families LL] [--noiseless N] [--space real --lmax 2600] --out predict.json
    python -m sp_validation.recovery_3x2pt collect     RECIPE --spectra S CHAIN ... --out chains.npz
    python -m sp_validation.recovery_3x2pt score       RECIPE --spectra S --chains chains.npz --out score.json
    python -m sp_validation.recovery_3x2pt vectors     RECIPE --spectra S --gls G --space real --cut first \\
        VECTOR ... --out vectors.json
    python -m sp_validation.recovery_3x2pt draw        RECIPE --noiseless N --seed k --out draw_k.json \\
        --recipe-out draw_k.yaml
    python -m sp_validation.recovery_3x2pt joint       RECIPE --sacc F --mock M --out joint_k.sacc

``expectation`` is the catalogue mocks' mean vector through the windows of SACC
``F``: the spectra their fields realise, lens fields clipped at zero (``clip``,
the ratio of clipped to unclipped spectra of one full sky, smoothed over 41
multipoles). It has the layout of a mock ensemble with the one seed 0, so
``pipeline_3x2pt chain --mocks`` fits it. With ``--space real`` it is the mean of
their correlation functions, block by block.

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
with a perfect likelihood. In real space ``--lmax`` is the likelihood's band
limit, the mocks' own, as in their chains' ``xi_lmax``. ``--noiseless``, the chain on the model's own
vector, adds that chain's offset (the priors' volume) to the shift.

``collect`` reduces chains to one row each: per parameter the posterior mean,
standard deviation, quantiles (:data:`QUANTILES`) and the posterior mass below
the input (``rank``), with the smallest chi2 sampled, the effective sample size
and the wall time. ``score`` is the ensemble's verdict: the mean offset in
posterior widths with its error, coverage of the central 68% and 95%
intervals, and the scatter of the posterior means over the mean width.

``vectors`` compares the measured vectors, before any chain, with the covariance
they carry, over every point and over those the cut keeps. ``scatter`` is the
chi2 of the skies about their own mean per degree of freedom, which tests the
covariance alone; ``chi2`` holds each sky's chi2 about the input theory; and
``mean_theory`` and ``mean_mock`` the chi2 of the mean sky about the input theory
and about the spectra the mocks' shell-binned fields hold, clipped where ``--clip``
gives the ratio; without it the clipping counts as a misfit of the clustering. Each block
has the same, with the ratio of its points' scatter to their error bars.

``draw`` and ``joint`` are a calibration whose coverage should be 68% and 95%
in every parameter, which a fixed input inside informative priors does not
give (posterior simulation-based calibration, Sailynoja et al. 2025). ``draw``
takes one input from the posterior of the noiseless vector ``F``, the chain
``N``, and writes it with the recipe of a mock made there. ``joint`` pairs that
mock's bands ``M`` (``sp_validation.mocks.threextwopt ensemble``, one seed) with ``F``: the input is a draw from ``F``'s posterior, so
the posterior given both holds it as often as it claims. Both have the same
model and covariance ``C``, so their joint likelihood is that of their mean
with covariance ``C / 2``, the SACC written here for ``pipeline_3x2pt chain``.
``collect --truths`` then scores each chain against its own draw.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from sp_validation import blinding, sacc_io
from sp_validation.cloe.survey import Survey
from sp_validation.pipeline_3x2pt import (
    DERIVED,
    FAMILIES,
    _cut_config,
    _probe_config,
    measured_windows,
)

QUANTILES = (0.025, 0.16, 0.5, 0.84, 0.975)


def real_blocks_of(survey, cl):
    """(n_block, n_theta) correlation functions of the (n_pair, lmax + 1) spectra
    ``cl``, in :attr:`Survey.real_blocks` order."""
    from sp_validation.cloe.covariance import real_space_operators

    ops = real_space_operators(survey, lmax=cl.shape[1] - 1)
    row = {pair: k for k, pair in enumerate(survey.pairs)}
    return np.array([ops[st] @ cl[row[a, b]] for _, st, a, b in survey.real_blocks])


def held_spectra(survey, field_cl, clip=None):
    """(n_pair, lmax + 1) spectra the mocks' fields hold: ``field_cl``, with the lens
    fields clipped at zero where ``clip`` gives the ratio."""
    ratio = {f: np.ones(survey["lmax"] + 1) for f in survey.fields}
    for i in range(survey.n_lens if clip is not None else 0):
        x = clip[f"g{i}_g{i}"].copy()
        x[:2] = 1
        ratio[f"g{i}"] = np.convolve(
            np.pad(x, 20, mode="edge"), np.ones(41) / 41, "valid"
        )
    index = {f: k for k, f in enumerate(survey.fields)}
    return np.array(
        [
            field_cl[index[a], index[b]] * np.sqrt(ratio[a] * ratio[b])
            for a, b in survey.pairs
        ]
    )


def expectation(survey, s, field_cl, clip, space="harmonic"):
    """Mean of the catalogue mocks: (n_pair, n_band) through ``s``'s windows, or
    their correlation functions (:func:`real_blocks_of`)."""
    cl = held_spectra(survey, field_cl, clip)
    if space == "real":
        return real_blocks_of(survey, cl)
    return np.einsum("pbl,pl->pb", measured_windows(survey, s), cl)


def numbered(s):
    """SACC ``s`` with each point's value its index, to read a cut's rows."""
    out = s.copy()
    for k, point in enumerate(out.data):
        point.value = float(k)
    return out


def predict(
    survey,
    s,
    cut,
    families,
    mocks,
    expected,
    noiseless=None,
    *,
    space="harmonic",
    xi_lmax=None,
):
    """See the module docstring; ``mocks`` holds candidates for the mocks' own
    covariance by name, over every point of ``s``."""
    import jax
    import jax.numpy as jnp
    from scipy.stats import norm

    from sp_validation.cloe.priors import prior_moments
    from sp_validation.cloe.probe import build_model
    from sp_validation.linear_posterior import model_jacobian

    priors = survey.priors
    args = (
        _probe_config(survey, space, xi_lmax=xi_lmax),
        _cut_config(survey, cut, families, space),
    )
    rest = (list(priors), survey.fixed)
    model = build_model(*args, s, *rest)
    rows = np.rint(build_model(*args, numbered(s), *rest).data).astype(int)
    theta = jnp.asarray([survey.point[n] for n in model.names])

    jac = model_jacobian(model.model, theta, model.names)
    prior = np.diag([prior_moments(priors[n])[1] ** -2 for n in model.names])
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
    # an amplitude of a correlated prior is not collected: its offset stays zero
    offset = {}
    if noiseless is not None:
        z = (noiseless["mean"][0] - noiseless["truth"][0]) / noiseless["sd"][0]
        offset = dict(zip(noiseless["names"].tolist(), z))
    volume = np.array([offset.get(n, 0.0) for n in names])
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
    ``pipeline_3x2pt spectra``'s file, with the derived ones."""
    return dict(survey.truth, **{k: float(spectra[k]) for k in DERIVED})


def physical(survey, chain):
    """``(columns, samples)`` of ``chain`` with a column for every parameter of the
    recipe's correlated priors, whose latent amplitudes the sampler draws."""
    columns, samples = list(map(str, chain["columns"])), chain["samples"]
    for t in survey.correlated:
        if set(t.latent) <= set(columns):
            u = samples[:, [columns.index(n) for n in t.latent]]
            columns += t.parameters
            samples = np.hstack([samples, t.forward(u)])
    return columns, samples


def reduce(survey, path, truth):
    """One chain's row of ``collect``."""
    d = np.load(path)
    columns, samples = physical(survey, d)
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


def collect(survey, paths, inputs):
    """Every chain's row against its own input, the dicts ``inputs``."""
    rows = [reduce(survey, p, t) for p, t in zip(paths, inputs, strict=True)]
    out = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    return dict(out, names=rows[0]["names"], chains=list(map(str, paths)))


def draw(survey, chain, seed):
    """``(point, survey there)``: one posterior sample of ``chain``, with its
    derived parameters."""
    columns, samples = physical(survey, chain)
    lw = samples[:, columns.index("logweight")]
    w = np.exp(lw - lw.max())
    row = samples[np.random.default_rng([seed, 5]).choice(len(w), p=w / w.sum())]
    point = {n: float(row[k]) for k, n in enumerate(columns)}
    point = {n: v for n, v in point.items() if n in survey.truth or n in DERIVED}
    return point, survey.at({n: v for n, v in point.items() if n not in DERIVED})


def joint(s, bands):
    """``s``'s SACC with the mean of its vector and the mock's ``bands``
    (n_pair, n_band), covariance halved."""
    out = s.copy()
    for point, value in zip(out.data, (s.mean + bands.ravel()) / 2):
        point.value = float(value)
    out.add_covariance(s.covariance.dense / 2, overwrite=True)
    out.metadata["origin"] = "noiseless vector and a mock, averaged"
    out.metadata.pop(sacc_io.STAMP_KEY, None)
    return out


def rows_kept(survey, s, cut, space, families=FAMILIES):
    """The rows of SACC ``s`` that the recipe's cut ``cut`` keeps of ``families``."""
    from sp_validation.cloe.probe import build_model

    model = build_model(
        _probe_config(survey, space),
        _cut_config(survey, cut, families, space),
        numbered(s),
        list(survey.priors),
        survey.fixed,
    )
    return np.sort(np.rint(model.data).astype(int))


def ensemble(x, theory, mock, cov):
    """The vectors ``x`` (n_sky, n_point) against ``cov``; see ``vectors``."""
    n, m = x.shape
    icov = np.linalg.inv(cov)

    def chi2(d):
        return np.einsum("...i,ij,...j->...", d, icov, d)

    mean = x.mean(0)
    each = chi2(x - theory)
    out = dict(points=m, chi2=each.tolist(), chi2_per_point=float(each.mean() / m))
    if n > 1:
        own = chi2(x - mean) * n / (n - 1)
        out.update(
            scatter=float(own.mean() / m),
            scatter_err=float(own.std(ddof=1) / np.sqrt(n) / m),
            sigma_ratio=float(np.sqrt(np.mean(x.var(0, ddof=1) / np.diag(cov)))),
        )
    return dict(
        out,
        mean_theory=float(n * chi2(mean - theory)),
        mean_mock=float(n * chi2(mean - mock)),
    )


def vectors(survey, saccs, cl, held, space, cut, families=FAMILIES):
    """See the module docstring; ``cl`` the input spectra and ``held`` those the
    mocks' fields hold (:func:`held_spectra`)."""
    s = saccs[0]
    x = np.array([v.mean for v in saccs])
    if space == "real":
        names = [f"{st} {a} {b}" for _, st, a, b in survey.real_blocks]
        theory, mock = (real_blocks_of(survey, c).ravel() for c in (cl, held))
    else:
        op = measured_windows(survey, s)
        names = [f"{a} {b}" for a, b in survey.pairs]
        theory, mock = (np.einsum("pbl,pl->pb", op, c).ravel() for c in (cl, held))
    cov = s.covariance.dense

    def over(rows):
        return ensemble(x[:, rows], theory[rows], mock[rows], cov[np.ix_(rows, rows)])

    size = len(s.mean) // len(names)
    return dict(
        n_sky=len(saccs),
        all=over(np.arange(len(s.mean))),
        cut=over(rows_kept(survey, s, cut, space, families)),
        blocks={
            name: over(np.arange(k * size, (k + 1) * size))
            for k, name in enumerate(names)
        },
    )


def score(c):
    """The ensemble's verdict from ``collect``'s arrays ``c``."""
    n = len(c["mean"])
    pull = (c["mean"] - c["truth"]) / c["sd"]
    q = c["quantiles"]
    out = dict(
        n_seed=n,
        chi2=float(np.mean(c["chi2"])),
        chi2_sd=float(np.std(c["chi2"], ddof=1)),
        parameters={},
    )
    for k, name in enumerate(c["names"]):
        t = c["truth"][:, k]
        inside = {
            "cov68": (q[:, k, 1] < t) & (t < q[:, k, 3]),
            "cov95": (q[:, k, 0] < t) & (t < q[:, k, 4]),
        }
        out["parameters"][str(name)] = dict(
            input=float(t.mean()),
            mean=float(c["mean"][:, k].mean()),
            width=float(c["sd"][:, k].mean()),
            offset=float(pull[:, k].mean()),
            offset_err=float(pull[:, k].std(ddof=1) / np.sqrt(n)),
            scatter=float((c["mean"][:, k] - t).std(ddof=1) / c["sd"][:, k].mean()),
            **{a: float(b.mean()) for a, b in inside.items()},
        )
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m sp_validation.recovery_3x2pt")
    steps = ("expectation", "predict", "collect", "score", "vectors")
    steps += ("draw", "joint")
    ap.add_argument("step", choices=steps)
    ap.add_argument("recipe")
    ap.add_argument("files", nargs="*", help="collect: chains; vectors: SACCs")
    ap.add_argument("--out", type=Path, required=True)
    for name in ("nz", "survey", "sacc", "gls", "clip", "covariance", "ssc"):
        ap.add_argument(f"--{name}")
    for name in ("expectation", "noiseless", "spectra", "chains", "mock"):
        ap.add_argument(f"--{name}")
    ap.add_argument("--model", help="a variation in the recipe's `models`")
    ap.add_argument("--recipe-out", type=Path)
    ap.add_argument("--truths", nargs="+", help="collect: each chain's draw")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--lmax", type=int, help="predict, real space: the band limit")
    ap.add_argument("--cut", default="first")
    ap.add_argument("--space", choices=("harmonic", "real"), default="harmonic")
    ap.add_argument("--families", default="GG,GL,LL")
    a = ap.parse_args(argv)
    survey = Survey.load(a.recipe, a.model, nz=a.nz, survey=a.survey)
    if a.step == "expectation":
        s = sacc_io.load(a.sacc, blind="none")
        held, clip = np.load(a.gls)["field_cl"], dict(np.load(a.clip))
        x = expectation(survey, s, held, clip, a.space)
        np.savez(a.out, seeds=[0], cl=x[None])
    elif a.step == "predict":
        from sp_validation.cloe.covariance import total

        gauss = np.load(a.covariance)["gauss"]
        result = predict(
            survey,
            sacc_io.load(a.sacc, blind="none"),
            a.cut,
            a.families.split(","),
            dict(full=total(a.covariance, a.ssc), gaussian=gauss),
            np.load(a.expectation)["cl"][0],
            np.load(a.noiseless) if a.noiseless else None,
            space=a.space,
            xi_lmax=a.lmax,
        )
        a.out.write_text(json.dumps(result, indent=1))
    elif a.step == "collect":
        if a.truths:
            inputs = [json.loads(Path(t).read_text()) for t in a.truths]
        else:
            inputs = [truths(survey, np.load(a.spectra))] * len(a.files)
        np.savez(a.out, **collect(survey, a.files, inputs))
    elif a.step == "vectors":
        saccs = [sacc_io.load(f, blind="none") for f in a.files]
        clip = dict(np.load(a.clip)) if a.clip else None
        cl = np.load(a.spectra)["cl"]
        held = held_spectra(survey, np.load(a.gls)["field_cl"], clip)
        families = a.families.split(",")
        result = vectors(survey, saccs, cl, held, a.space, a.cut, families)
        a.out.write_text(json.dumps(result, indent=1))
    elif a.step == "draw":
        import yaml

        point, there = draw(survey, np.load(a.noiseless), a.seed)
        a.out.write_text(json.dumps(point, indent=1))
        a.recipe_out.write_text(yaml.safe_dump(there.recipe))
    elif a.step == "joint":
        s = joint(sacc_io.load(a.sacc, blind="none"), np.load(a.mock)["cl"][0])
        sacc_io.save(s, a.out, blind=blinding.NONE)
    else:
        a.out.write_text(json.dumps(score(np.load(a.chains)), indent=1))


if __name__ == "__main__":
    main()
