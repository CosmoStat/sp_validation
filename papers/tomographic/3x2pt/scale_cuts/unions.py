"""Scale cuts, prior effects and the blind for the UNIONS x LSx 3x2pt vector, on
noiseless vectors.

    python unions.py vectors RECIPE --sacc SACC --space real --out vectors.npz
    python unions.py cuts RECIPE --sacc SACC --vectors vectors.npz --out cuts.json
    python unions.py blind RECIPE --sacc SACC --space real --out blind.json
    python unions.py rehearse RECIPE --sacc SACC --space real --out rehearsal.json

``vectors`` evaluates, on every point of the noiseless SACC, the model of the recipe
and its derivatives at the recipe's input point, and what each effect the model
leaves out adds to it (:func:`contaminations`). ``cuts`` measures what they do to
(Omega_m, S8) under each set of scale cuts (:func:`ladder`). ``blind`` fits the
full model to vectors blinded as ``config/blinding/draw.json`` blinds them, at
throwaway hidden points on the edge of its range (:func:`blind_chi2`).
``rehearse`` blinds a noisy mock vector through ``sp_validation.blinding`` with
throwaway blinds and compares what the tests and the fit say before and after
(:func:`rehearse`).

``--bias linear`` is the recipe's model; ``one-loop`` frees a quadratic bias and a
k^2 term per lens bin, with the tidal and third-order biases at their
coevolution values.
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from sp_validation import sacc_io
from sp_validation.cloe.data import STATISTICS
from sp_validation.cloe.probe import build_model
from sp_validation.cloe.survey import Survey
from sp_validation.linear_posterior import (
    LinearModel,
    LinearPosterior,
    gauss_newton,
    prior_box,
    prior_gaussian,
)
from sp_validation.scale_cuts import shifts

HERE = Path(__file__).parent
STATISTIC = {"harmonic": "cl", "real": "xi"}
ALL_SCALES = {
    "harmonic": dict(lens_ell_min=0, lens_k_max={"GG": 99.0, "GL": 99.0}),
    "real": dict(lens_autos_only=True),
}
ONE_LOOP_PRIORS = {
    "b2_{i}": dict(dist="flat", min=-3.0, max=3.0),
    "bk2_{i}": dict(dist="flat", min=-10.0, max=10.0),
}
#: Largest shift allowed, in sigma: 0.3 for a minor effect, 0.5 for a major one
#: (DES Y6, arXiv:2601.14859).
LIMITS = {
    "strong baryons": 0.5,
    "weak baryons": 0.3,
    "nonlinear bias": 0.3,
    "nonlinear bias off coevolution": 0.3,
    "tidal alignment": 0.5,
    "measured magnification": 0.3,
    "source n(z) shape": 0.3,
}


def lazeyras_b2(b1):
    """The quadratic bias of halos of linear bias ``b1`` (Lazeyras et al. 2016)."""
    return 0.412 - 2.143 * b1 + 0.929 * b1**2 + 0.008 * b1**3


class Model:
    """The likelihood of a recipe over every point of its SACC, by its options."""

    def __init__(self, survey, sacc, space, xi_lmax=10000, bias="linear"):
        self.survey, self.sacc, self.space = survey, sacc, space
        self.xi_lmax, self.bias = xi_lmax, bias
        self.priors, self.truth = dict(survey.priors), dict(survey.truth)
        if bias == "one-loop":
            for i in range(survey.n_lens):
                self.priors |= {k.format(i=i): v for k, v in ONE_LOOP_PRIORS.items()}
                self.truth |= {
                    f"b2_{i}": lazeyras_b2(self.truth[f"bias_{i}"]),
                    f"bk2_{i}": 0.0,
                }

    def scales(self, scales=None):
        """The scale cuts ``scales``, or every scale of the vector."""
        survey = self.survey
        every = [[i, j] for i in range(survey.n_lens) for j in range(survey.n_source)]
        cut = dict(families=["GG", "GL", "LL"], **ALL_SCALES[self.space])
        return cut | dict(lens_source_pairs=every) | (scales or {})

    def rows(self, like, scales=None):
        """The SACC rows of the points of ``like``, in its order."""
        kept = np.array(select(self.survey, self.sacc, self.space, self.scales(scales)))
        return kept[like.vector.rows]

    def likelihood(self, names=None, sacc=None, scales=None, **options):
        """A :class:`~sp_validation.cloe.Likelihood` of ``names`` (default the
        priors'), ``options`` replacing the recipe's probe settings."""
        survey = self.survey
        loop = self.bias == "one-loop"
        probe = survey.probe(nonlinear_bias=loop, nlbias_coevolution=loop)
        if self.space == "real":
            probe |= dict(
                statistic="xi", xi_operator="angular", xi_lmax=int(self.xi_lmax)
            )
        probe |= options
        return build_model(
            probe,
            self.scales(scales),
            self.sacc if sacc is None else sacc,
            list(self.priors) if names is None else names,
            dict(m_nu=survey["cosmology"]["m_nu"]),
        )

    def predict(self, extra=None, lnp=None, sacc=None, scales=None, **options):
        """The vector at the input point with ``extra`` parameters replaced or
        added, and optionally another ln P(z, k) or n(z)."""
        point = {n: self.truth[n] for n in self.priors} | (extra or {})
        like = self.likelihood(list(point), sacc, scales, **options)
        point = {n: point[n] for n in like.names}
        get = like.space.getter(like.params(point))
        cls, _ = like.theory.spectra(get, lnp=lnp)
        bands = np.einsum("pbl,pl->pb", like.theory._operators, np.asarray(cls))
        return bands.reshape(-1)[like.theory._selection]


def hydro_lnp(model, like, response):
    """ln P(z, k) of the gravity-only HMCode-2020 at the input point times the
    suppression of each FLAMINGO model in ``response``, held at its last value
    beyond the table."""
    from cloelib.cosmology.cosmopower_jax_traced import TracedNonLinearPerturbations
    from scipy.interpolate import RegularGridInterpolator

    from sp_validation.cloe.theory import _make_background

    theory = like.theory
    get = like.space.getter(like.params({n: model.truth[n] for n in like.names}))
    background = _make_background(theory.cosmology(get), theory.m_nu)
    gravity = TracedNonLinearPerturbations(
        background,
        None,
        theory.z_tab,
        nonlinear_model="mead2020",
        correction_reference={
            k: model.survey.reference[k]
            for k in ("Omega_c", "Omega_b", "h", "n_s", "A_s")
        },
    )
    k = np.asarray(gravity.k) / model.truth["h"]
    zz, kk = np.meshgrid(
        np.clip(gravity.z, response["z"][0], response["z"][-1]),
        np.clip(k, response["k"][0], response["k"][-1]),
        indexing="ij",
    )
    out = {}
    for name in ("fiducial", "strong", "weak"):
        table = RegularGridInterpolator(
            (response["z"], np.log(response["k"])), np.log(response[name])
        )
        ln_s = np.where(k < response["k"][0], 0.0, table((zz, np.log(kk))))
        out[name] = np.asarray(gravity.lnp) + ln_s
    return out


def contaminations(model, realisations=None):
    """What each effect outside the model adds to the noiseless vector.

    - ``strong``/``weak baryons``: FLAMINGO with cluster gas fractions 8 sigma below
      and 2 sigma above the observed (the model has HMCode's one-parameter feedback);
    - ``nonlinear bias``: the one-loop terms of galaxies that follow the halos'
      b2(b1) and coevolution; ``off coevolution`` halves the tidal bias and drops the
      third-order one;
    - ``tidal alignment``: TATT at DES Y3's fiducial amplitudes (arXiv:2105.13548);
    - ``measured magnification``: the slopes measured on LSx;
    - ``source n(z) shape``: the realisation of the source n(z) whose shape, at
      fixed means, changes the vector's chi^2 most.
    """
    truth, lenses = model.truth, range(model.survey.n_lens)
    plain = Model(model.survey, model.sacc, model.space, model.xi_lmax)
    like = model.likelihood()
    base = model.predict()
    out = {}
    response = np.load(HERE / "flamingo_response.npz")
    for name, lnp in hydro_lnp(model, like, response).items():
        out[f"{name} baryons"] = model.predict(lnp=lnp) - base
    b2 = {f"b2_{i}": lazeyras_b2(truth[f"bias_{i}"]) for i in lenses}
    loop = dict(nonlinear_bias=True, nlbias_coevolution=True)
    line = plain.predict()
    full = plain.predict(b2, **loop)
    if model.bias == "linear":
        out["nonlinear bias"] = full - line
    off = {f"bs2_{i}": -2.0 / 7.0 * (truth[f"bias_{i}"] - 1) for i in lenses}
    off |= {f"b3nl_{i}": 0.0 for i in lenses}
    other = plain.predict(b2 | off, **loop)
    out["nonlinear bias off coevolution"] = other - (
        line if model.bias == "linear" else full
    )
    out["tidal alignment"] = (
        model.predict(
            dict(A_IA=0.7, eta_IA=-1.7, A2_IA=-1.36, eta2_IA=-2.5, b_TA=1.0),
            ia_model="TATT",
        )
        - base
    )
    slopes = (0.30651689, 0.29761659, 0.39326796, 0.56439033, 0.80461868)
    out["measured magnification"] = (
        model.predict({f"mag_slope_{i}": s for i, s in enumerate(slopes)}) - base
    )
    if realisations is not None:
        out["source n(z) shape"] = nz_shape(model, like, base, realisations)
    return out


def nz_shape(model, like, base, path, tries=20):
    """The change of the vector for the worst of ``tries`` realisations of the
    source n(z), each shifted to the means of the fiducial."""
    z_file = np.load(path)
    z, draws = z_file["z"], z_file["realisations"]  # (draw, bin, z)
    icov = np.linalg.inv(like.cov)
    worst, size = None, -1.0
    for draw in draws[:: max(1, len(draws) // tries)][:tries]:
        s = model.sacc.copy()
        for i, n in enumerate(draw):
            t = s.tracers[sacc_io.source_name(i)]
            mean = np.trapezoid(t.z * t.nz, t.z) / np.trapezoid(t.nz, t.z)
            shift = mean - np.trapezoid(z * n, z) / np.trapezoid(n, z)
            new = np.interp(np.asarray(t.z) - shift, z, n, left=0.0, right=0.0)
            t.nz = new / np.trapezoid(new, t.z)
        d = model.predict(sacc=s) - base
        if d @ icov @ d > size:
            worst, size = d, d @ icov @ d
    return worst


def ladder(survey, space):
    """Scale cuts to try, by name: the recipe's, then every combination of shear
    and lens cuts."""
    recipe = dict(survey["cuts" if space == "harmonic" else "real_cuts"])
    first = recipe["first"]
    pairs = first["lens_source_pairs"]
    out = {f"recipe {k}": v for k, v in recipe.items()}
    if space == "harmonic":
        shear = [[300, 1600]] + [[20, hi] for hi in (800, 1200, 1600, 2000, 3000)]
        lens = [(0.05, 0.05), (0.08, 0.08), (0.1, 0.1), (0.15, 0.15), (0.2, 0.15)]
        lens += [(0.3, 0.25)]
        for lo, hi in shear:
            for gg, gl in lens:
                out[f"shear {lo}-{hi}, k_max {gg} {gl}"] = dict(
                    shear=[lo, hi],
                    lens_ell_min=20,
                    lens_k_max=dict(GG=gg, GL=gl),
                    lens_source_pairs=pairs,
                )
        return out
    shear = [(2.5, 25), (5, 50), (7, 70), (12, 12), (12, 83), (20, 120)]
    lens = [(4, 4), (6, 6), (8, 6), (8, 8), (12, 8), (12, 12), (16, 12), (20, 20)]
    for plus, minus in shear:
        for gg, gl in lens:
            out[f"xi {plus} {minus}, r_min {gg} {gl}"] = dict(
                xi_plus=[plus, 250.0],
                xi_minus=[minus, 250.0],
                gammat=[2.0, 250.0],
                w=[2.0, 250.0],
                lens_r_min=dict(GG=float(gg), GL=float(gl)),
                lens_autos_only=True,
                lens_source_pairs=pairs,
            )
    return out


def select(survey, sacc, space, scales):
    """The SACC rows a set of scale cuts keeps."""
    return STATISTICS[STATISTIC[space]].select_rows(
        sacc,
        dropped=set(),
        reference=survey.reference,
        **{k: v for k, v in scales.items() if k != "statistic"},
    )


def vectors(model, realisations):
    like = model.likelihood()
    lin = LinearModel.from_likelihood(
        like, model.priors, {n: model.truth[n] for n in like.names}
    )
    extra = contaminations(model, realisations)
    # the likelihood's vector, the prediction used for the effects and the SACC's
    # own noiseless vector are one
    assert np.allclose(model.predict(), lin.model0, rtol=1e-6)
    if model.bias == "linear":
        sigma = np.sqrt(np.diag(like.cov))
        offset = np.abs(lin.model0 - model.sacc.mean[model.rows(like)]) / sigma
        assert offset.max() < 0.05, offset.max()
    return dict(
        names=np.array(lin.names),
        theta0=lin.theta0,
        model0=lin.model0,
        jacobian=lin.jacobian,
        derived_names=np.array(lin.derived_names),
        derived0=lin.derived0,
        derived_jacobian=lin.derived_jacobian,
        cov=like.cov,
        rows=model.rows(like),
        space=model.space,
        bias=model.bias,
        extra_names=np.array(list(extra)),
        extra=np.array(list(extra.values())),
    )


def load_linear(path, model):
    z = np.load(path)
    names = tuple(map(str, z["names"]))
    box = np.array([prior_box(model.priors[n]) for n in names])
    gauss = np.array([prior_gaussian(model.priors[n]) for n in names])
    lin = LinearModel(
        names,
        z["theta0"],
        z["model0"],
        z["jacobian"],
        *box.T,
        *gauss.T,
        tuple(map(str, z["derived_names"])),
        z["derived0"],
        z["derived_jacobian"],
    )
    return lin, z["cov"], z["rows"], dict(zip(map(str, z["extra_names"]), z["extra"]))


def cuts(model, path, samples):
    lin, cov, rows, extra = load_linear(path, model)
    where = {int(r): i for i, r in enumerate(rows)}
    out = {}
    for name, scales in ladder(model.survey, model.space).items():
        keep = [where[r] for r in select(model.survey, model.sacc, model.space, scales)]
        post = LinearPosterior(lin, cov, np.sort(keep))
        out[name] = shifts(post, extra, n=samples)
        base = out[name]["baseline"]
        print(
            f"{name:36s} n={base['points']:4d} s(S8)={base['sigma']['S8']:.4f}",
            f"s(Om)={base['sigma']['Omega_m']:.4f}",
            " ".join(
                f"{k}: {r['marginal']['S8']:+.2f}/{r['box_free']['S8']:+.2f}"
                f"/{r['marginal']['2d']:.2f}"
                for k, r in out[name]["shifts"].items()
            ),
            flush=True,
        )
    return out


def blind_chi2(model, scales, draw):
    """The best-fit chi^2 of a noiseless vector blinded at the largest S8 shifts of
    ``draw``, clustering held fixed or shifted with the rest."""
    import jax

    from sp_validation.blinding import hold_clustering

    reference, setting = draw["reference"], draw["draw"]
    step = setting["radius"] * np.sqrt(np.array(setting["covariance"])[0, 0])
    like = model.likelihood(scales=scales)
    truth = like.model(like.params({n: model.truth[n] for n in like.names}))
    shifted = Model(model.survey, model.sacc, model.space, model.xi_lmax)
    names = [n for n in reference if n != "m_nu"]

    def theory(point):
        shifted.priors, shifted.truth = dict.fromkeys(names), point
        return shifted.predict(scales=scales)

    clustering = np.array(
        [k.startswith((sacc_io.CL_GG, sacc_io.W_THETA)) for k, _ in like.labels]
    )
    at_reference, out = theory(reference), {}
    for sign in (-1, 1):
        hidden = dict(reference, S8=reference["S8"] + sign * step)
        held = theory(hold_clustering(hidden, reference)) - at_reference
        for name, shift in {
            "every probe shifted": theory(hidden) - at_reference,
            "clustering fixed": np.where(clustering, 0.0, held),
        }.items():
            fit = copy.copy(like)
            fit.data = np.asarray(truth) + shift
            fit._jit_chi2 = jax.jit(fit._chi2_with_status)
            best, chi2 = gauss_newton(
                fit, model.priors, {n: model.truth[n] for n in like.names}
            )
            derived = np.asarray(fit.derived(fit.params(best)))
            at_truth = np.asarray(fit.derived(fit.params(model.truth)))
            r = np.asarray(fit.model(fit.params(best))) - fit.data
            out[f"S8 {sign * step:+.4f}, {name}"] = {
                "chi2": chi2,
                "chi2 data": float(r @ fit.icov @ r),
                "chi2 clustering alone": float(
                    r[clustering]
                    @ np.linalg.solve(
                        fit.cov[np.ix_(clustering, clustering)], r[clustering]
                    )
                ),
                "points": len(r),
                "S8 found - put in": float(derived[1] - at_truth[1] - sign * step),
                "Omega_m found - input": float(derived[2] - at_truth[2]),
                "best fit": best,
            }
            print(
                f"S8 {sign * step:+.4f}, {name}:",
                {
                    k: round(v, 4)
                    for k, v in out[f"S8 {sign * step:+.4f}, {name}"].items()
                    if k != "best fit"
                },
                flush=True,
            )
    return out


def rehearse(model, scales, blinds=4):
    """A noisy mock vector sealed under ``blinds`` throwaway blinds: Delta_PPD of
    every test before and after, and the S8 the full model's best fit moves by,
    less the hidden shift."""
    import tempfile

    import jax

    from sp_validation import blinding
    from sp_validation.consistency import linear_tests, splits

    like = model.likelihood(scales=scales)
    start = {n: model.truth[n] for n in like.names}
    lin = LinearModel.from_likelihood(like, model.priors, start)
    rows = model.rows(like, scales)
    pairs = [tuple(k.split(":")[1].split("x")) for k, _ in like.labels]
    family = ["".join(sorted(t[0] for t in p)) for p in pairs]
    tag = "ell" if model.space == "harmonic" else "theta"
    scale = np.array([model.sacc.data[r].tags[tag] for r in rows])
    if tag == "ell":
        scale = 1 / scale  # splits() calls the lower half small scales
    tests = splits(family, pairs, scale)

    mock = model.sacc.copy()
    noise = np.random.default_rng(11).multivariate_normal(
        np.zeros(len(mock.mean)), mock.covariance.dense, method="cholesky"
    )
    for point, n in zip(mock.data, noise):
        point.value += float(n)

    def judge(s):
        data = s.mean[rows]
        fit = copy.copy(like)
        fit.data = data
        fit._jit_chi2 = jax.jit(fit._chi2_with_status)
        best, chi2 = gauss_newton(fit, model.priors, start)
        derived = np.asarray(fit.derived(fit.params(best)))
        tested = linear_tests(lin, like.cov, data, tests, n=4000, n_draw=10000)
        scores = {k: v["delta_ppd"] for k, v in tested.items()}
        return scores, derived, chi2

    plain, at_plain, chi2_plain = judge(mock)
    out = {"unblinded": {"delta_ppd": plain, "chi2": chi2_plain}, "blinded": []}
    with tempfile.TemporaryDirectory() as registry:
        for i in range(blinds):
            blind = blinding.init(f"rehearsal-{i}", {"paths": {"blinds": registry}})
            record = blind.record()
            put_in = blinding.hidden(record)["S8"] - record["reference"]["S8"]
            scores, at_blind, chi2 = judge(sacc_io.seal(mock, blind))
            out["blinded"].append(
                {
                    "hidden shift of S8": put_in,
                    "S8 found - hidden": float(at_blind[1] - at_plain[1] - put_in),
                    "Omega_m moved": float(at_blind[2] - at_plain[2]),
                    "chi2 change": chi2 - chi2_plain,
                    "delta_ppd": scores,
                    "largest change of a delta_ppd": max(
                        abs(scores[k] - plain[k]) for k in plain
                    ),
                }
            )
            print(
                {
                    k: round(v, 4)
                    for k, v in out["blinded"][-1].items()
                    if k != "delta_ppd"
                },
                flush=True,
            )
    print("unblinded", {k: round(v, 4) for k, v in plain.items()}, flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("vectors", "cuts", "blind", "rehearse"))
    p.add_argument("recipe")
    p.add_argument("--sacc", required=True)
    p.add_argument("--space", choices=tuple(STATISTIC), required=True)
    p.add_argument("--bias", choices=("linear", "one-loop"), default="linear")
    p.add_argument("--xi-lmax", type=int, default=10000)
    p.add_argument(
        "--realisations", help="npz of z and realisations (draw, source bin, z)"
    )
    p.add_argument("--vectors")
    p.add_argument("--samples", type=int, default=40000)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    model = Model(
        Survey.load(a.recipe),
        sacc_io.load(a.sacc, blind="none"),
        a.space,
        a.xi_lmax,
        a.bias,
    )
    if a.step == "vectors":
        np.savez(a.out, **vectors(model, a.realisations))
        return
    if a.step == "cuts":
        out = cuts(model, a.vectors, a.samples)
    elif a.step == "rehearse":
        key = "cuts" if a.space == "harmonic" else "real_cuts"
        out = rehearse(model, model.survey[key]["first"])
    else:
        from sp_validation.blinding import DRAW

        key = "cuts" if a.space == "harmonic" else "real_cuts"
        draw, out = json.loads(DRAW.read_text()), {}
        for name in ("first", "aggressive"):
            print(name, flush=True)
            out[name] = blind_chi2(model, model.survey[key][name], draw)
    a.out.write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
