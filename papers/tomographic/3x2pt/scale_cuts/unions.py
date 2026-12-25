"""Scale cuts, prior effects and the blind for the UNIONS x LSx 3x2pt vector, on
noiseless vectors.

    python unions.py vectors RECIPE --sacc SACC --space real --out vectors.npz
    python unions.py cuts RECIPE --sacc SACC --vectors vectors.npz --out cuts.json
    python unions.py blind RECIPE --sacc SACC --space real --out blind.json
    python unions.py halos RECIPE --sacc SACC --space real --out halos.json
    python unions.py rehearse RECIPE --sacc SACC --space real --out rehearsal.json
    python unions.py read RECIPE --sacc SACC --blind unions --space real --out read.json
    python unions.py chain RECIPE --sacc SACC --space real --effect halos --out DIR/chain.json

``vectors`` evaluates, on every point of the noiseless SACC, the model of the recipe
and its derivatives at the recipe's input point, and what each effect the model
leaves out adds to it (:func:`contaminations`). ``cuts`` measures what they do to
(Omega_m, S8) under each set of scale cuts (:func:`ladder`). ``halos`` fits the full
model to galaxies placed in halos, whose pairs inside one halo are outside the bias
expansion the model uses (:func:`halo_fits`). ``blind`` fits the
full model to vectors blinded at the edges of what the survey's blind can draw, with
galaxy clustering as measured or shifted with the rest (:func:`blind_fits`), and
measures what the vector itself says of the hidden point (:func:`blind_seen`).
``rehearse`` seals a noisy mock vector through ``sp_validation.blinding`` with
throwaway blinds at those points and compares what the tests and the fit say before
and after (:func:`rehearse`). ``read`` judges a measured vector, under the blind it
declares: goodness of fit, consistency tests and parameters against their priors
(:func:`read`). ``chain`` samples the full posterior of a noiseless vector, the
model's own or one with an effect added, or of the SACC's own with noise
(``--noise``), blinded or not (``--hidden``), and gives the offset of the means from the
input (:func:`chain`): what a linearised posterior cannot show, the volume of the
priors included.

``--model data`` is the recipe's model for the real sky (``Survey.model("data")``:
redshift-space distortions, TATT alignments, linear bias with its small-scale
constants marginalised), ``data_one_loop`` the same with one-loop bias,
``data_alignment_per_bin`` with an alignment amplitude per source bin, and ``mocks``
the recipe's model for the mocks.
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from sp_validation import blinding, sacc_io
from sp_validation.cloe.data import STATISTICS
from sp_validation.cloe.operators import DEFAULT_REALSPACE_LMAX
from sp_validation.cloe.priors import prior_box, prior_gaussian
from sp_validation.cloe.probe import build_model
from sp_validation.cloe.survey import Survey
from sp_validation.cloe.theory import halo_b2
from sp_validation.linear_posterior import (
    LinearModel,
    LinearPosterior,
    gauss_newton,
    marginalised,
)
from sp_validation.scale_cuts import bmode_contaminations, choose, passes, shifts

HERE = Path(__file__).parent
STATISTIC = {"harmonic": "cl", "real": "xi"}
ALL_SCALES = {
    "harmonic": dict(lens_ell_min=0, lens_k_max={"GG": 99.0, "GL": 99.0}),
    "real": dict(lens_autos_only=True),
}
#: Largest shift of the posterior mean allowed, in sigma: 0.3 for a minor effect, 0.5
#: for a major one (DES Y6, arXiv:2601.14859, which counts extreme baryons and galaxy
#: bias as major in its LCDM 3x2pt).
LIMITS = {
    "fiducial baryons": 0.3,
    "strong baryons": 0.5,
    "weak baryons": 0.5,
    "flamingo_fgas_m4sigma": 0.3,
    "flamingo_jet": 0.5,
    "flamingo_jet_fgas_m4sigma": 0.5,
    "flamingo_mstar_m1sigma": 0.3,
    "owls_agn": 0.5,
    "bahamas_7p8": 0.3,
    "bahamas_8p0": 0.5,
    "schneider26_ksz": 0.5,
    "schneider26_xray": 0.5,
    "schneider26_const_bfc": 0.5,
    "nonlinear bias": 0.5,
    "nonlinear bias, b2 0.5 higher": 0.5,
    "nonlinear bias, b2 0.5 lower": 0.5,
    "nonlinear bias off coevolution": 0.3,
    "galaxies in halos": 0.5,
    "galaxies in halos, more satellites": 0.5,
    "joint fiducial": 0.3,
    "joint strong baryons + nlbias": 0.5,
    "joint strong baryons + halos": 0.5,
    "joint schneider26 + halos": 0.5,
    "joint jet + halos": 0.5,
    "alignment without density weighting": 0.3,
    "measured magnification": 0.3,
    "source n(z) shape": 0.3,
    "bmode_E": 0.3,
    "bmode_E_h1": 0.3,
}
#: Display names for the three default FLAMINGO keys in ``flamingo_response.npz``.
_BARYON_DISPLAY_NAMES = {
    "fiducial": "fiducial baryons",
    "strong": "strong baryons",
    "weak": "weak baryons",
}
#: Largest chi^2 an effect may leave after the refit: a fifth of the scatter of the
#: chi^2 of 300 points.
CHI2_LEFT = 5.0


class Model:
    """The likelihood of a recipe over every point of its SACC, by its options."""

    def __init__(
        self,
        survey,
        sacc,
        space,
        xi_lmax=None,
        kind="data",
        baryon_prior="uninformative",
        free=None,
        truth=None,
    ):
        if kind != "mocks":
            survey = survey.model(kind)
        self.survey, self.sacc, self.space = survey, sacc, space
        if xi_lmax is None:  # the mocks hold no power above the recipe's limit
            xi_lmax = survey.real_lmax if kind == "mocks" else DEFAULT_REALSPACE_LMAX
        self.xi_lmax, self.kind = xi_lmax, kind
        self.priors = dict(survey.priors_with_baryon(baryon_prior))
        self.priors |= free or {}
        self.truth = dict(survey.fixed) | dict(survey.point)
        for i in range(survey.n_lens):
            above = self.truth.setdefault(f"db2_{i}", 0.0)
            self.truth[f"b2_{i}"] = halo_b2(self.truth[f"bias_{i}"]) + above
        for name in self.priors:
            self.truth.setdefault(name, 0.0)
        self.truth |= truth or {}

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

    def likelihood(self, sacc=None, scales=None, extra=(), **options):
        """A :class:`~sp_validation.cloe.Likelihood` of the priors' parameters and
        ``extra`` ones, ``options`` replacing the recipe's probe settings."""
        names = list(dict.fromkeys([*self.priors, *extra]))
        return build_model(
            self.probe(**options),
            self.scales(scales),
            self.sacc if sacc is None else sacc,
            names,
            self.fixed(names),
        )

    def fixed(self, names):
        return {n: v for n, v in self.survey.fixed.items() if n not in names}

    def probe(self, **options):
        """The probe settings of the likelihood, ``options`` replacing them."""
        probe = self.survey.probe()
        if self.space == "real":
            probe |= dict(
                statistic="xi", xi_operator="angular", xi_lmax=int(self.xi_lmax)
            )
        return probe | options

    def start(self, like):
        """The input point, for the parameters ``like`` samples."""
        return {n: self.truth[n] for n in like.names}

    def predict(self, extra=None, lnp=None, sacc=None, scales=None, **options):
        """The vector at the input point with ``extra`` parameters replaced or
        added, and optionally another ln P(z, k) or n(z)."""
        extra = extra or {}
        like = self.likelihood(sacc, scales, tuple(extra), **options)
        point = {n: extra[n] if n in extra else self.truth[n] for n in like.names}
        get = like.space.getter(like.params(point))
        cls, _ = like.theory.spectra(get, lnp=lnp)
        bands = np.einsum("pbl,pl->pb", like.theory._operators, np.asarray(cls))
        return bands.reshape(-1)[like.theory._selection]


def matter_power(model, like):
    """The matter power of ``like`` at the input point, with the N-body correction
    where the model has it."""
    get = like.space.getter(like.params(model.start(like)))
    power = like.theory._make_perturbations(like.theory.cosmology(get))
    return power.with_nbody_power(0.0) if like.vector.nbody_power else power


def hydro_lnp(model, response, models=None):
    """ln P(z, k) of the model's gravity-only power at the input point times the
    suppression of each hydro/baryonification model in ``response``, held at its
    last value beyond the table.

    Passing any returned ``lnp`` to ``model.predict(lnp=...)`` applies the
    baryonic suppression consistently across total matter (``LL``) and cold
    matter + baryons (``GL``, ``GG``) via ``CloeTheory.spectra``.
    """
    from scipy.interpolate import RegularGridInterpolator

    gravity = matter_power(
        model, model.likelihood(engine="camb_mead2020", galaxies_trace="matter")
    )
    k = np.asarray(gravity.k) / model.truth["h"]
    zz, kk = np.meshgrid(
        np.clip(gravity.z, response["z"][0], response["z"][-1]),
        np.clip(k, response["k"][0], response["k"][-1]),
        indexing="ij",
    )
    if models is None:
        if "model_names" in response:
            models = [str(n) for n in response["model_names"]]
        else:
            models = ("fiducial", "strong", "weak")
    out = {}
    for name in models:
        table = RegularGridInterpolator(
            (response["z"], np.log(response["k"])), np.log(response[name])
        )
        ln_s = np.where(k < response["k"][0], 0.0, table((zz, np.log(kk))))
        out[name] = np.asarray(gravity.lnp) + ln_s
    return out


def contaminations(model, realisations=None, *, baryon_models=None):
    """What each effect outside the model adds to the noiseless vector.

    Includes the full multi-simulation baryonic suite in ``flamingo_response.npz``
    (FLAMINGO thermal/jet/stellar variants, OWLS-AGN, BAHAMAS 7.8/8.0, cosmo-OWLS
    8.5, and Schneider et al. 2026 redshift-growing feedback) applied across all
    three probes (``LL``, ``GL``, ``GG``), one-loop nonlinear galaxy bias, halo
    1-halo galaxy pairs, joint baryons + nonlinear-bias/halo combinations,
    intrinsic-alignment density weighting, magnification slopes, source n(z)
    shape, and B-mode E counterparts.
    """
    truth, lenses = model.truth, range(model.survey.n_lens)
    like = model.likelihood()
    base = model.predict()
    out = {}
    response = np.load(HERE / "flamingo_response.npz")
    lnps = hydro_lnp(model, response, models=baryon_models)
    for name, lnp in lnps.items():
        label = _BARYON_DISPLAY_NAMES.get(name, name)
        out[label] = model.predict(lnp=lnp) - base
    b2 = {f"b2_{i}": truth[f"b2_{i}"] for i in lenses}
    loop = dict(nonlinear_bias=True, nlbias_coevolution=True)
    if not model.probe().get("nonlinear_bias"):
        out["nonlinear bias"] = model.predict(b2, **loop) - base
        for name, step in (("higher", 0.5), ("lower", -0.5)):
            moved = {n: v + step for n, v in b2.items()}
            out[f"nonlinear bias, b2 0.5 {name}"] = model.predict(moved, **loop) - base
        for name, satellites in (("", 1.3), (", more satellites", 1.0)):
            out[f"galaxies in halos{name}"] = halo_vector(model, satellites)[0] - base
        # Joint realistic contaminants: baryons + nonlinear galaxy bias / halos
        # simultaneously across all three probes.
        if "fiducial" in lnps:
            out["joint fiducial"] = (
                model.predict(b2, lnp=lnps["fiducial"], **loop) - base
            )
        if "strong" in lnps:
            lower = {n: v - 0.5 for n, v in b2.items()}
            out["joint strong baryons + nlbias"] = (
                model.predict(lower, lnp=lnps["strong"], **loop) - base
            )
            out["joint strong baryons + halos"] = (
                out["strong baryons"] + out["galaxies in halos, more satellites"]
            )
        if "schneider26_ksz" in lnps:
            out["joint schneider26 + halos"] = (
                out["schneider26_ksz"] + out["galaxies in halos, more satellites"]
            )
        if "flamingo_jet_fgas_m4sigma" in lnps:
            out["joint jet + halos"] = (
                out["flamingo_jet_fgas_m4sigma"]
                + out["galaxies in halos, more satellites"]
            )
    off = {f"bs2_{i}": -2.0 / 7.0 * (truth[f"bias_{i}"] - 1) for i in lenses}
    off |= {f"b3nl_{i}": 0.0 for i in lenses}
    out["nonlinear bias off coevolution"] = model.predict(b2 | off, **loop) - base
    if model.kind != "mocks" and "b_TA" not in model.priors:
        out["alignment without density weighting"] = (
            model.predict(dict(b_TA=0.0)) - base
        )
    slopes = (0.30651689, 0.29761659, 0.39326796, 0.56439033, 0.80461868)
    out["measured magnification"] = (
        model.predict({f"mag_slope_{i}": s for i, s in enumerate(slopes)}) - base
    )
    if realisations is not None:
        out["source n(z) shape"] = nz_shape(model, like, base, realisations)
    out.update(bmode_contaminations(like, ("bmode_E", "bmode_E_h1")))
    return out


def nz_shape(model, like, base, path, tries=20):
    """The change of the vector for the worst of ``tries`` realisations of the
    source n(z), each shifted to the means of the fiducial."""
    z_file = np.load(path)
    z, draws = z_file["z"], z_file["realisations"]  # (draw, bin, z)
    icov = like.icov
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
        lens += [(0.2, 0.2), (0.2, 0.3), (0.3, 0.25), (0.3, 0.3)]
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
    lens = [(4, 4), (6, 6), (8, 6), (8, 8), (12, 12), (16, 12), (20, 20)]
    lens += [(12, 4), (12, 6), (12, 8)]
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
    lin = LinearModel.from_likelihood(like, model.priors, model.start(like))
    extra = contaminations(model, realisations)
    # the prediction used for the effects is the likelihood's and, for the mocks'
    # model, the SACC's own noiseless vector
    sigma = np.sqrt(np.diag(like.cov))
    assert np.max(np.abs(model.predict() - lin.model0) / sigma) < 1e-3
    if model.kind == "mocks":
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
        kind=model.kind,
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
    extra = dict(zip(map(str, z["extra_names"]), z["extra"]))
    like = model.likelihood()
    assert np.array_equal(z["rows"], model.rows(like))
    return lin, z["cov"], z["rows"], marginalised(like.vector), extra


def cuts(model, path, samples, near=None):
    """:func:`shifts` under every cut of :func:`ladder`, and the cut the limits choose.
    ``near`` sets the lens cuts at that quantile of each lens bin's distance in place of
    its mean."""
    lin, cov, rows, templates, extra = load_linear(path, model)
    where = {int(r): i for i, r in enumerate(rows)}
    out = {}
    for name, scales in ladder(model.survey, model.space).items():
        if near is not None:
            scales = scales | dict(lens_distance_quantile=near)
        keep = [where[r] for r in select(model.survey, model.sacc, model.space, scales)]
        post = LinearPosterior(lin, cov, np.sort(keep), templates)
        out[name] = shifts(post, extra, n=samples)
        base = out[name]["baseline"]
        print(
            f"{name:36s} n={base['points']:4d} s(S8)={base['sigma']['S8']:.4f}",
            f"s(Om)={base['sigma']['Omega_m']:.4f}",
            " ".join(
                f"{k}: {r['marginal']['S8']:+.2f}/{r['box_free']['S8']:+.2f}"
                f"/{r['marginal']['2d']:.2f}/{r['chi2_refit']:.1f}"
                for k, r in out[name]["shifts"].items()
            ),
            flush=True,
        )
    for scale in (1.0, 0.6):  # the limits, and 0.3 sigma for the major effects too
        limits = {n: v if v == 0.3 else scale * v for n, v in LIMITS.items()}
        gated = {
            n: {
                "baseline": r["baseline"],
                "shifts": {k: v for k, v in r["shifts"].items() if k in limits},
            }
            for n, r in out.items()
        }
        best = choose(gated, limits, metrics=("marginal",), chi2=CHI2_LEFT)
        ok = [
            n
            for n, r in gated.items()
            if n.startswith("recipe")
            and passes(r, limits, metrics=("marginal",), chi2=CHI2_LEFT)
        ]
        print(f"major effects under {0.5 * scale}: {best}; recipe cuts that pass: {ok}")
    return out


#: How far the shear analysis's blind can move the hidden (S8, Omega_m).
ENVELOPE = {"S8": 0.075, "Omega_m": 0.1}


def hidden_points():
    """The offsets in S8 and Omega_m at the corners and side middles of
    :data:`ENVELOPE`."""
    steps = [(i, j) for i in (-1, 1) for j in (-1, 1)]
    steps += [(-1, 0), (1, 0), (0, -1), (0, 1)]
    return [(i * ENVELOPE["S8"], j * ENVELOPE["Omega_m"]) for i, j in steps]


class Shift:
    """What the blind adds to the points of ``like`` for a hidden point, by the theory
    that conceals (:func:`sp_validation.blinding.joint`)."""

    def __init__(self, model, like, scales):
        self.sacc, self.rows = model.sacc, model.rows(like, scales)
        self.at_fiducial = blinding.joint(blinding.fiducial(), self.sacc)

    def __call__(self, ds8, dom):
        hidden = dict(blinding.fiducial())
        hidden["S8"] += ds8
        hidden["Omega_m"] += dom
        return (blinding.joint(hidden, self.sacc) - self.at_fiducial)[self.rows]


class OwnShift:
    """The change of the fitted model itself from its input to the hidden point: a
    blind that a fit can follow exactly, against which :class:`Shift` is judged."""

    def __init__(self, model, like):
        import jax

        self.like, self.start = like, model.start(like)
        self.fixed = model.truth
        self.vector, self.derived = jax.jit(like.model), jax.jit(like.derived)

    def point(self, ds8, dom):
        """The input point with S8 and Omega_m moved at fixed h and baryon density."""
        values = dict(self.start)
        s8 = float(self.derived(self.like.params(values))[QUOTED["S8"]])
        values["omch2"] += dom * self.fixed["h"] ** 2
        now = float(self.derived(self.like.params(values))[QUOTED["S8"]])
        values["logA"] += 2 * np.log((s8 + ds8) / now)
        return values

    def __call__(self, ds8, dom):
        at = [self.like.params(v) for v in (self.point(ds8, dom), self.start)]
        return np.asarray(self.vector(at[0])) - np.asarray(self.vector(at[1]))


def spread(like, lin, data, n=20000):
    """The posterior mean and width of S8 and Omega_m given ``data``, the model
    linearised in ``lin`` and the prior box kept, and the parameters whose mean lies
    within a tenth of the box of one of its walls."""
    import jax

    post = LinearPosterior(lin, like.cov, templates=marginalised(like.vector))
    draws = post.sample(data, n, 0)
    derived = jax.jit(jax.vmap(like.derived))
    d = np.concatenate([derived(x) for x in np.array_split(draws, n // 1000)])
    out = {k: [float(d[:, i].mean()), float(d[:, i].std())] for k, i in QUOTED.items()}
    place = (draws.mean(0) - lin.lo) / (lin.hi - lin.lo)
    out["near a wall"] = {
        k: float(f)
        for k, f in zip(lin.names, place)
        if np.isfinite(f) and not 0.1 < f < 0.9
    }
    return out


#: The parameters compared with the hidden point, by their place in ``derived``.
QUOTED = {"S8": 1, "Omega_m": 2}


def families(like):
    """The probe of each point (``LL``, ``GL``, ``GG``) and its tracers."""
    pairs = [tuple(k.split(":")[1].split("x")) for k, _ in like.labels]
    return ["".join(sorted(t[0] for t in p)) for p in pairs], pairs


def blind_fits(model, scales, noisy=0, processes=1, points=None, own=False):
    """The best fit to a noiseless vector blinded at each of :func:`hidden_points`: how
    far S8 and Omega_m land from the hidden point and the chi^2 left, and how far the
    posterior means move from those of the clean vector, less the hidden offset.
    ``own`` shifts by the fitted model's theory in place of the blind's.

    ``noisy`` vectors also go through every consistency
    test, each beside the vector of the same noise that the best fit would have made:
    ``alarm`` is the fraction scored below 0.01, blinded and clean."""
    import jax

    from sp_validation.consistency import clean_tests, splits

    like = model.likelihood(scales=scales)
    start = model.start(like)
    truth = np.asarray(like.model(like.params(start)))
    derived = np.asarray(like.derived(like.params(start)))
    shift = OwnShift(model, like) if own else Shift(model, like, scales)
    lin = LinearModel.from_likelihood(like, model.priors, start)
    clean = spread(like, lin, truth)
    print("clean:", clean, flush=True)
    tests = splits(*families(like))
    out = {"clean": clean}
    for ds8, dom in points or hidden_points():
        fit = copy.copy(like)
        fit.data = truth + shift(ds8, dom)
        fit._jit_chi2 = jax.jit(fit._chi2_with_status)
        best, chi2 = gauss_newton(fit, model.priors, start)
        found = np.asarray(fit.derived(fit.params(best))) - derived
        r = np.asarray(fit.model(fit.params(best))) - fit.data
        name = f"S8 {ds8:+.3f}, Omega_m {dom:+.3f}"
        got = {
            "chi2": chi2,
            "chi2 data": float(r @ fit.icov @ r),
            "points": len(r),
            "S8 found - hidden": float(found[1] - ds8),
            "Omega_m found - hidden": float(found[2] - dom),
        }
        lin = LinearModel.from_likelihood(fit, model.priors, best)
        got["posterior"] = spread(fit, lin, fit.data)
        for k, hidden in (("S8", ds8), ("Omega_m", dom)):
            moved = got["posterior"][k][0] - clean[k][0]
            got[f"{k} mean moved - hidden"] = moved - hidden
        print(f"{name}:", json.dumps(got), flush=True)
        if noisy:
            got["alarm"] = {}
            for kind, extra in (("clean", 0.0), ("blinded", -r)):
                scores = clean_tests(
                    lin,
                    like.cov,
                    np.tile(lin.theta0, (noisy, 1)),
                    tests,
                    offset=extra,
                    processes=processes,
                    templates=marginalised(like.vector),
                )
                got["alarm"][kind] = {
                    k: [
                        float(np.mean(v["delta_ppd"] < 0.01)),
                        float(np.mean(v["delta_ppd"])),
                    ]
                    for k, v in scores.items()
                }
            print(json.dumps(got["alarm"]), flush=True)
        out[name] = got | {"best fit": best}
    return out


def halo_ratios(survey, z, k, satellites):
    """``ln[P_gg / (b^2 P_mm)]`` and ``ln[P_gm / (b P_mm)]`` over ``(z, k)`` (k in
    1/Mpc) of each lens bin's galaxies in the halo model, ``b`` being their bias on
    large scales. The occupation is Zheng et al. (2005)'s with scatter 0.4 dex and
    slope 1; the halo mass where a central appears is set by the bin's bias, and
    ``satellites`` is log10 of the mass that hosts one satellite over it. Lower values
    put more pairs inside halos."""
    import pyccl as ccl
    from scipy.optimize import brentq

    c = survey["cosmology"]
    cosmo = ccl.Cosmology(
        Omega_c=c["omch2"] / c["h"] ** 2,
        Omega_b=c["ombh2"] / c["h"] ** 2,
        h=c["h"],
        n_s=c["n_s"],
        A_s=1e-10 * np.exp(c["logA"]),
        m_nu=c["m_nu"],
    )
    mass_def = ccl.halos.MassDef200m
    mass_function = ccl.halos.MassFuncTinker10(mass_def=mass_def)
    halo_bias = ccl.halos.HaloBiasTinker10(mass_def=mass_def)
    concentration = ccl.halos.ConcentrationDuffy08(mass_def=mass_def)
    halo_model = ccl.halos.HMCalculator(
        mass_function=mass_function, halo_bias=halo_bias, mass_def=mass_def
    )
    matter = ccl.halos.HaloProfileNFW(mass_def=mass_def, concentration=concentration)
    keep = (z <= 1.5) & (z >= 0)
    order = np.argsort(-z[keep])
    a = 1 / (1 + z[keep][order])

    def galaxies(log_m):
        return ccl.halos.HaloProfileHOD(
            mass_def=mass_def,
            concentration=concentration,
            log10Mmin_0=log_m,
            log10M0_0=log_m,
            log10M1_0=log_m + satellites,
            siglnM_0=0.4 * np.log(10),
            alpha_0=1.0,
        )

    def large_scale(profile, at):
        return ccl.halos.halomod_bias_1pt(cosmo, halo_model, 1e-4, at, profile)

    def damped(at):  # mass conservation: no one-halo power of matter at low k
        return 0.01

    pairs = ccl.halos.Profile2ptHOD()
    p_mm = ccl.halos.halomod_power_spectrum(
        cosmo, halo_model, k, a, matter, suppress_1h=damped
    )
    out = []
    for i, b in enumerate(survey["lenses"]["bias"]):
        nz = next(n for f, n in survey.nz.items() if survey.label(f) == f"G{i}")
        at = 1 / (1 + np.average(survey.z, weights=nz))
        log_m = brentq(lambda m: large_scale(galaxies(m), at) - b, 8.5, 14.5)
        profile = galaxies(log_m)
        scale = np.atleast_1d(large_scale(profile, a))[:, None]
        p_gm = ccl.halos.halomod_power_spectrum(
            cosmo, halo_model, k, a, profile, prof2=matter, suppress_1h=damped
        )
        p_gg = ccl.halos.halomod_power_spectrum(
            cosmo, halo_model, k, a, profile, prof_2pt=pairs
        )
        pair = {}
        for name, x in (("GG", p_gg / scale**2 / p_mm), ("GL", p_gm / scale / p_mm)):
            full = np.zeros((len(z), len(k)))
            at_z = np.empty_like(x)
            at_z[order] = np.log(x)
            full[keep] = at_z
            full[~keep] = at_z[np.argmax(z[keep])]
            pair[name] = full
        out.append(pair)
        print(f"lens bin {i}: b = {b}, log10 Mmin = {log_m:.2f}", flush=True)
    return out


def halo_vector(model, satellites):
    """The noiseless vector of ``model``, a linear-bias one, with each lens bin's
    clustering and lensing given the scale dependence of :func:`halo_ratios`, plus the
    one-loop bias (the input's b2, coevolution), which the halo model leaves out."""
    like = model.likelihood()
    power = matter_power(model, like)
    ratios = halo_ratios(
        model.survey, np.asarray(power.z), np.asarray(power.k), satellites
    )
    tracers = [k.split(":")[1].split("x") for k, _ in like.labels]
    b2 = {n: v for n, v in model.truth.items() if n.startswith("b2_")}
    base = model.predict()
    out = model.predict(b2, nonlinear_bias=True, nlbias_coevolution=True)
    for i, pair in enumerate(ratios):
        for family, ratio in pair.items():
            new = model.predict(lnp=np.asarray(power.lnp) + ratio)
            for j, t in enumerate(tracers):
                if f"G{i}" in t and "".join(sorted(x[0] for x in t)) == family:
                    out[j] += new[j] - base[j]
    return out, model.rows(like)


def halo_fits(model, linear, satellites=(1.3, 1.0)):
    """The best fit of the full ``model`` to :func:`halo_vector`, over cuts that reach
    smaller scales one after another: S8 and Omega_m less the input in units of the
    posterior's width there, and the chi^2 left."""
    import jax

    harmonic = model.space == "harmonic"
    first = model.survey["cuts" if harmonic else "real_cuts"]["first"]
    key, steps = (
        ("lens_k_max", [(0.1, 0.1), (0.15, 0.15), (0.2, 0.15), (0.2, 0.2), (0.3, 0.3)])
        if harmonic
        else ("lens_r_min", [(12, 12), (8, 8), (8, 6), (6, 6), (4, 4)])
    )
    out = {}
    for ratio in satellites:
        vector, rows = halo_vector(linear, ratio)
        where = {int(r): i for i, r in enumerate(rows)}
        for gg, gl in steps:
            cut = first | {key: dict(GG=float(gg), GL=float(gl))}
            fit = model.likelihood(scales=cut)
            fit.data = vector[[where[int(r)] for r in model.rows(fit, cut)]]
            fit._jit_chi2 = jax.jit(fit._chi2_with_status)
            start = model.start(fit)
            truth = np.asarray(fit.derived(fit.params(start)))
            best, chi2 = gauss_newton(fit, model.priors, start)
            lin = LinearModel.from_likelihood(fit, model.priors, best)
            post = LinearPosterior(lin, fit.cov, templates=marginalised(fit.vector))
            sd = lin.derived(post.sample(fit.data, 10000, 0)).std(0)
            shift = (np.asarray(fit.derived(fit.params(best))) - truth) / sd
            name = f"satellites {ratio}, {key} {gg} {gl}"
            out[name] = {
                "S8": float(shift[1]),
                "Omega_m": float(shift[2]),
                "sigma": dict(S8=float(sd[1]), Omega_m=float(sd[2])),
                "chi2": chi2,
                "points": len(fit.data),
                "best fit": best,
            }
            print(
                f"{name:40s} n={len(fit.data):4d} S8 {shift[1]:+.2f} Omega_m",
                f"{shift[2]:+.2f} chi2 {chi2:.2f} s(S8) {sd[1]:.4f}",
                flush=True,
            )
    return out


def points(model, like, scales):
    """The probe, the tracers and the angle or multipole of each point of ``like``."""
    tag = "ell" if model.space == "harmonic" else "theta"
    rows = model.rows(like, scales)
    return *families(like), np.array([model.sacc.data[r].tags[tag] for r in rows])


def minima(model, like, data, starts=(0.0, -ENVELOPE["Omega_m"], ENVELOPE["Omega_m"])):
    """The full model's best fits to ``data`` from the input point and from Omega_m
    moved by each of ``starts``: ``(parameters, chi^2, derived)`` of each that ends
    elsewhere, the lowest chi^2 first. In harmonic space noise can leave two, far apart
    in Omega_m, with nearly the same chi^2."""
    import jax

    fit = copy.copy(like)
    fit.data = data
    fit._jit_chi2 = jax.jit(fit._chi2_with_status)
    move, found = OwnShift(model, like), []
    for dom in starts:
        best, chi2 = gauss_newton(fit, model.priors, move.point(0.0, dom))
        found.append((best, chi2, np.asarray(like.derived(like.params(best)))))
    out = []
    for new in sorted(found, key=lambda f: f[1]):
        if all(abs(new[2][2] - old[2][2]) > 0.02 for old in out):
            out.append(new)
    return out


def judge(model, like, data, scales):
    """:func:`minima` of the full model's fit to ``data``, the model linearised at the
    lowest, the points of every consistency test and their scores there."""
    from sp_validation.consistency import linear_tests, splits

    found = minima(model, like, data)
    best = found[0][0]
    # linearised where this vector is fitted: a blind moves S8 out of the range
    # in which one expansion about the input serves every vector
    lin = LinearModel.from_likelihood(like, model.priors, best)
    *probes, scale = points(model, like, scales)
    # splits() calls the lower half small scales
    tests = splits(*probes, 1 / scale if model.space == "harmonic" else scale)
    scores = linear_tests(lin, like.cov, data, tests, **scoring(like))
    return found, lin, tests, scores


def summary(fit):
    """A fit of :func:`minima` by name."""
    best, chi2, derived = fit
    out = {k: float(derived[i]) for k, i in QUOTED.items()}
    return {"chi2": chi2} | out | {"parameters": best}


def scoring(like):
    """How the consistency tests of ``like`` are scored."""
    return dict(templates=marginalised(like.vector), n=4000, n_draw=10000)


def read(model, scales, out, clean=0, processes=1):
    """The vector of ``model``'s SACC, blinded or not, judged under ``scales``: the best
    fit of the full model and its chi^2, other minima where there are any, the consistency tests, each parameter against
    its prior, and the posterior mean and width of S8 and Omega_m, which hold the shift
    of a blind. ``clean`` vectors that the best fit would have made say how often data
    with nothing wrong score as low, and 1000 how often their chi^2 is as high. ``out``
    is written before those are scored, which takes a minute each on one core; the
    points and their fit go beside it."""
    from sp_validation.consistency import calibrate, clean_tests, prior_pulls

    like = model.likelihood(scales=scales)
    data, cov = np.asarray(like.data), np.asarray(like.cov)
    found, lin, tests, scores = judge(model, like, data, scales)
    best, chi2, _ = found[0]
    probe, tracers, scale = points(model, like, scales)
    np.savez(
        out.with_suffix(".npz"),
        **dict(data=data, fit=lin.model0, cov=cov, scale=scale, probe=probe),
        **dict(tracers=np.array(tracers), icov=np.asarray(like.icov)),
    )
    left = data - lin.model0
    post = LinearPosterior(lin, cov, templates=marginalised(like.vector))
    noise = np.random.default_rng(1).multivariate_normal(
        np.zeros(len(data)), cov, 1000, method="cholesky"
    )
    scatter = np.array([post.best_fit(lin.model0 + n)[1] for n in noise])
    prior = lin.lo, lin.hi, lin.prior_mean, lin.prior_sd
    got = {
        "points": len(data),
        "chi2": chi2,
        "chi2 data": float(left @ like.icov @ left),
        "chi2 of clean vectors": [float(scatter.mean()), float(scatter.std())],
        "chi2 p": float(np.mean(scatter >= chi2)),
        "posterior": spread(like, lin, data),
        "best fit": best,
        "minima": [summary(f) for f in found],
        "parameters": prior_pulls(post.sample(data, 20000, 0), lin.names, *prior),
        "tests": scores,
    }
    out.write_text(json.dumps(got, indent=1, default=float))
    if clean:
        truths = np.tile(lin.theta0, (clean, 1))
        made = clean_tests(
            lin, cov, truths, tests, processes=processes, **scoring(like)
        )
        got["tests against clean vectors"] = calibrate(scores, made)
    return got


def noisy(sacc, seed):
    """``sacc`` with a draw of its own covariance added to every point."""
    out = sacc.copy()
    out.metadata.pop(sacc_io.STAMP_KEY, None)
    noise = np.random.default_rng(seed).multivariate_normal(
        np.zeros(len(out.mean)), out.covariance.dense, method="cholesky"
    )
    for point, n in zip(out.data, noise):
        point.value += float(n)
    return out


def rehearse(model, scales, seed):
    """A noisy mock vector sealed under throwaway blinds at the corners of the survey's
    envelope: Delta_PPD of every test before and after, and how far the posterior means
    of S8 and Omega_m move, less the hidden offsets."""
    import tempfile

    like = model.likelihood(scales=scales)
    rows = model.rows(like, scales)

    mock = noisy(model.sacc, seed)

    def scored(s):
        data = s.mean[rows]
        found, lin, _, tested = judge(model, like, data, scales)
        fit = spread(like, lin, data) | {"minima": [summary(f) for f in found]}
        return {k: v["delta_ppd"] for k, v in tested.items()}, fit, found[0][1]

    plain, at_plain, chi2_plain = scored(mock)
    out = {"unblinded": {"delta_ppd": plain, "chi2": chi2_plain, "posterior": at_plain}}
    out["blinded"] = []
    print("unblinded", at_plain, {k: round(v, 4) for k, v in plain.items()}, flush=True)
    with tempfile.TemporaryDirectory() as folder:
        for i, (ds8, dom) in enumerate(hidden_points()[:4]):
            record = {
                "seed": f"{i}",
                "envelope": {"S8": [ds8, ds8], "Omega_m": [dom, dom]},
                "fiducial": blinding.fiducial(),
            }
            path = Path(folder) / f"rehearsal-{i}.blind.json"
            path.write_text(json.dumps(record))
            blind = blinding.Blind(blinding.name_of(path), path)
            scores, at_blind, chi2 = scored(sacc_io.seal(mock, blind))
            moved = {k: at_blind[k][0] - at_plain[k][0] for k in QUOTED}
            change = {k: abs(scores[k] - plain[k]) for k in plain}
            crossed = [k for k in plain if (scores[k] < 0.01) != (plain[k] < 0.01)]
            out["blinded"].append(
                {
                    "hidden offsets": [ds8, dom],
                    "S8 mean moved - hidden": moved["S8"] - ds8,
                    "Omega_m mean moved - hidden": moved["Omega_m"] - dom,
                    "posterior": at_blind,
                    "chi2 change": chi2 - chi2_plain,
                    "delta_ppd": scores,
                    "largest change of a delta_ppd": max(change.values()),
                    "most changed": max(change, key=change.get),
                    "crossed 0.01": crossed,
                }
            )
            print(
                {k: v for k, v in out["blinded"][-1].items() if k != "delta_ppd"},
                flush=True,
            )
    return out


def chain(model, vector, rows, scales, out, cores, n_live=2000, n_eff=4000):
    """A nested-sampling chain of ``model`` on ``vector`` (values of the SACC rows
    ``rows``) under ``scales``, written beside ``out``. Per derived parameter: the
    input, the posterior mean and width, and the mean's offset from the input in
    widths."""
    import yaml
    from cloerun._core.config import RunConfig
    from cloerun.chain import run_chain

    folder = out.resolve().parent / out.stem
    folder.mkdir(parents=True, exist_ok=True)
    s = model.sacc.copy()
    s.metadata.pop(sacc_io.STAMP_KEY, None)
    for r, v in zip(rows, vector):
        s.data[r].value = float(v)
    sacc_io.save(s, str(folder / "data.sacc"), blind=blinding.NONE)
    names = ["sigma8", "S8", "Omega_m"]
    config = dict(
        probe=model.probe(chunk=8),
        data=dict(sacc=str(folder / "data.sacc"), expect_blind="none"),
        scale_cuts=model.scales(scales) | dict(statistic=STATISTIC[model.space]),
        prune_parameters=True,
        fixed_parameters=model.fixed(model.priors),
        sampled_parameters=model.priors,
        derived_outputs=names,
        sampler=dict(
            kind="nautilus",
            settings=dict(
                n_live=n_live,
                n_batch=32 * cores,
                vectorized=True,
                pool=[cores, min(cores, 32)],
                seed=1,
                filepath=str(folder / "nautilus.hdf5"),
                resume=True,
            ),
            run_settings=dict(n_eff=n_eff, discard_exploration=True, verbose=True),
        ),
        output=dict(directory=str(folder), name="chain"),
    )
    run = folder / "run.yaml"
    run.write_text(yaml.safe_dump(json.loads(json.dumps(config, default=float))))
    result = run_chain(RunConfig.from_yaml(str(run)))
    columns = list(result.columns)
    np.savez(folder / "samples.npz", samples=result.samples, columns=np.array(columns))
    w = result.samples[:, columns.index("logweight")]
    w = np.exp(w - w.max())
    w /= w.sum()
    like = model.likelihood(scales=scales)
    truth = np.asarray(like.derived(like.params(model.start(like))))
    summary = dict(n_eff=float(1 / np.sum(w**2)), points=len(like.data))
    for name, t in zip(names, truth):
        x = result.samples[:, columns.index(name)]
        mean = float(w @ x)
        sd = float(np.sqrt(w @ (x - mean) ** 2))
        summary[name] = dict(input=float(t), mean=mean, sd=sd, offset=(mean - t) / sd)
    print(summary, flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "step",
        choices=("vectors", "cuts", "halos", "blind", "rehearse", "read", "chain"),
    )
    p.add_argument("recipe")
    p.add_argument("--sacc", required=True)
    p.add_argument("--blind", default="none", help="read: the blind of the SACC")
    p.add_argument("--space", choices=tuple(STATISTIC), required=True)
    p.add_argument(
        "--model",
        choices=(
            "data",
            "data_one_loop",
            "data_alignment_per_bin",
            "data_free_bta",
            "data_alignment_per_bin_free_bta",
            "mocks",
        ),
        default="data",
    )
    p.add_argument("--xi-lmax", type=int, help="default: the recipe's for mocks")
    p.add_argument("--baryon-prior", default="uninformative")
    p.add_argument(
        "--realisations", help="npz of z and realisations (draw, source bin, z)"
    )
    p.add_argument("--vectors")
    p.add_argument("--samples", type=int, default=40000)
    p.add_argument(
        "--near",
        type=float,
        help="cuts: lens cuts at this quantile of each lens bin's distance",
    )
    p.add_argument(
        "--effect",
        help="chain: 'halos', or an effect in --vectors to add; default none",
    )
    p.add_argument(
        "--free",
        nargs=3,
        action="append",
        default=[],
        metavar=("NAME", "MIN", "MAX"),
        help="give a parameter a flat prior, in place of the recipe's prior or value",
    )
    p.add_argument(
        "--truth",
        nargs=2,
        action="append",
        default=[],
        metavar=("NAME", "VALUE"),
        help="move the input point the noiseless vector is made at",
    )
    p.add_argument("--cut", default="first", help="chain, read: a cut of the recipe")
    p.add_argument("--cuts", nargs="+", default=["first", "aggressive"], help="blind")
    p.add_argument(
        "--points",
        type=int,
        nargs=2,
        default=(0, None),
        help="blind: only these hidden points, from and to",
    )
    p.add_argument(
        "--noisy", type=int, default=0, help="blind, read: vectors through the tests"
    )
    p.add_argument(
        "--shear-alone",
        action="store_true",
        help="blind: fit cosmic shear without the lenses",
    )
    p.add_argument(
        "--own-shift",
        action="store_true",
        help="blind: shift by the fitted model's own theory",
    )
    p.add_argument(
        "--noise",
        type=int,
        metavar="SEED",
        help="rehearse, chain: the noise added to the SACC's own vector (rehearse: 11;"
        " chain: none, and the vector is the model's)",
    )
    p.add_argument(
        "--hidden",
        type=float,
        nargs=2,
        metavar=("S8", "OMEGA_M"),
        help="chain: blind the vector at these offsets",
    )
    p.add_argument("--cores", type=int, default=24)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    model = Model(
        Survey.load(a.recipe),
        sacc_io.load(a.sacc, blind=a.blind if a.step == "read" else "none"),
        a.space,
        a.xi_lmax,
        a.model,
        a.baryon_prior,
        {n: dict(dist="flat", min=float(lo), max=float(hi)) for n, lo, hi in a.free},
        {n: float(v) for n, v in a.truth},
    )
    if a.step == "vectors":
        np.savez(a.out, **vectors(model, a.realisations))
        return
    if a.step == "chain":
        if a.effect == "halos":
            linear = Model(
                Survey.load(a.recipe), model.sacc, a.space, a.xi_lmax, "data"
            )
            vector, rows = halo_vector(linear, 1.3)
        else:
            vector, rows = model.predict(), model.rows(model.likelihood())
            if a.effect:
                z = np.load(a.vectors)
                assert np.array_equal(z["rows"], rows)
                vector = vector + z["extra"][list(z["extra_names"]).index(a.effect)]
        if a.noise is not None:
            assert not a.effect, "--noise takes the SACC's own vector, without effects"
            vector = noisy(model.sacc, a.noise).mean[rows]
        if a.hidden:
            vector = vector + Shift(model, model.likelihood(), None)(*a.hidden)
        cut = model.survey["cuts" if a.space == "harmonic" else "real_cuts"][a.cut]
        out = chain(model, vector, rows, cut, a.out, a.cores)
    elif a.step == "cuts":
        out = cuts(model, a.vectors, a.samples, a.near)
    elif a.step == "halos":
        linear = Model(Survey.load(a.recipe), model.sacc, a.space, a.xi_lmax, "data")
        out = halo_fits(model, linear)
    elif a.step == "rehearse":
        key = "cuts" if a.space == "harmonic" else "real_cuts"
        out = rehearse(
            model, model.survey[key]["first"], 11 if a.noise is None else a.noise
        )
    elif a.step == "read":
        key = "cuts" if a.space == "harmonic" else "real_cuts"
        out = read(model, model.survey[key][a.cut], a.out, a.noisy, a.cores)
    else:
        key, out = "cuts" if a.space == "harmonic" else "real_cuts", {}
        for name in a.cuts:
            print(name, flush=True)
            scales = model.survey[key][name]
            if a.shear_alone:
                scales = scales | dict(families=["LL"])
                lens = ("bias_", "db2_", "mag_slope_", "delta_z_G_")
                for k in [k for k in model.priors if k.startswith(lens)]:
                    del model.priors[k]
            points = hidden_points()[slice(*a.points)]
            out[name] = blind_fits(model, scales, a.noisy, a.cores, points, a.own_shift)
    a.out.write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
