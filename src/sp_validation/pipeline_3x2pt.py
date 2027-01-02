"""The steps of the 3x2pt pipeline that need no catalogue in memory: masks,
theory, covariance, the noiseless vector, Fisher widths and chains. The mocks
(:mod:`sp_validation.mocks.threextwopt`) and the measurement
(:mod:`sp_validation.measure_3x2pt`) are the others, and
``workflow/rules/threextwopt.smk`` joins them.

Each step reads the survey recipe (for UNIONS v2 x LSx,
``papers/tomographic/3x2pt/config/unions_v2_lsx.yaml``; a
:class:`sp_validation.cloe.survey.Survey`) and the products of the steps before
it, and writes one file::

    python -m sp_validation.pipeline_3x2pt masks      RECIPE [--sources SOURCES --lens-mask L] --out masks.npz
    python -m sp_validation.pipeline_3x2pt spectra    RECIPE --out spectra.npz
    python -m sp_validation.pipeline_3x2pt covariance RECIPE --masks M --spectra S --bandpowers coupled --out cov.npz
    python -m sp_validation.pipeline_3x2pt ssc        RECIPE --masks M --covariance C --out ssc.npz
    python -m sp_validation.pipeline_3x2pt sacc       RECIPE --spectra S --covariance C --ssc X [--windows V] --out forecast.sacc
    python -m sp_validation.pipeline_3x2pt lens-biases RECIPE --sacc F --cut first --out biases.json
    python -m sp_validation.pipeline_3x2pt new-covariance RECIPE --sacc F --covariance C --ssc X --at biases.json --out G.sacc
    python -m sp_validation.pipeline_3x2pt fisher     RECIPE --sacc F --cut first [--families LL] --out fisher.json
    python -m sp_validation.pipeline_3x2pt chain      RECIPE --sacc F --blind none --cut first [--mocks G --mock-seed 1] --out chain.npz
    python -m sp_validation.pipeline_3x2pt constraints --out constraints.json NAME=FILE ...

``--nz``, ``--survey`` and ``--footprint`` name the sources' n(z), survey
statistics and footprint in place of the recipe's paths.

``masks`` writes the lens and source coverage maps or, with ``--sources``
(the catalogue mocks' galaxies) and ``--lens-mask`` (their lens mask), the
masks, noise-variance maps, noise bias and normalisation of the catalogue
estimator (:func:`sp_validation.cloe.covariance.catalogue_masks`), whose
covariance is then that of the catalogue mocks' measurement.
``spectra`` is the CLOE JAX theory at the input cosmology at every ell.
``covariance`` holds the bandpower windows and their Gaussian covariance
(:mod:`sp_validation.cloe.covariance`), for ``coupled`` bandpowers or, mapped
band by band, ``decoupled`` ones, with the map itself. ``ssc`` is the
super-sample and connected terms. ``sacc`` is the noiseless data vector, the windows applied
to those spectra, as a SACC with lens and source tracers, windows and
covariance, stamped unblinded; ``--windows`` takes the windows from a measured
SACC instead. ``sacc-real`` is its real-space twin; it sums the correlation functions
to the covariance's multipole, as the mocks hold them, or to ``--lmax``, 25000 for the
vector that a chain on data fits exactly. ``lens-biases`` fits each lens bias to the clustering of a measured
vector; ``--at`` has ``covariance``, ``ssc`` and their ``-real`` twins evaluate the
matrix there, and ``new-covariance`` gives the vector that matrix. Both take open
vectors only: a blind shifts the clustering, and biases fitted before the shift would
give it away. The workflow does all of it for a run with ``covariance_biases``. ``fisher`` and ``chain`` read that SACC under the
recipe's scale cut ``--cut``, for spectrum families ``GG,GL,LL`` (default all)
and with the recipe's variation ``--model`` (:meth:`Survey.model`);
with ``--mocks`` a chain fits one seed of the narcissus mocks
(:mod:`sp_validation.mocks.threextwopt`: the map mocks with the forecast's
SACC, the catalogue mocks with one that has their measured windows) in place of the noiseless vector.
:mod:`sp_validation.recovery_3x2pt` reads an ensemble of such chains. A
chain is cloerun's nested sampling (nautilus) on :mod:`sp_validation.cloe.probe`:
its samples, columns, run configuration, wall time and a summary.
``constraints`` collects the widths and posteriors of the named Fisher and
chain files into one table.

Run the steps inside the container on an allocation; ``--processes`` sets the
covariance's worker processes and ``--cores`` a chain's likelihood workers.
"""

import argparse
import json
import os
import shutil
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np

from sp_validation import blinding, sacc_io
from sp_validation.cloe.survey import Survey

FAMILIES = ("GG", "GL", "LL")
DERIVED = ("sigma8", "S8", "Omega_m")
#: The recipe's ``probe`` options that decide the spectra.
MODEL = (
    "engine",
    "ia_model",
    "ia_z_pivot",
    "magnification",
    "nonlinear_bias",
    "nlbias_coevolution",
    "exact",
    "exact_ell_max",
    "rsd",
    "n_massive_nu",
    "galaxies_trace",
    "nbody_power",
)


def model_options(survey):
    """The recipe's :data:`MODEL` options, for every prediction of the theory."""
    return {k: survey["probe"][k] for k in MODEL if k in survey["probe"]}


def spectra(survey, *, lmax=None):
    """(n_pair, lmax + 1) C_ell of :attr:`Survey.pairs` at :attr:`Survey.truth`, with
    every prefactor (spin-2, magnification), as the likelihood predicts them."""
    from sp_validation import cloe

    labels = [tuple(map(survey.label, p)) for p in survey.pairs]
    nz = {survey.label(f): (survey.z, n) for f, n in survey.nz.items()}
    return cloe.predict_cl(
        survey.truth,
        labels,
        nz,
        max(survey["lmax"], survey.real_lmax) if lmax is None else int(lmax),
        correction_reference=survey.reference,
        **model_options(survey),
    )


def covariance_spectra(survey, path):
    """The spectra of the covariance: those of the file ``path``, or, where the
    recipe's ``covariance.at`` moves the matrix off the input point
    (:attr:`Survey.covariance_point`), the ones there to the same multipole."""
    cl = np.load(path)["cl"]
    if survey.covariance_point is survey:
        return cl
    return spectra(survey.covariance_point, lmax=cl.shape[1] - 1)[0]


def lens_biases(survey, s, cut, *, space="harmonic", xi_lmax=None):
    """{``bias_i``: value} that fits the clustering of SACC ``s`` under the recipe's
    ``cut``, every other parameter at the covariance's point: where the covariance's
    clustering has the measured amplitude, which is what it depends on."""
    from sp_validation.cloe.probe import build_model
    from sp_validation.linear_posterior import gauss_newton

    survey = survey.covariance_point
    names = [f"bias_{i}" for i in range(survey.n_lens)]
    others = (set(survey.priors) | set(survey.fixed)) - set(names)
    model = build_model(
        _probe_config(survey, space, xi_lmax=xi_lmax),
        _cut_config(survey, cut, ("GG",), space),
        s,
        names,
        {n: survey.point[n] for n in others},
    )
    best, chi2 = gauss_newton(model, survey.priors, survey.point)
    best = {n: float(v) for n, v in best.items()}
    print(f"lens biases {best}, chi2 {chi2:.1f} of {len(model.data)} points")
    return best


def weights_difference(survey, first, second):
    """(n_lens, n) difference of the clustering autos of two data vectors of
    :attr:`Survey` layout, measured with two weightings of the lenses under one
    blind. Each is the fit of (1/x, 1, x), x the angle or multipole, to the
    measured difference, by the errors of ``first``: the noise of the data stays
    out of the matrix."""
    if first.metadata.get("space") == "real":
        rows = [i for i, b in enumerate(survey.real_blocks) if b[1] == "w"]
        n_block, x = len(survey.real_blocks), survey.theta_nom
    else:
        rows = [survey.pairs.index((f"g{i}",) * 2) for i in range(survey.n_lens)]
        n_block, x = len(survey.pairs), survey.binning @ np.arange(survey["lmax"] + 1)
    x = x / np.exp(np.mean(np.log(x)))
    basis = np.array([1 / x, np.ones(len(x)), x]).T
    raw = (first.mean - second.mean).reshape(n_block, -1)[rows]
    error = np.sqrt(np.diag(first.covariance.dense)).reshape(n_block, -1)[rows]
    fits = [np.linalg.lstsq(basis / e[:, None], d / e)[0] for d, e in zip(raw, error)]
    return np.array(fits) @ basis.T


def measured_windows(survey, s):
    """(n_pair, n_band, lmax + 1) bandpower windows of SACC ``s``."""
    n = survey["bands"]["n"]
    rows = np.arange(len(survey.pairs) * n).reshape(-1, n)
    return np.array([s.get_bandpower_windows(r).weight.T for r in rows])


def _cut_config(survey, cut, families, space="harmonic"):
    key = "real_cuts" if space == "real" else "cuts"
    cfg = dict(survey[key][cut], families=list(families))
    if space == "real":
        cfg.setdefault("statistic", "xi")
    return cfg


def _probe_config(
    survey,
    space="harmonic",
    xi_operator="angular",
    xi_lmax=None,
    point_mass=False,
):
    kw = {}
    if space == "real":
        kw["statistic"] = "xi"
        kw["xi_operator"] = xi_operator
        if xi_lmax is not None:
            kw["xi_lmax"] = int(xi_lmax)
        if point_mass:
            kw["point_mass"] = point_mass
    return survey.probe(**kw)


def fisher(
    survey,
    s,
    cut,
    families=FAMILIES,
    *,
    space="harmonic",
    xi_operator="angular",
    xi_lmax=None,
    point_mass=False,
    baryon_prior=None,
    alignment_prior=None,
    a2_prior=None,
    b_ta_prior=None,
    neutrino_prior=None,
    cosmology_priors=None,
):
    """Fisher widths of sigma8, S8 and Omega_m from SACC ``s`` under the recipe's
    cut ``cut``, with the priors' widths (flat: (max - min) / sqrt 12) added."""
    import jax
    import jax.numpy as jnp

    from sp_validation.cloe.priors import prior_moments
    from sp_validation.cloe.probe import build_model as build
    from sp_validation.linear_posterior import model_jacobian

    survey = survey.with_choices(
        baryon_prior=baryon_prior,
        alignment_prior=alignment_prior,
        a2_prior=a2_prior,
        b_ta_prior=b_ta_prior,
        neutrino_prior=neutrino_prior,
        cosmology_priors=cosmology_priors,
    )
    priors = survey.priors
    model = build(
        _probe_config(
            survey,
            space,
            xi_operator=xi_operator,
            xi_lmax=xi_lmax,
            point_mass=point_mass,
        ),
        _cut_config(survey, cut, families, space),
        s,
        list(priors),
        survey.fixed,
    )
    theta = jnp.asarray([survey.point[n] for n in model.names])
    jac = model_jacobian(model.model, theta, model.names)

    prior = np.diag([prior_moments(priors[n])[1] ** -2 for n in model.names])
    cov = np.linalg.inv(jac.T @ model.icov @ jac + prior)
    d = np.asarray(jax.jacobian(model.derived)(theta))
    sd = np.sqrt(np.diag(d @ cov @ d.T))
    return dict(
        zip(model.DERIVED, sd.tolist()),
        bands=len(model.data),
        choices=survey.choice_record(cut=cut, space=space),
    )


def chain(
    survey,
    sacc_path,
    cut,
    families=FAMILIES,
    *,
    space="harmonic",
    xi_operator="angular",
    xi_lmax=None,
    point_mass=False,
    baryon_prior=None,
    alignment_prior=None,
    a2_prior=None,
    b_ta_prior=None,
    neutrino_prior=None,
    cosmology_priors=None,
    n_eff=4000,
    n_live=2000,
    seed=1,
    cores=64,
    blind,
):
    """A nautilus chain through cloerun on the SACC at ``sacc_path``
    (:mod:`sp_validation.cloe.probe`): cloerun's samples and columns, the run
    configuration, the wall time, the ``blind`` of the vector, and ``summary``
    (:func:`summarise`)."""
    import yaml
    from cloerun._core.config import RunConfig
    from cloerun.chain import run_chain

    tmp = Path(sacc_path).parent
    survey = survey.with_choices(
        baryon_prior=baryon_prior,
        alignment_prior=alignment_prior,
        a2_prior=a2_prior,
        b_ta_prior=b_ta_prior,
        neutrino_prior=neutrino_prior,
        cosmology_priors=cosmology_priors,
    )
    priors = survey.priors
    cfg = dict(
        probe=_probe_config(
            survey,
            space,
            xi_operator=xi_operator,
            xi_lmax=xi_lmax,
            point_mass=point_mass,
        ),
        data=dict(sacc=str(Path(sacc_path).resolve()), expect_blind=str(blind)),
        scale_cuts=_cut_config(survey, cut, families, space),
        prune_parameters=True,
        fixed_parameters=survey.fixed,
        sampled_parameters=priors,
        derived_outputs=list(DERIVED),
        sampler=dict(
            kind="nautilus",
            threads=1,
            settings=dict(
                n_live=n_live,
                n_batch=1000,
                vectorized=True,
                pool=[cores, min(cores, 32)],
                seed=seed,
                filepath=str(tmp / "nautilus.hdf5"),
                resume=False,
            ),
            run_settings=dict(n_eff=n_eff, discard_exploration=True, verbose=True),
        ),
        output=dict(directory=str(tmp), name="chain"),
    )
    thread_vars = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "PJRT_NPROC",
    )
    saved_env = {var: os.environ.get(var) for var in thread_vars}
    for var in thread_vars:
        os.environ[var] = "1"
    path = tmp / "run.yaml"
    path.write_text(yaml.safe_dump(json.loads(json.dumps(cfg, default=float))))
    start = time.time()
    try:
        result = run_chain(RunConfig.from_yaml(str(path)))
    finally:
        for var, old in saved_env.items():
            if old is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = old
    wall = time.time() - start
    columns = list(result.columns)
    blind = blinding.name_of(blind)
    summary = dict(wall=wall, **summarise(columns, result.samples, blind))
    return dict(
        samples=result.samples,
        columns=np.array(columns),
        config=path.read_text(),
        wall=wall,
        blind=blind,
        summary=json.dumps(summary),
        choices=json.dumps(survey.choice_record(cut=cut, space=space)),
    )


def summarise(columns, samples, blind):
    """What may be printed of a chain: its ``blind``, effective sample size, smallest
    chi2, and the posterior mean and standard deviation of sigma8, S8 and Omega_m,
    which for a blinded vector hold the blind's shift."""
    lw = samples[:, columns.index("logweight")]
    w = np.exp(lw - lw.max())
    w /= w.sum()
    like = next(c for c in columns if c.startswith("loglike"))
    out = dict(
        blind=blind,
        n_eff=float(1 / np.sum(w**2)),
        chi2=float(-2 * samples[:, columns.index(like)].max()),
    )
    for k in DERIVED:
        x = samples[:, columns.index(k)]
        m = float(w @ x)
        sd = float(np.sqrt(w @ (x - m) ** 2))
        out[k] = [m, sd]
    return out


def save_masks(survey, path, masks, noise, norm, mask_spectra):
    """The output of :func:`sp_validation.cloe.covariance.catalogue_masks` as a
    ``masks`` file."""
    np.savez(
        path,
        **masks,
        noise=[noise[f] for f in survey.fields],
        norm=[norm[p] for p in survey.pairs],
        mask_pairs=[" ".join(k) for k in mask_spectra],
        mask_spectra=list(mask_spectra.values()),
    )


def _read_masks(survey, path):
    """``(masks, noise bias, norm, mask spectra)`` of a ``masks`` file; ``norm``
    is None for coverage maps, whose noise bias is the survey's and whose spectra
    are the maps'."""
    from sp_validation.cloe import covariance as cv

    masks = dict(np.load(path))
    if "noise" not in masks:
        warnings.warn(
            f"{path} holds uniform coverage maps without catalogue noise-variance "
            "maps; falling back to uniform survey noise",
            UserWarning,
            stacklevel=2,
        )
        return masks, cv.noise(survey, masks), None, {}
    noise = dict(zip(survey.fields, masks.pop("noise")))
    norm = dict(zip(survey.pairs, masks.pop("norm")))
    keys = [tuple(k.split()) for k in masks.pop("mask_pairs")]
    return masks, noise, norm, dict(zip(keys, masks.pop("mask_spectra")))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m sp_validation.pipeline_3x2pt")
    ap.add_argument("step")
    ap.add_argument("recipe")
    ap.add_argument("files", nargs="*", help="constraints: NAME=FILE ...")
    ap.add_argument("--out", type=Path, required=True)
    for name in ("nz", "survey", "footprint", "masks", "spectra", "covariance"):
        ap.add_argument(f"--{name}")
    for name in (
        "ssc",
        "sacc",
        "mocks",
        "cut",
        "sources",
        "lens-mask",
        "windows",
        "pair-variances",
        "randoms",
        "at",
    ):
        ap.add_argument(f"--{name}")
    ap.add_argument("--model", help="a variation in the recipe's `models`")
    ap.add_argument("--space", choices=("harmonic", "real"), default="harmonic")
    ap.add_argument(
        "--xi-operator", choices=("angular", "hankel", "points"), default="angular"
    )
    ap.add_argument(
        "--point-mass",
        choices=("none", "geometric", "per_pair", "uniform_per_lens"),
        default="none",
    )
    ap.add_argument("--baryon-prior", default=None)
    ap.add_argument("--alignment-prior", default=None)
    ap.add_argument("--a2-prior", default=None)
    ap.add_argument("--b-ta-prior", default=None)
    ap.add_argument("--neutrino-prior", default=None)
    ap.add_argument("--cosmology-priors", default=None)
    ap.add_argument("--lmax", type=int, default=None)
    ap.add_argument("--bandpowers", choices=("coupled", "decoupled"))
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--cores", type=int, default=64)
    ap.add_argument("--n-eff", type=int, default=4000)
    ap.add_argument("--n-live", type=int, default=2000)
    ap.add_argument("--mock-seed", type=int, default=1)
    ap.add_argument(
        "--blind",
        help="the blind (none, a name or a record's path) the SACCs read must be "
        "stamped with; chain and weights-difference need it",
    )
    a = ap.parse_args(argv)
    if a.step in ("chain", "weights-difference") and a.blind is None:
        ap.error(f"{a.step} needs --blind")
    _step_only = (
        ("sources", ("masks",)),
        ("lens_mask", ("masks", "covariance-real")),
        ("bandpowers", ("covariance",)),
        ("pair_variances", ("covariance-real",)),
        ("randoms", ("covariance-real",)),
        ("windows", ("sacc",)),
        ("at", ("covariance", "covariance-real", "ssc", "ssc-real", "new-covariance")),
        ("mocks", ("chain",)),
        ("baryon_prior", ("fisher", "chain")),
        ("alignment_prior", ("fisher", "chain")),
        ("a2_prior", ("fisher", "chain")),
        ("b_ta_prior", ("fisher", "chain")),
        ("neutrino_prior", ("fisher", "chain")),
        ("cosmology_priors", ("fisher", "chain")),
    )
    for attr, allowed_steps in _step_only:
        if getattr(a, attr) is not None and a.step not in allowed_steps:
            ap.error(
                f"--{attr.replace('_', '-')} is not used by step {a.step!r} "
                f"(valid for {', '.join(allowed_steps)})"
            )
    if a.step == "constraints":
        table = {}
        for item in [a.recipe, *a.files]:
            name, path = item.split("=")
            if path.endswith(".json"):
                table[name] = json.loads(Path(path).read_text())
            else:
                table[name] = json.loads(str(np.load(path)["summary"]))
        a.out.write_text(json.dumps(table, indent=1))
        return
    survey = Survey.load(
        a.recipe, a.model, nz=a.nz, survey=a.survey, footprint=a.footprint
    )
    if a.at:
        at = survey.recipe.setdefault("covariance", {}).setdefault("at", {})
        at.update(json.loads(Path(a.at).read_text()))
    families = [f for f in a.families.split(",") if f]
    bad_families = sorted(set(families) - set(FAMILIES))
    if not families or bad_families:
        ap.error(
            f"unknown --families {bad_families or a.families!r}; choose from {FAMILIES}"
        )

    if a.step == "masks":
        if bool(a.sources) != bool(a.lens_mask):
            ap.error(
                "masks requires both --sources and --lens-mask together, "
                "or neither for uniform coverage maps"
            )
        if a.sources:
            import healpy as hp

            from sp_validation import measure_3x2pt
            from sp_validation.cloe.covariance import catalogue_masks

            masks = catalogue_masks(
                survey, measure_3x2pt.load(a.sources), hp.read_map(a.lens_mask)
            )
            save_masks(survey, a.out, *masks)
        else:
            warnings.warn(
                "masks: --sources not given; writing uniform coverage maps "
                "(errors 3-5% too small on varying-depth skies)",
                UserWarning,
                stacklevel=2,
            )
            np.savez(a.out, **survey.masks())
    elif a.step == "spectra":
        cl, derived = spectra(survey, lmax=a.lmax)
        np.savez(a.out, cl=cl, **derived)
        print("derived at the input point", derived)
    elif a.step == "covariance-real":
        from sp_validation.cloe import covariance as cv

        if bool(a.randoms) != bool(a.lens_mask):
            ap.error(
                "covariance-real requires both --randoms and --lens-mask together, "
                "or neither"
            )
        masks, noise_bias, _, mask_spectra = _read_masks(survey, a.masks)
        cl = covariance_spectra(survey, a.spectra)
        lmax_cov = int(survey.real_lmax if a.lmax is None else a.lmax)
        cl = cl[:, : lmax_cov + 1]
        pv = None
        if a.pair_variances:
            pv = np.load(a.pair_variances)["var_noise"]
            pv = pv.mean(0) if pv.ndim == 3 else pv
        real_ops = cv.real_space_operators(survey, lmax=lmax_cov)
        randoms = None
        if a.randoms:
            import healpy as hp

            from sp_validation.measure_3x2pt import load

            mask = hp.read_map(a.lens_mask)
            randoms = cv.random_power(survey, load(a.randoms), mask)
        gauss = cv.real_space_gaussian(
            survey,
            masks,
            cl,
            cv.Geometry(masks, lmax_cov, mask_spectra),
            noise_bias=noise_bias,
            pair_variances=pv,
            real_ops=real_ops,
            randoms=randoms,
        )
        np.savez(
            a.out,
            gauss=gauss,
            lmax_cov=lmax_cov,
            theta_edges=survey.theta_edges,
            theta_nom=survey.theta_nom,
            **{f"op_{k}": v for k, v in real_ops.items()},
        )
    elif a.step == "ssc-real":
        from sp_validation.cloe import covariance as cv

        masks = _read_masks(survey, a.masks)[0]
        lmax_cov = int(survey.real_lmax if a.lmax is None else a.lmax)
        real_ops = cv.real_space_operators(survey, lmax=lmax_cov)
        terms = cv.real_space_non_gaussian(
            survey.covariance_point, masks, real_ops, survey.terms
        )
        terms |= cv.weights_term(survey, "real")
        np.savez(a.out, **terms, lmax_cov=lmax_cov)
    elif a.step == "sacc-real":
        from sp_validation.cloe.covariance import real_space_operators, total
        from sp_validation.cloe.operators import DEFAULT_REALSPACE_LMAX

        g = np.load(a.covariance)
        cl = np.load(a.spectra)["cl"]
        lmax_cov = int(g["lmax_cov"]) if "lmax_cov" in g else (cl.shape[1] - 1)
        xi_lmax = int(a.lmax or lmax_cov)
        if a.lmax is None and lmax_cov < DEFAULT_REALSPACE_LMAX:
            warnings.warn(
                f"sacc-real: --lmax not given; truncating real-space theory at "
                f"lmax_cov={lmax_cov} (< {DEFAULT_REALSPACE_LMAX}). Pass "
                f"--lmax {DEFAULT_REALSPACE_LMAX} for full-resolution data chains.",
                UserWarning,
                stacklevel=2,
            )
        if not a.ssc and survey.terms:
            warnings.warn(
                f"sacc-real: --ssc not given; covariance is Gaussian only "
                f"(omitting {list(survey.terms)})",
                UserWarning,
                stacklevel=2,
            )
        cov = total(a.covariance, a.ssc)
        meta = dict(
            origin="noiseless real-space forecast",
            covariance=" + ".join(["gauss", *survey.terms] if a.ssc else ["gauss"]),
            space="real",
            lmax_cov=lmax_cov,
            xi_lmax=xi_lmax,
        )
        p_cfg = survey["probe"]
        if (
            a.lmax
            or p_cfg.get("nonlinear_bias", False)
            or p_cfg.get("ia_model", "NLA") != "NLA"
        ):
            from sp_validation import cloe

            n_blk, n_th = len(survey.real_blocks), len(survey.theta_nom)
            tmpl = survey.sacc_real(np.zeros((n_blk, n_th)), cov=cov, metadata=meta)
            vals = cloe.predict(
                survey.truth,
                tmpl,
                **model_options(survey),
                correction_reference=survey.reference,
                xi_operator="angular",
                xi_lmax=xi_lmax,
            ).reshape(n_blk, n_th)
        else:
            real_ops = {
                st: g[f"op_{st}"]
                for st in ("xip", "xim", "gammat", "w")
                if f"op_{st}" in g
            } or real_space_operators(survey, lmax=lmax_cov)
            pair_idx = {p: k for k, p in enumerate(survey.pairs)}
            vals = np.array(
                [
                    real_ops[st] @ cl[pair_idx[(a_, b_)], : lmax_cov + 1]
                    for _, st, a_, b_ in survey.real_blocks
                ]
            )
        s = survey.sacc_real(vals, cov=cov, metadata=meta)
        sacc_io.save(s, a.out, blind=blinding.NONE)
    elif a.step == "covariance":
        from sp_validation.cloe import covariance as cv

        if a.bandpowers is None:
            ap.error("covariance needs --bandpowers coupled|decoupled")
        masks, noise, norm, mask_spectra = _read_masks(survey, a.masks)
        geometry = cv.Geometry(masks, survey["lmax"], mask_spectra)
        op = cv.operators(survey, masks, geometry, norm)
        cl = covariance_spectra(survey, a.spectra)[:, : survey["lmax"] + 1]
        gauss = cv.gaussian(survey, masks, cl, geometry, noise, norm)
        t = np.broadcast_to(np.eye(op.shape[1]), (len(op),) + op.shape[1:2] * 2)
        if a.bandpowers == "decoupled":
            t = cv.decoupling(survey, op)
        np.savez(
            a.out,
            op=np.einsum("pab,pbl->pal", t, op),
            gauss=cv.transform(t, gauss),
            noise=[noise[f] for f in survey.fields],
            transform=t,
            bandpowers=a.bandpowers,
        )
    elif a.step == "ssc":
        from sp_validation.cloe.covariance import bandpower_non_gaussian, weights_term

        masks = _read_masks(survey, a.masks)[0]
        g = np.load(a.covariance)
        point = survey.covariance_point
        terms = bandpower_non_gaussian(point, masks, g["op"], survey.terms)
        np.savez(a.out, **terms, **weights_term(survey, "harmonic", g["transform"]))
    elif a.step == "lens-biases":
        s = sacc_io.load(a.sacc, blind="none")
        best = lens_biases(survey, s, a.cut, space=a.space, xi_lmax=a.lmax)
        a.out.write_text(json.dumps(best))
    elif a.step == "new-covariance":
        from sp_validation.cloe.covariance import total

        measured = sacc_io.load(a.sacc, blind="none")
        s = measured.copy()
        s.add_covariance(total(a.covariance, a.ssc), overwrite=True)
        s.metadata["covariance_at"] = json.dumps(survey.recipe["covariance"]["at"])
        sacc_io.save(s, a.out, derived_from=[measured])
    elif a.step == "weights-difference":
        out = {}
        for pair in a.files:
            first, second = (sacc_io.load(f, blind=a.blind) for f in pair.split(","))
            space = first.metadata.get("space", "harmonic")
            out[space] = weights_difference(survey, first, second)
        np.savez(a.out, **out)
    elif a.step == "sacc":
        from sp_validation.cloe.covariance import total

        g = np.load(a.covariance)
        cl = np.load(a.spectra)["cl"][:, : survey["lmax"] + 1]
        op = g["op"]
        if a.windows:
            op = measured_windows(survey, sacc_io.load(a.windows, blind="none"))
        bands = np.einsum("pbl,pl->pb", op, cl)
        if not a.ssc and survey.terms:
            warnings.warn(
                f"sacc: --ssc not given; covariance is Gaussian only "
                f"(omitting {list(survey.terms)})",
                UserWarning,
                stacklevel=2,
            )
        cov = total(a.covariance, a.ssc)
        meta = dict(
            origin="noiseless forecast",
            covariance=" + ".join(["gauss", *survey.terms] if a.ssc else ["gauss"]),
            bandpowers=str(g["bandpowers"]),
        )
        s = survey.sacc(bands, op, cov, meta)
        sacc_io.save(s, a.out, blind=blinding.NONE)
    elif a.step == "fisher":
        s = sacc_io.load(a.sacc, blind=a.blind)
        result = fisher(
            survey,
            s,
            a.cut,
            families,
            space=a.space,
            xi_operator=a.xi_operator,
            xi_lmax=a.lmax,
            point_mass=False if a.point_mass == "none" else a.point_mass,
            baryon_prior=a.baryon_prior,
            alignment_prior=a.alignment_prior,
            a2_prior=a.a2_prior,
            b_ta_prior=a.b_ta_prior,
            neutrino_prior=a.neutrino_prior,
            cosmology_priors=a.cosmology_priors,
        )
        a.out.write_text(json.dumps(result))
        print(result)
    elif a.step == "chain":
        with tempfile.TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR")) as tmp:
            path = a.sacc
            if a.mocks:
                from sp_validation.mocks.threextwopt import as_sacc, as_sacc_real

                mocks = np.load(a.mocks)
                seed_idx = list(mocks["seeds"]).index(a.mock_seed)
                if a.space == "real":
                    vals = mocks["values"][seed_idx]
                    th = mocks["theta"][seed_idx] if "theta" in mocks else None
                    origin = f"Narcissus 3x2pt real-space mock, seed {a.mock_seed}"
                    s = as_sacc_real(
                        sacc_io.load(a.sacc, blind="none"), vals, origin, theta=th
                    )
                else:
                    bands = mocks["cl"][seed_idx]
                    origin = f"GLASS 3x2pt mock, seed {a.mock_seed}"
                    s = as_sacc(sacc_io.load(a.sacc, blind="none"), bands, origin)
                path = Path(tmp) / "mock.sacc"
                sacc_io.save(s, path, blind=blinding.NONE)
            else:
                path = Path(tmp) / "forecast.sacc"
                shutil.copy(a.sacc, path)
            result = chain(
                survey,
                path,
                a.cut,
                families,
                space=a.space,
                xi_operator=a.xi_operator,
                xi_lmax=a.lmax,
                point_mass=False if a.point_mass == "none" else a.point_mass,
                baryon_prior=a.baryon_prior,
                alignment_prior=a.alignment_prior,
                a2_prior=a.a2_prior,
                b_ta_prior=a.b_ta_prior,
                neutrino_prior=a.neutrino_prior,
                cosmology_priors=a.cosmology_priors,
                n_eff=a.n_eff,
                n_live=a.n_live,
                cores=a.cores,
                blind=a.blind,
            )
        np.savez(a.out, **result)
        print(result["summary"])
    else:
        raise SystemExit(f"unknown step {a.step}")


if __name__ == "__main__":
    main()
