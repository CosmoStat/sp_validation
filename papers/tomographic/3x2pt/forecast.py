"""The harmonic 3x2pt forecast of the UNIONS v2 x LSx survey, step by step: the
recipes of this paper's analysis (``astra.yaml``), run from this directory.

Each step reads the survey recipe (``config/unions_v2_lsx.yaml``, a
:class:`sp_validation.cloe.survey.Survey`) and the products of the steps before
it, and writes one file::

    python forecast.py masks      RECIPE [--sources SOURCES --lens-mask L] --out masks.npz
    python forecast.py spectra    RECIPE --out spectra.npz
    python forecast.py covariance RECIPE --masks M --spectra S --bandpowers coupled --out cov.npz
    python forecast.py ssc        RECIPE --masks M --covariance C --out ssc.npz
    python forecast.py sacc       RECIPE --spectra S --covariance C --ssc X [--windows V] --out forecast.sacc
    python forecast.py fisher     RECIPE --sacc F --cut first [--families LL] --out fisher.json
    python forecast.py chain      RECIPE --sacc F --cut first [--mocks G --mock-seed 1] --out chain.npz
    python forecast.py constraints --out constraints.json NAME=FILE ...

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
super-sample term (run it with ``OMP_NUM_THREADS=1``: its worker processes fork
after pyccl has run). ``sacc`` is the noiseless data vector, the windows applied
to those spectra, as a SACC with lens and source tracers, windows and
covariance, stamped unblinded; ``--windows`` takes the windows from a measured
SACC instead. A chain on the catalogue mocks needs that: the covariance on their
masks smooths each source bin's density (:func:`catalogue_masks`), which moves
its shear windows by 2% from the estimator's. ``fisher`` and ``chain`` read that SACC under the
recipe's scale cut ``--cut``, for spectrum families ``GG,GL,LL`` (default all);
with ``--mocks`` a chain fits one seed of the GLASS mocks
(:mod:`sp_validation.mocks.glass_3x2pt`: the map mocks with the forecast's
SACC, the catalogue mocks with one that has their measured windows) in place of the noiseless vector. ``recovery.py`` reads
an ensemble of such chains. A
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
from pathlib import Path

import numpy as np

from sp_validation import blinding, sacc_io
from sp_validation.cloe.survey import Survey

FAMILIES = ("GG", "GL", "LL")
DERIVED = ("sigma8", "S8", "Omega_m")


def spectra(survey):
    """(n_pair, lmax + 1) C_ell of :attr:`Survey.pairs` at :attr:`Survey.truth`, with
    every prefactor (spin-2, magnification), as the likelihood predicts them."""
    from sp_validation import cloe

    labels = [tuple(map(survey.label, p)) for p in survey.pairs]
    nz = {survey.label(f): (survey.z, n) for f, n in survey.nz.items()}
    return cloe.predict_cl(
        survey.truth,
        labels,
        nz,
        survey["lmax"],
        ia_z_pivot=survey["probe"]["ia_z_pivot"],
        magnification=survey["probe"]["magnification"],
        engine=survey["probe"]["engine"],
    )


def measured_windows(survey, s):
    """(n_pair, n_band, lmax + 1) bandpower windows of SACC ``s``."""
    n = survey["bands"]["n"]
    rows = np.arange(len(survey.pairs) * n).reshape(-1, n)
    return np.array([s.get_bandpower_windows(r).weight.T for r in rows])


def fisher(survey, s, cut, families=FAMILIES):
    """Fisher widths of sigma8, S8 and Omega_m from SACC ``s`` under the recipe's
    cut ``cut``, with the priors' widths (flat: (max - min) / sqrt 12) added."""
    import jax
    import jax.numpy as jnp

    from sp_validation.cloe.probe import build_model as build

    priors = survey.priors
    model = build(
        survey.probe(),
        dict(survey["cuts"][cut], families=list(families)),
        s,
        list(priors),
        dict(m_nu=survey["cosmology"]["m_nu"]),
    )
    theta = jnp.asarray([survey.truth[n] for n in model.names])
    jac = np.asarray(jax.jacfwd(model.model)(theta))

    def width(p):
        return p["scale"] if p["dist"] == "norm" else (p["max"] - p["min"]) / 12**0.5

    prior = np.diag([width(priors[n]) ** -2 for n in model.names])
    cov = np.linalg.inv(jac.T @ model.icov @ jac + prior)
    d = np.asarray(jax.jacobian(model.derived)(theta))
    sd = np.sqrt(np.diag(d @ cov @ d.T))
    return dict(zip(model.DERIVED, sd.tolist()), bands=len(model.data))


def chain(
    survey,
    sacc_path,
    cut,
    families=FAMILIES,
    *,
    n_eff=4000,
    n_live=2000,
    seed=1,
    cores=64,
):
    """A nautilus chain through cloerun on the SACC at ``sacc_path``
    (:mod:`sp_validation.cloe.probe`): cloerun's samples and columns, the run
    configuration, the wall time, and ``summary`` (posterior mean and standard
    deviation of sigma8, S8, Omega_m; effective sample size)."""
    import yaml
    from cloerun._core.config import RunConfig
    from cloerun.chain import run_chain

    tmp = Path(sacc_path).parent
    cfg = dict(
        probe=survey.probe(),
        data=dict(sacc=str(Path(sacc_path).resolve()), expect_blind="none"),
        scale_cuts=dict(survey["cuts"][cut], families=list(families)),
        prune_parameters=True,
        fixed_parameters=dict(m_nu=survey["cosmology"]["m_nu"]),
        sampled_parameters=survey.priors,
        derived_outputs=list(DERIVED),
        sampler=dict(
            kind="nautilus",
            settings=dict(
                n_live=n_live,
                n_batch=1000,
                vectorized=True,
                pool=[cores, 32],
                seed=seed,
                filepath=str(tmp / "nautilus.hdf5"),
                resume=False,
            ),
            run_settings=dict(n_eff=n_eff, discard_exploration=True, verbose=True),
        ),
        output=dict(directory=str(tmp), name="chain"),
    )
    path = tmp / "run.yaml"
    path.write_text(yaml.safe_dump(json.loads(json.dumps(cfg, default=float))))
    start = time.time()
    result = run_chain(RunConfig.from_yaml(str(path)))
    wall = time.time() - start
    columns = list(result.columns)
    lw = result.samples[:, columns.index("logweight")]
    w = np.exp(lw - lw.max())
    w /= w.sum()
    summary = dict(wall=wall, n_eff=float(1 / np.sum(w**2)))
    for k in DERIVED:
        x = result.samples[:, columns.index(k)]
        m = float(w @ x)
        summary[k] = [m, float(np.sqrt(w @ (x - m) ** 2))]
    return dict(
        samples=result.samples,
        columns=np.array(columns),
        config=path.read_text(),
        wall=wall,
        summary=json.dumps(summary),
    )


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python forecast.py")
    ap.add_argument("step")
    ap.add_argument("recipe")
    ap.add_argument("files", nargs="*", help="constraints: NAME=FILE ...")
    ap.add_argument("--out", type=Path, required=True)
    for name in ("nz", "survey", "footprint", "masks", "spectra", "covariance"):
        ap.add_argument(f"--{name}")
    for name in ("ssc", "sacc", "mocks", "cut", "sources", "lens-mask", "windows"):
        ap.add_argument(f"--{name}")
    ap.add_argument("--bandpowers", choices=("coupled", "decoupled"))
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--processes", type=int, default=48)
    ap.add_argument("--cores", type=int, default=64)
    ap.add_argument("--n-eff", type=int, default=4000)
    ap.add_argument("--n-live", type=int, default=2000)
    ap.add_argument("--mock-seed", type=int, default=1)
    a = ap.parse_args(argv)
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
    survey = Survey.load(a.recipe, nz=a.nz, survey=a.survey, footprint=a.footprint)
    families = a.families.split(",")

    if a.step == "masks":
        if a.sources:
            from sp_validation import measure_3x2pt
            from sp_validation.cloe.covariance import catalogue_masks

            import healpy as hp

            masks, bias, norm, shot = catalogue_masks(
                survey, measure_3x2pt.load(a.sources), hp.read_map(a.lens_mask)
            )
            np.savez(
                a.out,
                **masks,
                noise=[bias[f] for f in survey.fields],
                norm=[norm[p] for p in survey.pairs],
                shot=json.dumps(shot),
            )
        else:
            np.savez(a.out, **survey.masks())
    elif a.step == "spectra":
        cl, derived = spectra(survey)
        np.savez(a.out, cl=cl, **derived)
        print("derived at the input point", derived)
    elif a.step == "covariance":
        from sp_validation.cloe import covariance as cv

        masks = dict(np.load(a.masks))
        given, norm = masks.pop("noise", None), masks.pop("norm", None)
        shot = json.loads(str(masks.pop("shot", "{}")))
        noise = cv.noise(survey, masks)
        if given is not None:
            noise = dict(zip(survey.fields, given))
        if norm is not None:
            norm = dict(zip(survey.pairs, norm))
        cl = np.load(a.spectra)["cl"]
        with tempfile.TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR")) as tmp:
            couplings = cv.Couplings(masks, survey["lmax"], tmp, shot)
            op = cv.operators(survey, masks, couplings, norm)
            gauss = cv.gaussian(survey, masks, cl, couplings, a.processes, noise, norm)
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
        from sp_validation.cloe.covariance import super_sample

        masks = dict(np.load(a.masks))
        op = np.load(a.covariance)["op"]
        np.savez(a.out, ssc=super_sample(survey, masks, op, a.processes))
    elif a.step == "sacc":
        g = np.load(a.covariance)
        cl = np.load(a.spectra)["cl"]
        op = g["op"]
        if a.windows:
            op = measured_windows(survey, sacc_io.load(a.windows, blind="none"))
        bands = np.einsum("pbl,pl->pb", op, cl)
        cov = g["gauss"] + np.load(a.ssc)["ssc"]
        meta = dict(
            origin="noiseless forecast",
            covariance="Gaussian iNKA + SSC",
            bandpowers=str(g["bandpowers"]),
        )
        s = survey.sacc(bands, op, cov, meta)
        sacc_io.save(s, a.out, blind=blinding.NONE)
    elif a.step == "fisher":
        s = sacc_io.load(a.sacc, blind="none")
        result = fisher(survey, s, a.cut, families)
        a.out.write_text(json.dumps(result))
        print(result)
    elif a.step == "chain":
        with tempfile.TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR")) as tmp:
            path = a.sacc
            if a.mocks:
                from sp_validation.mocks.glass_3x2pt import as_sacc

                mocks = np.load(a.mocks)
                bands = mocks["cl"][list(mocks["seeds"]).index(a.mock_seed)]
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
                n_eff=a.n_eff,
                n_live=a.n_live,
                cores=a.cores,
            )
        np.savez(a.out, **result)
        print(result["summary"])
    else:
        raise SystemExit(f"unknown step {a.step}")


if __name__ == "__main__":
    main()
