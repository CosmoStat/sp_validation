# 3x2pt: source and lens catalogues -> data vector, null tests, covariance,
# chain, summary, for each run of the config's `threextwopt` block:
#
#     threextwopt:
#       output_dir: results/3x2pt
#       runs:
#         <name>:
#           survey: <recipe YAML, a sp_validation.cloe.survey.Survey>
#           blind: none                  # or a blind's name or record path; required
#           model: data                  # optional: the variation of the recipe's
#                                        # `models` for every step; a chain can fit
#                                        # another one, to the same vector and n(z)
#           catalogues:                  # one of
#             narcissus: {seeds: "1:100"}      # drawn skies; `galaxies:` names the
#                                              # real ones whose shapes they rotate, a
#                                              # release's calibrated catalogue or the
#                                              # .npz the `sources` step made of it
#             nbody: {skies: [0, 1], copies: 8, galaxies: G}   # the same from public
#                                              # N-body skies, for a recipe with a block
#                                              # `nbody` (sp_validation.mocks.nbody):
#                                              # `copies` footprints of each
#             files: {sources: S, lenses: L, randoms: R, lens_mask: M}
#                                              # without R or M, the recipe's footprint
#                                              # makes them, as for the drawn skies
#             vectors: {real: V}       # finished vectors with their covariance (SACC)
#           chains:                      # one posterior each, all from one vector per space
#             harmonic: {space: harmonic, cut: first}
#             real: {space: real, cut: first, xi_lmax: 2600}
#             lensing: {space: real, cut: first, families: "GG,GL", model: data}
#           chain: {n_eff: 4000, n_live: 2000}   # every chain's sampler settings
#           covariance_biases: first     # optional: fit the lens biases to the vector's
#                                        # clustering under this cut of the recipe and
#                                        # rebuild the covariance there, for the chains.
#                                        # A blind shifts the clustering, so a blinded
#                                        # run does this when it is unblinded
#           nulls:                       # optional
#             stars: <npz>               # for the PSF null tests
#             maps: {<property>: <HEALPix map>}
#             properties: <npz>          # columns to split the sources by
#             reference: <run>           # the drawn skies that rank this run's; a
#                                        # run of many skies ranks its own. They need the
#                                        # same `properties`, so they shear the same
#                                        # galaxies, and no chains: `chains: {}`
#
# A chain takes a cut of the recipe, a variation of its `models` if it names one, and
# the families of spectra (GG clustering, GL lensing, LL shear; all by default). Its other
# options are those of `pipeline_3x2pt chain`: xi_lmax, xi_operator, point_mass and
# baryon_prior, and in the run's `chain` block n_eff and n_live.
# Where the catalogues come from and the blind are all that tell a mock from
# data. A run's realisations are its seeds, or `data`, `data-<blind>` for a blinded
# catalogue; each has
# <output_dir>/<run>/<realisation>/<space>/vector.sacc and
# <output_dir>/<run>/<realisation>/<chain>/{chain.npz,summary.json}.
# <output_dir>/<run>/nulls.json has the null tests of all its realisations.
#
# The target `threextwopt_unblind` unblinds: it measures each blinded catalogue again,
# checks that the blind's shift gives back the vector the blinded analysis used, and
# makes the same chains from the unshifted one, all in <output_dir>/<run>/unblinded/,
# with the covariance as it was unless the run has `covariance_biases`. No other target asks for that folder.
import re
from pathlib import Path

import common
from snakemake.exceptions import WorkflowError

X3 = common._data_roots.expand(config.get("threextwopt", {}))
X3_RUNS = X3.get("runs", {})
X3_OUT = str(common._plain(X3.get("output_dir", "results/3x2pt")))
X3_RUN = X3_OUT + "/{run}"
X3_SKY = X3_RUN + "/{sky}"
X3_STEP = "python -m sp_validation.pipeline_3x2pt"
X3_MOCK = "python -m sp_validation.mocks.threextwopt"
X3_NBODY = "python -m sp_validation.mocks.nbody"

# what a chain can set, and the option of `pipeline_3x2pt chain` that takes it
X3_CHAIN_OPTIONS = dict(
    space="space",
    cut="cut",
    families="families",
    model="model",
    xi_lmax="lmax",
    xi_operator="xi-operator",
    point_mass="point-mass",
    baryon_prior="baryon-prior",
    n_eff="n-eff",
    n_live="n-live",
)

for _name, _run in X3_RUNS.items():
    for _chain, _options in {**_run["chains"], "chain": _run.get("chain", {})}.items():
        if _unknown := sorted(set(_options) - set(X3_CHAIN_OPTIONS)):
            raise WorkflowError(
                f"3x2pt run {_name}: {_chain} has unknown options {_unknown}; "
                f"a chain takes {sorted(X3_CHAIN_OPTIONS)}"
            )
    if "blind" not in _run:
        raise WorkflowError(
            f"3x2pt run {_name} declares no `blind:`; declare `blind: none` "
            "(mocks, public data) or the name of a blind"
        )
    if set(_run["catalogues"]) not in (
        {"narcissus"},
        {"nbody"},
        {"files"},
        {"vectors"},
    ):
        raise WorkflowError(
            f"3x2pt run {_name}: `catalogues` is `narcissus`, `nbody`, `files` or `vectors`"
        )
    if "covariance_biases" in _run and "vectors" in _run["catalogues"]:
        raise WorkflowError(
            f"3x2pt run {_name}: `covariance_biases` needs the catalogues, whose masks "
            "the covariance is made of; finished vectors keep theirs"
        )


def x3_run(w):
    return X3_RUNS[w.run]


def x3_blind(w):
    """The run's blind, for a step that reads shears. A missing record stops the
    workflow as it plans that step, not after hours of computing."""
    blind = x3_run(w)["blind"]
    if blind.endswith(".blind.json"):
        if not Path(common._data_roots.local(blind)).is_file():
            raise WorkflowError(f"no record of the blind at {blind}")
    else:
        catalogues = common._data_roots.load_yaml(common._blinding.REPO_CAT_CONFIG)
        record = common._blinding.open_blind(blind, catalogues).path
        # a job's `~` is its working directory, so it gets the record's full path
        blind = str(record) if record else blind
    return blind


def x3_recipe(w):
    """``first(block, key)``: what the run's recipe says, in the variation of the step
    (:func:`x3_model_name`); and the recipe's directory, where its paths start."""
    path, model = Path(x3_run(w)["survey"]), x3_model_name(w)
    recipes = [common._data_roots.load_yaml(path)]
    if "base" in recipes[0]:
        recipes.append(common._data_roots.load_yaml(path.parent / recipes[0]["base"]))
    layers = []
    while model:
        named = [r.get("models", {}).get(model, {}) for r in recipes]
        layers += named
        model = next((x["extends"] for x in named if "extends" in x), None)
    layers += recipes

    def first(block, key):
        return next((x[block][key] for x in layers if key in x.get(block, {})), None)

    return first, path.parent


def x3_tables(folder, tables):
    """The files among ``tables``, for a rule's input: an edited one remakes what was
    made with it. One on VOSpace is fetched later."""
    files = [common._plain(folder / t) for t in tables if t]
    return [str(f) for f in files if f.is_file()]


def x3_nz(w):
    """The n(z) tables of the run's recipe; without one the lenses' is a formula."""
    first, folder = x3_recipe(w)
    sources = first("sources", "nz")
    sources = sources or first("releases", first("sources", "release"))["nz"]
    return x3_tables(folder, [first("lenses", "nz"), sources])


def x3_nz_modes(w):
    """The modes of the n(z) that a chain samples. They are no input of the measurement."""
    first, folder = x3_recipe(w)
    return x3_tables(folder, [first("probe", "nz_modes")])


def x3_corrections(w):
    """The tables that the estimator adds to the clustering."""
    first, folder = x3_recipe(w)
    names = dict(real="w_correction", harmonic="cl_correction")
    return x3_tables(folder, [first("lenses", names[w.space])])


def x3_clustering_weights(w):
    """The change of the clustering between two weightings, a term of the covariance."""
    first, folder = x3_recipe(w)
    return x3_tables(folder, [first("covariance", "weights")])


def x3_blind_name(run):
    """The name a run's vectors are stamped with; `blind:` may be a record's path."""
    return Path(X3_RUNS[run]["blind"]).name.removesuffix(".blind.json")


def x3_blinded_vector(w):
    """The concealed vector that measuring again for `unblinded` must give back."""
    if w.sky != "unblinded":
        return []
    return f"{X3_OUT}/{w.run}/data-{x3_blind_name(w.run)}/{w.space}/vector.sacc"


def x3_drawn(run):
    """The settings of a run's drawn skies, None for catalogues or vectors given."""
    catalogues = X3_RUNS[run]["catalogues"]
    return catalogues.get("narcissus", catalogues.get("nbody"))


def x3_skies(run):
    """A run's realisations: the seeds of its drawn skies, or `data`, with the name of
    the blind that hides it."""
    drawn = x3_drawn(run)
    if drawn is None:
        blind = x3_blind_name(run)
        return ["data" if blind == "none" else f"data-{blind}"]
    if "skies" in drawn:
        return list(range(1, len(drawn["skies"]) * drawn["copies"] + 1))
    lo, _, hi = str(drawn["seeds"]).partition(":")
    return list(range(int(lo), int(hi or lo) + 1))


def x3_nbody_sky(w):
    """The N-body sky, and which of its footprints, that realisation `w.sky` is."""
    nbody = x3_drawn(w.run)
    i, copy = divmod(int(w.sky) - 1, nbody["copies"])
    return nbody["skies"][i], copy


def x3_file(name):
    """Catalogue `name` of a realisation: the run's file, or the one made here."""

    def path(w):
        files = x3_run(w)["catalogues"].get("files", {})
        if name in files:
            return files[name]
        shared = {"randoms": "randoms.npz", "lens_mask": "lens_mask.fits"}
        if name in shared:
            return f"{X3_OUT}/{w.run}/{shared[name]}"
        return f"{X3_OUT}/{w.run}/{w.sky}/{name}.npz"

    return path


def x3_noise_galaxies(w):
    """The source galaxies whose weights and shapes set the covariance: the
    run's sources, or the ones its drawn skies shear."""
    catalogues = x3_run(w)["catalogues"]
    if "files" in catalogues:
        return catalogues["files"]["sources"]
    given = str(x3_drawn(w.run).get("galaxies", ""))
    return given if given.endswith(".npz") else f"{X3_OUT}/{w.run}/galaxies.npz"


def x3_model_name(w):
    """The recipe's variation: the run's, or in a step about one chain its own."""
    model = x3_run(w).get("model")
    return x3_chain_config(w).get("model", model) if hasattr(w, "chain") else model


def x3_model(w):
    """The option for the recipe's variation (:func:`x3_model_name`)."""
    model = x3_model_name(w)
    return f"--model {model}" if model else ""


def x3_at(w, input):
    """The option for the lens biases a covariance is evaluated at, if it has them."""
    biases = input.get("biases")
    return f"--at {biases}" if biases else ""


def x3_chain_config(w):
    return x3_run(w)["chains"][w.chain]


def x3_vector(w):
    """The data vector a chain fits: the run's own, or the one it measures."""
    space = x3_chain_config(w)["space"]
    given = x3_run(w)["catalogues"].get("vectors")
    if given:
        return given[space]
    is_open = x3_blind_name(w.run) == "none" or w.sky == "unblinded"
    rebuilt = is_open and "covariance_biases" in x3_run(w)
    name = "vector_new_covariance" if rebuilt else "vector"
    return f"{X3_OUT}/{w.run}/{w.sky}/{space}/{name}.sacc"


def x3_chain_options(w):
    options = dict(cut="first", model=x3_model_name(w), **x3_run(w).get("chain", {}))
    options.update(x3_chain_config(w))
    return " ".join(
        f"--{X3_CHAIN_OPTIONS[k]} {v}" for k, v in options.items() if v is not None
    )


def x3_bias_lmax(w):
    """The band limit of the clustering that the lens biases fit: the chains' own."""
    chains = x3_run(w)["chains"].values()
    limits = [c.get("xi_lmax") for c in chains if c["space"] == w.space == "real"]
    limit = next((x for x in limits if x), None)
    return f"--lmax {limit}" if limit else ""


def x3_nulls(run):
    return X3_RUNS[run].get("nulls") or {}


def x3_null_files(run, ranked=None):
    """What the null tests of a run's skies read, in the spaces of its own chains or of
    those of the run ``ranked`` among them."""
    chains = X3_RUNS[ranked or run]["chains"].values()
    given = x3_nulls(run)
    kinds = [f"{s}/nulls.npz" for s in sorted({c["space"] for c in chains})]
    if any(given.get(k) for k in ("stars", "maps", "properties")):
        kinds.append("catalogue/nulls.npz")
    return [f"{X3_OUT}/{run}/{sky}/{k}" for sky in x3_skies(run) for k in kinds]


def x3_null_cut(run):
    """The cut whose discarded scales the shear ratios use: that of the first real chain
    that fits the lensing, of the run or of the one ranked among its skies."""
    ranked = [r for r in X3_RUNS if x3_nulls(r).get("reference") == run]
    for r in (run, *ranked):
        for c in X3_RUNS[r]["chains"].values():
            if c["space"] == "real" and "GL" in c.get("families", "GG,GL,LL"):
                return c.get("cut", "first")
    return "first"


def x3_null_skies(run):
    return " ".join(f"{X3_OUT}/{run}/{sky}" for sky in x3_skies(run)) if run else ""


wildcard_constraints:
    # a file of another run's folder is an input like any other, not one to make
    run="|".join(map(re.escape, X3_RUNS)) or "none",
    real=r"\d+",
    sky=r"\d+|data(-[A-Za-z0-9_.-]+)?|unblinded",
    space="harmonic|real",
    chain=r"[A-Za-z0-9_-]+",


rule threextwopt:
    input:
        [
            f"{X3_OUT}/{run}/{sky}/{chain}/summary.json"
            for run, r in X3_RUNS.items()
            for sky in x3_skies(run)
            for chain in r["chains"]
        ],
        [
            f"{X3_OUT}/{run}/{kind}_{chain}.json"
            for run, r in X3_RUNS.items()
            # a blinded rehearsal has no input to recover
            if len(x3_skies(run)) > 1 and r["blind"] == "none"
            for chain in r["chains"]
            # the N-body skies have no exact spectra to score their vectors against
            for kind in (
                ("recovery",)
                if "nbody" in r["catalogues"]
                else ("recovery", "vectors")
            )
        ],
        [
            f"{X3_OUT}/{run}/nulls.json"
            for run, r in X3_RUNS.items()
            if r["chains"] and len(x3_skies(run)) > 1 or x3_nulls(run).get("reference")
        ],


rule threextwopt_vectors:
    input:
        [
            f"{X3_OUT}/{run}/{sky}/{space}/vector.sacc"
            for run, r in X3_RUNS.items()
            if "vectors" not in r["catalogues"]
            for sky in x3_skies(run)
            for space in sorted({c["space"] for c in r["chains"].values()})
        ],


rule threextwopt_unblind:
    input:
        [
            f"{X3_OUT}/{run}/unblinded/{chain}/summary.json"
            for run, r in X3_RUNS.items()
            if "files" in r["catalogues"] and x3_blind_name(run) != "none"
            for chain in r["chains"]
        ],


# ---- the drawn skies ------------------------------------------------------- #
rule x3_galaxies:
    """The source galaxies the mocks shear: a release's, or drawn from the
    survey's densities, shape noise and footprint."""
    input:
        survey=lambda w: x3_run(w)["survey"],
    output:
        X3_RUN + "/galaxies.npz",
    resources:
        mem_mb=64000,
        runtime=60,
    params:
        model=x3_model,
        catalogue=lambda w: (
            "--catalogue " + g if (g := x3_drawn(w.run).get("galaxies")) else ""
        ),
    shell:
        X3_MOCK
        + " sources {input.survey} {params.model} {params.catalogue} --out {output}"


rule x3_lens_mask:
    input:
        survey=lambda w: x3_run(w)["survey"],
    output:
        X3_RUN + "/lens_mask.fits",
    resources:
        mem_mb=16000,
        runtime=30,
    params:
        model=x3_model,
    shell:
        X3_MOCK + " lens-mask {input.survey} {params.model} --out {output}"


rule x3_randoms:
    input:
        survey=lambda w: x3_run(w)["survey"],
    output:
        X3_RUN + "/randoms.npz",
    resources:
        mem_mb=32000,
        runtime=30,
    params:
        model=x3_model,
    shell:
        X3_MOCK + " randoms {input.survey} {params.model} --out {output}"


rule x3_shells:
    """Spectra of the matter shells, and their mixing into the survey's fields."""
    input:
        survey=lambda w: x3_run(w)["survey"],
        nz=x3_nz,
    output:
        X3_RUN + "/shells.npz",
    threads: 16
    resources:
        cpus_per_task=16,
        mem_mb=64000,
        runtime=120,
    params:
        model=x3_model,
    shell:
        X3_MOCK + " shells {input.survey} {params.model} --out {output}"


rule x3_gaussian_spectra:
    input:
        survey=lambda w: x3_run(w)["survey"],
        shells=rules.x3_shells.output,
        covariance=X3_RUN + "/harmonic/gaussian.npz",
    output:
        X3_RUN + "/gls.npz",
    threads: 48
    resources:
        cpus_per_task=48,
        mem_mb=200000,
        runtime=120,
    params:
        model=x3_model,
    shell:
        X3_MOCK + " gls {input.survey} {params.model} --shells {input.shells}"
        " --covariance {input.covariance} --processes {threads} --out {output}"


rule x3_nbody_occupation:
    """The galaxies each halo mass holds, from the halos of all the run's N-body skies."""
    input:
        survey=lambda w: x3_run(w)["survey"],
        nz=x3_nz,
    output:
        X3_RUN + "/nbody/occupation.json",
    resources:
        mem_mb=64000,
        runtime=60,
    params:
        model=x3_model,
        skies=lambda w: x3_drawn(w.run)["skies"],
    shell:
        X3_NBODY + " hod {input.survey} {params.model} --real {params.skies} --out {output}"


rule x3_nbody_shears:
    input:
        survey=lambda w: x3_run(w)["survey"],
        nz=x3_nz,
    output:
        X3_RUN + "/nbody/shears_{real}.npz",
    threads: 32
    resources:
        cpus_per_task=32,
        mem_mb=100000,
        runtime=120,
    params:
        model=x3_model,
    shell:
        X3_NBODY + " sources {input.survey} {params.model} --real {wildcards.real} --out {output}"


rule x3_nbody_lenses:
    input:
        survey=lambda w: x3_run(w)["survey"],
        nz=x3_nz,
        occupation=rules.x3_nbody_occupation.output,
    output:
        X3_RUN + "/nbody/lenses_{real}.npz",
    threads: 32
    resources:
        cpus_per_task=32,
        mem_mb=120000,
        runtime=120,
    params:
        model=x3_model,
    shell:
        X3_NBODY + " lenses {input.survey} {params.model} --real {wildcards.real}"
        " --hod {input.occupation} --out {output}"


def x3_sky_inputs(w):
    given = dict(survey=x3_run(w)["survey"], galaxies=x3_noise_galaxies(w))
    if "nbody" in x3_run(w)["catalogues"]:
        full = f"{X3_OUT}/{w.run}/nbody/{{}}_{x3_nbody_sky(w)[0]}.npz"
        return dict(given, shears=full.format("shears"), lenses=full.format("lenses"))
    shared = {k: f"{X3_OUT}/{w.run}/{k}.npz" for k in ("shells", "gls")}
    return dict(given, **shared)


def x3_sky_command(w, input):
    if "nbody" in x3_run(w)["catalogues"]:
        return (
            f"{X3_NBODY} catalogues {input.survey} {x3_model(w)} --shear {input.shears}"
            f" --lenses {input.lenses} --galaxies {input.galaxies}"
            f" --copy {x3_nbody_sky(w)[1]} --blind {x3_run(w)['blind']}"
        )
    return (
        f"{X3_MOCK} catalogues {input.survey} {x3_model(w)} --shells {input.shells}"
        f" --gls {input.gls} --sources {input.galaxies} --blind {x3_run(w)['blind']}"
    )


rule x3_clip:
    """What clipping the lens density at zero takes out of its spectra."""
    input:
        survey=lambda w: x3_run(w)["survey"],
        shells=rules.x3_shells.output,
        gls=rules.x3_gaussian_spectra.output,
    output:
        X3_RUN + "/clip.npz",
    threads: 24
    resources:
        cpus_per_task=24,
        mem_mb=120000,
        runtime=60,
    params:
        model=x3_model,
    shell:
        X3_MOCK + " clip {input.survey} {params.model} --shells {input.shells}"
        " --gls {input.gls} --out {output}"


rule x3_sky:
    """One drawn sky, Narcissus's or a footprint of an N-body one, as a source and a
    lens catalogue."""
    input:
        unpack(x3_sky_inputs),
    output:
        sources=temp(X3_SKY + "/sources.npz"),
        lenses=temp(X3_SKY + "/lenses.npz"),
    wildcard_constraints:
        sky=r"\d+",
    threads: 24
    resources:
        cpus_per_task=24,
        mem_mb=120000,
        runtime=120,
    params:
        command=x3_sky_command,
    shell:
        "{params.command} --seed {wildcards.sky}"
        " --out {output.sources} --lenses-out {output.lenses}"


# ---- theory and covariance -------------------------------------------------- #
rule x3_spectra:
    input:
        survey=lambda w: x3_run(w)["survey"],
        nz=x3_nz,
    output:
        X3_RUN + "/spectra.npz",
    threads: 16
    resources:
        cpus_per_task=16,
        mem_mb=32000,
        runtime=30,
    params:
        model=x3_model,
    shell:
        X3_STEP + " spectra {input.survey} {params.model} --out {output}"


rule x3_masks:
    """The estimator's masks, noise-variance maps, noise bias and normalisation."""
    input:
        survey=lambda w: x3_run(w)["survey"],
        galaxies=x3_noise_galaxies,
        lens_mask=x3_file("lens_mask"),
    output:
        X3_RUN + "/masks.npz",
    threads: 24
    resources:
        cpus_per_task=24,
        mem_mb=120000,
        runtime=120,
    params:
        model=x3_model,
    shell:
        X3_STEP + " masks {input.survey} {params.model}"
        " --sources {input.galaxies} --lens-mask {input.lens_mask} --out {output}"


rule x3_gaussian:
    input:
        survey=lambda w: x3_run(w)["survey"],
        masks=rules.x3_masks.output,
        spectra=rules.x3_spectra.output,
        # their noise is in the real-space estimator; harmonic space uses the mask
        randoms=lambda w: x3_file("randoms")(w) if w.space == "real" else [],
        lens_mask=x3_file("lens_mask"),
    output:
        X3_RUN + "/{space}/gaussian.npz",
    threads: 48
    resources:
        cpus_per_task=48,
        mem_mb=250000,
        runtime=240,
    params:
        model=x3_model,
        randoms=lambda w, input: (
            f"--randoms {input.randoms} --lens-mask {input.lens_mask}"
            if input.randoms
            else ""
        ),
        at=x3_at,
        step=lambda w: {
            "harmonic": "covariance --bandpowers coupled",
            "real": "covariance-real",
        }[w.space],
    shell:
        X3_STEP + " {params.step} {input.survey} {params.model}"
        " {params.randoms} --masks {input.masks} --spectra {input.spectra} {params.at}"
        " --out {output}"


rule x3_super_sample:
    input:
        survey=lambda w: x3_run(w)["survey"],
        masks=rules.x3_masks.output,
        gaussian=X3_RUN + "/{space}/gaussian.npz",
        weights=x3_clustering_weights,
    output:
        X3_RUN + "/{space}/super_sample.npz",
    threads: 48
    resources:
        cpus_per_task=48,
        mem_mb=250000,
        runtime=240,
    params:
        model=x3_model,
        at=x3_at,
        step=lambda w: {"harmonic": "ssc", "real": "ssc-real"}[w.space],
    shell:
        X3_STEP + " {params.step} {input.survey} {params.model}"
        " --masks {input.masks} --covariance {input.gaussian} {params.at} --out {output}"


# ---- one realisation: data vector, chain, summary --------------------------- #
rule x3_measure:
    """The data vector, concealed under the run's blind before it is written, and
    the statistics of the same measurement that hold no signal."""
    input:
        survey=lambda w: x3_run(w)["survey"],
        nz=x3_nz,  # the vector carries it, and the blind's shift is predicted with it
        corrections=x3_corrections,
        sources=x3_file("sources"),
        lenses=x3_file("lenses"),
        randoms=x3_file("randoms"),
        lens_mask=x3_file("lens_mask"),
        spectra=rules.x3_spectra.output[0],
        gaussian=X3_RUN + "/{space}/gaussian.npz",
        super_sample=X3_RUN + "/{space}/super_sample.npz",
        blinded=x3_blinded_vector,
    output:
        vector=X3_SKY + "/{space}/vector.sacc",
        nulls=X3_SKY + "/{space}/nulls.npz",
    threads: 48
    resources:
        cpus_per_task=48,
        mem_mb=200000,
        runtime=360,
    params:
        model=x3_model,
        blind=x3_blind,
        unblind=lambda w, input: f"--unblind {input.blinded}" if input.blinded else "",
        cut=lambda w: x3_null_cut(w.run),
    shell:
        "python -m sp_validation.measure_3x2pt {input.survey} {params.model} --space {wildcards.space}"
        " --sources {input.sources} --lenses {input.lenses} --randoms {input.randoms}"
        " --lens-mask {input.lens_mask} --covariance {input.gaussian}"
        " --ssc {input.super_sample} --spectra {input.spectra} --threads {threads} --blind {params.blind} {params.unblind}"
        " --origin '{wildcards.run}, realisation {wildcards.sky}' --nulls {output.nulls}"
        " --null-cut {params.cut} --out {output.vector}"


rule x3_lens_biases:
    """The lens biases that fit the vector's own clustering."""
    input:
        survey=lambda w: x3_run(w)["survey"],
        vector=rules.x3_measure.output.vector,
    output:
        X3_SKY + "/{space}/lens_biases.json",
    params:
        model=x3_model,
        cut=lambda w: x3_run(w)["covariance_biases"],
        lmax=x3_bias_lmax,
    threads: 16
    resources:
        cpus_per_task=16,
        mem_mb=32000,
        runtime=60,
    shell:
        X3_STEP + " lens-biases {input.survey} {params.model} --space {wildcards.space}"
        " --sacc {input.vector} --cut {params.cut} {params.lmax} --out {output}"


use rule x3_gaussian as x3_gaussian_at_biases with:
    input:
        **dict(rules.x3_gaussian.input.items()),
        biases=rules.x3_lens_biases.output,
    output:
        X3_SKY + "/{space}/gaussian.npz",


use rule x3_super_sample as x3_super_sample_at_biases with:
    input:
        **dict(rules.x3_super_sample.input.items()),
        biases=rules.x3_lens_biases.output,
    output:
        X3_SKY + "/{space}/super_sample.npz",


rule x3_new_covariance:
    """The same vector with the covariance at its lens biases."""
    input:
        survey=lambda w: x3_run(w)["survey"],
        vector=rules.x3_measure.output.vector,
        biases=rules.x3_lens_biases.output,
        gaussian=rules.x3_gaussian_at_biases.output,
        super_sample=rules.x3_super_sample_at_biases.output,
    output:
        X3_SKY + "/{space}/vector_new_covariance.sacc",
    params:
        model=x3_model,
    resources:
        mem_mb=16000,
        runtime=15,
    shell:
        X3_STEP + " new-covariance {input.survey} {params.model} --sacc {input.vector}"
        " --covariance {input.gaussian} --ssc {input.super_sample} --at {input.biases} --out {output}"


rule x3_chain:
    input:
        survey=lambda w: x3_run(w)["survey"],
        vector=x3_vector,
        nz=x3_nz,
        nz_modes=x3_nz_modes,
    output:
        X3_SKY + "/{chain}/chain.npz",
    threads: 48
    resources:
        cpus_per_task=48,
        mem_mb=120000,
        runtime=720,
    params:
        blind=lambda w: "none" if w.sky == "unblinded" else x3_run(w)["blind"],
        options=x3_chain_options,
    shell:
        "OMP_NUM_THREADS=1 " + X3_STEP + " chain {input.survey}"
        " --sacc {input.vector} --blind {params.blind} {params.options}"
        " --cores {threads} --out {output}"


rule x3_summary:
    input:
        chain=rules.x3_chain.output,
    output:
        X3_SKY + "/{chain}/summary.json",
    resources:
        cpus_per_task=1,
        mem_mb=8000,
        runtime=15,
    shell:
        X3_STEP + " constraints chain={input.chain} --out {output}"


# ---- an ensemble against its input ------------------------------------------ #
rule x3_recovery:
    """Pulls and coverage of every parameter over a run's drawn skies."""
    input:
        survey=lambda w: x3_run(w)["survey"],
        spectra=rules.x3_spectra.output,
        chains=lambda w: [
            f"{X3_OUT}/{w.run}/{sky}/{w.chain}/chain.npz" for sky in x3_skies(w.run)
        ],
    output:
        chains=X3_RUN + "/chains_{chain}.npz",
        score=X3_RUN + "/recovery_{chain}.json",
    params:
        model=x3_model,
    shell:
        "python -m sp_validation.recovery_3x2pt collect {input.survey} {params.model}"
        " --spectra {input.spectra} --out {output.chains} {input.chains} && "
        "python -m sp_validation.recovery_3x2pt score {input.survey} {params.model}"
        " --chains {output.chains} --out {output.score}"


rule x3_vectors:
    """The drawn skies' vectors, under a chain's cut, against their covariance."""
    input:
        survey=lambda w: x3_run(w)["survey"],
        spectra=rules.x3_spectra.output,
        gls=rules.x3_gaussian_spectra.output,
        clip=rules.x3_clip.output,
        vectors=lambda w: [
            f"{X3_OUT}/{w.run}/{sky}/{x3_chain_config(w)['space']}/vector.sacc"
            for sky in x3_skies(w.run)
        ],
    output:
        X3_RUN + "/vectors_{chain}.json",
    resources:
        mem_mb=32000,
        runtime=60,
    params:
        model=x3_model,
        space=lambda w: x3_chain_config(w)["space"],
        cut=lambda w: x3_chain_config(w).get("cut", "first"),
        families=lambda w: x3_chain_config(w).get("families", "GG,GL,LL"),
    shell:
        "python -m sp_validation.recovery_3x2pt vectors {input.survey} {params.model}"
        " --spectra {input.spectra} --gls {input.gls} --clip {input.clip}"
        " --space {params.space}"
        " --cut {params.cut} --families {params.families} --out {output} {input.vectors}"


# ---- null tests -------------------------------------------------------------- #
rule x3_catalogue_nulls:
    """The lens densities and shears against survey properties and stars, and the
    sources split by theirs."""
    input:
        survey=lambda w: x3_run(w)["survey"],
        sources=x3_file("sources"),
        lenses=x3_file("lenses"),
        lens_mask=x3_file("lens_mask"),
        stars=lambda w: x3_nulls(w.run).get("stars") or [],
        maps=lambda w: list(x3_nulls(w.run).get("maps", {}).values()),
        properties=lambda w: x3_nulls(w.run).get("properties") or [],
    output:
        X3_SKY + "/catalogue/nulls.npz",
    threads: 48
    resources:
        cpus_per_task=48,
        mem_mb=120000,
        runtime=360,
    params:
        model=x3_model,
        stars=lambda w, input: f"--stars {input.stars}" if input.stars else "",
        maps=lambda w: " ".join(
            f"{k}={v}" for k, v in x3_nulls(w.run).get("maps", {}).items()
        ),
        properties=lambda w, input: (
            f"--properties {input.properties}" if input.properties else ""
        ),
        blind=x3_blind,
    shell:
        "python -m sp_validation.null_tests_3x2pt catalogue {input.survey} {params.model}"
        " --sources {input.sources} --lenses {input.lenses}"
        " --lens-mask {input.lens_mask} {params.stars} --maps {params.maps}"
        " {params.properties}"
        " --blind {params.blind} --threads {threads} --out {output}"


rule x3_null_tests:
    """Every null test's p-value: its rank among drawn skies."""
    input:
        lambda w: x3_null_files(w.run),
        lambda w: (
            x3_null_files(r, w.run)
            if (r := x3_nulls(w.run).get("reference"))
            else []
        ),
    output:
        X3_RUN + "/nulls.json",
    resources:
        mem_mb=32000,
        runtime=30,
    params:
        skies=lambda w: x3_null_skies(w.run),
        reference=lambda w: x3_null_skies(x3_nulls(w.run).get("reference")),
    shell:
        "python -m sp_validation.null_tests_3x2pt score"
        " --skies {params.skies} --reference {params.reference} --out {output}"


localrules:
    threextwopt,
    threextwopt_unblind,
    threextwopt_vectors,
