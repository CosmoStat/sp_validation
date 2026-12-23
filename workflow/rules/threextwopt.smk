# 3x2pt: source and lens catalogues -> data vector, null tests, covariance,
# chain, summary, for each run of the config's `threextwopt` block:
#
#     threextwopt:
#       output_dir: results/3x2pt
#       runs:
#         <name>:
#           survey: <recipe YAML, a sp_validation.cloe.survey.Survey>
#           blind: none                  # or the name of a blind; required
#           catalogues:                  # one of
#             narcissus: {seeds: "1:100"}      # drawn skies; `galaxies:` names the
#                                              # real ones whose shapes they rotate, a
#                                              # release's calibrated catalogue or the
#                                              # .npz the `sources` step made of it
#             files: {sources: S, lenses: L, randoms: R, lens_mask: M}
#           spaces:
#             harmonic: {cut: first}
#             real: {cut: first, xi_lmax: 2600}
#           chain: {n_eff: 4000, n_live: 2000}
#           nulls:                       # optional
#             stars: <npz>               # for the PSF null tests
#             maps: {<property>: <HEALPix map>}
#             reference: <run>           # the drawn skies that rank this run's; a
#                                        # run of many skies ranks its own
#
# Where the catalogues come from and the blind are all that tell a mock from
# data. A run's realisations are its seeds, or the one named `data`; each has
# <output_dir>/<run>/<realisation>/<space>/{vector.sacc,chain.npz,summary.json},
# and <output_dir>/<run>/nulls.json has the null tests of them all.
import common
from snakemake.exceptions import WorkflowError

X3 = config.get("threextwopt", {})
X3_RUNS = X3.get("runs", {})
X3_OUT = str(common._plain(X3.get("output_dir", "results/3x2pt")))
X3_RUN = X3_OUT + "/{run}"
X3_SKY = X3_RUN + "/{sky}"
X3_FILES = ("sources", "lenses", "randoms", "lens_mask")
X3_STEP = "python -m sp_validation.pipeline_3x2pt"
X3_MOCK = "python -m sp_validation.mocks.threextwopt"

for _name, _run in X3_RUNS.items():
    if "blind" not in _run:
        raise WorkflowError(
            f"3x2pt run {_name} declares no `blind:`; declare `blind: none` "
            "(mocks, public data) or the name of a blind"
        )
    if set(_run["catalogues"]) not in ({"narcissus"}, {"files"}):
        raise WorkflowError(
            f"3x2pt run {_name}: `catalogues` is either `narcissus` or `files`"
        )


def x3_run(w):
    return X3_RUNS[w.run]


def x3_skies(run):
    """A run's realisations: the seeds of its drawn skies, or `data`."""
    drawn = X3_RUNS[run]["catalogues"].get("narcissus")
    if drawn is None:
        return ["data"]
    lo, _, hi = str(drawn["seeds"]).partition(":")
    return list(range(int(lo), int(hi or lo) + 1))


def x3_file(name):
    """Catalogue `name` of a realisation: the run's file, or the one it draws."""

    def path(w):
        files = x3_run(w)["catalogues"].get("files")
        if files:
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
    given = str(catalogues["narcissus"].get("galaxies", ""))
    return given if given.endswith(".npz") else f"{X3_OUT}/{w.run}/galaxies.npz"


def x3_space(w, key, default=None):
    return (x3_run(w)["spaces"][w.space] or {}).get(key, default)


def x3_targets(name):
    return [
        f"{X3_OUT}/{run}/{sky}/{space}/{name}"
        for run, r in X3_RUNS.items()
        for sky in x3_skies(run)
        for space in r["spaces"]
    ]


def x3_nulls(run):
    return X3_RUNS[run].get("nulls") or {}


def x3_null_files(run):
    """What the null tests of a run's skies read."""
    spaces = list(X3_RUNS[run]["spaces"])
    given = x3_nulls(run)
    kinds = [f"{s}/nulls.npz" for s in spaces]
    kinds += ["real/vector.sacc"] if "real" in spaces else []
    kinds += ["catalogue/nulls.npz"] if given.get("stars") or given.get("maps") else []
    return [f"{X3_OUT}/{run}/{sky}/{k}" for sky in x3_skies(run) for k in kinds]


def x3_null_skies(run):
    return " ".join(f"{X3_OUT}/{run}/{sky}" for sky in x3_skies(run)) if run else ""


wildcard_constraints:
    run=r"[A-Za-z0-9_.-]+",
    sky=r"\d+|data",
    space="harmonic|real",


rule threextwopt:
    input:
        x3_targets("summary.json"),
        [
            f"{X3_OUT}/{run}/{kind}_{space}.json"
            for run, r in X3_RUNS.items()
            if len(x3_skies(run)) > 1
            for space in r["spaces"]
            for kind in ("recovery", "vectors")
        ],
        [
            f"{X3_OUT}/{run}/nulls.json"
            for run in X3_RUNS
            if len(x3_skies(run)) > 1 or x3_nulls(run).get("reference")
        ],


rule threextwopt_vectors:
    input:
        x3_targets("vector.sacc"),


# ---- the drawn skies ------------------------------------------------------- #
rule x3_galaxies:
    """The source galaxies the mocks shear: a release's, or drawn from the
    survey's densities, shape noise and footprint."""
    input:
        survey=lambda w: x3_run(w)["survey"],
    output:
        X3_RUN + "/galaxies.npz",
    params:
        catalogue=lambda w: (
            "--catalogue " + g
            if (g := x3_run(w)["catalogues"]["narcissus"].get("galaxies"))
            else ""
        ),
    resources:
        mem_mb=64000,
        runtime=60,
    shell:
        X3_MOCK + " sources {input.survey} {params.catalogue} --out {output}"


rule x3_lens_mask:
    input:
        survey=lambda w: x3_run(w)["survey"],
    output:
        X3_RUN + "/lens_mask.fits",
    resources:
        mem_mb=16000,
        runtime=30,
    shell:
        X3_MOCK + " lens-mask {input.survey} --out {output}"


rule x3_randoms:
    input:
        survey=lambda w: x3_run(w)["survey"],
    output:
        X3_RUN + "/randoms.npz",
    resources:
        mem_mb=32000,
        runtime=30,
    shell:
        X3_MOCK + " randoms {input.survey} --out {output}"


rule x3_shells:
    """Spectra of the matter shells, and their mixing into the survey's fields."""
    input:
        survey=lambda w: x3_run(w)["survey"],
    output:
        X3_RUN + "/shells.npz",
    threads: 16
    resources:
        cpus_per_task=16,
        mem_mb=64000,
        runtime=120,
    shell:
        X3_MOCK + " shells {input.survey} --out {output}"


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
    shell:
        X3_MOCK + " gls {input.survey} --shells {input.shells}"
        " --covariance {input.covariance} --processes {threads} --out {output}"


rule x3_sky:
    """One Narcissus sky as a source and a lens catalogue."""
    input:
        survey=lambda w: x3_run(w)["survey"],
        shells=rules.x3_shells.output,
        gls=rules.x3_gaussian_spectra.output,
        galaxies=x3_noise_galaxies,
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
    shell:
        X3_MOCK + " catalogues {input.survey} --shells {input.shells}"
        " --gls {input.gls} --sources {input.galaxies} --seed {wildcards.sky}"
        " --out {output.sources} --lenses-out {output.lenses}"


# ---- theory and covariance -------------------------------------------------- #
rule x3_spectra:
    input:
        survey=lambda w: x3_run(w)["survey"],
    output:
        X3_RUN + "/spectra.npz",
    threads: 16
    resources:
        cpus_per_task=16,
        mem_mb=32000,
        runtime=30,
    shell:
        X3_STEP + " spectra {input.survey} --out {output}"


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
    shell:
        X3_STEP + " masks {input.survey} --sources {input.galaxies}"
        " --lens-mask {input.lens_mask} --out {output}"


rule x3_gaussian:
    input:
        survey=lambda w: x3_run(w)["survey"],
        masks=rules.x3_masks.output,
        spectra=rules.x3_spectra.output,
    output:
        X3_RUN + "/{space}/gaussian.npz",
    params:
        step=lambda w: {
            "harmonic": "covariance --bandpowers coupled",
            "real": "covariance-real",
        }[w.space],
    threads: 48
    resources:
        cpus_per_task=48,
        mem_mb=250000,
        runtime=240,
    shell:
        X3_STEP + " {params.step} {input.survey} --masks {input.masks}"
        " --spectra {input.spectra} --processes 24 --out {output}"


rule x3_super_sample:
    input:
        survey=lambda w: x3_run(w)["survey"],
        masks=rules.x3_masks.output,
        gaussian=X3_RUN + "/{space}/gaussian.npz",
    output:
        X3_RUN + "/{space}/super_sample.npz",
    params:
        step=lambda w: {"harmonic": "ssc", "real": "ssc-real"}[w.space],
    threads: 48
    resources:
        cpus_per_task=48,
        mem_mb=250000,
        runtime=240,
    shell:
        # its workers fork after pyccl has run
        "OMP_NUM_THREADS=1 " + X3_STEP + " {params.step} {input.survey}"
        " --masks {input.masks} --covariance {input.gaussian}"
        " --processes {threads} --out {output}"


# ---- one realisation: data vector, chain, summary --------------------------- #
rule x3_measure:
    """The data vector, concealed under the run's blind before it is written, and
    the statistics of the same measurement that hold no signal."""
    input:
        survey=lambda w: x3_run(w)["survey"],
        sources=x3_file("sources"),
        lenses=x3_file("lenses"),
        randoms=x3_file("randoms"),
        lens_mask=x3_file("lens_mask"),
        gaussian=X3_RUN + "/{space}/gaussian.npz",
        super_sample=X3_RUN + "/{space}/super_sample.npz",
    output:
        vector=X3_SKY + "/{space}/vector.sacc",
        nulls=X3_SKY + "/{space}/nulls.npz",
    params:
        blind=lambda w: x3_run(w)["blind"],
    threads: 48
    resources:
        cpus_per_task=48,
        mem_mb=200000,
        runtime=360,
    shell:
        "python -m sp_validation.measure_3x2pt {input.survey} --space {wildcards.space}"
        " --sources {input.sources} --lenses {input.lenses} --randoms {input.randoms}"
        " --lens-mask {input.lens_mask} --covariance {input.gaussian}"
        " --ssc {input.super_sample} --threads {threads} --blind {params.blind}"
        " --origin '{wildcards.run}, realisation {wildcards.sky}' --nulls {output.nulls} --out {output.vector}"


rule x3_chain:
    input:
        survey=lambda w: x3_run(w)["survey"],
        vector=rules.x3_measure.output.vector,
    output:
        X3_SKY + "/{space}/chain.npz",
    params:
        blind=lambda w: x3_run(w)["blind"],
        cut=lambda w: x3_space(w, "cut", "first"),
        lmax=lambda w: f"--lmax {n}" if (n := x3_space(w, "xi_lmax")) else "",
        chain=lambda w: " ".join(
            f"--{k.replace('_', '-')} {v}" for k, v in x3_run(w).get("chain", {}).items()
        ),
    threads: 48
    resources:
        cpus_per_task=48,
        mem_mb=120000,
        runtime=720,
    shell:
        "OMP_NUM_THREADS=1 " + X3_STEP + " chain {input.survey}"
        " --sacc {input.vector} --blind {params.blind} --space {wildcards.space}"
        " --cut {params.cut} {params.lmax} {params.chain} --cores {threads} --out {output}"


rule x3_summary:
    input:
        chain=rules.x3_chain.output,
    output:
        X3_SKY + "/{space}/summary.json",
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
            f"{X3_OUT}/{w.run}/{sky}/{w.space}/chain.npz" for sky in x3_skies(w.run)
        ],
    output:
        chains=X3_RUN + "/chains_{space}.npz",
        score=X3_RUN + "/recovery_{space}.json",
    shell:
        "python -m sp_validation.recovery_3x2pt collect {input.survey}"
        " --spectra {input.spectra} --out {output.chains} {input.chains} && "
        "python -m sp_validation.recovery_3x2pt score {input.survey}"
        " --chains {output.chains} --out {output.score}"


rule x3_vectors:
    """The drawn skies' vectors against the covariance they carry."""
    input:
        survey=lambda w: x3_run(w)["survey"],
        spectra=rules.x3_spectra.output,
        gls=rules.x3_gaussian_spectra.output,
        vectors=lambda w: [
            f"{X3_OUT}/{w.run}/{sky}/{w.space}/vector.sacc" for sky in x3_skies(w.run)
        ],
    output:
        X3_RUN + "/vectors_{space}.json",
    params:
        cut=lambda w: x3_space(w, "cut", "first"),
    resources:
        mem_mb=32000,
        runtime=60,
    shell:
        "python -m sp_validation.recovery_3x2pt vectors {input.survey}"
        " --spectra {input.spectra} --gls {input.gls} --space {wildcards.space}"
        " --cut {params.cut} --out {output} {input.vectors}"


# ---- null tests -------------------------------------------------------------- #
rule x3_catalogue_nulls:
    """The lens densities and shears against survey properties and stars."""
    input:
        survey=lambda w: x3_run(w)["survey"],
        sources=x3_file("sources"),
        lenses=x3_file("lenses"),
        lens_mask=x3_file("lens_mask"),
        stars=lambda w: x3_nulls(w.run).get("stars") or [],
        maps=lambda w: list(x3_nulls(w.run).get("maps", {}).values()),
    output:
        X3_SKY + "/catalogue/nulls.npz",
    params:
        stars=lambda w, input: f"--stars {input.stars}" if input.stars else "",
        maps=lambda w: " ".join(
            f"{k}={v}" for k, v in x3_nulls(w.run).get("maps", {}).items()
        ),
    threads: 24
    resources:
        cpus_per_task=24,
        mem_mb=64000,
        runtime=120,
    shell:
        "python -m sp_validation.null_tests_3x2pt catalogue {input.survey}"
        " --sources {input.sources} --lenses {input.lenses}"
        " --lens-mask {input.lens_mask} {params.stars} --maps {params.maps}"
        " --threads {threads} --out {output}"


rule x3_null_tests:
    """Every null test's p-value: its rank among drawn skies."""
    input:
        lambda w: x3_null_files(w.run),
        lambda w: x3_null_files(r) if (r := x3_nulls(w.run).get("reference")) else [],
        survey=lambda w: x3_run(w)["survey"],
    output:
        X3_RUN + "/nulls.json",
    params:
        skies=lambda w: x3_null_skies(w.run),
        reference=lambda w: x3_null_skies(x3_nulls(w.run).get("reference")),
        blind=lambda w: x3_run(w)["blind"],
        cut=lambda w: (x3_run(w)["spaces"].get("real") or {}).get("cut", "first"),
    resources:
        mem_mb=32000,
        runtime=30,
    shell:
        "python -m sp_validation.null_tests_3x2pt score {input.survey}"
        " --skies {params.skies} --reference {params.reference}"
        " --blind {params.blind} --cut {params.cut} --out {output}"


localrules:
    threextwopt,
    threextwopt_vectors,
