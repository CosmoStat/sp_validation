"""Mock twins of scored patches: the scatter each scorecard statistic has on
that sky, so a patch's PTEs come from mocks rather than Gaussian formulae.

For each ``<cat>/<patch>`` in ``config["twins"]["patches"]`` (``cat`` a stack
or the release, a catalogue under the scorecard's ``work``): draw GLASS skies,
paint ``placements`` twins of the catalogue on each
(:mod:`sp_validation.mocks.twins`), measure every twin in each variant with
the scorecard's own call, ``chunk`` twins a job, and summarise the ensemble
beside the scorecard as ``<cat>-twins.json``
(:mod:`sp_validation.scorecard.twins`). Settings under ``config["twins"]``:

- ``root``: where skies, painted twins and measurements go;
- ``skies``: number of GLASS skies (seeds 0001..N); ``placements``: twins a sky;
- ``chunk``: twins measured per job;
- ``variants``: of ``clean``, ``alpha``, ``bmode`` (default all three);
  ``clean`` alone gives the data's empirical PTEs;
- ``patches``: the ``<cat>/<patch>`` pairs to twin.

The sky reads the release n(z) (``scorecard.release``/nz) at the analysis
cosmology.
"""

TWINS = config["twins"]
_unknown = set(TWINS) - {"root", "skies", "placements", "chunk", "variants", "patches"}
if _unknown:
    raise ValueError(f"unknown twins keys: {sorted(_unknown)}")
TW_ROOT = TWINS["root"]
TW_VARIANTS = TWINS.get("variants", ["clean", "alpha", "bmode"])
TW_SEEDS = [f"{s:04d}" for s in range(1, TWINS["skies"] + 1)]


rule twins_sky:
    """One GLASS sky: convergence alm of the four bins and the whole sample."""
    output:
        f"{TW_ROOT}/skies/sky_{{seed}}.npz",
    threads: 24
    resources:
        mem_mb=160000,
        runtime=90,
    shell:
        "OMP_NUM_THREADS={threads} python -m sp_validation.mocks.twins sky --seed {wildcards.seed}"
        " --nz {SC_RELEASE}/nz --cache {TW_ROOT}/cache --out {output}"


rule twins_paint:
    """A sky read at ``placements`` rotated copies of a patch catalogue."""
    input:
        meta=f"{SC_WORK}/{{cat}}/{{patch}}/meta.json",
        sky=rules.twins_sky.output[0],
    output:
        f"{TW_ROOT}/painted/{{cat}}/{{patch}}/sky_{{seed}}.npz",
    params:
        patch=lambda w, input: os.path.dirname(input.meta),
    threads: 24
    resources:
        mem_mb=96000,
        runtime=60,
    shell:
        "OMP_NUM_THREADS={threads} python -m sp_validation.mocks.twins paint --patch {params.patch}"
        " --sky {input.sky} --seed {wildcards.seed} --placements {TWINS[placements]} --out {output}"


rule twins_measure:
    """``chunk`` twins of one painted sky through the scorecard measurement."""
    input:
        meta=f"{SC_WORK}/{{cat}}/{{patch}}/meta.json",
        area=f"{SC_WORK}/{SC_RELEASE_NAME}/{{patch}}/meta.json",
        twins=rules.twins_paint.output[0],
    output:
        f"{TW_ROOT}/measured/{{cat}}/{{patch}}/{{variant}}/sky_{{seed}}_{{first}}.json",
    params:
        patch=lambda w, input: os.path.dirname(input.meta),
    wildcard_constraints:
        variant="|".join(TW_VARIANTS),
    threads: 24
    resources:
        mem_mb=64000,
        runtime=lambda w, attempt: (20 + 6 * TWINS["chunk"]) * attempt,
    shell:
        "OMP_NUM_THREADS={threads} NUMBA_NUM_THREADS={threads} python -m sp_validation.scorecard.twins measure"
        " --patch {params.patch} --twins {input.twins} --variant {wildcards.variant}"
        " --first {wildcards.first} --count {TWINS[chunk]} --nz {SC_RELEASE}/nz"
        " --npatch-from {input.area} --out {output}"


def twins_chunks(w, variant):
    return [
        f"{TW_ROOT}/measured/{w.cat}/{w.patch}/{variant}/sky_{seed}_{first}.json"
        for seed in TW_SEEDS
        for first in range(0, TWINS["placements"], TWINS["chunk"])
    ]


rule twins_ensemble:
    """The ensemble's calibration of the scorecard on a patch, and the data's
    empirical PTEs, beside the patch's scorecard."""
    input:
        **{v: (lambda w, v=v: twins_chunks(w, v)) for v in TW_VARIANTS},
        data=f"{SC_WORK}/{{cat}}/{{patch}}/measured.json",
    output:
        SCORECARD["results"] + "/{cat}-twins.json",
    resources:
        mem_mb=16000,
        runtime=20,
    params:
        variants=lambda w, input: " ".join(f"--{v} {' '.join(input[v])}" for v in TW_VARIANTS),
    shell:
        "python -m sp_validation.scorecard.twins ensemble {params.variants} --data {input.data} --out {output}"


def twins_targets():
    out = []
    for item in TWINS["patches"]:
        cat, patch = item.split("/")
        out.append(SCORECARD["results"].format(patch=patch) + f"/{cat}-twins.json")
    return out


rule twins_all:
    input:
        twins_targets(),
