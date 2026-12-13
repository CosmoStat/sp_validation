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
- ``patches``: the ``<cat>/<patch>`` pairs to twin;
- ``suffix``: patch → the partial-patch suffix its scorecards carry (``@42``),
  appended to the catalogue label of every output name;
- ``pairs``: ``<old>/<new>/<patch>`` triples: the new catalogue is painted in
  step with the old one's twins (shared galaxies share shear and noise angle)
  and each twin pair goes through the scorecard's paired view, summarised as
  ``<new>-paired-twins.json``.

The sky reads the release n(z) (``scorecard.release``/nz) at the analysis
cosmology.
"""

import glob

TWINS = config["twins"]
_unknown = set(TWINS) - {"root", "skies", "placements", "chunk", "variants", "patches", "pairs", "suffix"}
if _unknown:
    raise ValueError(f"unknown twins keys: {sorted(_unknown)}")
TW_ROOT = TWINS["root"]
TW_VARIANTS = TWINS.get("variants", ["clean", "alpha", "bmode"])
TW_SEEDS = [f"{s:04d}" for s in range(1, TWINS["skies"] + 1)]
TW_SUFFIX = TWINS.get("suffix", {})
TW_OLD = {(p.split("/")[1], p.split("/")[2]): p.split("/")[0] for p in TWINS.get("pairs", [])}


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
        SCORECARD["results"] + "/{cat}{suffix}-twins.json",
    resources:
        mem_mb=16000,
        runtime=20,
    params:
        variants=lambda w, input: " ".join(f"--{v} {' '.join(input[v])}" for v in TW_VARIANTS),
        bmodes=lambda w: " ".join(glob.glob(f"{SC_WORK}/{w.cat}/{w.patch}/bmodes.json")),
    shell:
        "python -m sp_validation.scorecard.twins ensemble {params.variants}"
        " --data {input.data} {params.bmodes} --out {output}"


rule twins_paint_partner:
    """Twins of a second catalogue of the same tiles, in step with the first's."""
    input:
        meta=f"{SC_WORK}/{{new}}/{{patch}}/meta.json",
        partner=f"{TW_ROOT}/painted/{{old}}/{{patch}}/sky_{{seed}}.npz",
        sky=rules.twins_sky.output[0],
    output:
        f"{TW_ROOT}/painted-pairs/{{old}}~{{new}}/{{patch}}/sky_{{seed}}.npz",
    params:
        patch=lambda w, input: os.path.dirname(input.meta),
    threads: 24
    resources:
        mem_mb=96000,
        runtime=60,
    shell:
        "OMP_NUM_THREADS={threads} python -m sp_validation.mocks.twins paint --patch {params.patch}"
        " --partner {input.partner} --sky {input.sky} --seed {wildcards.seed} --out {output}"


rule twins_measure_pairs:
    """``chunk`` twin pairs through the scorecard's paired view."""
    input:
        old_meta=f"{SC_WORK}/{{old}}/{{patch}}/meta.json",
        new_meta=f"{SC_WORK}/{{new}}/{{patch}}/meta.json",
        old=f"{TW_ROOT}/painted/{{old}}/{{patch}}/sky_{{seed}}.npz",
        new=rules.twins_paint_partner.output[0],
    output:
        f"{TW_ROOT}/measured-pairs/{{old}}~{{new}}/{{patch}}/sky_{{seed}}_{{first}}.json",
    params:
        old=lambda w, input: os.path.dirname(input.old_meta),
        new=lambda w, input: os.path.dirname(input.new_meta),
    threads: 24
    resources:
        mem_mb=96000,
        runtime=lambda w, attempt: (30 + 12 * TWINS["chunk"]) * attempt,
    shell:
        "OMP_NUM_THREADS={threads} NUMBA_NUM_THREADS={threads} python -m sp_validation.scorecard.twins measure-pairs"
        " --old {params.old} --new {params.new} --old-twins {input.old} --new-twins {input.new}"
        " --first {wildcards.first} --count {TWINS[chunk]} --out {output}"


rule twins_pairs:
    """Twin quantiles of the paired view and the data's empirical PTEs."""
    input:
        runs=lambda w: [
            f"{TW_ROOT}/measured-pairs/{TW_OLD[(w.new, w.patch)]}~{w.new}/{w.patch}/sky_{seed}_{first}.json"
            for seed in TW_SEEDS
            for first in range(0, TWINS["placements"], TWINS["chunk"])
        ],
    output:
        SCORECARD["results"] + "/{new}{suffix}-paired-twins.json",
    params:
        data=lambda w: " ".join(
            glob.glob(SCORECARD["results"].format(patch=w.patch) + f"/{w.new}{w.suffix}-scorecard.json")
        ),
    resources:
        mem_mb=16000,
        runtime=20,
    shell:
        "python -m sp_validation.scorecard.twins pairs --runs {input.runs}"
        " $([ -n '{params.data}' ] && echo --data {params.data}) --out {output}"


def twins_targets():
    out = []
    for item in TWINS["patches"]:
        cat, patch = item.split("/")
        out.append(SCORECARD["results"].format(patch=patch) + f"/{cat}{TW_SUFFIX.get(patch, '')}-twins.json")
    for item in TWINS.get("pairs", []):
        old, new, patch = item.split("/")
        out.append(SCORECARD["results"].format(patch=patch) + f"/{new}{TW_SUFFIX.get(patch, '')}-paired-twins.json")
    return out


rule twins_all:
    input:
        twins_targets(),


ruleorder: twins_pairs > twins_ensemble


wildcard_constraints:
    suffix="(@[0-9]+)?",
    cat="[^/~@]+",
    new="[^/~@]+",
    old="[^/~@]+",
    patch="[^/~]+",
