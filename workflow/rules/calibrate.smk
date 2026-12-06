"""The calibrate stage: the calibrated shear sample of a ShapePipe snapshot.

One rule runs a sample recipe (``config/calibration/sample/``) through
``sp_validation.sample.pipeline`` to write ``catalogs/calibrated/`` (with the
calibration record in ``hats.properties``) and the footprint mask; a second
target (``bin_responses``) measures each tomographic bin's response into that
same header once the n(z) stage has put its bins in the release
(``sp_validation.sample.bins``). Everything is parameterised under
``config["calibrate"]``:

- ``recipe``: the recipe file, relative to the repository root;
- ``output``: directory to build under, default the recipe's own ``output``
  (the release directory).
"""

import common

_REPO = common.REPO_ROOT
CALIBRATE = config["calibrate"]
_unknown = set(CALIBRATE) - {"recipe", "output"}
if _unknown:
    raise ValueError(f"unknown calibrate keys: {sorted(_unknown)}")
CALIBRATE_RECIPE = _REPO / CALIBRATE["recipe"]
_recipe = common._data_roots.load_yaml(CALIBRATE_RECIPE)
CALIBRATE_OUT = CALIBRATE.get("output") or _recipe["output"]


# @sc [decision:dr6_catalogue.orchestrator]
rule calibrated_sample:
    """Select, weight and calibrate the snapshot's galaxies; write the HATS
    catalogue with its calibration record in hats.properties and the footprint
    mask (sp_validation.sample.pipeline)."""
    input:
        recipe=CALIBRATE_RECIPE,
        selection=_REPO / _recipe["selection"],
        manifest=f"{_recipe['snapshot']}/MANIFEST.json",
    output:
        # Written last by pipeline.run. The build also refuses to write over an
        # existing catalogs/calibrated/dataset, so Snakemake removing a declared
        # output cannot silently clobber a built catalogue.
        done=f"{CALIBRATE_OUT}/catalogs/calibrated/hats.properties",
    params:
        script=_REPO / "scripts/calibration/calibrate_sample.py",
        out=CALIBRATE_OUT,
    threads: workflow.cores
    resources:
        # About 2 GiB per worker at the v2 pixel size, plus the survey pass.
        mem_mb=lambda wildcards, threads: 20000 + 2500 * threads,
        runtime=120,
    shell:
        "python {params.script} {input.recipe} --output {params.out}"
        " --workers {threads}"


rule bin_responses:
    """Measure the response of each tomographic bin with the sample's cuts and
    weights, check the bins and whole-sample sums against the release's, and
    write the bin records into catalogs/calibrated/hats.properties
    (sp_validation.sample.bins)."""
    input:
        recipe=CALIBRATE_RECIPE,
        sample=rules.calibrated_sample.output.done,
        bins=f"{CALIBRATE_OUT}/nz/tom_bin.parquet",
        model=f"{CALIBRATE_OUT}/provenance/nz_som_model.npz",
        arrays=f"{CALIBRATE_OUT}/provenance/nz_calibration_arrays.npz",
        nz_recipe=f"{CALIBRATE_OUT}/provenance/nz_recipe.yaml",
    params:
        script=_REPO / "scripts/calibration/bin_responses.py",
        out=CALIBRATE_OUT,
    threads: workflow.cores
    resources:
        # The sums of every (tile, bin), five times the sample's, plus about
        # 2 GiB per worker.
        mem_mb=lambda wildcards, threads: 40000 + 2500 * threads,
        runtime=60,
    shell:
        "python {params.script} {input.recipe} --output {params.out}"
        " --workers {threads}"
