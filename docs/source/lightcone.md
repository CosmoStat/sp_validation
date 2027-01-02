# Making the papers' results with Lightcone

Lightcone (`lc`) makes every result of the catalogue paper and of the 3×2pt paper: the calibrated sources, their data vectors and covariances, the chains and the figures.
Each result is an output of `papers/tomographic/*/astra.yaml` with the command that makes it, and Lightcone commits it with a record of what it was made from.
When a command, a decision, an input or the code behind it changes, the result is stale, and the next run makes it again with everything that depends on it.

ShapePipe, the image simulations and the sets of mocks run under Snakemake (`workflow/`).

## Which sample

The universes in the top-level `astra.yaml` name the sample: `v2_0_1` is the release, `edge_995` and `candidate_995` are ShapePipe runs of the 995 test tiles.
A result is named by its output and its universe, `catalog.data_vectors.xi_tomo#edge_995`.
To measure another ShapePipe run, add an option to `catalog.source_sample` with its folder and commit in `papers/tomographic/catalog/options.yaml`, an entry in `cosmo_val/cat_config.yaml`, and a universe.

## Setting up a clone

Results are commits, so run in a clone of its own, on a branch of its own:

```bash
git clone git@github.com:CosmoStat/sp_validation.git spv-lc && cd spv-lc
git switch -c lc/<sample> origin/edge
lc init     # prepares git-annex, which holds the results; it reports the ignored results/, which Snakemake fills
lc build    # the image of the system packages; needs docker or podman
```

- **`lc`** is the `cail` branch of `LightconeResearch/lightcone-cli`, in a virtual environment.
- **The image** can't be built on a cluster. Build it elsewhere, then copy the clone there with its annex (`rsync -a`), before it holds any result.
- **`LC_READ_ROOTS`** names the folders outside the clone that recipes read: the data roots of `config/data_roots.yaml` and the folder of the blinds, joined by colons.
- **Nodes without internet** can't install the Python environment. Run any recipe once where there is internet, with `UV_CACHE_DIR` on a shared disk, and set `UV_OFFLINE=1` in the job.
- **The emulator networks** of the 3×2pt theory are read from the versioned subdirectory under `${unions_products}/cloe-networks/` (`sp_validation.cloe.networks.PRODUCT`), where the machine has them.

## Making results

Run inside one Slurm allocation; `lc` shares its CPUs and memory among the recipes.

```bash
#SBATCH -n 1 -c 48 --mem=200G -t 1-00:00:00
export LC_COMPUTE_CONFIG=$PWD/../compute.yaml   # a file that says `offers: []`
lc compute launch --name node --wait
lc materialize node catalog.data_vectors.bmode_ptes_tomo#edge_995 cosmology_3x2pt.data_constraints#edge_995
lc compute down node
```

- **Always name the targets.** Without any, Lightcone makes everything the specs declare. No unblinded result is declared.
- `lc materialize --check <targets>` lists what would be made and why; `lc status` gives the state of every result.
- A recipe that fails doesn't stop the ones that don't depend on it. Fix the code, commit, and run again: what was made is kept.
- Leave the clone alone while a job runs. `lc` commits the results when the run ends.
- A job cancelled while `lc` commits leaves `.git/index.lock` and the empty folder `.git/lc-collecting`, and the next run stops at once. Remove both when no other run is at work in the clone.

## What makes a result stale

`lc` records every module of the repository that a recipe's command imports, directly or through another module, and any edit to one of them, a comment included, makes the result stale.
A result that is made again and comes out identical stops there: what depends on it is kept.
So a command that computes for long should import little.
`sp_validation.suite_recipe` holds the settings the recipes share and imports nothing of the validation suite: the covariance of ξ± on the integration grid takes an hour and 160 GB, and depends on 14 modules.
