# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

SP Validation is a Python package for validating weak-lensing catalogues (galaxy and star shapes) produced by ShapePipe. The package performs:

1. **Shear validation**: Calibrates shear catalogues with metacal information, performs PSF leakage tests
2. **Post processing**: Further processing of calibrated shear catalogues  
3. **Cosmology validation**: Diagnostics like rho/tau statistics, E-/B-mode decomposition
4. **Cosmology inference**: Two-point correlation function analysis using CosmoSIS/CosmoCov

## Working here

**This codebase is yours.** Redesign what you touch into the shape it would have had if the change had been assumed from the start; don't staple onto a design that no longer fits. Push small, checked changes straight to `develop` and watch them in production. Better to break `develop`, notice quickly and fix it than never to have made the change. Open a PR when a human needs to think the change through: a new interface, a change in a scientific quantity, anything a collaborator runs by hand. Leave what you write clear enough that a person can run it by hand.

**The repository holds the library and its workflows, not a PR's evidence.** Comparisons with someone else's code, reference outputs, validation figures and one-off analysis scripts go in the PR description (figures in a public gist), made by a few calls to the library; they are not committed as scripts, test data or tests. Tests are self-contained known-answer checks. Data is committed only as part of an official workflow.

## ASTRA and Lightcone first
Four ASTRA 0.1 specs describe the work, two repositories:

- `astra.yaml` here, at the top: the pinned ShapePipe analysis, the decisions
  shared code and config implement for every paper (fiducial cosmology,
  blinding) and the universes. It makes no results.
- `papers/tomographic/catalog/astra.yaml`: the catalogue paper's analysis, from
  ShapePipe's run to the release and the cosmic-shear data vectors and plots.
- `papers/tomographic/3x2pt/astra.yaml`: the 3×2pt paper's analysis.
- ShapePipe's own `astra.yaml` (CosmoStat/shapepipe), declared in ours at a
  commit.

The rule: whatever turns into a product, a plot or a number is an output of a
paper's analysis and lives in that paper's directory. A decision implemented
by library code or shared config that no one paper owns goes in the top-level
spec. Build analysis stages (n(z) generation included) as outputs with recipes
run with Lightcone (`lc`), and record analysis choices as decisions, using the
`astra`/`lc` tools wherever they fit.

Validate from the repository root with
`uvx --prerelease allow astra-tools@0.3.0rc5 validate --verify-evidence`.
Decision-record tests (`test_catalogue_match.py`, `test_nz_record.py`,
`test_sample_record.py`) check `@sc [decision:...]` tags and `Values:` pins
against the specs, so run `pytest -m "not slow"` inside the container after
editing or moving them.

A recipe calls a package entry point (`python -m sp_validation.<module>`) with
its inputs as arguments, and the Snakemake rule for the same product calls the
same entry point. A delivered product too large to commit is an output whose
recipe records a manifest (`sp_validation.fetch`); what reads it takes the
manifest and finds the bytes (`fetch.product`). A product that is a directory
is a `format: tar` result (`sp_validation.bundle`); entry points take the
directory or its tar. Settings an option stands for live in an `options.yaml`
beside the section's `astra.yaml`: a recipe passes `{decisions.<id>}` to
`sp_validation.astra_options`, and a Snakemake config's `astra:` block overlays
the same settings for a universe (`workflow/common.py` `apply_astra`).

### Running with lc on Fir

Results are commits, so run in a clone of your own, never on `develop`:

```bash
U=/project/rrg-kyi/cdaley/unions
git clone git@github.com:CosmoStat/sp_validation.git $U/analyses/sp_validation-lc
cd $U/analyses/sp_validation-lc && git switch -c lc/v2_0_0
lc init    # then commit what it made; see below for what it cannot do on Fir
```

- **lc:** the `daley/read-roots` branch of LightconeResearch/lightcone-cli
  (`$U/code/lightcone-cli-readroots/.venv/bin`), which lets every recipe read
  the UNIONS data roots named in `LC_READ_ROOTS`.
- **Image:** Fir cannot build one. Reuse Paper II's archive, whose
  `[tool.lightcone.image]` table is this one's: `git annex setkey <key>
  <hardlink>` and `git annex fromkey --force <key>
  .datalad/environments/lc-env-70e38df2b0328135/image`, plus the
  `datalad.containers.<tag>` entry in `.datalad/config`; hardlink its SIF into
  `.lightcone/images/`.
- **What lc refuses:** a `url:` sub-analysis (drop the ShapePipe pin in the
  clone) and the Snakemake `results/` ignore lines (`lc init` names them).
- **Run** from inside one Slurm job, never on a login node; lc's local
  cluster takes the job's CPUs and memory:

  ```bash
  #SBATCH --account=rrg-kyi_cpu --cpus-per-task=32 --mem=64G --time=12:00:00
  module load apptainer/1.4.5
  export PATH=$U/code/lightcone-cli-readroots/.venv/bin:$PATH
  export LC_READ_ROOTS=$U/data:/project/6033482/cdaley/unions/data
  export LC_COMPUTE_CONFIG=$SLURM_TMPDIR/compute.yaml; echo "offers: []" > $LC_COMPUTE_CONFIG
  mkdir -m 700 $SLURM_TMPDIR/tmp; export TMPDIR=$SLURM_TMPDIR/tmp
  cd $U/analyses/sp_validation-lc
  lc compute launch --name node --wait
  lc materialize node <target ...>    # e.g. catalog.data_vectors.xi_tomo
  lc compute down node
  ```

  Each run builds its own environment from `uv.lock` (about 6 minutes).
  `lc status` shows where each result stands.

## Development Commands

### Testing
Tests live in `src/sp_validation/tests/` and import the full scientific stack,
so run them inside the container.
- Run all tests: `pytest` (collects from `src/sp_validation/tests`; coverage on by default)
- Skip the slow tests: `pytest -m "not slow"`
- Run a single test: `pytest src/sp_validation/tests/test_cosmo_val.py::test_function_name`

CI runs this same suite inside the freshly-built image before publishing it
(see `.github/workflows/deploy-image.yml`).

### Linting and Code Quality
- Check code style: `ruff check`
- Auto-fix issues: `ruff check --fix`
- Line length limit: 88 characters
- On a same-repo PR, the lint gate pushes ruff's fixes back to the branch with
  `GITHUB_TOKEN`: that commit does not trigger the `push`-based Docker
  build/test run, and any `pull_request` workflows triggered under
  `github-actions[bot]` sit in `action_required` until approved (via the UI or
  `gh api -X POST repos/CosmoStat/sp_validation/actions/runs/<id>/approve`).
  Read the image build/test status from its parent commit
  (`gh run list --branch <b>`), and pull before pushing again.

### Installation
The package is managed with `uv` (see `uv.lock`); the primary runtime environment
is the container (full scientific stack pre-built). For a local dev environment:
- Dev install (test + docs extras): `uv pip install -e '.[develop]'`
- Test extras only: `uv pip install -e '.[test]'`

## Architecture

### Core Package Structure (`src/sp_validation/`)
- `b_modes.py`: Pure E-/B-mode decomposition (COSEBIS, pseudo-Cℓ)
- `cloe/`: pure-JAX CLOE theory and likelihood (`operators.py`, `systematics.py`, `data.py`, `theory.py`, `likelihood.py`, `probe.py`, `networks.py`)
- `calibration.py`: Shear calibration — the `metacal` response class, galaxy selection masks (size/SNR), and m/c calibration routines
- `cat.py`: Catalogue handling and manipulation
- `cosmo_val.py`: Cosmology validation routines
- `cosmology.py`: Cosmological calculations and theory
- `nz/modes.py`: Likelihood-aware n(z) modes (William d'Assignies Doumerg's method): the few n(z) distortions a data vector can see, as nuisance parameters
- `blinding.py`: Blinds, the theory `theory(params, s)` they shift by, and `conceal`, which shifts a SACC by one
- `galaxy.py`: Galaxy-specific processing
- `grammar.py`: Column grammars: ShapePipe v1 -> v2 adapter and `column_map` renames (`adapt`)
- `io.py`: Input/output; the catalogue reader (`read_catalogue`, `Catalogue`), which detects FITS/HDF5 layouts
- `plots.py`: Plotting functions
- `rho_tau.py`: Rho and tau statistics calculations
- `statistics.py`: Cosmology-independent statistics (jackknife resampling, χ²/PTE, covariance↔correlation, OneCovariance reshaping)
- `survey.py`: Survey-level operations
- `util.py`: General utilities

### External Tools Integration
- **CosmoSIS**: Cosmological inference pipeline (requires separate installation)
- **CosmoCov**: Covariance matrix calculations (requires separate installation)
- **TreeCorr**: Two-point correlation functions
- **Healpy/HealSparse**: Sky map handling

### Cosmology Inference Pipeline (`cosmo_inference/`)
Orchestrated through Snakemake, not a standalone driver; see
`cosmo_inference/README.md`. From the repository root:

```bash
snakemake --profile workflow/profiles/candide -s workflow/Snakefile \
    inference_fiducial --configfile <run config>
```

### Configuration
Sample builds are driven by YAML recipes under `config/calibration/sample/` (e.g. `v2.yaml`) and selection configs under `config/calibration/` (e.g. `mask_v2.0.yaml`). Validation runs use `cosmo_val/cat_config.yaml` and `config/data_roots.yaml`.

### Key Dependencies
- astropy, numpy, scipy for core calculations
- treecorr for correlation functions
- healpy/healsparse for sky maps
- emcee for MCMC sampling
- pyccl for cosmological calculations

## Blinded catalogues
Each `cosmo_val/cat_config.yaml` entry declares `blind: none` or a blind's name.
- For an entry with `blind: <name>`, signal (ξ±, Cℓ, any cosmological statistic) leaves the function that measures it only concealed: compute it and `sacc_io.save(..., blind=)` it in that function and return the saved part, as `CosmologyValidation` and the workflow do. Never measure it from the file and keep the raw values.
- Never set `blind: none` to get a run through.
- Never print, paste or commit a `.blind.json`.

## Container Usage
Nothing is hand-built. CI publishes `ghcr.io/cosmostat/sp_validation:<branch>` on
every push, and each person keeps their own copy at
`~/.cache/sp_validation/sp_validation.sif`, managed by the `spv-container` CLI:

```bash
spv-container pull            # fetch :develop there (do it from a compute node)
spv-container status          # which layer is live, and how current it is
spv-container exec <command>  # one-off run inside it
```

Need a package the image lacks mid-analysis? `spv-container sandbox`, then
`spv-container exec --writable pip install <pkg>`; the sandbox then takes
precedence over the SIF everywhere, workflow jobs included.

Every rule runs inside that image, wrapped by Snakemake itself (`--profile
workflow/profiles/candide` on the cluster, `workflow/profiles/default -j N`
elsewhere). The `sp_validation` a rule imports comes from the *launched
checkout*, not the image.

`workflow/README.md` is the full story — profiles, image resolution, refresh.

## Traps
- At v2 full area (~170M galaxies), several stages need far more memory than
  the workflow rules request: ξ± with 100 jackknife patches over 128 GB, the
  analytic τ covariance (`CovTauTh`) over 187 GB, integration-grid pair counts
  about 121 GB. Size the allocation for these before launching.
- A `_leak_corr` catalogue version is not automatically cleaner: check that it
  lowers the τ statistics it targets before adopting it as fiducial (on v2 the
  object-wise correction raises τ_0).

## Notebook Configuration
- The CosmologyValidation class must be initialized in cosmo_val