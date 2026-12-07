# workflow/ — shared analysis

The modular Snakemake workflow that produces every analysis product and
diagnostic plot. Generic and reusable: the rules live here once, organized for
several people to run them side by side without stepping on each other.

What belongs here:

- **Reusable rules and their scripts** — `Snakefile`, `rules/`, `scripts/`,
  and the shared helpers in `common.py`. Anything generic enough that a second
  run or a second person would want it.
- **Everything up to a paper figure's inputs.** The boundary is the inputs to a
  figure: catalogues, correlation functions, covariances, chains, and the
  diagnostic plots that vet them — all analysis, all here. Outputs go to the
  top-level `results/`, never alongside the rules.

What does *not* belong here:

- **Final-figure assembly** (PDF, colour, layout for one paper) lives in
  `papers/<series>/<paper>/`.
- **One-off, exploratory work** lives in `scratch/<you>/`; promote it here only
  once it is generic and worth sharing.

Runs stay modular, not monolithic: a paper or run composes these rules with
Snakemake's `module` directive under its own config and an output `prefix`, so
each namespaces cleanly under `results/<name>/`.

## Blinding

Every entry of `cosmo_val/cat_config.yaml` declares `blind: none` or
`blind: <name>`; an entry without one stops the launch. `_leak_corr` versions
take their entry's blind, and entries reading one shear file declare one blind.

A blind is a secret record, `<paths.blinds>/<name>.blind.json` (seed, envelope,
fiducial), drawn once with
`spv-container exec python -m sp_validation.blinding init <name>` and never
committed to this repository. UNIONS keeps its one blind, `unions`, in the
private `git@github.com:UNIONS-WL/blinds.git`; each machine clones it to
`~/.sp_validation/blinds` (mode 0700), the default `paths.blinds`, and pulls
before a blinded run. On a blinded catalogue, ξ± and Cℓ_EE are shifted by
t(hidden) − t(fiducial) before they are first written: Smokescreen draws the
hidden point (S8 and Ωm) from the seed, and the theory `t` is
`sp_validation.blinding.shear`. Cℓ_BB and Cℓ_EB get zero shift; ρ/τ are saved
with `blinding.no_signal`. Another statistic passes its own theory,
`theory(params, s) -> array the length of s.mean` (see
`src/sp_validation/blinding.py`).

A measurement calculates, then saves: one function computes the signal, saves
it with `sacc_io.save(s, path, blind=...)` (or `sacc_io.seal`), and returns the
concealed part, so raw signal never leaves it
(`CosmologyValidation.calculate_2pcf_version` is the pattern). Statistics computed from
parts (COSEBIs, pure-E/B, the assembled `{version}.sacc`) are saved with
`derived_from=parts` and carry their inputs' stamp, `s.metadata["blind"]`.

Producer rules carry the catalogue's blind in `params.blind`, so unblinding is
flipping the declaration to `blind: none` and rerunning: Snakemake reruns
exactly the parts it touches, and assembly refuses a part whose stamp is not the
catalogue's declared blind.

## Running on the cluster — the candide profile

`profiles/candide/config.yaml` is the committed SLURM profile: it hands
Snakemake the candide executor, account, partition, node excludes, and per-job
floor, so scheduling is repo state rather than an operator's shell. Drive any
target with one command:

```bash
snakemake --profile workflow/profiles/candide \
    -s workflow/image_sims/Snakefile \
    <target> --configfile <run config>
```

For example, the image-sim m-bias chain end to end (`im_mbias` fans out one
SLURM job per branch × tile, MPI-free):

```bash
snakemake --profile workflow/profiles/candide \
    -s workflow/image_sims/Snakefile \
    im_mbias --configfile my_run.yaml
```

Give the target *before* `--configfile`: `--configfile` takes one-or-more
paths, so a target after it is read as a config file ("No such file:
im_mbias"). Always dry-run first with `-n`.

Every rule runs inside the sp_validation container: the profile sets
`software-deployment-method: apptainer` and `apptainer-args` (the bind mounts),
and Snakemake wraps each job's `shell:`/`script:` command in `apptainer exec`
itself — no rule writes its own `apptainer exec` call. The image name comes
from the `container:` directive in `workflow/Snakefile` (or a rule's own
override, e.g. the image-sims `SIF`).

A few rules shell out to a host toolchain (OneCovariance, ImageMagick) and keep
`container: None`; each says why in its own docstring.

The slurm executor submits with `--export=ALL`, so every job starts with the
launching shell's environment. `OMP_NUM_THREADS` is therefore not a profile
setting: a rule that needs it pinned sets it itself. A path in that
environment reaches nodes where it may not exist. For Snakemake's own cache
this is handled (the launch drops `XDG_CACHE_HOME`, and the profile keeps the
source cache off the shared filesystem), so a login shell that points it at
`/scratch` is fine; keep any other path you export on a shared disk. Per-rule
`mem_mb` / `runtime` stay on the rules.

### Off candide — the default profile

Candide is where the analysis runs, so the candide profile is the one to reach
for. `profiles/default/config.yaml` exists for anywhere else — a laptop, another
cluster — and carries the machine-independent half (container wrapping, rerun
triggers, latency wait) with no SLURM layer:

```bash
snakemake --profile workflow/profiles/default -s workflow/Snakefile \
    <target> --configfile <run config> -j 4
```

Snakemake cannot compose profiles, so both files carry that block (marked
`GENERIC` in each) — change one, change the other. `apptainer-args` is not part
of it: expect to edit the default profile's `--bind` list for your machine.

### GLASS mock suite

Set `glass_mocks.data_dir` in the paper config to the suite's `results` directory.
Both paper configs use `/n09data/guerrini/glass_mock_v1.4.6.3_v2/results`, the suite supplying Paper II's 350 mocks.
Catalogue measurements, mock covariance, and inference preparation all read this key.
Generated mock products carry the parent directory's suite name (`glass_mock_v1.4.6.3_v2`) in their output paths, so suites don't share products.
`glass_mocks.version` labels the inference product version within a suite; `seed_range` selects the covariance and inference seeds.
The fine-grid measurement aggregators use the first 100 mocks.
Sampled tau statistics depend on the real catalogue, not the mock suite, and retain their catalogue-derived inputs and output paths.

```bash
snakemake -n --profile workflow/profiles/default -s workflow/Snakefile \
    covariance_glass_mock glass_mock_all_xi inference_glass_mocks \
    --configfile papers/non_tomographic/bmodes/config/config.yaml
```

### Catalogue-painted GLASS mocks

A painted mock is the real shear catalogue with its cosmological signal
replaced by a GLASS sky. Positions, weights, PSF columns and each galaxy's |e|
are kept; every ellipticity is rotated to a random angle and sheared by the
sky. Each seed draws an independent sky and independent rotations, so only the
geometry is fixed, as it is for the one real data vector: the scatter across
seeds is the variance conditional on the survey we have. The sampled mocks
above (`unions_glass_sim_*.fits`) draw synthetic galaxies with Gaussian shape
noise instead; neither kind has source clustering correlated with the sky. The
code is `sp_validation.mocks.painted`, built on the GLASS core in
`sp_validation.mocks.glass`.

Two rules, opt-in from a run config:

- `glass_painted_maps`: one sky per seed, projected through a single source n(z)
  (nside 4096, lmax 8192, zmax 3.5 by default). ~8 min on 24 cores.
- `glass_painted_catalogue`: paints one catalogue with one injection,
  evaluating the sky at each galaxy with a non-uniform spherical-harmonic
  transform. A few minutes per 100M rows.

```yaml
glass_paint:
  output_dir: results/glass_painted
  nz: /path/to/v2.0.0/nz/nz_nontomo.txt
  threads: 28          # map generation
  paint_threads: 16    # catalogue painting
  map_config: {nside: 4096, harmonic_lmax: 8192, zmax: 3.5, limber: true}
  catalogues:
    calibrated:
      path: /path/to/v2.0.0/catalogs/calibrated
      ra_col: RA
      dec_col: Dec
      w_col: w_des
      e1_col: e1
      e2_col: e2
      psf_cols: [e1_PSF, e2_PSF]
      pol_factor: -1   # catalogue e2 = pol_factor * HEALPix gamma2
      shear: gamma     # pure E; `reduced` applies gamma/(1-kappa)
  injections:
    none: {}
    leakage: {alpha: 0.1}
    additive_b: {b_amplitude: 2.6e-11, b_seed: 401}
```

The target is then `results/glass_painted/seed_00001/calibrated_none.h5`. The same
two stages run without Snakemake as `scripts/glass_mock/paint_catalogue.py
{maps,paint}`. Painted catalogues are measured like any other, through one
`cat_config.yaml` entry whose `shear.path_template` leaves the seed open:
`SP_v2.0.0_glass_painted` reads `results/glass_painted/seed_{seed:05d}/calibrated_none.h5`
under a throwaway blind kept in the run directory, `blinds/glass-painted.blind.json`
(`python -m sp_validation.blinding init glass-painted --registry blinds`, once per
run directory). Every SACC is stamped with the blind's name only, so an ensemble
measured in several run directories or machines must share one record: copy
`blinds/glass-painted.blind.json` into each instead of drawing a new one. With
`glass_paint.catalogues.calibrated` as above, asking for a statistic of
`SP_v2.0.0_glass_painted_seed1` paints seed 1 first:

```bash
COSMO_VAL=$PWD/cosmo_val snakemake --profile workflow/profiles/default -s workflow/Snakefile \
    -j 32 --configfile <run config> \
    $PWD/cosmo_val/SP_v2.0.0_glass_painted_seed1_xi_minsep=1.0_maxsep=250.0_nbins=20_npatch=1.sacc
```

| output | holds |
|---|---|
| `maps/kappa_alm.npz` | the sky: the convergence alm that painting evaluates |
| `maps/spectra.npz` | `realization_{kk,ee,ke}`, the alm's own spectra, beside the shell-ensemble theory `cl_{kk,ee}` |
| `maps/maps.json` | cosmology, seed, source weights, spectra cache, `pol_factor: 1` (HEALPix) |
| `maps/{kappa,gamma1,gamma2}.npy` | float32 RING maps, for plots |
| `<catalogue>_<injection>.h5` | `data` table: kept input columns, `e1/e2` (also under `e*_leak_corrected`), `e*_noise`, `g*_true`, `kappa_true`, `e*_injected`; `pol_factor` attribute |
| `….h5.json` | seeds, injection, column map, `pol_factor` |
| `….h5.bmode_spectra.npz` | target and realised C_BB of a B injection |

- **No pixel window.** The matter shells are drawn from unwindowed spectra and
  the sky is evaluated at each galaxy, never read off a map, so painted spectra
  scatter around `cl_{kk,ee}` with no window. Skies stay as alms in npz: they
  are inputs to painting, not data vectors.
- **Same noise everywhere.** The seed fixes the rotation angles (one per row,
  from a stream independent of the sky's), so every injection of a catalogue
  shares its noise, and the difference between two mocks is exactly the
  injection. Leakage `alpha e_PSF` uses the real PSF at the real positions, so
  it has the data's spatial structure.
- **Exact answer on the footprint.** `realization_*` is the sky's full-sky
  spectrum; a footprint measurement scatters around it by the footprint's
  sample variance, and the same pipeline on the noise-free `g*_true` columns
  gives that footprint's exact answer.
- **Allowlisted columns.** A painted mock is measured under its own throwaway
  blind, not the data's, so a measured shape carried through (`e*_uncal`,
  say) would be measured outside the data blind. Only position, weight, PSF
  and explicit `keep` columns survive.
- **Signs.** Maps follow HEALPix; catalogue e2 is `pol_factor` times HEALPix
  gamma2, `-1` for UNIONS, matching cosmo_val's `pol_factor: -1`.
- **Spectra cache.** The lognormal solve is checked against its request to
  1e-4 and cached by cosmology, shells, n(z), lmax and GLASS version.

### CLOE JAX forecast, GLASS 3x2pt mocks and chains

`workflow/cloe/Snakefile` runs the harmonic 3x2pt forecast of a survey recipe
(`config/cloe/unions_v2_lsx.yaml`: v2.0.0 sources, LSx lenses) through the CLOE
JAX likelihood (`sp_validation.cloe`), and GLASS 3x2pt mocks of it
(`sp_validation.mocks.glass_3x2pt`). One allocation runs it all, the 3x2pt chain
taking about 10 minutes:

```bash
srun --jobid=<id> -n 1 -c 192 snakemake --profile workflow/profiles/default \
    -s workflow/cloe/Snakefile -j 192 cloe_all
```

| output (`results/cloe/<survey>/`) | holds |
|---|---|
| `masks.npz`, `spectra.npz` | source and lens coverage maps; the theory's C_ell at the input cosmology |
| `gaussian.npz`, `ssc.npz`, `couplings/` | windows of the coupled bandpowers, Gaussian (iNKA) and super-sample covariance, NaMaster couplings |
| `forecast.sacc` | the noiseless data vector, windows, n(z) and covariance (stamped `none`) |
| `fisher_<cut>_<families>.json` | Fisher widths of sigma8, S8, Omega_m |
| `glass/shells.npz`, `glass/gls.npz` | the mock's shell spectra and mixing; lognormal Gaussian spectra and the mock's expectation |
| `glass/seed_NNNN.{sacc,npz}` | one mock: the forecast SACC with the mock's bands; bands with and without noise |
| `chains/<name>.{npz,json}` | cloerun's nautilus chain; posterior means and widths |

`cloe.chains` in the config names each chain (its cut, spectrum families, and a
GLASS seed to fit instead of the noiseless vector). The likelihood reads any SACC
of harmonic spectra with bandpower windows (`sacc_io.CL_EE`, `CL_GE`, `CL_GG`),
through the cloerun probe `sp_validation.cloe.probe`; the image needs the `cloe`
extra and the networks `python -m sp_validation.cloe.networks` fetches.

### Which `sp_validation` a rule imports: the launched checkout

The image is the frozen *dependency stack*; the `sp_validation` that runs is
the one in the checkout you launched from — `common.configure()` puts that
checkout's `src/` on each job's `PYTHONPATH`
(`common.inject_checkout_pythonpath` has the mechanics).

This is the default because the alternative is incoherent: Snakemake's
`script:` directive already runs the checkout's *script files*, so without it a
rule executes new script code against an old `import sp_validation` — the two
halves of one commit, split.

The catalogue config is the launched checkout's `cosmo_val/cat_config.yaml`.
Pseudo-Cℓ estimation defaults to the catalogue estimator. Set
`cosmo_val.cell_method: map` in the run config to select the retained
map-based estimator; the catalogue estimator remains the default when omitted.
`COSMO_VAL` defaults to the launched checkout's `cosmo_val/output`, so writing
into another checkout's products means naming it; `COSMO_INFERENCE` defaults to
the shared candide tree, which holds the covariances and only its owner
can write. Anyone else launches with `COSMO_INFERENCE=<tree>` of their own,
holding a link to the shared tree's `data/mask/` (the one input the covariance
rules take from it); the OneCovariance rules then run there:

```bash
mkdir -p <tree>/data
ln -s /n17data/cdaley/unions/code/sp_validation/cosmo_inference/data/mask <tree>/data/
```

**Caveat:** `rerun-triggers: code` watches rule bodies and `script:` files, not
`src/`. Editing a module under `src/` does not by itself mark outputs stale —
force with `-F` or `--forcerun <rule>`.
The `cosmo_val` plot rules are an exception: their plotting modules are explicit inputs, so editing those modules invalidates figures without invalidating computations.

### Re-render the cosmo_val figures from cache

`cosmo_val_all` runs the computations and every companion plot.
`cosmo_val_plots` gathers only figures, including the reporting/integration covariance correlation plots.
Plots read the sealed SACC/NPZ products, sparse footprint counts, weight histograms and PSF/leakage summaries; no plot rule reads a catalogue or fits a model.
Every figure is a declared output and is overwritten when its plot rule runs.

After a full run, use the same config and output roots to render changed plots:

```bash
snakemake --profile workflow/profiles/default -s workflow/Snakefile \
    --configfile <run.yaml> --cores 4 cosmo_val_plots
```

To force every figure to be restyled, while **refusing to run any computation even if a cache is missing**, restrict the allowed rules:

```bash
plot_rules=(cosmo_val_plots cv_plot_rho_stats cv_plot_tau_stats \
    cv_plot_rho_tau_fits cv_plot_footprints cv_plot_objectwise_leakage \
    cv_plot_weights cv_plot_2pcf cv_ratio_xi_sys_xi cv_plot_pure_eb \
    cv_plot_cosebis cv_plot_pseudo_cl covariance_plot)
snakemake --profile workflow/profiles/default -s workflow/Snakefile \
    --configfile <run.yaml> --cores 4 --forceall \
    --allowed-rules "${plot_rules[@]}" -- cosmo_val_plots
```

Run this on an allocation, using the host's container/bind settings as usual.
Without the rule restriction, requesting a missing data product can schedule its producer.
A pre-split run needs one compute pass to create the new caches: old pure-E/B NPZs lack the comparison vectors and old COSEBIs NPZs contain only the fiducial cut.
That pass derives cosmological products only from the already-sealed integration SACC; no unsealed vector is added for plotting.
The objectwise rule now calls the spin-2 regression directly rather than the external all-in-one exploratory driver, so it produces the suite's leakage-coefficient comparison rather than unrelated 1D-fit/scatter side effects.

To reproduce a run from the image alone, opt out:

```bash
snakemake --profile workflow/profiles/candide --config checkout_pythonpath=false <target>
```

Either way the checkout has to sit on a disk the jobs see (next section).

Most of the time this default is all you need. Reach for a different *image*
only when the dependency stack changed — a new package, a lockfile bump — not
when only `src/` did; "Running an image other than your own" below has the
override.

### Never write `/automnt/nXXdataN` in a path

Use the plain form `/nXXdataN/...` in every rule, config, and invocation
directory. `/automnt/nXXdataN` works only from a node that does *not* own that
disk. On the owning node the disk is mounted directly at `/nXXdataN` and there
is no `/automnt/nXXdataN` entry at all, so a job that lands there dies about one
second after the allocation starts, before any log file is written. This is why
`n17` is in the profile's exclude list. `common.py` spells the launched
checkout, `COSMO_VAL` and `COSMO_INFERENCE` in the plain form whatever spelling
it is given (a symlink, a relative path, `/automnt`), and Snakemake matches a
target by its path string, so name file targets in the plain form too; keep new
paths the same. A job sees a plain path only on a disk the profile binds by
name — `/home`, `/n17data`, `/n23data1`, `/n09data` (the `/automnt` bind does
not serve it) — so the checkout and both output roots sit on one of those. To
work on another disk, add it to both bind lists: the candide profile's
`apptainer-args` and `container.DEFAULT_BINDS`.

### Run Snakemake from the host, never from inside the container

`snakemake` is a thin host-side tool, installed once per machine on the
image's Python:

```bash
uv tool install --python 3.12 snakemake --with snakemake-executor-plugin-slurm
```

Any Snakemake version works, but it must run on the image's Python (3.12): a
`script:` job loads the host's `snakemake` package into the image's interpreter,
since the image carries none.

Run every `snakemake` command directly on the host — do not `apptainer shell`
first.
Snakemake itself never touches the science stack; it only reads rule
definitions and submits jobs. Each job carries its own `apptainer exec`
wrapping from the profile (see above), so the container is where the science
code runs, not where the orchestrator runs — one container per job, never a
nested one.

### The container image — one per person

Everything runs one image, published by CI as a registry tag:

```
docker://ghcr.io/cosmostat/sp_validation:develop
```

**Each person keeps their own copy of it.** There is no shared image directory:
you pull your own file, you refresh it when you want to, and nobody else's
refresh moves the ground under your running jobs. The canonical path is

```
~/.cache/sp_validation/sp_validation.sif
```

and a small CLI, `spv-container`, is what puts it there and tells you about it:

```bash
spv-container pull          # fetch :develop to the canonical path (~1.5 GB / ~15 min)
spv-container status        # what is here, which commit it was built from, how current
spv-container exec <cmd>    # run something inside it, candide binds already applied
```

It ships as a console script with the package, and — being stdlib-only, because
it has to run on the *host* — also works straight from a checkout with nothing
installed: run `python3 src/sp_validation/container.py`, or put it on your PATH
once (the README's install step):

```bash
ln -s "$PWD/src/sp_validation/container.py" ~/.local/bin/spv-container
```

**Do the pull from a compute node**, not the login node: it moves ~1.5 GB and
takes about fifteen minutes. `pull` writes to a temporary name and renames, so a
job either gets the whole old image or the whole new one; jobs already running
hold the old file open and finish against it unharmed.

```bash
salloc -p comp -c 4 --time=01:00:00 --exclude=n17,n36 --no-shell   # note the job id
srun --jobid=<id> spv-container pull
scancel <id>
```

**How the workflow finds it.** One resolution order, shared by the CLI and the
workflow: your **sandbox** if you have built one (below), else your **`.sif`** if
you have pulled one, else the **registry tag** — which Snakemake autopulls into
`.snakemake/singularity` under the working directory. That works, but re-pulls
once per run directory, so `spv-container pull` is the path to prefer. Snakemake
accepts all three forms, a sandbox directory included. The tag itself is written
down once, as
`CONTAINER_URI` in `sp_validation/container.py`, which `workflow/common.py`
re-exports; the image-sims `sif:` config key defaults to `null` and resolves the
same way. Override any of it with `--config container=...` (below), or point
somewhere else entirely with `SPV_CONTAINER`.

At launch the workflow prints one advisory line if your image was built from a
commit behind your checkout. It never fails the run — an older image is normally
fine, since the checkout's `src/` is what rules import (see above). It matters
when the *dependency stack* moved: a new package, a lockfile bump.

#### When you need to install something: the sandbox

The pristine SIF is read-only, which is what you want almost always — it is
exactly the published image, and two people running it run the same thing. But
mid-analysis you sometimes need a package the image does not carry yet, and
rebuilding through CI to find out whether it helps is too slow a loop.

For that, unpack the image into a writable directory once:

```bash
spv-container sandbox                        # ~/.cache/sp_validation/sandbox/
spv-container exec --writable pip install <pkg>
```

Writes into a sandbox persist. It is opt-in — nothing builds one for you — and
once it exists **it takes precedence over the SIF everywhere, workflow jobs
included**, so a package you install this way is available to your Snakemake runs
without any further wiring. Jobs exec it read-only; only `--writable` writes.

The cost is that what you are running is no longer fully described by a revision
label. `spv-container status` says which layer is live and flags that, and the
workflow prints one line at launch when a sandbox is in play — the divergence is
visible, never silent. When you are done exploring, either fold the dependency
into `pyproject.toml` (the real fix) or reset to a clean image:

```bash
spv-container pull                  # refresh the pristine SIF
spv-container sandbox --force       # discard the sandbox, rebuild from it
```

**Where the image comes from.** CI (`.github/workflows/deploy-image.yml`) builds
it on every push, `FROM ghcr.io/cosmostat/shapepipe:im_sims` with `uv sync
--frozen` against `uv.lock`, and publishes to `ghcr.io/cosmostat/sp_validation`
tagged by branch — so `:develop` tracks the tip of `develop`. The package is
public; no credentials are needed. Your pulled file is a *snapshot*: CI
publishing a new image changes nothing until you pull again.

`spv-container status` reads `org.opencontainers.image.revision` — the
sp_validation commit the image was built from — and places it against your
checkout's `HEAD`, naming which layer (sandbox or SIF) it read. The image-sims workflow records the same label in
`m_bias_results.yaml` as `ghcr_revision`, so a result file says which image
produced the number.

#### Running an image other than your own

`container` is a config key read by every entry Snakefile
(`common.resolve_container`), so one flag overrides the default everywhere at
once — a local file, or any CI tag:

```bash
snakemake --profile workflow/profiles/candide --config container=/path/to/my.sif <target>
snakemake --profile workflow/profiles/candide \
    --config container=docker://ghcr.io/cosmostat/sp_validation:my-branch <target>
```

CI tags an image for **every** branch, by sanitized branch name (`/` → `-`), so
the second form is how you test a branch's own stack. Snakemake autopulls a tag
per run directory (~15 minutes — from a compute node); `spv-container pull --tag
<uri>` instead puts it at your canonical path, where it becomes your default.

For the image-sims workflow, set `image_sims: {sif: ...}` in your run config.
Either way the image has to sit under one of the profile's bind mounts to be
visible.

### Checking the workflow itself

`workflow/tests/` checks DAG properties through the host launcher, on a toy
checkout and — on candide — on the real papers:

```bash
uv run --isolated --no-project --python 3.12 --with snakemake \
    --with snakemake-executor-plugin-slurm --with pytest \
    pytest workflow/tests
```

CI runs the same suite with `-m "not candide"`. `test_container_smoke`
submits one real SLURM job through the candide profile, so it runs only where
`sbatch` exists — a candide login node — and skips on compute nodes.

### `snakemake` in `script:` files

Every script run via a rule's `script:` directive uses a bare `snakemake`
name (`snakemake.input[...]`, etc.) with no import — Snakemake injects it as
a module global before the script runs. `from snakemake.script import
snakemake` is IDE-hint-only and raises `ImportError` if actually executed.
