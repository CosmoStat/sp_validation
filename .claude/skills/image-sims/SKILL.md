---
name: image-sims
description: Guide collaborators through running, configuring, and interpreting UNIONS image-simulation m-bias runs in sp_validation (`workflow/image_sims/Snakefile`, `unions-twin`, ShapePipe `sp run`, and per-true-z-bin `m(z)`). Use whenever a user asks about image simulations, m-bias, `m(z)`, `unions-twin`, `im_mbias`, `im_calibrate`, `mask_v2.0_im_sim.yaml`, `workflow/image_sims/`, or asks how to change a simulation setting, find which file controls a parameter, or plug in a new catalogue or selection.
---

# UNIONS Image Simulations (`sp_validation`)

## How to help collaborators using this skill

Many scientists running this workflow are **not** Claude-native or Snakemake-native. They will ask natural, exploratory questions like:
- *"How do I change the redshift bins?"*
- *"Which file controls the PSF or blending?"*
- *"Can I test a different selection cut without rerunning everything?"*
- *"How do I plug in my own catalogue or add a new column?"*

Work with them like a patient colleague who knows the repo inside out:
1. **Start with the simplest thing that answers their science question.** If they only want to vary cuts, weights, matching rules, or redshift bins, start from pre-merged catalogues (`examples/existing_blended_zbins.yaml`, ~1 min) instead of regenerating images and rerunning ShapePipe.
2. **Name the exact file and key in plain English.** Show what is a **config-only change** (almost everything) versus what actually requires **editing Python code**.
3. **Keep commands transparent and copy-pasteable.** Offer to write their run YAML and run the `-n` dry-run for them, and always show the exact command so they can also run or tweak it themselves by hand.
4. **Always dry-run (`-n`) before executing**, and check that any real compute runs inside a SLURM allocation (never multi-core jobs on a login node).

---

## Where everything lives (file map)

| What you want to change or inspect | File |
|---|---|
| Copy-and-edit starter run configs | `workflow/image_sims/examples/` (`existing_blended_zbins.yaml`, `blended_psfex.yaml`, `grid_psfex.yaml`) |
| Workflow defaults & full key reference | `workflow/image_sims/config.yaml` |
| Standalone workflow entry point & rules | `workflow/image_sims/Snakefile`, `workflow/rules/image_sims.smk` |
| Cluster data paths (`${unions_imsim}`, `${unions_v2}`, `${unions_data}`) | `config/data_roots.yaml` (override any root with `SPV_ROOT_<NAME>`) |
| Cluster execution profiles | `workflow/profiles/{fir,nibi,candide,default}/config.yaml` |
| Simulation galaxy selection cuts | `config/calibration/mask_v2.0_im_sim.yaml` |
| Truth matching & per-true-`z`-bin accumulation | `src/sp_validation/image_sims/truth.py`, `src/sp_validation/sample/pipeline.py` |
| `m`/`c` estimator & tile-jackknife summary | `workflow/scripts/im_mbias.py`, `src/sp_validation/response.py` |
| Staging a new CFIS field from CADC | `src/sp_validation/image_sims/stage.py` |
| Image generator (`unions-twin`, baked into container) | `UNIONS-WL/MultiBand_ImSim` (`unions/twin.py`) |

---

## Three entry points (all use one schema under `image_sims:`)

1. **Pre-merged catalogues (~1 min, no sim or ShapePipe compute):**
   Start from `workflow/image_sims/examples/existing_blended_zbins.yaml`. Sets `catalogues:` to either ShapePipe HDF5 (`final_cat_{sim}.hdf5`) or a HATS directory, skipping generation and ShapePipe completely.
2. **End-to-end (generate → ShapePipe → calibrate → `m(z)`):**
   Start from `workflow/image_sims/examples/blended_psfex.yaml` (fiducial blended SKiLLS + TRILEGAL stars + spatially varying real PSFEx) or `workflow/image_sims/examples/grid_psfex.yaml` (isolated 10″ lattice + real v2.0.0 PSFEx stamps at CCD centre). Runs `unions-twin` + `swarp` inside the single CI-built container, then drives ShapePipe `sp run`, then calibrates.
3. **Pre-built simulated tiles (ShapePipe → calibrate → `m(z)`):**
   Omit both `generate:` and `catalogues:`, point `sims_dir:` at existing `{branch}_{layout}_{num}` directories (plus `psf_dict:` when `psf_model: fake`).

---

## Running the workflow

1. **Pull the container once** (from a compute node):
   ```bash
   spv-container pull
   ```
2. **Copy a starter YAML** from `workflow/image_sims/examples/` to your working directory and edit `output_dir` (and `sims_dir` / `num` for new runs).
   - For ShapePipe runs, either set `shapepipe_repo: /path/to/shapepipe` in the YAML, export `SHAPEPIPE_REPO`, or put `shapepipe/workflow/bin` on `PATH`.
3. **Dry-run first, then execute** (always put the target `im_mbias` *before* `--configfile`):
   ```bash
   # Fir / Nibi inside a SLURM allocation (swap profile to candide or default):
   snakemake --profile workflow/profiles/fir -s workflow/image_sims/Snakefile \
       im_mbias -j 8 -n --configfile my_run.yaml

   snakemake --profile workflow/profiles/fir -s workflow/image_sims/Snakefile \
       im_mbias -j 8 --configfile my_run.yaml
   ```

Useful partial targets: `im_generate_all`, `im_manifest_only`, `im_shapepipe_all`, `im_calibrate_all`, `im_mbias`.

---

## Common "How do I…?" recipes (config-only unless noted)

- **Change redshift bins or matching rule:**
  Edit `z_bin_edges: [0.10, 0.38, 0.55, 0.75, 1.20]` and `z_match: brightest` (`brightest`, `nearest`, or `flux_weighted`; `z_match_radius_arcsec: 1.0`). Set `z_bin_edges: null` for global `m` only.
- **Test quickly on 1–2 tiles before running a full field:**
  Set `tile_ids: ["204.240", "205.240"]` (limits both `unions-twin` generation and ShapePipe).
- **Switch blended vs isolated grid:**
  Set `layout: skills` (realistic SKiLLS positions + optional `star_population:`) vs `layout: grid` (with `generate.grid_spacing_arcsec: 10.0`).
- **Switch PSF model:**
  - Real PSFEx (`vary: true` + `psf_model: psfex` for fiducial blended runs; `vary: false` + `psf_model: fake` for isolated-grid baselines): set `generate.psf: {model: psfex, psfex_models: ${unions_imsim}/exp_psf, vary: true|false}`. Does **not** need `generate.stars`.
  - Analytic CCD-matched Moffat *(diagnostic only — do not use for science baselines)*: set `psf_model: fake`, `generate.stars: ${unions_v2}/v2.0.0/catalogs/stars/dataset`, and `generate.psf: {model: moffat}`. Relative to bare v2.0.0 PSFEx stamps, Moffat shifts bright paired `m_1` by `−1.45 ± 0.19 × 10⁻³` (7.6σ).
- **Change selection cuts:**
  Copy `config/calibration/mask_v2.0_im_sim.yaml`, edit the cut, and point `mask_config:` at your copy.
- **Change galaxy weighting:**
  `weight_table` defaults to `${unions_v2}/v2.0.0/catalogs/des_weights.fits` (26 KB DES weights table, fetched automatically from VOSpace if not on local cluster storage). You can also pass a calibrated HATS directory, `unit` (unweighted), or `self` (diagnostic only — see traps below).
- **Point at inputs in a different directory or twin a brand-new CFIS field:**
  Shared roots (`${unions_imsim}`, `${unions_v2}`) resolve to local read-only cluster storage on Fir and Nibi (zero copy), and automatically fall back to CADC VOSpace via login-node `localrule`s (`~/.cache/sp_validation/vos/`, needs `~/.ssl/cadcproxy.pem`) on machines without local storage. Override any root with `SPV_ROOT_UNIONS_IMSIM=/my/path` or `SPV_ROOT_UNIONS_V2=/my/path`. To stage a brand-new CFIS field inside Snakemake, add `generate.stage: {tiles: ["253.246", ...]}` or `generate.stage: {seed: "253.246", n: 25, manifest: "/path/MANIFEST.json"}` alongside your local `generate.campaign_dir`.
- **Change `generate:` settings on a new run:**
  Always bump `num:` (e.g. `2-blended` → `3-blended`) or clear the old run directories. `unions-twin` resumes by skipping existing exposure/tile FITS files on disk.
- **Where code changes live (when config isn't enough):**
  - New truth-matching logic or new subsample definitions (e.g. binning by another column or photo-`z`): `src/sp_validation/image_sims/truth.py` passes a `subsamples(derived, keep)` callback into `sp_validation.sample.pipeline.accumulate_catalogue`.
  - New image-level physics (galaxy models, noise, PSF drawing, `z_slices` redshift-dependent shear): `UNIONS-WL/MultiBand_ImSim` (`unions/twin.py`), then bump `IMSIM_REF` in `Dockerfile`.

---

## Reading the outputs & scientific guardrails

Outputs under `{output_dir}/`:
- `results/m_bias_results.yaml` — headline global `m1, m2, c1, c2`, tile-jackknife `mc_covariance`, provenance, and (when `z_bin_edges` is set) `z_bins:` with per-bin `m_i, c_i`, covariances, branch counts, and `match_summary`.
- `{sim}/response_sums_{shape}.npz` and `{sim}/response_sums_{shape}_zbin{b}.npz` — standard `sp_validation.response.Sums` archives you can inspect directly in Python (`response.Sums.load(...)`) to test alternative weight tables or S/N cuts without rerunning calibration (see `docs/source/response_calibration.md`).
- `{sim}/truth_match_{shape}.yaml` — per-branch match fraction and multi-match blend fraction.

Keep these guardrails in mind when interpreting results:
- **True-`z` vs photo-`z` scope:** Constant-shear `m_i` in true-redshift bins is a diagnostic of shear calibration vs true redshift. It does **not** include photo-`z` bin-assignment scatter or cross-redshift blending coupling (`n_γ(z)`), so never quote it as photo-`z`-binned tomographic `m`.
- **Prefer real PSFEx over Moffat:** Both blended calibrations and isolated baselines should use real v2.0.0 PSFEx models (`psf.model: psfex`). Moffat stamps shift bright paired `m_1` by `−1.45 ± 0.19 × 10⁻³` (7.6σ) relative to real PSFEx stamps and are kept only as an opt-in diagnostic.
- **Keep the data weight table fixed:** Fitting the DES weight table on the simulations themselves (`weight_table: self`) correlates weights with measured shapes and biases `m` by `≈ −1/N` per cell.
- **ShapePipe on Fir:** ShapePipe `develop` ships `profiles/{candide,nibi}`; running `sp_profile: fir` with `sp_args: "--in-allocation"` currently uses ShapePipe's `feat/fir-image-sims` branch until `profiles/fir` merges to `develop`.
- **Cluster safety:** Never run multi-core Snakemake or `unions-twin` jobs on a login node; allocate compute resources first (`salloc` / `sbatch` on Fir/Nibi, or `--profile workflow/profiles/candide` on Candide).
- **Real-data blinding:** Image simulations are unblinded, but never touch or inspect real-data `.blind.json` files or set `blind: none` on real catalogues.
