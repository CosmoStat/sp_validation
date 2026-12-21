---
name: image-sims
description: Guide collaborators through running, configuring, and interpreting UNIONS image-simulation m-bias runs in sp_validation (`workflow/image_sims/Snakefile`, `narcissus` image generation via `sp_validation.image_sims.generate`, ShapePipe `sp run`, and per-true-z-bin `m(z)`). Use whenever a user asks about image simulations, m-bias, `m(z)`, `narcissus`, `im_mbias`, `im_calibrate`, `mask_v2.0_im_sim.yaml`, `workflow/image_sims/`, or asks how to change a simulation setting, find which file controls a parameter, or plug in a new catalogue or selection.
---

# UNIONS Image Simulations (`sp_validation`)

Read `workflow/image_sims/README.md` and `workflow/image_sims/config.yaml` for
the full command syntax, entry points, and self-staging details.

## Working with collaborators

Many scientists using this workflow are **not** Claude-native or Snakemake-native.
Meet plain-English questions (*"how do I change z bins?"*, *"which file controls
the PSF?"*, *"can I test a cut without regenerating?"*) directly:

1. **Pick the fastest path first:** for cuts, weights, matching, or `z`-binning
   changes, start from `examples/existing_blended_zbins.yaml` (~1 min on Fir)
   instead of regenerating images and rerunning ShapePipe.
2. **Name the exact file and key in plain English**, distinguishing **config-only
   edits** (almost everything: `z_bin_edges`, `z_match`, `tile_ids`, `layout`,
   `psf`, `star_population`, `mask_config`, `weight_table`, `generate.stage`)
   from **code changes** (`src/sp_validation/image_sims/truth.py` for new
   matching/subsample columns; `src/sp_validation/image_sims/generate.py` and
   `cailmdaley/narcissus` (`narcissus.images.injection`) for image physics).
3. **Keep commands transparent:** offer to copy/edit the run YAML and run `-n`,
   while always showing the exact command so they can run it themselves.
4. **Always dry-run (`-n`) first**, run `module load apptainer` on Alliance
   clusters (Fir/Nibi), put `im_mbias` *before* `--configfile`, and never run
   multi-core jobs on a cluster login node (allocate compute via
   `salloc`/`sbatch` on Fir/Nibi or `--profile workflow/profiles/candide`).

## File map

| What to inspect or change | File |
|---|---|
| Starter run configs | `workflow/image_sims/examples/{blended_psfex,grid_psfex,existing_blended_zbins}.yaml` |
| Science option presets (ASTRA) | `papers/tomographic/catalog/analyses/shear_calibration/options.yaml`, `astra.yaml` |
| Operational defaults & keys | `workflow/image_sims/config.yaml` |
| Workflow rules & self-staging | `workflow/image_sims/Snakefile`, `workflow/rules/image_sims.smk` |
| Cluster roots (`unions_imsim`, `unions_v2`) | `config/data_roots.yaml` (override via `SPV_ROOT_<NAME>`) |
| Cluster profiles | `workflow/profiles/{fir,nibi,candide,default}/config.yaml` |
| Galaxy selection mask | `config/calibration/mask_v2.0_im_sim.yaml` |
| Truth matching & per-bin accumulation | `src/sp_validation/image_sims/truth.py`, `src/sp_validation/sample/pipeline.py` |
| `m`/`c` estimator & tile jackknife | `workflow/scripts/im_mbias.py`, `src/sp_validation/response.py` |
| CFIS field staging CLI | `src/sp_validation/image_sims/stage.py` |

## Scientific & operational guardrails

- **True-`z` vs photo-`z` scope:** constant-shear `m_i` in true-`z` bins is a
  true-redshift diagnostic only — never quote it as photo-`z` tomographic `m`
  (omits photo-`z` scatter and cross-`z` blending `n_γ(z)`).
- **PSF and stars are orthogonal to galaxy layout:** `decisions.galaxy_layout`
  (`skills_positions` vs `lattice_10arcsec`) controls only galaxy placement,
  while `decisions.psf_model` independently switches stars + PSF treatment for
  both layouts (`psfex_stamps` = TRILEGAL stars + spatially varying PSFEx fitted
  by ShapePipe; `psfex_stamps_centre` = exact CCD-centre PSFEx stamp with no
  stars and `psf_model: fake`). Real exposure PSFEx models are the sole PSF path.
- **Keep the data weight table fixed:** `weight_table: self` correlates weights
  with measured shapes and biases `m` by `≈ −1/N` per cell; keep the default
  `des_weights.fits` table unless diagnosing that effect.
- **Bump `num:` when changing `generate:` knobs:** `sp_validation.image_sims.generate` resumes by
  skipping existing exposure/tile FITS files on disk.
- **Real-data blinding:** simulations are unblinded, but never inspect real
  `.blind.json` files or set `blind: none` on real catalogues.
