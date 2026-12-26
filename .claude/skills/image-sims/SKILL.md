---
name: image-sims
description: Guide collaborators through running, configuring, and interpreting UNIONS five-band image-simulation m-bias runs in sp_validation (`workflow/image_sims/Snakefile`, `narcissus.images.five_band` via `sp_validation.image_sims.generate`, ShapePipe `edge` `sp run`, and `sp_validation.image_sims.score` / `im_mbias`). Use whenever a user asks about image simulations, m-bias, `m(z)`, `narcissus`, `im_mbias`, `mask_per_image_detection_im_sim.yaml`, `workflow/image_sims/`, or asks how to change a simulation setting, find which file controls a parameter, or score an existing run.
---

# UNIONS Image Simulations (`sp_validation`)

Read `workflow/image_sims/README.md` and `workflow/image_sims/config.yaml` for
the full command syntax, entry points, and cluster profiles.

## Working with collaborators

Many scientists using this workflow are **not** Claude-native or Snakemake-native.
Meet plain-English questions (*"how do I change z bins?"*, *"which file controls
the PSF?"*, *"can I test a cut without regenerating?"*) directly:

1. **Pick the fastest path first:** for cuts, weights, splits, or paired
   comparisons on an already-measured run, start from
   `workflow/image_sims/examples/score_existing_runs.yaml` (`generate: null`,
   `measure: false`) instead of regenerating images and rerunning ShapePipe.
2. **Name the exact file and key in plain English**, distinguishing **config-only
   edits** (`set_dir`, `output_dir`, `run_dir`, `against_run_dir`, `pairs`,
   `tiles`, `score_by`, `fit_z`, `fit_g`, `bands`, `photoz_weights`,
   `mask_config`, `z_bin_edges`, `z_match`, `star_mask`, `generate`) from
   **code changes** (`src/sp_validation/image_sims/score.py` for scoring and
   splits; `narcissus.images.five_band` for five-band forward modeling).
3. **Keep commands transparent:** offer to copy/edit the run YAML and run `-n`,
   while always showing the exact command so they can run it themselves.
4. **Always dry-run (`-n`) first**, put `im_mbias` *before* `--configfile`, and
   never run multi-core jobs on a login node (allocate compute via Slurm or
   `--profile workflow/profiles/candide`).

## File map

| What to inspect or change | File |
|---|---|
| Starter run configs | `workflow/image_sims/examples/{five_band_candide,score_existing_runs}.yaml` |
| Operational defaults & keys | `workflow/image_sims/config.yaml` |
| Workflow rules | `workflow/image_sims/Snakefile`, `workflow/rules/image_sims.smk` |
| Cluster roots (`unions_imsim`, `unions_v2`) | `config/data_roots.yaml` (override via `SPV_ROOT_<NAME>`) |
| Cluster profiles | `workflow/profiles/{fir,nibi,candide,default}/config.yaml` |
| Galaxy selection mask & score weights | `config/calibration/mask_per_image_detection_im_sim.yaml` |
| Five-band drawing bridge | `src/sp_validation/image_sims/generate.py` (invokes `narcissus.images.five_band`) |
| Authoritative `m` scorer & jackknife | `src/sp_validation/image_sims/score.py`, `workflow/scripts/im_mbias.py` |
| Truth matching & star masking helpers | `src/sp_validation/image_sims/truth.py` |

## Scientific & operational guardrails

- **True-`z` vs photo-`z` scope:** constant-shear `m_i` in true-`z` bins is a
  true-redshift diagnostic only — never quote it as photo-`z` tomographic `m`
  (omits photo-`z` scatter and cross-`z` blending `n_γ(z)`).
- **ShapePipe `edge` keys only:** use `psf_model: fitted` (or `fake`),
  `bands: u,g,i,z`, `photoz_weights`, `fit_z` (`hsc_z_dir`), and `fit_g`
  (`hsc_g_dir`). The workflow rejects dropped pre-edge keys (`tractor`,
  `frostz`, `aperture_photometry`, `hsc_z_fit`, and `psf_model: psfex`).
- **Keep the data weight table fixed:** self-fitted weights correlate with
  measured shapes and bias `m` by `≈ −1/N` per cell; keep the score-weight
  table named by `mask_per_image_detection_im_sim.yaml`.
- **Real-data blinding:** simulations are unblinded, but never inspect real
  `.blind.json` files or set `blind: none` on real catalogues.
