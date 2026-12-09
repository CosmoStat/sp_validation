# Image-Simulation Workflow

One CI-built container (`ghcr.io/cosmostat/sp_validation`) and one Snakemake
workflow (`workflow/image_sims/Snakefile`) run the full chain from a staged
CFIS field through simulated exposures and SWarp coadds (`unions-twin` from
`UNIONS-WL/MultiBand_ImSim`), ShapePipe (`sp run`), metacalibration
(`sp_validation.response`), and global + per-true-redshift-bin `m(z)`.

## Quick start

> **Using Claude Code?** This repo includes `.claude/skills/image-sims/SKILL.md`,
> so you can ask Claude in plain English which starter config to copy, what key
> controls a setting, or to dry-run a config tweak for you.

1. **Pull the container once** (from a compute node):

   ```bash
   spv-container pull
   ```

2. **Copy a starter config from `workflow/image_sims/examples/`** and edit the
   paths or science knobs you want to vary:

   - `examples/existing_blended_zbins.yaml` — measure global + per-true-`z`-bin
     `m(z)` on existing ShapePipe catalogues on disk (~1 min, no image-sim or
     ShapePipe compute).
   - `examples/blended_psfex.yaml` — fiducial end-to-end blended SKiLLS +
     TRILEGAL stars + spatially varying real PSFEx (`vary: true`) → ShapePipe
     (`psf_model: psfex`) → `m(z)`.
   - `examples/grid_psfex.yaml` — isolated 10″ lattice + real v2.0.0 PSFEx
     stamps at CCD centre (`vary: false`) → ShapePipe (`psf_model: fake`) →
     `m(z)`. (Isolated baselines use real PSFEx stamps rather than Moffat,
     which shifts bright paired `m_1` by `−1.45 ± 0.19 × 10⁻³`, 7.6σ.)

   Standard UNIONS v2 calibration settings (`mask_config`, `weight_table`
   defaulting to `${unions_v2}/v2.0.0/catalogs/des_weights.fits`,
   `des_min_count`) default in `workflow/image_sims/config.yaml`, and named
   data roots (`${unions_imsim}`, `${unions_v2}`, `${unions_data}`, …) expand
   automatically from `config/data_roots.yaml` across Fir and Nibi (override
   with `SPV_ROOT_<NAME>`; `vos:` URIs cache once into
   `~/.cache/sp_validation/vos/`). For ShapePipe runs, set `shapepipe_repo` in
   your YAML, export `SHAPEPIPE_REPO`, or put `shapepipe/workflow/bin` on
   `PATH`.

3. **Dry-run, then execute** (put targets *before* `--configfile`; use
   `workflow/profiles/{fir,nibi,candide,default}`):

   ```bash
   snakemake --profile workflow/profiles/fir -s workflow/image_sims/Snakefile \
       im_mbias -j 8 -n --configfile my_run.yaml

   snakemake --profile workflow/profiles/fir -s workflow/image_sims/Snakefile \
       im_mbias -j 8 --configfile my_run.yaml
   ```

`im_mbias` prints a summary table and writes
`{output_dir}/results/m_bias_results.yaml` containing global `m1, m2, c1, c2`,
their tile-jackknife covariance, provenance, and (when `z_bin_edges` is set) a
`z_bins:` section with per-true-`z`-bin `m_i`, `c_i`, jackknife covariances,
branch counts, and truth-match fractions.

> **Note on true-`z` bins:** Constant-shear `m_i` in true-redshift bins is a
> diagnostic of shear calibration as a function of true redshift. It does not
> include photo-`z` bin assignment scatter or cross-redshift blending coupling
> (`n_\gamma(z)`), and should not be quoted as photo-`z`-binned tomographic `m`.

## Three entry points, one schema

- **End-to-end:** set `generate:` (see `examples/blended_psfex.yaml` and
  `examples/grid_psfex.yaml`).
- **Pre-built simulated tiles:** omit `generate:` and `catalogues:`, point
  `sims_dir` at existing `{branch}_{layout}_{num}` directories (plus
  `psf_dict:` when `psf_model: fake`).
- **Pre-merged catalogues (HDF5 or HATS):** set `catalogues:` with a `{sim}`
  placeholder (e.g. `/path/to/products/{sim}/final_cat_{sim}.hdf5` or a HATS
  catalogue directory; see `examples/existing_blended_zbins.yaml`).

## Staging inputs and new CFIS fields

Input resolution is two-layer:

1. **Shared cluster roots (zero copy):** On Fir and Nibi, `${unions_imsim}` and
   `${unions_v2}` in `config/data_roots.yaml` resolve directly to shared
   read-only storage (`fields/`, `skills/`, `exp_psf/`, `des_weights.fits`), so
   zero staging rules enter the DAG.
2. **Automatic login-node self-staging (CADC VOSpace):** On machines without a
   local root (Candide, laptops, fresh clusters), `${unions_imsim}` and
   `${unions_v2}` fall back to `vos:cfis/weak_lensing/ShapePipe/...`. Snakemake
   stages any missing files once into `~/.cache/sp_validation/vos/` via
   login-node `localrule`s (`im_stage_vos_*` and `im_stage_field`, using
   `~/.ssl/cadcproxy.pem`) so compute jobs only ever read local files.

To twin a brand-new patch of real DR6 tiles from CADC automatically inside the
workflow, add a `stage:` block under `generate:` (either `tiles: [...]` or
`seed:` + `n:` + `manifest:`):

```yaml
  generate:
    campaign_dir: /scratch/$USER/field-253
    stage:
      seed: "253.246"
      n: 25
      manifest: /path/to/MANIFEST.json
```

Or stage manually from a login node with the CLI:

```bash
python -m sp_validation.image_sims.stage nearest --seed 253.246 --n 25 \
    --manifest /path/to/MANIFEST.json /scratch/$USER/field-253
python -m sp_validation.image_sims.stage fetch /scratch/$USER/field-253
```
