# Image-Simulation Workflow

One container (`ghcr.io/cosmostat/sp_validation`) and one Snakemake workflow
(`workflow/image_sims/Snakefile`) take a staged CFIS campaign through simulated
exposures and SWarp coadds (`unions-twin` from `UNIONS-WL/MultiBand_ImSim`),
ShapePipe (`sp run`), metacalibration (`sp_validation.response`), and global +
per-true-redshift-bin multiplicative shear bias `m(z)`.

## 1. Stage a real CFIS field (optional, login node)

To generate new twin simulations, first stage a patch of real DR6 tiles and
their exposures from CADC (needs `~/.ssl/cadcproxy.pem`):

```bash
python -m sp_validation.image_sims.stage nearest --seed 253.246 --n 25 \
    --manifest /path/to/MANIFEST.json /scratch/$USER/field-253
python -m sp_validation.image_sims.stage fetch /scratch/$USER/field-253
```

## 2. Configure a run

Operational defaults live in `workflow/image_sims/config.yaml`. Write a small
run config (`my_run.yaml`) specifying your paths, science knobs, and whichever
entry point fits your run:

### End-to-end (generate + ShapePipe + per-true-z-bin `m`)

```yaml
image_sims:
  grids_base: /scratch/$USER/imsim/run-blended25
  input_sims_base: /scratch/$USER/imsim/sims
  layout: skills
  num: 2-blended
  shapepipe_repo: /path/to/shapepipe
  sp_profile: candide         # 'candide' or 'nibi' on ShapePipe develop;
                              # on Fir, use ShapePipe's feat/fir-image-sims with
                              # sp_profile: fir and sp_args: "--in-allocation"
  psf_model: psfex            # fits PSFEx to simulated stars (use 'fake' for Moffat/grid)
  generate:
    campaign_dir: /scratch/$USER/field-253
    stars: /path/to/v2.0.0/catalogs/stars/dataset
    skills: /path/to/skills/galaxies/skills_v07Ds_input_part*.feather
    mag_column: r_SDSS_apparent_corr
    mag_range: [15.0, 27.0]
    shear: 0.025
    seed: 2
    psf:
      model: psfex
      psfex_models: /path/to/exp_psf
      vary: true
    star_population:
      catalogue: /path/to/trilegal_stars.feather
      mag_range: [17.5, 26.0]
  mask_config: config/calibration/mask_v2.0_im_sim.yaml
  weight_table: /path/to/v2.0.0/catalogs/calibrated
  des_min_count: 3
  z_bin_edges: [0.10, 0.38, 0.55, 0.75, 1.20]
  z_match: brightest          # brightest | nearest | flux_weighted
```

### Quick start: measure per-true-`z`-bin `m(z)` on existing products on disk

If simulated tiles and merged ShapePipe catalogues (`final_cat_{sim}.hdf5` or
HATS directories) are already on disk (e.g. `skills_2-blended` or `grid_2`),
no generation or ShapePipe run is needed:

```yaml
image_sims:
  grids_base: /scratch/$USER/imsim/measure-blended-zbins
  input_sims_base: /scratch/$USER/imsim/sims
  layout: skills
  num: 2-blended
  catalogues: /scratch/$USER/imsim/products/{sim}/final_cat_{sim}.hdf5
  # Only needed when existing truth.fits carries SKILLS_INDEX instead of Z_TRUE:
  skills_catalogue: /scratch/$USER/imsim/inputs/skills/galaxies/skills_v07Ds_input_part*.feather
  mask_config: config/calibration/mask_v2.0_im_sim.yaml
  weight_table: /project/rrg-kyi/cdaley/unions/data/v2.x/v2.0.0/catalogs/calibrated
  des_min_count: 3
  z_bin_edges: [0.10, 0.38, 0.55, 0.75, 1.20]
  z_match: brightest          # brightest | nearest | flux_weighted
```

- **Pre-built tiles only:** omit `generate:` and `catalogues:`, and set
  `shapepipe_repo:` + `input_sims_base:` (plus `psf_dict:` when `psf_model: fake`).
- **Cluster profiles:** `workflow/profiles/{fir,nibi,candide,default}`.

## 3. Run

Always dry-run first with `-n` (put targets *before* `--configfile`):

```bash
# On a Fir or Nibi SLURM allocation (or swap fir -> candide / default):
snakemake --profile workflow/profiles/fir -s workflow/image_sims/Snakefile \
    im_mbias -j 8 -n --configfile my_run.yaml

# Remove -n to execute:
snakemake --profile workflow/profiles/fir -s workflow/image_sims/Snakefile \
    im_mbias -j 8 --configfile my_run.yaml
```

The headline output is `{grids_base}/results/m_bias_results.yaml`, containing
global `m1, m2, c1, c2`, their tile-jackknife covariance, provenance, and
(when `z_bin_edges` is set) a `z_bins:` section with per-true-`z`-bin `m_i`,
`c_i`, jackknife covariances, branch counts, and truth-match fractions.

> **Note on true-`z` bins:** Constant-shear `m_i` in true-redshift bins is a
> diagnostic of shear calibration as a function of true redshift. It does not
> include photo-`z` bin assignment scatter or cross-redshift blending coupling
> (`n_\gamma(z)`), and should not be quoted as photo-`z`-binned tomographic `m`.
