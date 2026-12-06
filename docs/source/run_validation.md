# Running shear validation

Shear calibration and validation are driven by Snakemake rules under `workflow/`:

- **Calibrated sample:** `workflow/calibrate/Snakefile` with a recipe such as
  `config/calibration/sample/v2.yaml` (see [Post-processing](post_processing.md)
  and `scripts/calibration/README.md`).
- **Image simulations:** `workflow/image_sims/Snakefile` reads `final_cat_{sim}.hdf5`
  directly through `sp_validation.sample.pipeline.accumulate_catalogue`.
- **Two-point validation and null tests:** `workflow/Snakefile` with catalogue
  entries in `cosmo_val/cat_config.yaml` and machine data roots in
  `config/data_roots.yaml` (see `workflow/README.md`).