# Running shear validation

Shear calibration and validation are driven by Snakemake rules under `workflow/`:

- **Calibrated sample:** `workflow/calibrate/Snakefile` with a recipe such as
  `config/calibration/sample/v2.yaml` (see [Post-processing](post_processing.md)
  and `scripts/calibration/README.md`).
- **Image simulations:** `workflow/image_sims/Snakefile` runs optional
  self-staging (`im_stage`), forward modeling (`narcissus` synthetic scenes,
  real-sky Balrog `bg: real`, or matched twins `bg: twin` via
  `sp_validation.image_sims.generate`), ShapePipe (`sp run`), and global +
  split (`photoz` [default], `magnitude`, `redshift`, `snr`, `depth`) shear-bias
  scoring (see `workflow/image_sims/README.md` and
  `workflow/image_sims/examples/`).
- **Two-point validation and null tests:** `workflow/Snakefile` with catalogue
  entries in `cosmo_val/cat_config.yaml` and machine data roots in
  `config/data_roots.yaml` (see `workflow/README.md`).