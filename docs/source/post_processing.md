# Post-processing

## Science-ready catalogue production

`sp_validation.sample` builds the science-ready calibrated shear sample directly
from a ShapePipe v2 HATS collection (`workflow/rules/assemble.smk`) in two
Snakemake rules (`calibrated_sample` and `bin_responses` in
`workflow/rules/calibrate.smk`), driven by a recipe such as
`config/calibration/sample/v2.yaml` and a selection config such as
`config/calibration/mask_v2.0.yaml`:

1. **Calibrate the sample** (`scripts/calibration/calibrate_sample.py`,
   `sp_validation.sample.pipeline`): cuts tile overlaps against the snapshot's
   full tile set, applies the galaxy selection and metacalibration cuts, fits
   the DES weight table, measures whole-sample `R` and `c` with delete-one-tile
   jackknife covariance, and writes a self-contained HATS catalogue
   (`catalogs/calibrated/`) carrying the full calibration record in
   `hats.properties` plus `masks/footprint-nside4096-ring.fits`.
2. **Calibrate tomographic n(z)** (`scripts/calibration/calibrate_nz.py`,
   `sp_validation.nz.pipeline`): trains the SOM on DR6 photometry and writes
   `nz/nz_tomo.txt`, `nz/nz_nontomo.txt`, `nz/tom_bin.parquet`, and realisations.
   A recipe without calibrators bins on photometric redshift alone and writes
   `tom_bin.parquet` and `sources.npz`, the table an n(z) calibration reads.
3. **Measure per-bin responses** (`scripts/calibration/bin_responses.py`,
   `sp_validation.sample.bins`): measures each tomographic bin's `R`, `c`, and
   jackknife covariance with the sample's weight table held fixed, attaches
   `TOM_BIN_ID` to `catalogs/calibrated/` without modifying whole-sample
   `e1`/`e2`, and writes the per-bin records into the catalogue's header.

Image simulations run through the same response estimator
(`sp_validation.response` via `sp_validation.image_sims.score`,
`workflow/rules/image_sims.smk`).
See `scripts/calibration/README.md` and [Response calibration](response_calibration.md)
for commands and definitions.

To export any released HATS catalogue (whole survey, a sky box/cone, or a
subset of columns) as FITS, run `hats-to-fits`
(see [Using the weak-lensing catalogues](using_the_catalogues.md#exporting-hats-catalogues-to-fits)).
