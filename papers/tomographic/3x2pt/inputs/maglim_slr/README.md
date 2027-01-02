# UNIONS MagLim lenses M1-M4 on the stellar-locus photometry

For `config/unions_like_des_y6.yaml`. The sample is described in pando
`methods/frostz/a-dense-maglim-lens-sample-for-unions/stellar-locus-recalibration`.

- `nz_lenses_m1_m4.txt`: n(z) of M1-M4 (0.20, 0.40, 0.55, 0.70, 0.85), from `nz_calibrated.npz`
  (frostz stacks moved and stretched to the clustering redshifts against DESI DR1),
  on the common grid z = 0.005 ... 3.995 and normalized.
- `nz_modes_sources.npz`: `../nz_v2.0.1_elais_n1/nz_modes.npz` with its lens rows taken out,
  since those move LSx. The correlation of lens and source redshift errors is lost.

Counts, slopes and prior widths: `dense_lens_worth_slr.json` of the same thread. The biases
are assumed (DES's MagLim). The 4582 deg2 footprint is 89.1% usable, so the recipe has
all the galaxies on 4083 deg2.
