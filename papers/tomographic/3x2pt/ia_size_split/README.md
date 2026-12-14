# Real-Data UNIONS v2.0.0 × LSx v0.92 Blue-Source IA Size-Split Test

Strictly blinded real-data test of the Wave 1 & Wave 2 prediction that splitting UNIONS
v2.0.0 blue lensing sources by physical effective radius around $R_e \approx 4.6\,\mathrm{kpc}/h$
around LSx v0.92 lenses detects the blue-source intrinsic-alignment (IA) size-dependent
sign reversal ($\Delta A_1 \equiv A_1^{\rm small} - A_1^{\rm large} \approx +1.5$) while
cancelling cosmology and lens galaxy bias.

## Strict Blinding Policy

- Individual unblinded $\gamma_t(\theta)$ data vectors for `large`, `small`, or combined
  samples are **never** written to disk, printed, or logged.
- Only cosmology-cancelling differences ($\Delta\gamma_t = \gamma_t^{\rm lg} - \alpha\,\gamma_t^{\rm sm}$),
  ratios ($\gamma_t^{\rm lg}/\gamma_t^{\rm sm}$), cross-component null tests ($\gamma_\times$),
  boost factors $B(\theta)$, and zero-shear sample diagnostics are recorded.

## Scripts

- `prep_lsx_lenses.py`: Restricts LSx v0.92 lenses (L1–L5) and randoms to the UNIONS
  NSIDE=1024 footprint (reads zero shear columns).
- `measure_size_split_ggl.py`: Row-aligned join of `shape_catalog_tomo.fits` (84.59M valid
  tomographic sources) and `table.npz` (`NGMIX_T_NOSHEAR`, `Z_B`, `T_B`, per-galaxy metacal
  `R`); applies per-subsample metacal $\langle R_\gamma \rangle$ recalibration and exact
  $\Delta Z_B = 0.02$ histogram matching; measures 7 paired suites (`blue_re46`, `blue_med50`,
  `blue_re46_zmatch`, `all_re46`, `red_med50`, `blue_overlap_zmatch`, `blue_bg_zmatch`) with
  100 shared K-means jackknife patches in TreeCorr.
- `analyze_size_split.py`: Builds Halofit NLA templates for unit $\Delta A_1 = +1$, performs
  full Hartlap-corrected jackknife covariance fits (including empirical background-residual
  subtraction $\Delta\gamma_t^{\rm clean} = \Delta\gamma_t^{\rm ov} - \kappa_k \Delta\gamma_t^{\rm bg}$),
  evaluates $\gamma_\times$ and IA-free background null tests, and generates figures.
- `run_size_split.sbatch`: Slurm batch script for Nibi (`~/bin/sbatch-fair`).

## Outputs on Nibi

- Results & diagnostics (group-readable): `/project/6001537/cmurray/unions_size_split_ia/results/`
- Figures (group-readable): `/project/6001537/cmurray/unions_size_split_ia/figures/`
