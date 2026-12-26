# How image depth moves the true n(z) of the source bins

COSMOS galaxies are given the survey's noise, a BPZ-style photo-z, tomographic bins and frozen gold color cells.
Then the depth or the zero point of each band is changed, with the same galaxies and the same noise draws.
Each scenario gives the change in source density, the change of each bin's true mean redshift, and the shift a
clustering-redshift fit would report. The last two differ, because the fit sees one redshift window per bin.

- `template_photoz.py`: the photo-z.
- `depth_mock.py`: the scenarios. About 5 minutes on two cores for three noise draws.
- `z_filter_mock.py`: the same with Pan-STARRS z in place of HSC z.
- `z_offset_drift.py`: calibration error (color-cell estimate minus true mean) for several ways of converting Pan-STARRS z
  to HSC z, and the drift an overlap area would show. Needs the Pan-STARRS curve under `z2`. About 5 minutes for eight draws.
- `window_shift.py`: the clustering-style fit. Tested in `src/sp_validation/tests/test_window_shift.py`.

Run from `papers/tomographic/3x2pt/`:

    python -m nz_sim.cosmos_depth.depth_mock truth.parquet weights.json SED/ filters.json out.csv --flux-offset 0.3

**Inputs, none in this repository**

- `truth.parquet`: COSMOS2020 Farmer (public, IRSA) with `ztrue` the spectroscopic redshift where one exists, else the
  LePhare one; fluxes corrected for Galactic dust.
- `weights.json`: the survey's shear weight summed in bins of r, edges in `grid`, sums in `all`.
- `SED/`: `src/desc_bpz/data_files/SED` of the public `desc-bpz` package.
- `filters.json`: paths to two-column filter curves.
