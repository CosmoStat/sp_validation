# Sharp-seeing PSF star selection & Euclid Q1 EDF-N star-galaxy separation

Reproducible analysis scripts testing UNIONS v2.0.0 star-galaxy separation against Euclid Q1
0.16″ VIS truth in EDF-N (~20 deg², 4.23M VIS detections) and evaluating sharp-seeing
star-selection & PSFEx fixes on real MegaCam exposures (`2873893`, `2873896`, `2617273`,
`2617492`, `2621086`).

## Scripts

1. `fetch_euclid_edfn.py` — Downloads untruncated Euclid Q1 `q1.mer_catalogue` over EDF-N
   (`VIS < 25.0`, recursive 2D subdivision avoiding ESA TAP's 50k-row cap).
2. `analyze_edfn_euclid.py` / `run_edfn_euclid.sbatch` — Cross-matches UNIONS v2.0.0
   `stars`, `calibrated`, and `comprehensive` catalogs in EDF-N against Euclid Q1 VIS truth;
   measures PSF star purity/completeness/residuals and weak-lensing faint-star contamination
   (unweighted and `w_des`-weighted) by tomographic bin, magnitude, `SIZE_RATIO`, and seeing.
3. `prep_exposure_truth.py` — Exports compact per-exposure truth `.npz` files (Euclid Q1
   for EDF-N exposures, Gaia DR3 for `2873893` and `2873896`).
4. `analyze_sharp_seeing_exposures.py` / `run_sharp_seeing_array.sbatch` — Runs SExtractor
   (delivered vs `#1026` CR8-weight-restored) and PSFEx across all 40 CCDs of each exposure,
   comparing 6 star-selection arms (Run 1, no-CR8+Run1, `#1026+#1031` at `r < 22.5` &
   `r < 22.0`, Gaia-anchored, and asymmetric upper cut `-4 < locus_nsigma < +2.5`).
5. `make_figures.py` — Generates the 4 diagnostic figures saved group-readable on Nibi at
   `/project/6001537/cmurray/sharp_seeing_sg_sep/figures/`.
