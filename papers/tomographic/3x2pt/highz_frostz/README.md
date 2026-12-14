# High-z Low-Outlier `frostz` Galaxy Sample for 3D Full-Shape Clustering

Reproducible pipeline to benchmark and construct a high-redshift ($z \in [0.4, 1.2]$), low-outlier, $\sigma_{\text{NMAD}} \sim 0.01$ galaxy sample alongside **LSx v0.92** on Nibi using `frostz` and multi-band photometry (UNIONS DR6 `ugrizz2`, SPHEREx + Legacy `griz` in LSx v0.92, Legacy/DESI WISE `W1/W2`, and Euclid DR1 `north_h225`).

## Scripts

1. `01_catalogue_survey_and_pareto.py`
   - Evaluates UNIONS DR6 `ugrizz2` `frostz` (`p3_deep_akl_mix50`) on 593,739 held-out spectroscopic validation galaxies (including 12,382 unbiased deep-field spectra) and unbiased wide-field number densities from `phot_learnt_mix50` (300k draw of 191M bound-9 objects).
   - Sweeps fit-quality cuts (`sigma_z_norm`, `chi2_min`, `odds`, `nband`, unimodality `|z_ml - z50|/(1+z50)`) with no harsh magnitude prior.
   - Benchmarks LSx v0.92 (SPHEREx 102-ch + Legacy `griz`, $r < 20.55$) at $z \in [0.4, 0.8)$ and compares UNIONS `frostz` head-to-head against PhotoPipe BPZ `Z_B`.
   - Outputs: `pareto_unions_and_lsx.json`, `pareto_frontier_unions_vs_lsx.png`.

2. `02_multiband_wise_euclid_test.py`
   - Matched-population held-out spec-$z$ test adding WISE `W1/W2` (from DESI DR1 `LRG_full.dat.fits`, 295,217 matched galaxies; 10,000 held-out val tested) to UNIONS `ugrizz2` in an exact pure-NumPy `frostz` engine (median parity $2.9\times 10^{-5}$ vs stored PyTorch `p3_deep_akl_mix50`).
   - Matched comparison of UNIONS `ugrizz2` `frostz` vs Euclid DR1 `north_h225` (`pz_phz_median`).
   - Outputs: `multiband_wise_euclid.json`, `multiband_wise_euclid_comparison.png`.

3. `03_clustering_readiness_and_uniformity.py`
   - Fits a 2-component Gaussian mixture (core + broad tail) to the radial comoving error $\Delta\chi = \chi(z_{\text{phot}}) - \chi(z_{\text{spec}})$ and computes the exact empirical radial damping transfer function $D^2(k_\parallel) = |\langle e^{i k_\parallel \Delta\chi}\rangle|^2$ and survival scales $k_{\parallel,50}, k_{\parallel,e}$.
   - Extracts the full-footprint 2.83M-galaxy clean UNIONS high-$z$ `frostz` catalogue (`highz_unions_frostz_clean_z04_12.parquet`) from all 16 parts of `p3_deep_akl_mix50` joined to `shape_catalog_tomo.fits`.
   - Audits footprint uniformity (2D density and $\langle \sigma_{z,\text{norm}} \rangle$ modulation) on the active 5-band UNIONS footprint (4,676 deg²) against UNIONS v2 NSIDE=1024 survey property maps (`maglim`, `seeing_T`, `ebv_dust`, `star_density`, `sky_bg`, `airmass`) downgraded to NSIDE=256.
   - Outputs: `clustering_readiness_and_uniformity.json`, `highz_unions_frostz_clean_z04_12.parquet`, `clustering_readiness_and_uniformity.png`.

## Nibi Products (group-readable `def-mjhudson`)

`/project/6001537/cmurray/highz_frostz_sample/`
- `products/highz_unions_frostz_clean_z04_12.parquet` (2,833,296 galaxies; `clean_chi2_9p5`, $0.4 \le z_{50} < 1.2$, $\sigma_{z,\text{norm}} \le 0.025$)
- `products/pareto_unions_and_lsx.json`
- `products/multiband_wise_euclid.json`
- `products/clustering_readiness_and_uniformity.json`
- `figures/*.png`

## Recommended Two-Tier High-z 3D Sample

- **Tier 1 ($z \in [0.4, 0.7)$, LSx v0.92 SPHEREx+griz):** `sigma_z_norm <= 0.010` at $z \in [0.4, 0.6)$ ($\sigma_{\text{NMAD}} = 0.0059\text{–}0.0068$, $\eta_{0.10} = 0.4\text{–}0.6\%$, $\bar{n} = 0.7\text{–}1.7\times 10^{-3}\,h^3\,\text{Mpc}^{-3}$, $k_{\parallel,e} = 0.040\text{–}0.046\,h\,\text{Mpc}^{-1}$) and `sigma_z_norm <= 0.015` at $z \in [0.6, 0.7)$ ($\sigma_{\text{NMAD}} = 0.0084$, $\eta_{0.10} = 2.0\%$, $\bar{n} = 1.9\times 10^{-4}$, $k_{\parallel,e} = 0.032\,h\,\text{Mpc}^{-1}$). Above $z \approx 0.75$, LSx ($r < 20.55$) hits its magnitude wall.
- **Tier 2 ($z \in [0.6, 1.0)$, UNIONS DR6 `ugrizz2` `frostz`):** `chi2_min < 9.5`, `odds >= 0.90`, `nband >= 5`, `|z_ml - z50|/(1+z50) < 0.02`, with `sigma_z_norm <= 0.025` (balanced: $\bar{n} = 8.6\times 10^{-4}$ at $0.6\text{–}0.8$, $\sigma_{\text{NMAD}} = 0.0177$, $\eta_{0.10} = 0.81\%$, $k_{\parallel,e} = 0.0155\,h\,\text{Mpc}^{-1}$) or `<= 0.020` (sharp: $\sigma_{\text{NMAD}} = 0.0137\text{–}0.0148$, $\eta_{0.10} = 0.38\text{–}0.77\%$, $k_{\parallel,e} = 0.0184\text{–}0.0199\,h\,\text{Mpc}^{-1}$). Requires 2D imaging-systematics weights on the active 5-band footprint (4,676 deg²), while radial photo-$z$ precision is spatially flat to $<2.2\%$ across all six survey maps (`<1.6%` across depth, seeing, dust, and star density; max `2.15%` vs airmass in `z08_10`).
- **Next-step upgrade for $z \in [0.8, 1.2)$:** Adding unWISE `W1/W2` to unmodified CIGALE NIR templates already boosts `szn<=0.020` yield $2.66\times$ and cuts fixed-shell $\eta_{0.10}$ by $43\%$ ($0.76\% \to 0.43\%$) on DESI LRGs at $z \in [0.8, 1.0)$, though unmodified NIR templates hit the $25\text{–}30\%$ scatter floor and introduce a redshift-dependent bias; jointly retraining `frostz` rest-frame modes out to $3.5\,\mu\text{m}$ with unWISE `W1/W2` is the clear next upgrade.
