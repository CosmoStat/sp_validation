# UNIONS × Euclid DR1 × SPHEREx LSx Synergy & Cross-Calibration Forecast

Self-contained harmonic-space multi-survey 3×2pt Fisher and nonlinear synthetic-likelihood (MAP) forecast for the Northern-sky (and full Euclid DR1) combination of:

- **UNIONS v2.0.0** (4,582 deg² shear at $\delta \ge +30^\circ$, 4 tomographic bins, $n_{\rm eff} = 4.08\,\text{arcmin}^{-2}$)
- **Euclid DR1** (1,507 deg² VMPZ R2 effective coverage: 356 deg² North inside UNIONS $\cap$ LSx + 1,151 deg² South; 6 VIS+NISP source bins $n_{\rm eff} = 24\,\text{arcmin}^{-2}$, 6 photometric lens bins $n_{\rm eff} = 6\,\text{arcmin}^{-2}$)
- **SPHEREx LSx v0.92** ($\sigma_{\rm NMAD} \sim 0.007\text{–}0.008$ spectrophotometric lenses, 5 bins $0.05 < z < 0.55$, 4,099 deg² in UNIONS + ~1,050 deg² in Euclid DR1 South)

## Files

- `survey_specs.py`: Tomographic $n(z)$ loaders, Euclid DR1 source/lens specs, exact disjoint sky-patch partition (zero cosmic-variance double-counting), and positive-definite matched-galaxy shape-noise cross-covariance $N^{\rm UE}_{ij}$.
- `synergy_engine.py`: `pyccl` + `CAMB` (`HMCode2020` + PPF $w_0 w_a$CDM) multi-field harmonic engine, Gaussian + analytic SSC covariance, exact compressed Planck 2018 primary CMB Fisher prior (Chen+2019), nonlinear MAP optimizer, and object-level matched-catalog shear calibration benchmark.
- `run_synergy_forecast.py`: End-to-end runner producing `../results/euclid_spherex_synergy_summary.json`.
- `test_synergy_forecast.py`: Unit and physics-invariant verification suite.

## Running

```bash
PYTHONPATH=papers/tomographic/3x2pt/theory python -m euclid_spherex_synergy.run_synergy_forecast
pytest papers/tomographic/3x2pt/theory/euclid_spherex_synergy/test_synergy_forecast.py -o addopts=""
```
