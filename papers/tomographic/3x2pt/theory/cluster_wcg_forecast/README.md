# UNIONS 3x2pt + Galaxy Clusters ($N + \mathrm{WL} + w_{cg}$) Joint Forecast

Joint Fisher forecast and self-calibration study connecting Calum Murray's Euclid/UNIONS cluster work (KP4 $w_{cg}$, `capish`) to the UNIONS 3×2pt theory framework.

## Modules

- `config.py`: UNIONS v2.0.0 4-bin source $n(z)$ and correlated $\Delta z_s$ covariance (`nz_mean_errors.json`), Wave 1 `LSx + frostz DeepOpt` 6-bin and `LSx` 5-bin lens samples, `capish`-matched power-law richness–mass relation, and AMICO / redMaPPer cluster survey specs.
- `model_3x2pt_and_clusters.py`: Unified `pyccl` forward model for UNIONS 3×2pt ($C_\ell^{gg}, C_\ell^{g\gamma}, C_\ell^{\gamma\gamma}$), cluster counts $N(\lambda, z)$ (Tinker08 HMF + Tinker10 halo bias), cluster weak lensing $\Delta\Sigma(R; \lambda, z)$ ($R \in [1, 5]\,\mathrm{Mpc}$, analytic NFW 1-halo + linear 2-halo weighted by UNIONS v2.0.0 sources), and cluster–galaxy cross-clustering $C_\ell^{cg}$ / $w_{cg}(\theta)$ ($r_p > 5\,\mathrm{Mpc}$ KP4 cut), with exact multi-tracer Knox + SSC joint covariance.
- `fisher_and_validation.py`: Correlation-whitened Fisher engine, probe/prior ablations, and 5 Modeller validation gates (theory-as-data $\chi^2=0$, PSD/conditioning, FD half-step convergence, 200-mock noisy LRT, and nonlinear optical projection-bias injection).
- `run_cluster_3x2pt_forecast.py`: Reproducible CLI entry point writing `results/cluster_3x2pt_forecast_results.json`.
- `plot_figures.py`: Generates the 3 summary figures in `results/`.

## Running

```bash
PYTHONPATH=papers/tomographic/3x2pt/theory \
  /Users/midna/Documents/work/unions_forecasts/.venv/bin/python \
  -m cluster_wcg_forecast.run_cluster_3x2pt_forecast

PYTHONPATH=papers/tomographic/3x2pt/theory \
  /Users/midna/Documents/work/unions_forecasts/.venv/bin/python \
  -m cluster_wcg_forecast.plot_figures
```
