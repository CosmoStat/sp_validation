# `fisher_bias` — UNIONS 3×2pt Systematic-to-$S_8$ Desk Calculator

Fast linear-response desk calculator built on the differentiable CLOE-JAX 3×2pt likelihood (`sp_validation.cloe`) and `papers/tomographic/3x2pt/forecast.py`.
Maps any data-vector perturbation $\Delta d$ or nuisance shift ($\Delta m_i$, $\Delta z_i$, $n(z)$ shape swap, NLA/TATT IA, 1-loop nonlinear bias, lens/source magnification, real-space PSF leakage) to $(\Delta S_8, \Delta \Omega_m, \Delta \sigma_8)$ in raw and $\sigma$ units in both harmonic ($C_\ell$) and real ($\xi_\pm, \gamma_t, w$) space.

## Quick start (single-process CPU)

```python
from sp_validation import sacc_io
from fisher_bias import FisherBiasCalculator, load_survey

sacc = sacc_io.load("catalogue.sacc", blind="none")
sv = load_survey("config/unions_v2_lsx.yaml", sacc_for_nz=sacc, offline=True)
calc = FisherBiasCalculator(sv, sacc, cut="first", space="harmonic")

# Score a per-bin multiplicative shear-bias shift (warm: < 0.2 s)
res = calc.bias_from_nuisance({"m_0": -0.02, "m_1": -0.02, "m_2": -0.02, "m_3": -0.02})
print(
    f"dS8 = {res.delta_s8:+.4f} ({res.delta_s8_sigma:+.2f} sigma), regime = {res.assessment.regime}"
)

# Score moving Gaussian prior centers (fixed data) & correlated prior widening
r_prior = calc.bias_from_prior_shift(
    {"m_0": -0.034, "m_1": -0.024, "m_2": -0.032, "m_3": -0.025}
)
```

CLI usage from `papers/tomographic/3x2pt/`:

```bash
OMP_NUM_THREADS=1 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" \
  python -m fisher_bias.cli shift \
    --recipe config/unions_v2_lsx.yaml \
    --sacc /mnt/cail/unions-kit/04-3x2pt-real-sys/fir-3x2pt-chains-mocks/catalogue.sacc \
    --m -0.0469,-0.0375,-0.0492,-0.0502
```

## Regime validity

Linear response ($\Delta \theta = F^{-1} J^\top C^{-1} \Delta d$) is accurate to $\sim 0.05\text{--}0.25\sigma$ for small-to-moderate data-vector or calibration shifts in the baseline 31-parameter model.
`FisherBiasResult.assessment` automatically flags three failure regimes where full Nautilus chains are required:

1. **Prior-volume projection (`prior_volume_blind=True`):** wide flat or one-sided extension nuisances (`b2_i, bs2_i ∈ [-3, 3]`, `b_TA ∈ [0, 2]`) induce $-0.2\sigma$ to $-1.1\sigma$ shifts at $\Delta d = 0$ that Gaussian Fisher cannot detect.
2. **Degenerate expansion points (`degenerate_params`):** expanding TATT at $A_2 = 0$ (where $\partial C_\ell / \partial \eta_2 = 0$) or 1-loop bias at $b_2 = 0$ misses quadratic terms; expand at the injected model parameters.
3. **Nonlinear misfit or prior walls (`invalid_nonlinear_or_wall`):** severe goodness-of-fit failures ($\chi^2_{\rm res} > 100$, e.g., aggressive linear-bias fits to 1-loop skies or uncorrected depth/ZP steps hitting $b_i = 3.0$) and non-local real-space $\gamma_t$ leakage break first-order response.

## Modules

- `calculator.py` — `FisherBiasCalculator`, offline `load_survey`, `build_real_space_sacc`, prior-shift & correlated-prior impact, automatic regime diagnostics.
- `perturbations.py` — PSF leakage ($\rho_{0..5}$), reduced-shear + source-magnification bispectrum $\Delta C_\ell$, LSx/UNIONS reference constants.
- `validate.py` — 44-case calibration against 38 Narval noiseless systematics chains and 6 Rorqual redshift-pipeline systematic injections.
- `cli.py` — `shift` and `response` command-line entry points.
- `test_fisher_bias.py` — offline synthetic-survey unit and integration test suite.
