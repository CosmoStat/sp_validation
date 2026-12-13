# UNIONS 3x2pt Theory: Intrinsic Alignment Model Selection & Self-Calibration

Low-compute synthetic theory, Fisher, and nonlinear MAP suite for UNIONS v2.0.0 3x2pt Intrinsic Alignment (IA) model selection, misspecification bias, and self-calibration.

## Files
- `ia_3x2pt_engine.py`: Exact 1-loop TATT (Blazek et al. 2019 via `pyccl.nl_pt.EulerianPTCalculator` + `fast-pt`) and arbitrary per-bin red/blue mixture IA harmonic 3x2pt engine, analytic Gaussian + SSC covariance, Fisher linear-bias calculator, and damped Gauss-Newton nonlinear MAP optimizer.
- `run_ia_misspecification.py`: Injects 9 IA truths (5 TATT + 4 UNIONS red/blue mixture models informed by the LSx blue-disc alignments and UNIONS v2.0.0 size-crossing measurements) into UNIONS v2.0.0 × LSx 3x2pt, LSx+frostz 3x2pt, and cosmic shear, fitting each with `NLA`, `NLA-z`, `NLA-perbin`, and `TATT` (plus nonlinear MAP cross-checks). Outputs `results/ia_misspecification_matrix.json`.
- `run_ia_self_calibration.py`: Quantifies IA self-calibration across the probe/lens ladder (shear -> LSx -> LSx+overlap -> frostz -> LSx+frostz+overlap), colour- and size-split sources, colour-split lenses, and external LSx direct IA priors. Outputs `results/ia_self_calibration.json`.

## Running
Requires `pyccl`, `fast-pt`, `numpy`, `scipy`:
```bash
python run_ia_misspecification.py
python run_ia_self_calibration.py
```

## Blinding
Strictly synthetic / noiseless theory forecasts only. No real UNIONS shear data vectors or unblinded outputs are touched.
