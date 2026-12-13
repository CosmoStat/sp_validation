# UNIONS 3x2pt Theory: Intrinsic Alignment Model Selection & Self-Calibration

Low-compute synthetic theory, Fisher, and nonlinear MAP suite for UNIONS v2.0.0 3x2pt Intrinsic Alignment (IA) model selection, misspecification bias, and self-calibration.

## Files
- `ia_3x2pt_engine.py`: Exact 1-loop TATT (Blazek et al. 2019 via `pyccl.nl_pt.EulerianPTCalculator` + `fast-pt`) and arbitrary per-bin red/blue mixture IA harmonic 3x2pt engine, analytic Gaussian + SSC covariance, Fisher linear-bias calculator, and damped Gauss-Newton nonlinear MAP optimizer.
- `run_ia_misspecification.py`: Injects 9 IA truths (5 TATT + 4 UNIONS red/blue mixture models informed by the LSx blue-disc alignments and UNIONS v2.0.0 size-crossing measurements) into UNIONS v2.0.0 × LSx 3x2pt, LSx+frostz 3x2pt, and cosmic shear, fitting each with `NLA`, `NLA-z`, `NLA-perbin`, and `TATT` (plus nonlinear MAP cross-checks). Outputs `results/ia_misspecification_matrix.json`.
- `run_ia_self_calibration.py`: Quantifies IA self-calibration across the probe/lens ladder (shear -> LSx -> LSx+overlap -> frostz -> LSx+frostz+overlap), colour- and size-split sources, colour-split lenses, and external LSx direct IA priors. Outputs `results/ia_self_calibration.json`.
- `run_blue_ia_mitigation.py`: Wave 2 follow-up benchmarking candidate mitigations for the UNIONS blue-source IA size zero-crossing stealth bias — two-population red/blue (`twopop_const`, `twopop_size`, `+TATT`), free per-bin linear (`nla_perbin`, `tatt_perbin`), low-order continuous Chebyshev (`cheb_1`, `cheb_2`, `+TATT`), and 8-bin source size-splitting at $R_e = 4.6\,\mathrm{kpc}$ (exact UNIONS fractions + external LSx priors) — across 7 synthetic truths (including continuous intra-bin $A_1(z)$ evolution and simultaneous red-TATT) with nonlinear MAP cross-checks. Outputs `results/blue_ia_zero_crossing_mitigation.json`.
- `plot_blue_ia_mitigation.py`: Generates the 3-panel Wave 2 summary figure (`results/blue_ia_zero_crossing_mitigation.png`).

## Running
Requires `pyccl`, `fast-pt`, `numpy`, `scipy` (and `matplotlib` for plotting):
```bash
python run_ia_misspecification.py
python run_ia_self_calibration.py
python run_blue_ia_mitigation.py
python plot_blue_ia_mitigation.py
```

## Blinding
Strictly synthetic / noiseless theory forecasts only. No real UNIONS shear data vectors or unblinded outputs are touched.
