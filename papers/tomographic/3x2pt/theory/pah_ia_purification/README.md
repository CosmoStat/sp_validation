# PAH purification and 5 kpc blue-disc IA for UNIONS v2 x LSx 3x2pt

Fisher / linearised-bias forecast asking whether SPHEREx 3.3 um PAH purification of the optical red
sequence (dusty edge-on spirals out, true ellipticals in) and the 5 kpc blue-disc IA sign reversal
change UNIONS v2.0.0 x LSx v0.92 3x2pt sigma(S8) and IA bias.  Synthetic data vectors only.

- `pahia_engine.py` — population-resolved NLA Limber engine; IA amplitudes on piecewise-linear z hats.
- `scenarios.py` — populations, five IA truths + closure, sample partitions, analysis models.
- `validate.py` → `results/validation.json` (hat basis vs CCL, reference sigma(S8), partition closure).
- `run_matrix.py` → `results/matrix.json` (truth x model, 3x2pt and shear alone; ~4.5 min).
- `run_scans.py` → `results/scans.json` (PAH coverage x anchor prior, dusty-fraction transfer, red-rich bound).
- `make_figs.py` → `figs/` (untracked).

Inputs: UNIONS v2.0.0 `nz_tomo.txt`, `survey_tomo.json`, `nz_mean_errors.json` (Pando
unions/3x2pt/unions-3x2pt-forecast/export-the-unions-v2) and LSx v0.92 lens n(z) / biases
(`inputs/lens_lsx_v092` on feat/3x2pt-fisher-bias).  Environment: numpy, scipy, pyccl 3.3.

Headline (3x2pt, fiducial truth): single NLA-z sigma(S8)=0.01134 biased +0.26 sigma; colour + 5 kpc
split 0.01170, bias 0.00; adding PAH labels for every red source 0.01163 (-0.6%); realistic SPHEREx
coverage changes nothing.  Gaussian covariance only (absolute errors ~8% optimistic vs SSC; ratios unaffected).
Write-up: Pando `unions/3x2pt/pah-ia-purification-for-3x2pt`.
