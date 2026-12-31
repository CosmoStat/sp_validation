# What is MzLS z worth once the noise of Legacy r is counted?

Legacy fluxes are brought to the UNIONS aperture by multiplying by r(UNIONS) / r(Legacy), galaxy by galaxy. This copies the
noise of Legacy r into every Legacy band. The test uses ELAIS-N1, where deep HSC photometry predicts MzLS z. No shear is read.

Environment: numpy, scipy, pandas, pyarrow. Run from a working folder, two threads:

    export MZLS_SCALING_CONFIG=config.json
    python match.py                    # 2 s
    python predict.py                  # 2 s
    python noise.py                    # scatter, error scale and floor of the real MzLS z
    python scaling_test.py phot 0 0    # about 100 s per run; phot|spec, seeds 0 and 1, 0|1 = without|with a z band
    python score.py                    # needs all eight runs

`config.json` (local, not committed) holds: `legacy` (DR9 tractor csv files), `deep` (HSC + CLAUDS table), `desi`,
`eazy_templates`, `filters` (u g r i z Lg Lr Lz), `learnt_correction` (npz: `um`, `ln_factor`) and `learnt_noise`
([error scale, floor] of the model under test).

Approximations: total HSC magnitudes with UNIONS noise stand in for GAaP; library of 500 fixed templates; cases named `inj`
use fluxes that follow the templates exactly, so they are upper limits.
