# Review guidelines

## Always important
- **Blinding integrity**: every cosmological statistic ($\xi_\pm$, $C_\ell$, COSEBIs, data vectors, chains) on a blinded `cosmo_val/cat_config.yaml` entry must pass through `sacc_io.save(..., blind=...)` inside the measuring function and never return or persist raw values. Reject any change that sets `blind: none` on blinded data or reads, prints, or commits `*.blind.json`.
- **Silent science and calibration bugs**: metacalibration response/selection biases, shear sign or weight errors, $n(z)$ normalization/shift bugs, covariance/B-mode miscalculations, or adopting `_leak_corr` without confirming it lowers the targeted $\tau$ statistics.
- **ASTRA `@sc` contract drift**: changes to governed defaults or pinned `Values:` literals must update `astra.yaml` / `papers/tomographic/*/astra.yaml` and pass `astra-tools validate --verify-evidence` plus `test_catalogue_match.py`, `test_nz_record.py`, and `test_sample_record.py`.
- **Full-area v2 RAM blowups (~170M galaxies)**: flag changes that load full catalogues unnecessarily or under-size memory for jackknife $\xi_\pm$ (>128 GB), analytic $\tau$ covariance `CovTauTh` (>187 GB), or integration-grid pair counts (~121 GB).
- **Repo hygiene**: one-off comparison scripts, reference outputs, and validation figures belong in PR descriptions (gists), not committed to the repository.

## How to report findings
- Cite exact `file:line` evidence and state the scientific, blinding, memory, or contract failure mode.
- When the same bug or pattern repeats across files, report the pattern once with all locations.
- Skip `uv.lock`, generated docs/artifacts, and ruff/formatting nits already enforced by CI.
- Cap minor/style nits at 5 per review; prioritize blinding integrity, physical correctness, and memory safety.
