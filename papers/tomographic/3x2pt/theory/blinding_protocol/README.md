# UNIONS 3×2pt Pre-Unblinding Validation, Null-Test & Blinding Protocol

Self-contained, tested Python implementation and quantitative verification of the **Muir et al. (2020) / DES-style 3×2pt data-vector blinding transformation** for the UNIONS 3×2pt paper (`CosmoStat/sp_validation/papers/tomographic/3x2pt/theory/blinding_protocol/`).

## Contents

- `muir_blinding.py` — Exact Muir et al. (2020) 3×2pt blinding module:
  - Cryptographic one-time draw (`0o400` secret file, SHA-256 stamp, zero hidden-parameter logging).
  - Supports both `s8_only` (recommended UNIONS default preserving subset consistency off-reference) and `s8_om_ellipsoid` (full 2D UNIONS/DES envelope).
  - Exact GLS lens-bias rescaling ($\tilde{b}_k = b_k \sqrt{r_k}$) supporting both strictly $w(\theta)$-invariant (`zero_gg_shift=True`) and exact-$\chi^2$ (`zero_gg_shift=False`) modes, plus optional $w$-anchored bias calibration (`anchor_bias_to_data=True`) to eliminate galaxy-bias-mismatch $\chi^2$ leaks.
  - Exact machine-precision invariance of all null tests (B-modes, $\gamma_\times$, PSF $\rho/\tau$, boost factors) and shared-blind data-split differences (`apply_shared_blind_to_split`).
  - Hard Blinding Wall enforcement (`require_blind_stamp`), including mandatory `COV_POLICY = "frozen-at-reference"`.
- `unions_3x2pt_model.py` — UNIONS v2.0.0 × LSx v0.92 harmonic 3×2pt theory (`pyccl` + CAMB HMCode2020 when available, automatic Eisenstein–Hu + Halofit fallback for lightweight CI) and Gaussian + SSC covariance.
- `test_muir_blinding.py` — Unit tests verifying clustering/null-test/split invariance, noiseless $\chi^2$ preservation, $w$-anchored bias-mismatch protection, cryptographic custody, and Hard Blinding Wall enforcement.
- `verify_blinding_protocol.py` — Full 6-audit quantitative verification suite (noiseless reference, noisy MC realizations, off-reference $\pm 2\sigma$ subset consistency, galaxy-bias mismatch, covariance-at-blinded-best-fit leak, and null/split invariance) writing `out/blinding_verification_summary.json`.

## Running

```bash
# Unit tests
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pytest -o addopts="" -v test_muir_blinding.py

# Full quantitative verification (CAMB + HMCode2020 when installed)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u verify_blinding_protocol.py
```
