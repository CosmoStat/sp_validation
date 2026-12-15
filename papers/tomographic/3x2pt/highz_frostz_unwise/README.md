# High-z UNIONS DR6 + unWISE W1/W2 `frostz` Retraining & 3D Clustering Sample

Jointly retrained 8-band `frostz` (`u, g, r, i, z, z2` + Legacy Surveys DR9 forced unWISE `W1, W2`) with rest-frame template corrections extended to $\lambda_{\text{rest}} = 5.5\,\mu\text{m}$ (83 log-wavelength hat-basis knots at $\Delta\ln\lambda = 0.05$). Follows up `papers/tomographic/3x2pt/highz_frostz/` (`ugrizz2`-only baseline).

## Pipeline

1. **`01_fetch_dr9_unwise_sweeps.py`**: Streams and slims all 254 Legacy Surveys DR9 North (202) + South (52) sweeps overlapping UNIONS DR6 (`DEC >= 28.8 deg`, non-`DUP` sources with W1/W2 inverse variance; 379M forced-photometry sources, 17 GB zstd parquet).
2. **`02_match_spec_and_widefield.py`** (`match.sbatch`): 1-to-1 unit-sphere match within 1.5″ (using exact DR9N/DR9S hemisphere split at `DEC = 32.375 deg`, `WISEMASK == 0`, nanomaggy → $\mu\text{Jy}$ conversion $\times 3.631 / T_{\text{MW}}$) for:
   - UNIONS DR6 spec-$z$ (`spec.npz`: 94.84% of 596,430 held-out validation spectra matched, median sep 0.058″; `ok_w1 = 92.2%`, `ok_w2 = 93.8%`).
   - Wide-field UNIONS DR6 high-$z$ candidates (`phot_full`, `nband_opt >= 5`, `mref < 23.5`, `z50 >= 0.45 | z_ml >= 0.45`: 43,512,508 galaxies, 96.52% matched, `ok_w1 = 94.54%`, `ok_w2 = 95.78%`).
3. **`03_model_unwise.py`** (`gpu.sbatch`): Retrains 8-band `frostz` on Nibi H100 GPU (`s3_unwise` likelihood warm-started from `s3_akl` optical prefix + `p3_deep_unwise` unbiased deep-field prior + `p2_sup_unwise` supervised prior, combined as `mix50`), then runs held-out `val` inference (8-band and optical-only ablation) and 8-task GPU array wide-field inference (43.5M galaxies in 10.8 min).
4. **`04_benchmark_specz.py`**: Held-out validation benchmark (`split == 'val'`, zero train/val leakage) across all spectra, unbiased deep fields, DESI DR1 LRG/ELG, eBOSS/SDSS, and SPHEREx LSx v0.92 overlap.
5. **`05_widefield_extract_and_3d_audit.py`**: Extracts the cleaned full-footprint high-$z$ catalogue (`5,641,644` galaxies over `4,685.2 deg^2` active 5-band footprint; `z50 in [0.4, 1.4)`, `chi2_min < 12.5`, `odds >= 0.90`, `nband_opt >= 5`, `|z_ml - z50|/(1+z50) < 0.02`, `szn <= 0.030`), computes empirical 2-component GMM radial damping $D^2(k_\parallel)$ ($k_{\parallel,50}$, $k_{\parallel,e}$), and audits spatial uniformity against all 6 UNIONS v2 NSIDE=256 survey property maps plus unWISE `PSFDEPTH_W1`.

## Headline Results (4,685 deg² Active 5-Band UNIONS Footprint)

| $z$ bin | Cut | Wide-field $N$ | $\Sigma$ [deg⁻²] | $\bar{n}$ [$h^3\text{Mpc}^{-3}$] | $\sigma_{\text{NMAD}}$ (deep) | Bias | $\eta_{0.10}$ | $k_{\parallel,50} / k_{\parallel,e}$ [$h/\text{Mpc}$] | vs `ugrizz2`-only |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 0.6–0.8 | `szn<=0.020` | 310,833 | 66.3 | $1.79\times 10^{-4}$ | 0.0143 (0.0152) | +0.0010 | 0.39% | 0.0155 / 0.0191 | 1.14× val yield |
| 0.6–0.8 | `szn<=0.025` | 1,320,240 | 281.8 | $7.61\times 10^{-4}$ | 0.0167 (0.0165) | -0.0004 | 0.54% | 0.0135 / 0.0165 | $\eta_{0.10}$ -35% |
| 0.8–1.0 | `szn<=0.015` | 8,549 | 1.8 | $3.76\times 10^{-6}$ | 0.0094 (—) | +0.0019 | 2.20% | 0.0231 / 0.0305 | sub-0.01, sparse |
| 0.8–1.0 | `szn<=0.020` | 69,368 | 14.8 | $3.05\times 10^{-5}$ | 0.0133 (0.0112) | +0.0008 | 0.86% | 0.0165 / 0.0207 | 1.38× val yield |
| 0.8–1.0 | `szn<=0.025` | 305,445 | 65.2 | $1.34\times 10^{-4}$ | 0.0167 (0.0159) | +0.0001 | 0.78% | 0.0134 / 0.0164 | **1.85× WF yield, $\eta_{0.10}$ -35%** |
| 0.8–1.0 | `szn<=0.030` | 812,237 | 173.4 | $3.57\times 10^{-4}$ | 0.0192 (0.0197) | -0.0008 | 0.78% | 0.0117 / 0.0143 | **1.72× WF yield** |
| 1.0–1.2 | `szn<=0.025` | 35,595 | 7.6 | $1.31\times 10^{-5}$ | 0.0212 (—) | -0.0037 | 3.21% | 0.0107 / 0.0135 | **3.66× WF yield, $k_{\parallel,50}$ +30%** |
| 1.0–1.2 | `szn<=0.030` | 116,825 | 24.9 | $4.31\times 10^{-5}$ | 0.0231 (0.0251) | -0.0050 | 2.76% | 0.0097 / 0.0122 | usable tail to $z=1.2$ |

- **Why retraining fixed the frozen-NIR failure:** Learned rest-frame SED corrections $e^{a_0(\lambda)}$ across $1.5\text{–}4.0\,\mu\text{m}$ shift CIGALE templates upward by median +17% (peaking at +59% near $2.6\,\mu\text{m}$, dipping to -21% at the $3.34\,\mu\text{m}$ PAH feature), dropping the W1/W2 error floors from 25–30% (frozen CIGALE) to **9.3% (W1) / 12.1% (W2)** and zeroing high-$z$ bias (`+0.0001` at $z = 0.8\text{–}1.0$).
- **Spatial uniformity:** Mean $\sigma_{z,\text{norm}}$ is flat to **<0.92%** across all 7 maps (including `PSFDEPTH_W1`: `0.76%`) at $z = 0.8\text{–}1.0$ (`szn <= 0.025`) and **<2.46%** (`PSFDEPTH_W1`: `2.22%`) at $z = 1.0\text{–}1.2$; 2D galaxy density varies by 25–77% peak-to-peak across `ebv_dust`, `airmass`, `seeing_T`, and `psfdepth_w1` (up to 80% for `szn <= 0.020`), so standard 2D imaging weights (including `PSFDEPTH_W1`) are required.
- **SPHEREx LSx v0.92 overlap:** 68.4% at $z = 0.4\text{–}0.6$, 7.8% at $z = 0.6\text{–}0.8$, and <0.19% at $z \ge 0.8$ (0.18% at 0.8–1.0, 0.10% at 1.0–1.2, 0.19% at 1.2–1.4).

## Group-Readable Nibi Products

Located at `/project/6001537/cmurray/highz_frostz_unwise/` (`def-mjhudson` group-readable):
- `products/highz_unions_frostz_unwise_clean_z04_14.parquet` (5,641,644 rows)
- `products/specz_benchmark_unwise.json`
- `products/widefield_3d_and_uniformity_unwise.json`
- `bank/{s3_unwise,p3_deep_unwise,p2_sup_unwise}/params.npz`
- `figures/{specz_benchmark_unwise,clustering_3d_and_uniformity_unwise}.png`
