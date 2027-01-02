# ShapePipe-v2 column-grammar migration (shapepipe → sp_validation)

sp_validation reads the ShapePipe-v2 column grammar everywhere: live package,
configs, calibration scripts, paper figures and notebooks. Catalogues written in
the v1 grammar (every release up to v1.6.x) are presented in the v2 grammar at the
read boundary by `sp_validation.grammar`: every catalogue read goes through
`sp_validation.io` (`read_catalogue`, `Catalogue`), which applies it. `adapt(table)`
presents a v1 table under the v2 names and units below, as a lazy
column view over a numpy array, FITS_rec or h5py dataset, and returns v2 or
grammar-neutral tables unchanged. `detect_generation` tells the grammars apart
from column names, and `v2_names` maps a header's names without reading data.
The adapter maps by *name*, so a v1 `*_PSFo` column is presented as
`*_PSF_ORIG` holding the v1 (reconvolved-alias) values; downstream code never
branches on the generation. The one exception is a documented v1 defect, which
the adapter corrects rather than renames: `NGMIX_T_PSF_RECONV_NOSHEAR` is read
from `NGMIX_Tpsf_1P` (see the reconvolved-PSF table). The tables below
(Old = v1, New = v2) are the rule table in `grammar.V1_RULES`.

Mask columns follow a separate rule family, applied whatever the generation.
The UNIONS healsparse mask product is one bitmask, and bit `b` is the boolean
column `MASK_{b}_{label}`: the bit value for its identity, the label for its
meaning (`grammar.mask_column`, labels from `grammar.MASK_LABELS`). ShapePipe v2
writes these names, and every mask configuration cuts on them, so one
configuration serves both generations. The adapter presents two other spellings
of the same bit under the canonical name: `{b}_{label}`, the `data_ext` dataset
of released v1 comprehensive HDF5 catalogues, and `MASK_n{b}`, written by early
ShapePipe v2 runs. No spelling marks a generation.

| bit | column | v1 `data_ext` name | meaning |
|---|---|---|---|
| 1 (bit 0) | `MASK_1_Faint_star_halos` | `1_Faint_star_halos` | faint star halos |
| 2 (bit 1) | `MASK_2_Bright_star_halos` | `2_Bright_star_halos` | bright star halos |
| 4 (bit 2) | `MASK_4_Stars` | `4_Stars` | star bodies |
| 8 | `MASK_8_Manual` | `8_Manual` | manual mask (large galaxies) |
| 16–256 | `MASK_16_u` … `MASK_256_z` | `16_u`, `32_g`, `64_r`, `128_i`, `256_z` | per-band coverage; `256_z` is the HSC z-band |
| 512 | `MASK_512_Tile_RA_DEC_cut` | `512_Tile_RA_DEC_cut` | outside the tile's unique region |
| 1024 | `MASK_1024_Maximask` | `1024_Maximask` | MaxiMask |
| 2048 | `MASK_2048_z2` | `2048_z2` | Pan-STARRS z-band (`z2`); true means no coverage |

`adapt(data, data_ext)` joins the two datasets of a comprehensive HDF5 into one
table, so a v1 comprehensive catalogue and a v2 catalogue take the same mask
configuration and the same `galaxy.mask_cut`. `IMAFLAGS_ISO` passes through
unmapped: its v1 bits (2 halo, 4 border, 16 Messier, 32 NGC, 128 spike) are not
the mask bits of the same value.

shapepipe#761 turns the shape-measurement output into **one column grammar for
the whole catalogue**: every estimator names its outputs
`ESTIMATOR_COMPONENT[_ERR][_OBJECT]_SHEAR` (uppercase), stores a single size
`T = 2σ²` sourced from `cs_util.size`, and splits ellipticity into named scalar
components. The galaxy is the implicit default object and carries **no token**
(`NGMIX_G1_NOSHEAR`, never `..._GAL_...`). This document is the authoritative
old→new map for the sp_validation consumer side.

## Units and shear convention

Both shape estimators store native **`g`** (reduced shear). HSM stores galsim's
`observed_shape.g1/.g2` under `HSM_G1/G2_*`, so there is **no e→g conversion**
at the read boundary — the ρ/τ leakage code (`shear_psf_leakage`) reads `g`
straight into TreeCorr. `cs_util.shape` provides explicit e↔g conversion when
needed elsewhere; `sp_validation` does not convert.

## Column map

`{shear} ∈ {NOSHEAR, 1P, 1M, 2P, 2M}` (uppercase). Moments branch prefixes `NGMIXm_`.

### ngmix — galaxy (implicit object, no token)

| Old | New | Note |
|---|---|---|
| `NGMIX_ELL_{shear}` (2-vec) | `NGMIX_G1_{shear}`, `NGMIX_G2_{shear}` | split into named scalars |
| `NGMIX_ELL_ERR_{shear}` (2-vec) | `NGMIX_G1_ERR_{shear}`, `NGMIX_G2_ERR_{shear}` | split; value-safe |
| `NGMIX_T_{shear}` / `_T_ERR_` | unchanged | no `_GAL` token added |
| `NGMIX_FLUX_{shear}` / `_ERR` | unchanged | |
| `NGMIX_FLAGS_{shear}`, `NGMIX_SNR_{shear}` | unchanged | |
| `NGMIX_MCAL_FLAGS`, `NGMIX_N_EPOCH` | unchanged | OBJECT/SHEAR-less metadata |
| `NGMIX_MOM_FAIL` | `NGMIX_MCAL_TYPES_FAIL` | **renamed + semantics change** (see below) |

`NGMIX_MOM_FAIL` → `NGMIX_MCAL_TYPES_FAIL` maps the v1 moments-initial-guess
failure count onto the v2 failed-metacal-types count. `sp_validation` cuts on it
as `== 0` (keep objects with no failure) in `galaxy.classification_galaxy_ngmix`
and in `config/calibration/mask_v1.X.*.yaml`.

### ngmix — reconvolved PSF (metacal kernel; value-safe rename)

| Old | New | Note |
|---|---|---|
| `NGMIX_Tpsf_{shear}` | `NGMIX_T_PSF_RECONV_{shear}` | same value (the `T/Tpsf` size-ratio cut), for `{shear}` ≠ `NOSHEAR` |
| `NGMIX_Tpsf_1P`, else `NGMIX_Tpsf_NOSHEAR` | `NGMIX_T_PSF_RECONV_NOSHEAR` | **v1 defect corrected** (below) |

ShapePipe v1 wrote a wrong `NGMIX_Tpsf_NOSHEAR`: in the v1.4, v1.5 and v1.6
comprehensive catalogues it differs by ~2% for nearly every object from the
reconvolution kernel metacal applied, which the sheared types'
`NGMIX_Tpsf_{1P,1M,2P,2M}` record (they agree to ~1e-5). The v1.4.6.3 release
used the `1P` value in its metacal size cut and wrote it as
`NGMIX_Tpsf_NOSHEAR` (keeping the raw one as `NGMIX_Tpsf_NOSHEAR_orig`), so the
adapter reads `NGMIX_Tpsf_1P` whenever a v1 table has it and falls back to
`NGMIX_Tpsf_NOSHEAR` for a cut catalogue such as v1.4.6.3's, whose no-shear
column already holds the `1P` value. The release's `w_des` and PSF-leakage
binning used the raw size, so a calibration through the adapter reproduces the
release's selection and per-object columns but not those two bit for bit.
ShapePipe v2 reuses one reconvolved PSF across metacal types and needs no
correction.

### ngmix — original PSF

`*_PSF_ORIG` stores the fit to the original image PSF in ShapePipe v2 (whereas
v1 `*_PSFo` stored the reconvolved-kernel alias). `grammar.adapt` maps v1
`*_PSFo` columns by name onto `*_PSF_ORIG`:

| Old | New |
|---|---|
| `NGMIX_ELL_PSFo_{shear}_0` (or `[:, 0]`) | `NGMIX_G1_PSF_ORIG_{shear}` |
| `NGMIX_ELL_PSFo_{shear}_1` (or `[:, 1]`) | `NGMIX_G2_PSF_ORIG_{shear}` |
| `NGMIX_T_PSFo_{shear}` | `NGMIX_T_PSF_ORIG_{shear}` |

### HSM — star / PSF validation catalogue

`SIGMA_*_HSM` → `HSM_T_*` converts the stored size to the area `T = 2σ²`
(via `cs_util.size.sigma_to_T`). Downstream code reads `HSM_T_*` directly as
an area without squaring.

| v1 | v2 | Note |
|---|---|---|
| `E1_PSF_HSM` / `E2_PSF_HSM` | `HSM_G1_PSF` / `HSM_G2_PSF` | native `g`, rename |
| `E1_STAR_HSM` / `E2_STAR_HSM` | `HSM_G1_STAR` / `HSM_G2_STAR` | native `g`, rename |
| `SIGMA_PSF_HSM` | `HSM_T_PSF` | area `T = 2σ²` |
| `SIGMA_STAR_HSM` | `HSM_T_STAR` | area `T = 2σ²` |
| `FLAG_PSF_HSM` | `HSM_FLAG_PSF` | singular `FLAG` for HSM |
| `FLAG_STAR_HSM` | `HSM_FLAG_STAR` | singular `FLAG` for HSM |

The `piff_T` / DES block in `cat_config.yaml` uses Piff columns rather than this
grammar.

### Star/galaxy classification and size arithmetic

Star/galaxy classification uses the size-based path (`SPREAD_MODEL` columns are
absent in ShapePipe v2). `T = 2σ²` is the sole stored size everywhere; anything
needing σ, FWHM, or r50 converts through `cs_util.size` (`T_to_fwhm`,
`T_to_r50`, …) rather than inline `SIGMA ** 2` or `sqrt(T)`. Because `HSM_T_*`
and DES's `piff_T` already hold `T`, neither `sp_validation` nor
`shear_psf_leakage` takes a `square_size` flag.

## Consumer sites in sp_validation

- **Core** — `src/sp_validation/{grammar.py, galaxy.py, response.py, io.py}`.
- **Configs** — `cosmo_val/cat_config.yaml` (HSM blocks; DES/piff separate);
  `config/calibration/mask_v1.X.*.yaml` (3 files: `mask_v1.X.6.yaml`,
  `mask_v1.X.9.yaml`, `mask_v1.X.9_im_sim.yaml`) and `mask_v2.0.yaml` /
  `mask_per_image_detection.yaml`.
- **rho/τ + covariance** — `src/sp_validation/rho_tau.py`,
  `src/sp_validation/leakage_fit.py`,
  `src/sp_validation/cosmo_val/psf_systematics.py`.
- **Papers** — `papers/non_tomographic/catalog/2025_12_*`,
  `papers/non_tomographic/catalog/2025_09_19_alpha_leakage_correction.py`,
  `papers/non_tomographic/harmonic/2025_09_11_psf_leakage_cell.py`.
- **Tests** — `src/sp_validation/tests/{test_grammar,test_response,test_cosmo_val}.py`.

## Supported estimator

`ngmix` is the sole shape estimator supported by `sp_validation`: metacal
calibration (`sp_validation.response`) reads the five `NGMIX_*` branch columns
(`NOSHEAR`, `1P`, `1M`, `2P`, `2M`). `shear_psf_leakage` consumes the matching
HSM star/PSF grammar (`HSM_G1/G2_{PSF,STAR}`, `HSM_T_*`, `HSM_FLAG_*`).
