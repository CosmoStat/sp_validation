# Response, weights and additive bias

One module, {mod}`sp_validation.response`, defines the metacalibration response, the galaxy weights, the additive bias and the image-simulation multiplicative bias.
Every catalogue calibration, jackknife and image-simulation measurement is a few calls to it.
No detection response is inferred from aligned metacal branches.

## Definitions

For metacal branch b (no-shear `ns`, and `1p`, `1m`, `2p`, `2m` sheared by ±h along each component), let S_b be the selection made on that branch and w^(b) the weight evaluated on that branch.
Write A_b(x) = Σ_{S_b} w^(b) x / Σ_{S_b} w^(b): every branch mean has its own selection and its own denominator.
The metacal step h defaults to 0.01; it is distinct from the shear injected into image simulations.

| Quantity | Definition |
| --- | --- |
| Selection S_b | `flag == 0`, `snr_min < S/N < snr_max`, `size_min < size < size_max` (and optional `NGMIX_SNR_R >= snr_r_min`) on branch b, finite coordinates; with `gal_size_corr_ell` the size cut uses size·(1−\|e\|²)/(1+\|e\|²) |
| Per-object R_g | (e_i^{j+} − e_i^{j−})/(2h), all four elements, on S_ns |
| DES table W | (Σ r)² / (n Σ \|e\|²/2) per (S/N, size) cell, unweighted, with r = (R_g,11 + R_g,22)/2, trained on S_ns |
| DES weights | W evaluated at each branch's own S/N and size = T/T_PSF_FIT |
| Score weights | e replaced by e_score, weighted by w_score, at each branch's own S/N, size and \|e\| ([below](#weights-that-depend-on-each-galaxys-shape)) |
| IV weights | 1/(2σ_ε² + G1_ERR² + G2_ERR²), with each branch's own measured errors |
| R_shear | A_ns(R_g) |
| R_sel | (A_{j+}(e_ns) − A_{j−}(e_ns))/(2h); includes cuts, weight changes and cell migration |
| R_total | R_shear + R_sel, the split diagnostic response (`response_estimator: total`) |
| R_joint | (A_{j+}(e_{j+}) − A_{j−}(e_{j−}))/(2h), the default applied response (`R`) |
| c_e, c_g | c_e = A_ns(e), raw; c_g = R⁻¹ c_e |
| Calibrated shear | R⁻¹ (e − c_e); R⁻¹ e for constant-shear simulations |

### Stars

`gal_star_prob_max` in the `metacal` block leaves out every detection whose probability of being a star is not below it.
{mod}`sp_validation.star_probability` computes that probability with boosted trees trained on Euclid's stars and galaxies. They read T/T_PSF_FIT and its error, S/N, *r* magnitude, and colors and S/N in *u*, *g*, *i* and *z* from `FLUX_AP_<band>_<TYPE>`, `FLUXERR_AP_<band>_<TYPE>`, `EXTINCTION_<band>` and `NGMIX_T_ERR_<TYPE>`.
Euclid's fields have deeper *g*, *i* and *z* than most of the survey, so the training also holds two copies of every object with noise added: *u*, *g*, *i* and *z* each have a random depth, down to that of the survey's borders, or are missing.
Each metacal image has its own probability from its own measurements, so the cut's selection response is part of R_joint and R_sel.
The function is the same everywhere on the sky and knows nothing of how many stars a field holds.
A detection fainter than *r* = 24.5 has no probability and stays in the sample.

`mask_per_image_detection.yaml` cuts at 0.05. On Euclid's tiles left out of the training, *r* < 24.5:

| cut | stars in the shear weight, latitude 30° | shear information | stars in the shear weight, latitude 60° | shear information |
| --- | --- | --- | --- | --- |
| size > 0.2 | 0.350 ± 0.014% | 1 | 0.208 ± 0.018% | 1 |
| size > 0.2, probability < 0.05, bands as deep as in Euclid's fields | 0.193 ± 0.008% | 0.996 ± 0.001 | 0.139 ± 0.013% | 1.002 ± 0.004 |
| the same, at the survey's usual depth with Pan-STARRS *z* | 0.211 ± 0.009% | 0.995 ± 0.001 | 0.160 ± 0.014% | 0.994 ± 0.002 |
| the same, *u* and *r* alone | 0.296 ± 0.013% | 0.997 ± 0.001 | 0.168 ± 0.017% | 1.000 ± 0.002 |
| size > 0.5, S/N > 10 (DES Y6) | 0.237 ± 0.011% | 0.856 ± 0.004 | 0.126 ± 0.015% | 0.872 ± 0.008 |

On 100 pairs of simulated tiles the cut changes m by (+0.25 ± 0.18) × 10⁻³.
What it removes acts on m through close pairs of stars: metacalibration stretches a blended pair like a galaxy, and lensing does not.

### Two signal-to-noise ratios

`gal_snr` in the `metacal` block names the S/N of the cuts and of the weight table:

- `FLUX/FLUX_ERR` (the default): the fitted r flux over its error, which includes what the fit leaves open about the galaxy's size.
- `NGMIX_SNR`: the matched-filter S/N of the fit, column `NGMIX_SNR_<TYPE>`.

In a fit of r alone the first is 0.71 times the second (median; 0.60 to 0.74 for nine galaxies in ten), as expected for a Gaussian of free size, so `FLUX/FLUX_ERR > 5` keeps about as many galaxies as `NGMIX_SNR > 7`.
A fit with g or z knows the size better: the first is then 0.76 to 0.83 times the S/N in r, `NGMIX_SNR_R_<TYPE>`.
Catalogues of ShapePipe up to its tag `survey-2` quote errors 2.1 times too small. In them the ratio is 1.45 in r alone, and `FLUX/FLUX_ERR > 10` is the cut that matches `NGMIX_SNR > 7`.
In a catalogue fitted in r and HSC z together, `NGMIX_SNR_<TYPE>` counts both bands, while `NGMIX_SNR_R_<TYPE>` holds the r epochs alone.
The upper cut (`gal_snr_max`) always reads r alone, so adding z does not push bright galaxies over the upper limit, and the weights always read both bands.
`gal_snr_min_band` chooses which S/N the lower cut (`gal_snr_min`) reads: `r` (the default, `NGMIX_SNR_R_<TYPE>`) or `both` (`NGMIX_SNR_<TYPE>`).
Optional `gal_snr_r_min` requires `NGMIX_SNR_R_<TYPE> >= gal_snr_r_min` on every metacal image even when `gal_snr_min_band` is `both`; `mask_per_image_detection.yaml` sets `2` so asteroids appearing in a Subaru *g* coadd without an *r* counterpart leave the full-depth sample while the cut's selection response stays in `R_joint`.
Where `NGMIX_SNR_R_<TYPE>` is absent (an r-only catalogue), both settings read `NGMIX_SNR_<TYPE>`, so one configuration and one weight table serve catalogues with and without z.
The lower cut has to read the bands in which the catalogue was searched.
ShapePipe searches every band it fits, and `mask_per_image_detection.yaml` sets `both`: on 20 simulated tiles m of r + z minus m of r alone is then +0.0044 ± 0.0034.
A catalogue searched in r alone needs `r`: galaxies that pass the cut only with the help of z or g sit at the detection limit in r.

A cut or a table written for one must not be used with the other; a table records its own, and `Weighting` refuses a mismatch.

### Separate normalisation

For the selection and joint responses of component j:

```math
R^{\rm sel}_{ij} = \frac{1}{2h} \left[
  \frac{\sum_{S_{j+}} w^{(j+)} e_i^{(\rm ns)}}{\sum_{S_{j+}} w^{(j+)}}
  - \frac{\sum_{S_{j-}} w^{(j-)} e_i^{(\rm ns)}}{\sum_{S_{j-}} w^{(j-)}}
\right],
\qquad
R^{\rm joint}_{ij} = \frac{1}{2h} \left[
  \frac{\sum_{S_{j+}} w^{(j+)} e_i^{(j+)}}{\sum_{S_{j+}} w^{(j+)}}
  - \frac{\sum_{S_{j-}} w^{(j-)} e_i^{(j-)}}{\sum_{S_{j-}} w^{(j-)}}
\right].
```

The two denominators differ, since shear moves objects across the cuts and changes their weights.
R_sel differs from R_joint only in the numerator ellipticity: no-shear for R_sel, the branch's own for R_joint.

The estimator applied to data is the ratio ⟨e⟩_w = Σ w e / Σ w.
Its response is the derivative of the ratio, which has a normalisation term:

```math
\frac{\partial \langle e \rangle_w}{\partial g}
= \frac{1}{\sum w} \frac{\partial \sum w e}{\partial g}
- \langle e \rangle_w \, \frac{1}{\sum w} \frac{\partial \sum w}{\partial g}.
```

Finite differences of separately normalised means include both terms, so R is the response of the weighted mean it calibrates.
Evaluating each sheared branch's own shapes under its own selection and weights (`R_joint`, the default) is the exact finite-difference derivative of ⟨e⟩_w: it avoids cross-type noise decorrelation between `noshear` and sheared branches (critical for per-branch Fourier noise filters such as FusionFilter) and never averages sheared shapes of galaxies that fail that sheared branch's selection cuts.
Setting `response_estimator: total` (or `estimator="total"`) selects the split estimator `R_shear + R_sel` (used in UNIONS v2.0.0).
A common denominator for both branches drops the second term, and symmetric pair weights ½(w₊ + w₋) on matched objects remove the change of the weight from the numerator.

### Catalogues detected on each metacal image

ShapePipe's per-image detection (`NGMIX_SLOT` in the catalogue) detects, deblends and measures each metacal image separately, so the five branches of a row may hold different galaxies, or none.
`R_joint` is the response of such a catalogue as it stands: each branch's mean is over the rows that branch detected and selected, and no object is followed across branches.
A row the branch did not detect has `NGMIX_FLAGS_<TYPE> != 0`, so the branch's own selection drops it.
Four things follow.

- No preselection may ask for more than one branch. `NGMIX_MCAL_TYPES_FAIL == 0` and `NGMIX_MCAL_FLAGS == 0` keep only objects found on all five images, which removes the detection response being measured; `config/calibration/mask_per_image_detection.yaml` is the v2.0 preselection without them.
- No preselection may cut on the tile's decisions about blends. SExtractor's `FLAGS` bits 1 (close neighbour) and 2 (deblended) flip when shear changes a pair's separation, and no metacal image takes them again. On 40 simulated tiles with sheared positions the v2.0 cut `FLAGS <= 2` moves the shear bias of these catalogues from −0.0005 ± 0.0026 to −0.0074 ± 0.0027 (paired: −0.0069 ± 0.0012), and by −0.08 for galaxies with a neighbour at 1 to 1.5 arcsec. The configuration cuts only the bits for defects, which moves it by less than 0.0002.
- `R_shear`, `R_sel` and `R_total` follow a row across branches and are not defined; the record holds NaN.
- The DES table trains on the no-shear rows measured on all five images. It only sets weights, which every branch evaluates at its own S/N and size, so this costs no bias.

The detection part of the response is `R_joint` minus the `R_joint` of the same images with the tile's detection.
The rows' mask columns are the tile row's, the same on every branch, and so are photometry and photometric redshift unless the catalogue holds those of each image (below).
A row is one (`TILE_UNIQUE_ID`, `NGMIX_SLOT`); `TILE_UNIQUE_ID` and `OBJECT_ID` alone repeat, for about 0.5% of the galaxies `config/calibration/mask_per_image_detection.yaml` selects on 50 real tiles.
Rows are therefore matched on both (`sp_validation.assembly.object_id.row_ids`).

**Bins.** Where ShapePipe measured every galaxy's photometry on each metacal image (`FLUX_AP_<band>_<TYPE>`, `Z_PHOT_<TYPE>`), each branch's rows are binned on that image's own (`sp_validation.sample.bins`), so a bin's response counts the galaxies that shear carries across its edges.
With the tile's photometry a galaxy has one bin on all branches, galaxies of one object share it, and the response leaves the crossings out.

`python -m sp_validation.detection_checks` checks such a catalogue tile by tile before it is used: holes, galaxies found twice, unequal numbers of rows on the five images, pairs that follow the PSF, rows that may be no galaxies.
On 220 simulated tiles, with these cuts and shape weights and against bins made again from photometry of each image, bins in photometric redshift move m by +0.000, +0.001, −0.002 and −0.002 (± 0.001) from the lowest of four bins to the highest.
With all the noise of the shape fit's r flux in the colors, the most it can be, no bin moves by more than 0.004 ± 0.003.
Bins in a magnitude measured on the tile move it by up to 0.032 and should not be used; `MAG_AUTO` also makes PSF leakage.
The simulated colors of an isolated galaxy do not respond to shear, so color gradients are not in these numbers.

The calibrated sample's `RA` and `Dec`, its sky masks and its tile overlap are the row's own (`RA`, `DEC`, the centre of the stamp its five images are fitted on). A catalogue without these columns takes the tile row's: the galaxy itself, at `NGMIX_RA_NOSHEAR` and `NGMIX_DEC_NOSHEAR`, is there at a median 0.03 arcsec from it, more than 1 arcsec for 0.4%, and never more than 3.6 arcsec.

## One weight, one set of sums

Every weight is w = u × W[cell]: `cell` is the object's (S/N, size) cell on the branch being averaged, W a table on those cells, and u a per-object factor.
DES weights have u = 1 and the fitted table; IV weights have the inverse variance as u and the all-ones table (`unit_table`); unit weights have u = 1 and the all-ones table; score weights have u = 1, a shipped table, and e_score in place of e.
{class}`~sp_validation.response.Weighting` reads the scheme, cuts and table from a `metacal` block, for every path that calibrates.
Every branch mean is therefore a table contracted with per-cell, u-weighted sums of the selected rows.

{class}`~sp_validation.response.Sums` holds those sums per spatial group (tile) and cell: for each branch Σu, the row count, Σu e_ns and Σu e_b over that branch's own selection in the cells of its own coordinates; Σu R_g on S_ns; and the table's unweighted training moments n, Σr and Σ|e|²/2 over S_ns rows whose shapes and response are finite.
Sums of disjoint rows add (`+`), so a catalogue read in chunks reduces to the same object as one held in memory; `accumulate` builds them from rows, and `save`/`load` keep them on disk.
`estimate(sums, table, estimator="joint")` returns a dict with the applied response `R` (and `estimator`), `shear`, `selection`, `total`, `joint`, `c_e`, `c_g`, `counts`, and `weight_sums`.

## The table

Cells are logarithmic between the S/N and size cuts, `des_num_bins` a side (`table_edges`), and right-closed; finite values outside the range fall in the nearest edge cell.
The table coordinate is always the uncorrected size = T/T_PSF_FIT (where T_PSF_FIT is the PSF area of the joint fit on that branch, {func}`~sp_validation.response.joint_psf`, equal to T_PSF_RECONV where only r is fitted), also when the size cut is ellipticity-corrected.
A cell with fewer than `des_min_count` training objects takes the moments of the smallest square of cells centred on it, clipped at the table edges, that holds `des_min_count`, or of the whole table (`pool`); window moments are summed directly, never differenced from cumulative sums.
Training counts stay unpooled, and a cell whose pooled n Σ|e|² is zero gets zero weight.

`fit_table(sums, min_count)` fits a table on the training moments of the sums; `write_table` and `read_table` keep it as a FITS product (`W_DES`, `W_COUNT`, `W_EDGES`; header `WGHTSCH`, `WSNRCOL`, `WSIZDEF`, `DESNMIN`, `DESMERGE`).

## Weights that depend on each galaxy's shape

`weight_scheme: score` weights a galaxy by its own ellipticity as well as its S/N and size: a round galaxy says more about the shear than an elongated one, because more of its ellipticity is shear.
{mod}`sp_validation.score_weight` writes the estimator as Σ e W(|e|), with W fitted per (S/N, size) cell to give the most shear information, and hands every branch the shape `e_score = e W(|e|)/ρ` with the weight `w_score = ρ`, where ρ is the cell's mean response.
The weighted mean of `e_score` is the shear estimate, and its response is measured on the catalogue like any other, so a table fitted elsewhere sets the noise and not the scale.

A galaxy's share of the shear signal is its weight times its response, for any weights, so an n(z) that is to predict the shear is weighted by w × R, with R measured in groups of similar redshift (for instance the cells of a self-organizing map).
Within a cell R still varies with redshift: on the simulated tiles the response of `e_score` rises from 0.95 to 1.06 times its mean between the redshift ranges 0.10 to 0.38 and 0.75 to 1.20, where that of the DES weights falls from 1.04 to 0.98.
Weighting n(z) by `w_score` alone therefore shifts the mean redshift of a broad bin by several 10⁻³.

For catalogues detected on each metacal image, {func}`~sp_validation.score_weight.accumulate` with `estimator="joint"` measures the response of each ellipticity bin from each branch's own rows, in that branch's own cells.

`config/calibration/mask_per_image_detection.yaml` uses this scheme with `NGMIX_SNR` > 7 and size > 0.2 and the table `config/calibration/score_weights_per_image_detection.fits`:

- It was fitted on 220 simulated tiles (SKiLLS galaxies, shear 0.025), in 7 S/N × 5 size cells, with `fit(sums, smooth=1)`.
- One table serves all redshifts: a table per true-redshift bin changes the information by 1% at most.
- `smooth` keeps W bounded, and zero or above, at ellipticities few simulated galaxies reach. Without it, single galaxies of another catalogue dominate the mean.

Dropping the upper cuts (S/N 500, size 9) would add 12% to the information of the nearest redshift bin and 2 to 3% to the others.

| | cuts of the block | shear information, 50 real tiles | m, 220 simulated tiles, 10⁻³ |
| --- | --- | --- | --- |
| DES weights | FLUX/FLUX_ERR > 10, size > 0.707 | 1 | −3.5 ± 1.1 |
| score weights | NGMIX_SNR > 7, size > 0.2 | 1.61 ± 0.02 | +0.1 ± 0.9 |

The shear information is R²/Var(⟨e⟩_w), the inverse variance of the mean shear; each m uses the response across the shear ([below](#image-simulation-m-and-c)), and tables fitted on the other half of the tiles.
Stars do not limit the size cut at 0.2: 2 to 3% of the simulated detections of size 0.2 to 0.3 lie on no galaxy, against 4 to 13% between 0.1 and 0.2, and at the star-like sizes 0 to 0.2 the real tiles hold only 1.0 to 1.1 times as many detections as the simulated ones.

## Spatial uncertainties

`jackknife(sums, table)` deletes each group from every branch and re-estimates, returning a 3-tuple `(labels, deleted, covariance)` where `deleted` is keyed by `("shear", "selection", "total", "joint", "c_e", "c_g")` and `covariance` is `(K−1)/K Σ δδᵀ` over those 20 elements in row-major order.
A table passed as a {class}`~sp_validation.response.Table` stays fixed; the rule `refit(min_count)` refits the table on each deletion's retained training moments, so the error includes the table's own noise.
A table independent of the catalogue (the data's table, applied to simulations) stays fixed: its training noise is not part of the simulations' error.

`additive_bias(e, w, groups)` gives c of rows held in memory with its shape-noise error √(Σw²(e−c)²)/Σw and its delete-one-group jackknife error; on the selected no-shear rows with their weights it equals c_e and its jackknife from the sums.

## Catalogue calibration

`calibrate_catalogue(rows, metacal, preselection=, groups=)` runs all of this for a catalogue in memory under a `metacal` config block:

```yaml
metacal:
  weight_scheme: des        # or iv, score; required
  gal_snr: FLUX/FLUX_ERR    # S/N of the cuts and table; or NGMIX_SNR
  gal_snr_min_band: r       # lower S/N cut on joint fits: r (default) or both; upper cut always reads r
  gal_snr_r_min: 2          # optional: minimum NGMIX_SNR_R on each metacal image (>=)
  gal_star_prob_max: 0.05   # optional: leave out likely stars; needs aperture photometry
  des_num_bins: 20
  des_min_count: 3
  sigma_eps_prior: 0.34     # IV weights
  weight_table: /path.fits  # optional: weight with this DES table, not a fitted one;
                            # required for score, relative to the repository root
  response_estimator: joint # default; set "total" for split R_shear + R_sel
  additive_correction: true # false for constant-shear simulations
```

For rows from the catalogue reader (the five `NGMIX_*` metacal branches) and a boolean preselection `keep`:

```python
import yaml
from sp_validation import response

with open("config/calibration/mask_v2.0.yaml") as f:
    metacal = yaml.safe_load(f)["metacal"]
cal = response.calibrate_catalogue(
    rows, metacal, preselection=keep, groups=rows["TILE_ID"]
)

R, c_e = cal["result"]["R"], cal["result"]["c_e"]
e1, e2 = cal["e"]  # calibrated shapes of the selected rows, rows[cal["index"]]
w = cal["w"]  # their weights
labels, deleted, covariance = cal["jackknife"]  # tile jackknife of every estimate
```

A calibration record names the weight scheme its response was measured with (`weights`: `des`, `iv` or `score`), and the catalogue carries that weight as `w_<weights>`.
Opening a calibrated HATS catalogue through `sp_validation.io.open_catalogue(path)` exposes the record on `cat.record` (and LSDB exposes the raw JSON string at `lsdb.open_catalog(path).hc_structure.catalog_info.model_extra["calibration"]`); `cosmo_val/cat_config.yaml` declares neither a record path nor `w_col`, taking both from the catalogue itself.

The calibrated v2 sample (`sp_validation.sample.pipeline`, `scripts/calibration/README.md`) is the same calibration on a catalogue read one HEALPix pixel at a time: each pixel accumulates over the tiles it holds, `Sums.gather` adds them into every tile of the snapshot, and the build embeds the resulting record — response, additive bias, covariance, the 20 × 20 weight table (`response.read_table`), selection cuts, survey statistics and snapshot provenance — directly in `catalogs/calibrated/hats.properties`.
Once the n(z) stage has assigned the tomographic bins, `sp_validation.sample.bins` measures each bin's response as a subsample's ([below](#measuring-a-variant)), in one pass grouped by (tile, bin), attaches `TOM_BIN_ID` to the catalogue without modifying `e1` or `e2`, and writes each bin's `response.record` into the catalogue's `calibration` header property under `bins` (`{"column": "TOM_BIN_ID", "records": {"1": ..., "2": ..., ...}}`).
It stops unless every selected galaxy the n(z) stage names by object ID has its released `TOM_BIN_ID` and the sums of all bins reproduce the whole sample's calibration record.

## Image-simulation m and c

For shear component j, a simulation sheared by +g and one by −g, each with its own sums, give ĝ± = (R±)⁻¹ ⟨e⟩_ns± with each simulation's own response and no additive subtraction, and

```math
m_j = \frac{\hat g_j^+ - \hat g_j^-}{2 g_{\rm in}} - 1,
\qquad
c_j = \frac{\hat g_j^+ + \hat g_j^-}{2}.
```

`shear_bias(pairs, g_in, table)` measures them; `shear_bias_jackknife` deletes the same tile from every simulation at once and returns the full (m1, c1, m2, c2) covariance.
Each mean uses the full selected population of its simulation with its own weights, as the data estimator does, so m includes the selection response of the weighted mean.

A simulation's response is measured on images that already carry its shear.
If the mean shape bends with shear, ⟨e⟩ = R₀ g (1 + a|g|²), the response along the shear is R₀(1 + 3a g²), and dividing by it leaves −2a g² in m; the response across it, R₀(1 + a g²), is exactly ⟨e⟩/g.
The metacal step composes with the simulation's shear instead of adding to it, and across g a step d moves the shear by d(1 + g²), so that response is divided by 1 + g² (0.6 × 10⁻³ in m at g = 0.025).
`shear_bias(..., across=True)` therefore calibrates each component with the simulations sheared along the other one, and `im_mbias` does so for score weights, whose W(|e|) bends the mean shape: at g = 0.025 the two responses give m = +5.4 and +0.1 × 10⁻³ on the same 220 tiles.
On the sky the effect cancels in the two-point functions of a Gaussian shear field.
It does not cancel for a coherent shear g_t around clusters or at small separations from massive lenses, where m is about −4.5 g_t²: −1% at g_t = 0.05.

The simulations take the data's selection and the data's weight table, held fixed: `calibrate_catalogue` refuses a `weight_table` whose cells are not those of the selection's cuts and `des_num_bins`, since an object outside the table's range would otherwise enter every mean with an edge cell's weight.
A table fitted on the simulations' own shapes correlates the weights with the measured shapes and suppresses the shear: for N objects per cell, a self-fitted table gives m = −1/N where an independent one gives zero.
The image-sims workflow's `im_mbias` rule (`workflow/scripts/im_mbias.py` -> `sp_validation.image_sims.score.score_runs`) scores ShapePipe `edge` tile catalogues directly with `0.5° × 0.5°` tile clipping, star-body masking (`MASK_NATIVE & 2 == 0`), simulated-star masking, `NGMIX_SNR_R` where Subaru `z` is fitted, `R_across / (1 + g²)`, and delete-one-pair plus delete-one-5'-cell jackknife errors (globally and split by `photoz` [default], `magnitude`, `redshift`, `snr`, or `depth`, with optional `--against` paired differences), writing `m_bias_results.yaml`, `score.json`, and `score.txt`.
It selects catalogues with `mask_per_image_detection_im_sim.yaml` (the data's cuts and score weights without the survey-only masks) alongside an unweighted `S/N > 10` control.
Residual m is a result, not a correction applied to catalogue shapes.

## Measuring a variant

Each variant is a different table or a different calibrating response on the same sums.
With `pairs = {0: (plus1, minus1), 1: (plus2, minus2)}` the simulations' sums and `table` the data's table:

```python
from sp_validation import response

# m with R_joint (default), split R_total, and shear-only R_shear
m_joint = response.shear_bias(pairs, g_in, table)
m_total = response.shear_bias(pairs, g_in, table, response="total")
m_shear = response.shear_bias(pairs, g_in, table, response="shear")
selection_part = {k: m_total[k] - m_shear[k] for k in m_total}

# m in an S/N range: zero the table outside it
snr_mid = 0.5 * (table.snr_edges[1:] + table.snr_edges[:-1])
inside = (snr_mid > 20) & (snr_mid < 50)
m_snr = response.shear_bias(pairs, g_in, table._replace(w=table.w * inside[:, None]))

# occupancy-reweighted m: multiply the table by a per-cell ratio
ratio = data_counts / sim_counts  # per cell, e.g. from the two tables' counts
m_occupancy = response.shear_bias(pairs, g_in, table._replace(w=table.w * ratio))

# unit weights (u = 1 sums), and IV weights (sums accumulated with sigma_e)
m_unit = response.shear_bias(pairs, g_in, response.unit_table(table[:2]))
m_iv = response.shear_bias(iv_pairs, g_in, response.unit_table(table[:2]))

# the error of any of them
labels, deleted, covariance = response.shear_bias_jackknife(pairs, g_in, table)
```

Zeroing the table selects each branch on its own S/N, so objects that migrate across the range edge under shear contribute to the selection response, as a cut would.

The response of a subsample, such as a tomographic bin, is the same estimator on the subsample's rows with the full sample's table held fixed, so the weights are those applied to the catalogue:

```python
sums_bin = response.accumulate(rows, cuts, table[:2], preselection=in_bin, groups=tiles)
result_bin = response.estimate(sums_bin, table)
labels, deleted, covariance = response.jackknife(sums_bin, table)
```

The preselection holds the subsample's membership fixed across the five metacal branches: the result includes the response of the metacal cuts and of the weights within the subsample, not the response of whatever assigned the subsample (photometric redshifts, magnitudes measured on the unsheared image).

## Response per sample

The response belongs to a sample, not a galaxy: it is the derivative of that sample's weighted mean shear.
A shear statistic of a sample is calibrated with that sample's own response R and its own additive bias.
The v2.0.0 tomographic bins have responses 0.855, 0.859, 0.832 and 0.776 against 0.787 for the whole sample, so the whole sample's R applied to bins 1–3 overestimates their shear by 6–9%.

The calibrated catalogue stores whole-sample calibrated `e1`, `e2` on disk (`e = R⁻¹ (g − c_e)`), and stores each tomographic bin's response record in its `calibration` header property under `bins` (`{"column": "TOM_BIN_ID", "records": {"1": {...}, "2": {...}, ...}}`, each in the layout of {func}`~sp_validation.response.record`).
At measurement, `cosmo_val` reads `cat.record` directly from the catalogue and recalibrates each tomographic bin k with `response.calibrated_shear` (which calls `response.recalibrate` and subtracts the bin's weighted mean `c_k`):

    g_k = R_k⁻¹ R_all e − c_k,

with `c_k` the weighted mean of `R_k⁻¹ R_all e` over the bin.
Non-tomographic statistics use the whole-sample shear directly (with its weighted mean subtracted).

### In response cells

A mean shear responds with the mean response of its galaxies. A two-point function does not: it counts pairs, so a galaxy weighs by its neighbours' weights as well as its own, and a pair of bins a, b at separation θ responds as

```math
\frac{\langle W_a R_a \, W_b R_b \rangle_\theta}{\langle W_a W_b \rangle_\theta} ,
```

with W(x) the density of weight on the sky and R(x) the response there.
Where W and R vary together over more than θ this differs from R_a R_b, by the same fraction for ξ₊ and ξ₋.
Both follow the joint fit's PSF size and band composition: blurred sky holds fewer selected galaxies with a higher mean response, while deep Subaru g adds faint galaxies that respond less.

A galaxy's size ratio is `T / T_PSF_FIT`, where the joint fit's PSF area on each metacal image is the inverse-area mean over the fitted bands (`r`, `g`, `z`) weighted by their squared matched-filter S/N ({func}`~sp_validation.response.joint_psf`):

```math
\frac{1}{T_{\rm PSF,fit}} = \frac{\sum_b s_b^2 / T_{{\rm PSF,reconv}, b}}{\sum_b s_b^2},
```

with `s_b = NGMIX_SNR_{R,G,Z}_<TYPE>` (non-finite S/N or non-positive PSF area counts as not fitted). Where only `r` is fitted or multi-band columns are absent, `T_PSF_FIT` equals `NGMIX_T_PSF_RECONV_<TYPE>` identically.

`metacal: psf_size_edges` lists edges in the Gaussian FWHM (arcsec) of `T_PSF_FIT` (`[0.65, 0.72, 0.80]`), and `metacal: g_share_edges` lists edges in `g`'s share of the fit's squared S/N (`[0.25, 0.45]`, after a first bin for galaxies without `g`), crossed with whether `z` is fitted ({func}`~sp_validation.response.response_cell`), giving 32 cells on each metacal image.
`sp_validation.sample.pipeline` (whole sample) and `sp_validation.sample.bins` (per bin) measure the response in each cell and write `cells: {applied, psf_size_edges, [g_share_edges,] R, c_g, [c_g_by_band,] fallback_steps, counts, weight}` into the record, and {func}`~sp_validation.response.sample_response` returns each galaxy its cell's response given the catalogue's `T_PSF_FIT` (plus `G_SHARE` and `Z_FITTED` when `g_share_edges` is recorded).
A cell holding fewer than 0.2% of its sample's galaxies falls back in four steps: cell → PSF-size row → fitted-band group (`r`, `rz`, `rg`, `rgz`) → whole sample; the edges suit catalogues of 100 tiles or more.

Other causes stay: at equal PSF size and band shares, sky with more of a bin's galaxies has a slightly higher response (0.04 ± 0.01 per unit of density contrast).
An entry without a calibration record is calibrated as one sample when it is read: `(e − c)/R` with its scalar `shear.R` (or DES's mean `R11`, `R22`) and its weighted mean shape `c`.
