# Complete Inventory of Matched Simulation Quantities

Every quantity that Narcissus attempts to match against real UNIONS tiles, where
the match is defined (Narcissus ASTRA spec / codebase and Pando notes), and its
real-versus-simulated figure in `papers/tomographic/catalog/analyses/simulations/`.
Any claimed match not yet plotted stands explicitly as **open** with its reason.

## 1. Galaxies

| Quantity | Where matched (Narcissus / Pando) | Figure (`analyses/simulations/`) | Status |
|---|---|---|---|
| Counts by magnitude in *u, g, r, i, z, z2* | `narcissus` `five_band.deep_counts` (COSMOS2020 + CANDELS faint slope); `unions/narcissus/as-many-galaxies-as-the-real-sky` | `galaxy_magnitudes_figure` | Shown (shear-weighted + all detected) |
| Five-band colors (*u−g, g−r, r−i, i−z, i−z2*, dust-corrected) | `narcissus` `images_and_psf.five_band_galaxy_colors` (`truth.like_deep_colors`, `COLOR_DRIFT`, `Z2_COLOR`), `galaxies_and_survey.galactic_extinction_law`; `unions/narcissus/colors-in-simulated-tiles` | `galaxy_colors_photoz_figure` | Shown (full PDFs + `band - r` medians vs *r*) |
| Photometric redshift (`v4` like-with-like) & tomographic bin fractions | `narcissus` `truth.like_deep_colors` (`COLOR_Z_FINE_EDGES`, `COLOR_DRIFT`); `unions/narcissus/the-final-100-pairs` | `galaxy_colors_photoz_figure` | Shown (full `v4` PDF + tomo bin edges) |
| Sizes (`T/T_PSF` and galaxy `T`) | `narcissus` `images_and_psf.bulge_disk_morphology` & `real_galaxy_morphology`; `unions/narcissus/match-real-galaxy-profiles` | `galaxy_morphology_figure` | Shown (shear-weighted) |
| Full ellipticity distribution `p(|g|)` (overall, resolved, compact, bright, faint) | `narcissus` `images_and_psf.real_galaxy_morphology` (`MORPH_E_SCALE`); `unions/narcissus/match-real-galaxy-profiles` | `galaxy_morphology_figure` | Shown (shear-weighted + unweighted overlay) |
| Sérsic index (`TRACTOR_N`, overall & bright *r* < 21) | `narcissus` `images_and_psf.real_galaxy_morphology` (`MORPH_N_SCALE`) & `bulge_disk_morphology` (`BULGE_SHARE`); `unions/narcissus/galaxies-with-a-bulge-they-lack` | `galaxy_morphology_figure` | Shown (isolated rows, overall + *r* < 21) |
| Signal-to-noise (combined S/N, *r* S/N, *g/r* and *z/r* S/N ratios) | `narcissus` `five_band` exposure + coadd noise & fluxes; `unions/narcissus/the-final-100-pairs` | `galaxy_snr_weights_figure` | Shown (shear-weighted) |
| Share of each band in the shape fit (`G_SHARE`, `Z_SHARE`, band combos) | `narcissus` `five_band` multi-band drawing (`u,g,r,i,z,z2`); `unions/narcissus/the-final-100-pairs` | `galaxy_snr_weights_figure`, `response_by_property_figure` | Shown (shear-weighted) |
| Shear weights (`W(S/N, T/T_PSF)` and radial score factor `W(|g|)`) | `sp_validation` `score_weights_per_image_detection.fits` applied identically to real & sim | `galaxy_snr_weights_figure` | Shown (unweighted cell weight dist. + weighted `W(|g|)`) |
| Distance to nearest neighbor (`d_nn`) and blend size (`N_BLEND`, `FRACFLUX_r`) | `narcissus` SKiLLS positions + `images_and_psf.sheared_groups` (`R_ANCHOR = 26.0`); `unions/narcissus/as-many-galaxies-as-the-real-sky` | `galaxy_blending_figure` | Shown (shear-weighted) |
| Weighted shear response *R* (`R_score` and `R_raw`) across all properties | `sp_validation.response` (5-branch metacal); `unions/narcissus/match-real-galaxy-profiles`, `the-final-100-pairs` | `response_by_property_figure` | Shown vs *r*, `T/T_PSF`, S/N, `|g|` (matched `R_shear`), Sérsic *n*, photo-z bin, `d_nn`, `G_SHARE` |
| Galaxy substructure (clumps/lumps & close physical companions) | `narcissus` `b8c08b8` (opt-in, off by default in calibration pairs); `ocarina/coordinator-lensing/lumpy-galaxies-and-close-companions-for-narcissus` | `galaxy_blending_figure` (measures close-neighbor deficit directly) | Shown via close-neighbor deficit; opt-in substructure stays off (Δm = −1.0 ± 1.7 × 10⁻³) |

## 2. Stars and PSF

| Quantity | Where matched (Narcissus / Pando) | Figure (`analyses/simulations/`) | Status |
|---|---|---|---|
| Star counts by magnitude (*r, g, i, z* and Gaia stars) | `narcissus` TRILEGAL scaled to donor density + `bright_stars` + `images_and_psf.gaia_star_classification`; `unions/narcissus/bright-stars-and-star-flag` | `stars_psf_field_figure` | Shown (`STAR_FLAG` counts/deg²) |
| Star colors (*g − r*, *r − i*) and Gaia DR4 `BP − RP` noise | `narcissus` `images_and_psf.star_colors` (`truth.like_real_stars`, `STAR_COLOR_EXT_TIE`); `unions/narcissus/54-step-exposure-physics-verified` | `stars_psf_field_figure` | Shown (`g − r` PDF at *r* = 18–21.5) |
| Red-dwarf dust reddening (`g − r` vs SFD `E(g − r)` foreground column) | `narcissus` `truth.py` (`STAR_COLOR_REF_EBV = 0.025`, `milky_way_dust`); `unions/narcissus/every-effect-in-our-simulated` | `stars_psf_field_figure` | Shown (observed M-dwarf `g − r` vs SFD `E(g − r)` across 100 pairs) |
| PSF size (FWHM) and ellipticity (`|e_PSF|`, `e1`, `e2`) per band (*r, g, z*) | `narcissus` `images_and_psf.psf_model`, `usable_psf_models`, `drawn_psf_between_pixels`, `subaru_visits`; `unions/narcissus/donor-own-r-and-one-route` | `stars_psf_field_figure` | Shown (shear-weighted per band) |
| PSF size and ellipticity over the MegaCam focal plane | `narcissus` `draw_r.py` using donor `publish_exp` `PixelPsfField` (`poly_var=0`); `unions/narcissus/donor-own-r-and-one-route` | `stars_psf_field_figure` | Shown (radial profile 0–0.72° across 40 CCDs) |
| PSF model error at held-out stars (`dT/T`, `de1`, `de2`, vs mag and radius) | `narcissus` `images_and_psf.psf_model` (`psf.residual_draw`), `drawn_psf_between_pixels` (`lanczos=7`), `brighter_fatter_slope`; `unions/narcissus/54-step-exposure-physics-verified` | `psf_residuals_figure` | Shown (full PDFs + RMS vs mag and focal-plane radius) |
| Chromatic PSF color dependence (`T/T_PSF` of stars vs *g − r*) | `narcissus` `images_and_psf.megacam_chromatic_psf` & `subaru_chromatic_psf`; `unions/narcissus/colors-in-simulated-tiles` | `psf_residuals_figure` | Shown (median star `T/T_PSF` vs *g − r*) |
| Close binary stars (0.15–3″ unresolved pairs) | `narcissus` `images_and_psf.unresolved_binaries` (`truth.split_into_pairs`) | — | **Open** in this suite: directly requires Gaia-matched close-pair star catalog; already audited separately in `unions/stars/a-star-probability-for-the-shear-sample` (real/drawn 0.86 at *r* = 20–21 down to 0.53–0.77 at 22.8–23.5) |
| Per-exposure astrometric residual (~5 mas after `wcs_refine`) | `narcissus` `images_and_psf.position_errors` (`_chip_astrometry_shift`, `POSITION_ERRORS_GRZ`) | — | **Open** in this suite: intermediate `wcs_refine` residual tables are not retained in `final_cat`; verified at ~5–6 mas in `unions/narcissus/54-step-exposure-physics-verified` |

## 3. Images, Noise, Coverage, and Exposure Artifacts

| Quantity | Where matched (Narcissus / Pando) | Figure (`analyses/simulations/`) | Status |
|---|---|---|---|
| Sky noise and 5σ depth per band (*u, g, r, i, z, z2*) | `narcissus` `images_and_psf.drawn_pixel_noise` (`GAIN = 1.53`, `READ_NOISE = 4.0`, `sky_photon_noise`); `unions/narcissus/sky-noise-counts-faint-galaxies-twice` | `image_noise_coverage_figure` | Shown (100-pair faint `FLUXERR` & 5σ depth + 6-pair blank-sky white noise) |
| Pixel-to-pixel noise correlation (lag `(1,0)`, `(2,0)`, `(0,1)`, `(0,2)`, `(1,1)`) | `narcissus` `images_and_psf.drawn_pixel_noise` & `coadd_resampling` (`SWarp` Lanczos-3) | `image_noise_coverage_figure` | Shown (6 redrawn pairs, blank-sky *r* exposures + coadds) |
| Exposures per tile (`N_EPOCH`, Subaru *g, z* visits) and masked area | `narcissus` `images_and_psf.subaru_visits`, donor exposures & `MASK_NATIVE`; `unions/narcissus/the-final-100-pairs` | `image_noise_coverage_figure` | Shown (100 pairs) |
| Cosmic rays (count/CCD/150s, length, brightness) | `narcissus` `delivered.py` (`COSMIC_RAY_REF_EXPTIME = 198 s`); `unions/narcissus/54-step-exposure-physics-verified`; note: in `final-100`, `draw_r._coadd` averaged CRs into the *r* coadd (~5,161 pre-cut fake CR detections/tile, ~2 in shear sample, fix queued in `fix-noise-and-multiband-psf`) | `image_artifacts_figure` | Shown (4 redrawn pairs, 31 exposures; real vs simulated) |
| Serial CTI charge trails behind cosmic rays (lags 2–8 px) | `narcissus` `serial_cti=True` (per-amplifier trap density); `unions/narcissus/every-effect-in-our-simulated` | `image_artifacts_figure` | Shown (6 redrawn pairs) |
| Satellite trails (rate per CCD) | `narcissus` `delivered.py` (`SAT_TRAIL_CCD_RATE = 0.045`); `unions/narcissus/54-step-exposure-physics-verified` | `image_artifacts_figure` | Shown (6 redrawn pairs, rate ratio scorecard) |
| Bad columns (0 ADU dead pixels & sky 1–8 px beside bad columns) | `narcissus` `images_and_psf.dead_pixels` (`draw_r.assemble`) | `image_artifacts_figure` | Shown (6 redrawn pairs) |
| Saturated stars: radial wing/halo profile, spikes, bleeding fraction | `narcissus` `images_and_psf.bright_star_light`, `drawn_psf_wings`, `subaru_light_beyond_psf`; `unions/narcissus/stars-as-megacam-records-them` | `image_artifacts_figure` | Shown (6 redrawn pairs: 2″–70″ radial profile + sat/bleed pixel fraction) |
| Leftover sky (2D CCD sky gradients & Tractor `SKYSIG` across bands) | `narcissus` `sky_slope` & SWarp background subtraction; `unions/narcissus/the-real-sky-is-almost-as-flat-as-the-drawn-one` | `image_artifacts_figure` | Shown (6-pair 2D CCD slopes + 100-pair `SKYSIG` logged in `image_exposure.json`) |
| Subaru ghosts, moving asteroids, cirrus glow, dust-map mismatch | `narcissus` `f1b963b` / `de1e9d9` (opt-in, off by default in calibration pairs); `unions/narcissus/every-effect-in-our-simulated`, `not-worth-simulating` | `image_artifacts_figure` | Shown as explicit opt-in status panel with measured shear-bias bounds (off in the 100 calibration pairs) |
| Photometric zero-point scatter (`gaia_zp` per-tile recovery) | `narcissus` `zp_scatter=True` (`COADD_ZP_SCATTER = 0.014`); `unions/narcissus/the-final-100-pairs` | `galaxy_colors_photoz_figure` (indirectly via color scatter) | **Open** as a standalone per-tile ZP histogram: `final_cat` does not store `gaia_zp` offset directly; checked on 4 pairs in `the-final-100-pairs` (max 0.035 mag, mean 0.015 mag) |
