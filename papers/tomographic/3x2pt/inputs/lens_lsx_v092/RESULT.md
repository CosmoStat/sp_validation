# LSx v0.92 as the UNIONS 3x2pt lens sample

**Verdict: yes.**
Calum Murray's LSx v0.92 clustering sample can serve as the lens sample of the first UNIONS 3x2pt analysis.
I recommend five lens bins of width 0.1 in `z_est`, covering 0.05 to 0.55 (L1–L5 below).
Every bin's clustering-redshift n(z), measured against DESI DR1, agrees with the photo-z expectation.
The mean redshift is recovered to 0.005–0.011 (jackknife, 1σ) and differs from the photo-z mean by at most 1.1σ.
None of the ten native shells has to be dropped.
The limits are a weak far-tail constraint, density differences between the two imaging regions, and the 0.05-wide native shells being too thin to use alone (section 3).

Positions, weights and redshifts only: no shear column was read and no shear statistic was computed.

## 1. The numbers to lift (recommended bins)

The LSx catalogue carries ten shells: shell k holds 0.05(k+1) ≤ `z_est` < 0.05(k+2), for k = 0…9.
That differs from the v0.9 README, where shells were 0.1 wide.
Each recommended bin is the union of two shells: L1 = shells 0+1, L2 = 2+3, L3 = 4+5, L4 = 6+7, L5 = 8+9.

| bin | z_est | N gal | n [arcmin⁻²] | ⟨z⟩ clustering | ⟨z⟩ photo-z | share outside edges (clust / photo-z) | b, w(θ) | b, × DESI 1.5–5 Mpc/h |
|---|---|--:|--:|---|--:|---|---|---|
| L1 | 0.05–0.15 | 1,182,991 | 0.081 | 0.107 ± 0.008 | 0.108 | 0.17 ± 0.08 / 0.16 | 1.05 ± 0.07 | 1.31 ± 0.20 |
| L2 | 0.15–0.25 | 2,292,362 | 0.155 | 0.198 ± 0.011 | 0.203 | 0.17 ± 0.07 / 0.16 | 1.19 ± 0.04 | 1.26 ± 0.13 |
| L3 | 0.25–0.35 | 2,343,694 | 0.158 | 0.302 ± 0.005 | 0.298 | 0.21 ± 0.05 / 0.17 | 1.37 ± 0.03 | 1.43 ± 0.12 |
| L4 | 0.35–0.45 | 1,796,419 | 0.121 | 0.396 ± 0.007 | 0.397 | 0.13 ± 0.07 / 0.18 | 1.35 ± 0.02 | 1.41 ± 0.10 |
| L5 | 0.45–0.55 | 919,394 | 0.062 | 0.487 ± 0.005 | 0.493 | 0.21 ± 0.04 / 0.19 | 1.53 ± 0.02 | 1.65 ± 0.11 |

Columns:
- **n** is the weighted density over the 4,099 deg² overlap (Σw / area); N is the raw count.
- **⟨z⟩ clustering** is the mean of the clustering n(z) inside the window [lower edge − 0.1, upper edge + 0.1], with its jackknife error over 100 patches.
- **⟨z⟩ photo-z** is the mean of the "photo-z expectation" in the same window. The expectation is each galaxy's `z_est` smeared by a Gaussian of width σ_i = (z84 − z16)/2, stacked with the weights.
- **share outside edges** is the fraction of n(z) inside the window but outside the bin edges. A 0.02-wide reference slice that straddles an edge counts in proportion to its overlap.
- **b, w(θ)** is the linear bias from the lens angular auto-correlation on 8–80 Mpc/h. The model includes RSD and uses the clustering-fitted n(z); the error is statistical only (section 3).
- **b, × DESI** is ∫ n b dz from the cross-correlation with DESI on 1.5–5 Mpc/h. It is an effective bias on mildly nonlinear scales and runs about 5–25% above the w(θ) value.

For the mock, I suggest b(L1…L5) = 1.05, 1.19, 1.37, 1.35, 1.53, each with ±5% for the n(z)-width systematic.
For n(z), use `n_photoz_fit_fine` from `products/nz_lens_L<k>.npz`: the photo-z expectation with the shift and width scale the clustering prefers, on a 0.002 grid.
The best-fit shifts are |Δz| ≤ 0.0025 and the width scales are 0.65–1.35, all consistent with 1 within 1–2σ.

The bias-evolution systematic is negligible.
Following nz-combine, I re-weighted n b by (1+z)^(∓1), a bias slope of α = ±1 around the measured shape.
That moves ⟨z⟩ by at most 0.0015 in any bin, against statistical errors of 0.005–0.011.
The arithmetic is σ_z²/(1+z) per unit α, and these bins are narrow (σ ≈ 0.03–0.04).

## 2. What I measured

**Sample and footprint** (observed; `sample.json`, `figures/sample.png`, `figures/footprint.png`).
- The UNIONS v2.0.0 tomographic footprint covers 4,582 deg². The LSx r2 randoms cover 4,099 deg² of it (89%), measured at a density of 2,612 randoms/deg².
- Against the full calibrated footprint (5,223 deg²) the overlap is 4,599 deg².
- Imaging regions inside the overlap: DR9-north 3,633 deg², DR10-south 465 deg² (the strip just below Dec 32° and the SGC piece), DR11D 1.7 deg².
- In the overlap, the clustering sample holds 8,534,860 galaxies.
- The median dereddened r runs from 18.9 (shell 0) to 20.3 (shell 9).
- The median clean log M* runs from 9.3 to 10.95; 97–99% of masses carry no quality flag in the low four `sm_flag` bits.

**Weights and randoms** (observed in the data; how to combine them is my inference, because the v0.92 README is not readable to us).
- `w` = `w_sys` × `w_sel` to 2×10⁻⁷.
- All three weights have mean 1.000 in every (region, shell). `w_sel` spans 0.80–3.25.
- The randoms carry no per-shell column.
- I therefore assumed uniform randoms on one mask for every shell, with all selection carried by the galaxy weight `w`.
- The w(θ) measurements fit the theory with χ² ≈ dof, which supports this assumption. It is still for Calum to confirm.

**Clustering n(z)** (observed; `analysis.json`, `figures/nz_shells.png`, `figures/moments_bias.png`).
- Code: `sp_validation.nz.clustering.correlate`, imported unmodified from the wt-nz-combine worktree.
- Reference: DESI DR1 LSS v1.5 BGS_BRIGHT for 0.02–0.40 and LRG for 0.40–1.00, both in 0.02 slices. ELG adds 1.0–1.6 in 0.1 slices as a far-tail check.
- I reused the source run's DESI catalogues, already cut to the UNIONS footprint, and its 100 jackknife patches. The annulus is 1.5–5 Mpc/h comoving.
- Of the 100 patches, 2–14 hold no lens galaxies, depending on the sample. They fall outside the tomographic footprint; the approximate Hartlap factor still counts 100.
- All ten shells show a clean, single peak where the photo-z puts it.
- Against the unscaled photo-z expectation, χ² ranges from 2.3 to 12.1 on 8–11 dof, and from 5.2 to 16.6 on 10–13 dof for L1–L5.
- The clustering-minus-photo-z mean difference is within ±0.008 in every shell. The largest is shell 9, at −0.007 ± 0.004.

**DESI-matched spectroscopic check** (observed; a biased-selection cross-check, not the n(z)).
- 1,009,459 lens galaxies (11.8%) match a DESI DR1 clustering-catalogue object within 1″. The matched share falls from 21% at low z to 5% in L5.
- In every shell, the NMAD of (z_est − z_spec)/(1 + z_spec) is 0.0047–0.0082. The median offset is below 0.0013, and the outlier rate (|Δz| > 0.15) is 0.03–0.9%.
- The spec-z mean agrees with the photo-z expectation to within 0.002–0.006.
- The matched galaxies are narrower than the photo-z expectation: 11–16% fall outside the L-bin edges, against 16–19%. Brighter galaxies with DESI spectra have better photo-zs, so this does not transfer to the full sample. The clustering measurement, which does transfer, sides with the photo-z expectation.

**Known-answer gate** (observed; `figures/gate.png`).
- I treated the DESI-matched subset of each bin as an unknown sample and compared its clustering n(z) with its own spectra, fitting the amplitude freely.
- Peaks and means agree within 1–1.5σ: L1 0.126 ± 0.017 vs 0.110, L3 0.300 ± 0.008 vs 0.294, L5 0.487 ± 0.009 vs 0.493.
- The gate χ² fails in shells 3, 6 and 9 and in L4 and L5 (up to 43.9 on 13 dof).
- The failures come from a few significantly negative slices far from the peak: −4 to −5, each about 4σ.
- I infer this is specific to the gate. The matched subset is selected by DESI's own fibre assignment and so anti-correlates with other DESI spectra on 4–12 arcmin. Nothing comparable appears in the full-shell n(z). This is an interpretation I have not tested.

**Bias** (observed; `wtheta_fit.json`, `figures/wtheta.png`).
- The w(θ) fits have χ² of 2–12 for 3–9 dof.
- Weighting galaxies per imaging region, so each region's density matches the overlap mean, changes b by less than 2%.
- Fitting with the unscaled photo-z n(z) instead of the clustering-fitted one moves b by 1.5–4% in L1–L5, but by up to 11% in single shells.

## 3. What limits it

1. **The native 0.05 shells are too thin to use as separate bins.**
   With σ_z ≈ 0.010–0.017, 21–39% of each shell's n(z) (clustering) lies outside its edges, so neighbouring shells overlap strongly.
   A thin shell's w(θ) amplitude scales with 1/(n(z) width), so its bias is only as good as its width.
   The clustering constrains width scales only to roughly 0.5–1.5. Pairing shells halves the outside share and the width sensitivity.
   If finer lens bins are wanted later, the per-shell products are all here.
2. **Far tails are poorly constrained by clustering.**
   Beyond the window (more than 0.1 past either edge), the clustering bounds the tail fraction to about ±0.06–0.13 at 1σ (BGS slices below z ≈ 0.1 are noisy).
   The ELG slices at z = 1–1.6 show a coherent pattern: +0.3 ± 0.15 for the low-z bins and −0.3 ± 0.13 for L4/L5.
   It is opposite in sign between low- and high-z lenses, so I read it as magnification of the ELGs by the lenses or as shared imaging systematics, not as real outliers. That reading is inferred, not tested.
   The DESI-matched outlier rate (0.03–0.9%) and the v0.9 README's 0.6% for the clustering sample point to small tails, but neither is a measurement for the full sample.
3. **DR9-north and DR10-south densities differ.**
   Weighted densities differ by −8% to +20% per shell between the regions. Per L bin the differences are +12% (L1), −5.5% (L2) and below 2% beyond (`regions.json`).
   The photo-z quality is the same in both regions: NMAD agrees within 0.0005 and median offsets agree within 0.0015.
   So the shells' edges move slightly between photometric systems; the photo-zs do not get worse.
   Over 465 deg² of DR10-south this is a large-scale density step at the Dec ≈ 32° boundary. Weighting per region removes it; it moves b by less than 2%, but it matters for the clustering data vector. I recommend region-weighted randoms (or galaxies), as in the "matched" variant.
4. **Footprint.** 11% of the tomographic footprint (483 deg²) has no LSx randoms.
   For galaxy–galaxy lensing, sources outside the overlap simply have no lenses. Clustering and lensing use the 4,099 deg² overlap.
5. **Geometry restricts the γ_t pairs** (section 4). L5 is clean only with source bin 4.

## 4. Source side and lensing geometry (collected, not remeasured)

The source bins' clustering n(z) come from `/project/6001537/cdaley/nz-combine/populations/analysis.json`, samples R1–R4: the released tomographic bins.
They are the "alpha 1" fits: a SOM-shaped template, shifted and stretched freely, weighted by clustering alone under a bias-slope prior N(1, 1).
I copied the arrays to `products/nz_sources.npz` (keys `z`, `n[bin]`). The table is in `sources.json`.

| source bin | ⟨z⟩ clustering, α ~ N(1,1) | ⟨z⟩, flat α prior | χ²/dof | release SOM ⟨z⟩ |
|---|---|---|---|---|
| 1 | 0.293 ± 0.014 | 0.301 ± 0.021 | 6.1/14 | 0.293 |
| 2 | 0.428 ± 0.016 | 0.429 ± 0.023 | 11.8/13 | 0.456 |
| 3 | 0.583 ± 0.016 | 0.580 ± 0.023 | 7.0/19 | 0.609 |
| 4 | 0.924 ± 0.017 | 0.925 ± 0.026 | 6.3/20 | 0.916 |

In nz-combine, the bias-evolution systematic is the difference between those two priors.
It moves ⟨z⟩ by at most 0.008 and widens the error by about 50% (0.014–0.017 → 0.021–0.026).

Lens–source pairs: ⟨D_ls/D_s⟩, ⟨Σcrit⁻¹⟩ in 10⁻⁴ pc² M☉⁻¹, and the share of source weight lying in front of the lens.

| lens | source 1 | source 2 | source 3 | source 4 |
|---|---|---|---|---|
| L1 | 0.55, 1.29, 5% | 0.71, 1.71, 0% | 0.78, 1.89, 0% | 0.85, 2.09, 0% |
| L2 | 0.25, 1.03, 24% | 0.47, 1.96, 2% | 0.59, 2.48, 1% | 0.73, 3.08, 0% |
| L3 | 0.09, 0.49, 59% | 0.26, 1.42, 12% | 0.42, 2.35, 4% | 0.61, 3.43, 0% |
| L4 | 0.03, 0.21, 84% | 0.10, 0.69, 37% | 0.27, 1.84, 10% | 0.50, 3.37, 0% |
| L5 | 0.01, 0.11, 93% | 0.03, 0.21, 74% | 0.15, 1.12, 22% | 0.39, 2.99, 0% |

Clean γ_t pairs, with under 10% of sources in front and ⟨D_ls/D_s⟩ ≥ 0.25: L1×{1,2,3,4}, L2×{2,3,4}, L3×{3,4}, L4×{3,4}, L5×{4}.
Borderline pairs, which carry signal but also IA and boost contamination: L2×1, L3×2, L5×3.
The rest carry essentially no signal.
`figures/lens_source.png` shows the same for all ten shells.

## 5. Files

In `/project/6001537/cdaley/3x2pt-first/lens/`:
- `lens_bins.json`: the machine-readable configuration. It holds the recommended bins and all ten shells (edges, counts, densities, ⟨z⟩, widths, tail shares, three bias estimates, DESI-match statistics, γ_t geometry per source bin, n(z) file paths), plus the source-bin table.
- `products/nz_lens_<L1…L5|shell0…9>.npz`: `z_lo, z_hi, z_mid` (0.02 slices to 1.0, then 0.1 to 1.6), `n` (clustering, unit integral in the window), `n_err`, `nb`, `cov_nb` (jackknife), `n_photoz`, `n_photoz_fit`, `desi_matched_hist`, and `z_fine`, `n_photoz_fine`, `n_photoz_fit_fine` on a 0.002 grid.
- `products/nz_sources.npz`: the four source n(z).
- `analysis.json`, `wtheta_fit.json`, `sources.json`, `sample.json`, `regions.json`: full results.
- `figures/`: `sample.png`, `footprint.png`, `nz_shells.png`, `gate.png`, `moments_bias.png`, `wtheta.png`, `lens_source.png`.
- Code: `sample.py` → `xcorr.py` → `analyse.py` → `wtheta.py`, `wfit.py`, `sources.py`, `regions.py`, `mask.py` → `bins.py`, `figures.py`. Configuration is in `lens.yaml`; everything runs through `run.sh` (the 20261024 sp_validation SIF with the wt-nz-combine source on the path).

In `/scratch/cdaley/3x2pt-first/lens/` (bulk, not backed up; `sample.py` rebuilds it (one 16-core job)):
- `lens.npz`: the 8.53M overlap galaxies (targetid, ra, dec, mag_r, z_est, z16, z84, sigma_z_norm, logmass, sm_flag, region, shell, w_sys, w_sel, w, desi_z, desi_tracer).
- `randoms.npz`: the 10.7M LSx randoms in the overlap (ra, dec, region, density). Together these are the lens mask and randoms, ready for clustering and galaxy–galaxy lensing.
- `lens_mask_nside512.fits`: fractional coverage of the overlap (HEALPix RING).
- `xcorr_*.npz` and `wtheta.npz`: the pair-count results.

## 6. What I would ask Calum

1. Make `README.md`, `LSx_v0.92_nz_r2.csv` and `lsx_v092_clustering_example.py` group-readable. Only the three parquet files are readable to the group, so the v0.92 documentation and the shell definition had to be inferred from the data.
2. Confirm the randoms–weights convention: uniform r2 randoms for every shell, with selection carried only by `w = w_sys × w_sel`.
3. Is the 5–20% shell-by-shell density difference between DR9-north and DR10-south expected? Should randoms be weighted per region, or will a later `w_sel` absorb it?
4. Which redshift the v0.92 `z_est` is (zsed v2 + griz, per the parquet metadata). Is the P(z) width (z84 − z16)/2 calibrated? On DESI-matched galaxies it is about 1.5–2× the NMAD scatter.
5. Whether a shell above 0.55 exists or is planned. The DESI LRG reference would support n(z) there, and higher-z lenses would add clean γ_t pairs with source bins 3 and 4.
