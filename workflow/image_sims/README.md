# Five-Band Image-Simulation Workflow

One Snakemake workflow (`workflow/image_sims/Snakefile`) orchestrates UNIONS
image simulations from forward modeling through measurement to shear bias:

1. **Self-staging (`im_stage`, optional):** `sp_validation.image_sims.stage`
   fetches or builds every input from public releases and the CADC vault into
   `set_dir` (SKiLLS feathers, five-band kit priors, GitHub-release photo-z
   weights, real CFIS tile headers, exposure headers/flags/RMS and PSFEx
   models into `kit/exp/<exp>.npz` and `blocks/<pair>.json`), so the workflow
   runs from an empty directory on a cluster with none of our files.
2. **Forward modeling (`im_generate`, optional):** `sp_validation.image_sims.generate`
   bridges either synthetic five-band scenes (`bg: synthetic`, calling
   `narcissus.images.five_band.draw_five_band_block` with deep
   COSMOS2020+CANDELS counts and five-band colors, Milky Way dust,
   bulge+disk band-dependent morphology, chromatic MegaCam `r` PSF with `g_psf`
   dilution, smooth PSF wings, delivered CFIS `r` exposures with cosmic rays
   and `1/rms²` weights, offline bright stars, `u, g, i, z` donor coadds with
   `lanczos=False` and `HscCoaddPsf.entry_weight`, rotated HSC `g`+`z` PSF
   archives, and simulated Gaia files), real-sky Balrog injection (`bg: real`,
   calling `sp_validation.image_sims.balrog.draw_real_sky_block` to draw
   sheared SKiLLS galaxies onto real CFIS single exposures using real PSFEx
   models and coadd them with SWarp), or real-sky twin injection (`bg: twin`,
   injecting the same sheared galaxies into matched synthetic exposures for
   paired comparisons).
   The YAML can set any option of `draw_five_band_block`; what it leaves out keeps
   Narcissus's default, which is every modeled effect of the real sky switched on.
3. **Measurement (`im_shapepipe`, optional):** invokes ShapePipe `edge`
   (`sp run`) per `(pair, shear)` with current keys (`psf_model: fitted`,
   `exposure_masking: weightmask`, `photometry: {bands, band_dirs, dust_map, photoz_weights}`,
   `hsc_z_dir`, and optional `hsc_g_dir`).
4. **Scoring (`im_mbias`):** invokes `sp_validation.image_sims.score` on the
   finished catalogues with `0.5° × 0.5°` tile clipping, `R_across / (1 + g²)`,
   star masking and bright-star body cut (`MASK_NATIVE & 2 == 0`),
   `NGMIX_SNR_R` cuts where `z` is fitted, delete-one-pair and
   delete-one-5'-cell jackknife errors, global + split (`photoz` [default],
   `magnitude`, `redshift`, `snr`, `depth`) tables, `--matched-only` per-branch
   truth matching for `bg: real`, and optional paired `--against` differences.

## Quick start

Copy a starter config from `workflow/image_sims/examples/`:
- `self_staging.yaml` — zero cluster-specific paths; stages every input from CADC/public sources into an empty directory.
- `real_sky_balrog.yaml` — injects sheared SKiLLS galaxies into real CFIS exposures (`bg: real`), coadds them, runs ShapePipe, and scores matched injected galaxies. Only the injected galaxies are sheared. Real neighbors blended with them are not, and dilute their shear, so *m* lies below that of a sky sheared as a whole: compare it with the same injection into simulated images, not with zero.
- `real_sky_balrog_twin.yaml` — injects the same sheared SKiLLS galaxies into synthetic twin exposures (`bg: twin`) for paired comparison against `real_sky_balrog.yaml`.
- `five_band_candide.yaml` — end-to-end draw → ShapePipe `edge` → `m` on Candide.
- `score_existing_runs.yaml` — score already-measured runs (with optional paired
  `against_run_dir`) without redrawing or re-running ShapePipe.

Dry-run first, then run from the repository root:

```bash
snakemake --profile workflow/profiles/candide -s workflow/image_sims/Snakefile \
    im_mbias -n --configfile my_run.yaml
snakemake --profile workflow/profiles/candide -s workflow/image_sims/Snakefile \
    im_mbias --configfile my_run.yaml
```

## Outputs

`im_mbias` writes three files under `{output_dir}/results/`:
- `m_bias_results.yaml` — structured summary (top-level `m`, `m1`, `m2`, `c1`,
  `c2` with `_err`, `_pair_jk`, `_cell_jk` suffixes, plus nested `pair_jk` and
  `cell_jk` entries inside `response_across`, `galaxies`, `splits`, and
  `against` differences when paired).
- `score.json` — full machine-readable record across weightings and splits.
- `score.txt` — formatted summary table.
