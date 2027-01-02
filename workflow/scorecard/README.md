# Patch scorecards

A stack of ShapePipe changes is judged patch by patch: its run of a patch of
real sky is calibrated the way the release is, the release is cut to the same
tiles, and both go through one blind measurement, side by side
(`sp_validation.scorecard`, rules in `workflow/rules/scorecard.smk`).

```
tiles.txt ──► release cut to the patch ─┐
          └─► stack's products, calibrated ─┤─► measure (each) ─► score + figures
```

- **Catalogues** (`scorecard.catalogues`). `new` selects a stack's
  `final_cat-<tile>.hdf5` with the release's own `config_mask.yaml`, its size
  cut replaced by the stack's (`T/T_PSF > 0.4`) and without the run-1
  broken-PSF CCD list, fits a patch-wide DES weight table and the joint
  (FusionFilter) response with `sp_validation.response`, and assigns
  tomographic bins with the release's SOM model from DR6 photometry by
  `OBJECT_ID`. Its stars are the reserve stars of `full_starcat*.hdf5`, its
  per-CCD PSF summary `psf_headers.json`. `old` cuts the release's
  `calibrated` and `stars` catalogues and record to the tiles. A galaxy belongs
  to the tile whose unique area holds it, so a tile list is the same sky on
  both sides.
- **Measure** (`scorecard.measure`), per sample (all galaxies, bins 1–4):
  n_eff, σ_e, information and mean shear; PSF-star residuals and ρ₀–₅; the τ₀,₂,₅
  fit of α, β, η (generalised least squares) and ξ_sys/ξ₊; the one-point
  leakage slope, the star-side slopes `s_de|p`, `s_q|p` that separate it from
  α, and the corrected α; single-epoch intra-CCD power (stacks), also split by
  galaxy S/N and exposure seeing. `measure()` reads no files, so mock twins
  call the same function.
- **B modes** (`measure --parts bmodes`, into `bmodes.json` beside
  `measured.json`, so neither remeasures the other), at all scales:
  COSEBIs B₁–₆ on 1–250′ and on 1–12, 1–20 and 83–250′; pure-mode
  ξ_B± in six 0.4-dex bins from 1′ (with v2.0.1's survey-wide signal bins,
  ξ_B+ 1–2.5′ and ξ_B− 6.3–15.8′, named under `signal_bins`) and in twelve
  finer bins with their covariance; pseudo-Cℓ BB and EB (NaMaster catalogue
  fields, shot noise subtracted, noise-only errors from 20 rotations) in
  bandpowers whose unions are the bands of v2.0.1's B-mode budget
  (`measure.CL_BANDS`: 300–1000, 1000–1500, 1500–2048, 2048–2700, 2700–4096,
  plus composite bands 1000–2048 and 1000–4096).
- **Score** (`scorecard.score`): both measurements, each catalogue's record,
  and the paired view of matched galaxies (Δα, its star-side correction, the
  amplitude of new shear on old, the response ratio, the B modes of
  ξ_new − ξ_old), per sample; for all galaxies also the paired pseudo-Cℓ
  BB (`measure.paired_pseudo_cl`): C^BB(new) − C^BB(old) and C^BB of the
  field new − old, with errors from rotating both catalogues by the same
  angles, so shared shape noise cancels. Where the HSC-z pilot measured
  z-band shapes of the same galaxies (config `hscz`), `Δg = g_r − g_z`
  regressed on both bands' PSF ellipticities gives α_r and α_z for each
  catalogue (`scorecard.hscz`; α_z is a control that should agree between
  the two), and Δg, which carries no shear and no shape noise, gives
  MegaCam's own B modes: pseudo-Cℓ BB of Δg and its intra-CCD polynomial
  power in MegaCam chip coordinates, old, new and old − new.
- **Combine** (`scorecard.combine`): B modes of independent patches
  combined (COSEBIs by inverse covariance, ξ_B bins and Cℓ bands by inverse
  variance), from scorecards or `bmodes.json` files; the two-point verdict
  exists only in the union of patches.

**Blinding.** No galaxy E-mode statistic leaves `measure`: ξ± are formed only
to derive B-mode statistics, COSEBIs E_n and pseudo-Cℓ EE are dropped, and
ξ_sys/ξ₊ divides by *theory* ξ₊. `measure.assert_blind` checks every output.

**Reading a patch.** The τ fit uses θ ≤ 120′ (`measure.TAU_FIT`, recorded as
each sample's `leakage.fit`; the headline flags a pair fitted with different
settings): beyond that on one ~50 deg² patch the semi-analytic V0 is not
trustworthy, and within it the quoted σ_α matches the mock-twin scatter to
0–25% (hscz72). PTEs of α still come from the twin ensemble. Pure-mode
ξ_B and pseudo-Cℓ BB PTEs are overdispersed at patch scale; read those
against the mock twins of the same patch. COSEBIs stand on their own errors.
The leakage verdict rests on the one-point α and on the paired Δα.

## Running on Fir

`config.yaml` here is the v2.1.0-edge campaign: patch tile lists and results
in the campaign's pando fibers (`unions/v2-1-0-run/patches/<patch>/`),
catalogues and measurements under `/scratch/cdaley/v2-1-0-edge/calibrated/`.
Add a `<stack>/<patch>` to `score:` (and the stack to `stacks:`) and run one
driver job; the Fir profile runs every rule on the job's node. The Fir image
predates `shear_psf_leakage`'s sky-matched star weights, so its `edge`
checkout goes on the containers' path:

```bash
U=/project/rrg-kyi/cdaley/unions
sbatch -A rrg-kyi_cpu -c 16 --mem=96G -t 4:00:00 --wrap \
  "module load apptainer; cd $PWD; \
   export APPTAINERENV_PYTHONPATH=$U/code/wt-spl-edge:$U/code/cs_util; \
   snakemake --profile workflow/profiles/fir -s workflow/scorecard/Snakefile \
   -j 16 --resources mem_mb=90000"
```

**Partial patches.** A patch whose shards are still arriving is scored on the
tiles collected so far: write them to `tiles@<n>.txt` beside the patch's
`tiles.txt` and score `<stack>/<patch>@<n>`. The release is cut to the same
`n` tiles, and results land as `<stack>@<n>-*`. The kit collects whole
shards, each with its `tiles.txt`:

```bash
cat collected/<stack>/<patch>/shard_*/tiles.txt | sort -u > tiles@<n>.txt
```

**Other baselines.** `baselines:` names further releases (v2.0.0, which keeps
the broken-PSF CCDs that v2.0.1 cuts), cut and measured like the release. Score
`<new>-vs-<old>/<patch>`, where `<new>` is a stack or a release, for any
pair: `stack-1-vs-v2.0.0/badccd-p317`, `v2.0.1-vs-v2.0.0/badccd-p317`.

**Listed CCDs.** With `ccd_stars:` (v2.0.0's star catalogue, which keeps every
CCD) each scorecard counts the CCD-exposures of
`config/calibration/psf_ccds_run1.csv` on the patch's tiles, by reason, and how
many of them the new catalogue declines: a stack's PSF gate
(`psf_gate.json`), or a release's own cut list. Results land as
`<stack>-scorecard.json`, `<stack>-{leakage,bmodes,rho-tau,stars,info}.png`
and `<stack>-headline.md` in the patch's fiber.

## Mock twins (Rorqual)

A patch's twins are its own catalogue with the shear replaced: real positions,
weights, PSF columns, bins and |e|, each shape turned to a random angle and a
GLASS shear composed onto it (`sp_validation.mocks.twins`). They are pure E
and carry no leakage, so measuring them with the same `measure()` call
(`sp_validation.scorecard.twins`, rules in `workflow/rules/twins.smk`) gives
the scatter of every statistic on that sky. A `twins:` block in the config
turns the rules on; `<cat>-twins.json` beside the scorecard holds the null
PTE distributions, twin σ against quoted σ, the τ-fit α's bias and coverage
(and, with the `alpha`/`bmode` variants, its response to injected α and the
recovered B), and the data's empirical PTEs: the fraction of clean twins
with a χ² at least the data's.

```
release nz ─► GLASS sky (×skies) ─► paint on <cat>/<patch> (×placements) ─► measure (chunks) ─► ensemble
```

`workflow/profiles/rorqual/` runs each rule as its own Slurm job; its
`scorecard.yaml` names the patches, and the header of its `config.yaml`
shows the launch. Patch catalogues and their `measured.json` are built on
Fir and copied into the Rorqual `work` directory under the same
`<cat>/<patch>/` layout.
