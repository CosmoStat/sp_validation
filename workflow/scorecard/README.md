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
  α, and the corrected α; COSEBIs B_n, pure-mode ξ_B and pseudo-Cℓ BB.
  `measure()` reads no files, so mock twins call the same function.
- **Score** (`scorecard.score`): both measurements, each catalogue's record,
  and the paired view of matched galaxies (Δα, its star-side correction, the
  amplitude of new shear on old, the response ratio), per sample. Where the
  HSC-z pilot measured z-band shapes of the same galaxies (config `hscz`),
  `Δg = g_r − g_z` regressed on both bands' PSF ellipticities gives α_r and
  α_z for each catalogue (`scorecard.hscz`); α_z is a control that should
  agree between the two.

**Blinding.** No galaxy E-mode statistic leaves `measure`: ξ± are formed only
to derive B-mode statistics, COSEBIs E_n and pseudo-Cℓ EE are dropped, and
ξ_sys/ξ₊ divides by *theory* ξ₊. `measure.assert_blind` checks every output.

**Reading a patch.** The τ fit uses θ ≤ 120′ and raises the eigenvalues of
V0's correlation matrix to 10⁻³ (`measure.TAU_FIT`, recorded as each sample's
`leakage.fit`; the headline flags a pair fitted with different settings). On
one ~50 deg² patch the semi-analytic V0 overstates the τ variance at θ ≳ 30′
and carries near-null modes that can drive χ² far above dof (leak-p182 bin 1);
the mock-twin ensemble decides whether the fit's σ_α is calibrated. Pure-mode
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
`n` tiles, and results land as `<stack>@<n>-*`. The kit's
`collected/<stack>/<patch>/manifest.json` names the tiles not yet complete:

```bash
python3 -c "import json,sys; m=json.load(open(sys.argv[1])); t=open(sys.argv[2]).read().split(); \
  print('\n'.join(x for x in t if x not in set(m['tiles_missing'])))" manifest.json tiles.txt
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
