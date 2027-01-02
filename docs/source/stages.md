# Stages

sp_validation turns ShapePipe and PhotoPipe outputs into cosmology in four
stages. Each one hands the next a file, and nothing downstream reaches back
past that file. This page maps the code as it is today and lists where it
does not yet match.

| Stage | Does | Code | Hands on |
|---|---|---|---|
| **Assemble** | Joins ShapePipe outputs, star catalogues, and PhotoPipe photometry into the v2 HATS collection | `scripts/assembly/`, `sp_validation.assembly`, `config/assembly/`, `workflow/rules/assemble.smk` | v2 HATS collection (shapes, PhotoPipe and spec-z extensions and `OBJECT_ID` index), star catalogue |
| **Calibrate** | Selection, metacal response and weights, multiplicative bias from image sims, and the redshift distribution | `workflow/rules/calibrate.smk`, `sample/` (`pipeline.py`, `bins.py`, `compare.py`, `snapshot.py`, `export.py`, `footprint.py`), `config/calibration/sample/`, `scripts/calibration/{calibrate_sample,bin_responses,calibrate_nz,clustering_nz,compare_samples}.py`, `response.py`, `nz/{inputs,calibration,pipeline,ensemble,clustering,modes}.py`, `config/calibration/` (`mask_*.yaml`, `nz/*.yaml`), `workflow/rules/image_sims.smk` | a `cosmo_val/cat_config.yaml` entry: self-contained HATS shear catalogue with header calibration record, PSF and star catalogues, footprint mask, n(z) file and bin column, blind |
| **Validate** | Two-point statistics, PSF systematics, B-mode and other nulls, covariance, all blinded | `src/sp_validation/cosmo_val/`, `cosmo_val/`, `workflow/rules/{cosmo_val,twopoint,covariance,masks}.smk`, `blinding.py`, `sacc_io.py` | `{version}.sacc`: concealed data vector, covariance and n(z) tracers; null-test verdicts |
| **Infer** | Likelihood, priors, sampler | `cosmo_inference/`, `workflow/rules/inference.smk` | chains |

**The calibrate → validate contract is the catalogue entry.** Everything
validation needs about a catalogue is named in its `cat_config.yaml` entry,
and validation reads only what is named there. A calibration that changes
(a new n(z), a new weight) changes the file the entry points to, or adds an
entry; it never changes validation code.

**Mocks run beside the stages.** Lognormal mocks (`sp_validation.mocks`,
`mocks/lightcone.py`, `mocks/painted.py`, `scripts/glass_mock/`,
`workflow/rules/glass_mock.smk`) are registered as
catalogue entries and go through validate exactly as data do. Image
simulations feed calibrate's multiplicative bias.

## Redshifts

The n(z) is calibrated, not validated:

1. **Assemble** gives each shape its PhotoPipe row (`scripts/assembly/`). ShapePipe v2 and the
   `UNIONS.<tile>_ugriz_photoz_ext.cat` PhotoPipe run both number objects with
   Stephen Gwyn's DR6 IDs, so the join is exact on (tile, `NUMBER` = `SeqNr`).
   The spectra PhotoPipe matched to those objects on every tile become the
   collection's spec-z extension, on the same `OBJECT_ID`.
2. **Calibrate** runs the SOM recipe (`config/calibration/nz/v2.yaml`,
   `scripts/calibration/` step 5) on that photometry and the spectra
   PhotoPipe matched to the same objects, and writes the n(z) file, its
   realisations and each row's `TOM_BIN_ID`.
3. **Validate** reads the file through `shear.redshift_path` and the bins
   through `shear.tomo_bin_col`.

## Paths across machines

Configs name data by root, not by machine. `config/data_roots.yaml` lists,
for each root, the directory that holds it on each cluster; a config writes
`${unions_v2}/v2.0.0/nz/nz_tomo.txt`, and `sp_validation.data_roots.load_yaml` replaces
the root with the first of its directories that exists. `SPV_ROOT_<NAME>`
points a root at a copy the file doesn't list. A root found nowhere stays
written as `${name}`, so the path fails when opened and names what is missing.
Every loader of `cosmo_val/cat_config.yaml` (cosmo_val, the workflow,
`blinding.py`, the dashboard) goes through `load_yaml`, so an entry runs
wherever its roots resolve. A root's directories share one relative layout.

## Where the code does not match yet

- **ShapePipe v1 lives on the `v1-final` tag.** All v2 stages (collection,
  calibrated sample, image simulations, validate and infer) are workflow rules,
  and all catalogue entries name data roots in `config/data_roots.yaml`.
