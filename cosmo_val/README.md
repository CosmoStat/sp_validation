# cosmo_val/ — cosmology-validation code + config

The side-by-side home for cosmology-validation code and its configuration:
rho/tau statistics, E-/B-mode decomposition, PSF-leakage diagnostics, and the
catalogue-comparison plots that vet a calibrated shear catalogue. Promoted out
of the old `notebooks/` so the code and the config it reads live together.

What belongs here:

- **Validation drivers and config** — the runners and the `*.yaml` catalogue
  configuration they consume, kept next to each other.

What does *not* belong here:

- **Reusable library code** lives in `src/sp_validation/`; import it from here
  rather than copying it.
- **Cosmology inference** (CosmoSIS / CosmoCov) is its sibling, `cosmo_inference/`.
- **The orchestrated, multi-run analysis** lives in `workflow/`, which wraps
  these diagnostics as Snakemake rules and writes products to `results/`.

## The Snakemake suite

`Snakefile` composes the generic rules in `workflow/rules/cosmo_val.smk` into
the full validation suite. Run it from this directory:

```
snakemake cosmo_val_all
```

`config/config.yaml` validates the v1.4 catalogues (non-tomographic). The suite
is not tied to one analysis: point it at another catalogue, such as the
tomographic one, with its own config, `snakemake --configfile <config>`.

### UNIONS v2.0.0 (release tree to blinded tomographic SACC)

`config/v2.0.0.yaml` drives `workflow/Snakefile` from the v2.0.0 release tree
(resolved through the `unions_v2` data root in `config/data_roots.yaml`) to the
blinded tomographic SACC `SP_v2.0.0_tomo.sacc`. Area, $n_{\mathrm{eff}}$,
$\sigma_e$, response and weight column are read from the tree
(`catalogs/calibrated` header or sibling `survey*.json` and `response.json`).

```bash
PYTHONUNBUFFERED=1 COSMO_VAL=$RUN/cosmo_val COSMO_INFERENCE=$RUN/cosmo_inference \
  snakemake --profile workflow/profiles/default -s workflow/Snakefile \
  assemble_sacc_tomo --configfile cosmo_val/config/v2.0.0.yaml \
  --apptainer-args "--cleanenv --bind /home,/project,/scratch" \
  --cores <N>
```

On a full-area run, pass `--set-resources` (or run inside a 700 GiB allocation
with `--resources mem_mb=700000`) to match the full-survey memory footprint
noted in the repository `CLAUDE.md`.
