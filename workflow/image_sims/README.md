# Image-Simulation Workflow

One CI-built container (`ghcr.io/cosmostat/sp_validation`) and one Snakemake
workflow (`workflow/image_sims/Snakefile`) run the full chain from a staged
CFIS field through simulated exposures and SWarp coadds (`unions-twin` from
`UNIONS-WL/MultiBand_ImSim`), ShapePipe (`sp run`), metacalibration
(`sp_validation.response`), and global + per-true-redshift-bin `m(z)`.

> **Using Claude Code?** `.claude/skills/image-sims/SKILL.md` helps Claude map
> plain-English science requests directly to config edits and dry-runs.

## Quick start

1. **Load Apptainer and pull the container once** (from a compute node on
   Alliance clusters like Fir/Nibi):
   `module load apptainer && spv-container pull` (on a feature branch before
   merge, pass `--tag docker://ghcr.io/cosmostat/sp_validation:<branch-tag>`).
2. **Copy a starter config from `workflow/image_sims/examples/`** and set
   `output_dir`, `sims_dir`, and `num` (plus `shapepipe_repo` or export
   `SHAPEPIPE_REPO` / put `sp` on `PATH` for ShapePipe runs):
   - `blended_psfex.yaml` — realistic clustered/blended SKiLLS galaxy positions
     + TRILEGAL stars + spatially varying PSFEx fitted by ShapePipe → `m(z)`.
   - `grid_psfex.yaml` — isolated 10″ lattice with the exact same stars and
     fitted PSFEx treatment (differs from `blended_psfex.yaml` only in
     `galaxy_layout`; switch `decisions.psf_model` to `psfex_stamps_centre`
     on either config for exact CCD-centre PSF without stars or PSF fitting).
   - `existing_blended_zbins.yaml` — Fir-only ~1 min run calibrating existing
     blended catalogues on disk (no generation or ShapePipe compute).
3. **Dry-run, then run** (put target `im_mbias` *before* `--configfile`; use
   `workflow/profiles/{fir,nibi,candide,default}`; run `module load apptainer`
   first on Fir/Nibi):

   ```bash
   module load apptainer   # Alliance clusters (Fir, Nibi)
   snakemake --profile workflow/profiles/nibi -s workflow/image_sims/Snakefile \
       im_mbias -j 8 -n --configfile my_run.yaml
   snakemake --profile workflow/profiles/nibi -s workflow/image_sims/Snakefile \
       im_mbias -j 8 --configfile my_run.yaml
   ```

Science defaults (`layout`, `psf_model`, `weight_table`, and `generate:`
inputs/PSF/magnitude range) resolve from `astra.yaml` (`universe:`) through
`papers/tomographic/catalog/analyses/shear_calibration/options.yaml` (override
via `decisions:` or explicit keys). Operational defaults (`mask_config`,
`des_min_count`, `sp_profile`) live in `workflow/image_sims/config.yaml`.

## Entry points & outputs

- **End-to-end (`generate:` set):** `unions-twin` → `sp run` → `im_calibrate` → `im_mbias`.
- **Pre-built tiles (`sims_dir:` only):** skips `unions-twin` (set `psf_dict:` if `psf_model: fake`).
- **Pre-merged catalogues (`catalogues:` set):** skips ShapePipe and reads HDF5
  (`final_cat_{sim}.hdf5`) or HATS directories directly.

`im_mbias` prints a summary table and writes `{output_dir}/results/m_bias_results.yaml`
(global `m1, m2, c1, c2`, tile-jackknife covariance, provenance, and `z_bins:`
when `z_bin_edges` is set). Constant-shear `m_i` in true-`z` bins is a
true-redshift diagnostic only — it omits photo-`z` scatter and blending
`n_γ(z)` coupling and should not be quoted as photo-`z` tomographic `m`.

## Shared roots & automatic CADC self-staging

On Fir and Nibi, `${unions_imsim}` and `${unions_v2}` in `config/data_roots.yaml`
resolve directly to shared read-only storage (zero copy, zero staging rules).
On machines without a local root (Candide, laptops, fresh clusters), they fall
back to CADC VOSpace (`vos:cfis/weak_lensing/ShapePipe/...`) and Snakemake
stages missing inputs once into `~/.cache/sp_validation/vos/` on the login node
via `localrule`s (needs `~/.ssl/cadcproxy.pem`). Override any root with
`SPV_ROOT_<NAME>`.

To twin a new CFIS field automatically inside the workflow, add a `stage:` block
under `generate:` (`{tiles: [...]}` or `{seed: "253.246", n: 25, manifest: "..."}`),
or run `python -m sp_validation.image_sims.stage` manually on a login node.
