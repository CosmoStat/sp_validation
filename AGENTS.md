# sp_validation

`sp_validation` validates weak-lensing galaxy and star shape catalogues produced by ShapePipe: shear calibration (metacalibration and PSF leakage), post-processing, cosmology validation (rho/tau statistics, E-/B-modes), and two-point cosmology inference. See `docs/source/repository_structure.rst` for package layout and `workflow/README.md` / `cosmo_inference/README.md` for workflow guides.

## Working here

- **Fast into `edge`, slow into `develop`:** `edge` is the leading development branch — fold verified work straight into `edge` once tests pass, with no PR or human review. `develop` is the Cail-reviewed stable branch; open a PR against `develop` when a feature is settled and ready for human review. Redesign what you touch into the cleanest shape rather than stapling onto an old design.
- **The repository holds the library and its workflows, not a PR's evidence.** One-off comparisons, reference outputs, validation figures, and ad-hoc analysis scripts belong in PR descriptions (figures in a public gist), not committed as scripts or test data. Tests are self-contained known-answer checks; data is committed only as part of an official workflow.
- **Every B-mode figure of a catalogue or sample is one of the B-modes paper's five**, drawn by `papers/non_tomographic/bmodes/scripts/compare_b_modes.py` from measured data with error bars; don't design others.

## ASTRA and Lightcone

Lightcone (`lc`) makes every result of the two tomographic papers; `docs/source/lightcone.md` says how to run it. Snakemake runs ShapePipe, the image simulations and the sets of mocks. Three ASTRA 0.1 specs describe the papers:

- `astra.yaml` (root): shared library decisions (fiducial cosmology, blinding), and universes (no direct outputs).
- `papers/tomographic/catalog/astra.yaml`: the catalogue paper's analysis, from ShapePipe's run to the release and cosmic-shear data vectors/plots.
- `papers/tomographic/3x2pt/astra.yaml`: the 3×2pt paper's analysis.

ShapePipe's own `astra.yaml` (`CosmoStat/shapepipe`) records the decisions of shape measurement; a run is read from disk, and `papers/tomographic/catalog/options.yaml` names the ShapePipe commit that made it.

Rules:
- Whatever turns into a product, plot, or number belongs to a paper's analysis directory; shared library/config decisions belong in the root `astra.yaml`.
- Build analysis stages (including `n(z)` generation) as outputs with `lc` recipes calling package entry points (`python -m sp_validation.<module>`) shared with the Snakemake rules. Large delivered products record a manifest (`sp_validation.fetch` / `fetch.product`); directory products use `format: tar` (`sp_validation.bundle`). Option settings live in sibling `options.yaml` files (`sp_validation.astra_options` and `workflow/common.py` `apply_astra`).

## Blinded catalogues

Each `cosmo_val/cat_config.yaml` entry declares `blind: none` or a blind name.
- For any entry with `blind: <name>`, cosmological signal ($\xi_\pm$, $C_\ell$, or any cosmological statistic) leaves the measuring function only concealed: compute and call `sacc_io.save(..., blind=...)` inside that function and return the saved result, as `CosmologyValidation` and the workflow do. Never measure from the file and retain raw values.
- Never set `blind: none` to get a run through.
- Never print, paste, or commit a `.blind.json`.

## Container usage

Nothing is hand-built. CI publishes `ghcr.io/cosmostat/sp_validation:<branch>` on every push; manage the local copy at `~/.cache/sp_validation/sp_validation.sif` with `spv-container`:

```bash
spv-container pull            # fetch :develop (run from a compute node)
spv-container status          # show active layer and freshness
spv-container exec <command>  # run a command inside the container
```

For an ad-hoc package mid-analysis, run `spv-container sandbox` then `spv-container exec --writable pip install <pkg>` (the sandbox takes precedence over the SIF). Snakemake rules execute inside the image (`--profile workflow/profiles/candide` on clusters, `workflow/profiles/default -j N` elsewhere), importing `sp_validation` from the **launched checkout**, not the image.

## Development and verification

Tests live in `src/sp_validation/tests/` and import the full scientific stack, so run them inside the container (see `.claude/skills/verify/SKILL.md`):

```bash
pytest                                                     # full suite (coverage on by default)
pytest -m "not slow"                                       # skip slow tests
pytest src/sp_validation/tests/test_cosmo_val.py::test_fn  # single test
uvx --prerelease allow astra-tools@0.3.0rc5 validate --verify-evidence
ruff check                                                 # lint check (ruff check --fix to autofix)
```

Decision-record tests (`test_catalogue_match.py`, `test_nz_record.py`, `test_sample_record.py`) check `@sc [decision:...]` tags and `Values:` pins against the specs; run `pytest -m "not slow"` inside the container after editing or moving them.

Cosmology inference runs through Snakemake from the repo root (see `cosmo_inference/README.md`):
```bash
snakemake --profile workflow/profiles/candide -s workflow/Snakefile \
    inference_fiducial --configfile <run config>
```

**CI lint-autofix caveat:** on a same-repo PR, the lint gate pushes `ruff` fixes back to the branch with `GITHUB_TOKEN`. That bot commit does not trigger the `push`-based Docker build/test run, and `pull_request` workflows triggered under `github-actions[bot]` wait in `action_required` until approved (`gh api -X POST repos/CosmoStat/sp_validation/actions/runs/<id>/approve`). Read image build/test status from the parent commit (`gh run list --branch <b>`) and pull before pushing again.

For a local `uv` dev environment outside the container: `uv pip install -e '.[develop]'` (test + docs) or `uv pip install -e '.[test]'`.

## Traps

- **Full-area v2 RAM footprint (~170M galaxies):** several stages exceed default Snakemake rule memory requests — $\xi_\pm$ with 100 jackknife patches needs >128 GB, analytic $\tau$ covariance (`CovTauTh`) needs >187 GB, and integration-grid pair counts need ~121 GB. Size Slurm allocations and `--resources` accordingly before launching.
- **`_leak_corr` catalogues are not automatically cleaner:** verify that the object-wise correction lowers the target $\tau$ statistics before adopting it as fiducial (on v2 it raises $\tau_0$).
