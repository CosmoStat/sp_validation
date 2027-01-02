# Project Notes for Claude

UNIONS × SPHEREx 4,900 deg² **3×2pt Fisher forecast**. The question: with SPHEREx
supplying precise lens-sample redshifts, what cosmology constraints (S₈, Ω_m, w₀, wₐ)
can a UNIONS 3×2pt analysis reach? It is an ASTRA / `lightcone-cli` project.

## Architecture — config-driven

One **YAML config == one forecast**. A config fixes the cosmology, the source and
lens tomographic n(z) (by reference to committed tables), which 2pt probes and which
systematics are switched on, the scale cuts, and the external prior.

```
configs/*.yaml          # forecast configs (fiducial, no_systematics, …, smoke)
data/nz/*.json          # committed tomographic n(z) tables (source + lens)
data/external/*.json    # vendored SPHEREx lens-calibration n(z) (provenance)
src/config.py           # config schema + loader   (stdlib + pyyaml, runnable anywhere)
src/nz.py               # n(z) table loader        (stdlib, runnable anywhere)
src/forecast.py         # pyccl angular Cls + Gaussian covariance + Fisher core (harmonic)
src/realspace.py        # real-space (xi_pm, gamma_t, w) Fisher via Hankel transform of forecast.py's Cls
src/main.py             # CLI: --config <yaml> --out <dir> [--realspace]
scripts/build_nz.py     # regenerate data/nz/ from DES-Y6 shape + vendored SPHEREx n(z)
scripts/build_wiki_data.py  # regenerate documentation/assets/wiki_data.js
documentation/wiki.html # self-contained interactive wiki (Plotly)
```

### n(z)
- **Lens**: SPHEREx-calibrated UNIONS r<20.5 sample, true n(z) per z_est bin measured
  vs DESI BGS_ANY (z≲0.5, 4 or 6 bins). Vendored from the SPHEREx project under
  `data/external/`, reformatted by `scripts/build_nz.py`.
- **Source**: UNIONS weak-lensing sources, n_eff=4.96, σ_e=0.27; four DES-Y6-shaped
  bins with the z-axis rescaled to the UNIONS source mean z≈0.65.

## Running

The science stack (numpy/scipy/pyccl) is **not** on the login node. Use the base
intelpython conda env, and run on a compute node (login node is for editing only):

```bash
SCI=/softs/intelpython/intelpython3-2025.0.0_71/bin/python   # has pyccl 3.2
srun --ntasks=1 --cpus-per-task=4 --time=00:30:00 --mem=12G \
  env PYTHONPATH=src $SCI src/main.py --config configs/fiducial.yaml --out results/baseline/fiducial
# or all configs:
sbatch scripts/run_forecasts.sbatch
```

`config.py`, `nz.py`, `build_nz.py`, `build_wiki_data.py` are pure-stdlib (+pyyaml)
and run with the repo `.venv` (the lightcone-cli venv) — use these to validate
configs/data without the science env. Each forecast writes `forecast.json`,
`summary.md`, and `tomography_setup.png` to its `--out` dir.

## Regenerating the wiki after a run
```bash
python3 scripts/build_wiki_data.py    # reads data/nz/ + results/baseline/*/forecast.json + data/data_vectors.json
```

The wiki's "Data vectors" page (Fig 4) needs `data/data_vectors.json` — the fiducial
3×2pt C_ell per bin pair plus per-pair scale cuts for the comparison forecasts. It is
the one wiki input that needs the science stack, so it is regenerated on a compute node
and committed (like wiki_data.js); `build_wiki_data.py` folds it in if present:
```bash
srun ... env PYTHONPATH=src $SCI scripts/build_data_vectors.py   # writes data/data_vectors.json
```

## Note on astra.yaml
`astra.yaml` still describes the **legacy parametric 100-scenario grid** (the
pre-refactor design). The live interface is the config-driven one above; reconciling
the ASTRA spec/recipes to the config model is a pending follow-up.
```
lc status / lc verify    # operate on the legacy astra.yaml spec
```
