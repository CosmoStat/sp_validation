# Running Lightcone (`lc`) on Fir

Results produced by `lc` are git commits, so run in a dedicated clone rather than on `develop`:

```bash
export UNIONS_ROOT=/path/to/your/unions/workspace
git clone git@github.com:CosmoStat/sp_validation.git "$UNIONS_ROOT/analyses/sp_validation-lc"
cd "$UNIONS_ROOT/analyses/sp_validation-lc" && git switch -c lc/v2_0_0
lc init    # commit what it creates; see the caveats below for cluster runs
```

- **CLI:** install the `daley/read-roots` branch of `LightconeResearch/lightcone-cli` into a local venv (`$UNIONS_ROOT/code/lightcone-cli-readroots/.venv/bin`) so recipes can read survey data roots named in `LC_READ_ROOTS`.
- **Container image:** compute clusters without local image builds reuse an existing Apptainer archive whose `[tool.lightcone.image]` matches this repository: register the image with `git annex setkey <key> <hardlink>` and `git annex fromkey --force <key> .datalad/environments/<env-id>/image`, add the matching `datalad.containers.<tag>` entry in `.datalad/config`, and hardlink the SIF into `.lightcone/images/`.
- **Local caveats:** `lc` refuses a `url:` sub-analysis (drop the remote ShapePipe pin in the run clone) and the Snakemake `results/` ignore lines (`lc init` reports them).
- **Slurm execution:** run inside a single Slurm allocation, never on a login node; `lc`'s local cluster takes the job's CPUs and memory:

```bash
#SBATCH --account=<account> --cpus-per-task=32 --mem=64G --time=12:00:00
module load apptainer/1.4.5
export PATH="$UNIONS_ROOT/code/lightcone-cli-readroots/.venv/bin:$PATH"
export LC_READ_ROOTS="$UNIONS_ROOT/data:/path/to/shared/unions/data"
export LC_COMPUTE_CONFIG="$SLURM_TMPDIR/compute.yaml"
echo "offers: []" > "$LC_COMPUTE_CONFIG"
mkdir -m 700 "$SLURM_TMPDIR/tmp"
export TMPDIR="$SLURM_TMPDIR/tmp"

cd "$UNIONS_ROOT/analyses/sp_validation-lc"
lc compute launch --name node --wait
lc materialize node <target ...>    # e.g. catalog.data_vectors.xi_tomo
lc compute down node
```

Each run builds its own environment from `uv.lock` (~6 minutes). Check target status with `lc status`.
