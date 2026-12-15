#!/bin/bash
#SBATCH --job-name=hzu_gpu
#SBATCH --output=/project/6001537/cmurray/highz_frostz_unwise/logs/%x_%A_%a.out
set -euo pipefail
source /project/6001537/cmurray/zsed_unions/wt/env.sh >/dev/null
pip install --quiet --no-index --no-deps --target "$SLURM_TMPDIR/pt" torch filelock networkx mpmath sympy fsspec
export PYTHONPATH=/project/6001537/cmurray/highz_frostz_unwise/code:$SLURM_TMPDIR/pt:${PYTHONPATH:-}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
cmd=()
for x in "$@" --; do
    if [[ "$x" == "--" ]]; then
        echo "== ${cmd[*]}"
        python3 -u "${cmd[@]}"
        cmd=()
    else
        cmd+=("$x")
    fi
done
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader || true
