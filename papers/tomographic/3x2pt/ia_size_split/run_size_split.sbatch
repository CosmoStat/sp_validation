#!/bin/bash
#SBATCH --job-name=unions-ia-sizesplit
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:55:00
#SBATCH --output=/project/6001537/cmurray/unions_size_split_ia/logs/%x-%j.out
set -eo pipefail

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
SCRIPT_DIR=/project/6001537/cmurray/unions_size_split_ia/sp_validation/papers/tomographic/3x2pt/ia_size_split
LSX_NPZ=/scratch/cmurray/unions_size_split_ia/lsx_lenses.npz

if [ ! -f "$LSX_NPZ" ]; then
  echo "=== Step 1: Preparing LSx v0.92 lenses + randoms on UNIONS footprint ==="
  module load python/3.11 scipy-stack arrow
  python3 "$SCRIPT_DIR/prep_lsx_lenses.py" --out "$LSX_NPZ"
  module purge
else
  echo "=== Step 1: Reusing cached $LSX_NPZ ==="
fi

echo "=== Step 2: Running strictly blinded size-split GGL measurement ==="
/project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/python \
  "$SCRIPT_DIR/measure_size_split_ggl.py" \
  --lenses "$LSX_NPZ" \
  --out-dir /project/6001537/cmurray/unions_size_split_ia/results \
  --npatch 100 \
  --nbins 12 \
  --bin-slop 0.25
