#!/bin/bash
#SBATCH -A def-sfabbro -N 1 --ntasks-per-node=192 -J mock-ens
#SBATCH -o /scratch/cdaley/unions/analyses/mock-ensemble-release/logs/%x-%A_%a.log
# sbatch -t <time> --array=0-9 ensemble.sbatch <seeds per task>
# Task k measures seeds k*n+1 .. (k+1)*n one after another; finished seeds are skipped.
export OMP_NUM_THREADS=192
cd /project/def-sfabbro/cdaley/unions/code/wt-painted-tomo/scratch/cdaley/mock_ensemble_release
n=$1
for ((s = SLURM_ARRAY_TASK_ID * n + 1; s <= (SLURM_ARRAY_TASK_ID + 1) * n; s++)); do
  [ -e "$(printf '/scratch/cdaley/unions/analyses/mock-ensemble-release/vectors/%05d.npz' $s)" ] && continue
  echo "== seed $s"
  /scratch/cdaley/unions/spv python mock.py $s
done
