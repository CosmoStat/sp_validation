#!/bin/bash
#SBATCH -A def-sfabbro -N 1 --ntasks-per-node=192 -J mock-ens
#SBATCH -o /scratch/cdaley/unions/analyses/mock-ensemble-release/logs/%x-%A_%a.log
# sbatch -t 5:00:00 --array=0-24 ensemble.sbatch 1   (seeds 1-200)
# A seed takes about 4.1 h and is saved only at its end.
# Eight streams per node, each on one 24-core NUMA domain, each measuring n
# seeds one after another: task k covers seeds 8nk+1 .. 8n(k+1). Finished seeds
# are skipped, so a resubmission completes what a time limit cut.
export OMP_NUM_THREADS=24
ROOT=/scratch/cdaley/unions/analyses/mock-ensemble-release
cd /project/def-sfabbro/cdaley/unions/code/wt-painted-tomo/scratch/cdaley/mock_ensemble_release
n=$1
for stream in {0..7}; do
  first=$(((SLURM_ARRAY_TASK_ID * 8 + stream) * n + 1))
  for ((s = first; s < first + n; s++)); do
    tag=$(printf %05d $s)
    [ -e $ROOT/vectors/$tag.npz ] && continue
    numactl --cpunodebind=$stream --preferred=$stream \
      /scratch/cdaley/unions/spv python mock.py $s --threads 24 > $ROOT/logs/seed-$tag.log 2>&1
  done &
done
wait
