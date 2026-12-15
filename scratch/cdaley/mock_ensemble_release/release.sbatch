#!/bin/bash
#SBATCH -A def-sfabbro -N 1 --ntasks-per-node=192 -J mock-release
#SBATCH -o /scratch/cdaley/unions/analyses/mock-ensemble-release/logs/%x-%j.log
# sbatch [-p debug] -t <time> release.sbatch <script.py> [args...]
export OMP_NUM_THREADS=192
cd /project/def-sfabbro/cdaley/unions/code/wt-painted-tomo/scratch/cdaley/mock_ensemble_release
/scratch/cdaley/unions/spv python "$@"
