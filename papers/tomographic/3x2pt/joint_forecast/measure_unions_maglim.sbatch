#!/bin/bash
#SBATCH --cpus-per-task=2
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --job-name=umaglim
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/sp_validation-joint-forecast/papers/tomographic/3x2pt/joint_forecast/logs/%x-%j.out
set -euo pipefail
JFDIR=/project/6001537/cmurray/holiday_watershed/sp_validation-joint-forecast/papers/tomographic/3x2pt/joint_forecast
cd /project/6001537/cmurray/zsed_unions/wt && set +u && source env.sh && set -u
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
python -u "$JFDIR/measure_unions_maglim.py"
