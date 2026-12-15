#!/bin/bash
#SBATCH --job-name=fetch-dr1-truth
#SBATCH --array=0-10%4
#SBATCH --time=0:45:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=2
#SBATCH --output=/project/6001537/cmurray/euclid_dr1_sg_validation/logs/%x-%A_%a.out
set -eo pipefail
mkdir -p /project/6001537/cmurray/euclid_dr1_sg_validation/logs
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
source /project/6001537/cmurray/euclid_spherex/lsx_clusters/env.sh
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -u /project/6001537/cmurray/euclid_dr1_sg_validation/scripts/fetch_euclid_dr1_truth.py "$SLURM_ARRAY_TASK_ID"
