#!/bin/bash
#SBATCH --job-name=sharp-exp-dr1
#SBATCH --array=0-2
#SBATCH --time=0:35:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=16
#SBATCH --output=/project/6001537/cmurray/euclid_dr1_sg_validation/logs/%x-%A_%a.out
set -eo pipefail
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

EXPS=(2617273 2617492 2621086)
E=${EXPS[$SLURM_ARRAY_TASK_ID]}

module load StdEnv/2023 apptainer
SIF=/project/def-mjhudson/cdaley/sp/containers/shapepipe-develop-240b37e4.sif
apptainer exec $SIF python /project/6001537/cmurray/euclid_dr1_sg_validation/scripts/analyze_sharp_seeing_exposures_dr1.py "$E"
