#!/bin/bash
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=48
#SBATCH --mem=150G
#SBATCH --job-name=lsx3d-dc
#SBATCH --output=/scratch/cmurray/unions_3x2pt/lsx3d/logs/%x-%j.out
source ~/spherex-allsky/env.sh >/dev/null
export OMP_NUM_THREADS=1 PYTHONPATH=/scratch/cmurray/spherex-allsky/lsx3d_2026-11-28/wt/src:$PYTHONPATH SPX_HOME=/scratch/cmurray/spherex-allsky/lsx3d_2026-11-28/wt
cd /scratch/cmurray/unions_3x2pt/lsx3d
python rsd_correction.py ${OUT:-dc.npz} 48
