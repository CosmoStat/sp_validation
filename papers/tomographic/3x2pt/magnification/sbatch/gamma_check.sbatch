#!/bin/bash
#SBATCH --job-name=lsx-mag-gcheck
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --output=/scratch/cmurray/unions_3x2pt/magnification/logs/%x-%j.out
# gamma weighted and unweighted, overlap and refitted cells (gamma_check.py).
set -euo pipefail
source ~/spherex-allsky/env.sh >/dev/null
D=/scratch/cmurray/unions_3x2pt/magnification; cd $D
python -u gamma_check.py $D/zsel $D/gamma_check.json
