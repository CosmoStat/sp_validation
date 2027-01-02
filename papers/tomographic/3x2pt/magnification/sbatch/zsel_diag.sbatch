#!/bin/bash
#SBATCH --job-name=lsx-mag-zdiag
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --output=/scratch/cmurray/unions_3x2pt/magnification/logs/%x-%j.out
# gamma and per-galaxy eta on the refitted rows, and the per-cell spread of the sigma-cut response (zsel_diag.py).
set -euo pipefail
source ~/spherex-allsky/env.sh >/dev/null
D=/scratch/cmurray/unions_3x2pt/magnification; cd $D
python -u zsel_diag.py $D/zsel $D/zsel_diag.json
