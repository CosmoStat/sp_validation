#!/bin/bash
#SBATCH --job-name=lsx-mag-zsel
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --output=/scratch/cmurray/unions_3x2pt/magnification/logs/%x-%j.out
# Refit six UNIONS-overlap cells with the production L11 bank at kappa = -0.01, 0, +0.01 (lsx_zsel_response.py), then the responses.
# Production code read-only from ~/spherex-allsky (541ceb11); torch from the wheelhouse as in its scripts/zsed_h_B.sbatch.
set -euo pipefail
source ~/spherex-allsky/env.sh >/dev/null
export SPX_HOME=$HOME/spherex-allsky PYTHONPATH=$HOME/spherex-allsky/src:$PYTHONPATH ZM_GRID=n102
pip install --quiet --no-index --no-deps --target "$SLURM_TMPDIR/pt" torch filelock networkx mpmath sympy fsspec
export PYTHONPATH=$SLURM_TMPDIR/pt:$PYTHONPATH OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
D=/scratch/cmurray/unions_3x2pt/magnification; O=$D/zsel; cd $D
[ -f $O/cells.json ] || python -u lsx_zsel_response.py pick $O 6
python -u lsx_zsel_response.py fit $O 0.01
python -u lsx_zsel_response.py analyse $O $D/lsx_zsel_response.json
