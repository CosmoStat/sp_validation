#!/bin/bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --job-name=joint3x2pt
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/sp_validation-joint-forecast/papers/tomographic/3x2pt/joint_forecast/logs/%x-%j.out
set -eo pipefail

WORKDIR=/project/6001537/cmurray/holiday_watershed/sp_validation-joint-forecast
JFDIR=${WORKDIR}/papers/tomographic/3x2pt/joint_forecast
mkdir -p "${JFDIR}/logs" "${JFDIR}/results"

echo "=== Stage 0: Precompute exact CAMB neutrino density table ($(date)) ==="
source /project/6001537/cmurray/des_y6_redo/likelihood/env/modules.sh
source "${VENV}/bin/activate"
python - <<'PY'
import camb, numpy as np
pars = camb.CAMBparams()
pars.set_cosmology(H0=70.0, ombh2=0.05*0.49, omch2=0.25*0.49, mnu=0.06, num_massive_neutrinos=1, omk=0.0)
res = camb.get_background(pars)
# Match cloelib.cosmology.cosmopower_jax_traced LN_A_MIN=-9.0, N_LN_A=4097
a = np.exp(np.linspace(-9.0, 0.0, 4097))
d = res.get_background_densities(a, vars=["photon", "neutrino", "nu"])
scale = 3.0 * (100.0 / 299792.458) ** 2
omega_r = float((d["photon"][-1] + d["neutrino"][-1]) / scale)
nu_table = np.asarray(d["nu"], dtype=float) / scale
np.savez(
    "/project/6001537/cmurray/holiday_watershed/sp_validation-joint-forecast/papers/tomographic/3x2pt/joint_forecast/results/camb_density_table.npz",
    omega_r=omega_r, nu_table=nu_table,
)
print(f"Saved camb_density_table.npz: omega_r={omega_r:.6e}, nu(a=1)={nu_table[-1]:.6e}")
PY
deactivate
module purge

echo "=== Stage 1: CLOE-JAX LCDM & Systematics Forecasts ($(date)) ==="
module load StdEnv/2023 python/3.12
source ~/venvs/cloejax/bin/activate
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=${SLURM_CPUS_PER_TASK:-4}"
export PYTHONPATH="${WORKDIR}/src:${JFDIR}"
python -P "${JFDIR}/run_forecasts.py"

echo "=== Stage 2: CAMB w0-wa Extension ($(date)) ==="
deactivate
module purge
source /project/6001537/cmurray/des_y6_redo/likelihood/env/modules.sh
source "${VENV}/bin/activate"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export PYTHONPATH="${JFDIR}"
python -P "${JFDIR}/camb_w0wa_derivs.py"

echo "=== Complete ($(date)) ==="
