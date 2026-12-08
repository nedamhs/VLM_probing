#!/bin/bash
# Train linear probes on extracted representations (CPU only, no GPU needed).
#
# Submit from the repo root:
#   sbatch scripts/probe.sbatch                                              # default run
#   sbatch scripts/probe.sbatch outputs/representations/<run> --poolings image_mean
# The first argument is the representations folder; the rest go to src/probe.py.
# Output: <run>/probes/ and logs/probe-<jobid>.out
#
#SBATCH --job-name=probe
#SBATCH --partition=free
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

REP_DIR=${1:-outputs/representations/Qwen3-VL-4B-Instruct_derm_neutral}
shift || true

if [[ ! -f "$REP_DIR/index.csv" ]]; then
    echo "No representations at $(pwd)/$REP_DIR. Submit from the repo that ran extract.py" \
         "(e.g. cd ~/VLM_probing), or pass the folder as the first argument." >&2
    exit 1
fi

ENV_PATH=${ENV_PATH:-$HOME/envs/vlm}
export PYTHONNOUSERSITE=1
# one BLAS thread per worker; joblib already runs one worker per core
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

module load anaconda             # adjust to the version shown by `module avail anaconda`
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_PATH"
# call the env's python by path: on HPC3 the anaconda module's own python can stay
# ahead of the env on PATH even after activation
PYTHON="$ENV_PATH/bin/python"

echo "host=$(hostname)  job=$SLURM_JOB_ID  cpus=$SLURM_CPUS_PER_TASK  start=$(date)"
"$PYTHON" src/probe.py "$REP_DIR" --n-jobs "$SLURM_CPUS_PER_TASK" "$@"
echo "end=$(date)"
