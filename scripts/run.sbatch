#!/bin/bash
# Run any GPU step of the project on UCI HPC3.
#
# Submit from the repo root; the first argument is the script, the rest go to it:
#   sbatch scripts/run.sbatch src/zero_shot.py --split test
#   sbatch scripts/run.sbatch src/zero_shot.py --split valid --limit 20
#   sbatch scripts/run.sbatch src/extract.py --prompt neutral
#
# free-gpu needs no GPU allocation, but jobs can be preempted. zero_shot.py
# resumes where it stopped; extract.py restarts from scratch (it takes minutes).
# To use a paid GPU allocation instead:
#   sbatch --partition=gpu --account=<LAB>_LAB_GPU scripts/run.sbatch src/zero_shot.py
# Override the time limit with e.g. `sbatch --time=08:00:00 ...`.
# GPU is pinned to A30 (bf16) so every experiment uses the same precision.
#
#SBATCH --job-name=qwen3vl
#SBATCH --partition=free-gpu
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "usage: sbatch scripts/run.sbatch <script.py> [args...]" >&2
    exit 1
fi

ENV_PATH=${ENV_PATH:-$HOME/envs/vlm}
export HF_HOME=${HF_HOME:-/pub/$USER/vlm_probing/hf_cache}
export HF_HUB_OFFLINE=1          # weights must already be downloaded on a login node
export TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1        # ignore stray `pip install --user` packages in ~/.local

module load anaconda             # adjust to the version shown by `module avail anaconda`
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_PATH"
# call the env's python by path: on HPC3 the anaconda module's own python can stay
# ahead of the env on PATH even after activation
PYTHON="$ENV_PATH/bin/python"

echo "host=$(hostname)  job=$SLURM_JOB_ID  start=$(date)  cmd=python $*"
nvidia-smi --query-gpu=name,memory.total --format=csv
"$PYTHON" -c "import sys, torch, transformers; print(sys.executable, sys.version.split()[0], 'torch', torch.__version__, 'transformers', transformers.__version__)"

"$PYTHON" "$@"

echo "end=$(date)"
