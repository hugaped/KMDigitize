#!/usr/bin/env bash
#SBATCH --job-name=kmdig_s1
#SBATCH --account=aphr041604
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=22G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --output=logs/train_s1_%j.out
#SBATCH --error=logs/train_s1_%j.err

set -euo pipefail
mkdir -p logs checkpoints/stage1

module purge
module load languages/python/3.12.3
source "/user/work/${USER}/envs/kmdigitize/bin/activate"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export TORCH_HOME="/user/work/${USER}/cache/torch"
export HF_HOME="/user/work/${USER}/cache/hf"
export TIMM_CACHE_DIR="/user/work/${USER}/cache/timm"
export HF_HUB_OFFLINE=1

echo "Starting Stage 1 (Layout & Major Tick-Spine Detector) on $(hostname)"
nvidia-smi

# Unpack YOLO dataset from .tar shards onto fast node-local scratch ($TMPDIR) and always clean up on exit
LOCAL_DATA="${TMPDIR:-/tmp}/kmdig_s1_${SLURM_JOB_ID}"
mkdir -p "${LOCAL_DATA}"
cleanup_scratch() {
    rm -rf "${LOCAL_DATA}" 2>/dev/null || true
}
trap cleanup_scratch EXIT

# Forward SLURM --signal=B:USR1@300 cleanly to the Python training process!
PY_PID=""
_forward_usr1() {
    echo "[SLURM trap] Forwarding SIGUSR1 to Python PID ${PY_PID}..."
    if [ -n "${PY_PID}" ]; then
        kill -USR1 "${PY_PID}" 2>/dev/null || true
        wait "${PY_PID}"
        exit $?
    fi
}
trap _forward_usr1 USR1

python -m kmdigitize.ml.stage1_layout.train \
    --data-root "/user/work/${USER}/KMDigitize/data/synth_v2/shards" \
    --work-dir "${LOCAL_DATA}" \
    --out-dir "checkpoints/stage1" \
    --model "weights_pretrained/yolov8m.pt" \
    --epochs 40 \
    --img-size 1024 \
    --batch-size 8 \
    --workers "${SLURM_CPUS_PER_TASK}" \
    --resume auto &
PY_PID=$!
wait "${PY_PID}"
