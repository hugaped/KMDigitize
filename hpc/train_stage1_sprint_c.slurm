#!/usr/bin/env bash
# Sprint C Stage 1 (Layout + Major Tick-Spine Detector) training on combined baseline + Sprint C shards.
# Before submitting, ensure baseline py_shard_*.tar are symlinked into data/synth_v3_sprint_c/shards/
# alongside sprint_c_shard_*.tar (e.g., ln -sf /user/work/$USER/KMDigitize/data/synth_v2/shards/*.tar data/synth_v3_sprint_c/shards/).
#SBATCH --job-name=kmdig_s1_sc
#SBATCH --account=aphr041604
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --output=logs/train_s1_sc_%j.out
#SBATCH --error=logs/train_s1_sc_%j.err

set -euo pipefail
mkdir -p logs checkpoints/stage1_sprint_c

module purge
module load languages/python/3.12.3
source "/user/work/${USER}/envs/kmdigitize/bin/activate"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export TORCH_HOME="/user/work/${USER}/cache/torch"
export HF_HOME="/user/work/${USER}/cache/hf"
export TIMM_CACHE_DIR="/user/work/${USER}/cache/timm"
export HF_HUB_OFFLINE=1

echo "Starting Sprint C Stage 1 training on $(hostname)"
nvidia-smi

LOCAL_DATA="${TMPDIR:-/tmp}/kmdig_s1_sc_${SLURM_JOB_ID}"
mkdir -p "${LOCAL_DATA}"
cleanup_scratch() {
    rm -rf "${LOCAL_DATA}" 2>/dev/null || true
}
trap cleanup_scratch EXIT

# Warm-start from prior Stage 1 best.pt if available; otherwise fall back to pretrained yolov8m.pt
MODEL_INIT="weights_pretrained/yolov8m.pt"
if [ -f "checkpoints/stage1/run/weights/best.pt" ]; then
    MODEL_INIT="checkpoints/stage1/run/weights/best.pt"
fi
echo "Stage 1 base weights: ${MODEL_INIT}"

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
    --data-root "/user/work/${USER}/KMDigitize/data/synth_v3_sprint_c/shards" \
    --work-dir "${LOCAL_DATA}" \
    --out-dir "checkpoints/stage1_sprint_c" \
    --model "${MODEL_INIT}" \
    --epochs 30 \
    --img-size 1024 \
    --batch-size 8 \
    --workers "${SLURM_CPUS_PER_TASK}" \
    --resume auto &
PY_PID=$!
wait "${PY_PID}"
