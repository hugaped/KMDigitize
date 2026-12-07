#!/usr/bin/env bash
# Sprint C Stage 1 (Layout + Major Tick-Spine Detector) fine-tuning on combined baseline + Sprint C shards.
# Before submitting, ensure baseline py_shard_*.tar are symlinked into data/synth_v3_sprint_c/shards/
# alongside sprint_c_shard_*.tar:
#   ln -sf /user/work/$USER/KMDigitize/data/synth_v2/shards/py_shard_*.tar /user/work/$USER/KMDigitize/data/synth_v3_sprint_c/shards/
#SBATCH --job-name=kmdig_s1_sc
#SBATCH --account=aphr041604
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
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

echo "Starting Sprint C Stage 1 fine-tuning on $(hostname)"
nvidia-smi

SHARD_SRC="/user/work/${USER}/KMDigitize/data/synth_v3_sprint_c/shards"
shopt -s nullglob
SC_TARS=("${SHARD_SRC}"/sprint_c_shard_*.tar)
BASE_TARS=("${SHARD_SRC}"/py_shard_*.tar)
if [ "${#SC_TARS[@]}" -eq 0 ]; then
    echo "ERROR: No sprint_c_shard_*.tar found in ${SHARD_SRC}. Run hpc/gen_data_sprint_c.slurm first." >&2
    exit 1
fi
if [ "${#BASE_TARS[@]}" -eq 0 ]; then
    echo "ERROR: No baseline py_shard_*.tar symlinks found in ${SHARD_SRC}." >&2
    echo "Link baseline shards first to prevent catastrophic forgetting:" >&2
    echo "  ln -sf /user/work/\${USER}/KMDigitize/data/synth_v2/shards/py_shard_*.tar ${SHARD_SRC}/" >&2
    exit 1
fi
for f in "${SHARD_SRC}"/*.tar; do
    if [ ! -e "${f}" ]; then
        echo "ERROR: Broken symlink detected in ${SHARD_SRC}: ${f}" >&2
        exit 1
    fi
done
echo "Verified mixed Stage 1 dataset: ${#BASE_TARS[@]} baseline + ${#SC_TARS[@]} Sprint C shards"

SCRATCH_BASE="${TMPDIR:-/tmp}"
FREE_KB=$(df -Pk "${SCRATCH_BASE}" | awk 'NR==2 {print $4}')
MIN_SCRATCH_KB=$((18 * 1024 * 1024))
if [ "${FREE_KB}" -lt "${MIN_SCRATCH_KB}" ]; then
    echo "ERROR: Local scratch ${SCRATCH_BASE} has only ${FREE_KB}KB free (< 18GB needed to unpack 100k YOLO images)." >&2
    exit 1
fi

LOCAL_DATA="${SCRATCH_BASE}/kmdig_s1_sc_${SLURM_JOB_ID}"
mkdir -p "${LOCAL_DATA}"
cleanup_scratch() {
    rm -rf "${LOCAL_DATA}" 2>/dev/null || true
}
trap cleanup_scratch EXIT

# Warm-start from prior Stage 1 best.pt with conservative fine-tuning LR; fallback to yolov8m.pt if absent
MODEL_INIT="weights_pretrained/yolov8m.pt"
EPOCHS=30
FINETUNE_ARGS=()
if [ -f "checkpoints/stage1/run/weights/best.pt" ]; then
    MODEL_INIT="checkpoints/stage1/run/weights/best.pt"
    EPOCHS=20
    FINETUNE_ARGS=(--lr0 2e-3 --cos-lr)
fi
echo "Stage 1 base weights: ${MODEL_INIT} (epochs=${EPOCHS} ${FINETUNE_ARGS[*]:-default-lr})"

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
    --data-root "${SHARD_SRC}" \
    --work-dir "${LOCAL_DATA}" \
    --out-dir "checkpoints/stage1_sprint_c" \
    --model "${MODEL_INIT}" \
    --epochs "${EPOCHS}" \
    ${FINETUNE_ARGS[@]+"${FINETUNE_ARGS[@]}"} \
    --img-size 1024 \
    --batch-size 8 \
    --workers "${SLURM_CPUS_PER_TASK}" \
    --resume auto &
PY_PID=$!
wait "${PY_PID}"
