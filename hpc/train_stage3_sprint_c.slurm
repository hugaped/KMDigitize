#!/usr/bin/env bash
# Sprint C Stage 3 (1024x512 Curve + Censoring + Pass-1 Discovery + Clutter Suppression) fine-tuning.
# Before submitting, ensure baseline py_shard_*.tar are symlinked into data/synth_v3_sprint_c/shards/
# alongside sprint_c_shard_*.tar so the network trains on the full mixed distribution (no forgetting!).
#SBATCH --job-name=kmdig_s3_sc
#SBATCH --account=aphr041604
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --output=logs/train_s3_sc_%j.out
#SBATCH --error=logs/train_s3_sc_%j.err

set -euo pipefail
mkdir -p logs checkpoints/stage3_sprint_c

module purge
module load languages/python/3.12.3
source "/user/work/${USER}/envs/kmdigitize/bin/activate"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=offline
export TORCH_HOME="/user/work/${USER}/cache/torch"
export HF_HOME="/user/work/${USER}/cache/hf"
export TIMM_CACHE_DIR="/user/work/${USER}/cache/timm"
export HF_HUB_OFFLINE=1

echo "Starting Sprint C Stage 3 fine-tuning on $(hostname)"
nvidia-smi

SHARD_SRC="/user/work/${USER}/KMDigitize/data/synth_v3_sprint_c/shards"
shopt -s nullglob
SC_TARS=("${SHARD_SRC}"/sprint_c_shard_*.tar)
BASE_TARS=("${SHARD_SRC}"/py_shard_*.tar)
TARS=("${SHARD_SRC}"/*.tar)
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
for f in "${TARS[@]}"; do
    if [ ! -e "${f}" ]; then
        echo "ERROR: Broken symlink detected in ${SHARD_SRC}: ${f}" >&2
        exit 1
    fi
done
echo "Verified mixed Stage 3 dataset: ${#BASE_TARS[@]} baseline + ${#SC_TARS[@]} Sprint C (${#TARS[@]} total shards)"

SCRATCH_BASE="${TMPDIR:-/tmp}"
LOCAL_SHARDS="${SCRATCH_BASE}/kmdig_shards_sc_${SLURM_JOB_ID}"
NEED_KB=$(du -skL "${SHARD_SRC}" | awk '{print $1}')
FREE_KB=$(df -Pk "${SCRATCH_BASE}" | awk 'NR==2 {print $4}')
MARGIN_KB=$((2 * 1024 * 1024))
DATA_ROOT="${SHARD_SRC}"

cleanup_scratch() {
    if [ -d "${LOCAL_SHARDS}" ]; then
        rm -rf "${LOCAL_SHARDS}" 2>/dev/null || true
    fi
}
trap cleanup_scratch EXIT

if [ "${FREE_KB}" -gt $((NEED_KB + MARGIN_KB)) ]; then
    mkdir -p "${LOCAL_SHARDS}"
    cp -L "${SHARD_SRC}"/*.tar "${LOCAL_SHARDS}/"
    DATA_ROOT="${LOCAL_SHARDS}"
    echo "Staged ${#TARS[@]} .tar shard(s) into ${LOCAL_SHARDS} (free=${FREE_KB}KB, need=${NEED_KB}KB)"
else
    echo "Local scratch ${SCRATCH_BASE} tight (free=${FREE_KB}KB, need=${NEED_KB}KB); reading directly from ${SHARD_SRC}"
fi

# Warm-start from prior Stage 3 best checkpoint (fresh optimizer/cosine LR schedule)
INIT_ARG=()
if [ -f "checkpoints/stage3_v2/best.pt" ]; then
    INIT_ARG=(--init-weights "checkpoints/stage3_v2/best.pt")
elif [ -f "checkpoints/stage3/best.pt" ]; then
    INIT_ARG=(--init-weights "checkpoints/stage3/best.pt")
fi
echo "Stage 3 warm-start: ${INIT_ARG[*]:-scratch}"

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

python -m kmdigitize.ml.stage3_curves.train \
    --data-root "${DATA_ROOT}" \
    --out-dir "checkpoints/stage3_sprint_c" \
    ${INIT_ARG[@]+"${INIT_ARG[@]}"} \
    --img-width 1024 \
    --img-height 512 \
    --batch-size 4 \
    --grad-accum 2 \
    --epochs 8 \
    --lr 8e-5 \
    --warmup-steps 300 \
    --pass1-prob 0.25 \
    --amp auto \
    --num-workers "${SLURM_CPUS_PER_TASK}" \
    --resume auto &
PY_PID=$!
wait "${PY_PID}"
