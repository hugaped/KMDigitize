#!/usr/bin/env bash
#SBATCH --job-name=kmdig_s3
#SBATCH --account=aphr041604
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --output=logs/train_s3_%j.out
#SBATCH --error=logs/train_s3_%j.err

set -euo pipefail
mkdir -p logs checkpoints/stage3 checkpoints/stage3_v2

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

echo "Starting Stage 3 v3.1 (Deskewed 1024x512 + Pass-1 Discovery + CenterNet Censoring) on $(hostname)"
nvidia-smi

SHARD_SRC="/user/work/${USER}/KMDigitize/data/synth_v2/shards"
shopt -s nullglob
TARS=("${SHARD_SRC}"/*.tar)
if [ "${#TARS[@]}" -eq 0 ]; then
    echo "ERROR: No .tar shards found in ${SHARD_SRC}. Run hpc/gen_data.slurm first." >&2
    exit 1
fi

# Stage .tar shards onto fast node-local scratch ($TMPDIR) ONLY when enough free space exists;
# otherwise read directly from GPFS (fast with compact byte-offset spans + 8-handle LRU cache).
SCRATCH_BASE="${TMPDIR:-/tmp}"
LOCAL_SHARDS="${SCRATCH_BASE}/kmdig_shards_${SLURM_JOB_ID}"
NEED_KB=$(du -sk "${SHARD_SRC}" | awk '{print $1}')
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
    cp "${SHARD_SRC}"/*.tar "${LOCAL_SHARDS}/"
    DATA_ROOT="${LOCAL_SHARDS}"
    echo "Staged ${#TARS[@]} .tar shard(s) into ${LOCAL_SHARDS} (free=${FREE_KB}KB, need=${NEED_KB}KB)"
else
    echo "Local scratch ${SCRATCH_BASE} tight (free=${FREE_KB}KB, need=${NEED_KB}KB); reading directly from ${SHARD_SRC}"
fi

INIT_ARG=()
if [ -f "checkpoints/stage3/best_ep8_v1.pt" ]; then
    INIT_ARG=(--init-weights "checkpoints/stage3/best_ep8_v1.pt")
fi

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

python -m kmdigitize.ml.stage3_curves.train \
    --data-root "${DATA_ROOT}" \
    --out-dir "checkpoints/stage3_v2" \
    ${INIT_ARG[@]+"${INIT_ARG[@]}"} \
    --img-width 1024 \
    --img-height 512 \
    --batch-size 4 \
    --grad-accum 2 \
    --epochs 10 \
    --lr 1.5e-4 \
    --warmup-steps 400 \
    --pass1-prob 0.20 \
    --amp auto \
    --num-workers "${SLURM_CPUS_PER_TASK}" \
    --resume auto &
PY_PID=$!
wait "${PY_PID}"
