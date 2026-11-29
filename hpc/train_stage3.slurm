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
mkdir -p logs checkpoints/stage3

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

echo "Starting Stage 3 v3 (Anisotropic 1024x512 Curve + Censoring + Pass-1 Discovery) on $(hostname)"
nvidia-smi

SHARD_SRC="/user/work/${USER}/KMDigitize/data/synth_v2/shards"
shopt -s nullglob
TARS=("${SHARD_SRC}"/*.tar)
if [ "${#TARS[@]}" -eq 0 ]; then
    echo "ERROR: No .tar shards found in ${SHARD_SRC}. Run hpc/gen_data.slurm first." >&2
    exit 1
fi

# Stage .tar shards onto fast node-local scratch ($TMPDIR) when space permits, else read directly
LOCAL_SHARDS="${TMPDIR:-/tmp}/kmdig_shards_${SLURM_JOB_ID}"
mkdir -p "${LOCAL_SHARDS}"
cp "${SHARD_SRC}"/*.tar "${LOCAL_SHARDS}/"
echo "Staged ${#TARS[@]} .tar shard(s) into ${LOCAL_SHARDS}"

# Safe across ALL BluePebble GPUs (11 GB RTX 2080Ti, 16 GB V100, 24 GB RTX 3090, 40/80 GB A100):
# batch-size 4 x grad-accum 2 = effective batch 8, auto AMP (bf16 on Ampere+, fp16 on Volta/Turing),
# EMA + BN-buffer protection, FP32 validation, and guarded SIGUSR1 auto-checkpointing.
python -m kmdigitize.ml.stage3_curves.train \
    --data-root "${LOCAL_SHARDS}" \
    --out-dir "checkpoints/stage3" \
    --img-width 1024 \
    --img-height 512 \
    --batch-size 4 \
    --grad-accum 2 \
    --epochs 15 \
    --amp auto \
    --num-workers "${SLURM_CPUS_PER_TASK}" \
    --resume auto
