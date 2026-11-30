#!/usr/bin/env bash
#SBATCH --job-name=kmdig_onnx
#SBATCH --account=aphr041604
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/onnx_%j.out
#SBATCH --error=logs/onnx_%j.err

set -euo pipefail
mkdir -p logs weights

module purge
module load languages/python/3.12.3
source "/user/work/${USER}/envs/kmdigitize/bin/activate"

export TORCH_HOME="/user/work/${USER}/cache/torch"
export HF_HOME="/user/work/${USER}/cache/hf"
export TIMM_CACHE_DIR="/user/work/${USER}/cache/timm"
export HF_HUB_OFFLINE=1

STAGE3_CKPT="checkpoints/stage3_v2/best.pt"
if [ ! -f "${STAGE3_CKPT}" ]; then
    STAGE3_CKPT="checkpoints/stage3/best.pt"
fi
echo "Exporting Stage 1 + Stage 3 (${STAGE3_CKPT}) to FP32 ONNX..."

python -m kmdigitize.ml.export_onnx \
    --stage1-ckpt "checkpoints/stage1/run/weights/best.pt" \
    --stage3-ckpt "${STAGE3_CKPT}" \
    --img-width 1024 \
    --img-height 512 \
    --out-dir "weights"
