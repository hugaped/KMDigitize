#!/usr/bin/env bash
# Export Sprint C fine-tuned Stage 1 & Stage 3 checkpoints to FP32 ONNX weights with B=2 ORT parity check.
#SBATCH --job-name=kmdig_onnx_sc
#SBATCH --account=aphr041604
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/onnx_sc_%j.out
#SBATCH --error=logs/onnx_sc_%j.err

set -euo pipefail
mkdir -p logs weights_v2

module purge
module load languages/python/3.12.3
source "/user/work/${USER}/envs/kmdigitize/bin/activate"

export TORCH_HOME="/user/work/${USER}/cache/torch"
export HF_HOME="/user/work/${USER}/cache/hf"
export TIMM_CACHE_DIR="/user/work/${USER}/cache/timm"
export HF_HUB_OFFLINE=1

STAGE1_CKPT="checkpoints/stage1_sprint_c/run/weights/best.pt"
STAGE3_CKPT="checkpoints/stage3_sprint_c/best.pt"
echo "Exporting Sprint C Stage 1 (${STAGE1_CKPT}) + Stage 3 (${STAGE3_CKPT}) -> weights_v2/ ..."

python -m kmdigitize.ml.export_onnx \
    --stage1-ckpt "${STAGE1_CKPT}" \
    --stage3-ckpt "${STAGE3_CKPT}" \
    --img-width 1024 \
    --img-height 512 \
    --out-dir "weights_v2"
