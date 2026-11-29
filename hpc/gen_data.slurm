#!/usr/bin/env bash
#SBATCH --job-name=kmdig_gen_py
#SBATCH --account=aphr041604
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=03:00:00
#SBATCH --array=0-29
# First-pass 60,000 plots (30 shards x 2,000 plots) -> evaluate on real NICE/PMC figures before scaling further!
#SBATCH --output=logs/gen_py_%A_%a.out
#SBATCH --error=logs/gen_py_%A_%a.err

set -euo pipefail
mkdir -p logs

module purge
module load languages/python/3.12.3
source "/user/work/${USER}/envs/kmdigitize/bin/activate"

SHARD_ROOT="/user/work/${USER}/KMDigitize/data/synth_v2/shards"
mkdir -p "${SHARD_ROOT}"
SHARD_TAR=$(printf "%s/py_shard_%04d.tar" "${SHARD_ROOT}" "${SLURM_ARRAY_TASK_ID}")
SEED=$((100000 + SLURM_ARRAY_TASK_ID * 2000))

export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl_${SLURM_ARRAY_TASK_ID}"
mkdir -p "${MPLCONFIGDIR}"

echo "[Shard ${SLURM_ARRAY_TASK_ID}] Generating 2,000 Python multi-style samples -> ${SHARD_TAR} (seed=${SEED})"
python -m kmdigitize.data_gen.py_generator.cli \
    --tar-shard "${SHARD_TAR}" \
    --n-samples 2000 \
    --seed "${SEED}" \
    --workers "${SLURM_CPUS_PER_TASK}" \
    --hard-case-prob 0.35 \
    --continuous-prob 0.35

echo "[Shard ${SLURM_ARRAY_TASK_ID}] Done: $(ls -lh "${SHARD_TAR}")"
