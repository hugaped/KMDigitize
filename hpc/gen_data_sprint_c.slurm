#!/usr/bin/env bash
# Sprint C targeted synthetic shard generator for BluePebble (40,000 plots: 20 shards x 2,000 plots).
# Designed to combine seamlessly with existing synth_v2 baseline shards (60k baseline + 40k Sprint C = 100k).
#SBATCH --job-name=kmdig_gen_sc
#SBATCH --account=aphr041604
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=03:00:00
#SBATCH --array=0-19
#SBATCH --output=logs/gen_sprint_c_%A_%a.out
#SBATCH --error=logs/gen_sprint_c_%A_%a.err

set -euo pipefail
mkdir -p logs

module purge
module load languages/python/3.12.3
source "/user/work/${USER}/envs/kmdigitize/bin/activate"

SHARD_ROOT="/user/work/${USER}/KMDigitize/data/synth_v3_sprint_c/shards"
mkdir -p "${SHARD_ROOT}"
SHARD_TAR=$(printf "%s/sprint_c_shard_%04d.tar" "${SHARD_ROOT}" "${SLURM_ARRAY_TASK_ID}")
SEED=$((300000 + SLURM_ARRAY_TASK_ID * 2000))

export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl_sc_${SLURM_ARRAY_TASK_ID}"
mkdir -p "${MPLCONFIGDIR}"

echo "[Sprint C Shard ${SLURM_ARRAY_TASK_ID}] Generating 2,000 Sprint C samples -> ${SHARD_TAR} (seed=${SEED})"
python -m kmdigitize.data_gen.py_generator.cli \
    --tar-shard "${SHARD_TAR}" \
    --n-samples 2000 \
    --seed "${SEED}" \
    --workers "${SLURM_CPUS_PER_TASK}" \
    --hard-case-prob 0.55 \
    --continuous-prob 0.30 \
    --profile sprint_c

echo "[Sprint C Shard ${SLURM_ARRAY_TASK_ID}] Done: $(ls -lh "${SHARD_TAR}")"
