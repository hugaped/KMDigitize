#!/usr/bin/env bash
# Dedicated R (survminer / ggplot2 / base R) synthetic shard generator for BluePebble.
# Fails loudly if R or required CRAN packages are missing (never silently skips!).
#SBATCH --job-name=kmdig_gen_r
#SBATCH --account=aphr041604
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --array=0-24
#SBATCH --output=logs/gen_r_%A_%a.out
#SBATCH --error=logs/gen_r_%A_%a.err

set -euo pipefail
mkdir -p logs

module purge
# Adjust to an installed BluePebble R module or Apptainer image (`module avail r`)
module load languages/r/4.4.1 || module load languages/r/4.3.1

if ! command -v Rscript >/dev/null 2>&1; then
    echo "ERROR: Rscript not found in PATH after module load." >&2
    exit 1
fi

# Verify required R packages up front (fail fast)
Rscript -e 'pkgs <- c("survival", "survminer", "ggplot2", "jsonlite"); miss <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly=TRUE)]; if (length(miss)) stop(paste("Missing R packages:", paste(miss, collapse=", ")))'

OUT_DIR="/user/work/${USER}/KMDigitize/data/synth_v2/r_shards/r_shard_$(printf '%04d' "${SLURM_ARRAY_TASK_ID}")"
SEED=$((700000 + SLURM_ARRAY_TASK_ID * 1000))

echo "[R Shard ${SLURM_ARRAY_TASK_ID}] Generating 800 R samples -> ${OUT_DIR} (seed=${SEED})"
Rscript data_gen/r_generator/GenerateRDataset.R \
    --out-dir "${OUT_DIR}" \
    --n-samples 800 \
    --seed "${SEED}"
