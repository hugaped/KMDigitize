#!/usr/bin/env bash
# First-time BluePebble (BP1) environment setup for KMDigitize.
# Explicitly loads Python 3.12.3 (default on BP1 is 3.14.3, which lacks PyTorch wheels).
set -euo pipefail

module purge
module load languages/python/3.12.3

ENV_DIR="/user/work/${USER}/envs/kmdigitize"
python3 -m venv "${ENV_DIR}"
source "${ENV_DIR}/bin/activate"

pip install --upgrade pip wheel
pip install -e ".[degrade,ml,ocr,app,dev]"
pip install pymupdf

echo "KMDigitize environment ready at ${ENV_DIR} ($(python --version))"
