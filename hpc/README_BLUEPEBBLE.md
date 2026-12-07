# Complete Step-by-Step Guide: Training KMDigitize on BluePebble (BP1)

Tailored directly to your BluePebble (`bp1-login.acrc.bris.ac.uk`) environment:
- **Python module:** `languages/python/3.12.3` *(explicitly required — default on BP1 is `3.14.3`)*
- **CPU partition:** `short` (3-day limit, 137 nodes) — *there is no `cpu` partition on BP1*
- **GPU partitions:** `gpu` (14-day limit: RTX 2080Ti / V100 / RTX 3090 / A100) and `gpu_short` (6-hour limit)
- **Project code:** `aphr041604`

---

## Step 1: Connect to BluePebble

Connect to the University of Bristol VPN if off-campus, then SSH in:
```powershell
ssh hp17602@bp1-login.acrc.bris.ac.uk
```

---

## Step 2: Upload the Repository to `/user/work/$USER` (NOT `$HOME`)

From Windows PowerShell in your `KMDigitize` root:
```powershell
tar --exclude=".git" --exclude="data" --exclude="outputs" --exclude="benchmarks" --exclude="weights" --exclude="weights_v2" --exclude="checkpoints" --exclude="logs" --exclude="plots" --exclude="csvdat" --exclude=".Rproj.user" --exclude=".pytest_cache" --exclude="__pycache__" -czf kmdigitize_src.tar.gz .
scp kmdigitize_src.tar.gz hp17602@bp1-login.acrc.bris.ac.uk:/user/work/hp17602/
```

Then on BluePebble:
```bash
mkdir -p /user/work/$USER/KMDigitize
tar -xzf /user/work/$USER/kmdigitize_src.tar.gz -C /user/work/$USER/KMDigitize
cd /user/work/$USER/KMDigitize
sed -i 's/\r$//' hpc/*.slurm hpc/*.sh
```

---

## Step 3: Build the Python 3.12.3 Venv & Pre-Download Backbone Weights (Login Node)

```bash
bash hpc/env_bluepebble.sh
module purge && module load languages/python/3.12.3
source /user/work/$USER/envs/kmdigitize/bin/activate

# Verify PyTorch + tests
python -c "import torch, timm, ultralytics, fitz; print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda)"
MPLCONFIGDIR=/tmp/mpl_$USER pytest -q tests/

# Pre-download yolov8m.pt and convnext_small.fb_in22k (compute nodes have no internet!)
python hpc/prefetch_models.py
```

---

## Step 4: 15-Minute End-to-End Smoke Test (Strongly Recommended)

```bash
# 1. Generate 200 samples into a single .tar shard (~1 min on login node)
mkdir -p /user/work/$USER/KMDigitize/data/smoke_shards
MPLCONFIGDIR=/tmp/mpl_$USER python -m kmdigitize.data_gen.py_generator.cli \
    --tar-shard /user/work/$USER/KMDigitize/data/smoke_shards/smoke.tar \
    --n-samples 200 --seed 42 --workers 4 --hard-case-prob 0.35 --continuous-prob 0.35

# 2. Interactive 30-min GPU session on gpu_short
srun --account=aphr041604 --partition=gpu_short --gres=gpu:1 --cpus-per-task=4 --mem=20G --time=00:30:00 --pty bash
```

Inside the GPU node:
```bash
cd /user/work/$USER/KMDigitize
module purge && module load languages/python/3.12.3
source /user/work/$USER/envs/kmdigitize/bin/activate
export TORCH_HOME=/user/work/$USER/cache/torch HF_HOME=/user/work/$USER/cache/hf TIMM_CACHE_DIR=/user/work/$USER/cache/timm HF_HUB_OFFLINE=1
nvidia-smi

# Stage 1 smoke test (2 epochs, unpacked to $TMPDIR)
python -m kmdigitize.ml.stage1_layout.train \
    --data-root /user/work/$USER/KMDigitize/data/smoke_shards \
    --work-dir "${TMPDIR:-/tmp}/smoke_s1_yolo" \
    --out-dir checkpoints/smoke_s1 --model weights_pretrained/yolov8m.pt \
    --epochs 2 --img-size 640 --batch-size 8

# Stage 3 v3 smoke test (2 epochs, 1024x512 anisotropic, batch 4 x accum 2, fp16)
python -m kmdigitize.ml.stage3_curves.train \
    --data-root /user/work/$USER/KMDigitize/data/smoke_shards \
    --out-dir checkpoints/smoke_s3 \
    --img-width 1024 --img-height 512 --batch-size 4 --grad-accum 2 --epochs 2 --amp fp16

exit
```

---

## Step 5: Full-Scale Sharded Generation & Model Training

```bash
# 1. Generate 60,000 Python multi-style + continuous-randomization plots
#    into 30 WebDataset .tar shards (only 30 GPFS files!)
sbatch hpc/gen_data.slurm

# (Optional) Generate 20,000 additional R/survminer plots once R packages are installed:
# sbatch hpc/gen_data_r.slurm
```

Monitor with `squeue -u $USER`. Once generation finishes:
```bash
# 2. Train Stage 1 (Layout + Major Tick-Spine Detector, ~4-6h)
sbatch hpc/train_stage1.slurm

# 3. Train Stage 3 v3 (Anisotropic 1024x512 Curve + Censoring + Pass-1 Discovery)
#    Runs safely on EVERY BluePebble GPU (11 GB RTX 2080Ti -> 80 GB A100).
#    Handles SLURM SIGUSR1 gracefully; if it hits 24h, simply re-run `sbatch hpc/train_stage3.slurm`
#    and it resumes from checkpoints/stage3/last.pt automatically.
sbatch hpc/train_stage3.slurm
```

Watch live validation metrics:
```bash
tail -f logs/train_s3_*.out
```
Target: `val_yMAE < 0.8 px` (at 512 px height, `0.8 px` = `0.0016` survival probability error!).

---

## Step 6: Export FP32 ONNX Weights & Copy Back to Your Laptop

```bash
sbatch hpc/export_onnx.slurm
```

Then from **Windows PowerShell** on your laptop:
```powershell
mkdir weights -Force
scp hp17602@bp1-login.acrc.bris.ac.uk:/user/work/hp17602/KMDigitize/weights/*.onnx .\weights\
```

---

## Step 7: Sprint C (`v2.0`) Targeted Synthetic Expansion & Fine-Tuning

Sprint C adds 40,000 targeted hard-case synthetic figures (`--profile sprint_c`, ~14–15 GB across 20 `.tar` shards) covering spineless `ggplot2`/`BMJ` panels, heavy/hatched 95% CI ribbons, vintage 1990s monochrome scans, bold in-panel negative distractors (colored top banners, embedded HR/summary tables with horizontal rules, arm-colored median/landmark drop-lines, callout arrows), dense/space-grouped EHR risk tables, and Nelson-Aalen Cumulative Hazard (`H(t) > 1.0`) + Stata leading-dot Y-ticks:

```bash
# 1. Generate 40,000 Sprint C shards (20 array tasks x 2,000 plots -> data/synth_v3_sprint_c/shards/)
sbatch hpc/gen_data_sprint_c.slurm

# 2. Once generation finishes, link existing baseline synth_v2 shards alongside Sprint C shards
#    (60k baseline + 40k Sprint C = 100k mixed dataset, preventing catastrophic forgetting!)
ln -sf /user/work/$USER/KMDigitize/data/synth_v2/shards/py_shard_*.tar \
       /user/work/$USER/KMDigitize/data/synth_v3_sprint_c/shards/

# 3. Fine-tune Stage 1 (warm-started from checkpoints/stage1/run/weights/best.pt, lr0=2e-3, cos-lr, 20 epochs)
sbatch hpc/train_stage1_sprint_c.slurm

# 4. Fine-tune Stage 3 (warm-started from checkpoints/stage3_v2/best.pt, lr=8e-5, pass1-prob=0.25, 8 epochs)
sbatch hpc/train_stage3_sprint_c.slurm

# 5. Export updated FP32 ONNX weights on a compute node (with B=2 ORT parity check)
sbatch hpc/export_onnx_sprint_c.slurm
```

Then copy the exported `v2.0` ONNX weights back from **Windows PowerShell**:
```powershell
mkdir weights_v2 -Force
scp hp17602@bp1-login.acrc.bris.ac.uk:/user/work/hp17602/KMDigitize/weights_v2/*.onnx .\weights_v2\
```
