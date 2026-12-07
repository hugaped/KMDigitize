# KMDigitize

**100% Offline Kaplan–Meier & Cumulative Incidence Curve Digitizer and Constrained Individual Patient Data (IPD) Reconstructor.**

**Author:** Hugo Pedder, University of Bristol

KMDigitize recovers step-function survival or cumulative incidence coordinates (`1 − S(t)`), censoring marks, axis calibration, and risk tables from published figures (PNG, JPG, TIFF, or multi-page PDFs) and reconstructs individual patient data (IPD) with closed-loop visual quality control.

> **Privacy & Offline Guarantee:** All neural inference (ONNX Runtime on CPU), OCR (RapidOCR), PDF scanning (PyMuPDF), and survival modelling run **strictly locally on your machine**. There are zero cloud API calls and telemetry is disabled (`gatherUsageStats = false`), making it suitable for confidential NICE / HTA / academic-in-confidence figures.

---

## Key Capabilities

- **PDF KM Plot Scanner & Multi-Panel Splitter:** Automatically scans entire multi-page PDF dossiers (e.g. ~500-page NICE committee papers in ~25–30s on CPU), identifies potential KM plots with page numbers and captions, and splits multi-panel figures (A/B/C/D) into separate clickable thumbnails.
- **Exact Vector PDF Fast-Path + Offline Raster ML Pipeline:** Uses exact vector stroke extraction on clean vector PDFs and automatically falls back to the offline Stage 1–4 ML pipeline on scanned PDFs, embedded bitmaps, or cropped regions.
- **Interactive Closed-Loop Review App (`Streamlit`):**
  - **Instant Client-Side Zoomable QC Viewer:** Scroll to zoom, drag to pan, and toggle *Digitized curves*, *Reconstructed IPD*, *Censoring marks (+)*, *Panel box*, and *Legend* on/off instantaneously in the browser at exact 1:1 pixel scale.
  - **Fix / Add Curves:** Fix drifted chunks, crossings, or clipped tails **in place** (preserving labels & risk-table rows) via multi-pin Viterbi snapping or instant monotonic segment patching, with 1-click **Undo**.
  - **Visual Axis Calibration Check & Editor:** Pan/zoom over detected X/Y tick pixels and fix or add ticks in < 1s.
  - **Censoring-Aware Constrained IPD Reconstruction:** Uses censoring positions and risk-table counts to reconstruct IPD (never fabricates `N = 100` when risk counts are absent), with live **Reference Arm** switching for Cox HRs & log-rank tests, custom **Landmark times**, optional **Guyot (2012)** side-by-side comparison, and optional **PAVA admissible ensemble uncertainty**.
  - **Complete Offline Exports:** Download `curves.csv`, `ipd.csv`, `summary_arms.csv`, `summary.json`, and `qc_overlay.png` individually or as a single `.zip`.

---

## Model Weights Setup (Required Once)

Trained ONNX weights are excluded from Git history (`.gitignore`) due to their size (~295 MiB total). Before launching the app or CLI, place these two files inside the `weights/` directory at the repository root:

```text
weights/
├── stage1_layout.onnx   # ~99 MiB  (YOLOv8m layout & tick-spine detector)
└── stage3_curves.onnx   # ~196 MiB (ConvNeXt-FPN curve & censoring extractor)
```

*(Ask the repository maintainer for the `weights/` archive if you received this repository via Git.)*

---

## Quick Start for Colleagues

### Option 1: Docker (Recommended — Zero Python Setup)

Requires [Docker Desktop](https://www.docker.com/products/docker-desktop/) (Windows / macOS) or Docker Engine (Linux). No Python, Conda, or PyTorch installation is needed on your machine.

1. Clone or unzip the repository and copy `stage1_layout.onnx` and `stage3_curves.onnx` into `weights/`.
2. Launch the app from the repository root:

```bash
docker compose up --build
```

3. Open your browser to **`http://127.0.0.1:8501`**.
4. Press `Ctrl+C` (or run `docker compose down`) when finished.

#### Using plain `docker build` / `docker run` (without Compose)

```bash
docker build -t kmdigitize:latest .
docker run --rm -p 127.0.0.1:8501:8501 -v "$(pwd)/weights:/app/weights:ro" kmdigitize:latest
```

*(On Windows PowerShell, use `${PWD}/weights:/app/weights:ro`.)*

#### Sharing a self-contained offline Docker image (for air-gapped machines)

```bash
# On the build machine:
docker build -t kmdigitize:latest .
docker save -o kmdigitize_docker.tar kmdigitize:latest

# On a colleague's machine (copy kmdigitize_docker.tar + weights/ folder):
docker load -i kmdigitize_docker.tar
docker run --rm -p 127.0.0.1:8501:8501 -v "${PWD}/weights:/app/weights:ro" kmdigitize:latest
```

---

### Option 2: Local Python / Conda Environment

Requires **Python 3.10–3.13** (no GPU or PyTorch required for inference).

```bash
# 1. Create and activate an isolated environment (example with venv)
python -m venv .venv

# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 2. Install KMDigitize with the offline CPU app dependencies
pip install --upgrade pip
pip install -e ".[app]"

# 3. Ensure weights/stage1_layout.onnx and weights/stage3_curves.onnx are in place, then launch:
streamlit run app.py
```

The app opens automatically at **`http://127.0.0.1:8501`**.

> **Note for developers:** If you modify backend Python modules (such as `kmdigitize/pipeline.py` or `kmdigitize/ml/...`), stop Streamlit (`Ctrl+C`) and re-run `streamlit run app.py` so Python reloads the updated modules cleanly.

---

## Using the Interactive App

1. **Load a figure or PDF** in the left sidebar (`PNG`, `JPG`, `TIFF`, or multi-page `PDF`).
   - For multi-page PDFs, click **`Scan PDF for KM Plots`** at the top of the viewer to locate all potential KM plots across the document (with page numbers and thumbnails) and click any card to jump directly to its magnified crop.
   - For multi-panel images (e.g. 2-panel or 3-panel composites), click **`Auto-Detect / Split Panels`** or click-and-drag a crop rectangle directly over a single panel.
2. Click **`Digitize Figure`** (~12–25s on CPU; < 2s on uncropped vector PDFs).
3. **Inspect the Zoomable QC Plot** at the top:
   - Scroll up (or click `+` / `−`) to zoom in, drag to pan, double-click or click `Reset` to return to 100%.
   - Toggle **Digitized curves**, **Reconstructed IPD**, **Censoring marks (+)**, **Panel box**, and **Legend** instantaneously in the browser to verify exact alignment against the raw plot.
4. **Refine if needed** (every edit recomputes IPD in < 1s without re-running Stage 1 or OCR):
   - **`Arms & Labels`:** Confirm arm labels, drop spurious traces, adjust risk-table row pairings, or enter starting `N` if no risk table was printed.
   - **`Risk Table & Mode`:** Edit any OCR risk-table cells, switch Survival `S(t)` vs. Cumulative Incidence `1 − S(t)`, or adjust start time `t₀`.
   - **`Axis Calibration`:** Pan/zoom over orange X-ticks and green Y-ticks to check or edit tick values/pixel coordinates.
   - **`Fix / Add Curves`:** Select an arm to fix in place (or `+ Add New Curve`), click 1+ numbered guide pins directly on the true curve, then run **`Snap / Re-trace Curve through Pins`** or instant **`Patch Segment Directly (<0.1s)`** (with 1-click **Undo**).
5. **Review & Download (`Results & Export`):**
   - Specify custom **Landmark times** (e.g. `12, 24, 36`) right above *Direct Digitized Curve Summaries*.
   - Switch the **Reference Arm** dropdown to update Cox HRs, 95% CIs, and log-rank tests live.
   - Optionally toggle **Compare side-by-side with Guyot (2012)** or **Run PAVA admissible ensemble uncertainty**.
   - Download the full `.zip` bundle or individual CSV/PNG/JSON outputs.

---

## Command-Line Batch Usage

For headless / automated batch runs on a single image, PDF page, or folder of figures:

```bash
# Digitize a single figure
kmdigitize-run path/to/km_figure.png --out-dir outputs/my_trial

# Digitize page 50 (0-indexed: 49) of a PDF with Guyot comparison and PAVA ensemble uncertainty
kmdigitize-run path/to/dossier.pdf --page 49 --compare-guyot --ensemble --out-dir outputs/page50

# Batch-digitize an entire folder of images
kmdigitize-run path/to/figures_folder/ --out-dir outputs/batch_run
```

Run `kmdigitize-run --help` for all CLI flags.

---

## Running the Test Suite

Install dev dependencies (`pip install -e ".[app,dev]"`) and run:

```bash
pytest -q
```

---

## Pipeline Architecture & Repository Layout

```text
KMDigitize/
├── app.py                              # Top-level Streamlit entrypoint (`streamlit run app.py`)
├── Dockerfile                          # Reproducible 100% offline CPU container
├── docker-compose.yml                  # Localhost-bound colleague deployment
├── pyproject.toml                      # Package dependencies & CLI scripts
├── .streamlit/config.toml              # Telemetry disabled, localhost binding
├── weights/                            # Local ONNX models (stage1_layout.onnx, stage3_curves.onnx)
├── kmdigitize/
│   ├── app.py                          # Interactive Streamlit review UI + client-side SVG components
│   ├── cli.py                          # `kmdigitize-run` batch CLI
│   ├── pipeline.py                     # End-to-end Stage 1–4 orchestration & incremental edit recompute
│   ├── pdf_scanner.py                  # Offline 2-stage PDF KM scanner & multi-panel splitter
│   ├── schema.py                       # Unified sample & layout schemas
│   ├── vector_pdf/                     # Exact PyMuPDF vector KM extractor & PMC miner
│   ├── ml/
│   │   ├── onnx_runners.py             # Offline CPU ONNX Runtime wrappers (Stage 1 + Stage 3)
│   │   ├── stage1_layout/              # YOLOv8m layout & deskew
│   │   ├── stage2_ocr/                 # Spine refiner, RapidOCR, monotonic RANSAC calibration, risk table
│   │   ├── stage3_curves/              # Dual-mode ConvNeXt-FPN curve & censoring extractor
│   │   └── decoding/step_decoder.py    # Pin-constrained Viterbi monotonic step decoder & segment patcher
│   ├── reconstruction/
│   │   ├── constrained_ipd.py          # Censoring-aware constrained IPD solver & PAVA ensemble
│   │   ├── guyot.py                    # Classic Guyot (2012) IPD implementation
│   │   └── stats.py                    # Medians, Greenwood CIs, RMST, landmarks, Cox PH, log-rank
│   └── data_gen/                       # Python & R synthetic KM training data generators
├── tests/                              # Unit, reconstruction, vector PDF, scanner, and Streamlit AppTest suite
└── SimulatePlot.R / PlotKM.R / ...     # Original R (`survminer`/`ggplot2`) synthetic KM plot simulator
```

### Synthetic Data Generation (Training / Research)

- **Python generator (`kmdigitize-gen`):** Vectorized multi-style synthetic KM/cumulative incidence dataset generator under `kmdigitize/data_gen/py_generator/`.
- **Original R simulator (`SimulatePlot.R`, `SimulateKMdat.R`, `PlotKM.R`, `KMFunctions.R`):** Generates randomised `survminer`/`ggplot2` survival figures paired with ground-truth `(Time, Survival)` CSVs (`source("SimulatePlot.R")`).

---

## License

KMDigitize is released under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see [LICENSE](LICENSE) for details.
