# KMDigitize

Simulation of Kaplan-Meier survival plots for training an automated KM curve digitizer.

**Author:** Hugo Pedder, University of Bristol

---

## 1. Background and objectives

Published survival analyses almost always report a Kaplan-Meier (KM) plot, but rarely
release the underlying individual patient data. Evidence synthesis and health technology
assessment therefore depend on **digitizing** those plots — recovering approximate
event/censoring times from the published image so that survival curves can be
re-analysed, extrapolated, or pooled across studies. Current automated methods do exist (e.g. `SurgdigitizeR`), but they often fail unless
the plot in question is an "ideal" KM plot. 

We had aimed to develop a better tool for this, but the problem is challenging given the range 
of plot formats and quality (resoultion, etc). Machine-learning approaches to this need a 
large corpus of KM plot images paired with known ground-truth data. Such a corpus does not 
exist, because for real published plots the ground truth is precisely what is unavailable.

**This repository is the data-generation half of the project.** It mass-produces
randomised, realistic-looking KM plots as JPEG images, each paired with the exact
`(Time, Survival)` coordinates that produced it. The randomisation deliberately spans the
stylistic variation seen in the published literature, so that a model trained on the
output generalises to real figures.

For now we are no longer working on developing the machine learning tool, but we hope this
data generating project can help those who might currently be working on that.

### Aspects of KM plots that need to be accounted for

These are sources of nuisance variation that we try to capture in this simulation:

- Pixelation
- Irrelevant text on the plot
  - may cover part of the curves
  - may include a box surrounding it
- Multiple KM curves (including more than 2)
- Vertical lines at specific time points
- Horizontal lines at specific survival percentages
- Confidence intervals around the KM curves
- Different line types
- Extrapolation curves
- Graph grid lines
- Graph background colour

### Features of plots that need to be extracted

These are the quantities that any automated digitizer should recover:

- KM steps
- Censoring lines (may be above, below, or both)
- Axes range
- Numbers at risk

---

## 2. Pipeline

`SimulatePlot.R` is the entry point. Run this to run the simulation and generate
the plots & IPD files. Each iteration of its loop runs:

```
SimulatePlot.R  (driver; loops nsims times)
  │
  ├── source("SimulateKMdat.R")  ──► This simulates the patient data
  │        Randomises: number of arms, arm sizes, allocation ratio,
  │        survival distribution, censoring, study-duration cutoff.
  |        Can edit parameters within this script.
  │
  ├── source("PlotKM.R")         ──► Generates KM plot
  │        Randomises: plot engine, theme, palette, line types, risk table,
  │        confidence intervals, median lines, axis labels, legend
  │
  ├── write csvdat/testN.csv     ──► Writes the true IPD to file (Time, Survival)
  │
  └── ggsave() + magick          ──► Saves plot to file
           Randomises: figure width/height, aspect ratio, DPI,
           JPEG quality, small rotation; then resizes to 800x800
```

The `(csvdat/testN.csv, plots/testN.jpg)` pair is the training example: the image is the
input, the CSV is the target.

---

## 3. File structure

| Path | Purpose |
|---|---|
| `SimulatePlot.R` | **Entry point.** Loads packages, sources `KMFunctions.R`, then loops `nsims` times: generates data, builds the plot, writes the ground-truth CSV, and renders the JPEG with randomised size, DPI, quality and rotation. |
| `SimulateKMdat.R` | **Data generation.** Draws number of arms, arm sizes, allocation ratios, censoring scheme and study-duration cutoff; simulates survival times; fits `survfit()`; reshapes the fit into `km_data` (Time, Survival, censoring counts, CIs, Treatment). |
| `PlotKM.R` | **Plot construction.** Two engines — `survminer::ggsurvplot` (default) or raw `ggplot2` — with randomised styling. Produces the ggplot object `g`. |
| `KMFunctions.R` | **Helper functions** (see below). |
| `csvdat/` | Ground-truth output: `testN.csv`, two columns `Time`, `Survival`. |
| `plots/` | Image output: `testN.jpg`, 800x800. |
| `KMDigitize.Rproj` | RStudio project file. |
| `.Rproj.user/`, `.Rhistory` | RStudio session state (not part of the pipeline). |

### Functions in `KMFunctions.R`

| Function | Purpose |
|---|---|
| `pick_surv(n, maxtime, pick)` | Draws `n` survival times from distribution `pick`. See the table below. |
| `simulate_survival_time(cum_hazard, time_grid)` | Inverse-transform sampling of a single survival time from a cumulative hazard evaluated on a grid. Used by the spline branch of `pick_surv`. |
| `generate_random_theme()` | Returns a random ggplot2 theme — either a fully randomised `theme()` (fonts, backgrounds, border, tick length, text sizes and angles, legend position, margins) or one of the six built-in themes. |
| `generate_random_words(n, length)` | Generates `n` random alphanumeric/symbol strings of the given length, used for plot titles, axis labels and treatment names. |

### Survival distributions (`pick`)

| `pick` | Distribution |
|---|---|
| 1 | Exponential |
| 2 | Weibull |
| 3 | Log-normal |
| 4 | Logistic (absolute value) |
| 5 | Gompertz |
| 6 | Gamma |
| 7 | Generalised gamma |
| 8 | M-spline (sampled via an I-spline cumulative hazard) |
| 9 | Piecewise exponential |

`SimulateKMdat.R` samples `pick` from `1:9`

---

## 4. Running the simulation

Set the working directory to the project root (or open `KMDigitize.Rproj`) and run:

```r
source("SimulatePlot.R")
```

Adjust `nsims` at the top of `SimulatePlot.R` to control how many plots are produced.
`csvdat/` and `plots/` are created automatically if absent. **Existing `testN.csv` and
`testN.jpg` files are overwritten**, so archive previous runs before re-running.

### Required packages

`extraDistr`, `survival`, `tidyverse`, `stringi`, `flexsurv`, `magick`, `survminer`,
`RColorBrewer`, plus `splines2` and `randomcoloR` (called via `::`).

```r
install.packages(c("extraDistr","survival","tidyverse","stringi","flexsurv",
                   "magick","survminer","RColorBrewer","splines2","randomcoloR"))
```

`magick` requires a working ImageMagick installation.

### Reproducibility

There is a commented-out `set.seed()` at the top of `SimulateKMdat.R`. Note that it sits
*inside* the loop, so uncommenting it would make every simulation identical. To make a
whole run reproducible, call `set.seed()` once before `source("SimulatePlot.R")` instead.

---

## 5. Control flags

Two flags at the top of `PlotKM.R` govern how much variation is generated:

| Flag | Default | Effect |
|---|---|---|
| `use.ggplot2` | `0` | `0` uses `survminer::ggsurvplot`; `1` uses the hand-built `ggplot2` branch. The commented line above it restores random selection between the two. |
| `plain.ggsurvplot` | `FALSE` | When `TRUE`, the randomised ggsurvplot options are overridden with plain defaults: no p-value, no risk table, no confidence intervals, no median line, grey palette. Set to `FALSE` to generate the full range of randomised styles. |

Flip `plain.ggsurvplot` to `TRUE` for simplified plots to ensure code is working.

---

## 6. What gets randomised

**Data** (`SimulateKMdat.R`)

- Number of arms (the `probs` vector supports 1–8)
- Arm 1 size: `round(rbeta(1, 3, 10) * 500)`
- Allocation ratio for further arms: scaled `rbeta(1, 5, 1)` in [0.25, 1]
- Censoring rate
- Whether all arms share one survival distribution (30%) or draw independently (70%)
- Study-duration cutoff at `rbeta(1, 3, 2)` of the maximum observed time
- Random treatment-arm labels

**Plot** (`PlotKM.R`)

- Theme (random `theme()` or a built-in), grid lines on/off
- Colour palette
- Censoring ticks on/off, shape, size
- Risk table on/off and style
- Confidence intervals on/off, ribbon vs step, alpha
- Median survival lines (none / h / v / hv), extended or truncated
- p-value display and position
- Line widths, line types (shared or per-arm)
- Axis labels, title, legend label (random strings or blank)
- Survival axis on a 0–1 or 0–100 scale; y-axis minimum

**Image** (`SimulatePlot.R`)

- Width 4–10 inches, aspect ratio `exp(N(0, 0.1))`
- Resolution: truncated normal, mean 500 DPI, bounded [72, 800]
- JPEG quality: truncated normal, mean 90, bounded [60, 100]
- Rotation applied 40% of the time: truncated normal, mean 0°, bounded [-5°, 5°]
- Final resize to 800x800

