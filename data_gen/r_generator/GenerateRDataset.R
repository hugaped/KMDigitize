#!/usr/bin/env Rscript
# CLI entry point for upgraded R synthetic KM dataset generator.
# Produces unified sample bundles (native-aspect image + meta.json + ipd.csv).

suppressPackageStartupMessages({
  library(survival)
  library(ggplot2)
  library(survminer)
  library(ggpubr)
  library(flexsurv)
  library(splines2)
  library(magick)
  library(jsonlite)
})

# Resolve directory of this script
args_all <- commandArgs(trailingOnly = FALSE)
script_arg <- grep("^--file=", args_all, value = TRUE)
script_dir <- if (length(script_arg) > 0) dirname(sub("^--file=", "", script_arg[1])) else "data_gen/r_generator"

source(file.path(script_dir, "KMFunctions.R"))
source(file.path(script_dir, "SimulateKMdat.R"))
source(file.path(script_dir, "PlotKM.R"))

parse_cli <- function(args) {
  cfg <- list(out_dir = "data/r_samples", n_samples = 10L, seed = 42L, hard_case_prob = 0.35)
  i <- 1
  while (i <= length(args)) {
    if (args[i] == "--out-dir" && i < length(args)) {
      cfg$out_dir <- args[i + 1]; i <- i + 2
    } else if (args[i] == "--n-samples" && i < length(args)) {
      cfg$n_samples <- as.integer(args[i + 1]); i <- i + 2
    } else if (args[i] == "--seed" && i < length(args)) {
      cfg$seed <- as.integer(args[i + 1]); i <- i + 2
    } else if (args[i] == "--hard-case-prob" && i < length(args)) {
      cfg$hard_case_prob <- as.numeric(args[i + 1]); i <- i + 2
    } else {
      i <- i + 1
    }
  }
  cfg
}

cfg <- parse_cli(commandArgs(trailingOnly = TRUE))
set.seed(cfg$seed)
dir.create(cfg$out_dir, recursive = TRUE, showWarnings = FALSE)

for (idx in seq_len(cfg$n_samples)) {
  sample_id <- sprintf("r_%06d", idx)
  sample_dir <- file.path(cfg$out_dir, sample_id)
  dir.create(sample_dir, recursive = TRUE, showWarnings = FALSE)

  hard_case <- runif(1) < cfg$hard_case_prob
  sim <- simulate_km_dataset(hard_case = hard_case)
  plt <- build_r_km_plot(sim, hard_case = hard_case)

  width_in <- runif(1, 5.5, 9.5)
  aspect <- runif(1, 0.65, 0.95)
  height_in <- width_in * aspect
  dpi <- round(runif(1, 110, 260))
  jpeg_q <- as.integer(round(runif(1, 70, 98)))

  img_path <- file.path(sample_dir, "image.jpg")

  if (plt$engine == "r_base") {
    grDevices::jpeg(filename = img_path, width = round(width_in * dpi), height = round(height_in * dpi), quality = jpeg_q, res = dpi)
    fun_base <- if (plt$curve_type == "cuminc") "event" else NULL
    plot(
      sim$km_fit,
      fun = fun_base,
      col = plt$colors,
      lty = seq_len(sim$narms),
      lwd = runif(1, 1.2, 2.5),
      mark.time = plt$plotcens,
      xlab = plt$xlab_str,
      ylab = plt$ylab_str,
      conf.int = plt$has_ci
    )
    legend("topright", legend = sim$arm_labels, col = plt$colors, lty = seq_len(sim$narms), bty = if (runif(1) < 0.5) "o" else "n")
    grDevices::dev.off()
  } else {
    ggplot2::ggsave(
      filename = img_path,
      plot = plt$plot_obj,
      device = "jpeg",
      width = width_in,
      height = height_in,
      dpi = dpi,
      quality = jpeg_q,
      bg = "white"
    )
  }

  # Optional mild rotation WITHOUT squashing aspect ratio!
  rot_deg <- 0.0
  img_mag <- magick::image_read(img_path)
  if (runif(1) < 0.35) {
    rot_deg <- max(-4.0, min(4.0, rnorm(1, 0, 1.2)))
    img_mag <- magick::image_rotate(img_mag, degrees = rot_deg)
    magick::image_write(img_mag, path = img_path, format = "jpeg", quality = jpeg_q)
  }
  info <- magick::image_info(img_mag)

  # Save full ground-truth IPD
  write.csv(sim$surv_df[, c("arm_id", "arm_label", "time", "status")], file = file.path(sample_dir, "ipd.csv"), row.names = FALSE)

  # Build per-arm step & censoring metadata
  arms_meta <- lapply(seq_len(sim$narms), function(i) {
    sub_df <- sim$km_data[sim$km_data$arm_id == (i - 1L), ]
    y_vals <- if (plt$curve_type == "survival") sub_df$Survival else (1 - sub_df$Survival)
    steps_mat <- unname(lapply(seq_len(nrow(sub_df)), function(r) c(sub_df$Time[r], y_vals[r])))
    cens_sub <- sub_df[sub_df$Censtime > 0, ]
    cens_list <- unname(lapply(seq_len(nrow(cens_sub)), function(r) {
      list(
        time = cens_sub$Time[r],
        survival = if (plt$curve_type == "survival") cens_sub$Survival[r] else (1 - cens_sub$Survival[r]),
        n_censor = as.integer(cens_sub$Censtime[r])
      )
    }))
    list(
      arm_id = i - 1L,
      label = sim$arm_labels[i],
      color_rgb = hex_to_rgb_vec(plt$colors[i]),
      linetype = plt$linetypes[i],
      n_init = as.integer(sim$arm_n[i]),
      steps_data = steps_mat,
      censoring = cens_list
    )
  })

  meta <- list(
    schema_version = "1.0",
    sample_id = sample_id,
    engine = plt$engine,
    difficulty_tags = as.list(plt$difficulty_tags),
    image_file = "image.jpg",
    image_width = as.integer(info$width[1]),
    image_height = as.integer(info$height[1]),
    curve_type = plt$curve_type,
    y_scale = plt$y_scale,
    x_limits = plt$x_limits,
    y_limits = plt$y_limits,
    has_ci = plt$has_ci,
    ci_style = plt$ci_style,
    has_median_lines = plt$has_median,
    has_extrapolation = plt$has_extrap,
    has_grid = plt$has_grid,
    censor_ticks_drawn = plt$plotcens,
    arms = arms_meta,
    risk_table = list(
      present = plt$show_risk_table,
      style = plt$risk_style,
      timepoints = sim$risk_times
    ),
    degradation = list(
      rotation_deg = rot_deg,
      dpi = dpi,
      jpeg_quality = jpeg_q
    ),
    ipd_file = "ipd.csv"
  )

  jsonlite::write_json(meta, path = file.path(sample_dir, "meta.json"), auto_unbox = TRUE, pretty = TRUE)
}

cat(sprintf("Generated %d R KM samples in %s\n", cfg$n_samples, cfg$out_dir))
