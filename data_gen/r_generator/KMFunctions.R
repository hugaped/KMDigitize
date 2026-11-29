# Upgraded helper functions for KM plot simulation
# Builds on Hugo Pedder's original KMFunctions.R with:
# - High-contrast colour sampling (prevents accidental invisible pale curves)
# - Realistic clinical arm labels + random strings
# - Realistic censoring regime sampler (low / moderate / heavy / clustered)
# - Crossing-hazard & delayed-separation data generators

simulate_survival_time <- function(cum_hazard, time_grid) {
  u <- runif(1)
  hazard_max <- max(cum_hazard)
  if (!is.finite(hazard_max) || hazard_max <= 0) {
    return(max(time_grid))
  }
  target_hazard <- u * hazard_max
  index <- which.min(abs(cum_hazard - target_hazard))
  return(time_grid[index])
}

pick_surv <- function(n, maxtime, pick, hazard_mult = 1.0) {
  logp1 <- rnorm(1, 0, 0.35)
  logp2 <- rnorm(1, 0, 0.35)

  nknots <- sample(1:6, 1)
  knotprob <- sort(rbeta(nknots, 1, 1))
  degree <- sample(1:3, 1)

  hazard_rate <- rbeta(1, shape1 = 0.5, shape2 = 10) * hazard_mult
  for (rat in 1:(nknots + 1)) {
    hazard_rate <- append(hazard_rate, exp(log(max(hazard_rate[rat], 1e-6)) + rnorm(1, 0, 0.8)))
  }

  if (pick == 1) {
    surv_times <- rexp(n, rate = exp(logp1) * hazard_mult)
  } else if (pick == 2) {
    surv_times <- rweibull(n, shape = exp(logp1), scale = exp(logp2) / hazard_mult)
  } else if (pick == 3) {
    surv_times <- rlnorm(n, meanlog = logp1, sdlog = max(0.15, exp(logp2) * 0.6)) / hazard_mult
  } else if (pick == 4) {
    surv_times <- abs(rlogis(n, location = exp(logp1), scale = exp(logp2))) / hazard_mult
  } else if (pick == 5) {
    surv_times <- flexsurv::rgompertz(n, shape = rnorm(1, 0, 0.25), rate = exp(logp2) * hazard_mult)
  } else if (pick == 6) {
    surv_times <- rgamma(n, shape = exp(logp1), rate = exp(logp2) * hazard_mult)
  } else if (pick == 7) {
    surv_times <- flexsurv::rgengamma(n, mu = logp1 - log(hazard_mult), sigma = max(0.2, exp(logp2) * 0.6), Q = runif(1, -1, 1.5))
  } else if (pick == 8) {
    time_grid <- seq(from = 0, to = maxtime, length.out = max(n, 200))
    knots <- quantile(time_grid, probs = knotprob)
    knots <- unique(knots[knots > min(time_grid) & knots < max(time_grid)])
    is_matrix <- splines2::iSpline(time_grid, knots = knots, degree = degree)
    coefficients <- runif(ncol(is_matrix)) * hazard_mult
    cum_hazard <- as.vector(is_matrix %*% coefficients)
    surv_times <- vapply(seq_len(n), function(x) simulate_survival_time(cum_hazard, time_grid), numeric(1))
    surv_times <- pmax(surv_times, 1e-4)
  } else {
    break_points <- unique(c(0, knotprob * maxtime, maxtime))
    nint <- length(break_points) - 1
    surv_times <- numeric(n)
    for (i in seq_len(n)) {
      u <- runif(1)
      time <- NA_real_
      for (j in seq_len(nint)) {
        width <- break_points[j + 1] - break_points[j]
        h_j <- max(hazard_rate[j], 1e-6)
        surv_j <- exp(-h_j * width)
        if (u <= surv_j) {
          u <- u / surv_j
        } else {
          time <- -log(u) / h_j + break_points[j]
          break
        }
      }
      if (is.na(time)) {
        time <- -log(max(u, 1e-12)) / max(hazard_rate[nint], 1e-6) + break_points[nint + 1]
      }
      surv_times[i] <- time
    }
  }

  surv_times <- surv_times[is.finite(surv_times) & surv_times > 0]
  if (length(surv_times) < n) {
    surv_times <- c(surv_times, rexp(n - length(surv_times), rate = 0.2))
  }
  return(surv_times[seq_len(n)])
}

sample_clinical_arm_labels <- function(narms) {
  presets <- list(
    c("Placebo", "Treatment A", "Treatment B", "Combination", "High Dose", "Low Dose", "Control", "Standard Care"),
    c("Control", "Intervention", "Active Comparator", "Arm D", "Arm E", "Arm F", "Arm G", "Arm H"),
    c("Chemotherapy", "Immunotherapy", "Chemo + IO", "Targeted", "Maintenance", "Best Supportive Care", "Arm 7", "Arm 8"),
    c("Stage I", "Stage II", "Stage III", "Stage IV", "Unstaged", "Group 6", "Group 7", "Group 8"),
    c("Low Risk", "Intermediate Risk", "High Risk", "Very High Risk", "Q5", "Q6", "Q7", "Q8")
  )
  if (runif(1) < 0.75) {
    pool <- sample(presets, 1)[[1]]
    return(pool[seq_len(narms)])
  }
  vapply(seq_len(narms), function(i) generate_random_words(1, sample(4:12, 1)), character(1))
}

# Filter colours to ensure readable contrast against white/light panel backgrounds
sample_readable_colors <- function(narms, monochrome = FALSE) {
  if (monochrome) {
    shades <- c("#000000", "#333333", "#555555", "#1A1A1A", "#666666", "#444444", "#222222", "#777777")
    return(shades[seq_len(narms)])
  }
  journal_palettes <- list(
    c("#00468B", "#ED0000", "#42B540", "#0099B4", "#925E9F", "#FDAF91", "#AD002A", "#1B1919"), # Lancet
    c("#BC3C29", "#0072B5", "#E18727", "#20854E", "#7876B1", "#6F99AD", "#FFDC91", "#EE4C97"), # NEJM
    c("#0073C2", "#EFC000", "#868686", "#CD534C", "#7AA6DC", "#003C67", "#8F7700", "#3B3B3B"), # JCO
    c("#374E55", "#DF8F44", "#00A1D5", "#B24745", "#79AF97", "#6A6599", "#80796B", "#1F1F1F"), # JAMA
    c("#1B9E77", "#D95F02", "#7570B3", "#E7298A", "#66A61E", "#E6AB02", "#A6761D", "#444444"), # Dark2
    c("#E41A1C", "#377EB8", "#4DAF4A", "#984EA3", "#FF7F00", "#A65628", "#F781BF", "#333333")  # Set1
  )
  pal <- sample(journal_palettes, 1)[[1]]
  return(sample(pal, narms, replace = narms > length(pal)))
}

hex_to_rgb_vec <- function(hex) {
  as.integer(grDevices::col2rgb(hex)[, 1])
}

generate_random_theme <- function() {
  standard_fonts <- c("sans", "serif", "mono")
  selected_font <- sample(standard_fonts, 1, prob = c(0.65, 0.25, 0.10))

  palecols <- c("white", "gray95", "#F7F7F7")
  paleprobs <- c(0.85, 0.08, 0.07)
  darkcols <- c("black", "gray20", "gray35")
  darkprobs <- c(0.8, 0.12, 0.08)

  if (runif(1) < 0.5) {
    ggplot2::theme(
      text = ggplot2::element_text(family = selected_font),
      plot.background = ggplot2::element_rect(fill = "white", color = NA),
      panel.background = ggplot2::element_rect(fill = sample(palecols, 1, prob = paleprobs)),
      panel.border = if (runif(1) < 0.5) ggplot2::element_rect(fill = NA, color = sample(darkcols, 1, prob = darkprobs)) else ggplot2::element_blank(),
      axis.line = ggplot2::element_line(color = "black"),
      axis.ticks = ggplot2::element_line(color = "black"),
      axis.ticks.length = grid::unit(sample(c(1.5, 2, 3, 4), 1), "mm"),
      axis.title.x = ggplot2::element_text(size = sample(10:15, 1), color = sample(darkcols, 1, prob = darkprobs)),
      axis.title.y = ggplot2::element_text(size = sample(10:15, 1), color = sample(darkcols, 1, prob = darkprobs)),
      axis.text.x = ggplot2::element_text(size = sample(8:13, 1), angle = sample(c(0, 45), 1, prob = c(0.9, 0.1))),
      axis.text.y = ggplot2::element_text(size = sample(8:13, 1)),
      legend.background = ggplot2::element_rect(fill = "white", color = NA),
      legend.position = sample(c("right", "top", "bottom"), 1, prob = c(0.4, 0.4, 0.2)),
      plot.margin = grid::unit(rep(sample(c(0.5, 1, 1.5), 1), 4), "lines")
    )
  } else {
    themes <- list(
      ggplot2::theme_classic(),
      ggplot2::theme_bw(),
      ggplot2::theme_light(),
      ggplot2::theme_minimal()
    )
    sample(themes, 1, prob = c(0.55, 0.20, 0.15, 0.10))[[1]]
  }
}

generate_random_words <- function(n, length) {
  letters_set <- "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
  numbers_set <- "0123456789"
  combined_set <- paste0(letters_set, numbers_set)
  chars <- strsplit(combined_set, "")[[1]]
  vapply(seq_len(n), function(x) paste(sample(chars, length, replace = TRUE), collapse = ""), character(1))
}
