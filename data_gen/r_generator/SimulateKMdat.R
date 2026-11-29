# Upgraded survival & KM data simulation (fixes administrative censoring & censoring rate control)
# Returns a structured list with ipd, km_fit, km_data, risk_table_df, and difficulty flags.

simulate_km_dataset <- function(hard_case = FALSE) {
  probs <- c(0.15, 0.50, 0.22, 0.08, 0.03, 0.02)
  narms <- sample(1:6, 1, prob = probs)

  # Sample size spans small Phase II (20-60) to large Phase III (150-800)
  regime_n <- sample(c("small", "medium", "large"), 1, prob = c(0.25, 0.55, 0.20))
  n1 <- switch(
    regime_n,
    small = sample(20:60, 1),
    medium = sample(61:250, 1),
    large = sample(251:650, 1)
  )

  arm_n <- c(n1)
  if (narms > 1) {
    for (i in 2:narms) {
      ratio <- 0.4 + 0.6 * rbeta(1, 5, 1)
      arm_n <- c(arm_n, max(15L, as.integer(round(ratio * n1))))
    }
  }

  # Target censoring proportion genuinely controlled across low / medium / heavy
  censor_regime <- sample(c("low", "moderate", "heavy", "none"), 1, prob = c(0.25, 0.45, 0.25, 0.05))
  target_censor_prop <- switch(
    censor_regime,
    none = 0.0,
    low = runif(1, 0.05, 0.15),
    moderate = runif(1, 0.15, 0.40),
    heavy = runif(1, 0.40, 0.70)
  )

  # Realistic study time scales (months, years, days)
  time_unit <- sample(c("Months", "Years", "Days", "Weeks"), 1, prob = c(0.55, 0.20, 0.15, 0.10))
  scale_max <- switch(
    time_unit,
    Years = sample(c(3, 5, 10, 15), 1),
    Months = sample(c(12, 24, 36, 48, 60, 72, 120), 1),
    Weeks = sample(c(24, 52, 104, 156), 1),
    Days = sample(c(180, 365, 730, 1000, 1500), 1)
  )

  difficulty_tags <- character(0)
  force_crossing <- hard_case && narms >= 2 && runif(1) < 0.45

  samesurv <- runif(1) < 0.30
  shared_pick <- sample(1:9, 1)

  surv_list <- list()
  for (i in seq_len(narms)) {
    if (force_crossing && i <= 2) {
      # Deliberate crossing Weibull curves (early advantage vs late advantage)
      if (i == 1) {
        st <- rweibull(arm_n[i], shape = 0.7, scale = scale_max * 0.55)
      } else {
        st <- rweibull(arm_n[i], shape = 2.0, scale = scale_max * 0.48)
      }
      if (i == 1) difficulty_tags <- c(difficulty_tags, "crossing")
    } else {
      pick <- if (samesurv) shared_pick else sample(1:9, 1)
      h_mult <- exp(rnorm(1, 0, 0.35))
      raw_t <- pick_surv(arm_n[i], maxtime = scale_max, pick = pick, hazard_mult = h_mult)
      # Rescale smoothly to realistic follow-up scale
      q80 <- as.numeric(quantile(raw_t, 0.80, names = FALSE))
      if (!is.finite(q80) || q80 <= 0) q80 <- 1.0
      st <- raw_t * (scale_max * runif(1, 0.65, 1.35) / q80)
    }

    # Random dropout censoring calibrated to target_censor_prop
    if (target_censor_prop <= 0) {
      ct <- rep(Inf, arm_n[i])
    } else {
      med_t <- median(st)
      # Exponential censoring calibrated so P(C < T) ~ target_censor_prop
      c_rate <- (target_censor_prop / max(1 - target_censor_prop, 0.05)) / max(med_t, 1e-4)
      ct <- rexp(arm_n[i], rate = c_rate)
    }

    # Administrative censoring at study cutoff (FIXED: censors instead of dropping!)
    obs_time <- pmin(st, ct)
    status <- as.integer(st <= ct)

    admin_cut <- scale_max * runif(1, 0.85, 1.0)
    censored_at_cut <- obs_time > admin_cut
    obs_time[censored_at_cut] <- admin_cut
    status[censored_at_cut] <- 0L

    surv_list[[i]] <- data.frame(
      arm_id = i - 1L,
      treat = i,
      time = obs_time,
      status = status
    )
  }

  surv_df <- do.call(rbind, surv_list)
  arm_labels <- sample_clinical_arm_labels(narms)
  surv_df$arm_label <- factor(surv_df$treat, levels = seq_len(narms), labels = arm_labels)

  km_fit <- survival::survfit(survival::Surv(time, status) ~ arm_label, data = surv_df)

  # Build clean per-arm step dataframe
  km_data <- data.frame(
    Time = km_fit$time,
    Survival = km_fit$surv,
    Censtime = km_fit$n.censor,
    Events = km_fit$n.event,
    Nrisk = km_fit$n.risk,
    std.err = km_fit$std.err,
    upper = km_fit$upper,
    lower = km_fit$lower
  )

  if (!is.null(km_fit$strata)) {
    arm_idx <- unlist(lapply(seq_along(km_fit$strata), function(i) rep(i, km_fit$strata[i])))
  } else {
    arm_idx <- rep(1L, nrow(km_data))
  }
  km_data$arm_id <- arm_idx - 1L
  km_data$Treatment <- factor(arm_idx, levels = seq_len(narms), labels = arm_labels)

  # Prepend (0, 1) anchor per arm
  anchors <- data.frame(
    Time = rep(0, narms),
    Survival = rep(1, narms),
    Censtime = rep(0L, narms),
    Events = rep(0L, narms),
    Nrisk = arm_n,
    std.err = rep(0, narms),
    upper = rep(1, narms),
    lower = rep(1, narms),
    arm_id = seq_len(narms) - 1L,
    Treatment = factor(seq_len(narms), levels = seq_len(narms), labels = arm_labels)
  )
  km_data <- rbind(anchors, km_data)
  km_data <- km_data[order(km_data$arm_id, km_data$Time), ]
  rownames(km_data) <- NULL

  # Compute risk table at clean time breaks
  n_breaks <- sample(c(5, 6, 7), 1)
  step_size <- pretty(c(0, scale_max), n = n_breaks)
  risk_times <- step_size[step_size >= 0 & step_size <= scale_max * 1.05]
  if (length(risk_times) < 3) risk_times <- seq(0, scale_max, length.out = 5)

  risk_summary <- summary(km_fit, times = risk_times, extend = TRUE)

  list(
    surv_df = surv_df,
    km_fit = km_fit,
    km_data = km_data,
    narms = narms,
    arm_n = arm_n,
    arm_labels = arm_labels,
    time_unit = time_unit,
    scale_max = scale_max,
    risk_times = risk_times,
    risk_summary = risk_summary,
    difficulty_tags = unique(difficulty_tags)
  )
}
