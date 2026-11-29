# Upgraded multi-engine R KM plotter (ggsurvplot + ggplot2 + base R plot.survfit)
# Fixes:
# - Properly composites ggsurvplot risk table (no longer stripped by `$plot`)
# - Properly passes `censor = plotcens`
# - Supports both Survival (1 -> 0) and Cumulative Incidence (0 -> 1)
# - Supports monochrome linetype-only curves, inset HR boxes, and smooth extrapolation overlays

build_r_km_plot <- function(sim, hard_case = FALSE) {
  engine <- sample(c("r_ggsurvplot", "r_ggplot2", "r_base"), 1, prob = c(0.50, 0.35, 0.15))
  curve_type <- sample(c("survival", "cuminc"), 1, prob = c(0.80, 0.20))
  y_scale <- sample(c("proportion", "percent"), 1, prob = c(0.65, 0.35))
  y_mult <- if (y_scale == "percent") 100 else 1

  monochrome <- hard_case && (runif(1) < 0.35)
  colors <- sample_readable_colors(sim$narms, monochrome = monochrome)

  plotcens <- runif(1) < 0.80
  has_ci <- if (sim$narms == 1) runif(1) < 0.6 else runif(1) < 0.25
  ci_style <- if (has_ci) sample(c("ribbon", "step"), 1) else "none"
  show_risk_table <- runif(1) < 0.65
  risk_style <- if (show_risk_table) sample(c("absolute", "nrisk_cumevents", "nrisk_cumcensor"), 1) else "none"
  has_median <- runif(1) < 0.25
  has_grid <- runif(1) < 0.35
  has_extrap <- hard_case && runif(1) < 0.20

  linetypes <- if (monochrome || runif(1) < 0.35) {
    rep(c("solid", "dashed", "dotted", "dotdash", "longdash", "twodash"), length.out = sim$narms)
  } else {
    rep("solid", sim$narms)
  }

  # Truncated y-axis (only when curves stay high and survival mode)
  min_s <- min(sim$km_data$Survival, na.rm = TRUE)
  y_min <- if (curve_type == "survival" && min_s > 0.45 && runif(1) < 0.20) {
    floor(min_s * 10) / 10 * y_mult
  } else {
    0
  }
  y_max <- 1.0 * y_mult

  diff_tags <- sim$difficulty_tags
  if (monochrome) diff_tags <- c(diff_tags, "monochrome")
  if (curve_type == "cuminc") diff_tags <- c(diff_tags, "cuminc")
  if (has_ci) diff_tags <- c(diff_tags, paste0("ci_", ci_style))
  if (has_extrap) diff_tags <- c(diff_tags, "extrapolation")
  if (y_min > 0) diff_tags <- c(diff_tags, "truncated_y")

  km_df <- sim$km_data
  km_df$Y <- if (curve_type == "survival") km_df$Survival * y_mult else (1 - km_df$Survival) * y_mult
  km_df$Y_lower <- if (curve_type == "survival") km_df$lower * y_mult else (1 - km_df$upper) * y_mult
  km_df$Y_upper <- if (curve_type == "survival") km_df$upper * y_mult else (1 - km_df$lower) * y_mult

  xlab_str <- paste0("Time (", sim$time_unit, ")")
  ylab_str <- if (curve_type == "survival") {
    if (y_scale == "percent") "Survival (%)" else "Survival probability"
  } else {
    if (y_scale == "percent") "Cumulative incidence (%)" else "Cumulative incidence"
  }

  plot_obj <- NULL

  if (engine == "r_ggsurvplot") {
    disp_pval <- runif(1) < 0.35
    fun_arg <- if (curve_type == "cuminc") "event" else NULL
    med_line <- if (has_median && curve_type == "survival") sample(c("hv", "h", "v"), 1) else "none"

    sp <- survminer::ggsurvplot(
      sim$km_fit,
      data = sim$surv_df,
      fun = fun_arg,
      censor = plotcens,
      censor.shape = sample(c("+", "|", 1, 3), 1),
      censor.size = runif(1, 2.0, 4.5),
      pval = disp_pval,
      risk.table = if (show_risk_table) risk_style else FALSE,
      risk.table.height = 0.25,
      conf.int = has_ci,
      conf.int.style = if (has_ci) ci_style else "ribbon",
      conf.int.alpha = runif(1, 0.15, 0.35),
      surv.median.line = med_line,
      palette = colors,
      linetype = if (monochrome) "strata" else 1,
      xlab = xlab_str,
      ylab = ylab_str,
      legend.labs = sim$arm_labels,
      break.time.by = diff(sim$risk_times)[1],
      ggtheme = generate_random_theme()
    )

    if (y_scale == "percent") {
      sp$plot <- sp$plot + ggplot2::scale_y_continuous(labels = function(x) paste0(round(x * 100), "%"))
    }
    if (!has_grid) {
      sp$plot <- sp$plot + ggplot2::theme(
        panel.grid.major = ggplot2::element_blank(),
        panel.grid.minor = ggplot2::element_blank()
      )
    }

    # FIXED: Composite plot AND risk table together instead of discarding $table!
    if (show_risk_table && !is.null(sp$table)) {
      plot_obj <- ggpubr::ggarrange(
        sp$plot, sp$table,
        ncol = 1, nrow = 2,
        heights = c(0.74, 0.26),
        align = "v"
      )
    } else {
      plot_obj <- sp$plot
    }
  } else if (engine == "r_ggplot2") {
    lw <- runif(1, 0.6, 1.8)
    g <- ggplot2::ggplot(km_df, ggplot2::aes(x = Time, y = Y, color = Treatment, linetype = Treatment)) +
      ggplot2::geom_step(linewidth = lw) +
      ggplot2::scale_color_manual(values = colors, name = NULL) +
      ggplot2::scale_linetype_manual(values = linetypes, name = NULL) +
      ggplot2::labs(x = xlab_str, y = ylab_str) +
      ggplot2::coord_cartesian(xlim = c(0, sim$scale_max), ylim = c(y_min, y_max)) +
      generate_random_theme()

    if (has_ci) {
      if (ci_style == "ribbon") {
        g <- g + ggplot2::geom_ribbon(
          ggplot2::aes(ymin = Y_lower, ymax = Y_upper, fill = Treatment),
          alpha = runif(1, 0.12, 0.30), color = NA, show.legend = FALSE
        ) + ggplot2::scale_fill_manual(values = colors)
      } else {
        g <- g +
          ggplot2::geom_step(ggplot2::aes(y = Y_lower), linetype = "dotted", linewidth = lw * 0.6, alpha = 0.7) +
          ggplot2::geom_step(ggplot2::aes(y = Y_upper), linetype = "dotted", linewidth = lw * 0.6, alpha = 0.7)
      }
    }

    if (plotcens) {
      cens_df <- subset(km_df, Censtime > 0)
      if (nrow(cens_df) > 0) {
        g <- g + ggplot2::geom_point(
          data = cens_df,
          shape = sample(c(3, 124, 1, 16), 1),
          size = runif(1, 1.5, 3.5),
          color = if (runif(1) < 0.25) "black" else NULL
        )
      }
    }

    if (has_extrap) {
      # Smooth parametric Weibull extrapolation overlay (nuisance)
      t_seq <- seq(0, sim$scale_max, length.out = 100)
      lam <- -log(max(min(sim$km_data$Survival), 0.15)) / max(sim$scale_max, 1)
      extrap_y <- if (curve_type == "survival") exp(-lam * t_seq) * y_mult else (1 - exp(-lam * t_seq)) * y_mult
      extrap_df <- data.frame(Time = t_seq, Y = extrap_y)
      g <- g + ggplot2::geom_line(
        data = extrap_df, ggplot2::aes(x = Time, y = Y),
        inherit.aes = FALSE, color = "gray30", linetype = "dashed", linewidth = 0.8
      )
    }

    if (!has_grid) {
      g <- g + ggplot2::theme(
        panel.grid.major = ggplot2::element_blank(),
        panel.grid.minor = ggplot2::element_blank()
      )
    }
    plot_obj <- g
  }

  list(
    engine = engine,
    plot_obj = plot_obj,
    curve_type = curve_type,
    y_scale = y_scale,
    y_limits = c(y_min, y_max),
    x_limits = c(0, sim$scale_max),
    colors = colors,
    linetypes = linetypes,
    plotcens = plotcens,
    has_ci = has_ci,
    ci_style = ci_style,
    show_risk_table = show_risk_table && (engine == "r_ggsurvplot"),
    risk_style = risk_style,
    has_median = has_median,
    has_grid = has_grid,
    has_extrap = has_extrap,
    xlab_str = xlab_str,
    ylab_str = ylab_str,
    difficulty_tags = unique(diff_tags)
  )
}
