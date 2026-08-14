# Plot KM

# Optional aspects
# Annotations: Box with text/numbers inside, No box with text/numbers, Line labels

# Which plotting engine to use (ggsurvplot=0, ggplot2=1)
#use.ggplot2 <- sample(c(0,1), 1, prob=c(0.5,0.5))
use.ggplot2 <- 0

# When TRUE, the randomised ggsurvplot options below are overridden with plain
# defaults (no p-value, no risk table, no CIs, grey palette). Set to FALSE to
# generate the full range of randomised plot styles.
plain.ggsurvplot <- FALSE

##### Using ggsurvplot ######

if (use.ggplot2==0) {

  # Display p-value
  disp.pval <- sample(c(0,1), 1, prob=c(0.8,0.2))
  pval <- round(rbeta(1, 1, 8),3)

  # P-value location
  pval.coord <- c(runif(1, min=0, max=max(km_data$Time)), # x location
                  runif(1, min=0, max=1)  # y location
                  )

  # Plot censoring ticks
  plotcens <- sample(c(0,1), size=1, prob=c(0.8, 0.2))

  # Display risk table
  risktab <- sample(c(TRUE,FALSE), 1, prob=c(0.5,0.5))
  if (risktab) {
    risktab <- sample(c("absolute", "percentage", "abs_pct", "nrisk_cumcensor", "nrisk_cumevents"), 1)
  }

  # Plot confidence intervals
  if (narms==1) {
    conf.int <- sample(c(0,1), size=1, prob=c(0.3, 0.7))
  } else {
    conf.int <- sample(c(0,1), size=1, prob=c(0.8, 0.2))
  }

  # Confidence interval alpha
  conf.int.alpha <- rtnorm(1, mean=0.5, sd=2, a=0, b=1)

  # Confidence interval style
  conf.int.style <- sample(c("ribbon", "step"), 1)

  # Median survival line
  surv.median.line <- sample(c("none", "hv", "h", "v"), 1, prob=c(0.7,0.3,0.02,0.02))

  # Y axis minimum
  ymin <- 0

  # Theme
  if (sample(c(0,1), 1, prob=c(0.7,0.3))) {
    r.theme <- generate_random_theme()
  } else {
    r.theme <- theme_survminer()
  }

  # Color palette
  colpal <- sample(c("hue", "grey",
                     rownames(brewer.pal.info),
                     "npg", "aaas", "nejm", "lancet", "jama", "jco", "ucscgb",
                     "d3", "locuszoom", "igv", "cosmic", "uchicago", "startrek",
                     "tron", "futurama", "rickandmorty", "simpsons", "flatui", "frontiers",
                     "gsea", "material"
                     ), 1)

  if (plain.ggsurvplot) {
    disp.pval <- FALSE
    pval.coord <- NULL
    risktab <- FALSE
    conf.int <- FALSE
    surv.median.line <- "none"
    colpal <- "grey"
  }

  g <- ggsurvplot(km_fit, pval=ifelse(disp.pval, pval, FALSE),
                  pval.coord=pval.coord,
                  risk.table = risktab,
                  conf.int = conf.int, conf.int.alpha=conf.int.alpha, conf.int.style=conf.int.style,
                  surv.median.line = surv.median.line,
                  palette=colpal)$plot

}



##### Using ggplot2 ######

if (use.ggplot2==1) {
  # Line widths
  lsize <- rtnorm(1, mean=1, sd=0.5, a=0.1, b=5)

  # Line type
  val <- sample(c(0,1), size=1, prob=c(0.2, 0.8))
  if (val) {
    lty <- sample(1:6, size=narms, replace = TRUE)
  } else {
    lty <- rep(sample(1:6, size=1, replace = TRUE), narms)
  }


  # Line color
  if (sample(c(0,1), 1)) {
    lcol <- randomcoloR::randomColor(count=narms)
  } else {
    colpal <- sample(rownames(brewer.pal.info), 1)
    lcol <- suppressWarnings(brewer.pal(narms, colpal))[1:narms]
  }

  # Display p-value
  pval <- 0

  # Plot censoring ticks
  plotcens <- sample(c(0,1), size=1, prob=c(0.8, 0.2))

  # Display risk table
  risktab <- 0

  # Plot confidence intervals
  conf.int <- 0

  # Size censoring ticks
  psize <- rtnorm(1, mean=2, sd=0.5, a=0.1, b=5)

  # Shape censoring ticks
  pty <- rep(sample(1:25, size=1, replace = TRUE), narms)

  # Color censoring ticks (not actually in use since color assumed to be same as lines)
  if (sample(c(0,1), 1)) {
    pcol <- randomcoloR::randomColor(count=1)
  } else {
    colpal <- sample(rownames(brewer.pal.info), 1)
    pcol <- suppressWarnings(brewer.pal(1, colpal))[1]
  }

  # Y axis minimum
  if (round(runif(1))) {
    ymin <- 0
  } else {
    ymin <- min(km_data$Survival)
  }

  # Theme
  r.theme <- generate_random_theme()

  # Title
  kmtit <- sample(c("",
                    paste(generate_random_words(length= sample(3:10, 1),
                                                n = sample(1:5, 1)),
                          collapse=" ")),
                  1)

  # Scale
  if (round(runif(1))) {
    scale <- 100
  } else {
    scale <- 1
  }
  km_data$Survival <- km_data$Survival*scale


  # Median survival line
  surv.median.line <- sample(c("none", "hv", "h", "v"), 1, prob=c(0.7,0.1,0.1,0.1))
  surv.med.x <- surv_median(km_fit)$median
  surv.med.y <- 0.5*scale

  # Median is undefined if the curve never drops below 50%, so drop the line
  if (any(is.na(surv.med.x))) {
    surv.median.line <- "none"
  }


  # Y axis
  ylab <- sample(c("",
                   paste(generate_random_words(length= sample(3:5, 1),
                                               n = sample(1:3, 1)),
                         collapse=" ")),
                 1)


  # X axis
  xlab <- sample(c("", "Time",
                   paste(generate_random_words(length= sample(3:5, 1),
                                               n = sample(1:3, 1)),
                         collapse=" ")),
                 1)


  # Legend label
  leglab <- generate_random_words(1, length=sample(3:10,1))



  ########### Create plot ##########

  g <- ggplot(km_data, aes(x=Time, y=Survival, linetype=Treatment, color=Treatment)) +
    geom_step(linewidth=lsize) +
    scale_linetype_manual(leglab, values = lty) +
    scale_color_manual(leglab, values=lcol) +
    ggtitle(kmtit) +
    ylab(ylab) +
    xlab(xlab) +
    scale_y_continuous(breaks=round(seq(0,
                                        max(km_data$Survival),
                                        length.out=sample(c(2,3,5,6,10),1)),
                                    2))

  # Limit y axis with coord cartesian
  g <- g +
    coord_cartesian(ylim=c(ymin, max(km_data$Survival)))

  #plot(g)

  #plotcens <- 1
  if (plotcens) {
    g <- g + geom_point(data=subset(km_data, Censtime>0),
                        size=psize,
                        color=pcol,
                        aes(
                          shape=Treatment)) +
      scale_shape_manual(leglab, values=pty)
  }


  # Add median survival lines
  if (surv.median.line!="none") {
    med.lty <- sample(1:6, size=1)

    extend.med <- sample(c(0,1),1, prob=c(0.8,0.2))
  }
  if (grepl("h", surv.median.line)) {

    if (extend.med) {
      g <- g + geom_hline(aes(yintercept=surv.med.y),
                          linetype=med.lty)
    } else {
      g <- g + geom_segment(aes(y=surv.med.y, yend=surv.med.y,
                                x=0, xend=surv.med.x[as.numeric(Treatment)]),
                            linetype=med.lty, color="black")
    }
  }
  if (grepl("v", surv.median.line)) {
    if (extend.med) {
      g <- g + geom_vline(aes(xintercept=surv.med.x[as.numeric(Treatment)]),
                          linetype=med.lty)
    } else {
      g <- g + geom_segment(aes(y=0, yend=surv.med.y,
                                x=surv.med.x[as.numeric(Treatment)],
                                xend=surv.med.x[as.numeric(Treatment)]),
                            linetype=med.lty, color="black")
    }
  }

}


################## Overall ##################

# Add theme
g <- g + r.theme

# Remove grid at random
if (sample(c(0,1), 1, prob=c(0.2, 0.8))) {
  g <- g + theme(panel.grid.major = element_blank(), panel.grid.minor = element_blank())
}

# plot(g)

