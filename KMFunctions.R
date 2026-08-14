# Helper functions for KM plot simulation
# Author: Hugo Pedder
# Date: 2024/04/02

simulate_survival_time <- function(cum_hazard, time_grid) {
  u <- runif(1)  # Generate a uniform random number
  hazard_max <- max(cum_hazard)
  target_hazard <- u * hazard_max
  index <- which.min(abs(cum_hazard - target_hazard))
  return(time_grid[index])
}




######### Generate survival function ###########

pick_surv <- function(n,
                      maxtime,
                      pick
) {

  logp1 <- rnorm(1,0,0.3)
  logp2 <- rnorm(1,0,0.3)
  logp3 <- rnorm(1,0,0.3)

  nknots <- sample(1:8, 1)
  knotprob <- sort(rbeta(nknots, 1, 1))
  degree <- sample(1:4, 1)

  #hazard_rate <- rbeta(nknots+2, shape1=0.5, shape2=10)*5

  hazard_rate <- rbeta(1, shape1=0.5, shape2=10)
  for (rat in 1:(nknots+1)) {
    hazard_rate <- append(hazard_rate, exp(log(hazard_rate[rat]) + rnorm(1,0,1)))
  }


  # Exponential
  if (pick==1) {
    surv_times <- rexp(n, rate = exp(logp1))

    # Weibull
  } else if (pick==2) {
    surv_times <- rweibull(n, shape = exp(logp1),
                           scale =  exp(logp2))

    # Log-normal
  } else if (pick==3) {
    surv_times <- rlnorm(n, meanlog=exp(logp1),
                         sdlog = exp(logp2)
    )

    # Logistic
  } else if (pick==4) {
    surv_times <- abs(rlogis(n, location=exp(logp1),
                         scale = exp(logp2)
    ))

    # Gompertz
  } else if (pick==5) {
    surv_times <- rgompertz(n, shape = exp(logp1),
                            rate =  exp(logp2)
    )

    # Gamma
  } else if (pick==6) {
    surv_times <- rgamma(n, shape = exp(logp1),
                         rate =  exp(logp2)
    )

    # Generalized gamma
  } else if (pick==7) {
    surv_times <- rgengamma(n, mu=logp1,
                            sigma = exp(logp2),
                            Q=runif(1)
    )

    # M-spline
  } else if (pick==8) {

    time_grid <- seq(from=0, to=maxtime, length.out=n)

    # Interior knots must sit strictly inside the boundary, so drop any that
    # land on 0 or maxtime after quantile()
    knots <- quantile(time_grid, probs=knotprob)
    knots <- knots[knots > min(time_grid) & knots < max(time_grid)]

    # I-spline is the integral of the M-spline basis, so with non-negative
    # coefficients this gives a monotonically increasing cumulative hazard
    is_matrix <- splines2::iSpline(time_grid, knots=knots, degree=degree)

    # Random coefficients for the example, use meaningful values for actual simulations
    coefficients <- runif(ncol(is_matrix))

    # Calculate cumulative hazard function
    cum_hazard <- is_matrix %*% coefficients

    # Simualte survival
    surv_times <- sapply(1:n, function(x) simulate_survival_time(cum_hazard, time_grid))
    surv_times <- surv_times[!is.na(surv_times)]
    surv_times <- surv_times[surv_times!=0]


    # Piecewise exponential
  } else if (pick==9) {

    # Interior break points placed on the continuous range (0, maxtime).
    # NB: quantile(1:maxtime, ...) would truncate to integers, and gives
    # non-increasing break points whenever maxtime < 1
    break_points  <- c(0, knotprob * maxtime, maxtime)

    nint <- length(break_points) - 1

    surv_times <- vector()
    for (i in 1:n) {
      u <- runif(1)
      time <- NA

      for (j in 1:nint) {
        width <- break_points[j + 1] - break_points[j]

        # u <= S(interval end | survived to interval start) means the individual
        # survives this interval, so rescale u and move to the next one.
        # Otherwise the event falls inside this interval and we solve for it.
        if (u <= exp(-hazard_rate[j] * width)) {
          u <- u * exp(hazard_rate[j] * width)
        } else {
          time <- -log(u) / hazard_rate[j] + break_points[j]
          break
        }
      }

      # Survived every interval: extend the final hazard beyond maxtime rather
      # than leaving time undefined (or carried over from the previous i)
      if (is.na(time)) {
        time <- -log(u) / hazard_rate[nint] + break_points[nint + 1]
      }

      surv_times[i] <- time
    }

    # Fractional polynomial
  } else if (pick==10) {

  }

  return(surv_times)
}



generate_random_theme <- function() {

  # Define a vector of standard font families and select randomly
  standard_fonts <- c("sans", "serif", "mono")
  selected_font <- sample(standard_fonts, 1, prob=c(0.5,0.25,0.25))

  palecols <- c("white", "gray90", "#F0F0F0")
  paleprobs <- c(0.8, rep(0.1,2))
  darkcols <- c("black", "gray50", "gray80", "gray85", "gray90", "gray95")
  darkprobs <- c(0.75, rep(0.05,5))

  if (round(runif(1))==1) {
    theme(
      text = element_text(family = selected_font),
      plot.background = element_rect(fill = sample(palecols, 1, prob=paleprobs)),
      panel.background = element_rect(fill = sample(palecols, 1, prob=paleprobs)),
      panel.border = element_rect(fill = NA, color = sample(darkcols, 1, prob=darkprobs)),
      panel.grid.major = element_blank(),
      panel.grid.minor = element_blank(),
      axis.ticks = element_line(color = "black"),
      axis.ticks.length = unit(sample(1:5, 1), "mm"),
      axis.title.x = element_text(size = sample(10:22, 1), color = sample(darkcols, 1, prob=darkprobs)),
      axis.title.y = element_text(size = sample(10:22, 1), color = sample(darkcols, 1, prob=darkprobs)),
      axis.text.x = element_text(size = sample(8:22, 1), angle = sample(c(0, 45, 90), 1, prob=c(0.8,0.1,0.1))),
      axis.text.y = element_text(size = sample(8:22, 1), angle = sample(c(0, 45, 90), 1, prob=c(0.8,0.1,0.1))),
      legend.background = element_rect(fill = sample(palecols, 1, prob=paleprobs)),
      legend.position = sample(c("left", "right", "bottom", "top", "none"), 1),
      plot.margin = unit(c(1, 1, 1, 1) * sample(1:5, 1), "lines")
    )

  } else {
    themes <- list(theme_classic(), theme_bw(), theme_dark(), theme_gray(),
                   theme_light(), theme_minimal())

    sample(themes, 1, prob=c(0.75, rep(0.05, length(themes) - 1)))[[1]]
  }

}



# Function to generate random words
generate_random_words <- function(n, length) {
  letters_set <- "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
  numbers_set <- "0123456789"
  symbols_set <- "#$%&*()_+-="

  # Combine the character sets into a single string
  combined_set <- paste0(letters_set, numbers_set, symbols_set)

  sapply(1:n, function(x) paste(sample(strsplit(combined_set, "")[[1]], length, replace = TRUE), collapse = ""))
}

