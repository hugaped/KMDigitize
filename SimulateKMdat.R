# Set seed for reproducibility
#set.seed(890421)

#tictoc::tic()

######## Number of arms ########

probs <- c(0.25, 1, 0.5, 0.05, 0.01, 0.01, 0.01, 0.01)

narms <- sample(1:8, 1, prob = probs, replace=TRUE)
#narms <- 1
#narms <- 2


######## Number of individuals in arm 1 #############

armprob <- rbeta(1, 3, 10)

arm.n <- round(armprob*500)



######## Ratio of individuals between arms ##########

if (narms>1) {
  for (i in 2:narms) {

    # Generate a random number from the beta distribution
    random_prob <- rbeta(1, 5, 1)

    # Scale the random number to fit between 0.25 and 1
    ratio <- 0.25 + 0.75 * random_prob

    arm.n <- append(arm.n, round(ratio*arm.n[1]))
  }
}


########## Generate censoring info #############

censor.rate <- runif(1) * 0.01
#informative_censoring <- rbern(1, prob=0.3)
informative_censoring <- 0


########### Maximum duration for spline / time pieces ############

maxtime <- runif(1, 0.1, 100)


########## Distribution same or different between arms ############

samesurv <- sample(c(0,1), size=1, prob = c(0.7,0.3))
if (samesurv) {
  pick <- sample(1:9, 1) # Randomly pick SAME distribution
}


############ Generate KM data ##############

surv.df <- data.frame()
for (i in 1:narms) {
  # Generate survival times
  #surv_times <- rexp(arm.n[i], rate = 0.1) # Exponential distribution for simplicity

  if (!samesurv) {
    pick <- sample(1:9, 1) # Randomly pick DIFFERENT distribution
  }
  surv_times <- pick_surv(arm.n[i], pick=pick, maxtime=maxtime)

  # Simulate censoring times
  if (informative_censoring) {
    # Informative censoring: censoring time depends on survival time
    censoring_times <- surv_times * runif(arm.n[i], min = 0, max = censor.rate)
  } else {
    # Non-informative censoring: constant censoring time
    max_time <- quantile(surv_times, 1 - censor.rate)
    censoring_times <- runif(arm.n[i], min = 0, max = max_time)
  }

  # Ensure that censoring and survival times have the same length
  if (length(censoring_times) != length(surv_times)) {
    if (length(censoring_times) < length(surv_times)) {
      surv_times <- surv_times[1:length(censoring_times)]
    } else {
      censoring_times <- censoring_times[1:length(surv_times)]
    }
  }

  # Create survival object. The observed time is whichever of the event and
  # censoring times comes first; an event is only seen if it precedes censoring
  surv_obj <- Surv(time = pmin(surv_times, censoring_times),
                   event = censoring_times>surv_times)

  surv.df <- rbind(surv.df, cbind(surv_obj, treat=rep(i, length(surv_obj))))
}



########## Cutoff due to study duration ##########

probcut <- rbeta(1, 3, 2)
timecut <- max(surv.df$time)*probcut
surv.df <- subset(surv.df, time<timecut)




########## KM fit and plot ###########

# Fit Kaplan-Meier survival curve
km_fit <- survfit(Surv(time, status) ~ treat, data=surv.df)

# Plot Kaplan-Meier curve
#plot(km_fit, xlab = "Time", ylab = "Survival Probability", main = "Kaplan-Meier Survival Curve")
# Need to look at https://github.com/therneau/survival/blob/master/R/plot.survfit.R to
#find out what the actual x and y coordinates are

km_data <- data.frame(
  Time = km_fit$time,
  Survival = km_fit$surv,
  Censtime = km_fit$n.censor,
  std.err = km_fit$std.err,
  upper = km_fit$upper,
  lower = km_fit$lower
)

if (!is.null(km_fit$strata)) {
  km_data <- km_data %>%
    mutate(Treatment = as.vector(unlist(sapply(seq_along(km_fit$strata), function(i) rep(i, km_fit$strata[i])))))
} else {
  km_data <- km_data %>%
    mutate(Treatment = 1)
}


# Add S at time=0
# for (t in seq_along(unique(km_data$Treatment))) {
#   km_data <- km_data %>%
#     add_row(Time=0, Survival=1, Censtime=0, Treatment=unique(km_data$Treatment)[t]) %>%
#     arrange(Treatment, Survival, Time)
# }

km_data <- km_data %>%
  group_by(Treatment) %>%
  group_modify(
    #~ add_row(Time=0, Survival=1, Censtime=0, Treatment=1, .before=0)
    ~ add_row(.x, Time=0, Survival=1, Censtime=0, std.err=0, upper=1, lower=1, .before=0)
  ) %>%
  ungroup() %>%
  mutate(Treatment=factor(Treatment,
                          labels=replicate(n_distinct(km_data$Treatment),
                                           generate_random_words(1, sample(1:10, 1)))
                          )
         )


# ggplot(km_data, aes(x=Time, y=Survival, linetype=Treatment, color=Treatment)) +
#   geom_step(size=1) +
#   geom_point(data=subset(km_data, Censtime==1))
#   labs(title = "Kaplan-Meier Survival Curve",
#        x = "Time",
#        y = "Survival Probability") +
#   theme_minimal() +
#   coord_cartesian(ylim=c(0,1))



  #tictoc::toc()
