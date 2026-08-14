# Run simulation
# Author: Hugo Pedder
# Date: 2024/04/02

library(extraDistr)
library(survival)
library(tidyverse)
library(stringi)
library(flexsurv)
library(magick)
library(survminer)
library(RColorBrewer)

# Function definitions used by SimulateKMdat.R and PlotKM.R
source("KMFunctions.R")

nsims <- 100

# Output directories
dir.create("csvdat", showWarnings = FALSE)
dir.create("plots", showWarnings = FALSE)

output <- data.frame()
datlist <- list()
pb <- txtProgressBar(min = 0, max = nsims, initial = 0, style=3)

for (sim in 1:nsims) {
  setTxtProgressBar(pb,sim)
  source("SimulateKMdat.R")
  source("PlotKM.R")

  # Append plot data with options that could be selected on digitizer
  simdat <- list(km_data=km_data,
                 sim=sim,
                 plotcens=plotcens,
                 risktab=risktab,
                 narms=narms,
                 conf.int=conf.int,
                 ymin=ymin,
                 surv.median.line=surv.median.line
  )

  datlist[[length(datlist)+1]] <- simdat

  # Geri .csv
  tempdat <- km_data %>%
    select(Time, Survival) %>%
    write.csv(paste0("csvdat/test", sim, ".csv"), row.names = FALSE)

  # Randomly select resolution
  res <- rtnorm(1, mean=500, sd=100, a=72, b=800) # in DPI

  # Randomly select width and height ratio
  # rat <- exp(rnorm(1, 0, 0.1))
  # size <- runif(1, min=300, max=500) * res

  width <- sample(seq(4, 10, by = 0.5), 1)  # width in inches

  rat <- exp(rnorm(1, 0, 0.1)) # Aspect ratio
  height <- rat * width

  # Randomly select quality
  quality <- rtnorm(1, mean=90, sd=20, a=60, b=100)

  # Save output
  output <- rbind(output,
                  data.frame(width=width, height=height, quality=quality, res=res))

  file <- paste0("plots/test", sim, ".jpg")
  ggsave(filename=file, plot=g, device="jpeg",
         width=width, height=height,
         dpi=res,
         quality=quality)

  # Add rotation using magick
  if (sample(c(0,1), 1, prob = c(0.6, 0.4))) {

    # Rotation
    rot <- rtnorm(1, mean=0, sd=1, a=-5, b=5)

    plot_image <- image_read(file)  # Read the image
    rotated_plot <- image_rotate(plot_image,
                                 degrees=rot
                                 )

    # Save or display the rotated image
    image_write(rotated_plot, file)
  }

  # Optional - convert to grayscale and resize
  plot_image <- image_read(file) %>%  # Read the image
    #image_convert(colorspace = 'gray') %>%
    image_resize("800x800!") %>%
    image_write(file)
}

# End progress bar
close(pb)


