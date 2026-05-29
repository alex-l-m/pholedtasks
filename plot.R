library(tidyverse)
library(cowplot)
library(tidymodels)
library(ggrepel)
library(robustbase)
library(glue)
theme_set(theme_cowplot() +
          theme(
                # Opaque background
                plot.background = element_rect(fill = 'white', color = NA)))
powerpoint_half_width <- unit(5.68, 'in')
powerpoint_height <- unit(4.76, 'in')
powerpoint_full_width <- unit(11.49, 'in')

wavelength2energy <- function(x)
{
  # https://www.wolframalpha.com/input?i=energy+of+a+photon+with+wavelength+x+nm
  joules <- 19864458571489287/(100000000000000000000000000000000 * x)
  # https://www.wolframalpha.com/input?i=convert+x+joules+to+eV
  ev <- (5000000000000000000000000000 * joules)/801088317
  return(ev)
}

library(readr)

csv_path <- "combined_results.csv"

# Read only the header to get the actual column names (fast)
nms <- names(read_csv(csv_path, n_max = 0, show_col_types = FALSE))

# Explicitly typed columns you care about
base_cols <- list(
  mol_id = col_character(),
  doi = col_character(),

  wavelength = col_double(),
  plqy = col_double(),
  lifetime = col_double(),
  deposition_number = col_double(),

  csd_refcode = col_character(),
  csd_doi = col_character(),
  structure_entry = col_character(),
  structure_path = col_character(),

  formal_charge = col_double(),
  formulas_match = col_logical(),
  structures_match = col_logical(),

  initial_geom = col_character(),

  # These are used later in computed_gap; strongly recommend typing them explicitly
  ground_energy = col_double(),
  triplet_energy = col_double(),

  # Your "extra" columns
  unoptimized_uma_ground_energy = col_double(),
  unoptimized_uma_triplet_energy = col_double(),
  uma_optimized_geom = col_character(),
  optimized_uma_ground_energy = col_double(),
  optimized_uma_triplet_energy = col_double(),
  uma_geom_orca_ground_energy = col_double(),
  uma_geom_orca_triplet_energy = col_double()
)

# IMPORTANT: avoid errors if some "extra" columns are absent in a given file
base_cols <- base_cols[names(base_cols) %in% nms]

# Suffix-driven typing (expand to real names; no tidyselect inside cols())
status_cols   <- grep("_status$",   nms, value = TRUE)
error_cols    <- grep("_error$",    nms, value = TRUE)
walltime_cols <- grep("_walltime$", nms, value = TRUE)

suffix_cols <- c(
  setNames(rep(list(col_character()), length(status_cols)),   status_cols),
  setNames(rep(list(col_character()), length(error_cols)),    error_cols),
  setNames(rep(list(col_double()),    length(walltime_cols)), walltime_cols)
)

# Combine; if there are duplicates, keep the last definition
spec_list <- c(base_cols, suffix_cols)
spec_list <- spec_list[!duplicated(names(spec_list), fromLast = TRUE)]

results_cols <- do.call(cols, c(list(.default = col_guess()), spec_list))
# If you want unknown columns to always come in as character instead of guessing:
# results_cols <- do.call(cols, c(list(.default = col_character()), spec_list))

results <- read_csv(csv_path, col_types = results_cols) |>
    filter(structures_match, formulas_match)
# Make a directory to store xyz files (it may already exist)
dir.create('xyz_files', showWarnings = FALSE)
# Delete any xyz files that it currently contains
dump <- file.remove(Sys.glob('xyz_files/*.xyz'))
# Write all of the xyz files in the geometry column
has_geom <- results |>
    filter(!is.na(initial_geom)) |>
    mutate(xyz_path = file.path('xyz_files', glue('{mol_id}.xyz')))
dump <- mapply(write_file, has_geom$initial_geom, has_geom$xyz_path)

phos_energy_comparison_tbl <- results |>
    mutate(
        experimental_phos_energy = wavelength2energy(wavelength),
        computed_gap = triplet_energy - ground_energy
    ) |>
    select(
        mol_id,
        experimental_phos_energy,
        computed_gap
    ) |>
    filter(!is.na(experimental_phos_energy) & !is.na(computed_gap)) |>
    # Calibrate the computed gap through a robust linear fit
    mutate(calibrated_gap = predict(lmrob(experimental_phos_energy ~ computed_gap)))

phos_energy_comparison_plt <- phos_energy_comparison_tbl |>
    ggplot(aes(x = experimental_phos_energy, y = calibrated_gap, label = mol_id)) +
    geom_abline(slope = 1, intercept = 0) +
    geom_point() +
    geom_smooth(method = lmrob, se = FALSE, color = 'blue') +
    coord_obs_pred()
ggsave('phos_energy_comparison_plot.png', phos_energy_comparison_plt, width = powerpoint_half_width, height = powerpoint_height)

cutoff <- wavelength2energy(440)
property_selected <- phos_energy_comparison_tbl |>
    # Select for the computed property greater than the cutoff
    filter(calibrated_gap >= cutoff)
nselected <- nrow(property_selected)
selections <- bind_rows(
    cutoff=property_selected,
    unselected=phos_energy_comparison_tbl,
    .id = 'selection_method')
selection_plt <- selections |>
    ggplot(aes(experimental_phos_energy, color = selection_method)) +
    # Plot location of cutoff
    geom_vline(xintercept = cutoff, linetype = 'dashed') +
    geom_density() +
    theme(legend.position = 'bottom')
ggsave('selection_comparison_plot.png', selection_plt, width = powerpoint_half_width, height = powerpoint_height)

# Walltimes for all steps
walltimes_long <- results |>
    select(mol_id, ends_with('_walltime')) |>
    pivot_longer(
        cols = -mol_id,
        names_to = 'column_name',
        values_to = 'walltime'
    ) |>
    mutate(step = str_remove(column_name, '_walltime$')) |>
    select(mol_id, step, walltime)

# Status for all steps
statuses_long <- results |>
    select(mol_id, ends_with('_status')) |>
    pivot_longer(
        cols = -mol_id,
        names_to = 'column_name',
        values_to = 'status'
    ) |>
    mutate(step = str_remove(column_name, '_status$')) |>
    select(mol_id, step, status)

# Join
metrics <- walltimes_long |>
    left_join(statuses_long, by = c('mol_id', 'step'))

    
# FD binwidth rule
fd_binwidth <- function(x) 2 * IQR(x) / (length(x)^(1/3))
# Histograms of times for each step
time_hist <- metrics |>
    filter(status == 'ok') |>
    ggplot(aes(x = walltime)) +
    geom_histogram(binwidth = fd_binwidth) +
    facet_wrap(~step, scales = 'free') +
    labs(x = 'Walltime', y = 'Count')

ggsave('time_histograms.png', time_hist, width = powerpoint_full_width, height = powerpoint_height)

write_csv(metrics, 'timings.csv')
