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

results <- read_csv('out.csv', col_types = cols( 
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
    initial_geom_status = col_character(), 
    initial_geom_error = col_character(), 
    initial_geom_walltime = col_double(), 
    ground_energy = col_double(), 
    ground_energy_status = col_character(), 
    ground_energy_error = col_character(), 
    ground_energy_walltime = col_double(), 
    triplet_energy = col_double(), 
    triplet_energy_status = col_character(), 
    triplet_energy_error = col_character(), 
    triplet_energy_walltime = col_double() 
)) 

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
