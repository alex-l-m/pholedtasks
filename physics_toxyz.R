#!/usr/bin/env Rscript

# Read the parquet files in <input_directory> and, for each (mol_id, geom)
# whose status == 'ok', write the geometry to its own .xyz file. The pipeline
# emits two geom columns (initial_geom, triplet_geom); the triplet one comes
# from a multi-output ase_task, so its status column has the joined name
# triplet_geom__triplet_energy_status.

library(tidyverse)
library(arrow)
library(glue)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop('Usage: physics_toxyz.R <input_directory>')
indir <- args[1L]

inpaths <- list.files(indir, pattern = '\\.parquet$', full.names = TRUE)
if (length(inpaths) == 0L) stop(glue('No .parquet files found in {indir}'))

outdir <- if (indir == '.') 'physics-out-xyz' else glue('{basename(indir)}-out-xyz')

geom_schema <- schema(
    mol_id = string(),
    initial_geom = string(),
    triplet_geom = string(),
    initial_geom_status = string(),
    triplet_geom__triplet_energy_status = string()
)

# Rename to a `<geom_type>.<value>` shape so a single pivot_longer with the
# `.value` sentinel can produce (geom_type, geom, status) in one step.
results <- open_dataset(inpaths, format = 'parquet', schema = geom_schema) |>
    select(mol_id, initial_geom, triplet_geom,
                 initial_geom_status, triplet_geom__triplet_energy_status) |>
    collect() |>
    rename(
        initial.geom = initial_geom,
        initial.status = initial_geom_status,
        triplet.geom = triplet_geom,
        triplet.status = triplet_geom__triplet_energy_status
    ) |>
    pivot_longer(
        -mol_id,
        names_sep = '\\.',
        names_to = c('geom_type', '.value')
    ) |>
    filter(status == 'ok', !is.na(geom), geom != '') |>
    mutate(
        mol_id_safe = str_replace_all(coalesce(mol_id, 'NA'), '[^A-Za-z0-9._-]+', '_'),
        filename = glue('{outdir}/{mol_id_safe}_{geom_type}_geom.xyz')
    )

unlink(outdir, recursive = TRUE)
dir.create(outdir)
walk2(results$geom, results$filename, write_file)
