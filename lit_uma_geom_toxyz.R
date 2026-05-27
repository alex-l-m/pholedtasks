#!/usr/bin/env Rscript

# Read the parquet files in <input_directory> and, for each (mol_id, geom)
# whose status == 'ok', write the geometry to its own .xyz file. The pipeline
# emits three geom columns (crystal_geom, ground_geom, triplet_geom); the
# ground/triplet ones come from multi-output ase_tasks, so their status columns
# have the joined names ground_geom__ground_geom_ground_energy_status and
# triplet_geom__triplet_geom_triplet_energy_status.

library(tidyverse)
library(arrow)
library(glue)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop('Usage: lit_uma_geom_toxyz.R <input_directory>')
indir <- args[1L]

inpaths <- list.files(indir, pattern = '\\.parquet$', full.names = TRUE)
if (length(inpaths) == 0L) stop(glue('No .parquet files found in {indir}'))

outdir <- if (indir == '.') 'lit_uma_geom-out-xyz' else glue('{basename(indir)}-out-xyz')

geom_schema <- schema(
    mol_id = string(),
    crystal_geom = string(),
    ground_geom = string(),
    triplet_geom = string(),
    crystal_geom_status = string(),
    ground_geom__ground_geom_ground_energy_status = string(),
    triplet_geom__triplet_geom_triplet_energy_status = string()
)

# Rename to a `<geom_type>.<value>` shape so a single pivot_longer with the
# `.value` sentinel can produce (geom_type, geom, status) in one step.
results <- open_dataset(inpaths, format = 'parquet', schema = geom_schema) |>
    select(mol_id, crystal_geom, ground_geom, triplet_geom,
                 crystal_geom_status,
                 ground_geom__ground_geom_ground_energy_status,
                 triplet_geom__triplet_geom_triplet_energy_status) |>
    collect() |>
    rename(
        crystal.geom = crystal_geom,
        crystal.status = crystal_geom_status,
        ground.geom = ground_geom,
        ground.status = ground_geom__ground_geom_ground_energy_status,
        triplet.geom = triplet_geom,
        triplet.status = triplet_geom__triplet_geom_triplet_energy_status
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
