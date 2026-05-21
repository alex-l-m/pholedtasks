#!/usr/bin/env Rscript

# Using the parquet files, read the geometry columns and save all available
# .xyz files into a dedicated output directory. The pipeline emits two geometry
# columns: the rdkit-derived initial_geom and the tblite-optimized triplet_geom
# (produced together with triplet_energy by a multi-output ase_task, so its
# bookkeeping column is triplet_geom__triplet_energy_status).

suppressPackageStartupMessages(library(tidyverse))
suppressPackageStartupMessages(library(arrow))
suppressPackageStartupMessages(library(glue))

# Takes one command line argument: input directory
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) {
  stop("Usage: physics_tocsv.R <input_directory>")
}
indir <- args[1L]
inpaths <- list.files(indir, pattern = "\\.parquet$", full.names = TRUE)
if (! indir == ".") {
  # Safe version in case indir has a slash
  outdir <- glue("{basename(indir)}-out-xyz")
} else {
  outdir <- "physics-out-xyz"
} 

GEOM_SCHEMA <- arrow::schema(
    mol_id = string(),
    initial_geom = string(),
    triplet_geom = string(),
    initial_geom_status = string(),
    triplet_geom__triplet_energy_status = string()
)

ds <- open_dataset(inpaths, format = "parquet", schema = GEOM_SCHEMA) |>
    select(
        mol_id,
        initial_geom,
        triplet_geom,
        initial_geom_status,
        triplet_geom__triplet_energy_status
    )

raw_results <- collect(ds)

geoms <- raw_results |>
    select(mol_id, initial_geom, triplet_geom) |>
    pivot_longer(
        cols = c(initial_geom, triplet_geom),
        names_to = "geom_type",
        values_to = "geom"
    )

status <- raw_results |>
    select(
        mol_id,
        initial_geom_status,
        triplet_geom__triplet_energy_status
    ) |>
    rename(triplet_geom_status = triplet_geom__triplet_energy_status) |>
    pivot_longer(
        cols = c(initial_geom_status, triplet_geom_status),
        names_to = "geom_type",
        values_to = "status"
    ) |>
    mutate(geom_type = str_remove(geom_type, "_status$"))

results <- left_join(geoms, status, by = c("mol_id", "geom_type")) |>
    filter(status == "ok", !is.na(geom), geom != "") |>
    mutate(
        mol_id_safe = str_replace_all(
            coalesce(mol_id, "NA"),
            "[^A-Za-z0-9._-]+",
            "_"
        ),
        filename = glue("{outdir}/{mol_id_safe}_{geom_type}.xyz")
    )

if (dir.exists(outdir)) {
    unlink(outdir, recursive = TRUE)
}
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)

purrr::walk2(results$geom, results$filename, readr::write_file)
