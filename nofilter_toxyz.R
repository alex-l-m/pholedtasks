#!/usr/bin/env Rscript

# Using the parquet files from nofilter.py, read the geometry columns and save
# all available .xyz files into a dedicated output directory.

suppressPackageStartupMessages(library(tidyverse))
suppressPackageStartupMessages(library(arrow))
suppressPackageStartupMessages(library(glue))

outdir <- "xyz_nofilter"
inpaths <- Sys.glob("*.parquet")

GEOM_SCHEMA <- arrow::schema(
    ligand_identifier = string(),
    isomer = string(),
    initial_geom = string(),
    uma_optimized_geom = string(),
    initial_geom_status = string(),
    uma_optimized_geom__optimized_uma_triplet_energy_status = string()
)

ds <- open_dataset(inpaths, format = "parquet", schema = GEOM_SCHEMA) |>
    select(
        ligand_identifier,
        isomer,
        initial_geom,
        uma_optimized_geom,
        initial_geom_status,
        uma_optimized_geom__optimized_uma_triplet_energy_status
    )

raw_results <- collect(ds)

geoms <- raw_results |>
    select(ligand_identifier, isomer, initial_geom, uma_optimized_geom) |>
    pivot_longer(
        cols = c(initial_geom, uma_optimized_geom),
        names_to = "geom_type",
        values_to = "geom"
    )

status <- raw_results |>
    select(
        ligand_identifier,
        isomer,
        initial_geom_status,
        uma_optimized_geom__optimized_uma_triplet_energy_status
    ) |>
    rename(
        uma_optimized_geom_status = uma_optimized_geom__optimized_uma_triplet_energy_status
    ) |>
    pivot_longer(
        cols = c(initial_geom_status, uma_optimized_geom_status),
        names_to = "geom_type",
        values_to = "status"
    ) |>
    mutate(geom_type = str_remove(geom_type, "_status$"))

results <- left_join(
    geoms,
    status,
    by = c("ligand_identifier", "isomer", "geom_type")
) |>
    filter(status == "ok", !is.na(geom), geom != "") |>
    mutate(
        ligand_identifier_safe = str_replace_all(
            coalesce(ligand_identifier, "NA"),
            "[^A-Za-z0-9._-]+",
            "_"
        ),
        isomer_safe = str_replace_all(
            coalesce(isomer, "NA"),
            "[^A-Za-z0-9._-]+",
            "_"
        ),
        filename = glue("{outdir}/{ligand_identifier_safe}_{isomer_safe}_{geom_type}.xyz")
    )

if (dir.exists(outdir)) {
    unlink(outdir, recursive = TRUE)
}
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)

purrr::walk2(results$geom, results$filename, readr::write_file)
