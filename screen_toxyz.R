# Using the parquet files from screen.py, read the geometry columns, and for
# each optimized geometry for a molecule where the gap passed the cutoff, save
# .xyz files into a dedicated output directory.

suppressPackageStartupMessages(library(tidyverse))
suppressPackageStartupMessages(library(arrow))
suppressPackageStartupMessages(library(glue))

energy_cutoff <- 2.8

outdir <- "xyz_screen"
inpaths <- Sys.glob("task=*/*.parquet")

GEOM_SCHEMA <- arrow::schema(
    ligand_identifier = string(),
    isomer = string(),
    optimized_uma_gap = double(),
    uma_optimized_geom = string(),
    uma_optimized_geom_status = string()
)

ds <- open_dataset(inpaths, format = "parquet", schema = GEOM_SCHEMA) |>
    filter(optimized_uma_gap >= energy_cutoff) |>
    select(
        ligand_identifier,
        isomer,
        uma_optimized_geom,
        uma_optimized_geom_status
    )

raw_results <- collect(ds)
results <- raw_results |>
    filter(
        uma_optimized_geom_status == "ok",
        !is.na(uma_optimized_geom),
        uma_optimized_geom != ""
    ) |>
    mutate(
        ligand_identifier_safe = str_replace_all(coalesce(ligand_identifier, "NA"), "[^A-Za-z0-9._-]+", "_"),
        isomer_safe = str_replace_all(coalesce(isomer, "NA"), "[^A-Za-z0-9._-]+", "_"),
        filename = glue("{outdir}/{ligand_identifier_safe}_{isomer_safe}.xyz")
    ) |>
    select(-ligand_identifier_safe, -isomer_safe)

if (dir.exists(outdir)) {
    unlink(outdir, recursive = TRUE)
}
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)

write_csv(results, "screen_xyz_metadata.csv")

purrr::walk2(results$uma_optimized_geom, results$filename, write_file)

