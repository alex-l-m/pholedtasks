# Using the parquet files from screen.py, read the geometry columns, and for
# each optimized geometry for a molecule where the gap passed the cutoff, save
# .xyz files into a dedicated output directory.

suppressPackageStartupMessages(library(tidyverse))
suppressPackageStartupMessages(library(arrow))
suppressPackageStartupMessages(library(glue))

outdir <- "xyz_screen"
inpaths <- Sys.glob("task=optimized_uma_gap_ge_2p8/*.parquet")

GEOM_SCHEMA <- arrow::schema(
    ligand_identifier = string(),
    isomer = string(),
    uma_optimized_geom = string(),
    uma_optimized_geom__optimized_uma_triplet_energy_status = string()
)

ds <- open_dataset(inpaths, format = "parquet", schema = GEOM_SCHEMA) |>
    select(
        ligand_identifier,
        isomer,
        uma_optimized_geom,
        uma_optimized_geom__optimized_uma_triplet_energy_status
    )

raw_results <- collect(ds)
results <- raw_results |>
    filter(
        uma_optimized_geom__optimized_uma_triplet_energy_status == "ok",
        !is.na(uma_optimized_geom),
        uma_optimized_geom != ""
    ) |>
    mutate(filename = glue("{outdir}/{ligand_identifier}_{isomer}.xyz"))

if (dir.exists(outdir)) {
    unlink(outdir, recursive = TRUE)
}
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)

write_csv(results, "screen_xyz_metadata.csv")

with(results, purrr::walk2(uma_optimized_geom, filename, write_file))
