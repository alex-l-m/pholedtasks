# Using the parquet files from the run, read only the files
# containing molecular geometries and save them as .xyz files
library(tidyverse)
library(arrow)
library(glue)

geom_cols <- arrow::schema(
    mol_id = string(),
    crystal_geom = string(),
    embed_geom = string(),
    optimized_crystal_geom = string(),
    optimized_embed_geom = string(),
    crystal_geom_status = string(),
    embed_geom_status = string(),
    optimized_crystal_geom__optimized_crystal_uma_triplet_energy_status = string(),
    optimized_embed_geom__optimized_embed_uma_triplet_energy_status = string()
)

inpaths <- Sys.glob("*.parquet")
ds <- open_dataset(inpaths, format = "parquet", schema = geom_cols) |>
    # Only include molecules with all four geometries present
    filter(
        crystal_geom_status == "ok",
        embed_geom_status == "ok",
        optimized_crystal_geom__optimized_crystal_uma_triplet_energy_status == "ok",
        optimized_embed_geom__optimized_embed_uma_triplet_energy_status == "ok"
    ) |>
    select(
        mol_id,
        crystal_geom,
        embed_geom,
        optimized_crystal_geom,
        optimized_embed_geom
    )

df_wide <- dplyr::collect(ds)
outdir <- "xyz"
df <- df_wide |>
    pivot_longer(cols = -mol_id, names_to = "geom_type", values_to = "geom") |>
    mutate(filename = glue("{outdir}/{mol_id}_{geom_type}.xyz"))

# Create the output directory (or if it already exists, delete it along with its contents)
if (dir.exists(outdir)) {
    unlink(outdir, recursive = TRUE)
}
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)

# Save the contents of each column with a .xyz extension
with(df, walk2(geom, filename, write_file))
