#!/usr/bin/env Rscript

# Make a .csv.gz file out of all of the screen.py parquets in task=* subdirectories.
# Keep identifiers, the task folder name, gap columns, and geometry/energy
# status+error metadata. This version uses DuckDB to handle schema evolution.

suppressPackageStartupMessages(library(DBI))
suppressPackageStartupMessages(library(duckdb))

inpaths <- sort(Sys.glob("task=*/*.parquet"))
outpath <- "gpu-screen-pipeline-out.csv.gz"

sql_quote <- function(x) {
  paste0("'", gsub("'", "''", x, fixed = TRUE), "'")
}

con <- DBI::dbConnect(duckdb::duckdb(), dbdir = ":memory:")
on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)

if (file.exists(outpath)) {
  file.remove(outpath)
}

template_select <- "
SELECT
  CAST(NULL AS VARCHAR) AS ligand_SMILES,
  CAST(NULL AS VARCHAR) AS ligand_identifier,
  CAST(NULL AS VARCHAR) AS isomer,
  CAST(NULL AS VARCHAR) AS source_task,
  CAST(NULL AS VARCHAR) AS initial_geom_status,
  CAST(NULL AS VARCHAR) AS initial_geom_error,
  CAST(NULL AS VARCHAR) AS unoptimized_uma_ground_energy_status,
  CAST(NULL AS VARCHAR) AS unoptimized_uma_ground_energy_error,
  CAST(NULL AS VARCHAR) AS unoptimized_uma_triplet_energy_status,
  CAST(NULL AS VARCHAR) AS unoptimized_uma_triplet_energy_error,
  CAST(NULL AS DOUBLE) AS unoptimized_uma_gap,
  CAST(NULL AS VARCHAR) AS uma_optimized_geom_status,
  CAST(NULL AS VARCHAR) AS uma_optimized_geom_error,
  CAST(NULL AS VARCHAR) AS optimized_uma_ground_energy_status,
  CAST(NULL AS VARCHAR) AS optimized_uma_ground_energy_error,
  CAST(NULL AS VARCHAR) AS optimized_uma_triplet_energy_status,
  CAST(NULL AS VARCHAR) AS optimized_uma_triplet_energy_error,
  CAST(NULL AS DOUBLE) AS optimized_uma_gap
WHERE FALSE
"

query_body <- if (length(inpaths) == 0L) {
  template_select
} else {
  paste(
    "WITH template AS (",
    template_select,
    "),",
    "stacked AS (",
    "  SELECT * FROM template",
    "  UNION ALL BY NAME",
    "  SELECT",
    "    *,",
    "    CASE",
    "      WHEN task IS NULL THEN NULL",
    "      ELSE 'task=' || CAST(task AS VARCHAR)",
    "    END AS source_task",
    "  FROM read_parquet(",
    "    'task=*/*.parquet',",
    "    union_by_name = true,",
    "    hive_partitioning = true",
    "  )",
    ")",
    "SELECT",
    "  CAST(ligand_SMILES AS VARCHAR) AS ligand_SMILES,",
    "  CAST(ligand_identifier AS VARCHAR) AS ligand_identifier,",
    "  CAST(isomer AS VARCHAR) AS isomer,",
    "  CAST(source_task AS VARCHAR) AS source_task,",
    "  CAST(initial_geom_status AS VARCHAR) AS initial_geom_status,",
    "  CAST(initial_geom_error AS VARCHAR) AS initial_geom_error,",
    "  CAST(unoptimized_uma_ground_energy_status AS VARCHAR) AS unoptimized_uma_ground_energy_status,",
    "  CAST(unoptimized_uma_ground_energy_error AS VARCHAR) AS unoptimized_uma_ground_energy_error,",
    "  CAST(unoptimized_uma_triplet_energy_status AS VARCHAR) AS unoptimized_uma_triplet_energy_status,",
    "  CAST(unoptimized_uma_triplet_energy_error AS VARCHAR) AS unoptimized_uma_triplet_energy_error,",
    "  CAST(unoptimized_uma_gap AS DOUBLE) AS unoptimized_uma_gap,",
    "  CAST(uma_optimized_geom_status AS VARCHAR) AS uma_optimized_geom_status,",
    "  CAST(uma_optimized_geom_error AS VARCHAR) AS uma_optimized_geom_error,",
    "  CAST(optimized_uma_ground_energy_status AS VARCHAR) AS optimized_uma_ground_energy_status,",
    "  CAST(optimized_uma_ground_energy_error AS VARCHAR) AS optimized_uma_ground_energy_error,",
    "  CAST(optimized_uma_triplet_energy_status AS VARCHAR) AS optimized_uma_triplet_energy_status,",
    "  CAST(optimized_uma_triplet_energy_error AS VARCHAR) AS optimized_uma_triplet_energy_error,",
    "  CAST(optimized_uma_gap AS DOUBLE) AS optimized_uma_gap",
    "FROM stacked",
    "ORDER BY ligand_identifier, isomer, source_task"
  )
}

sql <- paste0(
  "COPY (",
  query_body,
  ") TO ",
  sql_quote(outpath),
  " (FORMAT csv, HEADER, COMPRESSION gzip)"
)

DBI::dbExecute(con, sql)