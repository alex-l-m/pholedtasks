#!/usr/bin/env Rscript

# Make a .csv.gz file out of all of the nofilter.py parquets in the working
# directory. Keep identifiers, the computed energy columns, and the
# geometry/energy status+error metadata. Multi-output geomscreen tasks key
# bookkeeping columns by the joined output-column name, e.g.
# uma_optimized_geom__optimized_uma_triplet_energy_status/error.

suppressPackageStartupMessages(library(DBI))
suppressPackageStartupMessages(library(duckdb))

inpaths <- sort(Sys.glob("*.parquet"))
outpath <- "gpu-nofilter-pipeline-out.csv.gz"

sql_quote <- function(x) {
  paste0("'", gsub("'", "''", x, fixed = TRUE), "'")
}

con <- DBI::dbConnect(duckdb::duckdb(), dbdir = ":memory:")
on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)

if (file.exists(outpath)) {
  file.remove(outpath)
}

template_select <- paste(
  "SELECT",
  "  CAST(NULL AS VARCHAR) AS ligand_SMILES,",
  "  CAST(NULL AS VARCHAR) AS ligand_identifier,",
  "  CAST(NULL AS VARCHAR) AS isomer,",
  "  CAST(NULL AS VARCHAR) AS initial_geom_status,",
  "  CAST(NULL AS VARCHAR) AS initial_geom_error,",
  "  CAST(NULL AS DOUBLE) AS unoptimized_uma_ground_energy,",
  "  CAST(NULL AS VARCHAR) AS unoptimized_uma_ground_energy_status,",
  "  CAST(NULL AS VARCHAR) AS unoptimized_uma_ground_energy_error,",
  "  CAST(NULL AS DOUBLE) AS unoptimized_uma_triplet_energy,",
  "  CAST(NULL AS VARCHAR) AS unoptimized_uma_triplet_energy_status,",
  "  CAST(NULL AS VARCHAR) AS unoptimized_uma_triplet_energy_error,",
  "  CAST(NULL AS DOUBLE) AS optimized_uma_triplet_energy,",
  "  CAST(NULL AS VARCHAR) AS uma_optimized_geom__optimized_uma_triplet_energy_status,",
  "  CAST(NULL AS VARCHAR) AS uma_optimized_geom__optimized_uma_triplet_energy_error,",
  "  CAST(NULL AS DOUBLE) AS optimized_uma_ground_energy,",
  "  CAST(NULL AS VARCHAR) AS optimized_uma_ground_energy_status,",
  "  CAST(NULL AS VARCHAR) AS optimized_uma_ground_energy_error",
  "WHERE FALSE",
  sep = "\n"
)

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
    "  SELECT *",
    "  FROM read_parquet(",
    "    '*.parquet',",
    "    union_by_name = true",
    "  )",
    ")",
    "SELECT",
    "  CAST(ligand_SMILES AS VARCHAR) AS ligand_SMILES,",
    "  CAST(ligand_identifier AS VARCHAR) AS ligand_identifier,",
    "  CAST(isomer AS VARCHAR) AS isomer,",
    "  CAST(initial_geom_status AS VARCHAR) AS initial_geom_status,",
    "  CAST(initial_geom_error AS VARCHAR) AS initial_geom_error,",
    "  CAST(unoptimized_uma_ground_energy AS DOUBLE) AS unoptimized_uma_ground_energy,",
    "  CAST(unoptimized_uma_ground_energy_status AS VARCHAR) AS unoptimized_uma_ground_energy_status,",
    "  CAST(unoptimized_uma_ground_energy_error AS VARCHAR) AS unoptimized_uma_ground_energy_error,",
    "  CAST(unoptimized_uma_triplet_energy AS DOUBLE) AS unoptimized_uma_triplet_energy,",
    "  CAST(unoptimized_uma_triplet_energy_status AS VARCHAR) AS unoptimized_uma_triplet_energy_status,",
    "  CAST(unoptimized_uma_triplet_energy_error AS VARCHAR) AS unoptimized_uma_triplet_energy_error,",
    "  CAST(optimized_uma_triplet_energy AS DOUBLE) AS optimized_uma_triplet_energy,",
    "  CAST(uma_optimized_geom__optimized_uma_triplet_energy_status AS VARCHAR) AS uma_optimized_geom__optimized_uma_triplet_energy_status,",
    "  CAST(uma_optimized_geom__optimized_uma_triplet_energy_error AS VARCHAR) AS uma_optimized_geom__optimized_uma_triplet_energy_error,",
    "  CAST(optimized_uma_ground_energy AS DOUBLE) AS optimized_uma_ground_energy,",
    "  CAST(optimized_uma_ground_energy_status AS VARCHAR) AS optimized_uma_ground_energy_status,",
    "  CAST(optimized_uma_ground_energy_error AS VARCHAR) AS optimized_uma_ground_energy_error",
    "FROM stacked",
    "ORDER BY ligand_identifier, isomer",
    sep = "\n"
  )
}

sql <- paste0(
  "COPY (\n",
  query_body,
  "\n) TO ",
  sql_quote(outpath),
  " (FORMAT csv, HEADER, COMPRESSION gzip)"
)

DBI::dbExecute(con, sql)
