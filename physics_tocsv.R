#!/usr/bin/env Rscript

# Make a .csv.gz file out of all of the parquets in the working directory. Keep
# the input identifiers, the computed energy columns, and the geometry/energy
# status+error metadata. The multi-output ase_task that produces (triplet_geom,
# triplet_energy) keys its bookkeeping columns by the joined output-column
# name, i.e. triplet_geom__triplet_energy_status/error.

suppressPackageStartupMessages(library(DBI))
suppressPackageStartupMessages(library(duckdb))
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
  outpath <- glue("{basename(indir)}-out.csv.gz")
} else {
  outpath <- "physics-out.csv.gz"
}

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
  "  CAST(NULL AS VARCHAR) AS mol_id,",
  "  CAST(NULL AS VARCHAR) AS mol2_path,",
  "  CAST(NULL AS BIGINT)  AS charge,",
  "  CAST(NULL AS VARCHAR) AS initial_geom_status,",
  "  CAST(NULL AS VARCHAR) AS initial_geom_error,",
  "  CAST(NULL AS DOUBLE)  AS initial_geom_walltime,",
  "  CAST(NULL AS DOUBLE)  AS triplet_energy,",
  "  CAST(NULL AS VARCHAR) AS triplet_geom__triplet_energy_status,",
  "  CAST(NULL AS VARCHAR) AS triplet_geom__triplet_energy_error,",
  "  CAST(NULL AS DOUBLE)  AS triplet_geom__triplet_energy_walltime,",
  "  CAST(NULL AS DOUBLE)  AS ground_energy,",
  "  CAST(NULL AS VARCHAR) AS ground_energy_status,",
  "  CAST(NULL AS VARCHAR) AS ground_energy_error,",
  "  CAST(NULL AS DOUBLE)  AS ground_energy_walltime",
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
    "  CAST(mol_id AS VARCHAR) AS mol_id,",
    "  CAST(mol2_path AS VARCHAR) AS mol2_path,",
    "  CAST(charge AS BIGINT) AS charge,",
    "  CAST(initial_geom_status AS VARCHAR) AS initial_geom_status,",
    "  CAST(initial_geom_error AS VARCHAR) AS initial_geom_error,",
    "  CAST(initial_geom_walltime AS DOUBLE) AS initial_geom_walltime,",
    "  CAST(triplet_energy AS DOUBLE) AS triplet_energy,",
    "  CAST(triplet_geom__triplet_energy_status AS VARCHAR) AS triplet_geom__triplet_energy_status,",
    "  CAST(triplet_geom__triplet_energy_error AS VARCHAR) AS triplet_geom__triplet_energy_error,",
    "  CAST(triplet_geom__triplet_energy_walltime AS DOUBLE) AS triplet_geom__triplet_energy_walltime,",
    "  CAST(ground_energy AS DOUBLE) AS ground_energy,",
    "  CAST(ground_energy_status AS VARCHAR) AS ground_energy_status,",
    "  CAST(ground_energy_error AS VARCHAR) AS ground_energy_error,",
    "  CAST(ground_energy_walltime AS DOUBLE) AS ground_energy_walltime",
    "FROM stacked",
    "ORDER BY mol_id",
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
