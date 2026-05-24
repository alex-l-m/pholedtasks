#!/usr/bin/env Rscript

# Concatenate the parquet files in <input_directory> into a single .csv.gz.
# The template CTE pins the column set so a column missing from a source
# parquet shows up as NULL. Double-underscore names like
# triplet_geom__triplet_energy_status are the {geom_task}__{energy_col} key
# from multi-output ase_tasks — not typos.

library(DBI)
library(duckdb)
library(glue)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop('Usage: physics_tocsv.R <input_directory>')
indir <- args[1L]

if (length(list.files(indir, pattern = '\\.parquet$')) == 0L) {
    stop(glue('No .parquet files found in {indir}'))
}

outpath <- if (indir == '.') 'physics-out.csv.gz' else glue('{basename(indir)}-out.csv.gz')

con <- dbConnect(duckdb())
q <- function(x) dbQuoteLiteral(con, x)

dbExecute(con, glue('
COPY (
    WITH template AS (
        SELECT
            CAST(NULL AS VARCHAR) AS mol_id,
            CAST(NULL AS VARCHAR) AS mol2_path,
            CAST(NULL AS BIGINT)    AS charge,
            CAST(NULL AS VARCHAR) AS initial_geom_status,
            CAST(NULL AS VARCHAR) AS initial_geom_error,
            CAST(NULL AS DOUBLE)    AS initial_geom_walltime,
            CAST(NULL AS DOUBLE)    AS triplet_energy,
            CAST(NULL AS VARCHAR) AS triplet_geom__triplet_energy_status,
            CAST(NULL AS VARCHAR) AS triplet_geom__triplet_energy_error,
            CAST(NULL AS DOUBLE)    AS triplet_geom__triplet_energy_walltime,
            CAST(NULL AS DOUBLE)    AS ground_energy,
            CAST(NULL AS VARCHAR) AS ground_energy_status,
            CAST(NULL AS VARCHAR) AS ground_energy_error,
            CAST(NULL AS DOUBLE)    AS ground_energy_walltime
        WHERE FALSE
    )
    SELECT * FROM template
    UNION ALL BY NAME
    SELECT * FROM read_parquet({q(file.path(indir, "*.parquet"))}, union_by_name = true)
    ORDER BY mol_id
) TO {q(outpath)} (FORMAT csv, HEADER, COMPRESSION gzip)'))
