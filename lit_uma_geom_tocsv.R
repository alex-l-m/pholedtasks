#!/usr/bin/env Rscript

# Concatenate the parquet files in <input_directory> into a single .csv.gz.
# Columns are declared once in `columns` below: the template CTE uses them to
# pin types (so a column missing from a source parquet shows up as NULL), and
# the outer SELECT projects to just that column set (dropping any extras the
# parquets happen to carry). Double-underscore names like
# ground_geom__ground_geom_ground_energy_status are the {geom_task}__{energy_col}
# key from multi-output ase_tasks — not typos.

library(DBI)
library(duckdb)
library(glue)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop('Usage: lit_uma_geom_tocsv.R <input_directory>')
indir <- args[1L]

if (length(list.files(indir, pattern = '\\.parquet$')) == 0L) {
    stop(glue('No .parquet files found in {indir}'))
}

outpath <- if (indir == '.') 'lit_uma_geom-out.csv.gz' else glue('{basename(indir)}-out.csv.gz')

columns <- c(
    mol_id                                                = 'VARCHAR',
    mol2_path                                             = 'VARCHAR',
    charge                                                = 'BIGINT',
    crystal_geom_status                                   = 'VARCHAR',
    crystal_geom_error                                    = 'VARCHAR',
    crystal_geom_walltime                                 = 'DOUBLE',
    crystal_geom_ground_energy                            = 'DOUBLE',
    crystal_geom_ground_energy_status                     = 'VARCHAR',
    crystal_geom_ground_energy_error                      = 'VARCHAR',
    crystal_geom_ground_energy_walltime                   = 'DOUBLE',
    crystal_geom_triplet_energy                           = 'DOUBLE',
    crystal_geom_triplet_energy_status                    = 'VARCHAR',
    crystal_geom_triplet_energy_error                     = 'VARCHAR',
    crystal_geom_triplet_energy_walltime                  = 'DOUBLE',
    ground_geom_ground_energy                             = 'DOUBLE',
    ground_geom__ground_geom_ground_energy_status         = 'VARCHAR',
    ground_geom__ground_geom_ground_energy_error          = 'VARCHAR',
    ground_geom__ground_geom_ground_energy_walltime       = 'DOUBLE',
    ground_geom_triplet_energy                            = 'DOUBLE',
    ground_geom_triplet_energy_status                     = 'VARCHAR',
    ground_geom_triplet_energy_error                      = 'VARCHAR',
    ground_geom_triplet_energy_walltime                   = 'DOUBLE',
    triplet_geom_triplet_energy                           = 'DOUBLE',
    triplet_geom__triplet_geom_triplet_energy_status      = 'VARCHAR',
    triplet_geom__triplet_geom_triplet_energy_error       = 'VARCHAR',
    triplet_geom__triplet_geom_triplet_energy_walltime    = 'DOUBLE',
    triplet_geom_ground_energy                            = 'DOUBLE',
    triplet_geom_ground_energy_status                     = 'VARCHAR',
    triplet_geom_ground_energy_error                      = 'VARCHAR',
    triplet_geom_ground_energy_walltime                   = 'DOUBLE'
)
template_cols <- glue_collapse(glue('CAST(NULL AS {columns}) AS {names(columns)}'), sep = ', ')
output_cols   <- glue_collapse(glue('CAST({names(columns)} AS {columns}) AS {names(columns)}'), sep = ', ')

con <- dbConnect(duckdb())
q <- function(x) dbQuoteLiteral(con, x)

dbExecute(con, glue('
COPY (
    WITH template AS (SELECT {template_cols} WHERE FALSE),
    stacked AS (
        SELECT * FROM template
        UNION ALL BY NAME
        SELECT * FROM read_parquet({q(file.path(indir, "*.parquet"))}, union_by_name = true)
    )
    SELECT {output_cols} FROM stacked ORDER BY mol_id
) TO {q(outpath)} (FORMAT csv, HEADER, COMPRESSION gzip)'))
