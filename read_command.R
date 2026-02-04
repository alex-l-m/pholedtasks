suppressMessages(library(readr))
suppressMessages(library(stringr))
suppressMessages(library(glue))
suppressMessages(library(tools))

# Read stdin as a string. This will be the input table whose column
# specification we're going to print out
stdin <- file('stdin')
infile <- readLines(stdin, warn = FALSE)

# Read the table silently
data <- suppressMessages(readr::read_csv(infile))

# Save the column specification as a string
colspec_lines_raw <- capture.output(print(readr::spec(data)))

# Turn the double spaces at the beginning of lines into four spaces
colspec_lines_processed <- str_replace(colspec_lines_raw, '^  ', '    ')

# Make a variable name just by stripping off the file extension
# https://stackoverflow.com/questions/29113973/get-filename-without-extension-in-r
varname <- file_path_sans_ext(basename(infile))
# Turn the first line into a readr read_csv command
colspec_lines_processed[1] <-
    glue("{varname} <- read_csv('{infile}', col_types = cols(")
# Make the last line into double instead of single end parentheses
colspec_lines_processed[length(colspec_lines_processed)] <- '))'

# Print the processed lines to the console
for (line in colspec_lines_processed)
{
    cat(line, '\n')
}
