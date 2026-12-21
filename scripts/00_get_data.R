# Turn the public NEISS records (2013 to 2017) into a CSV.
#
#   git clone --depth 1 https://github.com/hadley/neiss
#   Rscript scripts/00_get_data.R neiss/data/injuries.rda data/injuries.csv

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2)
box <- new.env()
load(args[1], envir = box)
x <- as.data.frame(box$injuries)
x[] <- lapply(x, as.character)
write.csv(x, args[2], row.names = FALSE, na = "")
