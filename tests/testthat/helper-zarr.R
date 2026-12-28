suppressPackageStartupMessages({
    library(ZarrArray)
    library(Matrix)
})

# a count-like matrix with about 70% zeros and some empty rows and columns
simulate_matrix <- function(nrow = 61, ncol = 47) {
    m <- matrix(rpois(nrow * ncol, 0.4) * 1.5, nrow, ncol)
    m[c(3, 20), ] <- 0
    m[, 5] <- 0
    m
}

# An AnnData-style sparse group "X" storing t(m): as "csr_matrix" (compressed by
# the columns of `m`) with layout = "csc", as "csc_matrix" with layout = "csr".
write_sparse_zarr <- function(m, layout = c("csc", "csr"), zarr_format = 2L, codec = NULL, chunks = 17) {
    layout <- match.arg(layout)
    path <- tempfile(fileext = ".zarr")
    sp <- as(if (layout == "csc") m else t(m), "CsparseMatrix")
    Rcppz5::z5_create_group(path, "X", zarr_format = zarr_format)
    Rcppz5::z5_set_attributes(path, "X", list(
        `encoding-type` = if (layout == "csc") "csr_matrix" else "csc_matrix",
        `encoding-version` = "0.1.0",
        shape = rev(dim(m))
    ))
    write <- function(x, key, dtype) {
        Rcppz5::z5_write(x, path, key, chunks = chunks, dtype = dtype, zarr_format = zarr_format, codec = codec)
    }
    write(sp@x, "X/data", "float64")
    write(sp@i, "X/indices", "int32")
    write(sp@p, "X/indptr", "int64")
    ZarrSparseMatrix(path, "X")
}

# The matrix ZarrArray reads from `x`, which initializeCpp(x) must give too.
# ZarrArray before 1.2.0 transposes AnnData matrices (like H5SparseMatrixSeed),
# so that is `m`; from 1.2.0 on it keeps them as stored, so that is t(m).
zarr_reference <- function(x, m) {
    ref <- unname(as.matrix(x))
    stopifnot(isTRUE(all.equal(ref, m)) || isTRUE(all.equal(ref, t(m))))
    ref
}

# Compare everything a tatami matrix can give back with `m`: the whole matrix
# (in parallel too), single rows and columns, row and column sums, and subsets.
expect_tatami_matches <- function(ptr, m) {
    expect_identical(beachmat::tatami.dim(ptr), dim(m))
    for (threads in c(1, 3)) {
        expect_equal(beachmat::tatami.row.sums(ptr, threads), rowSums(m))
        expect_equal(beachmat::tatami.column.sums(ptr, threads), colSums(m))
    }
    expect_equal(as.matrix(beachmat::tatami.realize(ptr, 2)), m, ignore_attr = TRUE)
    for (i in c(1, 3, nrow(m))) {
        expect_equal(beachmat::tatami.row(ptr, i), m[i, ])
    }
    for (j in c(1, 5, ncol(m))) {
        expect_equal(beachmat::tatami.column(ptr, j), m[, j])
    }
    rows <- c(2, 3, 9, 30, nrow(m))
    cols <- c(1, 4, 5, 6, 20, ncol(m))
    sub <- beachmat::tatami.subset(beachmat::tatami.subset(ptr, rows, by.row = TRUE), cols, by.row = FALSE)
    expect_equal(as.matrix(beachmat::tatami.realize(sub, 1)), m[rows, cols], ignore_attr = TRUE)
    expect_equal(beachmat::tatami.row.sums(sub, 2), rowSums(m[rows, cols]))
    expect_equal(beachmat::tatami.column.sums(sub, 2), colSums(m[rows, cols]))
}
