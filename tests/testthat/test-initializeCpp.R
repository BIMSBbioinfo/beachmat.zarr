test_that("dense matrices are read from the store", {
    set.seed(1)
    m <- simulate_matrix()
    for (chunkdim in list(c(7, 11), c(61, 1), c(1, 47), c(100, 100))) {
        z <- writeZarrArray(m, tempfile(fileext = ".zarr"), chunkdim = pmin(chunkdim, dim(m)))
        expect_tatami_matches(initializeCpp(z), m)
    }

    # integers, and a small cache that holds no more than one slab
    mi <- matrix(as.integer(m * 2), nrow(m))
    z <- writeZarrArray(mi, tempfile(fileext = ".zarr"), chunkdim = c(5, 9))
    expect_tatami_matches(initializeCpp(z, zarr.cache.size = 0), mi * 1)
})

test_that("dense matrices go to the next method when they cannot be read here", {
    z <- writeZarrArray(matrix(c(TRUE, FALSE), 4, 3), tempfile(fileext = ".zarr"))
    expect_message(ptr <- initializeCpp(z), "fallback")
    expect_identical(beachmat::tatami.column(ptr, 1), c(1, 0, 1, 0))
})

test_that("sparse matrices are read from the store", {
    set.seed(2)
    m <- simulate_matrix()
    for (layout in c("csc", "csr")) {
        for (zarr_format in 2:3) {
            x <- write_sparse_zarr(m, layout, zarr_format = zarr_format)
            ref <- zarr_reference(x, m)
            expect_tatami_matches(initializeCpp(x), ref)
            expect_tatami_matches(initializeCpp(x, zarr.cache.size = 0), ref)
        }
    }

    for (codec in intersect(c("blosc", "zstd"), Rcppz5::z5_codecs())) {
        x <- write_sparse_zarr(m, codec = codec)
        expect_tatami_matches(initializeCpp(x), zarr_reference(x, m))
    }
})

test_that("errors name the problem", {
    x <- write_sparse_zarr(simulate_matrix())
    Rcppz5::z5_write(c(0, 1, 2), x@seed@zarr_store, "X/indptr", dtype = "int64", overwrite = TRUE)
    # through the DelayedArray, beachmat turns the error into a message and reads through R
    expect_error(initializeCpp(DelayedArray::seed(x)), "'X/indptr' should have length equal to the number of (rows|columns) plus 1")
})

test_that("scrapper runs on zarr matrices and gives the in-memory results", {
    skip_if_not_installed("scrapper")
    set.seed(3)
    m <- matrix(rpois(400 * 150, 1), 400, 150)
    x <- write_sparse_zarr(m)
    m <- zarr_reference(x, m)

    for (threads in c(1, 2)) {
        qc <- scrapper::computeRnaQcMetrics(x, subsets = list(), num.threads = threads)
        expect_equal(qc$sum, colSums(m))
        expect_equal(qc$detected, colSums(m > 0))

        norm <- scrapper::normalizeCounts(x, size.factors = scrapper::centerSizeFactors(qc$sum))
        ref <- scrapper::normalizeCounts(m, size.factors = scrapper::centerSizeFactors(qc$sum))
        pcs <- scrapper::runPca(norm, number = 5, num.threads = threads)
        pcs_ref <- scrapper::runPca(ref, number = 5, num.threads = threads)
        expect_equal(abs(pcs$components), abs(pcs_ref$components), tolerance = 1e-6)
    }
})
