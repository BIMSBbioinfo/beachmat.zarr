#' Initialize zarr-backed matrices
#'
#' Methods of [beachmat::initializeCpp()] for the matrices of **ZarrArray**.
#' C++ code that works on the returned matrix (that of **scrapper**, for
#' example) reads the chunks from the zarr store itself, with **Rcppz5**,
#' instead of getting blocks from R through **DelayedArray**. Loading this
#' package is enough for `initializeCpp()` to use them.
#'
#' @param x A `ZarrArraySeed` (a dense matrix) or a `ZarrSparseMatrixSeed`.
#' @param ... Further arguments, ignored.
#' @param zarr.cache.size Size in bytes of the cache of chunks read from the store.
#'
#' @details
#' A `ZarrArraySeed` on S3 or with values that are not numbers is passed on to
#' the next method, which reads it through R.
#'
#' @return An external pointer to a **tatami** matrix.
#'
#' @examples
#' library(ZarrArray)
#' z <- writeZarrArray(matrix(runif(1000), 50, 20), tempfile(fileext = ".zarr"))
#' ptr <- initializeCpp(z)
#' beachmat::tatami.column.sums(ptr, 1)
#'
#' @name initializeCpp
NULL

#' @export
#' @rdname initializeCpp
#' @importFrom beachmat initializeCpp
#' @importFrom DelayedArray getAutoBlockSize
#' @importClassesFrom ZarrArray ZarrArraySeed
setMethod("initializeCpp", "ZarrArraySeed", function(x, ..., zarr.cache.size = getAutoBlockSize()) {
    if (!is.null(x@s3_client) || !x@type %in% c("integer", "double")) {
        return(callNextMethod())
    }
    initialize_from_zarr_dense(x@zarr_path, "", cache_size = zarr.cache.size)
})

#' @export
#' @rdname initializeCpp
#' @importClassesFrom ZarrArray ZarrSparseMatrixSeed CSR_ZarrSparseMatrixSeed
setMethod("initializeCpp", "ZarrSparseMatrixSeed", function(x, ..., zarr.cache.size = getAutoBlockSize()) {
    group <- sub("^/+", "", x@group)
    data <- file.path(group, "data")
    if (!is.null(x@subdata)) {
        data <- file.path(data, x@subdata)
    }
    initialize_from_zarr_sparse(
        x@zarr_store, data, file.path(group, "indices"), file.path(group, "indptr"),
        nrow = nrow(x), ncol = ncol(x), csr = is(x, "CSR_ZarrSparseMatrixSeed"),
        cache_size = zarr.cache.size
    )
})
