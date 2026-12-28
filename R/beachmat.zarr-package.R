#' @keywords internal
"_PACKAGE"

# The C++ code reads zarr through the C interface of Rcppz5, which is only there
# once Rcppz5 is loaded. Importing from it loads it with this package.
#' @useDynLib beachmat.zarr, .registration = TRUE
#' @importFrom Rcpp sourceCpp
#' @importFrom Rcppz5 z5_info
#' @import methods
NULL
