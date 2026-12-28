#include "Rcpp.h"
#include "Rtatami.h"
#include "tatami_zarr/tatami_zarr.hpp"

#include <string>

//[[Rcpp::export(rng=false)]]
SEXP initialize_from_zarr_dense(std::string path, std::string key, double cache_size) {
    tatami_zarr::DenseMatrixOptions opt;
    opt.maximum_cache_size = cache_size;
    auto output = Rtatami::new_BoundNumericMatrix();
    output->ptr.reset(new tatami_zarr::DenseMatrix<double, int>(std::move(path), std::move(key), opt));
    return output;
}

//[[Rcpp::export(rng=false)]]
SEXP initialize_from_zarr_sparse(std::string path, std::string data, std::string indices, std::string indptr, int nrow, int ncol, bool csr, double cache_size) {
    tatami_zarr::CompressedSparseMatrixOptions opt;
    opt.maximum_cache_size = cache_size;
    auto output = Rtatami::new_BoundNumericMatrix();
    output->ptr.reset(new tatami_zarr::CompressedSparseMatrix<double, int>(nrow, ncol, std::move(path), std::move(data), std::move(indices), indptr, csr, opt));
    return output;
}
