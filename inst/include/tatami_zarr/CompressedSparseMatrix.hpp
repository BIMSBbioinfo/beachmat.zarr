#ifndef TATAMI_ZARR_SPARSE_MATRIX_HPP
#define TATAMI_ZARR_SPARSE_MATRIX_HPP

#include "sparse_primary.hpp"
#include "sparse_secondary.hpp"
#include "zarr_io.hpp"

#include <string>
#include <vector>
#include <algorithm>
#include <cstddef>

#include "tatami/tatami.hpp"
#include "sanisizer/sanisizer.hpp"

/**
 * @file CompressedSparseMatrix.hpp
 *
 * @brief Defines a class for a zarr-backed compressed sparse matrix.
 *
 * Ported from tatami_hdf5 v2.1.0 (MIT, Aaron Lun): the constructor opens the
 * arrays with Rcppz5 instead of HDF5, and the HDF5 chunk cache settings are gone.
 */

namespace tatami_zarr {

/**
 * @brief Options for zarr extraction.
 */
struct CompressedSparseMatrixOptions {
    /**
     * Size of the in-memory cache in bytes.
     *
     * We cache all chunks required to read a row/column in `tatami::MyopicDenseExtractor::fetch()` and related methods.
     * This allows us to re-use the cached chunks when adjacent rows/columns are requested, rather than re-reading them from disk.
     *
     * Larger caches improve access speed at the cost of memory usage.
     * Small values may be ignored as `CompressedSparseMatrix` will always allocate enough to cache a single element of the target dimension.
     */
    std::size_t maximum_cache_size = sanisizer::cap<std::size_t>(100000000);
};

/**
 * @brief Compressed sparse matrix in a zarr store.
 *
 * This class retrieves sparse data from the zarr store on demand rather than loading it all in at the start.
 * This allows us to handle very large datasets in limited memory at the cost of speed.
 *
 * We manually handle the chunk caching to speed up access for consecutive rows or columns (for compressed sparse row and column matrices, respectively).
 * The policy is to minimize the number of reads - and thus expensive chunk decoding - by requesting large contiguous slices where possible,
 * i.e., multiple columns or rows for CSC and CSR matrices, respectively.
 * These are held in memory in the `Extractor` while the relevant column/row is returned to the user by `row()` or `column()`.
 * The size of the slice is determined by the `options` in the constructor.
 *
 * Callers should follow the suggestion of `prefer_rows()` when extracting data,
 * as this tries to minimize the number of chunks that need to be read per access request.
 * This recommendation is even stronger than for the `DenseMatrix`,
 * as the access pattern on disk for the non-preferred dimension is very suboptimal.
 *
 * Each extractor opens its own Rcppz5 handles, so extractors can read in parallel without a lock.
 *
 * @tparam Value_ Type of the matrix values.
 * @tparam Index_ Type of the row/column indices.
 * @tparam CachedValue_ Type of the matrix value to store in the cache.
 * This can be set to a narrower type than `Value_` to save memory and improve cache performance,
 * if a smaller type is known to be able to store all values (based on their zarr dtype or other knowledge).
 * @tparam CachedIndex_ Type of the index value to store in the cache.
 * This can be set to a narrower type than `Index_` to save memory and improve cache performance,
 * if a smaller type is known to be able to store all indices (based on their zarr dtype or other knowledge).
 */
template<typename Value_, typename Index_, typename CachedValue_ = Value_, typename CachedIndex_ = Index_>
class CompressedSparseMatrix final : public tatami::Matrix<Value_, Index_> {
    Index_ my_nrow, my_ncol;
    const Rcppz5_api* my_api;
    std::string my_path, my_value_key, my_index_key;
    std::vector<hsize_t> pointers;
    bool my_csr;

    std::size_t my_slab_cache_size; // our own cache of slabs.
    Index_ my_max_non_zeros;

public:
    /**
     * @param nrow Number of rows in the matrix.
     * @param ncol Number of columns in the matrix.
     * @param path Path to the zarr store.
     * @param value_key Key of the 1D array inside `path` containing the values of the structural non-zero elements.
     * @param index_key Key of the 1D array inside `path` containing the indices of the structural non-zero elements.
     * If `csr = true`, this should contain column indices sorted within each row, otherwise it should contain row indices sorted within each column.
     * @param pointer_key Key of the 1D array inside `path` containing the index pointers for the start and end of each row (if `row = true`) or column (otherwise).
     * This should have length equal to the number of rows (if `row = true`) or columns (otherwise) plus 1.
     * @param csr Whether the matrix is stored on disk in compressed sparse row format.
     * If false, the matrix is assumed to be stored in compressed sparse column format.
     * @param options Further options.
     *
     * Construct it on the main R thread with the Rcppz5 namespace loaded (see `load_api()`).
     */
    CompressedSparseMatrix(
        Index_ nrow,
        Index_ ncol,
        std::string path,
        std::string value_key,
        std::string index_key,
        const std::string& pointer_key,
        bool csr,
        const CompressedSparseMatrixOptions& options
    ) :
        my_nrow(nrow),
        my_ncol(ncol),
        my_api(load_api()),
        my_path(std::move(path)),
        my_value_key(std::move(value_key)),
        my_index_key(std::move(index_key)),
        my_csr(csr),
        my_slab_cache_size(options.maximum_cache_size)
    {
        // Here, the 'primary' dimension refers to the dimension by which the non-zero elements are grouped.
        // The secondary dimension is, well, the other dimension.
        Index_ primary_dim = my_csr ? my_nrow : my_ncol;
        Index_ secondary_dim = my_csr ? my_ncol : my_nrow;

        auto dim_as_str = [](bool row) -> std::string {
            if (row) {
                return "rows";
            } else {
                return "columns";
            }
        };

        auto open_1d = [&](const std::string& key, bool integer_only) -> Array {
            Array array(my_api, my_path, key);
            if (array.shape().size() != 1) {
                throw std::runtime_error("'" + key + "' should be a 1D array");
            }
            auto type = array.dtype();
            if (type == RCPPZ5_TYPE_UNSUPPORTED || (integer_only && !is_integer(type))) {
                throw std::runtime_error("'" + key + "' should hold " + (integer_only ? "integers" : "numbers"));
            }
            return array;
        };

        auto dhandle = open_1d(my_value_key, false);
        hsize_t nonzeros = dhandle.shape()[0];

        auto ihandle = open_1d(my_index_key, true);
        if (ihandle.shape()[0] != nonzeros) {
            throw std::runtime_error("number of non-zero elements is not consistent between '" + my_value_key + "' and '" + my_index_key + "'");
        }

        auto phandle = open_1d(pointer_key, true);
        auto ptr_size = phandle.shape()[0];
        if (ptr_size == 0 || !sanisizer::is_equal(ptr_size - 1, primary_dim)) {
            throw std::runtime_error("'" + pointer_key + "' should have length equal to the number of " + dim_as_str(my_csr) + " plus 1");
        }

        // Checking the contents of the index pointers.
        pointers.resize(sanisizer::cast<decltype(pointers.size())>(ptr_size));
        const hsize_t start = 0;
        phandle.read(&start, &ptr_size, define_mem_type<hsize_t>(), pointers.data());
        if (pointers[0] != 0) {
            throw std::runtime_error("first index pointer should be zero");
        }
        if (pointers.back() != nonzeros) {
            throw std::runtime_error("last index pointer should be equal to the number of non-zero elements");
        }

        my_max_non_zeros = 0;
        for (Index_ i = 0; i < primary_dim; ++i) {
            if (pointers[i+1] < pointers[i]) {
                throw std::runtime_error("pointers should be ordered");
            }
            auto diff = pointers[i+1] - pointers[i];
            if (sanisizer::is_greater_than(diff, secondary_dim)) {
                throw std::runtime_error("differences between pointers should be no greater than the number of " + dim_as_str(!my_csr));
            }
            if (sanisizer::is_greater_than(diff, my_max_non_zeros)) {
                my_max_non_zeros = diff; // cast is safe, because we know that it's less than the secondary_dim.
            }
        }
    }

    /**
     * Overload that uses the default `CompressedSparseMatrixOptions`.
     * @param nrow Number of rows in the matrix.
     * @param ncol Number of columns in the matrix.
     * @param path Path to the zarr store.
     * @param value_key Key of the 1D array inside `path` containing the values of the structural non-zero elements.
     * @param index_key Key of the 1D array inside `path` containing the indices of the structural non-zero elements.
     * @param pointer_key Key of the 1D array inside `path` containing the index pointers for the start and end of each row (if `csr = true`) or column (otherwise).
     * @param csr Whether the matrix is stored in compressed sparse row format.
     */
    CompressedSparseMatrix(Index_ nrow, Index_ ncol, std::string path, std::string value_key, std::string index_key, const std::string& pointer_key, bool csr) :
        CompressedSparseMatrix(nrow, ncol, std::move(path), std::move(value_key), std::move(index_key), pointer_key, csr, CompressedSparseMatrixOptions()) {}

public:
    Index_ nrow() const {
        return my_nrow;
    }

    Index_ ncol() const {
        return my_ncol;
    }

    bool is_sparse() const {
        return true;
    }

    double is_sparse_proportion() const { 
        return 1;
    }

    bool prefer_rows() const {
        return my_csr;
    }

    double prefer_rows_proportion() const {
        return static_cast<double>(my_csr);
    }

    bool uses_oracle(bool) const {
        return true;
    }

    using tatami::Matrix<Value_, Index_>::dense;

    using tatami::Matrix<Value_, Index_>::sparse;

    /**************************************
     ************ Myopic dense ************
     **************************************/
private:
    CompressedSparseMatrix_internal::MatrixDetails<Index_> details() const {
        return CompressedSparseMatrix_internal::MatrixDetails<Index_>(
            my_api,
            my_path,
            my_value_key,
            my_index_key,
            (my_csr ? my_nrow : my_ncol),
            (my_csr ? my_ncol : my_nrow),
            pointers,
            my_slab_cache_size,
            my_max_non_zeros
        );
    }

    template<bool oracle_>
    std::unique_ptr<tatami::DenseExtractor<oracle_, Value_, Index_> > populate_dense(bool row, tatami::MaybeOracle<oracle_, Index_> oracle, const tatami::Options&) const {
        if (row == my_csr) {
            return std::make_unique<CompressedSparseMatrix_internal::PrimaryFullDense<oracle_, Value_, Index_, CachedValue_, CachedIndex_> >(
                details(), std::move(oracle)
            );
        } else {
            return std::make_unique<CompressedSparseMatrix_internal::SecondaryFullDense<oracle_, Value_, Index_, CachedValue_> >(
                details(), std::move(oracle)
            );
        }
    }

    template<bool oracle_>
    std::unique_ptr<tatami::DenseExtractor<oracle_, Value_, Index_> > populate_dense(bool row, tatami::MaybeOracle<oracle_, Index_> oracle, Index_ block_start, Index_ block_length, const tatami::Options&) const {
        if (row == my_csr) {
            return std::make_unique<CompressedSparseMatrix_internal::PrimaryBlockDense<oracle_, Value_, Index_, CachedValue_, CachedIndex_> >(
                details(), std::move(oracle), block_start, block_length
            );
        } else {
            return std::make_unique<CompressedSparseMatrix_internal::SecondaryBlockDense<oracle_, Value_, Index_, CachedValue_> >(
                details(), std::move(oracle), block_start, block_length
            );
        }
    }

    template<bool oracle_>
    std::unique_ptr<tatami::DenseExtractor<oracle_, Value_, Index_> > populate_dense(bool row, tatami::MaybeOracle<oracle_, Index_> oracle, tatami::VectorPtr<Index_> indices_ptr, const tatami::Options&) const {
        if (row == my_csr) {
            return std::make_unique<CompressedSparseMatrix_internal::PrimaryIndexDense<oracle_, Value_, Index_, CachedValue_, CachedIndex_> >(
                details(), std::move(oracle), std::move(indices_ptr)
            );
        } else {
            return std::make_unique<CompressedSparseMatrix_internal::SecondaryIndexDense<oracle_, Value_, Index_, CachedValue_> >(
                details(), std::move(oracle), std::move(indices_ptr)
            );
        }
    }

public:
    std::unique_ptr<tatami::MyopicDenseExtractor<Value_, Index_> > dense(bool row, const tatami::Options& opt) const {
        return populate_dense<false>(row, false, opt);
    }

    std::unique_ptr<tatami::MyopicDenseExtractor<Value_, Index_> > dense(bool row, Index_ block_start, Index_ block_length, const tatami::Options& opt) const {
        return populate_dense<false>(row, false, block_start, block_length, opt);
    }

    std::unique_ptr<tatami::MyopicDenseExtractor<Value_, Index_> > dense(bool row, tatami::VectorPtr<Index_> indices_ptr, const tatami::Options& opt) const {
        return populate_dense<false>(row, false, std::move(indices_ptr), opt);
    }

    /***************************************
     ************ Myopic sparse ************
     ***************************************/
private:
    template<bool oracle_>
    std::unique_ptr<tatami::SparseExtractor<oracle_, Value_, Index_> > populate_sparse(bool row, tatami::MaybeOracle<oracle_, Index_> oracle, const tatami::Options& opt) const {
        if (row == my_csr) {
            return std::make_unique<CompressedSparseMatrix_internal::PrimaryFullSparse<oracle_, Value_, Index_, CachedValue_, CachedIndex_> >(
                details(), std::move(oracle), opt.sparse_extract_value, opt.sparse_extract_index
            );
        } else {
            return std::make_unique<CompressedSparseMatrix_internal::SecondaryFullSparse<oracle_, Value_, Index_, CachedValue_> >(
                details(), std::move(oracle), opt.sparse_extract_value, opt.sparse_extract_index
            );
        }
    }

    template<bool oracle_>
    std::unique_ptr<tatami::SparseExtractor<oracle_, Value_, Index_> > populate_sparse(bool row, tatami::MaybeOracle<oracle_, Index_> oracle, Index_ block_start, Index_ block_length, const tatami::Options& opt) const {
        if (row == my_csr) {
            return std::make_unique<CompressedSparseMatrix_internal::PrimaryBlockSparse<oracle_, Value_, Index_, CachedValue_, CachedIndex_> >(
                details(), std::move(oracle), block_start, block_length, opt.sparse_extract_value, opt.sparse_extract_index
            );
        } else {
            return std::make_unique<CompressedSparseMatrix_internal::SecondaryBlockSparse<oracle_, Value_, Index_, CachedValue_> >(
                details(), std::move(oracle), block_start, block_length, opt.sparse_extract_value, opt.sparse_extract_index
            );
        }
    }

    template<bool oracle_>
    std::unique_ptr<tatami::SparseExtractor<oracle_, Value_, Index_> > populate_sparse(bool row, tatami::MaybeOracle<oracle_, Index_> oracle, tatami::VectorPtr<Index_> indices_ptr, const tatami::Options& opt) const {
        if (row == my_csr) {
            return std::make_unique<CompressedSparseMatrix_internal::PrimaryIndexSparse<oracle_, Value_, Index_, CachedValue_, CachedIndex_> >(
                details(), std::move(oracle), std::move(indices_ptr), opt.sparse_extract_value, opt.sparse_extract_index
            );
        } else {
            return std::make_unique<CompressedSparseMatrix_internal::SecondaryIndexSparse<oracle_, Value_, Index_, CachedValue_> >(
                details(), std::move(oracle), std::move(indices_ptr), opt.sparse_extract_value, opt.sparse_extract_index
            );
        }
    }

public:
    std::unique_ptr<tatami::MyopicSparseExtractor<Value_, Index_> > sparse(bool row, const tatami::Options& opt) const {
        return populate_sparse<false>(row, false, opt);
    }

    std::unique_ptr<tatami::MyopicSparseExtractor<Value_, Index_> > sparse(bool row, Index_ block_start, Index_ block_length, const tatami::Options& opt) const {
        return populate_sparse<false>(row, false, block_start, block_length, opt);
    }

    std::unique_ptr<tatami::MyopicSparseExtractor<Value_, Index_> > sparse(bool row, tatami::VectorPtr<Index_> indices_ptr, const tatami::Options& opt) const {
        return populate_sparse<false>(row, false, std::move(indices_ptr), opt);
    }

    /****************************************
     ************ Oracular dense ************
     ****************************************/
public:
    std::unique_ptr<tatami::OracularDenseExtractor<Value_, Index_> > dense(bool row, std::shared_ptr<const tatami::Oracle<Index_> > oracle, const tatami::Options& opt) const {
        return populate_dense<true>(row, std::move(oracle), opt);
    }

    std::unique_ptr<tatami::OracularDenseExtractor<Value_, Index_> > dense(bool row, std::shared_ptr<const tatami::Oracle<Index_> > oracle, Index_ block_start, Index_ block_length, const tatami::Options& opt) const {
        return populate_dense<true>(row, std::move(oracle), block_start, block_length, opt);
    }

    std::unique_ptr<tatami::OracularDenseExtractor<Value_, Index_> > dense(bool row, std::shared_ptr<const tatami::Oracle<Index_> > oracle, tatami::VectorPtr<Index_> indices_ptr, const tatami::Options& opt) const {
        return populate_dense<true>(row, std::move(oracle), std::move(indices_ptr), opt);
    }

    /*****************************************
     ************ Oracular sparse ************
     *****************************************/
public:
    std::unique_ptr<tatami::OracularSparseExtractor<Value_, Index_> > sparse(bool row, std::shared_ptr<const tatami::Oracle<Index_> > oracle, const tatami::Options& opt) const {
        return populate_sparse<true>(row, std::move(oracle), opt);
    }

    std::unique_ptr<tatami::OracularSparseExtractor<Value_, Index_> > sparse(bool row, std::shared_ptr<const tatami::Oracle<Index_> > oracle, Index_ block_start, Index_ block_length, const tatami::Options& opt) const {
        return populate_sparse<true>(row, std::move(oracle), block_start, block_length, opt);
    }

    std::unique_ptr<tatami::OracularSparseExtractor<Value_, Index_> > sparse(bool row, std::shared_ptr<const tatami::Oracle<Index_> > oracle, tatami::VectorPtr<Index_> indices_ptr, const tatami::Options& opt) const {
        return populate_sparse<true>(row, std::move(oracle), std::move(indices_ptr), opt);
    }
};

}

#endif
