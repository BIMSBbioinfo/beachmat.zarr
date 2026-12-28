#ifndef TATAMI_ZARR_DENSE_MATRIX_HPP
#define TATAMI_ZARR_DENSE_MATRIX_HPP

#include "zarr_io.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "tatami/tatami.hpp"
#include "tatami_chunked/tatami_chunked.hpp"
#include "sanisizer/sanisizer.hpp"

/**
 * @file DenseMatrix.hpp
 * @brief Defines a class for a zarr-backed dense matrix.
 */

namespace tatami_zarr {

/**
 * @brief Options for `DenseMatrix` extraction.
 */
struct DenseMatrixOptions {
    /**
     * Size of the in-memory cache of decoded chunks in bytes.
     * Small values may be ignored if `require_minimum_cache` is `true`.
     */
    std::size_t maximum_cache_size = sanisizer::cap<std::size_t>(100000000);

    /**
     * Whether to always keep at least one row or column of chunks in the cache,
     * so that consecutive rows or columns do not decode the same chunks again.
     */
    bool require_minimum_cache = true;
};

/**
 * @cond
 */
namespace DenseMatrix_internal {

template<typename Index_>
class Workspace final : public tatami_chunked::CustomDenseChunkedMatrixWorkspace<double, Index_> {
public:
    Workspace(const Rcppz5_api* api, const std::string& path, const std::string& key, Index_ chunk_nrow, Index_ chunk_ncol) :
        my_array(api, path, key), my_chunk_nrow(chunk_nrow), my_chunk_ncol(chunk_ncol) {}

private:
    Array my_array;
    Index_ my_chunk_nrow, my_chunk_ncol;
    std::vector<double> my_buffer, my_transposed;

    // Read [t0, t0 + tlen) of the target dimension and [n0, n0 + nlen) of the
    // other one, both relative to the chunk, into my_buffer with the target
    // dimension outermost: (t, n) is at (t - t0) * nlen + (n - n0).
    const double* read_region(Index_ chunk_row, Index_ chunk_col, bool row, Index_ t0, Index_ tlen, Index_ n0, Index_ nlen) {
        const std::uint64_t row_start = static_cast<std::uint64_t>(chunk_row) * my_chunk_nrow;
        const std::uint64_t col_start = static_cast<std::uint64_t>(chunk_col) * my_chunk_ncol;
        const std::size_t n = sanisizer::product<std::size_t>(tlen, nlen);
        my_buffer.resize(n);

        // zarr regions are read row-major, so rows come out target-major as
        // they are, and columns need a transpose
        if (row) {
            const std::uint64_t offset[2] = { row_start + t0, col_start + n0 };
            const std::uint64_t count[2] = { static_cast<std::uint64_t>(tlen), static_cast<std::uint64_t>(nlen) };
            my_array.read(offset, count, RCPPZ5_FLOAT64, my_buffer.data());
        } else {
            const std::uint64_t offset[2] = { row_start + n0, col_start + t0 };
            const std::uint64_t count[2] = { static_cast<std::uint64_t>(nlen), static_cast<std::uint64_t>(tlen) };
            my_transposed.resize(n);
            my_array.read(offset, count, RCPPZ5_FLOAT64, my_transposed.data());
            for (Index_ r = 0; r < nlen; ++r) {
                const double* src = my_transposed.data() + static_cast<std::size_t>(r) * tlen;
                for (Index_ c = 0; c < tlen; ++c) {
                    my_buffer[static_cast<std::size_t>(c) * nlen + r] = src[c];
                }
            }
        }
        return my_buffer.data();
    }

    static double* target_row(double* output, Index_ t, Index_ stride) {
        return output + sanisizer::product_unsafe<std::size_t>(t, stride);
    }

public:
    void extract(Index_ chunk_row, Index_ chunk_col, bool row, Index_ target_start, Index_ target_length, Index_ non_target_start, Index_ non_target_length, double* output, Index_ stride) {
        const double* buf = read_region(chunk_row, chunk_col, row, target_start, target_length, non_target_start, non_target_length);
        for (Index_ t = 0; t < target_length; ++t) {
            std::copy_n(buf + static_cast<std::size_t>(t) * non_target_length, non_target_length, target_row(output, target_start + t, stride));
        }
    }

    void extract(Index_ chunk_row, Index_ chunk_col, bool row, Index_ target_start, Index_ target_length, const std::vector<Index_>& non_target_indices, double* output, Index_ stride) {
        const Index_ n0 = non_target_indices.front(), nlen = non_target_indices.back() - n0 + 1;
        const double* buf = read_region(chunk_row, chunk_col, row, target_start, target_length, n0, nlen);
        for (Index_ t = 0; t < target_length; ++t) {
            const double* src = buf + static_cast<std::size_t>(t) * nlen;
            double* dest = target_row(output, target_start + t, stride);
            for (auto n : non_target_indices) {
                *dest = src[n - n0];
                ++dest;
            }
        }
    }

    void extract(Index_ chunk_row, Index_ chunk_col, bool row, const std::vector<Index_>& target_indices, Index_ non_target_start, Index_ non_target_length, double* output, Index_ stride) {
        const Index_ t0 = target_indices.front(), tlen = target_indices.back() - t0 + 1;
        const double* buf = read_region(chunk_row, chunk_col, row, t0, tlen, non_target_start, non_target_length);
        for (auto t : target_indices) {
            std::copy_n(buf + static_cast<std::size_t>(t - t0) * non_target_length, non_target_length, target_row(output, t, stride));
        }
    }

    void extract(Index_ chunk_row, Index_ chunk_col, bool row, const std::vector<Index_>& target_indices, const std::vector<Index_>& non_target_indices, double* output, Index_ stride) {
        const Index_ t0 = target_indices.front(), tlen = target_indices.back() - t0 + 1;
        const Index_ n0 = non_target_indices.front(), nlen = non_target_indices.back() - n0 + 1;
        const double* buf = read_region(chunk_row, chunk_col, row, t0, tlen, n0, nlen);
        for (auto t : target_indices) {
            const double* src = buf + static_cast<std::size_t>(t - t0) * nlen;
            double* dest = target_row(output, t, stride);
            for (auto n : non_target_indices) {
                *dest = src[n - n0];
                ++dest;
            }
        }
    }
};

template<typename Index_>
class Manager final : public tatami_chunked::CustomDenseChunkedMatrixManager<double, Index_> {
public:
    Manager(std::string path, std::string key) : my_api(load_api()), my_path(std::move(path)), my_key(std::move(key)) {
        Array array(my_api, my_path, my_key);
        const auto shape = array.shape();
        if (shape.size() != 2) {
            throw std::runtime_error("'" + my_key + "' in '" + my_path + "' should be a 2D array");
        }
        if (array.dtype() == RCPPZ5_TYPE_UNSUPPORTED) {
            throw std::runtime_error("'" + my_key + "' in '" + my_path + "' should hold numbers");
        }
        const auto chunks = array.chunks();

        auto stats = [](std::uint64_t extent, std::uint64_t chunk) -> tatami_chunked::ChunkDimensionStats<Index_> {
            // a chunk longer than the array would only make the cache bigger
            if (extent > 0) {
                chunk = std::min(chunk, extent);
            }
            return tatami_chunked::ChunkDimensionStats<Index_>(sanisizer::cast<Index_>(extent), sanisizer::cast<Index_>(chunk));
        };
        my_row_stats = stats(shape[0], chunks[0]);
        my_col_stats = stats(shape[1], chunks[1]);

        // prefer the dimension whose row (or column) of chunks is smaller to cache
        my_prefer_rows = static_cast<double>(my_row_stats.chunk_length) * my_col_stats.dimension_extent <=
                         static_cast<double>(my_col_stats.chunk_length) * my_row_stats.dimension_extent;
    }

    std::unique_ptr<tatami_chunked::CustomDenseChunkedMatrixWorkspace<double, Index_> > new_workspace() const {
        return new_workspace_exact();
    }

    std::unique_ptr<Workspace<Index_> > new_workspace_exact() const {
        return std::make_unique<Workspace<Index_> >(my_api, my_path, my_key, my_row_stats.chunk_length, my_col_stats.chunk_length);
    }

    bool prefer_rows() const {
        return my_prefer_rows;
    }

    const tatami_chunked::ChunkDimensionStats<Index_>& row_stats() const {
        return my_row_stats;
    }

    const tatami_chunked::ChunkDimensionStats<Index_>& column_stats() const {
        return my_col_stats;
    }

private:
    const Rcppz5_api* my_api;
    std::string my_path, my_key;
    tatami_chunked::ChunkDimensionStats<Index_> my_row_stats, my_col_stats;
    bool my_prefer_rows;
};

inline tatami_chunked::CustomDenseChunkedMatrixOptions to_chunked_options(const DenseMatrixOptions& options) {
    tatami_chunked::CustomDenseChunkedMatrixOptions out;
    out.maximum_cache_size = options.maximum_cache_size;
    out.require_minimum_cache = options.require_minimum_cache;
    return out;
}

}
/**
 * @endcond
 */

/**
 * @brief Dense matrix in a zarr array.
 *
 * Rows and columns are the first and second dimensions of the 2D zarr array,
 * which is how ZarrArray stores an R matrix. Each zarr chunk is decoded once
 * into a cache of whole chunks, which follows `tatami_chunked::CustomDenseChunkedMatrix`.
 * Each extractor opens its own Rcppz5 handle, so extractors can read in parallel.
 *
 * Construct it on the main R thread with the Rcppz5 namespace loaded (see `load_api()`).
 *
 * @tparam Value_ Type of the matrix values.
 * @tparam Index_ Type of the row/column indices.
 */
template<typename Value_, typename Index_>
class DenseMatrix final : public tatami_chunked::CustomDenseChunkedMatrix<Value_, Index_, double, DenseMatrix_internal::Manager<Index_> > {
public:
    /**
     * @param path Path to the zarr store.
     * @param key Key of the 2D array in the store, or `""` if `path` is the array itself.
     * @param options Further options.
     */
    DenseMatrix(std::string path, std::string key, const DenseMatrixOptions& options) :
        tatami_chunked::CustomDenseChunkedMatrix<Value_, Index_, double, DenseMatrix_internal::Manager<Index_> >(
            std::make_shared<DenseMatrix_internal::Manager<Index_> >(std::move(path), std::move(key)),
            DenseMatrix_internal::to_chunked_options(options)
        ) {}

    /**
     * Overload that uses the default `DenseMatrixOptions`.
     * @param path Path to the zarr store.
     * @param key Key of the 2D array in the store, or `""` if `path` is the array itself.
     */
    DenseMatrix(std::string path, std::string key) : DenseMatrix(std::move(path), std::move(key), DenseMatrixOptions()) {}
};

}

#endif
