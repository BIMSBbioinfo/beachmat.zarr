#ifndef TATAMI_ZARR_HPP
#define TATAMI_ZARR_HPP

/**
 * @file tatami_zarr.hpp
 * @brief tatami matrices backed by zarr arrays, read with the C interface of Rcppz5.
 *
 * Include it after Rtatami.h (or after defining the tatami parallelization
 * macros). The matrices must be constructed on the main R thread with the
 * Rcppz5 namespace loaded; extraction can then run in parallel.
 */

/**
 * @namespace tatami_zarr
 * @brief tatami bindings for zarr arrays.
 */

#include "DenseMatrix.hpp"
#include "CompressedSparseMatrix.hpp"

#endif
