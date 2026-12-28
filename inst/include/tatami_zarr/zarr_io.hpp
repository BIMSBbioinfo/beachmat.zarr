#ifndef TATAMI_ZARR_ZARR_IO_HPP
#define TATAMI_ZARR_ZARR_IO_HPP

#include "Rcppz5/c_api.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

/**
 * @file zarr_io.hpp
 * @brief Zarr arrays through the C interface of Rcppz5.
 *
 * The second half defines the few names that the sparse readers copied from
 * tatami_hdf5 (sparse_primary.hpp, sparse_secondary.hpp) use in place of the
 * HDF5 library, so that those files stay as they are upstream.
 */

namespace tatami_zarr {

/**
 * @return The C interface of the installed Rcppz5.
 * Call it from the main R thread with the Rcppz5 namespace loaded, as it uses `R_GetCCallable()`.
 */
inline const Rcppz5_api* load_api() {
    const Rcppz5_api* api = Rcppz5_load_api();
    if (api == NULL) {
        throw std::runtime_error("the installed Rcppz5 does not provide the C interface that this package was built with");
    }
    return api;
}

/**
 * @brief An opened zarr array.
 *
 * Like the Rcppz5 handle it holds, it must not be used by two threads at once:
 * each extractor opens its own.
 */
class Array {
public:
    Array() = default;

    Array(const Rcppz5_api* api, const std::string& path, const std::string& key) : my_api(api) {
        char err[512] = "";
        my_handle = my_api->open(path.c_str(), key.c_str(), err, sizeof(err));
        if (my_handle == NULL) {
            throw std::runtime_error("failed to open '" + key + "' in '" + path + "': " + err);
        }
    }

    ~Array() {
        if (my_handle != NULL) {
            my_api->close(my_handle);
        }
    }

    Array(const Array&) = delete;
    Array& operator=(const Array&) = delete;

    Array(Array&& other) noexcept : my_api(other.my_api), my_handle(other.my_handle) {
        other.my_handle = NULL;
    }

    Array& operator=(Array&& other) noexcept {
        if (this != &other) {
            if (my_handle != NULL) {
                my_api->close(my_handle);
            }
            my_api = other.my_api;
            my_handle = other.my_handle;
            other.my_handle = NULL;
        }
        return *this;
    }

    std::vector<std::uint64_t> shape() const {
        std::vector<std::uint64_t> out(my_api->ndim(my_handle));
        my_api->shape(my_handle, out.data(), out.size());
        return out;
    }

    std::vector<std::uint64_t> chunks() const {
        std::vector<std::uint64_t> out(my_api->ndim(my_handle));
        my_api->chunks(my_handle, out.data(), out.size());
        return out;
    }

    Rcppz5_type dtype() const {
        return my_api->dtype(my_handle);
    }

    /**
     * Read the region `[offset, offset + count)`, row-major, converted to `type`.
     */
    void read(const std::uint64_t* offset, const std::uint64_t* count, Rcppz5_type type, void* out) const {
        char err[512] = "";
        if (my_api->read(my_handle, offset, count, type, out, err, sizeof(err)) != 0) {
            throw std::runtime_error(err);
        }
    }

    /**
     * `H5::DataSet::read()` of a 1D range: reads the range selected in `file`; `memory` is not used.
     */
    template<class Selection_>
    void read(void* out, Rcppz5_type type, const Selection_& memory, const Selection_& file) const {
        (void)memory;
        read(&file.start, &file.count, type, out);
    }

private:
    const Rcppz5_api* my_api = NULL;
    Rcppz5_array* my_handle = NULL;
};

/**
 * @return Whether `type` is an integer type.
 */
inline bool is_integer(Rcppz5_type type) {
    return type >= RCPPZ5_INT8 && type <= RCPPZ5_UINT64;
}

/*
 * Stand-ins for the HDF5 names used by the readers copied from tatami_hdf5.
 */

typedef std::uint64_t hsize_t;

enum SelectionOperator { H5S_SELECT_SET };

// Stands in for H5::DataSpace: remembers the 1D range [start, start + count).
struct Selection {
    hsize_t start = 0;
    hsize_t count = 0;

    void selectHyperslab(SelectionOperator, const hsize_t* count_, const hsize_t* start_) {
        count = *count_;
        start = *start_;
    }

    void setExtentSimple(int, const hsize_t*) {}

    void selectAll() {}
};

// The element type that Rcppz5 converts to when reading into T.
template<typename T>
Rcppz5_type define_mem_type() {
    static_assert(std::is_arithmetic<T>::value && (sizeof(T) == 4 || sizeof(T) == 8), "Rcppz5 reads into 32- and 64-bit numbers only");
    if constexpr(std::is_floating_point<T>::value) {
        return sizeof(T) == 4 ? RCPPZ5_FLOAT32 : RCPPZ5_FLOAT64;
    } else if constexpr(std::is_signed<T>::value) {
        return sizeof(T) == 4 ? RCPPZ5_INT32 : RCPPZ5_INT64;
    } else {
        return sizeof(T) == 4 ? RCPPZ5_UINT32 : RCPPZ5_UINT64;
    }
}

// HDF5 is not thread-safe, so tatami_hdf5 runs every HDF5 call under a lock.
// Rcppz5 handles are never shared between threads here and z5's codecs keep
// no global state, so nothing needs to be locked.
template<class Function_>
void serialize(Function_ f) {
    f();
}

}

#endif
