# beachmat.zarr

beachmat.zarr lets C++ code that works on [tatami](https://github.com/tatami-inc/tatami)
matrices, such as that of [scrapper](https://bioconductor.org/packages/scrapper), read
[ZarrArray](https://bioconductor.org/packages/ZarrArray) matrices directly from the zarr
store with [Rcppz5](https://github.com/BIMSBbioinfo/Rcppz5), instead of in blocks through
DelayedArray. It is to zarr what [beachmat.hdf5](https://bioconductor.org/packages/beachmat.hdf5)
is to HDF5.

It adds `beachmat::initializeCpp()` methods for dense (`ZarrArray`) and AnnData-style sparse
(`ZarrSparseMatrix`) matrices. The C++ side is the header library `tatami_zarr` in
`inst/include`, which other packages can link to.

## Installation

```r
install.packages("beachmat.zarr", repos = c("https://bimsbbioinfo.r-universe.dev", getOption("repos")))
```

## Usage

Load the package; functions that call `initializeCpp()` then use it:

```r
library(beachmat.zarr)
x <- ZarrArray::ZarrSparseMatrix("pbmc.zarr", "X")
qc <- scrapper::computeRnaQcMetrics(x, subsets = list())
```
