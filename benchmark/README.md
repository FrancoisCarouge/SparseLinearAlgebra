# Benchmarks

## Embedded Footprint

The [embedded footprint](https://francoiscarouge.github.io/SparseLinearAlgebra/footprint.xhtml) measures the flash, RAM, and worst-case stack sizes of each operation, for the [configurations](https://github.com/FrancoisCarouge/SparseLinearAlgebra/tree/master/benchmark/footprint) of a dense, a tridiagonal, and a diagonal pattern of single precision floating point elements, per optimization level, on a bare-metal Arm Cortex-M4 target.

Measure on Linux with the Arm GNU Toolchain:

```shell
git clone --depth 1 "https://github.com/FrancoisCarouge/SparseLinearAlgebra" "sparse"
cmake -S "sparse" -B "build" --toolchain "cmake/toolchain_arm_cortex_m4.cmake"
cmake --build "build" --parallel
ctest --test-dir "build" --output-on-failure --parallel
```

The tests write the measurements to `build/footprint/index.html`, and fail on any size change, larger or smaller, from its `footprint()` line in [footprint/CMakeLists.txt](https://github.com/FrancoisCarouge/SparseLinearAlgebra/blob/master/benchmark/footprint/CMakeLists.txt). The criteria hold for the toolchain of the continuous integration runner, `gcc-arm-none-eabi` 14.2 on Ubuntu 26.04. To accept a change, update the line, with its reason in the commit message.

## Speed

Build and run the benchmarks on Linux platform, building the benchmark drivers only:

```shell
git clone --depth 1 "https://github.com/FrancoisCarouge/SparseLinearAlgebra" "sparse"
rm -rf "build"
CXX=clang++-21 cmake -S "sparse" -B "build" -G "Ninja" -DCMAKE_BUILD_TYPE=Release -DBUILD_BENCHMARKING=ON
cmake --build "build" --parallel --target $(ninja -C "build" -t targets all | grep -o '^sparse_linear_algebra_benchmark_[a-z_0-9]*_bench_driver' | sort -u)
taskset --cpu-list 2 ctest --test-dir "build" --tests-regex "bench" --parallel 1
```

The benchmarks run serially, pinned by `taskset` to one processor: on a hybrid processor, the scheduler otherwise moves them between its performance and efficiency cores, and the same benchmark measures up to twice as long from one run to the next. The results are appended to `build/benchmark/results.txt`.

The sparse library comparison appends its results to `build/benchmark/spmv.txt`, `spmm.txt`, and `spgemm.txt`, with a last column of the median count of instructions where the hardware performance counters are available, as Kalman's benchmarks report, and plots them into `spmv.png`, `spmm.png`, and `spgemm.png` with [Matplot++](https://github.com/alandefreitas/matplotplusplus), which requires [gnuplot](http://www.gnuplot.info). It fetches [Eigen](https://gitlab.com/libeigen/eigen), [SuiteSparse](https://github.com/DrTimothyAldenDavis/SuiteSparse), and, on Linux x86-64, [oneMKL](https://www.intel.com/content/www/us/en/developer/tools/oneapi/onemkl.html) from Intel's Python package distribution: about 250 MB to download, and about 100 MB per oneMKL benchmark driver, statically linked.

# Results

Disclaimer: naive benchmark results for illustration purposes only.

The square matrix-matrix product of a dense, a tridiagonal, and a diagonal pattern, of random double precision floating point elements. The cost follows the count of elementary products of each pattern, not the shape: cubic for the dense pattern, linear for the tridiagonal and the diagonal patterns.

Clang 21.1.8, libc++, x86-64.

| Title | Size | Median Elapsed Time (ns) | Median Absolute Percentage Error (%) |
| --- | --- | --- | --- |
| dense | 2x2 | 0.88 | 7.96 |
| tridiagonal | 2x2 | 0.84 | 4.63 |
| diagonal | 2x2 | 0.20 | 1.38 |
| dense | 4x4 | 39.00 | 5.70 |
| tridiagonal | 4x4 | 16.17 | 2.17 |
| diagonal | 4x4 | 0.34 | 6.18 |
| dense | 8x8 | 237.69 | 2.74 |
| tridiagonal | 8x8 | 39.56 | 2.91 |
| diagonal | 8x8 | 0.60 | 2.66 |
| dense | 16x16 | 2061.06 | 4.22 |
| tridiagonal | 16x16 | 72.84 | 2.66 |
| diagonal | 16x16 | 1.21 | 2.44 |

## Sparse Library Comparison

The sparse matrix-vector (SpMV), sparse matrix-dense matrix (SpMM), and sparse matrix-sparse matrix (SpGEMM) products of [Eigen](https://gitlab.com/libeigen/eigen) `SparseMatrix`, [SuiteSparse](https://github.com/DrTimothyAldenDavis/SuiteSparse) CHOLMOD (`cholmod_sdmult` and `cholmod_ssmult`), [oneMKL](https://www.intel.com/content/www/us/en/developer/tools/oneapi/onemkl.html) sparse BLAS (`mkl_sparse_d_mv`, `mkl_sparse_d_mm`, and `mkl_sparse_spmm`, sequential, optimized with hints before the measurement), and the library, of every order up to 32, every multiple of 10, and every power of two, up to 256. The left-hand side is a square tridiagonal matrix of the order, the right-hand side a dense vector, a dense square matrix, and a tridiagonal matrix of the order respectively, of the same random double precision floating point elements for every library. The library's products stop where their product terms exceed Clang's default constant evaluation limits: SpMM at order 110, SpGEMM at order 250.

The comparison holds the libraries to the same terms:

- Each benchmark verifies its product against the product of the operands by definition before measuring it.
- Each iteration passes the operands through nanobench's `doNotOptimizeAway`, so that no library's product is computed once, out of the measured loop.
- Each library uses its default layout: compressed sparse column for Eigen and CHOLMOD, compressed sparse row for oneMKL, and the library's compile-time pattern. Each returns its own result: in place for the sparse matrix-dense products of Eigen, CHOLMOD, and oneMKL, a new sparse matrix for their SpGEMM, and a new matrix by value for the library.
- The library's SpGEMM knows the pattern of its result at compile time, where Eigen, CHOLMOD, and oneMKL compute it, then allocate and fill their result at every product: the cost of a run-time sparsity pattern, measured as such.
- The benchmarks are built with the project's options, its assertions and hardening included, as Kalman's are. They apply to the header-only Eigen and the library, not to the prebuilt CHOLMOD and oneMKL libraries.

The library is the fastest SpMV up to order 60, within about 10% of oneMKL up to order 140, then up to 1.5 times slower than oneMKL at order 256. It is the fastest SpMM up to order 14, on par with oneMKL and SuiteSparse up to order 31, then slower: about 3 times slower than oneMKL at order 64. It is the fastest SpGEMM at every order it compiles, by 20 to 140 times.

Clang 21.1.8, libc++, Intel Core Ultra 9 275HX, x86-64, Linux (WSL2), pinned to one processor. Eigen 5.0.1-dev, SuiteSparse 7.14.1 (CHOLMOD 5.3.5), oneMKL 2026.2.2. WSL2 exposes no hardware performance counter: the instruction counts are not measured.

<img src="spmv.png">

<img src="spmm.png">

<img src="spgemm.png">
