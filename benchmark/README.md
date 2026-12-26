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

Build and run the benchmarks on Linux, building the benchmark drivers only:

```shell
git clone --depth 1 "https://github.com/FrancoisCarouge/SparseLinearAlgebra" "sparse"
rm -rf "build"
CXX=clang++-21 cmake -S "sparse" -B "build" -G "Ninja" -DCMAKE_BUILD_TYPE=Release -DBUILD_BENCHMARKING=ON
cmake --build "build" --parallel --target $(ninja -C "build" -t targets all | grep -o '^sparse_linear_algebra_benchmark_[a-z_0-9]*_bench_driver' | sort -u)
for run in $(seq 10); do taskset --cpu-list 2 ctest --test-dir "build" --tests-regex "bench" --parallel 1; done
```

The benchmarks run serially, pinned to one processor, the libraries in turn at each order, so that they share the processor's conditions: on a hybrid processor or a virtual machine, a single run varies up to twice. The ten runs append to `build/benchmark/results.txt`, and the plots keep the fastest run of each benchmark.

The sparse library comparison writes `build/benchmark/spmv.txt`, `spmm.txt`, and `spgemm.txt`, with the median instruction count where hardware performance counters are available, and plots them into `spmv.png`, `spmm.png`, and `spgemm.png` with [Matplot++](https://github.com/alandefreitas/matplotplusplus), which requires [gnuplot](http://www.gnuplot.info). Each plot is stamped with its time, commit (`-dirty` with uncommitted changes; configure again after a commit), compiler, standard library, and system, and shares the elapsed time axis of every plot, from 0.1 ns to 1 ms. The comparison fetches [Eigen](https://gitlab.com/libeigen/eigen), [SuiteSparse](https://github.com/DrTimothyAldenDavis/SuiteSparse), and, on Linux x86-64, [oneMKL](https://www.intel.com/content/www/us/en/developer/tools/oneapi/onemkl.html): about 250 MB to download, and about 90 GB for its 3,484 statically linked drivers.

### Compound Assignments

The `compound_assignment` benchmarks measure each compound assignment, `lhs op= rhs`, against the assignment of its operation, `lhs = lhs op rhs`, of double precision elements at orders 2, 4, 8, 16, and 32, and append to `build/benchmark/compound_assignment.txt`.

### Windows

Build natively with MSVC from a Developer PowerShell for Visual Studio 2026, with [CMake](https://cmake.org/download) 4.5 or later and [gnuplot](http://www.gnuplot.info) first on the `PATH`. The drivers build in batches to fit the Windows command line, and the library's drivers last, with fewer jobs: one takes up to 9 GB of memory to compile.

```powershell
& "${env:ProgramFiles}\Microsoft Visual Studio\18\Community\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
git clone --depth 1 "https://github.com/FrancoisCarouge/SparseLinearAlgebra" "sparse"
Remove-Item -Recurse -Force "build" -ErrorAction SilentlyContinue
cmake -S "sparse" -B "build" -G "Ninja" -DCMAKE_BUILD_TYPE=Release -DBUILD_BENCHMARKING=ON
$drivers = ninja -C "build" -t targets all | Select-String -Pattern '^(sparse_linear_algebra_benchmark_[a-z_0-9]*_bench_driver):' | ForEach-Object { $_.Matches[0].Groups[1].Value } | Sort-Object -Unique
$library = $drivers | Where-Object { $_ -match '_sparse_linear_algebra_\d+_bench_driver$' }
$others = $drivers | Where-Object { $_ -notmatch '_sparse_linear_algebra_\d+_bench_driver$' }
for ($first = 0; $first -lt $others.Count; $first += 300) { cmake --build "build" --parallel --target $others[$first..([Math]::Min($first + 299, $others.Count - 1))] }
for ($first = 0; $first -lt $library.Count; $first += 300) { cmake --build "build" --parallel 5 --target $library[$first..([Math]::Min($first + 299, $library.Count - 1))] }
```

The 2,584 drivers, without oneMKL, take a build tree of about 20 GB. Each links with an 8 MiB stack, as Linux reserves by default.

Before running, use the *Best performance* power mode on AC power, close other applications, pause cloud synchronization, Windows Update, and antivirus scans, and leave the computer untouched. Pin the benchmarks to one performance core other than the first logical processor: Windows has no `taskset`, so pin the PowerShell session, whose affinity CTest and the benchmarks inherit. List the efficiency class of each logical processor, the highest being the performance cores:

```powershell
Add-Type -TypeDefinition 'using System; using System.Runtime.InteropServices; public static class CpuSets { [DllImport("kernel32.dll")] static extern bool GetSystemCpuSetInformation(IntPtr information, uint length, out uint returned, IntPtr process, uint flags); public static string[] Query() { uint length; GetSystemCpuSetInformation(IntPtr.Zero, 0, out length, IntPtr.Zero, 0); IntPtr buffer = Marshal.AllocHGlobal((int)length); GetSystemCpuSetInformation(buffer, length, out length, IntPtr.Zero, 0); var rows = new System.Collections.Generic.List<string>(); for (int offset = 0; offset < length; offset += Marshal.ReadInt32(buffer, offset)) { rows.Add(Marshal.ReadByte(buffer, offset + 14) + "," + Marshal.ReadByte(buffer, offset + 18)); } Marshal.FreeHGlobal(buffer); return rows.ToArray(); } }'
[CpuSets]::Query() | ConvertFrom-Csv -Header "LogicalProcessor", "EfficiencyClass" | Format-Table
```

Run the benchmarks ten times, here pinned to logical processor 10, then restore the affinity:

```powershell
$session = Get-Process -Id $PID
$affinity = $session.ProcessorAffinity
$session.ProcessorAffinity = 1 -shl 10
foreach ($run in 1..10) { ctest --test-dir "build" --tests-regex "bench" --parallel 1 }
$session.ProcessorAffinity = $affinity
```

nanobench reads no hardware performance counter on Windows: the instruction counts are not measured.

# Results

Disclaimer: naive benchmark results for illustration purposes only.

## Constants

The speedup of the prediction of a Kalman filter when the ones of its transition `F` are constants, `1_c`, over the same ones stored: higher is better. A range spans the `-O2` and `-O3` builds. The builds are without the hardening options, each case a program of its own.

| Prediction | States | GCC 15 Speedup | Clang 21 Speedup |
| --- | --: | --: | --: |
| State, `F x` | 4 | 1.7 | 1.2 to 1.9 |
| State, `F x` | 6 | 1.6 | 1.2 to 1.4 |
| State, `F x` | 8 | 1.7 to 1.9 | 1.3 to 1.4 |
| Covariance, `F P Fᵀ` | 4 | 1.1 to 1.2 | 1.9 |
| Covariance, `F P Fᵀ` | 6 | 1.2 to 1.3 | 1.9 to 4.8 |
| Covariance, `F P Fᵀ` | 8 | 1.3 | 1.5 to 3.6 |

## Sparse Libraries

The sparse matrix-vector (SpMV), sparse matrix-dense matrix (SpMM), and sparse matrix-sparse matrix (SpGEMM) products of [Eigen](https://gitlab.com/libeigen/eigen) `SparseMatrix`, [SuiteSparse](https://github.com/DrTimothyAldenDavis/SuiteSparse) CHOLMOD, [oneMKL](https://www.intel.com/content/www/us/en/developer/tools/oneapi/onemkl.html) sparse BLAS (sequential, optimized with hints), and the library, at every order from 1 to 300. The left-hand side is a square tridiagonal matrix, the right-hand side a dense vector, a dense square matrix, and a tridiagonal matrix respectively, of the same random double precision elements for every library. The library's SpMM stops at order 184, at Clang's default constant evaluation limits.

The comparison holds the libraries to the same terms:

- Each benchmark verifies its product before measuring it, and passes the operands through `doNotOptimizeAway` at each iteration.
- Each library uses its default layout and returns its own result. The library's SpGEMM knows its result's pattern at compile time, where the others compute it and allocate their result at every product: the cost of a run-time sparsity pattern, measured as such.
- The benchmarks build with the project's options, assertions and hardening included, which apply to the header-only Eigen and the library, not to the prebuilt CHOLMOD and oneMKL.

On Linux, the library is the fastest SpMV up to order 54, on par with oneMKL to order 113, then up to 1.6 times slower than oneMKL. It is the fastest SpMM up to order 31, then 2.6 to 3.2 times slower than oneMKL. It is the fastest SpGEMM at every order, 9.5 to 26 times faster than the next library.

On Windows, built with MSVC at `/Ob3`, the library is the fastest SpMV up to order 84, on par with SuiteSparse to order 153, then up to 1.5 times slower. It is the fastest SpMM up to order 9; from order 50, a slowdown of MSVC alone makes it 10 to 12 times slower than SuiteSparse. It is the fastest SpGEMM at every order, 2 to 21 times faster than SuiteSparse.

| Linux (WSL2), Clang, libc++ | Windows, MSVC, Microsoft STL |
| --- | --- |
| <img src="spmv_wsl2.png"> | <img src="spmv_windows.png"> |
| <img src="spmm_wsl2.png"> | <img src="spmm_windows.png"> |
| <img src="spgemm_wsl2.png"> | <img src="spgemm_windows.png"> |

Intel Core Ultra 9 275HX, x86-64, pinned to one performance core, the fastest of ten runs. Linux: Clang 21.1.8, libc++ 20.1, WSL2, oneMKL 2026.2.2. Windows: MSVC 19.52 `/Ob3`, Microsoft STL, Windows 11 Pro. Eigen 5.0.1-dev, SuiteSparse 7.14.1 (CHOLMOD 5.3.5).

## Compound Assignments

Times in nanoseconds of `lhs = lhs op rhs`, the assignment, and of `lhs op= rhs`, the compound assignment. The speedup is the first over the second: higher is better. From 8x8, a compound assignment is usually faster: up to 5 times with dense operands, up to 46 times with a diagonal one. Smaller matrices gain little, and some are slower.

| Operation | Size | Clang Assignment | Clang Compound Assignment | Clang Speedup | GCC Assignment | GCC Compound Assignment | GCC Speedup |
| --- | --- | --: | --: | --: | --: | --: | --: |
| `dense += dense` | 2x2 | 1.93 | 1.86 | 1.04 | 1.92 | 1.88 | 1.02 |
| `dense += dense` | 4x4 | 1.95 | 3.02 | 0.65 | 2.23 | 2.82 | 0.79 |
| `dense += dense` | 8x8 | 8.16 | 6.34 | 1.29 | 25.36 | 6.63 | 3.83 |
| `dense += dense` | 16x16 | 34.55 | 24.94 | 1.39 | 52.54 | 26.50 | 1.98 |
| `dense += dense` | 32x32 | 136.24 | 68.36 | 1.99 | 157.69 | 87.22 | 1.81 |
| `dense += diagonal` | 2x2 | 1.86 | 1.87 | 0.99 | 2.39 | 1.87 | 1.28 |
| `dense += diagonal` | 4x4 | 1.86 | 1.86 | 1.00 | 2.39 | 1.88 | 1.27 |
| `dense += diagonal` | 8x8 | 18.59 | 1.87 | 9.94 | 31.49 | 2.00 | 15.74 |
| `dense += diagonal` | 16x16 | 71.95 | 3.35 | 21.48 | 85.60 | 3.00 | 28.53 |
| `dense += diagonal` | 32x32 | 284.78 | 6.61 | 43.08 | 274.75 | 7.09 | 38.75 |
| `dense -= dense` | 2x2 | 1.87 | 1.87 | 1.00 | 1.87 | 1.88 | 0.99 |
| `dense -= dense` | 4x4 | 1.87 | 3.01 | 0.62 | 2.10 | 2.79 | 0.75 |
| `dense -= dense` | 8x8 | 7.99 | 6.32 | 1.26 | 25.14 | 6.61 | 3.80 |
| `dense -= dense` | 16x16 | 34.11 | 25.06 | 1.36 | 52.61 | 26.43 | 1.99 |
| `dense -= dense` | 32x32 | 131.92 | 68.53 | 1.92 | 158.00 | 87.36 | 1.81 |
| `dense -= diagonal` | 2x2 | 1.86 | 1.88 | 0.99 | 2.36 | 1.87 | 1.26 |
| `dense -= diagonal` | 4x4 | 1.85 | 1.86 | 0.99 | 2.38 | 1.88 | 1.27 |
| `dense -= diagonal` | 8x8 | 18.70 | 1.92 | 9.74 | 30.80 | 1.94 | 15.88 |
| `dense -= diagonal` | 16x16 | 72.92 | 3.36 | 21.70 | 84.62 | 2.99 | 28.30 |
| `dense -= diagonal` | 32x32 | 279.93 | 7.75 | 36.12 | 326.96 | 7.11 | 45.99 |
| `dense *= scalar` | 2x2 | 1.86 | 1.85 | 1.01 | 2.25 | 1.87 | 1.20 |
| `dense *= scalar` | 4x4 | 1.86 | 1.86 | 1.00 | 2.89 | 1.88 | 1.54 |
| `dense *= scalar` | 8x8 | 8.08 | 6.35 | 1.27 | 25.93 | 6.48 | 4.00 |
| `dense *= scalar` | 16x16 | 32.55 | 24.44 | 1.33 | 46.39 | 24.66 | 1.88 |
| `dense *= scalar` | 32x32 | 126.67 | 56.93 | 2.23 | 139.01 | 75.36 | 1.84 |
| `dense *= diagonal` | 2x2 | 1.86 | 1.86 | 1.00 | 1.87 | 1.87 | 1.00 |
| `dense *= diagonal` | 4x4 | 1.86 | 1.86 | 1.00 | 1.95 | 1.92 | 1.02 |
| `dense *= diagonal` | 8x8 | 6.31 | 6.32 | 1.00 | 6.54 | 4.52 | 1.45 |
| `dense *= diagonal` | 16x16 | 43.48 | 24.21 | 1.80 | 24.11 | 15.49 | 1.56 |
| `dense *= diagonal` | 32x32 | 242.01 | 50.46 | 4.80 | 176.91 | 50.43 | 3.51 |
| `dense *= dense` | 2x2 | 2.83 | 2.80 | 1.01 | 2.85 | 2.85 | 1.00 |
| `dense *= dense` | 4x4 | 5.12 | 4.70 | 1.09 | 5.50 | 5.42 | 1.01 |
| `dense *= dense` | 8x8 | 31.83 | 30.16 | 1.06 | 33.00 | 29.97 | 1.10 |
| `dense *= dense` | 16x16 | 314.85 | 258.93 | 1.22 | 1291.10 | 280.45 | 4.60 |
| `dense *= dense` | 32x32 | 13964.25 | 12112.09 | 1.15 | 13250.34 | 11999.39 | 1.10 |
| `upper *= upper` | 2x2 | 2.41 | 2.41 | 1.00 | 2.80 | 2.81 | 1.00 |
| `upper *= upper` | 4x4 | 3.33 | 3.42 | 0.97 | 3.85 | 3.82 | 1.01 |
| `upper *= upper` | 8x8 | 12.91 | 12.37 | 1.04 | 13.12 | 13.76 | 0.95 |
| `upper *= upper` | 16x16 | 85.13 | 77.11 | 1.10 | 116.12 | 108.12 | 1.07 |
| `upper *= upper` | 32x32 | 2623.10 | 2787.75 | 0.94 | 2666.59 | 2824.08 | 0.94 |

Intel Core Ultra 9 275HX, x86-64, WSL2, pinned to one processor, Release, the fastest of ten runs. Clang 21 with libc++, GCC 15 with libstdc++.
