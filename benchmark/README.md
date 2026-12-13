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

The prediction of a Kalman filter, of a transition whose ones are constants, `1_c`, rather than stored, built at `-O2` and `-O3` without the hardening options, each case a program of its own:

| Prediction | States | GCC 15 | Clang 21 |
| --- | --- | --- | --- |
| State, `F x` | 4, 6, 8 | 1.7, 1.6, 1.7 to 1.9 times faster | 1.2 to 1.9, 1.2 to 1.4, 1.3 to 1.4 times faster |
| Covariance, `F P Fᵀ` | 4, 6, 8 | 1.1 to 1.2, 1.2 to 1.3, 1.3 times faster | 1.9, 1.9 to 4.8, 1.5 to 3.6 times faster |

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
