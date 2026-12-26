#[[ Sparse Linear Algebra
Version 0.3.0
https://github.com/FrancoisCarouge/SparseLinearAlgebra

SPDX-License-Identifier: Unlicense

This is free and unencumbered software released into the public domain.

Anyone is free to copy, modify, publish, use, compile, sell, or
distribute this software, either in source code form or as a compiled
binary, for any purpose, commercial or non-commercial, and by any
means.

In jurisdictions that recognize copyright laws, the author or authors
of this software dedicate any and all copyright interest in the
software to the public domain. We make this dedication for the benefit
of the public at large and to the detriment of our heirs and
successors. We intend this dedication to be an overt act of
relinquishment in perpetuity of all present and future rights to this
software under copyright law.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
IN NO EVENT SHALL THE AUTHORS BE LIABLE FOR ANY CLAIM, DAMAGES OR
OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
OTHER DEALINGS IN THE SOFTWARE.

For more information, please refer to <https://unlicense.org> ]]

if(NOT BUILD_TESTING)
  return()
endif()

add_subdirectory("footprint")

if(CMAKE_CROSSCOMPILING)
  return()
endif()

FetchContent_Declare(
  nanobench
  GIT_REPOSITORY "https://github.com/martinus/nanobench.git"
  GIT_SHALLOW TRUE
  SYSTEM
  FIND_PACKAGE_ARGS NAMES nanobench)
FetchContent_MakeAvailable(nanobench)

target_link_libraries(nanobench PRIVATE sparse_linear_algebra_options)

bench("constant" "4")

if(BUILD_BENCHMARKING)
  bench("compound_assignment" "2")
  bench("compound_assignment" "4")
  bench("compound_assignment" "16")
  bench("compound_assignment" "32")
  bench("constant" "6")
  bench("constant" "8")
  bench("product" "2")
  bench("product" "4")
  bench("product" "8")
endif()

bench("compound_assignment" "8")

# A 32 by 32 dense pattern's product terms exceed the compilers' default
# constant evaluation limits.
bench("product" "16")

if(NOT BUILD_BENCHMARKING)
  return()
endif()

# The comparison of the sparse matrix-vector (SpMV), sparse matrix-dense matrix
# (SpMM), and sparse matrix-sparse matrix (SpGEMM) products of Eigen, oneMKL,
# SuiteSparse, and the library.
FetchContent_Declare(
  eigen
  GIT_REPOSITORY "https://gitlab.com/libeigen/eigen.git"
  GIT_SHALLOW TRUE
  SYSTEM
  FIND_PACKAGE_ARGS NAMES Eigen3)

FetchContent_Declare(
  matplotplusplus
  GIT_REPOSITORY "https://github.com/alandefreitas/matplotplusplus.git"
  GIT_SHALLOW TRUE
  SYSTEM
  FIND_PACKAGE_ARGS NAMES matplot)

# The CHOLMOD MatrixOps module alone, whose products need neither BLAS nor
# LAPACK. SuiteSparse names a BLAS vendor even when it requires none.
set(BLA_VENDOR "Generic")
set(BUILD_SHARED_LIBS OFF)
set(BUILD_STATIC_LIBS ON)
set(CHOLMOD_CAMD OFF)
set(CHOLMOD_CHOLESKY OFF)
set(CHOLMOD_MODIFY OFF)
set(CHOLMOD_PARTITION OFF)
set(CHOLMOD_SUPERNODAL OFF)
set(SUITESPARSE_ENABLE_PROJECTS "cholmod")
set(SUITESPARSE_REQUIRE_BLAS OFF)
set(SUITESPARSE_USE_CUDA OFF)
set(SUITESPARSE_USE_FORTRAN OFF)
set(SUITESPARSE_USE_OPENMP OFF)
FetchContent_Declare(
  suitesparse
  GIT_REPOSITORY "https://github.com/DrTimothyAldenDavis/SuiteSparse.git"
  GIT_TAG "stable"
  GIT_SHALLOW TRUE
  EXCLUDE_FROM_ALL
  SYSTEM
  FIND_PACKAGE_ARGS NAMES CHOLMOD)

FetchContent_MakeAvailable(eigen matplotplusplus suitesparse)

# oneMKL has no source repository: its sequential static libraries are fetched
# from Intel's Python package distributions, for Linux on x86-64 only.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux"
   AND CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64")
  FetchContent_Declare(
    mkl_include
    URL
      "https://files.pythonhosted.org/packages/a8/db/46192a1428f8430502970f59f650a08e3b0d0732afea1f005a32cd81ac0d/mkl_include-2026.2.2-py2.py3-none-manylinux_2_28_x86_64.whl"
    URL_HASH
      "SHA256=17cc4f5c337b1f2590b6a99b29750418095b2489104a1861fa180bf1aa4d8ac0"
    DOWNLOAD_NAME "mkl_include.zip")
  FetchContent_Declare(
    mkl_static
    URL
      "https://files.pythonhosted.org/packages/c2/41/5b3058462f9e531933426e42fde96a3cb321d1d92912abe0598416007086/mkl_static-2026.2.2-py2.py3-none-manylinux_2_28_x86_64.whl"
    URL_HASH
      "SHA256=e2cdb72c2f92e8ac59294af4dcd414d4ebe9efbf350fd63fd246e8caf2ad24df"
    DOWNLOAD_NAME "mkl_static.zip")
  FetchContent_MakeAvailable(mkl_include mkl_static)
  find_package(Threads REQUIRED)

  set(MKL_LIBRARIES "${mkl_static_SOURCE_DIR}/mkl_static-2026.2.2.data/data/lib"
  )
  add_library(sparse_linear_algebra_mkl INTERFACE)
  target_include_directories(
    sparse_linear_algebra_mkl
    SYSTEM
    INTERFACE "${mkl_include_SOURCE_DIR}/mkl_include-2026.2.2.data/data/include"
  )
  target_link_libraries(
    sparse_linear_algebra_mkl
    INTERFACE
      "$<LINK_GROUP:RESCAN,${MKL_LIBRARIES}/libmkl_intel_lp64.a,${MKL_LIBRARIES}/libmkl_sequential.a,${MKL_LIBRARIES}/libmkl_core.a>"
      Threads::Threads m ${CMAKE_DL_LIBS})
  set(LIBRARIES "eigen" "mkl" "sparse_linear_algebra" "suitesparse")
else()
  set(LIBRARIES "eigen" "sparse_linear_algebra" "suitesparse")
endif()

# The libraries linked by the benchmarks of each library.
set(LINK_eigen Eigen3::Eigen)
set(LINK_mkl sparse_linear_algebra_mkl)
set(LINK_sparse_linear_algebra "")
set(LINK_suitesparse
    "$<IF:$<TARGET_EXISTS:SuiteSparse::CHOLMOD_static>,SuiteSparse::CHOLMOD_static,SuiteSparse::CHOLMOD>"
)

# The largest order of each product of the library: the product terms of a
# larger order exceed Clang's default constant evaluation limits.
set(LIMIT_spgemm 300)
set(LIMIT_spmm 184)
set(LIMIT_spmv 300)

set(BENCHMARKS "")
# The libraries are measured in turn at each order, so that they share the
# conditions of the processor.
foreach(OPERATION IN ITEMS "spgemm" "spmm" "spmv")
  # Every order from 1 to 300.
  foreach(ORDER RANGE 1 300)
    foreach(LIBRARY IN LISTS LIBRARIES)
      if(LIBRARY STREQUAL "sparse_linear_algebra"
         AND ORDER GREATER LIMIT_${OPERATION})
        continue()
      endif()
      set(NAME "${OPERATION}_${LIBRARY}")
      bench("${NAME}" "${ORDER}")
      set(BENCH_TARGET "sparse_linear_algebra_benchmark_${NAME}_${ORDER}_bench")
      target_include_directories(
        ${BENCH_TARGET}_driver
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
      target_link_libraries(${BENCH_TARGET}_driver PRIVATE ${LINK_${LIBRARY}})
      # The library's operands and products are stored in place, on the stack:
      # an 8 MiB stack, as Linux reserves by default, where Windows reserves 1
      # MiB, which the library's largest SpMM overflows.
      target_link_options(
        ${BENCH_TARGET}_driver
        PRIVATE "$<$<LINK_LANG_AND_ID:CXX,MSVC>:/STACK:8388608>")
      if(LIBRARY STREQUAL "eigen")
        # Eigen's internal assertions are left out of its measurement, as the
        # other libraries' are.
        target_compile_definitions(
          ${BENCH_TARGET}_driver
          PRIVATE "EIGEN_NO_DEBUG")
      endif()
      list(APPEND BENCHMARKS "${BENCH_TARGET}")
    endforeach()
  endforeach()
endforeach()

# The plots are stamped with the commit of the code configured, unknown outside
# of a git repository, and the compiler and its version, and the system of the
# benchmarks, replacing
# the `${COMMIT}`, `${CMAKE_CXX_COMPILER_ID}`, and `${CMAKE_SYSTEM_NAME}`
# placeholders of the plot.
find_package(Git QUIET)
set(COMMIT "")
if(GIT_FOUND)
  execute_process(
    COMMAND "${GIT_EXECUTABLE}" describe --always --dirty --abbrev=12
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    OUTPUT_VARIABLE COMMIT OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
endif()
if(NOT COMMIT)
  set(COMMIT "unknown")
endif()
configure_file("plot.cpp" "plot_configured.cpp")

# The plots are also stamped with the standard library implementation of the
# benchmarks, which the plot, built with the default standard library of the
# compiler, does not share: a program built with the options of the benchmarks
# writes it into the `standard_library.txt` file, which the plot reads.
add_executable(sparse_linear_algebra_benchmark_standard_library
               "standard_library.cpp")
target_link_libraries(
  sparse_linear_algebra_benchmark_standard_library
  PRIVATE sparse_linear_algebra_options)
add_custom_command(
  OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/standard_library.txt"
  COMMAND sparse_linear_algebra_benchmark_standard_library
  WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
  DEPENDS sparse_linear_algebra_benchmark_standard_library)
add_custom_target(
  sparse_linear_algebra_benchmark_standard_library_text
  DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/standard_library.txt")

# The plot links Matplot++ with the default standard library of the compiler,
# not the project's options.
add_executable(sparse_linear_algebra_benchmark_plot_bench_driver
               "${CMAKE_CURRENT_BINARY_DIR}/plot_configured.cpp")
# Matplot++ requires C++17 only: the plot requires the C++23 dialect it uses,
# which MSVC, without a recorded C++26 standard, would not otherwise select.
target_compile_features(
  sparse_linear_algebra_benchmark_plot_bench_driver
  PRIVATE cxx_std_23)
target_link_libraries(
  sparse_linear_algebra_benchmark_plot_bench_driver
  PRIVATE Matplot++::matplot sparse_linear_algebra_realtime)
add_dependencies(sparse_linear_algebra_benchmark_plot_bench_driver
                 sparse_linear_algebra_benchmark_standard_library_text)
add_test(
  NAME sparse_linear_algebra_benchmark_plot_bench
  COMMAND $<TARGET_FILE:sparse_linear_algebra_benchmark_plot_bench_driver>)
set_tests_properties(
  sparse_linear_algebra_benchmark_plot_bench
  PROPERTIES DEPENDS "${BENCHMARKS}")
