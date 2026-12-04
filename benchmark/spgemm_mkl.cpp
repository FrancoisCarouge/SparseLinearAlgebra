/* Sparse Linear Algebra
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

For more information, please refer to <https://unlicense.org> */

#include "benchmark.hpp"
#include "benchmark_mkl.hpp"
#include "fcarouge/realtime.hpp"

#include <mkl_spblas.h>
#include <nanobench.h>

#include <cassert>
#include <cstddef>
#include <cstdlib>

namespace fcarouge::benchmark {
namespace {
//! @brief The benchmark measures, prints, and tears down its counters past its
//! entry point: it opts out of the real-time verification for its lifetime.
const not_realtime opt_out;

//! @brief Sparse matrix-sparse matrix product of two tridiagonal matrices of
//! the given order, of random elements.
template <std::size_t Size> void bench() {
  const operands data{tridiagonal_operands(Size)};
  csr_matrix lhs;
  sparse(data, left, lhs);
  csr_matrix rhs;
  sparse(data, right, rhs);
  sparse_matrix_t verified{nullptr};
  [[maybe_unused]] const sparse_status_t status{mkl_sparse_spmm(
      SPARSE_OPERATION_NON_TRANSPOSE, lhs.handle, rhs.handle, &verified)};
  assert(status == SPARSE_STATUS_SUCCESS);
  verify(data, elements(verified));
  mkl_sparse_destroy(verified);

  ankerl::nanobench::Bench runner;
  runner.output(nullptr).title("oneMKL").run([&lhs, &rhs]() -> void {
    ankerl::nanobench::doNotOptimizeAway(lhs.handle);
    ankerl::nanobench::doNotOptimizeAway(rhs.handle);
    sparse_matrix_t product{nullptr};
    const sparse_status_t result{mkl_sparse_spmm(
        SPARSE_OPERATION_NON_TRANSPOSE, lhs.handle, rhs.handle, &product)};
    ankerl::nanobench::doNotOptimizeAway(result);
    ankerl::nanobench::doNotOptimizeAway(product);
    mkl_sparse_destroy(product);
  });

  record(runner, "spgemm", Size);

  mkl_sparse_destroy(rhs.handle);
  mkl_sparse_destroy(lhs.handle);
}
} // namespace
} // namespace fcarouge::benchmark

//! @benchmark The sparse matrix-sparse matrix product of oneMKL, of one order.
auto main() -> int {
  try {
    fcarouge::benchmark::bench<${SIZE}>();
  } catch (...) {
    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}
