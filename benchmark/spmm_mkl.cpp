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
#include <mkl_types.h>
#include <nanobench.h>

#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <vector>

namespace fcarouge::benchmark {
namespace {
//! @brief The benchmark measures, prints, and tears down its counters past its
//! entry point: it opts out of the real-time verification for its lifetime.
const not_realtime opt_out;

//! @brief Sparse matrix-dense matrix product of a tridiagonal matrix and a
//! dense square matrix of the given order, of random elements.
template <std::size_t Size> void bench() {
  constexpr auto order{static_cast<MKL_INT>(Size)};
  const operands data{dense_operands(Size, Size)};
  csr_matrix lhs;
  sparse(data, left, lhs);
  std::vector<double> rhs{data.rhs};
  std::vector<double> product(Size * Size);
  [[maybe_unused]] const sparse_status_t hint{mkl_sparse_set_mm_hint(
      lhs.handle, SPARSE_OPERATION_NON_TRANSPOSE, general,
      SPARSE_LAYOUT_COLUMN_MAJOR, order, expected_calls)};
  assert(hint == SPARSE_STATUS_SUCCESS);
  [[maybe_unused]] const sparse_status_t optimization{
      mkl_sparse_optimize(lhs.handle)};
  assert(optimization == SPARSE_STATUS_SUCCESS);
  [[maybe_unused]] const sparse_status_t status{
      mkl_sparse_d_mm(SPARSE_OPERATION_NON_TRANSPOSE, 1., lhs.handle, general,
                      SPARSE_LAYOUT_COLUMN_MAJOR, rhs.data(), order, order, 0.,
                      product.data(), order)};
  assert(status == SPARSE_STATUS_SUCCESS);
  verify(data, product);

  ankerl::nanobench::Bench runner;
  runner.output(nullptr).title("oneMKL").run([&lhs, &rhs, &product]() -> void {
    ankerl::nanobench::doNotOptimizeAway(lhs.handle);
    ankerl::nanobench::doNotOptimizeAway(rhs);
    const sparse_status_t result{
        mkl_sparse_d_mm(SPARSE_OPERATION_NON_TRANSPOSE, 1., lhs.handle, general,
                        SPARSE_LAYOUT_COLUMN_MAJOR, rhs.data(), order, order,
                        0., product.data(), order)};
    ankerl::nanobench::doNotOptimizeAway(result);
    ankerl::nanobench::doNotOptimizeAway(product);
  });

  record(runner, "spmm", Size);

  mkl_sparse_destroy(lhs.handle);
}
} // namespace
} // namespace fcarouge::benchmark

//! @benchmark The sparse matrix-dense matrix product of oneMKL, of one order.
auto main() -> int {
  try {
    fcarouge::benchmark::bench<${SIZE}>();
  } catch (...) {
    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}
