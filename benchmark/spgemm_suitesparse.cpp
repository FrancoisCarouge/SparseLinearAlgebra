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
#include "benchmark_suitesparse.hpp"
#include "fcarouge/realtime.hpp"

#include <cholmod.h>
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
  cholmod_common common{};
  cholmod_start(&common);
  cholmod_sparse *lhs{sparse(data, left, common)};
  cholmod_sparse *rhs{sparse(data, right, common)};
  cholmod_sparse *verified{cholmod_ssmult(lhs, rhs, 0, 1, 1, &common)};
  assert(verified != nullptr);
  verify(data, elements(*verified, common));
  cholmod_free_sparse(&verified, &common);

  ankerl::nanobench::Bench runner;
  runner.output(nullptr)
      .title("SuiteSparse")
      .run([&lhs, &rhs, &common]() -> void {
        ankerl::nanobench::doNotOptimizeAway(lhs);
        ankerl::nanobench::doNotOptimizeAway(rhs);
        cholmod_sparse *product{cholmod_ssmult(lhs, rhs, 0, 1, 1, &common)};
        ankerl::nanobench::doNotOptimizeAway(product);
        cholmod_free_sparse(&product, &common);
      });

  record(runner, "spgemm", Size);

  cholmod_free_sparse(&rhs, &common);
  cholmod_free_sparse(&lhs, &common);
  cholmod_finish(&common);
}
} // namespace
} // namespace fcarouge::benchmark

//! @benchmark The sparse matrix-sparse matrix product of SuiteSparse CHOLMOD,
//! of one order.
auto main() -> int {
  try {
    fcarouge::benchmark::bench<${SIZE}>();
  } catch (...) {
    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}
