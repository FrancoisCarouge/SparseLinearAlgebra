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
#include "fcarouge/realtime.hpp"

#include <cholmod.h>
#include <nanobench.h>

#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <span>

namespace fcarouge::benchmark {
namespace {
//! @brief The benchmark measures, prints, and tears down its counters past its
//! entry point: it opts out of the real-time verification for its lifetime.
const not_realtime opt_out;

//! @brief The real double precision elements of CHOLMOD.
constexpr int real{CHOLMOD_REAL + CHOLMOD_DOUBLE};

//! @brief A square tridiagonal matrix of the given order, of random elements,
//! in the compressed sparse column layout of CHOLMOD.
auto make_tridiagonal(std::size_t size, random_element &random,
                      cholmod_common &common) -> cholmod_sparse * {
  const auto positions{tridiagonal(size)};
  cholmod_sparse *matrix{cholmod_allocate_sparse(size, size, positions.size(),
                                                 1, 1, 0, real, &common)};
  assert(matrix != nullptr);
  const std::span columns{static_cast<int *>(matrix->p), size + 1};
  const std::span rows{static_cast<int *>(matrix->i), positions.size()};
  const std::span values{static_cast<double *>(matrix->x), positions.size()};
  columns[0] = 0;
  for (std::size_t index{0}; index < positions.size(); ++index) {
    const auto &[column, row]{positions[index]};
    columns[column + 1] = static_cast<int>(index + 1);
    rows[index] = static_cast<int>(row);
    values[index] = random();
  }
  return matrix;
}

//! @brief Sparse matrix-dense matrix product of a tridiagonal matrix and a
//! dense matrix of the given order, of random elements.
template <std::size_t Size> void bench() {
  cholmod_common common{};
  cholmod_start(&common);
  random_element random;
  cholmod_sparse *lhs{make_tridiagonal(Size, random, common)};
  cholmod_dense *rhs{cholmod_allocate_dense(Size, Size, Size, real, &common)};
  assert(rhs != nullptr);
  for (auto &value : std::span{static_cast<double *>(rhs->x), Size * Size}) {
    value = random();
  }
  cholmod_dense *product{cholmod_zeros(Size, Size, real, &common)};
  assert(product != nullptr);
  double alpha[2]{1., 0.};
  double beta[2]{0., 0.};

  ankerl::nanobench::Bench runner;
  runner.output(nullptr)
      .title("SuiteSparse")
      .run([lhs, &alpha, &beta, rhs, product, &common]() -> void {
        const int status{
            cholmod_sdmult(lhs, 0, alpha, beta, rhs, product, &common)};
        ankerl::nanobench::doNotOptimizeAway(status);
        ankerl::nanobench::doNotOptimizeAway(product->x);
      });

  record(runner, "spmm", Size);

  cholmod_free_dense(&product, &common);
  cholmod_free_dense(&rhs, &common);
  cholmod_free_sparse(&lhs, &common);
  cholmod_finish(&common);
}
} // namespace
} // namespace fcarouge::benchmark

//! @benchmark The sparse matrix-dense matrix product of SuiteSparse CHOLMOD, of
//! one order.
auto main() -> int {
  try {
    fcarouge::benchmark::bench<${SIZE}>();
  } catch (...) {
    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}
