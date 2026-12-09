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

#ifndef FCAROUGE_BENCHMARK_SUITESPARSE_HPP
#define FCAROUGE_BENCHMARK_SUITESPARSE_HPP

//! @file
//!
//! @brief The operands and products of SuiteSparse CHOLMOD in the sparse
//! library comparison.

#include "benchmark.hpp"

#include <cholmod.h>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <span>
#include <vector>

namespace fcarouge::benchmark {
//! @brief The real double precision elements of CHOLMOD.
inline constexpr int real{CHOLMOD_REAL + CHOLMOD_DOUBLE};

//! @brief The tridiagonal operand as a CHOLMOD sparse matrix, in its
//! compressed sparse column layout, sorted and packed.
inline auto sparse(const operands &data, side operand, cholmod_common &common)
    -> cholmod_sparse * {
  const auto positions{tridiagonal(data.size)};
  cholmod_sparse *matrix{cholmod_allocate_sparse(
      data.size, data.size, positions.size(), 1, 1, 0, real, &common)};
  assert(matrix != nullptr);
  const std::span columns{static_cast<int *>(matrix->p), data.size + 1};
  const std::span rows{static_cast<int *>(matrix->i), positions.size()};
  const std::span values{static_cast<double *>(matrix->x), positions.size()};
  columns[0] = 0;
  for (std::size_t index{0}; index < positions.size(); ++index) {
    const auto &[column, row]{positions[index]};
    columns[column + 1] = static_cast<int>(index + 1);
    rows[index] = static_cast<int>(row);
    values[index] = operand(data, row, column);
  }
  return matrix;
}

//! @brief The dense right-hand side operand as a CHOLMOD dense matrix.
inline auto dense(const operands &data, cholmod_common &common)
    -> cholmod_dense * {
  cholmod_dense *matrix{cholmod_allocate_dense(data.size, data.columns,
                                               data.size, real, &common)};
  assert(matrix != nullptr);
  std::ranges::copy(data.rhs, static_cast<double *>(matrix->x));
  return matrix;
}

//! @brief The elements of the dense matrix, in column-major order.
inline auto elements(const cholmod_dense &matrix) -> std::vector<double> {
  const std::span values{static_cast<const double *>(matrix.x),
                         matrix.d * matrix.ncol};
  std::vector<double> ordered;
  ordered.reserve(matrix.nrow * matrix.ncol);
  for (std::size_t column{0}; column < matrix.ncol; ++column) {
    for (std::size_t row{0}; row < matrix.nrow; ++row) {
      ordered.push_back(values[(column * matrix.d) + row]);
    }
  }
  return ordered;
}

//! @brief The elements of the sparse matrix, in column-major order.
inline auto elements(cholmod_sparse &matrix, cholmod_common &common)
    -> std::vector<double> {
  cholmod_dense *converted{cholmod_sparse_to_dense(&matrix, &common)};
  assert(converted != nullptr);
  auto values{elements(*converted)};
  cholmod_free_dense(&converted, &common);
  return values;
}
} // namespace fcarouge::benchmark

#endif // FCAROUGE_BENCHMARK_SUITESPARSE_HPP
