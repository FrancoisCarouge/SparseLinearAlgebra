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

#ifndef FCAROUGE_BENCHMARK_MKL_HPP
#define FCAROUGE_BENCHMARK_MKL_HPP

//! @file
//!
//! @brief The operands and products of oneMKL in the sparse library
//! comparison.

#include "benchmark.hpp"

#include <mkl_spblas.h>
#include <mkl_types.h>

#include <cassert>
#include <cstddef>
#include <span>
#include <vector>

namespace fcarouge::benchmark {
//! @brief The general matrix description of oneMKL.
inline constexpr matrix_descr general{.type = SPARSE_MATRIX_TYPE_GENERAL,
                                      .mode = SPARSE_FILL_MODE_FULL,
                                      .diag = SPARSE_DIAG_NON_UNIT};

//! @brief The count of calls a matrix is optimized for.
inline constexpr MKL_INT expected_calls{1'000'000};

//! @brief A oneMKL sparse matrix in the compressed sparse row layout, its
//! handle referring to its arrays.
struct csr_matrix {
  std::vector<MKL_INT> rows;
  std::vector<MKL_INT> columns;
  std::vector<double> values;
  sparse_matrix_t handle{nullptr};
};

//! @brief Assigns the tridiagonal operand to the given matrix, its handle
//! created.
inline void sparse(const operands &data, side operand, csr_matrix &matrix) {
  matrix.rows.assign(data.size + 1, 0);
  for (const auto &[row, column] : tridiagonal(data.size)) {
    ++matrix.rows[row + 1];
    matrix.columns.push_back(static_cast<MKL_INT>(column));
    matrix.values.push_back(operand(data, row, column));
  }
  for (std::size_t row{0}; row < data.size; ++row) {
    matrix.rows[row + 1] += matrix.rows[row];
  }
  const auto order{static_cast<MKL_INT>(data.size)};
  [[maybe_unused]] const sparse_status_t status{mkl_sparse_d_create_csr(
      &matrix.handle, SPARSE_INDEX_BASE_ZERO, order, order, matrix.rows.data(),
      matrix.rows.data() + 1, matrix.columns.data(), matrix.values.data())};
  assert(status == SPARSE_STATUS_SUCCESS);
}

//! @brief The elements of the sparse matrix, in column-major order.
inline auto elements(sparse_matrix_t matrix) -> std::vector<double> {
  sparse_index_base_t indexing{SPARSE_INDEX_BASE_ZERO};
  MKL_INT row_count{0};
  MKL_INT column_count{0};
  MKL_INT *starts{nullptr};
  MKL_INT *ends{nullptr};
  MKL_INT *column_indexes{nullptr};
  double *stored{nullptr};
  [[maybe_unused]] const sparse_status_t status{
      mkl_sparse_d_export_csr(matrix, &indexing, &row_count, &column_count,
                              &starts, &ends, &column_indexes, &stored)};
  assert(status == SPARSE_STATUS_SUCCESS);
  assert(indexing == SPARSE_INDEX_BASE_ZERO);
  const auto rows{static_cast<std::size_t>(row_count)};
  const std::span row_starts{starts, rows};
  const std::span row_ends{ends, rows};
  std::vector<double> dense(rows * static_cast<std::size_t>(column_count));
  for (std::size_t row{0}; row < rows; ++row) {
    const auto first{static_cast<std::size_t>(row_starts[row])};
    const auto last{static_cast<std::size_t>(row_ends[row])};
    const std::span columns{column_indexes + first, last - first};
    const std::span values{stored + first, last - first};
    for (std::size_t index{0}; index < columns.size(); ++index) {
      dense[(static_cast<std::size_t>(columns[index]) * rows) + row] =
          values[index];
    }
  }
  return dense;
}
} // namespace fcarouge::benchmark

#endif // FCAROUGE_BENCHMARK_MKL_HPP
