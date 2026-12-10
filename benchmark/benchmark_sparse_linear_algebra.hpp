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

#ifndef FCAROUGE_BENCHMARK_SPARSE_LINEAR_ALGEBRA_HPP
#define FCAROUGE_BENCHMARK_SPARSE_LINEAR_ALGEBRA_HPP

//! @file
//!
//! @brief The operands and products of the library in the sparse library
//! comparison.

#include "benchmark.hpp"
#include "fcarouge/sparse_linear_algebra.hpp"

#include <cstddef>
#include <ranges>
#include <vector>

namespace fcarouge::benchmark {
//! @brief Assigns the stored elements of the matrix from the given operand.
template <auto Pattern>
void assign(sparse_matrix<double, Pattern> &matrix, const operands &data,
            side operand) {
  for (auto &&[value, position] :
       std::views::zip(matrix.data(), Pattern.positions)) {
    value = operand(data, position.row, position.column);
  }
}

//! @brief The elements of the matrix, in column-major order.
template <auto Pattern>
auto elements(const sparse_matrix<double, Pattern> &matrix)
    -> std::vector<double> {
  std::vector<double> dense;
  dense.reserve(Pattern.rows * Pattern.columns);
  for (std::size_t column{0}; column < Pattern.columns; ++column) {
    for (std::size_t row{0}; row < Pattern.rows; ++row) {
      dense.push_back(matrix[row, column]);
    }
  }
  return dense;
}
} // namespace fcarouge::benchmark

#endif // FCAROUGE_BENCHMARK_SPARSE_LINEAR_ALGEBRA_HPP
