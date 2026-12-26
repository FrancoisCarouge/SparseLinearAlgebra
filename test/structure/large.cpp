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

#include "fcarouge/sparse_linear_algebra.hpp"

#include <cassert>
#include <cstddef>

namespace fcarouge::test {
namespace {
//! @test Verifies the operations of two structured matrices beyond the sizes
//! the evaluation expands at compile time, an element-wise result of more than
//! 1024 stored elements, a product of more than 4096 elementary products,
//! against the same operations of the elements.
[[maybe_unused]] const auto test{[] -> int {
  // Not a constant expression: every operation below is `constexpr`, and this
  // test would otherwise be evaluated at compile time, and never at run time.
  [[maybe_unused]] const volatile int run_time{0};

  assert(run_time == 0);

  // Whether each element of a matrix, or of an expression, evaluated once, is
  // the expected value of its row and column.
  const auto reads{[](const auto &value, const auto &expected) -> bool {
    const auto evaluated{[&value] -> auto {
      if constexpr (requires { value.eval(); }) {
        return value.eval();
      } else {
        return value;
      }
    }()};
    constexpr std::size_t rows{decltype(evaluated)::structure.rows};
    constexpr std::size_t columns{decltype(evaluated)::structure.columns};

    for (std::size_t row{0}; row < rows; ++row) {
      for (std::size_t column{0}; column < columns; ++column) {
        if (not(evaluated[row, column] == expected(row, column))) {
          return false;
        }
      }
    }

    return true;
  }};

  // A symmetric band in a dense matrix: more than 1024 stored elements, few of
  // them mirrored, since the memory of a compiler follows the listed positions.
  constexpr sparse::pattern apart{
      sparse::shape<33, 33>, [](std::size_t row, std::size_t column) -> bool {
        return row > column + 1 or column > row + 1;
      }};
  using wide = sparse_matrix<
      double,
      sparse::pattern_sum<sparse::symmetric<sparse::tridiagonal<33>>, apart>>;

  wide a;
  wide b;
  double value{0.25};

  std::size_t index{0};

  const auto b_elements{b.data()};

  for (auto &element : a.data()) {
    element = value;
    b_elements[index] = 2. - value;
    value = value < 4. ? value + 0.25 : 0.25;
    ++index;
  }

  using at = std::size_t;

  static_assert(decltype(a + b)::structure.stored == 1057);
  assert(reads(a + b, [&](at i, at j) -> double { return a[i, j] + b[i, j]; }));
  assert(reads(a - b, [&](at i, at j) -> double { return a[i, j] - b[i, j]; }));

  // Positions of one operand only, on either side.
  sparse_matrix<double, sparse::symmetric<sparse::tridiagonal<33>>> band;

  index = 0;

  for (auto &element : band.data()) {
    element = (index % 3 == 0) ? 1.5 : -0.5;
    ++index;
  }

  assert(reads(a - band,
               [&](at i, at j) -> double { return a[i, j] - band[i, j]; }));
  assert(reads(band - a,
               [&](at i, at j) -> double { return band[i, j] - a[i, j]; }));

  sparse_matrix<double, sparse::symmetric<sparse::dense<17, 17>>> c;

  index = 0;

  for (auto &element : c.data()) {
    element = (index % 2 == 0) ? 0.5 : -0.25;
    ++index;
  }

  // Exact: the elements are multiples of a quarter.
  const auto product{[&c](at i, at j) -> double {
    double sum{0.};

    for (std::size_t k{0}; k < 17; ++k) {
      sum += c[i, k] * c[k, j];
    }

    return sum;
  }};

  assert(reads(c * c, product));

  return 0;
}()};
} // namespace
} // namespace fcarouge::test
