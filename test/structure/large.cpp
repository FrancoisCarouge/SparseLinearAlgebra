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
//! @test Verifies the operations of structured patterns beyond the sizes the
//! evaluation expands at compile time: an element-wise result of more than
//! 1024 stored elements, a product of more than 4096 elementary products,
//! against the same operations of dense matrices.
[[maybe_unused]] const auto test{[] -> int {
  // Not a constant expression: every operation below is `constexpr`, and this
  // test would otherwise be evaluated at compile time, and never at run time.
  [[maybe_unused]] const volatile int run_time{0};

  assert(run_time == 0);

  const auto same_values{
      [](const auto &lhs_value, const auto &rhs_value) -> bool {
        // An expression is evaluated once, rather than at each read.
        const auto evaluated{[](const auto &value) {
          if constexpr (requires { value.eval(); }) {
            return value.eval();
          } else {
            return value;
          }
        }};
        const auto lhs{evaluated(lhs_value)};
        const auto rhs{evaluated(rhs_value)};
        constexpr auto shape{decltype(lhs)::structure};

        for (std::size_t row{0}; row < shape.rows; ++row) {
          for (std::size_t column{0}; column < shape.columns; ++column) {
            if (not(lhs[row, column] == rhs[row, column])) {
              return false;
            }
          }
        }

        return true;
      }};

  using wide = sparse_matrix<double, sparse::symmetric<sparse::dense<46, 46>>>;
  using wide_dense = sparse_matrix<double, sparse::dense<46, 46>>;

  wide a;
  wide b;
  double value{0.25};

  std::size_t index{0};

  for (auto &element : a.values) {
    element = value;
    b.values.at(index) = 2. - value;
    value = value < 4. ? value + 0.25 : 0.25;
    ++index;
  }

  const wide_dense da{a};
  const wide_dense db{b};

  static_assert(decltype(a + b)::structure.stored == 1081);
  assert(same_values(a + b, da + db));
  assert(same_values(a - b, da - db));
  assert(same_values(-a, -da));
  assert(same_values(a * 2., da * 2.));
  assert(same_values(0.5 * a, 0.5 * da));
  assert(same_values(a / 4., da / 4.));
  assert(same_values(transposed(a), da));

  // Positions of one operand only, on either side.
  sparse_matrix<double, sparse::symmetric<sparse::tridiagonal<46>>> band;

  index = 0;

  for (auto &element : band.values) {
    element = (index % 3 == 0) ? 1.5 : -0.5;
    ++index;
  }

  const wide_dense dband{band};

  assert(same_values(a - band, da - dband));
  assert(same_values(band - a, dband - da));
  assert(same_values(band + a, dband + da));

  using narrow =
      sparse_matrix<double, sparse::symmetric<sparse::dense<17, 17>>>;
  using narrow_dense = sparse_matrix<double, sparse::dense<17, 17>>;

  narrow c;

  index = 0;

  for (auto &element : c.values) {
    element = (index % 2 == 0) ? 0.5 : -0.25;
    ++index;
  }

  const narrow_dense dc{c};

  assert(same_values(c * c, dc * dc));

  return 0;
}()};
} // namespace
} // namespace fcarouge::test
