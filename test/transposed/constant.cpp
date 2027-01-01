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

namespace fcarouge::test {
namespace {
//! @test Verifies the transposition moves each constant to its mirrored
//! position, still a constant, beside the stored elements. The orders of the
//! stored elements and of the constants both change.
[[maybe_unused]] const auto test{[] -> int {
  // Not a constant expression: every operation below is `constexpr`, and this
  // test would otherwise be evaluated at compile time, and never at run time.
  [[maybe_unused]] const volatile int run_time{0};

  assert(run_time == 0);

  using literals::operator""_c;
  using literals::operator""_o;
  using sparse::pattern;
  using sparse::pattern_transpose;
  using sparse::shape;

  constexpr pattern value_pattern{
      shape<2, 3>, {{0, 2}, {1, 0}}, {{0, 1, 2_c}, {0, 0, 3_c}, {1, 1, -4_c}}};
  constexpr pattern mirrored_pattern{
      shape<3, 2>, {{0, 1}, {2, 0}}, {{0, 0, 3_c}, {1, 0, 2_c}, {1, 1, -4_c}}};

  static_assert(pattern_transpose<value_pattern> == mirrored_pattern);

  const sparse_matrix<double, value_pattern> value{{3_c, 2_c, 5.}, //
                                                   {6., -4_c, 0_o}};

  // The constants are those of the type.
  const sparse_matrix<double, mirrored_pattern> result{transposed(value)};

  assert(result.data()[0] == 6.);
  assert(result.data()[1] == 5.);

  const sparse_matrix<double, value_pattern> twice{transposed(result)};

  assert(twice.data()[0] == 5.);
  assert(twice.data()[1] == 6.);

  // Of constants only.
  constexpr pattern row_pattern{shape<1, 2>, {{0, 0, 7_c}, {0, 1, 8_c}}};
  constexpr pattern column_pattern{shape<2, 1>, {{0, 0, 7_c}, {1, 0, 8_c}}};

  static_assert(pattern_transpose<row_pattern> == column_pattern);

  const sparse_matrix<double, row_pattern> constants;
  const sparse_matrix<double, column_pattern> column{transposed(constants)};

  assert(column[0] == 7.);
  assert(column[1] == 8.);

  return 0;
}()};
} // namespace
} // namespace fcarouge::test
