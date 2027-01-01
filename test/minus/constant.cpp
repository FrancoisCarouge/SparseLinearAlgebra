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
#include <cmath>

namespace fcarouge::test {
namespace {
//! @test Verifies the negation of a matrix with constants negates each of its
//! constants, still a constant, and its stored elements.
[[maybe_unused]] const auto test{[] -> int {
  // Not a constant expression: every operation below is `constexpr`, and this
  // test would otherwise be evaluated at compile time, and never at run time.
  [[maybe_unused]] const volatile int run_time{0};

  assert(run_time == 0);

  using literals::operator""_c;
  using literals::operator""_o;
  using sparse::pattern;
  using sparse::shape;

  constexpr pattern value_pattern{
      shape<2, 2>, {{0, 1}}, {{0, 0, 1_c}, {1, 1, -2.5_c}}};
  constexpr pattern opposite_pattern{
      shape<2, 2>, {{0, 1}}, {{0, 0, -1_c}, {1, 1, 2.5_c}}};

  static_assert(sparse::pattern_negation<value_pattern, double> ==
                opposite_pattern);

  const sparse_matrix<double, value_pattern> value{{1_c, 3.}, //
                                                   {0_o, -2.5_c}};

  // The constants are those of the type.
  const sparse_matrix<double, opposite_pattern> result{-value};
  const sparse_matrix<double, value_pattern> twice{-result};

  assert(result.data()[0] == -3.);
  assert(twice.data()[0] == 3.);

  // The opposite of a zero is a negative zero, or the zero of an integer.
  constexpr pattern zero{shape<1, 1>, {{0, 0, 0_c}}};

  static_assert(sparse::pattern_negation<zero, int> == zero);

  const sparse_matrix<double, zero> positive_zero;

  assert(std::signbit((-positive_zero)[]));

  // Without a constant, the pattern is the same, and needs no element type.
  static_assert(sparse::pattern_negation<sparse::diagonal<2>> ==
                sparse::diagonal<2>);

  return 0;
}()};
} // namespace
} // namespace fcarouge::test
