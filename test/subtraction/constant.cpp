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

#include <algorithm>
#include <cassert>

namespace fcarouge::test {
namespace {
//! @test Verifies the difference of two matrices with constants: a position of
//! constants only is a constant, of their difference, and every other is
//! stored. Every pair of a constant, a stored element, and a structural zero is
//! subtracted, in either order.
[[maybe_unused]] const auto test{[] -> int {
  // Not a constant expression: every operation below is `constexpr`, and this
  // test would otherwise be evaluated at compile time, and never at run time.
  [[maybe_unused]] const volatile int run_time{0};

  assert(run_time == 0);

  using literals::operator""_c;
  using literals::operator""_o;
  using sparse::pattern;
  using sparse::shape;

  constexpr pattern lhs_pattern{shape<3, 3>,
                                {{0, 1}, {1, 1}, {2, 1}},
                                {{0, 0, 1_c}, {1, 0, 2_c}, {2, 0, 3_c}}};
  constexpr pattern rhs_pattern{shape<3, 3>,
                                {{1, 0}, {1, 1}, {1, 2}},
                                {{0, 0, 4_c}, {0, 1, 5_c}, {0, 2, 6_c}}};
  constexpr pattern difference_pattern{
      shape<3, 3>,
      {{0, 1}, {1, 0}, {1, 1}, {1, 2}, {2, 1}},
      {{0, 0, -3_c}, {0, 2, -6_c}, {2, 0, 3_c}}};

  static_assert(sparse::pattern_difference<lhs_pattern, rhs_pattern, double> ==
                difference_pattern);

  const sparse_matrix<double, lhs_pattern> lhs{{1_c, 10., 0_o}, //
                                               {2_c, 20., 0_o}, //
                                               {3_c, 30., 0_o}};
  const sparse_matrix<double, rhs_pattern> rhs{{4_c, 5_c, 6_c}, //
                                               {40., 50., 60.}, //
                                               {0_o, 0_o, 0_o}};

  // The constants are those of the type.
  const sparse_matrix<double, difference_pattern> expected{
      {-3_c, 5., -6_c},   //
      {-38., -30., -60.}, //
      {3_c, 30., 0_o}};
  const sparse_matrix<double, difference_pattern> result{lhs - rhs};

  assert(std::ranges::equal(result.data(), expected.data()));

  constexpr pattern opposite_pattern{
      sparse::pattern_negation<difference_pattern, double>};
  const sparse_matrix<double, opposite_pattern> opposite{-expected};
  const sparse_matrix<double, opposite_pattern> reversed{rhs - lhs};

  assert(std::ranges::equal(reversed.data(), opposite.data()));

  // The equal constants leave a constant zero, not a structural zero.
  constexpr pattern one{shape<1, 1>, {{0, 0, 1_c}}};

  static_assert(sparse::pattern_difference<one, one, double> ==
                pattern{shape<1, 1>, {{0, 0, 0_c}}});

  // A constant beside a stored element is not computed at compile time: its
  // opposite, which overflows, does not end the compilation.
  constexpr pattern lowest{shape<1, 1>, {{0, 0, -2'147'483'648_c}}};
  const sparse_matrix<int, sparse::dense<1, 1>> negative{-1};

  static_assert(sparse::pattern_difference<sparse::dense<1, 1>, lowest, int> ==
                sparse::dense<1, 1>);
  assert((negative - sparse_matrix<int, lowest>{})[] == 2'147'483'647);

  // Without a constant, the difference is of the union, and needs no element
  // type.
  static_assert(sparse::pattern_difference<sparse::diagonal<2>,
                                           sparse::upper_triangular<2>> ==
                sparse::upper_triangular<2>);

  return 0;
}()};
} // namespace
} // namespace fcarouge::test
