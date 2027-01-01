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
//! @test Verifies the product of two matrices with constants: a position that
//! only products of constants reach is a constant, of their sum, and a position
//! that a stored element reaches is stored.
[[maybe_unused]] const auto test{[] -> int {
  // Not a constant expression: every operation below is `constexpr`, and this
  // test would otherwise be evaluated at compile time, and never at run time.
  [[maybe_unused]] const volatile int run_time{0};

  assert(run_time == 0);

  using literals::operator""_c;
  using literals::operator""_o;
  using sparse::pattern;
  using sparse::pattern_product;
  using sparse::shape;

  constexpr pattern transition{
      shape<2, 2>, {{0, 1}}, {{0, 0, 1_c}, {1, 1, 1_c}}};
  constexpr pattern lhs_pattern{
      shape<2, 3>, {{1, 2}}, {{0, 0, 2_c}, {0, 1, 3_c}, {1, 1, 4_c}}};
  constexpr pattern rhs_pattern{
      shape<3, 2>, {{0, 1}}, {{0, 0, 5_c}, {1, 0, 6_c}, {2, 0, 7_c}}};
  constexpr pattern product_pattern{
      shape<2, 2>, {{0, 1}, {1, 0}}, {{0, 0, 28_c}}};

  static_assert(pattern_product<transition, transition, double> == transition);
  static_assert(pattern_product<lhs_pattern, rhs_pattern, double> ==
                product_pattern);

  // The product of two constant velocity transitions adds their time steps.
  const sparse_matrix<double, transition> step{{1_c, 0.25}, //
                                               {0_o, 1_c}};
  const sparse_matrix<double, transition> two_steps{step * step};

  assert(two_steps.data()[0] == 0.5);

  const sparse_matrix<double, lhs_pattern> lhs{{2_c, 3_c, 0_o}, //
                                               {0_o, 4_c, 10.}};
  const sparse_matrix<double, rhs_pattern> rhs{{5_c, 20.}, //
                                               {6_c, 0_o}, //
                                               {7_c, 0_o}};

  // The constants are those of the type.
  const sparse_matrix<double, product_pattern> expected{{28_c, 40.}, //
                                                        {94., 0_o}};
  const sparse_matrix<double, product_pattern> result{lhs * rhs};

  assert(std::ranges::equal(result.data(), expected.data()));

  // Constants of one factor only.
  const sparse_matrix<double, sparse::dense<2, 1>> state{3., 8.};
  const sparse_matrix<double, sparse::dense<2, 1>> next{5., 8.};

  assert(step * state == next);

  const sparse_matrix<double, sparse::dense<1, 2>> weights{4., 8.};
  const sparse_matrix<double, sparse::dense<1, 2>> combined{4., 9.};

  assert(weights * step == combined);

  // The products cancelling each other out leave a constant zero, not a
  // structural zero.
  constexpr pattern row{shape<1, 2>, {{0, 0, 1_c}, {0, 1, 1_c}}};
  constexpr pattern column{shape<2, 1>, {{0, 0, 1_c}, {1, 0, -1_c}}};

  static_assert(pattern_product<row, column, double> ==
                pattern{shape<1, 1>, {{0, 0, 0_c}}});

  const sparse_matrix<double, row> ones;
  const sparse_matrix<double, column> opposites;

  assert((ones * opposites)[] == 0.);

  // No product reaches a position without a pair of elements.
  static_assert(pattern_product<pattern{shape<1, 2>, {{0, 0, 1_c}}},
                                pattern{shape<2, 1>, {{1, 0, 1_c}}}, double> ==
                sparse::zero<1, 1>);

  return 0;
}()};
} // namespace
} // namespace fcarouge::test
