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
//! @test Verifies the dot product of vectors with constants: of two constants,
//! of a constant and a stored element on either side, of two stored elements,
//! and none of a structural zero.
[[maybe_unused]] const auto test{[] -> int {
  // Not a constant expression: every operation below is `constexpr`, and this
  // test would otherwise be evaluated at compile time, and never at run time.
  [[maybe_unused]] const volatile int run_time{0};

  assert(run_time == 0);

  using literals::operator""_c;
  using sparse::pattern;
  using sparse::shape;

  constexpr pattern lhs_pattern{
      shape<1, 5>, {{0, 1}, {0, 3}}, {{0, 0, 2_c}, {0, 2, 3_c}, {0, 4, 5_c}}};
  constexpr pattern rhs_pattern{
      shape<5, 1>, {{2, 0}, {3, 0}}, {{0, 0, 7_c}, {1, 0, 11_c}}};
  const sparse_matrix<double, lhs_pattern> lhs{13., 17.};
  const sparse_matrix<double, rhs_pattern> rhs{19., 23.};

  assert(dot(lhs, rhs) == (2. * 7.) + (13. * 11.) + (3. * 19.) + (17. * 23.));
  assert(dot(rhs, lhs) == dot(lhs, rhs));

  // Of a vector without a constant.
  const sparse_matrix<double, sparse::dense<1, 5>> dense{1., 1., 1., 1., 1.};

  assert(dot(lhs, dense) == 2. + 13. + 3. + 17. + 5.);
  assert(dot(dense, rhs) == 7. + 11. + 19. + 23.);

  return 0;
}()};
} // namespace
} // namespace fcarouge::test
