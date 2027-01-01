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
//! @test Verifies a matrix with constants converts to a matrix storing them,
//! at compile time and at run time, of zeros at the other positions.
[[maybe_unused]] const auto test{[] -> int {
  // Not a constant expression: see the static assertion.
  [[maybe_unused]] const volatile int run_time{0};

  assert(run_time == 0);

  using literals::operator""_c;
  using sparse::pattern;
  using sparse::shape;

  constexpr pattern transition{
      shape<2, 3>, {{0, 1}}, {{0, 0, 1_c}, {1, 1, 2.5_c}}};
  using widened = sparse_matrix<double, sparse::dense<2, 3>>;

  static_assert(widened{sparse_matrix<float, transition>{0.5F}} ==
                widened{1., 0.5, 0., 0., 2.5, 0.});

  sparse_matrix<float, transition> value;

  value.at<0, 1>() = 0.25F;

  // The implicit conversion of an assignment.
  widened result{9., 9., 9., 9., 9., 9.};

  result = value;
  assert((result == widened{1., 0.25, 0., 0., 2.5, 0.}));

  // Of constants only, to their positions only.
  constexpr pattern constants_pattern{shape<2, 2>, {{0, 1, 3_c}, {1, 0, 4_c}}};
  constexpr pattern stored_pattern{shape<2, 2>, {{0, 1}, {1, 0}}};
  const sparse_matrix<int, constants_pattern> constants;
  const sparse_matrix<int, stored_pattern> stored{constants};

  assert((stored == sparse_matrix<int, stored_pattern>{3, 4}));

  return 0;
}()};
} // namespace
} // namespace fcarouge::test
