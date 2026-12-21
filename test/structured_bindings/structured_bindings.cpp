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
using literals::operator""_o;

//! @test Verifies the structured bindings of the row and column vectors and of
//! the singletons: every element read, a structural zero as a zero, and a
//! stored element written through a reference binding.
[[maybe_unused]] const auto test{
    [] -> int {
      // Not a constant expression: every operation below is `constexpr`, and
      // this test would otherwise be evaluated at compile time, and never at
      // run time.
      [[maybe_unused]] const volatile int run_time{0};

      assert(run_time == 0);

      using column = sparse_column_vector<double, 3, 2, 0>;
      using row = sparse_row_vector<double, 4, 1, 2>;
      using dense_row = sparse_matrix<double, sparse::dense<1, 2>>;
      using singleton = sparse_matrix<double, sparse::dense<1, 1>>;
      using zero_singleton = sparse_matrix<double, sparse::zero<1, 1>>;

      column sparse_column{1., 0_o, 3.};
      const row sparse_row{0_o, 2., -4., 0_o};
      dense_row full_row{5., 6.};
      singleton stored{7.};
      const zero_singleton zero;

      // Every element read, structural zeros included.
      const auto &[first, second, third]{sparse_column};

      assert(first == 1.);
      assert(second == 0.);
      assert(third == 3.);

      const auto [zeroth, one, two, three]{sparse_row};

      assert(zeroth == 0.);
      assert(one == 2.);
      assert(two == -4.);
      assert(three == 0.);

      // A stored element written through a reference binding.
      auto &[top, middle, bottom]{sparse_column};

      top = 4.;
      bottom = -2.;

      assert(middle == 0.);
      assert((sparse_column == column{4., -2.}));

      auto &[left, right]{full_row};

      right = 8.;

      assert(left == 5.);
      assert((full_row == dense_row{5., 8.}));

      // A copy is independent of the vector.
      auto [copy_left, copy_right]{full_row};

      copy_left = 9.;

      assert(copy_right == 8.);
      assert((full_row == dense_row{5., 8.}));

      // A singleton binds its element.
      auto &[element]{stored};

      element = 3.;

      assert(static_cast<double>(stored) == 3.);

      const auto [nothing]{zero};

      assert(nothing == 0.);

      // The tuple access by index.
      get<1>(full_row) = 1.;

      assert(get<0>(sparse_row) == 0.);
      assert(get<2>(sparse_row) == -4.);
      assert(get<1>(full_row) == 1.);

      return 0;
    }(),
};
} // namespace
} // namespace fcarouge::test
