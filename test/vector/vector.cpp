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
#include <type_traits>

namespace fcarouge::test {
namespace {
using literals::operator""_o;

//! @test Verifies the row and column vectors: their construction from every
//! element, and their accesses by a single index, at compile time and at run
//! time.
[[maybe_unused]] const auto test{
    [] -> int {
      // Not a constant expression: every operation below is `constexpr`, and
      // this test would otherwise be evaluated at compile time, and never at
      // run time.
      [[maybe_unused]] const volatile int run_time{0};

      assert(run_time == 0);

      using column = sparse_column_vector<double, 3, 2, 0>;
      using row = sparse_row_vector<double, 4, 1, 2>;
      using dense_column = sparse_matrix<double, sparse::dense<3, 1>>;
      using dense_row = sparse_matrix<double, sparse::dense<1, 2>>;

      column sparse_column{1., 0_o, 3.};
      const row sparse_row{0_o, 2., -4., 0_o};
      dense_column full_column{1., 2., 3.};
      dense_row full_row{5., 6.};
      const dense_row constant_row{7., 8.};

      // The elements as given, stored in order.
      assert((sparse_column == column{1., 3.}));
      assert((sparse_row == row{2., -4.}));
      assert((sparse_column.at<0, 0>() == 1.));
      assert((sparse_column.at<2, 0>() == 3.));
      assert((sparse_row.at<0, 2>() == -4.));

      // A compile-time index, stored or a structural zero.
      assert(sparse_column.at<0>() == 1.);
      assert(sparse_column.at<1>() == 0.);
      assert(sparse_column.at<2>() == 3.);
      assert(sparse_row.at<0>() == 0.);
      assert(sparse_row.at<1>() == 2.);
      assert(sparse_row.at<2>() == -4.);
      assert(sparse_row.at<3>() == 0.);
      assert((sparse_column[std::integral_constant<std::size_t, 1>{}] == 0.));
      assert((sparse_row[std::integral_constant<std::size_t, 2>{}] == -4.));
      assert((constant_row[std::integral_constant<std::size_t, 1>{}] == 8.));

      // A run-time index, stored or a structural zero.
      assert(sparse_column[0] == 1.);
      assert(sparse_column[1] == 0.);
      assert(sparse_column[2] == 3.);
      assert(sparse_row[0] == 0.);
      assert(sparse_row[1] == 2.);
      assert(sparse_row[2] == -4.);
      assert(sparse_row[3] == 0.);
      assert(full_column[2] == 3.);
      assert(constant_row[1] == 8.);

      // A write to a stored element, by each access.
      sparse_column.at<2>() = 5.;
      sparse_column[std::integral_constant<std::size_t, 0>{}] = 6.;
      full_column[1] = 7.;
      full_row[std::integral_constant<std::size_t, 1>{}] = 9.;

      assert((sparse_column == column{6., 5.}));
      assert((full_column == dense_column{1., 7., 3.}));
      assert((full_row == dense_row{5., 9.}));

      // A vector operates as a matrix of one row or one column.
      assert(dot(sparse_column, full_column) == 21.);
      assert((transposed(full_row)[1] == 9.));

      return 0;
    }(),
};
} // namespace
} // namespace fcarouge::test
