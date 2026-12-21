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
#include <concepts>

namespace fcarouge::test {
namespace {
template <typename Lhs, typename Rhs>
concept assignable_subtraction =
    requires(Lhs &lhs, const Rhs &rhs) { lhs -= rhs; };

//! @test Verifies the subtraction assignment of matrices of the same, a
//! narrower, and a disjoint pattern, and of vectors, and its availability
//! exactly where the assignment of the subtraction is.
[[maybe_unused]] const auto test{
    [] -> int {
      // Not a constant expression: every operation below is `constexpr`, and
      // this test would otherwise be evaluated at compile time, and never at
      // run time.
      [[maybe_unused]] const volatile int run_time{0};

      assert(run_time == 0);

      using sparse::pattern;
      using sparse::shape;
      using literals::operator""_o;

      constexpr pattern wide{shape<2, 3>, {{0, 0}, {0, 2}, {1, 1}}};
      constexpr pattern corner{shape<2, 3>, {{0, 2}}};
      constexpr pattern other{shape<2, 3>, {{1, 0}}};

      using wide_matrix = sparse_matrix<double, wide>;
      using corner_matrix = sparse_matrix<double, corner>;
      using other_matrix = sparse_matrix<double, other>;

      // The same pattern, the assigned matrix returned.
      wide_matrix value{{1., 0_o, 2.},         //
                        {0_o, 3., 0_o}};       //
      const wide_matrix same{{8., 0_o, 16.},   //
                             {0_o, 32., 0_o}}; //

      static_assert(std::same_as<decltype(value -= same), wide_matrix &>);

      [[maybe_unused]] const auto &returned{value -= same};

      assert(&returned == &value);
      assert((value.at<0, 0>() == -7.));
      assert((value.at<0, 2>() == -14.));
      assert((value.at<1, 1>() == -29.));

      // A narrower pattern: the other elements are untouched.
      wide_matrix narrowed{{-0., 0_o, 2.},         //
                           {0_o, 3., 0_o}};        //
      const corner_matrix narrow{{0_o, 0_o, 4.},   //
                                 {0_o, 0_o, 0_o}}; //

      narrowed -= narrow;
      assert((std::signbit(narrowed.at<0, 0>())));
      assert((narrowed.at<0, 2>() == -2.));
      assert((narrowed.at<1, 1>() == 3.));

      // Nothing stored.
      narrowed -= sparse_matrix<double, sparse::zero<2, 3>>{};
      assert((std::signbit(narrowed.at<0, 0>())));
      assert((narrowed.at<0, 2>() == -2.));

      // The terms are the same matrix.
      wide_matrix itself{{1., 0_o, 2.},   //
                         {0_o, 3., 0_o}}; //

      itself -= itself;
      assert((itself.at<0, 0>() == 0.));
      assert((itself.at<0, 2>() == 0.));
      assert((itself.at<1, 1>() == 0.));

      // A column vector of integers, and a row vector.
      constexpr pattern sparse_column{shape<3, 1>, {{2, 0}}};
      sparse_matrix<int, sparse::dense<3, 1>> column{1, 2, 3};
      const sparse_matrix<int, sparse_column> last{{0_o}, //
                                                   {0_o}, //
                                                   {10}}; //
      sparse_matrix<double, sparse::dense<1, 2>> row{1., 2.};
      const sparse_matrix<double, sparse::dense<1, 2>> row_term{8., 16.};

      column -= last;
      row -= row_term;
      assert((column.at<1, 0>() == 2));
      assert((column.at<2, 0>() == -7));
      assert((row.at<0, 1>() == -14.));

      static_assert(assignable_subtraction<wide_matrix, corner_matrix>);
      static_assert(not assignable_subtraction<corner_matrix, wide_matrix>);
      static_assert(not assignable_subtraction<wide_matrix, other_matrix>);
      static_assert(not assignable_subtraction<const wide_matrix, wide_matrix>);
      static_assert(not assignable_subtraction<
                    wide_matrix, sparse_matrix<double, sparse::zero<3, 2>>>);

      return 0;
    }(),
};
} // namespace
} // namespace fcarouge::test
