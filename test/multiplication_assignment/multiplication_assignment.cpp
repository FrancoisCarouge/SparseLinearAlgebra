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
#include <cstddef>

namespace fcarouge::test {
namespace {
template <typename Lhs, typename Rhs>
concept assignable_multiplication =
    requires(Lhs &lhs, const Rhs &rhs) { lhs *= rhs; };

//! @test Verifies the multiplication assignment by matrices and scalars, of
//! square and rectangular matrices and of vectors, and its availability exactly
//! where the assignment of the product is.
[[maybe_unused]] const auto test{
    [] -> int {
      // Not a constant expression: every operation below is `constexpr`, and
      // this test would otherwise be evaluated at compile time, and never at
      // run time.
      [[maybe_unused]] const volatile int run_time{0};

      assert(run_time == 0);

      using sparse::dense;
      using sparse::diagonal;
      using sparse::pattern;
      using sparse::shape;
      using literals::operator""_o;
      using sparse::tridiagonal;
      using sparse::upper_triangular;

      // The product of a row only reads that row, the assigned matrix returned.
      sparse_matrix<double, dense<2, 3>> value{1., 2., 3.,               //
                                               4., 5., 6.};              //
      const sparse_matrix<double, upper_triangular<3>> upper{1., 2., 3., //
                                                             4., 5.,     //
                                                             6.};        //

      static_assert(std::same_as<decltype(value *= upper),
                                 sparse_matrix<double, dense<2, 3>> &>);

      [[maybe_unused]] const auto &returned{value *= upper};

      assert(&returned == &value);
      assert((value.at<0, 0>() == 1.));
      assert((value.at<0, 1>() == 10.));
      assert((value.at<0, 2>() == 31.));
      assert((value.at<1, 0>() == 4.));
      assert((value.at<1, 1>() == 28.));
      assert((value.at<1, 2>() == 73.));

      // A diagonal scales the columns, of dense and of sparse matrices.
      sparse_matrix<double, dense<2, 2>> columns{1., 2., 3., 4.};
      sparse_matrix<double, tridiagonal<3>> band{1., 2., 3., 4., 5., 6., 7.};

      columns *= sparse_matrix<double, diagonal<2>>{10., 100.};
      band *= sparse_matrix<double, diagonal<3>>{2., 4., 8.};
      assert((columns.at<0, 1>() == 200.));
      assert((columns.at<1, 0>() == 30.));
      assert((band.at<0, 1>() == 8.));
      assert((band.at<1, 0>() == 6.));
      assert((band.at<2, 2>() == 56.));

      // A position the product does not store becomes a positive zero, a
      // negative zero product stays one.
      constexpr pattern first_column{shape<2, 2>, {{0, 0}}};
      sparse_matrix<double, dense<2, 2>> zeroed{-1., -2., -0., -4.};
      const sparse_matrix<double, first_column> first{{3., 0_o},   //
                                                      {0_o, 0_o}}; //

      zeroed *= first;
      assert((zeroed.at<0, 0>() == -3.));
      assert((zeroed.at<0, 1>() == 0. and not std::signbit(zeroed.at<0, 1>())));
      assert((std::signbit(zeroed.at<1, 0>())));
      assert((zeroed.at<1, 1>() == 0. and not std::signbit(zeroed.at<1, 1>())));

      // The factors are the same matrix.
      sparse_matrix<double, dense<2, 2>> squared{1., 2., 3., 4.};
      sparse_matrix<double, diagonal<2>> squared_diagonal{3., 5.};

      squared *= squared;
      squared_diagonal *= squared_diagonal;
      assert((squared.at<0, 0>() == 7.));
      assert((squared.at<0, 1>() == 10.));
      assert((squared.at<1, 0>() == 15.));
      assert((squared.at<1, 1>() == 22.));
      assert((squared_diagonal.at<0, 0>() == 9.));
      assert((squared_diagonal.at<1, 1>() == 25.));

      // A row vector by a matrix, a column vector by a singleton.
      sparse_matrix<int, dense<1, 2>> row{1, 2};
      sparse_matrix<double, dense<2, 1>> column{1., 2.};
      const sparse_matrix<int, dense<2, 2>> turn{0, 1, -1, 0};

      row *= turn;
      column *= sparse_matrix<double, dense<1, 1>>{3.};
      assert((row.at<0, 0>() == -2));
      assert((row.at<0, 1>() == 1));
      assert((column.at<1, 0>() == 6.));

      // A scalar, of a lossless conversion, or an element of the matrix itself.
      sparse_matrix<double, tridiagonal<2>> scaled{2., 3., 5., 7.};

      static_assert(std::same_as<decltype(scaled *= 2),
                                 sparse_matrix<double, tridiagonal<2>> &>);

      scaled *= 2;
      scaled *= scaled.at<0, 0>();
      assert((scaled.at<0, 0>() == 16.));
      assert((scaled.at<1, 1>() == 56.));

      // More elementary products than a product expands, the factors the same
      // matrix included.
      sparse_matrix<double, dense<17, 17>> large;

      for (double &element : large.data()) {
        element = 1.;
      }

      sparse_matrix<double, dense<17, 17>> large_squared{large};

      large *= sparse_matrix<double, dense<17, 17>>{large};
      large_squared *= large_squared;
      assert((large.at<16, 0>() == 17.));
      assert((large_squared == large));

      static_assert(
          assignable_multiplication<sparse_matrix<double, dense<2, 3>>,
                                    sparse_matrix<double, diagonal<3>>>);
      static_assert(
          not assignable_multiplication<sparse_matrix<double, tridiagonal<3>>,
                                        sparse_matrix<double, tridiagonal<3>>>);
      static_assert(
          not assignable_multiplication<sparse_matrix<double, diagonal<3>>,
                                        sparse_matrix<double, dense<3, 3>>>);
      static_assert(
          not assignable_multiplication<sparse_matrix<double, dense<2, 3>>,
                                        sparse_matrix<double, dense<3, 2>>>);
      static_assert(
          not assignable_multiplication<sparse_matrix<double, dense<2, 3>>,
                                        sparse_matrix<double, dense<2, 2>>>);
      static_assert(not assignable_multiplication<
                    const sparse_matrix<double, diagonal<2>>, double>);
      static_assert(
          not assignable_multiplication<sparse_matrix<int, diagonal<2>>,
                                        double>);

      return 0;
    }(),
};
} // namespace
} // namespace fcarouge::test
