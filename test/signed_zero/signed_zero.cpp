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
#include <cstddef>

namespace fcarouge::test {
namespace {
//! @test Verifies the sign of a zero result. A sum of elementary products
//! starts at its first product rather than adding it to a zero: a sum of
//! negative zero products stays a negative zero, as an IEEE 754 addition of
//! its terms only, in the expanded products and in the products accumulated by
//! rows alike. A sum of no product is a positive zero, as the IEEE 754
//! reduction operations of no term (§9.4). A structural zero has no term: it
//! is a positive zero, an element stored by one term of a sum is copied, and
//! one stored by the right term of a difference only is negated, where a dense
//! computation adds or subtracts a positive zero.
[[maybe_unused]] const auto test{
    [] -> int {
      // Not a constant expression: every operation below is `constexpr`, and
      // this test would otherwise be evaluated at compile time, and never at
      // run time.
      [[maybe_unused]] const volatile int run_time{0};

      assert(run_time == 0);

      using literals::operator""_o;

      // Products and dot products of negative zero products.
      const sparse_matrix<double, sparse::dense<1, 2>> negative_zeros{-0., -0.};
      const sparse_matrix<double, sparse::dense<2, 1>> ones{1., 1.};

      assert(std::signbit((negative_zeros * ones).at<0, 0>()));
      assert(std::signbit(dot(negative_zeros, ones)));

      // Beyond the expanded products: 17 x 17 x 17 elementary products.
      sparse_matrix<double, sparse::dense<17, 17>> lhs;
      sparse_matrix<double, sparse::dense<17, 17>> rhs;

      for (std::size_t column{0}; column < 17; ++column) {
        lhs[0, column] = -0.;
      }

      for (double &element : rhs.data()) {
        element = 1.;
      }

      const auto product{lhs * rhs};

      assert(std::signbit(product.at<0, 0>()));
      assert((product.at<0, 0>() == 0.));
      assert(not std::signbit(product.at<1, 0>()));

      // Sums of no product: positive zeros.
      constexpr sparse::pattern first_last{sparse::shape<4, 1>,
                                           {{0, 0}, {3, 0}}};
      constexpr sparse::pattern middle{sparse::shape<4, 1>, {{1, 0}, {2, 0}}};
      const sparse_matrix<double, first_last> outer{{-0.}, {0_o}, {0_o}, {-0.}};
      const sparse_matrix<double, middle> inner{{0_o}, {-0.}, {-0.}, {0_o}};
      const sparse_matrix<double, sparse::zero<4, 1>> none;
      const sparse_matrix<double, sparse::diagonal<2>> negative_diagonal{-0.,
                                                                         -0.};

      assert(not std::signbit(dot(outer, inner)));
      assert(not std::signbit(dot(outer, none)));
      assert(
          not std::signbit((negative_diagonal * negative_diagonal).at<0, 1>()));

      // Sums and differences of a structural zero.
      const sparse_matrix<double, sparse::tridiagonal<2>> band{-0., -0., 0.,
                                                               -0.};
      const sparse_matrix<double, sparse::diagonal<2>> zeros{0., 0.};
      const auto sum{zeros + band};
      const auto difference{zeros - band};

      assert(std::signbit(sum.at<0, 1>()));
      assert(not std::signbit(sum.at<0, 0>()));
      assert(std::signbit(difference.at<1, 0>()));
      assert(not std::signbit(difference.at<0, 1>()));
      assert(not std::signbit((none + none).at<0, 0>()));

      return 0;
    }(),
};
} // namespace
} // namespace fcarouge::test
