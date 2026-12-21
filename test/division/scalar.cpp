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
#include <concepts>
#include <cstdint>
#include <type_traits>

namespace fcarouge::test {
namespace {
template <typename Matrix, typename Scalar>
concept divides_by =
    requires(Matrix matrix, Scalar divisor) { matrix / divisor; };

//! @test Verifies a divisor converts to the element type only without a loss.
static_assert(divides_by<sparse_matrix<double, sparse::diagonal<2>>, float>);
static_assert(
    not divides_by<sparse_matrix<float, sparse::diagonal<2>>, double>);
static_assert(
    not divides_by<sparse_matrix<std::int32_t, sparse::diagonal<2>>, double>);

//! @test Verifies the division of a matrix by a scalar, of the same pattern.
[[maybe_unused]] const auto test{
    [] -> int {
      // Not a constant expression: every operation below is `constexpr`, and
      // this test would otherwise be evaluated at compile time, and never at
      // run time.
      [[maybe_unused]] const volatile int run_time{0};

      assert(run_time == 0);

      using tridiagonal_matrix = sparse_matrix<double, sparse::tridiagonal<3>>;

      const tridiagonal_matrix value{1., 2., 3., 4., 5., 6., 7.};

      const auto divided{value / 2.};

      static_assert(std::same_as<std::remove_cvref_t<decltype(divided)>,
                                 tridiagonal_matrix>);
      assert((divided.at<0, 0>() == 0.5));
      assert((divided.at<1, 2>() == 2.5));
      assert((divided.at<2, 0>() == 0.));
      assert((divided * 2. == value));

      // A divisor the element type holds exactly converts to it.
      const auto by_integer{value / 2};
      const auto by_float{value / 2.F};

      assert((by_integer == divided));
      assert((by_float == divided));

      // An integer division truncates each stored element.
      const sparse_matrix<int, sparse::diagonal<2>> integers{3, -5};
      const auto truncated{integers / 2};

      assert((truncated.at<0, 0>() == 1));
      assert((truncated.at<1, 1>() == -2));

      return 0;
    }(),
};
} // namespace
} // namespace fcarouge::test
