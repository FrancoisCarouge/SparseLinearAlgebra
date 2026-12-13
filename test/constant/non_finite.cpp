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

#include <bit>
#include <cassert>
#include <cstdint>
#include <limits>

namespace fcarouge::test {
namespace {
using literals::operator""_c;
using sparse::pattern;
using sparse::shape;

//! @brief Whether a value is not a number.
inline constexpr auto is_not_a_number{
    [](double value) -> bool { return not(value < 0.) and not(value >= 0.); }};

//! @brief The representation of a value, which tells the zeros of either sign.
inline constexpr auto bits{[](double value) -> std::uint64_t {
  return std::bit_cast<std::uint64_t>(value);
}};

inline constexpr pattern positive_zero{shape<1, 1>, {{0, 0, 0_c}}};
inline constexpr pattern negative_zero{shape<1, 1>, {{0, 0, -0_c}}};
inline constexpr sparse_matrix<double, positive_zero> positive;
inline constexpr sparse_matrix<double, negative_zero> negative;

//! @test Verifies the signs of the zeros.
static_assert(bits(negative.at<0, 0>()) == bits(-0.));
static_assert(bits((-positive).at<0, 0>()) == bits(-0.));
static_assert(bits((negative + positive).at<0, 0>()) == bits(0.));

//! @test Verifies a divergence reaches the result of constants as it does that
//! of the same values stored: a constant of zero takes part in the operation.
[[maybe_unused]] const auto test{[] -> int {
  const volatile double run_time_infinity{
      std::numeric_limits<double>::infinity()};
  const volatile double run_time_not_a_number{
      std::numeric_limits<double>::quiet_NaN()};
  const double infinity{run_time_infinity};
  const double not_a_number{run_time_not_a_number};

  constexpr pattern mixed{shape<1, 2>, {{0, 0, 0_c}, {0, 1, 1_c}}};
  const sparse_matrix<double, mixed> constants;
  const sparse_matrix<double, sparse::pattern_scaled<mixed>> stored{constants};

  using column = sparse_matrix<double, sparse::dense<2, 1>>;

  // Zero times infinity is an invalid operation, of a not-a-number result.
  assert(is_not_a_number((stored * column{infinity, 1.}).at<0, 0>()));
  assert(is_not_a_number((constants * column{infinity, 1.}).at<0, 0>()));
  assert(is_not_a_number((constants * column{not_a_number, 1.}).at<0, 0>()));
  assert(is_not_a_number((constants * column{1., not_a_number}).at<0, 0>()));
  assert(((constants * column{1., infinity}).at<0, 0>() == infinity));

  // A structural zero is not an element: it is not computed.
  constexpr pattern structural{shape<1, 2>, {{0, 1, 1_c}}};

  assert((
      (sparse_matrix<double, structural>{} * column{infinity, 1.}).at<0, 0>() ==
      1.));

  // Constants cancelling each other out leave a constant of zero, which a later
  // product does not skip.
  const sparse_matrix<double, sparse::identity<2>> identity;
  const sparse_matrix<double, sparse::identity<2>> same;
  const auto cancelled{identity - same};

  static_assert(decltype(cancelled)::structure != sparse::zero<2, 2>);
  assert((cancelled.at<0, 0>() == 0.));
  assert(is_not_a_number((cancelled * column{infinity, 1.}).at<0, 0>()));

  // A scaling, and a sum.
  assert(is_not_a_number((constants * infinity).at<0, 0>()));
  assert(((constants * infinity).at<0, 1>() == infinity));
  assert(is_not_a_number((constants / 0.).at<0, 0>()));
  assert(
      ((identity + sparse_matrix<double, sparse::dense<2, 2>>{-infinity, 0., 0.,
                                                              not_a_number})
           .at<0, 0>() == -infinity));

  return 0;
}()};
} // namespace
} // namespace fcarouge::test
