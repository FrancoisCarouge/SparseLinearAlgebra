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
#include <cstdint>

namespace fcarouge::test {
namespace {
using literals::operator""_c;
using sparse::pattern;
using sparse::pattern_difference;
using sparse::pattern_product;
using sparse::pattern_sum;
using sparse::shape;

//! @brief A constant `1 + 2⁻¹²`, and `1 + 2⁻¹¹`, both exact in `float`. The
//! square of the first is `1 + 2⁻¹¹ + 2⁻²⁴`: exact in `double`, and rounded to
//! the second in `float`.
inline constexpr pattern base{shape<1, 1>, {{0, 0, 1.000244140625_c}}};
inline constexpr pattern square{shape<1, 1>, {{0, 0, 1.00048828125_c}}};

//! @test Verifies a product of constants is folded in the element type, and a
//! pattern folded in another type is another pattern, of a wrong value.
static_assert(pattern_product<base, base, float> == square);
static_assert(pattern_product<base, base, double> != square);

//! @test Verifies the wrong type compounds: the difference is zero in `float`,
//! and would not be from the product folded in `double`.
static_assert(
    pattern_difference<pattern_product<base, base, float>, square, float> ==
    pattern{shape<1, 1>, {{0, 0, 0_c}}});
static_assert(
    pattern_difference<pattern_product<base, base, double>, square, double> !=
    pattern{shape<1, 1>, {{0, 0, 0_c}}});

//! @test Verifies a sum of constants wraps in an unsigned element type.
inline constexpr pattern large{shape<1, 1>, {{0, 0, 200_c}}};

static_assert(pattern_sum<large, large, std::uint8_t> ==
              pattern{shape<1, 1>, {{0, 0, 144_c}}});
static_assert(pattern_sum<large, large, int> ==
              pattern{shape<1, 1>, {{0, 0, 400_c}}});

//! @brief Integer constants whose sums overflow an `int` beside a stored
//! element, which the run time does not: `x * y + 2e9 + 2e9` with `x * y` of
//! `-2e9`, and `x - -2³¹` with a negative `x`.
inline constexpr pattern billions{
    shape<1, 3>, {{0, 0}, {0, 1, 2'000'000'000_c}, {0, 2, 2'000'000'000_c}}};
inline constexpr pattern unit_column{shape<3, 1>,
                                     {{0, 0}, {1, 0, 1_c}, {2, 0, 1_c}}};
inline constexpr pattern trailing_billions{
    shape<1, 3>, {{0, 0, 2'000'000'000_c}, {0, 1, 2'000'000'000_c}, {0, 2}}};
inline constexpr pattern trailing_column{shape<3, 1>,
                                         {{0, 0, 1_c}, {1, 0, 1_c}, {2, 0}}};
inline constexpr pattern lowest{shape<1, 1>, {{0, 0, -2'147'483'648_c}}};

//! @test Verifies a position a stored element reaches is not folded: its
//! constants are computed at run time only, and their partial sums do not end
//! the compilation, whether the stored element is the first term or the last.
static_assert(pattern_product<billions, unit_column, int>.stored == 1);
static_assert(pattern_product<trailing_billions, trailing_column, int>.stored ==
              1);
static_assert(pattern_difference<sparse::dense<1, 1>, lowest, int>.stored == 1);
static_assert(pattern_sum<lowest, sparse::dense<1, 1>, int>.stored == 1);

//! @test Verifies the constants are the values of the run time, which the type
//! of another would not be.
[[maybe_unused]] const auto test{[] -> int {
  // Read at run time: the operations below are not folded by the compiler.
  // A single operation each: none contracts into a fused multiply-add.
  const volatile float run_time_base{1.000244140625F};
  const volatile float run_time_square{1.00048828125F};

  using stored_float = sparse_matrix<float, sparse::dense<1, 1>>;

  const sparse_matrix<float, base> constant;
  const stored_float stored{run_time_base};

  [[maybe_unused]] const float computed{(stored * stored).at<0, 0>()};
  const sparse_matrix<double, base> wide;

  assert(((constant * constant).at<0, 0>() == computed));
  assert(((wide * wide).at<0, 0>() != static_cast<double>(computed)));

  [[maybe_unused]] const volatile float difference{computed - run_time_square};

  assert(((constant * constant - sparse_matrix<float, square>{}).at<0, 0>() ==
          difference));
  assert(((wide * wide - sparse_matrix<double, square>{}).at<0, 0>() !=
          static_cast<double>(difference)));

  // The integer sums that would overflow at compile time.
  const volatile int run_time_factor{-2};
  const volatile int run_time_billion{1'000'000'000};
  const volatile int run_time_negative{-1};

  const sparse_matrix<int, billions> row{run_time_factor};
  const sparse_matrix<int, unit_column> column{run_time_billion};
  const sparse_matrix<int, sparse::dense<1, 1>> negative{run_time_negative};
  const sparse_matrix<int, lowest> minimum;

  assert(((row * column).at<0, 0>() == 2'000'000'000));
  assert(((negative - minimum).at<0, 0>() == 2'147'483'647));

  return 0;
}()};
} // namespace
} // namespace fcarouge::test
