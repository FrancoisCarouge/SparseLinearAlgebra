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
using literals::operator""_c;
using sparse::pattern;
using sparse::pattern_product;
using sparse::shape;

//! @brief A constant `1 + 2⁻¹²`, and `1 + 2⁻¹¹`, both exact in `float`. The
//! square of the first is `1 + 2⁻¹¹ + 2⁻²⁴`: exact in `double`, and rounded to
//! the second in `float`.
inline constexpr pattern base{shape<1, 1>, {{0, 0, 1.000244140625_c}}};
inline constexpr pattern square{shape<1, 1>, {{0, 0, 1.00048828125_c}}};

//! @test Verifies the constants are multiplied in the element type.
static_assert(pattern_product<base, base, float> == square);
static_assert(pattern_product<base, base, double> != square);

//! @brief Whether two patterns are multiplied in an element type.
template <auto Lhs, auto Rhs, typename Type>
concept is_multiplied = requires { pattern_product<Lhs, Rhs, Type>; };

//! @test Verifies the constants are not multiplied without the element type,
//! nor in one not holding them.
static_assert(is_multiplied<base, base, float>);
static_assert(not is_multiplied<base, base, void>);
static_assert(not is_multiplied<base, base, int>);

//! @brief Integer constants whose sums overflow an `int` beside a product of a
//! stored element, the first or the last: `x * y + 2e9 + 2e9`, which does not
//! overflow at run time with `x * y` of `-2e9`.
inline constexpr pattern leading_row{
    shape<1, 3>, {{0, 0}}, {{0, 1, 2'000'000'000_c}, {0, 2, 2'000'000'000_c}}};
inline constexpr pattern leading_column{
    shape<3, 1>, {{0, 0}}, {{1, 0, 1_c}, {2, 0, 1_c}}};
inline constexpr pattern trailing_row{
    shape<1, 3>, {{0, 2}}, {{0, 0, 2'000'000'000_c}, {0, 1, 2'000'000'000_c}}};
inline constexpr pattern trailing_column{
    shape<3, 1>, {{2, 0}}, {{0, 0, 1_c}, {1, 0, 1_c}}};

//! @test Verifies a position a stored element reaches is not computed at
//! compile time: its constants do not end the compilation.
static_assert(pattern_product<leading_row, leading_column, int> ==
              sparse::dense<1, 1>);
static_assert(pattern_product<trailing_row, trailing_column, int> ==
              sparse::dense<1, 1>);

//! @test Verifies each product is the one of the same values stored.
[[maybe_unused]] const auto test{[] -> int {
  // Read at run time: the operations are not computed by the compiler. A single
  // operation each: none contracts into a fused multiply-add.
  const volatile float run_time_base{1.000244140625F};
  const volatile int factor{-2};
  const volatile int billion{1'000'000'000};

  const sparse_matrix<float, sparse::dense<1, 1>> stored{run_time_base};
  const sparse_matrix<float, base> constant;

  assert((constant * constant)[] == (stored * stored)[]);

  const sparse_matrix<int, leading_row> row{factor};
  const sparse_matrix<int, leading_column> column{billion};

  assert((row * column)[] == 2'000'000'000);

  return 0;
}()};
} // namespace
} // namespace fcarouge::test
