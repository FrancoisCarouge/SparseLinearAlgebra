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
using sparse::pattern_sum;
using sparse::shape;

//! @brief A pattern of a single constant.
template <auto Value>
inline constexpr pattern single{shape<1, 1>, {{0, 0, Value}}};

//! @brief Whether two constants are added in an element type.
template <auto Lhs, auto Rhs, typename Type>
concept is_added = requires { pattern_sum<single<Lhs>, single<Rhs>, Type>; };

//! @test Verifies the constants are added in the element type: the sum of 2²⁴
//! and one rounds in `float`, and not in `double`, and an unsigned sum wraps.
static_assert(pattern_sum<single<16'777'216_c>, single<1_c>, float> ==
              single<16'777'216_c>);
static_assert(pattern_sum<single<16'777'216_c>, single<1_c>, double> ==
              single<16'777'217_c>);
static_assert(pattern_sum<single<200_c>, single<200_c>, std::uint8_t> ==
              single<144_c>);

//! @test Verifies the constants are not added without the element type, nor in
//! one not holding them.
static_assert(is_added<0.5_c, 1_c, float>);
static_assert(not is_added<0.5_c, 1_c, void>);
static_assert(not is_added<0.5_c, 1_c, int>);
static_assert(not is_added<0.1_c, 1_c, float>);

//! @test Verifies a sum a `double` may not hold is stored: the sum of integers
//! from 2⁵³.
static_assert(pattern_sum<single<4'503'599'627'370'496_c>,
                          single<4'503'599'627'370'495_c>, std::int64_t> ==
              single<9'007'199'254'740'991_c>);
static_assert(pattern_sum<single<4'503'599'627'370'496_c>,
                          single<4'503'599'627'370'496_c>, std::int64_t> ==
              sparse::dense<1, 1>);

//! @test Verifies a constant beside a stored element is not computed at compile
//! time: the sum of these integers does not end the compilation.
inline constexpr pattern lowest{
    shape<1, 2>, {{0, 1}}, {{0, 0, -2'147'483'648_c}}};
inline constexpr pattern beside{
    shape<1, 2>, {{0, 0}}, {{0, 1, -2'147'483'648_c}}};

static_assert(pattern_sum<lowest, beside, int> == sparse::dense<1, 2>);

//! @test Verifies each sum is the one of the same values stored, but the sum
//! that wraps, which the integer sanitizer reports at run time.
[[maybe_unused]] const auto test{[] -> int {
  // Read at run time: the operations are not computed by the compiler.
  const volatile float large{16'777'216.F};
  const volatile std::int64_t integer{4'503'599'627'370'496};
  const volatile int one{1};

  using stored_float = sparse_matrix<float, sparse::dense<1, 1>>;

  assert(((sparse_matrix<float, single<16'777'216_c>>{} +
           sparse_matrix<float, single<1_c>>{})[] ==
          (stored_float{large} + stored_float{1.F})[]));

  const sparse_matrix<std::int64_t, single<4'503'599'627'370'496_c>> constant;

  assert((constant + constant)[] == 2 * integer);

  const sparse_matrix<int, lowest> lhs{one};
  const sparse_matrix<int, beside> rhs{one};
  const sparse_matrix<int, sparse::dense<1, 2>> sum{lhs + rhs};

  assert(sum[0] == -2'147'483'647);
  assert(sum[1] == -2'147'483'647);

  return 0;
}()};
} // namespace
} // namespace fcarouge::test
