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

#include <concepts>
#include <cstddef>
#include <utility>

namespace fcarouge::test {
namespace {
using literals::operator""_c;
using sparse::entry;
using sparse::pattern;
using sparse::shape;

inline constexpr std::size_t size{40};
inline constexpr auto full{sparse::dense<size, size>};
inline constexpr auto unit{sparse::identity<size>};

//! @brief A pattern of every position, the first one a constant.
inline constexpr auto cornered{
    []<std::size_t... Index>(
        [[maybe_unused]] std::index_sequence<Index...> indexes)
        -> pattern<size, size, size * size, true> {
      return pattern<size, size, size * size, true>{
          shape<size, size>,
          {entry{0, 0, 1_c}, entry{(Index + 1) / size, (Index + 1) % size}...}};
    }(std::make_index_sequence<(size * size) - 1>{})};

//! @test Verifies the product of a dense matrix and constants compiles within
//! the compilers' default constant evaluation limits, at an order the same
//! product of stored elements does: linear in its elementary products, not in
//! the positions of the result times those of a row.
static_assert(sparse::pattern_product<full, unit, double> == full);
static_assert(sparse::pattern_product<unit, full, double> == full);
static_assert(sparse::pattern_product<unit, unit, double> == unit);

//! @test Verifies the sum and the difference of patterns with constants are
//! linear in their listed positions, not quadratic.
static_assert(sparse::pattern_sum<cornered, cornered, double>.stored ==
              (size * size) - 1);
static_assert(sparse::pattern_difference<cornered, cornered, double>.stored ==
              (size * size) - 1);

//! @test Verifies the matrices of these patterns multiply and add.
static_assert(std::same_as<decltype(sparse_matrix<double, full>{} *
                                    sparse_matrix<double, unit>{}),
                           sparse_matrix<double, full>>);
static_assert(decltype(sparse_matrix<double, cornered>{} +
                       sparse_matrix<double, cornered>{})::structure.stored ==
              (size * size) - 1);
} // namespace
} // namespace fcarouge::test
