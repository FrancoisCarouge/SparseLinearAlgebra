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

#include <array>
#include <cstddef>
#include <type_traits>

namespace fcarouge::test {
namespace {
using literals::operator""_c;
using sparse::constant;
using sparse::pattern;
using sparse::position;
using sparse::shape;

using square = decltype(shape<2, 2>);
using vector = decltype(shape<1, 4>);
template <std::size_t Size> using positions = const position (&)[Size];
template <std::size_t Size> using constants = const constant (&)[Size];
template <std::size_t Size> using indexes = const sla::listed_index (&)[Size];
template <std::size_t Size> using sorted = const std::array<position, Size> &;

inline constexpr pattern empty{shape<2, 2>};
inline constexpr pattern single_constant{shape<2, 2>, {{0, 0, 1_c}}};
inline constexpr pattern constants_only{shape<2, 2>,
                                        {{0, 0, 1_c}, {1, 1, 1_c}}};

template <typename Pattern, typename... Arguments>
inline constexpr bool takes{std::is_constructible_v<Pattern, Arguments...>};

//! @test Verifies a pattern of explicit counts is constructed from as many
//! positions and constants, and from neither fewer nor more of either.
static_assert(takes<decltype(empty), square>);
static_assert(not takes<pattern<2, 2, 1>, square>);
static_assert(not takes<decltype(single_constant), square>);

static_assert(takes<pattern<2, 2, 2>, square, positions<2>>);
static_assert(not takes<pattern<2, 2, 2>, square, positions<1>>);
static_assert(not takes<pattern<2, 2, 2>, square, positions<3>>);
static_assert(not takes<pattern<2, 2, 2, 1>, square, positions<2>>);

static_assert(takes<decltype(constants_only), square, constants<2>>);
static_assert(not takes<decltype(constants_only), square, constants<1>>);
static_assert(not takes<decltype(constants_only), square, constants<3>>);
static_assert(not takes<pattern<2, 2, 1, 2>, square, constants<2>>);

static_assert(takes<pattern<2, 2, 1, 2>, square, positions<1>, constants<2>>);
static_assert(
    not takes<pattern<2, 2, 1, 2>, square, positions<2>, constants<2>>);
static_assert(
    not takes<pattern<2, 2, 1, 2>, square, positions<1>, constants<1>>);

static_assert(takes<pattern<1, 4, 2>, vector, indexes<2>>);
static_assert(not takes<pattern<1, 4, 2>, vector, indexes<1>>);
static_assert(not takes<pattern<1, 4, 2, 1>, vector, indexes<2>>);

static_assert(takes<pattern<2, 2, 4>, square, decltype(sla::every)>);
static_assert(not takes<pattern<2, 2, 4, 1>, square, decltype(sla::every)>);

static_assert(
    takes<pattern<2, 2, 2>, square, sla::sorted_positions_tag, sorted<2>>);
static_assert(not takes<pattern<2, 2, 2, 1>, square, sla::sorted_positions_tag,
                        sorted<2>>);
static_assert(
    not takes<decltype(empty), square, sla::sorted_positions_tag, sorted<0>>);
} // namespace
} // namespace fcarouge::test
