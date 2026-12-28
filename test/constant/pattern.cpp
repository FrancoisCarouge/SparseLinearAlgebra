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

namespace fcarouge::test {
namespace {
using literals::operator""_c;
using sparse::constant;
using sparse::pattern;
using sparse::position;
using sparse::shape;

//! @brief A constant velocity transition: only its time step is stored.
inline constexpr pattern transition{
    shape<2, 2>, {{0, 1}}, {{0, 0, 1_c}, {1, 1, 1_c}}};

//! @test Verifies the stored elements, the constants, and the structural zeros
//! are counted apart, in the pattern and in its type.
static_assert(std::same_as<decltype(transition), const pattern<2, 2, 1, 2>>);
static_assert(transition.stored == 1);
static_assert(transition.constants == 2);
static_assert(transition.zeros == 1);

//! @test Verifies only a stored element has a position and an index.
static_assert(transition.positions.size() == 1);
static_assert(transition.positions[0] == position{0, 1});
static_assert(transition.index_of(0, 1) == 0);
static_assert(transition.index_of(0, 0) == sparse::absent);
static_assert(transition.index_of(1, 0) == sparse::absent);
static_assert(transition.stores(0, 1));
static_assert(not transition.stores(1, 1));

//! @test Verifies the positions and the constants are each sorted in row-major
//! order, whatever the order they are given in.
inline constexpr pattern unordered{
    shape<2, 3>, {{1, 2}, {0, 1}}, {{1, 0, -0.5_c}, {0, 2, 3_c}, {0, 0, 2_c}}};

static_assert(unordered.positions[0] == position{0, 1});
static_assert(unordered.positions[1] == position{1, 2});
static_assert(unordered.constant_values[0] == constant{0, 0, 2_c});
static_assert(unordered.constant_values[1] == constant{0, 2, 3_c});
static_assert(unordered.constant_values[2] == constant{1, 0, -0.5_c});
static_assert(unordered.constant_values[2].value == -0.5);
static_assert(unordered.zeros == 1);

//! @test Verifies a pattern of constants only stores nothing.
inline constexpr pattern ones{shape<2, 2>, {{0, 0, 1_c}, {1, 1, 1_c}}};

static_assert(std::same_as<decltype(ones), const pattern<2, 2, 0, 2>>);
static_assert(ones.stored == 0);
static_assert(ones.zeros == 2);
static_assert(not ones.stores(0, 0));

//! @test Verifies the constants are a part of the value of a pattern.
inline constexpr pattern other_value{
    shape<2, 2>, {{0, 1}}, {{0, 0, 1_c}, {1, 1, 2_c}}};
inline constexpr pattern other_stored{
    shape<2, 2>, {{1, 1}}, {{0, 0, 1_c}, {0, 1, 1_c}}};

static_assert(transition != other_value);
static_assert(transition != other_stored);
static_assert(transition != ones);
static_assert(transition != pattern{shape<2, 2>, {{0, 1}}});

//! @test Verifies equal patterns are one and the same template argument,
//! listed in any order or from named arrays, and others are not.
inline constexpr position positions[]{{0, 1}};
inline constexpr constant constants[]{{1, 1, 1_c}, {0, 0, 1_c}};
inline constexpr pattern named{shape<2, 2>, positions, constants};

template <auto> struct argument {};

static_assert(std::same_as<argument<transition>, argument<named>>);
static_assert(not std::same_as<argument<transition>, argument<other_value>>);
static_assert(not std::same_as<argument<transition>, argument<other_stored>>);

//! @test Verifies a constant of zero is not a structural zero, and the zeros of
//! either sign are two constants.
inline constexpr pattern zero{shape<1, 1>, {{0, 0, 0_c}}};
inline constexpr pattern negative_zero{shape<1, 1>, {{0, 0, -0_c}}};

static_assert(zero.constants == 1);
static_assert(zero.zeros == 0);
static_assert(zero != sparse::zero<1, 1>);
static_assert(zero != negative_zero);
static_assert(not std::same_as<argument<zero>, argument<negative_zero>>);

//! @brief The transition with another constant.
template <std::size_t Row, std::size_t Column> struct extended {
  [[nodiscard]] static consteval auto transition() {
    return pattern{shape<2, 2>, {{0, 1}}, {{0, 0, 1_c}, {Row, Column, 2_c}}};
  }
};

//! @brief Whether the transition takes another constant at a position.
template <std::size_t Row, std::size_t Column>
concept takes_constant =
    requires { typename argument<extended<Row, Column>::transition()>; };

//! @test Verifies a constant takes a position of the matrix of its own, neither
//! that of another constant nor that of a stored element.
static_assert(takes_constant<1, 0>);
static_assert(takes_constant<1, 1>);
static_assert(not takes_constant<0, 0>);
static_assert(not takes_constant<0, 1>);
static_assert(not takes_constant<2, 0>);
static_assert(not takes_constant<0, 2>);

//! @test Verifies a pattern with constants is not yet one of a matrix.
static_assert(sparsity_pattern<pattern<2, 2, 1, 0>>);
static_assert(not sparsity_pattern<decltype(transition)>);
} // namespace
} // namespace fcarouge::test
