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
#include <cstdint>

namespace fcarouge::test {
namespace {
using literals::operator""_c;

//! @brief The value of a constant literal, the argument of its type.
inline constexpr auto value_of{
    []<double Value>([[maybe_unused]] sla::constant_value<Value> constant)
        -> double { return Value; }};

//! @test Verifies the integers, the decimals, the separators, and the signs.
static_assert(value_of(0_c) == 0.);
static_assert(value_of(1_c) == 1.);
static_assert(value_of(-1_c) == -1.);
static_assert(value_of(42_c) == 42.);
static_assert(value_of(1'000'000_c) == 1e6);
static_assert(value_of(0.5_c) == 0.5);
static_assert(value_of(.25_c) == 0.25);
static_assert(value_of(3._c) == 3.);
static_assert(value_of(-2.75_c) == -2.75);
static_assert(std::bit_cast<std::uint64_t>(value_of(-0_c)) ==
              std::bit_cast<std::uint64_t>(-0.));

//! @test Verifies a decimal a `double` rounds is the `double` of the compiler.
static_assert(value_of(0.1_c) == 0.1);
static_assert(value_of(0.3_c) == 0.3);
static_assert(value_of(6.674301515151515_c) == 6.674301515151515);
static_assert(value_of(9.80665_c) == 9.80665);
static_assert(value_of(0.0000000000000000000001_c) == 1e-22);
static_assert(value_of(9007199254740992_c) == 9007199254740992.);

//! @brief Whether a literal of the characters is a constant.
template <char... Characters>
concept is_constant =
    requires { typename sla::constant_value<sla::parse({Characters...})>; };

//! @test Verifies a literal a `double` would round twice, an octal, hexadecimal
//! or exponent literal is not a constant.
static_assert(is_constant<'1', '0'>);
static_assert(not is_constant<'0', '7'>);
static_assert(not is_constant<'0', 'x', '1'>);
static_assert(not is_constant<'1', 'e', '3'>);
static_assert(not is_constant<'9', '0', '0', '7', '1', '9', '9', '2', '5', '4',
                              '7', '4', '0', '9', '9', '3'>);
static_assert(not is_constant<'.', '0', '0', '0', '0', '0', '0', '0', '0', '0',
                              '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
                              '0', '0', '0', '1'>);
} // namespace
} // namespace fcarouge::test
