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

#include <cstddef>

namespace fcarouge::test {
namespace {
using literals::operator""_c;
using sparse::pattern;
using sparse::shape;

//! @brief The constant 2⁵², doubled the given count of times in `float`.
template <std::size_t Count>
inline constexpr auto doubled{
    sparse::pattern_sum<doubled<Count - 1>, doubled<Count - 1>, float>};

template <>
inline constexpr auto doubled<0>{
    pattern{shape<1, 1>, {{0, 0, 4'503'599'627'370'496_c}}}};

//! @test Verifies a sum of constants overflowing a floating-point element type
//! does not compile, rather than a constant infinity: 2¹²⁸ is beyond a `float`.
// Intended:
// static_assert(doubled<75>.constants == 1);
static_assert(doubled<76>.constants == 1);
} // namespace
} // namespace fcarouge::test
