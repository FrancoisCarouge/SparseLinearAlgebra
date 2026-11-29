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

namespace fcarouge::test {
namespace {
using symmetric_matrix =
    sparse_matrix<double, sparse::symmetric<sparse::dense<2, 2>>>;
using skew_matrix =
    sparse_matrix<double, sparse::skew_symmetric<sparse::dense<2, 2>>>;

inline constexpr symmetric_matrix symmetric{1., 2., 3.};
inline constexpr skew_matrix skew{4.};
inline constexpr sparse_matrix<double, sparse::identity<2>> identity;

//! @test Verifies the structured patterns and their operations on a
//! freestanding implementation.
static_assert((symmetric + symmetric).at<1, 0>() == 4.);
static_assert(sizeof((symmetric + symmetric).eval()) == 3 * sizeof(double));
static_assert((identity * symmetric).at<1, 0>() == 2.);
static_assert(transposed(skew).at<0, 1>() == -4.);
static_assert((symmetric * skew).at<1, 0>() == -12.);
static_assert((identity * 2.)[1, 1] == 2.);
} // namespace
} // namespace fcarouge::test
