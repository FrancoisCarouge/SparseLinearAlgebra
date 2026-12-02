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
using band_matrix = sparse_matrix<double, sparse::tridiagonal<3>>;

inline constexpr band_matrix band{1., 2., 3., 4., 5., 6., 7.};

//! @test Verifies the division of a matrix by a scalar and by a matrix on a
//! freestanding implementation.
static_assert((band / 2.).at<0, 1>() == 1.);
static_assert((band / sparse_matrix<double, sparse::diagonal<3>>{2., 4., 0.5})
                  .at<1, 2>() == 10.);
static_assert((sparse_matrix<double, sparse::diagonal<3>>{1., 1., 1.} /
               band_matrix{1., 1., 1., 2., 1., 1., 2.})
                  .at<0, 0>() == 3.);
} // namespace
} // namespace fcarouge::test
