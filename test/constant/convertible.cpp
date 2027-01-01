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
#include <cstdint>

namespace fcarouge::test {
namespace {
using literals::operator""_c;
using sparse::pattern;
using sparse::shape;

inline constexpr pattern transition{
    shape<2, 2>, {{0, 1}}, {{0, 0, 1_c}, {1, 1, 1_c}}};
inline constexpr pattern without_first{shape<2, 2>, {{0, 1}, {1, 1}}};
inline constexpr pattern without_stored{shape<2, 2>, {{0, 0}, {1, 1}}};

template <typename Type> using motion = sparse_matrix<Type, transition>;

//! @test Verifies a matrix with constants converts to a pattern storing each of
//! its elements and constants, and to an element type holding every value of
//! its own. No matrix converts to a pattern with constants, which would lose
//! its value at their positions.
static_assert(std::convertible_to<motion<double>,
                                  sparse_matrix<double, sparse::dense<2, 2>>>);
static_assert(
    std::convertible_to<motion<std::int32_t>,
                        sparse_matrix<double, sparse::upper_triangular<2>>>);
static_assert(not std::constructible_from<sparse_matrix<double, without_first>,
                                          motion<double>>);
static_assert(not std::constructible_from<sparse_matrix<double, without_stored>,
                                          motion<double>>);
static_assert(not std::constructible_from<
              sparse_matrix<double, sparse::dense<2, 3>>, motion<double>>);
static_assert(not std::constructible_from<
              sparse_matrix<float, sparse::dense<2, 2>>, motion<double>>);
static_assert(not std::constructible_from<
              motion<double>, sparse_matrix<double, sparse::dense<2, 2>>>);
static_assert(not std::constructible_from<motion<double>, motion<float>>);
} // namespace
} // namespace fcarouge::test
