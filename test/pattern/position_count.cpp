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
using sparse::pattern;
using sparse::shape;

//! @brief Whether the count of listed positions of a pattern is its count of
//! stored elements.
template <auto Pattern>
inline constexpr bool counts_agree{sla::position_count<Pattern> ==
                                   Pattern.stored};

inline constexpr pattern listed{shape<3, 4>, {{2, 3}, {0, 1}, {1, 2}}};
inline constexpr pattern row_indexes{shape<1, 4>, {{3}, {1}}};
inline constexpr pattern column_indexes{shape<4, 1>, {{0}, {2}}};
inline constexpr pattern every{shape<2, 3>, sla::every};
inline constexpr pattern empty{shape<2, 3>};

//! @test Verifies each listed position of a constructed pattern is a stored
//! element of its own: its counts of listed positions and of stored elements
//! are equal, whatever its construction.
static_assert(counts_agree<listed>);
static_assert(counts_agree<row_indexes>);
static_assert(counts_agree<column_indexes>);
static_assert(counts_agree<every>);
static_assert(counts_agree<empty>);

//! @test Verifies the counts of the named patterns are equal.
static_assert(counts_agree<sparse::dense<2, 3>>);
static_assert(counts_agree<sparse::zero<2, 3>>);
static_assert(counts_agree<sparse::banded<4, 2, 1, 0>>);
static_assert(counts_agree<sparse::diagonal<4>>);
static_assert(counts_agree<sparse::tridiagonal<4>>);
static_assert(counts_agree<sparse::lower_triangular<4>>);
static_assert(counts_agree<sparse::upper_triangular<4>>);

//! @test Verifies the counts of the patterns of the pattern algebra are equal.
static_assert(counts_agree<sparse::pattern_union<listed, sparse::dense<3, 4>>>);
static_assert(
    counts_agree<sparse::pattern_intersection<listed, sparse::dense<3, 4>>>);
static_assert(counts_agree<sparse::pattern_transpose<listed>>);
static_assert(
    counts_agree<sparse::pattern_product<listed, sparse::diagonal<4>>>);
static_assert(counts_agree<
              sparse::pattern_quotient<listed, sparse::lower_triangular<4>>>);
static_assert(counts_agree<sparse::pattern_cholesky<sparse::tridiagonal<4>>>);

inline constexpr auto symmetric{sparse::symmetric<sparse::dense<3, 3>>};

//! @test Verifies a pattern of shared elements lists more positions than it
//! stores elements: a symmetric pattern lists every position and stores its
//! upper triangle.
static_assert(sparse_linear_algebra::internal::position_count<symmetric> == 9);
static_assert(symmetric.stored == 6);
static_assert(not counts_agree<symmetric>);
} // namespace
} // namespace fcarouge::test
