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

#include <chrono>
#include <concepts>
#include <cstdint>
#include <ratio>
#include <type_traits>
#include <utility>

namespace fcarouge::test {
namespace {
using sparse::dense;
using sparse::diagonal;
using sparse::lower_triangular;
using sparse::pattern;
using sparse::shape;
using sparse::tridiagonal;
using sparse::upper_triangular;

using milliseconds = std::chrono::duration<int, std::milli>;
using thirds = std::chrono::duration<int, std::ratio<1, 3>>;

inline constexpr pattern upper_right{shape<2, 3>, {{0, 2}}};
inline constexpr pattern lower_left{shape<2, 3>, {{1, 0}}};
inline constexpr pattern corners{shape<2, 3>, {{0, 2}, {1, 0}}};
inline constexpr pattern corners_and_center{shape<2, 3>,
                                            {{0, 2}, {1, 0}, {1, 1}}};
inline constexpr pattern center{shape<2, 3>, {{1, 1}}};

struct unrelated {};

template <typename... Types>
concept has_common_type = requires { typename std::common_type_t<Types...>; };

//! @brief Whether the common type of two types is the expected type, in either
//! order, and both types convert to it, as the standard requires of a
//! specialization.
template <typename Lhs, typename Rhs, typename Expected>
concept common_as = std::same_as<std::common_type_t<Lhs, Rhs>, Expected> and
                    std::same_as<std::common_type_t<Rhs, Lhs>, Expected> and
                    std::convertible_to<Lhs, Expected> and
                    std::convertible_to<Rhs, Expected> and
                    std::common_with<Lhs, Rhs> and std::common_with<Rhs, Lhs>;

//! @brief Whether two types have no common type, in either order, which is not
//! a compile error.
template <typename Lhs, typename Rhs>
concept uncommon =
    not has_common_type<Lhs, Rhs> and not has_common_type<Rhs, Lhs> and
    not std::common_with<Lhs, Rhs>;

//! @test Verifies the common type of a matrix with itself is itself.
static_assert(common_as<sparse_matrix<double, diagonal<3>>,
                        sparse_matrix<double, diagonal<3>>,
                        sparse_matrix<double, diagonal<3>>>);
static_assert(common_as<sparse_matrix<std::int16_t, diagonal<3>>,
                        sparse_matrix<std::int16_t, diagonal<3>>,
                        sparse_matrix<std::int16_t, diagonal<3>>>);

//! @test Verifies the pattern is the union of the patterns: nested, partially
//! overlapping, disjoint, empty, rectangular, of vectors, and of singletons.
static_assert(common_as<sparse_matrix<double, diagonal<3>>,
                        sparse_matrix<double, tridiagonal<3>>,
                        sparse_matrix<double, tridiagonal<3>>>);
static_assert(common_as<sparse_matrix<double, lower_triangular<3>>,
                        sparse_matrix<double, upper_triangular<3>>,
                        sparse_matrix<double, dense<3, 3>>>);
static_assert(common_as<sparse_matrix<double, upper_right>,
                        sparse_matrix<double, lower_left>,
                        sparse_matrix<double, corners>>);
static_assert(common_as<sparse_matrix<double, sparse::zero<3, 3>>,
                        sparse_matrix<double, diagonal<3>>,
                        sparse_matrix<double, diagonal<3>>>);
static_assert(common_as<sparse_column_vector<double, 3, 0>,
                        sparse_column_vector<double, 3, 2>,
                        sparse_column_vector<double, 3, 0, 2>>);
static_assert(
    common_as<sparse_row_vector<double, 3, 0>, sparse_row_vector<double, 3, 2>,
              sparse_row_vector<double, 3, 0, 2>>);
static_assert(common_as<sparse_matrix<double, sparse::zero<1, 1>>,
                        sparse_matrix<double, dense<1, 1>>,
                        sparse_matrix<double, dense<1, 1>>>);

//! @test Verifies the element type is the standard common type of the element
//! types, which may be neither of them.
static_assert(common_as<sparse_matrix<float, diagonal<3>>,
                        sparse_matrix<double, diagonal<3>>,
                        sparse_matrix<double, diagonal<3>>>);
static_assert(common_as<sparse_matrix<int, diagonal<3>>,
                        sparse_matrix<double, diagonal<3>>,
                        sparse_matrix<double, diagonal<3>>>);
static_assert(common_as<sparse_matrix<std::int16_t, diagonal<3>>,
                        sparse_matrix<std::int8_t, diagonal<3>>,
                        sparse_matrix<int, diagonal<3>>>);
static_assert(common_as<sparse_matrix<std::int16_t, diagonal<3>>,
                        sparse_matrix<std::uint16_t, diagonal<3>>,
                        sparse_matrix<int, diagonal<3>>>);
static_assert(common_as<sparse_matrix<milliseconds, diagonal<3>>,
                        sparse_matrix<thirds, diagonal<3>>,
                        sparse_matrix<std::common_type_t<milliseconds, thirds>,
                                      diagonal<3>>>);

//! @test Verifies the pattern and the element type may come from different
//! matrices.
static_assert(common_as<sparse_matrix<double, diagonal<3>>,
                        sparse_matrix<float, dense<3, 3>>,
                        sparse_matrix<double, dense<3, 3>>>);

//! @test Verifies the references and the qualifiers are removed.
static_assert(
    std::same_as<
        std::common_type_t<const sparse_matrix<double, lower_triangular<3>> &,
                           sparse_matrix<double, upper_triangular<3>> &&>,
        sparse_matrix<double, dense<3, 3>>>);

//! @test Verifies the common type of more than two matrices, in any order.
using first = sparse_matrix<float, upper_right>;
using second = sparse_matrix<double, lower_left>;
using third = sparse_matrix<std::int16_t, center>;
using all = sparse_matrix<double, corners_and_center>;

static_assert(std::same_as<std::common_type_t<first, second, third>, all>);
static_assert(std::same_as<std::common_type_t<first, third, second>, all>);
static_assert(std::same_as<std::common_type_t<second, first, third>, all>);
static_assert(std::same_as<std::common_type_t<second, third, first>, all>);
static_assert(std::same_as<std::common_type_t<third, first, second>, all>);
static_assert(std::same_as<std::common_type_t<third, second, first>, all>);

//! @test Verifies the standard combines more than two matrices from the first
//! to the last: there is no common type when a pair on the way has none, even
//! if a later matrix would hold both.
static_assert(has_common_type<sparse_matrix<double, diagonal<3>>,
                              sparse_matrix<float, diagonal<3>>,
                              sparse_matrix<int, diagonal<3>>>);
static_assert(not has_common_type<sparse_matrix<float, diagonal<3>>,
                                  sparse_matrix<int, diagonal<3>>,
                                  sparse_matrix<double, diagonal<3>>>);

//! @test Verifies the common type composes: with a matrix of matrices, and with
//! a standard type that has the common type of its elements.
static_assert(
    common_as<
        sparse_matrix<sparse_matrix<double, lower_triangular<2>>, diagonal<2>>,
        sparse_matrix<sparse_matrix<double, upper_triangular<2>>, diagonal<2>>,
        sparse_matrix<sparse_matrix<double, dense<2, 2>>, diagonal<2>>>);
static_assert(
    common_as<std::pair<sparse_matrix<double, lower_triangular<2>>, float>,
              std::pair<sparse_matrix<double, upper_triangular<2>>, double>,
              std::pair<sparse_matrix<double, dense<2, 2>>, double>>);

//! @test Verifies there is no common type when the common element type does not
//! hold every value exactly, although the element types have one.
static_assert(std::same_as<std::common_type_t<int, float>, float>);
static_assert(uncommon<sparse_matrix<int, diagonal<3>>,
                       sparse_matrix<float, diagonal<3>>>);
static_assert(uncommon<sparse_matrix<int, diagonal<3>>,
                       sparse_matrix<unsigned int, diagonal<3>>>);
static_assert(uncommon<sparse_matrix<std::int64_t, diagonal<3>>,
                       sparse_matrix<double, dense<3, 3>>>);

//! @test Verifies there is no common type of unrelated element types, of
//! different shapes, nor of a matrix and a scalar, a singleton included.
static_assert(uncommon<sparse_matrix<double, diagonal<3>>,
                       sparse_matrix<unrelated, diagonal<3>>>);
static_assert(uncommon<sparse_matrix<double, diagonal<3>>,
                       sparse_matrix<double, diagonal<2>>>);
static_assert(uncommon<sparse_matrix<double, dense<2, 3>>,
                       sparse_matrix<double, dense<3, 2>>>);
static_assert(uncommon<sparse_column_vector<double, 3, 0>,
                       sparse_row_vector<double, 3, 0>>);
static_assert(uncommon<sparse_matrix<double, diagonal<3>>, double>);
static_assert(uncommon<sparse_matrix<double, dense<1, 1>>, double>);

inline constexpr auto symmetric{sparse::symmetric<dense<3, 3>>};

//! @test Verifies the common type of a structured matrix is the pattern that
//! represents every value of the other: a symmetric matrix and itself, or a
//! diagonal one, is symmetric; a symmetric and a lower triangular one, neither
//! representing the other, is of the union of their positions, dense.
static_assert(common_as<sparse_matrix<double, symmetric>,
                        sparse_matrix<double, symmetric>,
                        sparse_matrix<double, symmetric>>);
static_assert(common_as<sparse_matrix<double, symmetric>,
                        sparse_matrix<double, diagonal<3>>,
                        sparse_matrix<double, symmetric>>);
static_assert(common_as<sparse_matrix<double, symmetric>,
                        sparse_matrix<double, lower_triangular<3>>,
                        sparse_matrix<double, dense<3, 3>>>);
} // namespace
} // namespace fcarouge::test
