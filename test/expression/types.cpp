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
#include <type_traits>
#include <utility>

namespace fcarouge::test {
namespace {
using literals::operator""_o;
using dense = sparse_matrix<double, sparse::dense<3, 3>>;
using band = sparse_matrix<double, sparse::tridiagonal<3>>;
using diagonal = sparse_matrix<double, sparse::diagonal<3>>;
using symmetric = sparse_matrix<double, sparse::symmetric<sparse::dense<3, 3>>>;
using row = sparse_matrix<double, sparse::dense<1, 3>>;

//! @test Verifies the operators return expressions of the structures of their
//! results, of matrices and expressions alike, and the functions matrices.
static_assert(sparse_linear_algebra::internal::is_expression<
              decltype(std::declval<band>() + std::declval<diagonal>())>);
static_assert(decltype(std::declval<band>() +
                       std::declval<diagonal>())::structure ==
              sparse::tridiagonal<3>);
static_assert(
    decltype(std::declval<band>() * std::declval<band>())::structure ==
    sparse::pattern_product<sparse::tridiagonal<3>, sparse::tridiagonal<3>>);
static_assert(
    decltype((std::declval<band>() + std::declval<diagonal>()) *
             std::declval<band>())::structure ==
    sparse::pattern_product<sparse::tridiagonal<3>, sparse::tridiagonal<3>>);
static_assert(decltype(-std::declval<diagonal>() * 2.)::structure ==
              sparse::diagonal<3>);
static_assert(decltype(2. * std::declval<diagonal>() / 4.)::structure ==
              sparse::diagonal<3>);
static_assert(decltype(std::declval<dense>() /
                       std::declval<band>())::structure == sparse::dense<3, 3>);
static_assert(decltype(std::declval<symmetric>() +
                       std::declval<symmetric>())::structure ==
              sparse::symmetric<sparse::dense<3, 3>>);
static_assert(
    std::same_as<decltype((std::declval<band>() + std::declval<band>()).eval()),
                 band>);
static_assert(std::same_as<decltype(transposed(std::declval<band>() +
                                               std::declval<band>())),
                           band>);
static_assert(
    std::same_as<decltype(dot(std::declval<row>() * 2., std::declval<row>())),
                 double>);

//! @test Verifies an expression converts to a matrix of its structure, or of a
//! pattern representing it, and not to a narrower one.
static_assert(std::convertible_to<
              decltype(std::declval<band>() + std::declval<band>()), band>);
static_assert(std::convertible_to<
              decltype(std::declval<band>() + std::declval<band>()), dense>);
static_assert(std::convertible_to<decltype(std::declval<symmetric>() +
                                           std::declval<symmetric>()),
                                  symmetric>);
static_assert(std::convertible_to<decltype(std::declval<symmetric>() +
                                           std::declval<symmetric>()),
                                  dense>);
static_assert(not std::constructible_from<
              diagonal, decltype(std::declval<band>() + std::declval<band>())>);
static_assert(
    not std::constructible_from<symmetric, decltype(std::declval<dense>() +
                                                    std::declval<dense>())>);

//! @test Verifies the operators reject operands of different element types or
//! shapes, of matrices and expressions alike.
template <typename Lhs, typename Rhs>
concept addable = requires(const Lhs &lhs, const Rhs &rhs) { lhs + rhs; };

template <typename Lhs, typename Rhs>
concept multipliable = requires(const Lhs &lhs, const Rhs &rhs) { lhs * rhs; };

static_assert(addable<band, decltype(std::declval<band>() * 2.)>);
static_assert(not addable<band, row>);
static_assert(not addable<band, sparse_matrix<float, sparse::tridiagonal<3>>>);
static_assert(not addable<decltype(std::declval<band>() * 2.), row>);
static_assert(multipliable<row, decltype(std::declval<band>() * 2.)>);
static_assert(not multipliable<band, row>);

//! @test Verifies the expressions evaluate at compile time.
inline constexpr band value{{1., 2., 0_o},  //
                            {3., 4., 5.},   //
                            {0_o, 6., 7.}}; //
inline constexpr diagonal identity{1., 1., 1.};

static_assert((value + identity)[1, 1] == 5.);
static_assert((value - identity * 2.).at<2, 2>() == 5.);
static_assert((value * value)[std::integral_constant<std::size_t, 0>{},
                              std::integral_constant<std::size_t, 0>{}] == 7.);
static_assert(dense{value + identity - value} == dense{identity});
static_assert((-value + value) == band{});
} // namespace
} // namespace fcarouge::test
