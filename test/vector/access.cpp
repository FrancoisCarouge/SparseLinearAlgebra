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

using column = sparse_column_vector<double, 3, 2, 0>;
using row = sparse_row_vector<double, 3, 1>;
using dense_column = sparse_matrix<double, sparse::dense<3, 1>>;
using diagonal_matrix = sparse_matrix<double, sparse::diagonal<2>>;
using singleton = sparse_matrix<double, sparse::dense<1, 1>>;

template <typename Matrix, std::size_t Index>
concept writable_at =
    std::same_as<decltype(std::declval<Matrix &>()
                              [std::integral_constant<std::size_t, Index>{}]),
                 double &> and
    std::same_as<decltype(std::declval<Matrix &>().template at<Index>()),
                 double &>;

template <typename Matrix, std::size_t Index>
concept readable_at = requires(const Matrix value) {
  { value.template at<Index>() } -> std::same_as<double>;
  {
    value[std::integral_constant<std::size_t, Index>{}]
  } -> std::same_as<double>;
};

template <typename Matrix>
concept run_time_readable = requires(const Matrix value, std::size_t index) {
  { value[index] } -> std::same_as<double>;
};

template <typename Matrix>
concept run_time_writable = requires(Matrix value, std::size_t index) {
  { value[index] } -> std::same_as<double &>;
};

//! @test Verifies the vector types are the matrices of one row or one column
//! storing the given indexes, in any order.
inline constexpr sparse::pattern column_pattern{sparse::shape<3, 1>,
                                                {{0, 0}, {2, 0}}};
inline constexpr sparse::pattern row_pattern{sparse::shape<1, 3>, {{0, 1}}};

static_assert(std::same_as<column, sparse_matrix<double, column_pattern>>);
static_assert(std::same_as<row, sparse_matrix<double, row_pattern>>);
static_assert(std::same_as<sparse_column_vector<double, 3>,
                           sparse_matrix<double, sparse::zero<3, 1>>>);
static_assert(std::same_as<sparse_row_vector<double, 2, 1, 0>,
                           sparse_matrix<double, sparse::dense<1, 2>>>);
static_assert(std::same_as<sparse_column_vector<double, 1, 0>,
                           sparse_matrix<double, sparse::dense<1, 1>>>);

//! @test Verifies every index of a vector can be read, a structural zero
//! included, but only a stored element has a reference for a write.
static_assert(readable_at<column, 0>);
static_assert(readable_at<column, 1>);
static_assert(readable_at<row, 0>);
static_assert(writable_at<column, 0>);
static_assert(writable_at<column, 2>);
static_assert(not writable_at<column, 1>);
static_assert(writable_at<row, 1>);
static_assert(not writable_at<row, 0>);
static_assert(writable_at<dense_column, 1>);

//! @test Verifies an index out of the vector is not accessible.
static_assert(not readable_at<column, 3>);
static_assert(not readable_at<row, 3>);
static_assert(not writable_at<dense_column, 3>);

//! @test Verifies a run-time index only has a reference without a structural
//! zero.
static_assert(run_time_readable<column>);
static_assert(run_time_readable<row>);
static_assert(not run_time_writable<column>);
static_assert(not run_time_writable<row>);
static_assert(run_time_writable<dense_column>);

//! @test Verifies a single index is only for a vector: a matrix of two
//! dimensions takes two indexes, a singleton none.
static_assert(not readable_at<diagonal_matrix, 0>);
static_assert(not readable_at<singleton, 0>);
static_assert(not run_time_readable<diagonal_matrix>);
static_assert(not run_time_readable<singleton>);

//! @test Verifies the construction of a vector from every element: a value at
//! each stored element, the `0_o` literal at each structural zero, and the
//! construction from its stored elements.
static_assert(std::constructible_from<
              column, double, sparse_linear_algebra::internal::structural_zero,
              double>);
static_assert(std::constructible_from<
              row, sparse_linear_algebra::internal::structural_zero, float,
              sparse_linear_algebra::internal::structural_zero>);
static_assert(std::constructible_from<column, double, double>);
static_assert(not std::constructible_from<column, double, double, double>);
static_assert(not std::constructible_from<
              column, sparse_linear_algebra::internal::structural_zero,
              sparse_linear_algebra::internal::structural_zero, double>);
static_assert(not std::constructible_from<
              row, sparse_linear_algebra::internal::structural_zero, double>);
static_assert(
    not std::constructible_from<
        row, sparse_linear_algebra::internal::structural_zero, double, double>);
static_assert(not std::convertible_to<double, sparse_row_vector<double, 2, 1>>);

//! @test Verifies the construction from every element is a constant
//! expression.
static_assert(column{1., 0_o, 3.}.at<2>() == 3.);
static_assert(row{0_o, 2., 0_o}[1] == 2.);
} // namespace
} // namespace fcarouge::test
