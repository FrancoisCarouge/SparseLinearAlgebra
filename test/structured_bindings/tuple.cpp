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
#include <tuple>
#include <utility>

namespace fcarouge::test {
namespace {
using literals::operator""_c;
using literals::operator""_o;

using column = sparse_column_vector<double, 3, 2, 0>;
using row = sparse_row_vector<float, 4, 1>;
using dense_column = sparse_matrix<double, sparse::dense<2, 1>>;
using singleton = sparse_matrix<double, sparse::dense<1, 1>>;
using zero_singleton = sparse_matrix<double, sparse::zero<1, 1>>;
using diagonal_matrix = sparse_matrix<double, sparse::diagonal<2>>;

template <typename Matrix>
concept tuple_like = requires { typename std::tuple_size<Matrix>::type; };

template <typename Matrix, std::size_t Index>
concept writable = requires(Matrix &value) { get<Index>(value) = 1.; };

//! @test Verifies the tuple size of a vector counts every element, structural
//! zeros included, of a singleton is one, and a matrix of two dimensions is not
//! a tuple.
static_assert(std::tuple_size_v<column> == 3);
static_assert(std::tuple_size_v<row> == 4);
static_assert(std::tuple_size_v<const column> == 3);
static_assert(std::tuple_size_v<dense_column> == 2);
static_assert(std::tuple_size_v<singleton> == 1);
static_assert(std::tuple_size_v<zero_singleton> == 1);
static_assert(not tuple_like<diagonal_matrix>);

//! @test Verifies the tuple element is the element type at a stored element,
//! and the constant element type at a structural zero.
static_assert(std::same_as<std::tuple_element_t<0, column>, double>);
static_assert(std::same_as<std::tuple_element_t<1, column>, const double>);
static_assert(std::same_as<std::tuple_element_t<2, column>, double>);
static_assert(std::same_as<std::tuple_element_t<0, row>, const float>);
static_assert(std::same_as<std::tuple_element_t<1, row>, float>);
static_assert(
    std::same_as<std::tuple_element_t<0, const column>, const double>);
static_assert(std::same_as<std::tuple_element_t<0, singleton>, double>);
static_assert(
    std::same_as<std::tuple_element_t<0, zero_singleton>, const double>);

//! @test Verifies `get` refers to a stored element of a modifiable matrix,
//! and reads by constant value otherwise, as the element access does: a write
//! to a structural zero, or to an element of a constant matrix, does not
//! compile.
static_assert(
    std::same_as<decltype(get<0>(std::declval<column &>())), double &>);
static_assert(std::same_as<decltype(get<1>(std::declval<column &>())), double>);
static_assert(
    std::same_as<decltype(get<0>(std::declval<const column &>())), double>);
static_assert(
    std::same_as<decltype(get<2>(std::declval<column &&>())), double &>);
static_assert(
    std::same_as<decltype(get<0>(std::declval<singleton &>())), double &>);
static_assert(
    std::same_as<decltype(get<0>(std::declval<zero_singleton &>())), double>);
static_assert(writable<column, 0>);
static_assert(not writable<column, 1>);
static_assert(not writable<const column, 0>);
static_assert(writable<singleton, 0>);
static_assert(not writable<zero_singleton, 0>);

//! @test Verifies structured bindings and `get` are constant expressions.
static_assert([] -> double {
  column value{1., 0_o, 3.};
  auto &[first, second, third]{value};

  first = 2.;

  return first + second + third + get<0>(value);
}() == 7.);
static_assert([] -> double {
  const auto [element]{singleton{2.}};

  return element;
}() == 2.);

inline constexpr sparse::pattern constant_first{sparse::shape<2, 1>,
                                                {{0, 0, 1_c}, {1, 0}}};
using constant_column = sparse_matrix<double, constant_first>;

//! @test Verifies the tuple element is the constant element type at a
//! structural constant, which takes no write, and a binding reads its value.
static_assert(
    std::same_as<std::tuple_element_t<0, constant_column>, const double>);
static_assert(std::same_as<std::tuple_element_t<1, constant_column>, double>);
static_assert(not writable<constant_column, 0>);
static_assert(writable<constant_column, 1>);
static_assert([] -> bool {
  const constant_column value{2.};
  const auto &[one, two]{value};

  return one == 1. and two == 2.;
}());
} // namespace
} // namespace fcarouge::test
