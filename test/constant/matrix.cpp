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

#include <algorithm>
#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <functional>
#include <tuple>
#include <type_traits>

namespace fcarouge::test {
namespace {
using literals::operator""_c;
using literals::operator""_o;
using sparse::pattern;
using sparse::shape;

//! @brief A constant velocity transition: only its time step is stored.
inline constexpr pattern transition{
    shape<2, 2>, {{0, 1}}, {{0, 0, 1_c}, {1, 1, 1_c}}};

using transition_matrix = sparse_matrix<double, transition>;

//! @test Verifies a constant takes no memory, and is not a stored element.
static_assert(sizeof(transition_matrix) == sizeof(double));
static_assert(transition_matrix{}.data().size() == 1);

//! @test Verifies the construction from every row, with the literal of each
//! constant, is the construction from the stored elements.
inline constexpr transition_matrix motion{{1_c, 0.5}, //
                                          {0_o, 1_c}};

static_assert(motion.data()[0] == 0.5);
static_assert(transition_matrix{0.5}.data()[0] == 0.5);

//! @test Verifies a constant reads as its value, by every access.
template <std::size_t Value>
using index = std::integral_constant<std::size_t, Value>;

static_assert(motion.at<0, 0>() == 1.);
static_assert(motion.at<0, 1>() == 0.5);
static_assert(motion.at<1, 0>() == 0.);
static_assert(motion.at<1, 1>() == 1.);
static_assert(motion[index<0>{}, index<0>{}] == 1.);
static_assert(motion[0, 0] == 1.);
static_assert(motion[0, 1] == 0.5);
static_assert(motion[1, 0] == 0.);
static_assert(motion[1, 1] == 1.);
static_assert(transition_matrix{}[0, 0] == 1.);
static_assert(transition_matrix{}[0, 1] == 0.);

//! @brief Whether the transition is constructed from the given diagonal.
template <typename First, typename Last>
concept takes_diagonal =
    requires { transition_matrix{{First{}, 0.5}, {0_o, Last{}}}; };

using one = decltype(1_c);
using two = decltype(2_c);
using structural_zero = decltype(0_o);

//! @test Verifies a constant only takes its own literal, and a structural zero
//! does not take a constant of zero.
static_assert(takes_diagonal<one, one>);
static_assert(not takes_diagonal<one, two>);
static_assert(not takes_diagonal<one, double>);
static_assert(not takes_diagonal<structural_zero, one>);

template <typename Value>
concept takes_structural_zero = requires {
  sparse_matrix<double, sparse::diagonal<2>>{{1., Value{}}, {0_o, 2.}};
};

static_assert(takes_structural_zero<structural_zero>);
static_assert(not takes_structural_zero<decltype(0_c)>);

//! @test Verifies a vector with constants, its construction from every element,
//! its access by index, and its tuple, where a constant is of a constant type.
inline constexpr pattern row_pattern{shape<1, 3>, {{0, 2}}, {{0, 0, 2.5_c}}};

using row = sparse_matrix<double, row_pattern>;

inline constexpr row vector{2.5_c, 0_o, 4.};

static_assert(vector.at<0>() == 2.5);
static_assert(vector[0] == 2.5);
static_assert(vector[1] == 0.);
static_assert(vector[2] == 4.);
static_assert(std::same_as<std::tuple_element_t<0, row>, const double>);
static_assert(std::same_as<std::tuple_element_t<2, row>, double>);

//! @test Verifies a matrix of constants only, a singleton, stores nothing, and
//! converts to its element.
inline constexpr pattern unit_pattern{shape<1, 1>, {{0, 0, 1_c}}};

using unit = sparse_matrix<double, unit_pattern>;

static_assert(unit{}.data().empty());
static_assert(unit{}[] == 1.);
static_assert(static_cast<double>(unit{}) == 1.);

//! @test Verifies the other arithmetic element types.
static_assert(sparse_matrix<int, transition>{3}[1, 1] == 1);
static_assert(sparse_matrix<float, transition>{0.5F}.at<0, 0>() == 1.F);

//! @brief Whether each operation takes a matrix, a singleton, of which every
//! operation is defined.
template <typename Matrix>
inline constexpr std::array operations{
    requires(const Matrix &value) { value == value; },
    requires(const Matrix &value) { value + value; },
    requires(const Matrix &value) { value - value; },
    requires(const Matrix &value) { -value; },
    requires(const Matrix &value) { value * value; },
    requires(const Matrix &value) { value * 2.; },
    requires(const Matrix &value) { 2. * value; },
    requires(const Matrix &value) { value / value; },
    requires(const Matrix &value) { value / 2.; },
    requires(Matrix &value) { value += value; },
    requires(Matrix &value) { value -= value; },
    requires(Matrix &value) { value *= value; },
    requires(Matrix &value) { value *= 2.; },
    requires(const Matrix &value) { transposed(value); },
    requires(const Matrix &value) { dot(value, value); },
    requires(const Matrix &value) { matrix_frob_norm(value); },
    requires(const Matrix &value) { matrix_inf_norm(value); },
    requires(const Matrix &value) { matrix_one_norm(value); }};

//! @test Verifies no operation takes a matrix with constants yet, rather than
//! ignore them, nor does a conversion.
using stored = sparse_matrix<double, sparse::dense<1, 1>>;

static_assert(std::ranges::all_of(operations<stored>, std::identity{}));
static_assert(std::ranges::none_of(operations<unit>, std::identity{}));
static_assert(not std::constructible_from<stored, unit>);
static_assert(not std::constructible_from<unit, stored>);
static_assert(std::same_as<std::common_type_t<unit, unit>, unit>);

//! @test Verifies the reads and the writes at run time.
[[maybe_unused]] const auto test{[] -> int {
  // Not a constant expression: see the other tests.
  const volatile std::size_t first{0};

  assert(first == 0);

  transition_matrix value;

  value.at<0, 1>() = 0.25;

  assert((value[first, first] == 1.));
  assert((value[first, first + 1] == 0.25));
  assert((value[first + 1, first] == 0.));
  assert((value[first + 1, first + 1] == 1.));

  const auto [constant, zero, element]{vector};

  assert(constant == 2.5);
  assert(zero == 0.);
  assert(element == 4.);

  return 0;
}()};
} // namespace
} // namespace fcarouge::test
