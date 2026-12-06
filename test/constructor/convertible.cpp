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

#include <array>
#include <chrono>
#include <complex>
#include <concepts>
#include <cstdint>

namespace fcarouge::test {
namespace {
using sparse::dense;
using sparse::diagonal;
using sparse::tridiagonal;

//! @test Verifies a matrix converts implicitly when it cannot lose an element:
//! to a pattern storing every one of its positions.
static_assert(std::convertible_to<sparse_matrix<double, diagonal<2>>,
                                  sparse_matrix<double, dense<2, 2>>>);
static_assert(std::convertible_to<sparse_matrix<double, diagonal<3>>,
                                  sparse_matrix<double, tridiagonal<3>>>);
static_assert(std::convertible_to<sparse_matrix<double, sparse::zero<3, 3>>,
                                  sparse_matrix<double, diagonal<3>>>);

//! @test Verifies a matrix converts implicitly to an element type holding every
//! value of its own exactly, of the same or a wider pattern.
static_assert(std::convertible_to<sparse_matrix<float, diagonal<2>>,
                                  sparse_matrix<double, diagonal<2>>>);
static_assert(std::convertible_to<sparse_matrix<float, diagonal<2>>,
                                  sparse_matrix<double, dense<2, 2>>>);
static_assert(std::convertible_to<sparse_matrix<std::int32_t, diagonal<2>>,
                                  sparse_matrix<double, diagonal<2>>>);
static_assert(std::convertible_to<sparse_matrix<std::uint32_t, diagonal<2>>,
                                  sparse_matrix<std::int64_t, diagonal<2>>>);

//! @test Verifies a matrix does not convert to a narrower pattern, nor to
//! another shape, nor to an element type not holding every value of its own.
static_assert(not std::constructible_from<sparse_matrix<double, diagonal<2>>,
                                          sparse_matrix<double, dense<2, 2>>>);
static_assert(not std::constructible_from<sparse_matrix<double, diagonal<3>>,
                                          sparse_matrix<double, diagonal<2>>>);
static_assert(not std::constructible_from<sparse_matrix<double, diagonal<2>>,
                                          sparse_matrix<float, dense<2, 2>>>);
static_assert(not std::constructible_from<sparse_matrix<float, diagonal<2>>,
                                          sparse_matrix<double, diagonal<2>>>);
static_assert(
    not std::constructible_from<sparse_matrix<float, diagonal<2>>,
                                sparse_matrix<std::int32_t, diagonal<2>>>);
static_assert(
    not std::constructible_from<sparse_matrix<double, diagonal<2>>,
                                sparse_matrix<std::int64_t, diagonal<2>>>);
static_assert(
    not std::constructible_from<sparse_matrix<std::int32_t, diagonal<2>>,
                                sparse_matrix<double, diagonal<2>>>);
static_assert(
    not std::constructible_from<sparse_matrix<std::int32_t, diagonal<2>>,
                                sparse_matrix<std::uint32_t, diagonal<2>>>);

//! @test Verifies the construction from the stored elements is explicit, of
//! values the element type holds exactly, and of every stored element.
static_assert(std::constructible_from<sparse_matrix<double, diagonal<2>>,
                                      double, double>);
static_assert(std::constructible_from<sparse_matrix<double, diagonal<2>>, float,
                                      std::int32_t>);
static_assert(not std::convertible_to<
              double, sparse_matrix<double, sparse::dense<1, 1>>>);
static_assert(not std::constructible_from<sparse_matrix<float, diagonal<2>>,
                                          double, double>);
static_assert(not std::constructible_from<sparse_matrix<float, diagonal<2>>,
                                          float, std::int32_t>);
static_assert(not std::constructible_from<sparse_matrix<double, diagonal<2>>,
                                          double, double, double>);
static_assert(
    not std::constructible_from<sparse_matrix<double, diagonal<2>>, double>);

//! @test Verifies the construction from every row is explicit, of a value the
//! element type holds exactly at a stored element, and of `0_o` at a structural
//! zero.
using literals::operator""_o;

template <typename Matrix>
concept from_rows = requires { Matrix{{4., 0_o}, {0_o, 1.}}; };

template <typename Matrix>
concept from_integer_rows = requires { Matrix{{4, 0_o}, {0_o, 1.}}; };

template <typename Matrix>
concept from_zero_value_rows = requires { Matrix{{4., 0.}, {0_o, 1.}}; };

template <typename Matrix>
concept from_flat_positions = requires { Matrix{4., 0_o, 0_o, 1.}; };

template <typename Matrix>
concept from_implicit_rows =
    requires(void (*function)(Matrix)) { function({{4., 0_o}, {0_o, 1.}}); };

static_assert(from_rows<sparse_matrix<double, diagonal<2>>>);
static_assert(from_integer_rows<sparse_matrix<double, diagonal<2>>>);
static_assert(not from_rows<sparse_matrix<float, diagonal<2>>>);
static_assert(not from_zero_value_rows<sparse_matrix<double, diagonal<2>>>);
static_assert(not from_flat_positions<sparse_matrix<double, diagonal<2>>>);
static_assert(not from_implicit_rows<sparse_matrix<double, diagonal<2>>>);
static_assert(not from_rows<sparse_matrix<double, dense<2, 2>>>);

//! @test Verifies the arithmetic types' rule at its boundaries: signedness,
//! `bool`, and a wider floating-point type.
static_assert(
    not std::constructible_from<sparse_matrix<std::uint32_t, diagonal<2>>,
                                sparse_matrix<std::int32_t, diagonal<2>>>);
static_assert(std::convertible_to<sparse_matrix<bool, diagonal<2>>,
                                  sparse_matrix<std::int32_t, diagonal<2>>>);
static_assert(
    not std::constructible_from<sparse_matrix<bool, diagonal<2>>,
                                sparse_matrix<std::int32_t, diagonal<2>>>);
static_assert(std::convertible_to<sparse_matrix<std::uint8_t, diagonal<2>>,
                                  sparse_matrix<float, diagonal<2>>>);
static_assert(std::convertible_to<sparse_matrix<double, diagonal<2>>,
                                  sparse_matrix<long double, diagonal<2>>>);

//! @test Verifies a conversion of the element type is a constant expression,
//! of exact values, zero at the positions the other pattern does not store.
constexpr sparse_matrix<float, diagonal<2>> single{1.5F, 2.F};
constexpr sparse_matrix<double, dense<2, 2>> promoted{single};

static_assert(promoted.at<0, 0>() == 1.5);
static_assert(promoted.at<0, 1>() == 0.);
static_assert(promoted.at<1, 1>() == 2.);

//! @test Verifies a class element type converts by its implicit conversions
//! only, without a narrowing conversion of a constructor's argument, and an
//! aggregate is not converted to.
static_assert(std::constructible_from<
              sparse_matrix<std::complex<double>, diagonal<2>>, double, float>);
static_assert(
    std::convertible_to<sparse_matrix<std::complex<float>, diagonal<2>>,
                        sparse_matrix<std::complex<double>, dense<2, 2>>>);
static_assert(not std::constructible_from<
              sparse_matrix<std::complex<double>, diagonal<2>>, std::int64_t,
              double>);
static_assert(not std::constructible_from<
              sparse_matrix<std::complex<float>, diagonal<2>>,
              sparse_matrix<std::complex<double>, diagonal<2>>>);
static_assert(not std::constructible_from<
              sparse_matrix<std::chrono::duration<double>, diagonal<2>>, double,
              double>);
static_assert(
    not std::constructible_from<
        sparse_matrix<std::array<double, 1>, diagonal<2>>, double, double>);
} // namespace
} // namespace fcarouge::test
