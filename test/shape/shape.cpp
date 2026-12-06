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

namespace fcarouge::test {
namespace {
using sparse::banded;
using sparse::dense;
using sparse::diagonal;
using sparse::zero;

using rectangle = sparse_matrix<double, banded<2, 3, 0, 1>>;
using column = sparse_matrix<double, dense<3, 1>>;
using row = sparse_matrix<double, dense<1, 3>>;
using singleton = sparse_matrix<double, dense<1, 1>>;

inline constexpr sparse_matrix<double, diagonal<4>> square;

//! @test Verifies the counts of rows and columns, and the number of
//! dimensions, are compile-time constants of the size type.
static_assert(std::same_as<decltype(rectangle::rows), const std::size_t>);
static_assert(std::same_as<decltype(rectangle::columns), const std::size_t>);
static_assert(std::same_as<decltype(rectangle::rank), const std::size_t>);

//! @test Verifies the shape of a rectangular matrix, rows and columns not mixed
//! up.
static_assert(rectangle::rows == 2);
static_assert(rectangle::columns == 3);
static_assert(rectangle::rank == 2);

//! @test Verifies a column vector and a row vector have one dimension.
static_assert(column::rows == 3);
static_assert(column::columns == 1);
static_assert(column::rank == 1);
static_assert(row::rows == 1);
static_assert(row::columns == 3);
static_assert(row::rank == 1);

//! @test Verifies a singleton has no dimension.
static_assert(singleton::rows == 1);
static_assert(singleton::columns == 1);
static_assert(singleton::rank == 0);

//! @test Verifies the shape is read from the type of a matrix.
static_assert(decltype(square)::rows == 4);
static_assert(decltype(square)::columns == 4);
static_assert(decltype(square)::rank == 2);

//! @test Verifies the shape is the pattern's, whatever the pattern stores: a
//! zero matrix or a vector of a single stored element keeps its dimensions.
static_assert(sparse_matrix<double, zero<2, 3>>::rows == 2);
static_assert(sparse_matrix<double, zero<2, 3>>::columns == 3);
static_assert(sparse_matrix<double, zero<2, 3>>::rank == 2);
static_assert(sparse_matrix<double, zero<1, 1>>::rank == 0);
static_assert(sparse_matrix<double, banded<3, 1, 0, 0>>::rank == 1);
} // namespace
} // namespace fcarouge::test
