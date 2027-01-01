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

#include <cstddef>
#include <type_traits>

namespace fcarouge::test {
namespace {
using dense_row = sparse_matrix<double, sparse::dense<1, 3>>;
using dense_column = sparse_matrix<double, sparse::dense<3, 1>>;
using column = sparse_column_vector<double, 3, 2, 0>;

//! @brief Whether a vector has an element at a compile-time index, given as the
//! subscript of the vector.
template <typename Vector, std::size_t Index>
concept has_element = requires(Vector &value) {
  value[std::integral_constant<std::size_t, Index>{}];
};

//! @test Verifies a compile-time index out of the vector does not compile,
//! rather than convert to a run-time index, which would write or read out of
//! the storage.
static_assert(has_element<dense_row, 2>);
static_assert(not has_element<dense_row, 3>);
static_assert(has_element<const dense_row, 2>);
static_assert(not has_element<const dense_row, 3>);
static_assert(has_element<dense_column, 2>);
static_assert(not has_element<dense_column, 3>);
static_assert(has_element<column, 1>);
static_assert(not has_element<column, 3>);
static_assert(has_element<const column, 1>);
static_assert(not has_element<const column, 3>);
} // namespace
} // namespace fcarouge::test
