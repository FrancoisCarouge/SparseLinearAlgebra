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

#include <cassert>
#include <concepts>

namespace fcarouge::test {
namespace {
using literals::operator""_c;
using sparse::pattern;
using sparse::shape;

inline constexpr pattern last{shape<2, 2>, {{0, 0, 1_c}, {0, 1, 1_c}, {1, 1}}};
inline constexpr pattern middle{shape<2, 2>,
                                {{0, 0, 1_c}, {0, 1}, {1, 1, 1_c}}};
inline constexpr pattern unordered{shape<2, 2>,
                                   {{1, 1, 1_c}, {0, 1}, {0, 0, 1_c}}};
inline constexpr auto lower{sparse::pattern_transpose<middle>};
inline constexpr auto transposed_twice{sparse::pattern_transpose<lower>};
inline constexpr auto product{
    sparse::pattern_product<middle, sparse::identity<2>, double>};

using last_matrix = sparse_matrix<double, last>;
using middle_matrix = sparse_matrix<double, middle>;
using unordered_matrix = sparse_matrix<double, unordered>;
using transposed_twice_matrix = sparse_matrix<double, transposed_twice>;
using product_matrix = sparse_matrix<double, product>;

//! @test Verifies a pattern with constants is one type of matrix, whether its
//! positions are listed, in any order, or computed by the pattern algebra.
static_assert(std::same_as<middle_matrix, unordered_matrix>);
static_assert(std::same_as<middle_matrix, transposed_twice_matrix>);
static_assert(std::same_as<middle_matrix, product_matrix>);

//! @test Verifies patterns of the same positions, of which another one is
//! stored, are two types of matrices, whose functions are not the same: GCC
//! would name them alike if the pattern left the value of its stored element
//! unwritten.
[[maybe_unused]] const auto test{[] -> int {
  static_assert(not std::same_as<middle_matrix, last_matrix>);

  const middle_matrix middle_stored{7.};
  const last_matrix last_stored{7.};

  assert((middle_stored.at<0, 1>() == 7.));
  assert((middle_stored.at<1, 1>() == 1.));
  assert((last_stored.at<0, 1>() == 1.));
  assert((last_stored.at<1, 1>() == 7.));

  return 0;
}()};
} // namespace
} // namespace fcarouge::test
