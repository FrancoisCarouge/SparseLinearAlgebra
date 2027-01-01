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
#include <cstddef>
#include <utility>

namespace fcarouge::test {
namespace {
using literals::operator""_c;
using sparse::pattern;
using sparse::shape;

//! @brief A first row of a constant only, then rows of stored elements.
inline constexpr auto large{
    []<std::size_t... Index>(std::index_sequence<Index...>) -> auto {
      return pattern{
          shape<17, 17>, {{1 + (Index / 17), Index % 17}...}, {{0, 0, 2_c}}};
    }(std::make_index_sequence<std::size_t{16} * 17>{})};

//! @test Verifies a large product of matrices with constants, which the library
//! computes in a loop, is that of the same matrices storing them, and its
//! element of constants only is a constant.
[[maybe_unused]] const auto test{[] -> int {
  // Read at run time: the product is not computed by the compiler.
  const volatile double first{-3.};
  sparse_matrix<double, large> value;
  sparse_matrix<double, sparse::dense<17, 17>> stored;

  value.at<1, 0>() = first;

  for (std::size_t i{1}; i < large.stored; ++i) {
    value.data()[i] = static_cast<double>(i);
  }

  for (std::size_t row{0}; row < large.rows; ++row) {
    for (std::size_t column{0}; column < large.columns; ++column) {
      stored[row, column] = value[row, column];
    }
  }

  const auto product{value * value};
  const auto expected{stored * stored};

  static_assert(sparse::pattern_product<large, large, double>.stored ==
                large.stored);
  static_assert(sparse::pattern_product<large, large, double>.constants == 1);
  assert((product.at<0, 0>() == 4.));

  for (std::size_t row{0}; row < large.rows; ++row) {
    for (std::size_t column{0}; column < large.columns; ++column) {
      assert((product[row, column] == expected[row, column]));
    }
  }

  return 0;
}()};
} // namespace
} // namespace fcarouge::test
