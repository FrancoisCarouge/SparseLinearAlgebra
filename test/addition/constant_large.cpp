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

//! @brief A row of a constant, then of many stored elements.
inline constexpr auto row{
    []<std::size_t... Columns>(std::index_sequence<Columns...>) -> auto {
      return pattern{shape<1, 300>, {{0, Columns + 1}...}, {{0, 0, 2_c}}};
    }(std::make_index_sequence<299>{})};

//! @test Verifies the sum of matrices with constants of many stored elements,
//! which the library copies in a loop, is that of each element, and its element
//! of constants only is a constant.
[[maybe_unused]] const auto test{[] -> int {
  // Read at run time: the sum is not computed by the compiler.
  const volatile double first{1.};
  sparse_matrix<double, row> value;

  for (std::size_t i{0}; i < row.stored; ++i) {
    value.data()[i] = first + static_cast<double>(i);
  }

  const auto sum{value + value};

  static_assert(sparse::pattern_sum<row, row, double>.stored == row.stored);
  static_assert(sparse::pattern_sum<row, row, double>.constants == 1);
  assert(sum[0] == 4.);

  for (std::size_t i{0}; i < row.stored; ++i) {
    assert(sum[i + 1] == 2. * static_cast<double>(i + 1));
  }

  return 0;
}()};
} // namespace
} // namespace fcarouge::test
