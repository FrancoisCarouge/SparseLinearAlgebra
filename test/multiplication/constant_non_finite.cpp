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
#include <cmath>
#include <limits>

namespace fcarouge::test {
namespace {
//! @test Verifies a divergence reaches the product by constants as it does that
//! by the same values stored: a constant zero takes part in the products, and a
//! structural zero does not.
[[maybe_unused]] const auto test{[] -> int {
  // Read at run time: the products are not computed by the compiler.
  const volatile double infinity{std::numeric_limits<double>::infinity()};

  using literals::operator""_c;
  using sparse::pattern;
  using sparse::shape;

  constexpr pattern constant_zero{shape<1, 2>, {{0, 0, 0_c}, {0, 1, 1_c}}};
  constexpr pattern structural_zero{shape<1, 2>, {{0, 1, 1_c}}};

  const sparse_matrix<double, constant_zero> constants;
  const sparse_matrix<double, structural_zero> structural;
  const sparse_matrix<double, sparse::dense<2, 1>> first{infinity, 1.};
  const sparse_matrix<double, sparse::dense<2, 1>> last{1., infinity};

  // Zero times infinity is an invalid operation, of a not-a-number result.
  assert(std::isnan((constants * first)[]));
  assert((constants * last)[] == infinity);
  assert((structural * first)[] == 1.);

  // Constants cancelling each other out take part too.
  constexpr pattern ones{shape<1, 2>, {{0, 0, 1_c}, {0, 1, 1_c}}};
  constexpr pattern opposites{shape<2, 1>, {{0, 0, 1_c}, {1, 0, -1_c}}};
  const sparse_matrix<double, ones> lhs;
  const sparse_matrix<double, opposites> rhs;
  const sparse_matrix<double, sparse::dense<1, 1>> diverging{infinity};

  assert(std::isnan((lhs * rhs * diverging)[]));

  return 0;
}()};
} // namespace
} // namespace fcarouge::test
