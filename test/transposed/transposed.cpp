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

namespace fcarouge::test {
namespace {
//! @test Verifies the transposition moves each element to its mirrored
//! position, on non-square and unsymmetric patterns.
[[maybe_unused]] const auto test{
    [] -> int {
      // Not a constant expression: every operation below is `constexpr`, and
      // this test would otherwise be evaluated at compile time, and never at
      // run time.
      [[maybe_unused]] const volatile int run_time{0};

      assert(run_time == 0);

      using sparse::pattern;
      using sparse::shape;
      using literals::operator""_o;

      constexpr pattern wide{shape<2, 3>, {{0, 0}, {0, 2}, {1, 1}}};

      const sparse_matrix<double, wide> value{{1., 0_o, 2.},   //
                                              {0_o, 3., 0_o}}; //

      const auto mirrored{transposed(value)};

      static_assert(decltype(mirrored)::structure.rows == 3 and
                    decltype(mirrored)::structure.columns == 2);
      assert((mirrored.at<0, 0>() == 1.));
      assert((mirrored.at<2, 0>() == 2.));
      assert((mirrored.at<1, 1>() == 3.));
      assert((mirrored.at<0, 1>() == 0.));
      assert((mirrored.at<1, 0>() == 0.));
      assert((mirrored.at<2, 1>() == 0.));
      assert((transposed(mirrored) == value));

      // The stored order changes: a column then row reading of the storage.
      const sparse_matrix<double, sparse::lower_triangular<3>> lower{
          {1., 0_o, 0_o}, //
          {2., 3., 0_o},  //
          {4., 5., 6.}};  //

      const auto upper{transposed(lower)};

      assert((upper.at<0, 0>() == 1.));
      assert((upper.at<0, 1>() == 2.));
      assert((upper.at<0, 2>() == 4.));
      assert((upper.at<1, 1>() == 3.));
      assert((upper.at<1, 2>() == 5.));
      assert((upper.at<2, 2>() == 6.));
      assert((upper.at<1, 0>() == 0.));

      // A row vector to a column vector.
      constexpr pattern row_pattern{shape<1, 3>, {{0, 1}}};
      const sparse_matrix<double, row_pattern> row{7.};

      const auto column{transposed(row)};

      assert((column.at<0, 0>() == 0.));
      assert((column.at<1, 0>() == 7.));
      assert((column.at<2, 0>() == 0.));

      // Beyond the stored elements a transposition expands at compile time, it
      // loops: without a structural zero, and with one.
      sparse_matrix<double, sparse::dense<17, 16>> tall;
      sparse_matrix<double, sparse::lower_triangular<23>> triangle;
      double next{0.};

      for (double &element : tall.data()) {
        element = next;
        next += 1.;
      }

      next = 0.;

      for (double &element : triangle.data()) {
        element = next;
        next += 1.;
      }

      const auto wide_mirror{transposed(tall)};
      const auto triangle_mirror{transposed(triangle)};

      static_assert(decltype(wide_mirror)::structure.rows == 16 and
                    decltype(wide_mirror)::structure.columns == 17);
      assert((wide_mirror.at<0, 1>() == 16.));
      assert((wide_mirror.at<1, 0>() == 1.));
      assert((wide_mirror.at<15, 16>() == 271.));
      assert((transposed(wide_mirror) == tall));
      assert((triangle_mirror.at<0, 1>() == 1.));
      assert((triangle_mirror.at<1, 2>() == 4.));
      assert((triangle_mirror.at<22, 22>() == 275.));
      assert((triangle_mirror.at<1, 0>() == 0.));
      assert((transposed(triangle_mirror) == triangle));

      return 0;
    }(),
};
} // namespace
} // namespace fcarouge::test
