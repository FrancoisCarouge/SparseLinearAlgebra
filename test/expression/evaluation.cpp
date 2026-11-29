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
#include <type_traits>

namespace fcarouge::test {
namespace {
//! @test Verifies the evaluation of expressions at run time: by a matrix type,
//! by `eval()`, by a conversion to a pattern representing their structure, by
//! their element reads, by the functions, and an assignment of an expression
//! of the assigned matrix.
[[maybe_unused]] const auto test{[] -> int {
  // Not a constant expression: every operation below is `constexpr`, and this
  // test would otherwise be evaluated at compile time, and never at run time.
  [[maybe_unused]] const volatile int run_time{0};

  assert(run_time == 0);

  using literals::_m;
  using literals::operator""_o;
  using dense = sparse_matrix<double, sparse::dense<3, 3>>;
  using band = sparse_matrix<double, sparse::tridiagonal<3>>;
  using diagonal = sparse_matrix<double, sparse::diagonal<3>>;
  using symmetric =
      sparse_matrix<double, sparse::symmetric<sparse::dense<3, 3>>>;
  using row = sparse_matrix<double, sparse::dense<1, 3>>;

  const band a{{1., 2., 0_o},  //
               {3., 4., 5.},   //
               {0_o, 6., 7.}}; //
  const diagonal d{2., 3., 4.};
  const dense f{{1., 0.5, 0.}, //
                {0., 1., 0.5}, //
                {0., 0., 1.}}; //

  // An expression holds its operands: it computes nothing until evaluated.
  const auto sum{a + d};
  const band evaluated{sum};

  assert((evaluated == sum.eval()));
  assert((evaluated.at<0, 0>() == 3.));
  assert((sum.at<1, 1>() == 7.));
  assert((sum[2, 2] == 11.));
  assert((sum[std::integral_constant<std::size_t, 1>{},
              std::integral_constant<std::size_t, 2>{}] == 5.));

  // A conversion to a pattern representing the structure.
  const dense widened{sum};

  assert((widened.at<0, 2>() == 0.));
  assert((widened.at<2, 1>() == 6.));

  // An assignment of an expression of the assigned matrix: the product is
  // evaluated into a new matrix before it is assigned.
  dense p{{4., 1., 0.},  //
          {1., 3., 1.},  //
          {0., 1., 2.}}; //
  const dense expected{(f * p).eval() * transposed(f)};

  p = f * p * transposed(f);

  assert((p == expected));

  p = p + p;

  assert((p == expected * 2.));

  // A product and a division of expressions.
  const dense product{(a + d) * (a - d)};
  const dense eager_product{(a + d).eval() * (a - d).eval()};

  assert((product == eager_product));

  const dense quotient{(a * 2.) / (d + d)};
  const dense eager_quotient{(a * 2.).eval() / (d + d).eval()};

  assert((quotient == eager_quotient));

  // The functions of expressions.
  const row x{1., 2., 3.};

  assert((dot(x * 2., x) == 28.));
  assert((dot(x, -x) == -14.));
  assert((dot(x + x, x * 0.5) == 14.));
  assert((transposed(a + d) == transposed(evaluated)));
  assert((matrix_frob_norm(d * 2.) == matrix_frob_norm(d + d)));
  assert((matrix_one_norm(-a) == matrix_one_norm(a)));
  assert((matrix_inf_norm(a / 2.) == matrix_inf_norm(a) / 2.));
  assert((a + d == evaluated));
  assert((evaluated == a + d));
  assert((a + d == d + a));
  assert((a + d != a));

  // A structured expression: operation by operation, of its structure.
  const symmetric s{{1., 2., 3.},  //
                    {_m, 4., 5.},  //
                    {_m, _m, 6.}}; //
  const auto twice{s + s - s * 3.};
  const symmetric negated{twice};
  const dense dense_negated{twice};

  static_assert(decltype(twice)::structure ==
                sparse::symmetric<sparse::dense<3, 3>>);
  assert((negated == -s));
  assert((dense_negated == dense{-s}));
  assert((negated.at<2, 0>() == -3.));

  return 0;
}()};
} // namespace
} // namespace fcarouge::test
