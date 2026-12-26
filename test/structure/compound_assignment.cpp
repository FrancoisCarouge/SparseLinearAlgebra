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
#include <complex>
#include <concepts>

namespace fcarouge::test {
namespace {
template <typename Lhs, typename Rhs>
concept addable = requires(Lhs &lhs, const Rhs &rhs) { lhs += rhs; };

template <typename Lhs, typename Rhs>
concept subtractable = requires(Lhs &lhs, const Rhs &rhs) { lhs -= rhs; };

template <typename Lhs, typename Rhs>
concept multipliable = requires(Lhs &lhs, const Rhs &rhs) { lhs *= rhs; };

using symmetric = sparse_matrix<double, sparse::symmetric<sparse::dense<2, 2>>>;
using skew = sparse_matrix<double, sparse::skew_symmetric<sparse::dense<2, 2>>>;
using hermitian =
    sparse_matrix<std::complex<double>, sparse::hermitian<sparse::dense<2, 2>>>;
using dense = sparse_matrix<double, sparse::dense<2, 2>>;
using diagonal = sparse_matrix<double, sparse::diagonal<2>>;
using scalar = sparse_matrix<double, sparse::scalar<2>>;
using identity = sparse_matrix<double, sparse::identity<2>>;

//! @test Verifies a compound assignment is available exactly where the pattern
//! of the assigned matrix represents the result: a symmetric matrix takes the
//! symmetric terms, no other, and its product by a scalar matrix, and a
//! scaling keeps neither a structural constant nor a conjugated mirror.
static_assert(addable<symmetric, symmetric>);
static_assert(addable<symmetric, diagonal>);
static_assert(addable<symmetric, identity>);
static_assert(subtractable<symmetric, identity>);
static_assert(addable<skew, skew>);
static_assert(addable<hermitian, hermitian>);
static_assert(addable<dense, symmetric>);
static_assert(addable<dense, skew>);
static_assert(not addable<symmetric, dense>);
static_assert(not subtractable<symmetric, dense>);
static_assert(not addable<symmetric, skew>);
static_assert(not addable<identity, identity>);
static_assert(not addable<diagonal, symmetric>);
static_assert(multipliable<symmetric, scalar>);
static_assert(multipliable<symmetric, identity>);
static_assert(multipliable<dense, symmetric>);
static_assert(multipliable<identity, identity>);
static_assert(not multipliable<symmetric, symmetric>);
static_assert(multipliable<symmetric, double>);
static_assert(multipliable<skew, double>);
static_assert(not multipliable<identity, double>);
static_assert(not multipliable<hermitian, std::complex<double>>);

//! @test Verifies the compound assignments of structured matrices, and by
//! expressions, compute the values of the assignment of their operations,
//! aliased operands included.
[[maybe_unused]] const auto test{[] -> int {
  // Not a constant expression: every operation below is `constexpr`, and this
  // test would otherwise be evaluated at compile time, and never at run time.
  [[maybe_unused]] const volatile int run_time{0};

  assert(run_time == 0);

  using literals::_m;
  using literals::operator""_o;

  symmetric value{{1., 2.}, //
                  {_m, 3.}};

  static_assert(std::same_as<decltype(value += value), symmetric &>);

  [[maybe_unused]] const auto &returned{value += value};

  assert(&returned == &value);
  assert(value == (symmetric{{2., 4.}, //
                             {_m, 6.}}));

  value += identity{};
  assert(value == (symmetric{{3., 4.}, //
                             {_m, 7.}}));

  value -= diagonal{{1., 0_o}, //
                    {0_o, 2.}};
  assert(value == (symmetric{{2., 4.}, //
                             {_m, 5.}}));

  value *= 0.5;
  assert(value == (symmetric{{1., 2.}, //
                             {_m, 2.5}}));

  value *= scalar{2.};
  assert(value == (symmetric{{2., 4.}, //
                             {_m, 5.}}));

  // An element of the assigned matrix, shared by two positions, as the factor.
  value *= value[1, 0];
  assert(value == (symmetric{{8., 16.}, //
                             {_m, 20.}}));

  dense sum{1., 2., //
            3., 4.};

  sum += value;
  assert(sum == (dense{9., 18., //
                       19., 24.}));

  sum *= symmetric{{0., 1.}, //
                   {_m, 0.}};
  assert(sum == (dense{18., 9., //
                       24., 19.}));

  // Expressions of the assigned matrix, evaluated before it changes.
  dense aliased{1., 2., //
                3., 4.};

  aliased += aliased * aliased;
  assert(aliased == (dense{8., 12., //
                           18., 26.}));

  aliased -= aliased + aliased;
  assert(aliased == (dense{-8., -12., //
                           -18., -26.}));

  aliased *= aliased * 0.5 + identity{};
  assert(aliased == (dense{132., 192., //
                           288., 420.}));

  // A diagonal expression scales the columns.
  aliased *= diagonal{1., 2.} * 0.5;
  assert(aliased == (dense{66., 192., //
                           144., 420.}));

  skew rotation{{0_o, 1.}, //
                {_m, 0_o}};

  rotation -= rotation * 3.;
  assert((rotation[0, 1] == -2. and rotation[1, 0] == 2.));

  return 0;
}()};
} // namespace
} // namespace fcarouge::test
