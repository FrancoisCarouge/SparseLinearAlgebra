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
using literals::operator""_c;
using literals::operator""_o;
using sparse::pattern;
using sparse::shape;

template <typename Lhs, typename Rhs>
concept assignable_addition =
    requires(Lhs &lhs, const Rhs &rhs) { lhs += rhs; };

template <typename Lhs, typename Rhs>
concept assignable_subtraction =
    requires(Lhs &lhs, const Rhs &rhs) { lhs -= rhs; };

template <typename Lhs, typename Rhs>
concept assignable_multiplication =
    requires(Lhs &lhs, const Rhs &rhs) { lhs *= rhs; };

inline constexpr pattern transition{shape<2, 2>,
                                    {{0, 0, 1_c}, {0, 1}, {1, 1, 1_c}}};
inline constexpr pattern unknown{shape<2, 2>, {{0, 1}}};
inline constexpr pattern offset{shape<2, 2>, {{0, 0, 0_c}, {0, 1, 4_c}}};
inline constexpr pattern shared{shape<2, 2>, {{0, 0, 1_c}, {0, 1}, {1, 1}}};
inline constexpr pattern corner{shape<2, 2>, {{1, 1}}};

using transition_matrix = sparse_matrix<double, transition>;
using dense_matrix = sparse_matrix<double, sparse::dense<2, 2>>;
using identity_matrix = sparse_matrix<double, sparse::identity<2>>;
using unknown_matrix = sparse_matrix<double, unknown>;
using offset_matrix = sparse_matrix<double, offset>;
using shared_matrix = sparse_matrix<double, shared>;
using corner_matrix = sparse_matrix<double, corner>;

//! @test Verifies a compound assignment of matrices with constants is available
//! exactly where the assignment of its operation is: where no constant of the
//! assigned matrix changes.
static_assert(assignable_addition<dense_matrix, transition_matrix>);
static_assert(assignable_addition<transition_matrix, unknown_matrix>);
static_assert(assignable_addition<transition_matrix, offset_matrix>);
static_assert(assignable_addition<shared_matrix, corner_matrix>);
static_assert(not assignable_addition<transition_matrix, transition_matrix>);
static_assert(not assignable_addition<transition_matrix, corner_matrix>);
static_assert(not assignable_addition<transition_matrix, dense_matrix>);

static_assert(assignable_subtraction<dense_matrix, transition_matrix>);
static_assert(assignable_subtraction<transition_matrix, unknown_matrix>);
static_assert(assignable_subtraction<transition_matrix, offset_matrix>);
static_assert(not assignable_subtraction<transition_matrix, transition_matrix>);
static_assert(not assignable_subtraction<transition_matrix, corner_matrix>);

static_assert(assignable_multiplication<dense_matrix, transition_matrix>);
static_assert(assignable_multiplication<transition_matrix, transition_matrix>);
static_assert(assignable_multiplication<transition_matrix, identity_matrix>);
static_assert(not assignable_multiplication<transition_matrix, corner_matrix>);
static_assert(not assignable_multiplication<transition_matrix, dense_matrix>);

static_assert(assignable_multiplication<dense_matrix, double>);
static_assert(not assignable_multiplication<transition_matrix, double>);

//! @test Verifies the values of the compound assignments of matrices with
//! constants, of either operand, and of the same one.
[[maybe_unused]] const auto test{[] -> int {
  // Not a constant expression: see the other tests.
  [[maybe_unused]] const volatile int run_time{0};

  assert(run_time == 0);

  const transition_matrix step{5.};
  const unknown_matrix term{8.};
  const dense_matrix start{{1., 2.},  //
                           {3., 4.}}; //

  // The constants of the right operand.
  dense_matrix value{start};

  value += step;

  const dense_matrix sum{{2., 7.},  //
                         {3., 5.}}; //

  assert(value == sum);

  value -= step;
  assert(value == start);

  value *= step;

  const dense_matrix product{{1., 7.},   //
                             {3., 19.}}; //

  assert(value == product);

  // The constants of the assigned matrix, which do not change.
  transition_matrix assigned{step};

  assigned += term;
  assert((assigned.at<0, 1>() == 13.));

  assigned -= term;
  assert((assigned.at<0, 1>() == 5.));

  assigned += offset_matrix{};
  assert((assigned.at<0, 1>() == 9.));

  // The operands are the same matrix.
  assigned *= assigned;
  assert((assigned.at<0, 1>() == 18.));

  // A stored element after a constant: its index among the stored elements is
  // not its index among the listed positions.
  shared_matrix after{{1_c, 2.},        //
                      {0_o, 3.}};       //
  const corner_matrix last{{0_o, 0_o},  //
                           {0_o, 16.}}; //

  after += last;
  assert((after.at<0, 1>() == 2.));
  assert((after.at<1, 1>() == 19.));

  after -= last;
  assert((after.at<0, 1>() == 2.));
  assert((after.at<1, 1>() == 3.));

  return 0;
}()};
} // namespace
} // namespace fcarouge::test
