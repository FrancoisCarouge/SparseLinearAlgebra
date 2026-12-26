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

#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace fcarouge::test {
namespace {
//! @test Verifies a tree of element-wise operations evaluates fused, in one
//! pass, to the bits of its operations evaluated one at a time: of operands of
//! the same pattern, of different patterns storing each position or not, with
//! scalings, negations, products evaluated first, negative zeros, and beyond
//! the terminals a fused evaluation takes.
[[maybe_unused]] const auto test{[] -> int {
  // Not a constant expression: every operation below is `constexpr`, and this
  // test would otherwise be evaluated at compile time, and never at run time.
  [[maybe_unused]] const volatile int run_time{0};

  assert(run_time == 0);

  // Whether two matrices of the same pattern hold the same bits.
  const auto same_bits{
      [](const auto &lhs_value, const auto &rhs_value) -> bool {
        const auto evaluated{[](const auto &value) -> auto {
          if constexpr (requires { value.eval(); }) {
            return value.eval();
          } else {
            return value;
          }
        }};
        // The right one converts to the pattern of the left one.
        const auto lhs{evaluated(lhs_value)};
        const std::remove_cvref_t<decltype(lhs)> rhs{evaluated(rhs_value)};

        const auto lhs_elements{lhs.data()};
        const auto rhs_elements{rhs.data()};

        for (std::size_t i{0}; i < lhs_elements.size(); ++i) {
          if (std::bit_cast<std::uint64_t>(lhs_elements[i]) !=
              std::bit_cast<std::uint64_t>(rhs_elements[i])) {
            return false;
          }
        }

        return true;
      }};

  using literals::operator""_o;
  using dense = sparse_matrix<double, sparse::dense<3, 3>>;
  using band = sparse_matrix<double, sparse::tridiagonal<3>>;
  using diagonal = sparse_matrix<double, sparse::diagonal<3>>;
  using upper = sparse_matrix<double, sparse::upper_triangular<3>>;

  const dense a{{1., -0., 3.},   //
                {4., 5., -6.},   //
                {7., -8., 9.}};  //
  const dense b{{0.5, 0., -0.},  //
                {2., -3., 0.25}, //
                {-1., 1., 2.}};  //
  const band t{{-0., 2., 0_o},   //
               {3., -4., 5.},    //
               {0_o, 6., -0.}};  //
  const diagonal d{-0., 3., -2.};
  const upper u{{1., -0., 2.},    //
                {0_o, 4., -5.},   //
                {0_o, 0_o, -0.}}; //

  static_assert(
      sparse_linear_algebra::internal::is_fused<decltype(a + b - a * 2.)>);

  // Operands of the same pattern: one loop over the stored elements.
  assert(same_bits(dense{a + b - a * 2.},
                   ((a + b).eval() - (a * 2.).eval()).eval()));
  assert(same_bits(dense{-(a - b) / 4.}, (-(a - b).eval()).eval() / 4.));
  assert(same_bits(dense{2. * (b - a) + b},
                   ((2. * (b - a).eval()).eval() + b).eval()));

  // Operands of different patterns: each group of positions its own loop, an
  // operand not storing a position never computed, a right operand alone
  // negated by a subtraction and copied by an addition.
  assert(same_bits(band{t - d + t * 0.5},
                   ((t - d).eval() + (t * 0.5).eval()).eval()));
  assert(same_bits(band{d - t - d}, ((d - t).eval() - d).eval()));
  assert(same_bits(dense{d - (t + u)}, (d - (t + u).eval()).eval()));
  assert(same_bits(
      dense{(u - d) + (t - a) - (d * 3.)},
      (((u - d).eval() + (t - a).eval()).eval() - (d * 3.).eval()).eval()));
  assert(
      same_bits(upper{-(u + d) * 2.}, ((-(u + d).eval()).eval() * 2.).eval()));

  // A product, evaluated first, among the terminals.
  assert(same_bits(dense{t * u + d - a},
                   (((t * u).eval() + d).eval() - a).eval()));
  assert(same_bits(dense{a - (b * t) * 2.},
                   (a - ((b * t).eval() * 2.).eval()).eval()));

  // Beyond the terminals of a fused evaluation: its inner trees are fused.
  static_assert(not sparse_linear_algebra::internal::is_fused<
                decltype(a + a + a + a + a + a + a + a + a)>);

  const dense nine{a + b + a + b + a + b + a + b + a};
  const dense nine_steps{
      ((((((((a + b).eval() + a).eval() + b).eval() + a).eval() + b).eval() + a)
            .eval() +
        b)
           .eval() +
       a)
          .eval()};

  assert(same_bits(nine, nine_steps));

  return 0;
}()};
} // namespace
} // namespace fcarouge::test
