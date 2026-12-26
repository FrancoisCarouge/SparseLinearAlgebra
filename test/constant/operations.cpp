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

#include <array>
#include <cassert>
#include <cstddef>

namespace fcarouge::test {
namespace {
using literals::operator""_c;
using sparse::pattern;
using sparse::shape;

//! @brief The verification of the operations of constants against the same
//! operations of the same values stored, of exact products and sums.
struct against_stored {
  template <typename Type, auto Pattern>
  [[nodiscard]] static auto fill(int seed) -> sparse_matrix<Type, Pattern> {
    sparse_matrix<Type, Pattern> result;
    int value{seed};

    for (Type &element : result.data()) {
      element = static_cast<Type>(value);
      value += 3;
    }

    return result;
  }

  template <auto Pattern, typename Type>
  [[nodiscard]] static auto store(const sparse_matrix<Type, Pattern> &value)
      -> sparse_matrix<Type, sparse::pattern_scaled<Pattern>> {
    return value;
  }

  template <typename Type, auto Pattern> static void verify_unary() {
    const auto value{fill<Type, Pattern>(2)};
    const auto stored{store(value)};

    assert(value == stored);
    assert(stored == value);
    assert(-value == -stored);
    assert(transposed(value) == transposed(stored));
    assert(value * Type{3} == stored * Type{3});
    assert(Type{3} * value == Type{3} * stored);
    assert(value / Type{2} == stored / Type{2});
    assert(matrix_one_norm(value) == matrix_one_norm(stored));
    assert(matrix_inf_norm(value) == matrix_inf_norm(stored));

    for (std::size_t row{0}; row < Pattern.rows; ++row) {
      for (std::size_t column{0}; column < Pattern.columns; ++column) {
        assert((value[row, column] == stored[row, column]));
      }
    }
  }

  template <typename Type, auto Lhs, auto Rhs> static void verify_binary() {
    const auto lhs{fill<Type, Lhs>(2)};
    const auto rhs{fill<Type, Rhs>(5)};

    assert(lhs + rhs == store(lhs) + store(rhs));
    assert(lhs - rhs == store(lhs) - store(rhs));
    assert(lhs * rhs == store(lhs) * store(rhs));
  }

  template <typename Type, auto Lhs, auto... Patterns>
  static void verify_with() {
    verify_unary<Type, Lhs>();
    (verify_binary<Type, Lhs, Patterns>(), ...);
  }

  template <typename Type, auto... Patterns> static void verify() {
    (verify_with<Type, Patterns, Patterns...>(), ...);
  }
};

inline constexpr pattern transition{
    shape<3, 3>,
    {{0, 0, 1_c}, {0, 1}, {0, 2, 2_c}, {1, 1, 1_c}, {1, 2}, {2, 2, 1_c}}};
inline constexpr pattern constants{
    shape<3, 3>, {{0, 0, 2_c}, {0, 2, -1_c}, {1, 1, 0_c}, {2, 0, 4_c}}};

//! @brief A pattern of more listed positions than a fold expression expands.
inline constexpr std::size_t large_size{20};
inline constexpr std::size_t large_count{large_size * large_size};
inline constexpr std::array<sla::listed_constant, large_count> large_values{
    [] -> std::array<sla::listed_constant, large_count> {
      std::array<sla::listed_constant, large_count> values{};

      for (std::size_t i{0}; i < large_count; i += 7) {
        values.at(i) = {.known = true, .value = static_cast<double>(i % 5)};
      }

      return values;
    }()};
inline constexpr pattern<large_size, large_size, large_count, true> large{
    shape<large_size, large_size>, sla::sorted_positions,
    sparse::dense<large_size, large_size>.positions, large_values};

//! @brief A vector pattern of more terms than a fold expression expands.
inline constexpr std::size_t long_size{300};
inline constexpr pattern<long_size, 1, long_size, true> long_vector{
    shape<long_size, 1>, sla::sorted_positions,
    sparse::dense<long_size, 1>.positions, sla::ones<long_size>};

//! @test Verifies a dot product without a common position.
inline constexpr pattern first{shape<2, 1>, {{0, 0, 2_c}}};
inline constexpr pattern second{shape<2, 1>, {{1, 0, 3_c}}};

static_assert(dot(sparse_matrix<double, first>{},
                  sparse_matrix<double, second>{}) == 0.);

//! @test Verifies every pair of patterns, with and without constants.
[[maybe_unused]] const auto test{[] -> int {
  // Not a constant expression: see the other tests.
  [[maybe_unused]] const volatile int run_time{0};

  assert(run_time == 0);

  against_stored::verify<double, transition, constants, sparse::identity<3>,
                         sparse::dense<3, 3>, sparse::zero<3, 3>,
                         sparse::diagonal<3>>();
  against_stored::verify<float, transition, constants, sparse::identity<3>>();
  against_stored::verify<int, transition, constants, sparse::identity<3>>();
  against_stored::verify<double, large, sparse::identity<large_size>>();

  // The division, the dot product, and the Frobenius norm.
  const auto dividend{against_stored::fill<double, sparse::dense<3, 3>>(1)};
  const auto divisor{against_stored::fill<double, transition>(2)};

  assert(dividend / divisor == dividend / against_stored::store(divisor));
  assert(divisor / divisor ==
         against_stored::store(divisor) / against_stored::store(divisor));

  constexpr pattern weights{shape<3, 1>, {{0, 0, 2_c}, {1, 0}, {2, 0, 0.5_c}}};
  const auto weight{against_stored::fill<double, weights>(3)};

  assert(dot(weight, weight) ==
         dot(against_stored::store(weight), against_stored::store(weight)));
  assert(matrix_frob_norm(weight) ==
         matrix_frob_norm(against_stored::store(weight)));

  // An irreducible denominator, eliminated with partial pivoting.
  constexpr pattern irreducible{
      shape<3, 3>, {{0, 1}, {0, 2, 1_c}, {1, 0, 2_c}, {1, 1, 1_c}, {2, 0}}};
  const auto coupled{against_stored::fill<double, irreducible>(5)};

  assert(dividend / coupled == dividend / against_stored::store(coupled));
  assert(divisor / coupled ==
         against_stored::store(divisor) / against_stored::store(coupled));

  // Of more terms and blocks than are expanded.
  const auto big{against_stored::fill<double, large>(1)};
  const sparse_matrix<double, sparse::identity<large_size>> unit;
  const sparse_matrix<double, long_vector> ones;

  assert(matrix_frob_norm(big) == matrix_frob_norm(against_stored::store(big)));
  assert(big / unit == big);
  assert(dot(ones, ones) == static_cast<double>(long_size));

  return 0;
}()};
} // namespace
} // namespace fcarouge::test
