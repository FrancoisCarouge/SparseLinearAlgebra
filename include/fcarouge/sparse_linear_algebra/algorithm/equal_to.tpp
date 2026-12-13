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

#ifndef FCAROUGE_SPARSE_LINEAR_ALGEBRA_ALGORITHM_EQUAL_TO_TPP
#define FCAROUGE_SPARSE_LINEAR_ALGEBRA_ALGORITHM_EQUAL_TO_TPP

#include "fcarouge/sparse_linear_algebra/internal/combine.hpp"
#include "fcarouge/sparse_linear_algebra/internal/constant.hpp"
#include "fcarouge/sparse_linear_algebra/internal/utility.hpp"
#include "fcarouge/sparse_linear_algebra/pattern_algebra.hpp"
#include "fcarouge/sparse_linear_algebra_forward.hpp"

#include <cstddef>
#include <utility>

namespace fcarouge::sparse_linear_algebra::internal {
//! @brief The value of a listed position, or a zero for a structural zero,
//! `absent`.
template <std::size_t Index, typename Type, auto Pattern>
[[nodiscard]] constexpr auto
compared_element(const sparse_matrix<Type, Pattern> &value) -> Type {
  if constexpr (Index == sparse::absent) {
    static_cast<void>(value);

    return Type{};
  } else {
    return listed_element<Index>(value);
  }
}

//! @brief Whether two matrices, either of constants, are equal at each position
//! listed by either.
template <typename Type, auto Lhs, auto Rhs, std::size_t... Elements>
[[nodiscard]] constexpr auto
equal_fold(const sparse_matrix<Type, Lhs> &lhs,
           const sparse_matrix<Type, Rhs> &rhs,
           std::index_sequence<Elements...> elements) -> bool {
  static_cast<void>(elements);

  constexpr const auto &lhs_indexes{
      projection<Lhs, sparse::pattern_union<Lhs, Rhs>>};
  constexpr const auto &rhs_indexes{
      projection<Rhs, sparse::pattern_union<Lhs, Rhs>>};

  return (... and (compared_element<lhs_indexes[Elements]>(lhs) ==
                   compared_element<rhs_indexes[Elements]>(rhs)));
}

//! @brief Whether two matrices are equal at each position listed by either.
template <typename Type, auto Lhs, auto Rhs>
[[nodiscard]] constexpr auto is_equal(const sparse_matrix<Type, Lhs> &lhs,
                                      const sparse_matrix<Type, Rhs> &rhs)
    -> bool {
  constexpr std::size_t count{position_count<sparse::pattern_union<Lhs, Rhs>>};

  if constexpr (is_expanded<count, Lhs, Rhs>) {
    return equal_fold(lhs, rhs, std::make_index_sequence<count>{});
  } else {
    constexpr auto lhs_listed{listed_pattern<Lhs>};
    constexpr auto rhs_listed{listed_pattern<Rhs>};
    const auto &lhs_stored{listed(lhs)};
    const auto &rhs_stored{listed(rhs)};
    const auto lhs_elements{lhs_stored.data()};
    const auto rhs_elements{rhs_stored.data()};

    // The same patterns store the same positions at the same indexes.
    if constexpr (lhs_listed == rhs_listed) {
      for (std::size_t i{0}; i < lhs_listed.stored; ++i) {
        if (not(lhs_elements[i] == rhs_elements[i])) {
          return false;
        }
      }
    } else {
      constexpr const auto &table{union_terms<lhs_listed, rhs_listed>};

      for (const term &element : table.both) {
        if (not(lhs_elements[element.lhs] == rhs_elements[element.rhs])) {
          return false;
        }
      }

      for (const term &element : table.lhs_only) {
        if (not(lhs_elements[element.lhs] == Type{})) {
          return false;
        }
      }

      for (const term &element : table.rhs_only) {
        if (not(Type{} == rhs_elements[element.rhs])) {
          return false;
        }
      }
    }

    return true;
  }
}
} // namespace fcarouge::sparse_linear_algebra::internal

namespace fcarouge {
//! @brief Element-wise equality of two matrices of the same shape, of any
//! patterns.
//!
//! @details Compares values, not patterns: a structural zero equals a stored
//! zero, and a constant the same stored value.
//!
//! @complexity Linear in the count of stored elements of the union of the
//! patterns, `O(nnz(lhs) + nnz(rhs))`. Constant space, `O(1)`. At compile time,
//! linear in the counts of stored elements of both operands,
//! `O(nnz(lhs) + nnz(rhs))`.
template <typename Type, sparsity_pattern auto Lhs, sparsity_pattern auto Rhs>
  requires(Lhs.rows == Rhs.rows and Lhs.columns == Rhs.columns)
[[nodiscard]] constexpr auto operator==(const sparse_matrix<Type, Lhs> &lhs,
                                        const sparse_matrix<Type, Rhs> &rhs)
    -> bool {
  return sla::is_equal(lhs, rhs);
}
} // namespace fcarouge

#endif // FCAROUGE_SPARSE_LINEAR_ALGEBRA_ALGORITHM_EQUAL_TO_TPP
