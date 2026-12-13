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

#ifndef FCAROUGE_SPARSE_LINEAR_ALGEBRA_INTERNAL_COMBINE_HPP
#define FCAROUGE_SPARSE_LINEAR_ALGEBRA_INTERNAL_COMBINE_HPP

//! @file
//!
//! @brief The element-wise combination of two matrices of the same shape.

#include "fcarouge/sparse_linear_algebra/internal/constant.hpp"
#include "fcarouge/sparse_linear_algebra/internal/utility.hpp"
#include "fcarouge/sparse_linear_algebra/pattern_algebra.hpp"
#include "fcarouge/sparse_linear_algebra_forward.hpp"

#include <cstddef>
#include <utility>

namespace fcarouge::sparse_linear_algebra::internal {
//! @brief The positions of the union of two patterns, grouped by the patterns
//! storing them.
template <auto Lhs, auto Rhs>
inline constexpr const auto &union_terms{
    stored_terms<Lhs, Rhs, sparse::pattern_union<Lhs, Rhs>>};

//! @brief Combine the elements stored by either matrix of the same shape, into
//! the union of their patterns.
//!
//! @param lhs The left matrix.
//! @param rhs The right matrix, of the same shape.
//! @param both The operation on the elements stored by both matrices.
//! @param rhs_only The operation on the elements stored by the rhs matrix only.
//! An element stored by the lhs matrix only is kept as-is.
template <typename Type, auto Lhs, auto Rhs>
[[nodiscard]] constexpr auto combine(const sparse_matrix<Type, Lhs> &lhs,
                                     const sparse_matrix<Type, Rhs> &rhs,
                                     const auto &both, const auto &rhs_only)
    -> sparse_matrix<Type, sparse::pattern_union<Lhs, Rhs>> {
  sparse_matrix<Type, sparse::pattern_union<Lhs, Rhs>> result;
  const auto lhs_elements{lhs.data()};
  const auto rhs_elements{rhs.data()};
  const auto result_elements{result.data()};

  // The same patterns store the same positions at the same indexes: the
  // combination is a loop over the stored elements, which the compilers
  // vectorize, rather than a walk through a table of indexes.
  if constexpr (Lhs == Rhs) {
    for (std::size_t i{0}; i < Lhs.stored; ++i) {
      result_elements[i] = both(lhs_elements[i], rhs_elements[i]);
    }
  } else {
    constexpr const auto &table{union_terms<Lhs, Rhs>};

    for (const term &element : table.both) {
      result_elements[element.result] =
          both(lhs_elements[element.lhs], rhs_elements[element.rhs]);
    }

    for (const term &element : table.lhs_only) {
      result_elements[element.result] = lhs_elements[element.lhs];
    }

    for (const term &element : table.rhs_only) {
      result_elements[element.result] = rhs_only(rhs_elements[element.rhs]);
    }
  }

  return result;
}

//! @brief The negation of an element: of the one stored by the right term only
//! of a difference, or of a negated matrix.
template <typename Type>
inline constexpr auto negation{
    [](const Type &right) -> Type { return -right; }};

//! @brief The element of a position of the result, from the listed positions of
//! the terms: their stored elements, or their constants, as literal values.
template <std::size_t Lhs, std::size_t Rhs, typename Type>
[[nodiscard]] constexpr auto combine_element(const auto &lhs, const auto &rhs,
                                             const auto &both,
                                             const auto &rhs_only) -> Type {
  if constexpr (Rhs == sparse::absent) {
    static_cast<void>(rhs);
    static_cast<void>(both);
    static_cast<void>(rhs_only);

    return listed_element<Lhs>(lhs);
  } else if constexpr (Lhs == sparse::absent) {
    static_cast<void>(lhs);
    static_cast<void>(both);

    return rhs_only(listed_element<Rhs>(rhs));
  } else {
    static_cast<void>(rhs_only);

    return both(listed_element<Lhs>(lhs), listed_element<Rhs>(rhs));
  }
}

//! @brief Combine two matrices of constants into the stored elements of the
//! result, in a single fold expression.
template <auto Result, typename Type, auto Lhs, auto Rhs,
          std::size_t... Elements>
[[nodiscard]] constexpr auto
combine_fold(const sparse_matrix<Type, Lhs> &lhs,
             const sparse_matrix<Type, Rhs> &rhs, const auto &both,
             const auto &rhs_only, std::index_sequence<Elements...> elements)
    -> sparse_matrix<Type, Result> {
  static_cast<void>(lhs);
  static_cast<void>(rhs);
  static_cast<void>(both);
  static_cast<void>(rhs_only);
  static_cast<void>(elements);

  sparse_matrix<Type, Result> result;

  ((result.data()[Elements] =
        combine_element<projection<Lhs, stored_pattern<Result>>[Elements],
                        projection<Rhs, stored_pattern<Result>>[Elements],
                        Type>(lhs, rhs, both, rhs_only)),
   ...);

  return result;
}

//! @brief Combine two matrices of the same shape, either of constants, into the
//! pattern of the result: as `combine` does the same matrices stored.
template <auto Result, typename Type, auto Lhs, auto Rhs>
[[nodiscard]] constexpr auto combine_listed(const sparse_matrix<Type, Lhs> &lhs,
                                            const sparse_matrix<Type, Rhs> &rhs,
                                            const auto &both,
                                            const auto &rhs_only)
    -> sparse_matrix<Type, Result> {
  if constexpr (Result.stored <= fold_size) {
    return combine_fold<Result>(lhs, rhs, both, rhs_only,
                                std::make_index_sequence<Result.stored>{});
  } else {
    return narrow<Result>(combine(listed(lhs), listed(rhs), both, rhs_only));
  }
}

//! @brief Apply an operation to the listed positions of a matrix of constants,
//! in a single fold expression.
template <auto Result, typename Type, auto Pattern, std::size_t... Elements>
[[nodiscard]] constexpr auto map_fold(const sparse_matrix<Type, Pattern> &value,
                                      const auto &operation,
                                      std::index_sequence<Elements...> elements)
    -> sparse_matrix<Type, Result> {
  static_cast<void>(value);
  static_cast<void>(operation);
  static_cast<void>(elements);

  sparse_matrix<Type, Result> result;

  ((result.data()[Elements] =
        operation(listed_element<stored_indexes<Result>[Elements]>(value))),
   ...);

  return result;
}

//! @brief Apply an operation to each stored element of the result, from the
//! same listed position of a matrix of constants.
template <auto Result, typename Type, auto Pattern>
[[nodiscard]] constexpr auto
map_listed(const sparse_matrix<Type, Pattern> &value, const auto &operation)
    -> sparse_matrix<Type, Result> {
  if constexpr (Result.stored <= fold_size) {
    return map_fold<Result>(value, operation,
                            std::make_index_sequence<Result.stored>{});
  } else {
    sparse_matrix<Type, Result> result{narrow<Result>(listed(value))};

    for (Type &element : result.data()) {
      element = operation(element);
    }

    return result;
  }
}
} // namespace fcarouge::sparse_linear_algebra::internal

#endif // FCAROUGE_SPARSE_LINEAR_ALGEBRA_INTERNAL_COMBINE_HPP
