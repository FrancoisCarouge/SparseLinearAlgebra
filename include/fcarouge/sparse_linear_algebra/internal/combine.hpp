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
//! @brief The element-wise combination of two matrices of the same shape, into
//! a new matrix or in place.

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

//! @brief Combine the elements listed by the rhs matrix into those stored by
//! the lhs matrix, whose pattern lists all of their positions.
//!
//! @details An element listed by the lhs matrix only is neither read nor
//! written: the cost is that of the rhs matrix, whatever the lhs stores. The
//! matrices may be the same one, as each element only depends on those of its
//! own position. A constant of the lhs matrix keeps its value, which the
//! constraints of the compound assignments verify.
//!
//! @param lhs The left matrix, also the result.
//! @param rhs The right matrix, of a narrower, or the same, pattern.
//! @param both The operation on the elements stored by both matrices.
template <typename Type, auto Lhs, auto Rhs>
constexpr void combine_in_place(sparse_matrix<Type, Lhs> &lhs,
                                const sparse_matrix<Type, Rhs> &rhs,
                                const auto &both) {
  constexpr auto rhs_listed{listed_pattern<Rhs>};
  const auto &rhs_stored{listed(rhs)};
  const auto lhs_elements{lhs.data()};
  const auto rhs_elements{rhs_stored.data()};

  if constexpr (Lhs == rhs_listed) {
    for (std::size_t i{0}; i < Lhs.stored; ++i) {
      lhs_elements[i] = both(lhs_elements[i], rhs_elements[i]);
    }
  } else if constexpr (has_constants(Lhs)) {
    constexpr const auto &table{union_terms<stored_pattern<Lhs>, rhs_listed>};

    for (const term &element : table.both) {
      lhs_elements[element.lhs] =
          both(lhs_elements[element.lhs], rhs_elements[element.rhs]);
    }
  } else {
    constexpr const auto &indexes{projection<Lhs, rhs_listed>};

    for (std::size_t i{0}; i < rhs_listed.stored; ++i) {
      lhs_elements[indexes[i]] =
          both(lhs_elements[indexes[i]], rhs_elements[i]);
    }
  }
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

//! @brief Combine the elements listed by either matrix of the same shape, into
//! the pattern of the result.
//!
//! @param lhs The left matrix.
//! @param rhs The right matrix, of the same shape.
//! @param both The operation on the elements listed by both matrices.
//! @param rhs_only The operation on the elements listed by the rhs matrix only.
//! An element listed by the lhs matrix only is kept as-is.
//!
//! @tparam Result The pattern of the result: the union of the patterns, a
//! position of constants only being a constant.
template <auto Result, typename Type, auto Lhs, auto Rhs>
[[nodiscard]] constexpr auto combine(const sparse_matrix<Type, Lhs> &lhs,
                                     const sparse_matrix<Type, Rhs> &rhs,
                                     const auto &both, const auto &rhs_only)
    -> sparse_matrix<Type, Result> {
  if constexpr (is_expanded<stored_size<Result>, Lhs, Rhs>) {
    return combine_fold<Result>(lhs, rhs, both, rhs_only,
                                std::make_index_sequence<Result.stored>{});
  } else if constexpr (has_constants(Lhs) or has_constants(Rhs)) {
    return narrow<Result>(
        combine<
            sparse::pattern_union<listed_pattern<Lhs>, listed_pattern<Rhs>>>(
            listed(lhs), listed(rhs), both, rhs_only));
  } else {
    sparse_matrix<Type, Result> result;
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
}

//! @brief Apply an operation to the listed positions of a matrix of constants,
//! in a single fold expression.
template <typename Type, auto Result, auto Pattern, std::size_t... Elements>
constexpr void map_fold(sparse_matrix<Type, Result> &result,
                        const sparse_matrix<Type, Pattern> &value,
                        const auto &operation,
                        std::index_sequence<Elements...> elements) {
  static_cast<void>(result);
  static_cast<void>(value);
  static_cast<void>(operation);
  static_cast<void>(elements);

  ((result.data()[Elements] =
        operation(listed_element<stored_indexes<Result>[Elements]>(value))),
   ...);
}

//! @brief Apply an operation to each stored element of the result, from the
//! same listed position of a matrix.
//!
//! @details The result is that of the caller, not a returned one: GCC keeps a
//! small matrix in memory, and copies it for each function returning it.
//!
//! @param result The result, whose pattern lists the same positions.
//! @param value The matrix.
//! @param operation The operation on an element, of the element type only: see
//! `sum`.
template <typename Type, auto Result, auto Pattern>
constexpr void map(sparse_matrix<Type, Result> &result,
                   const sparse_matrix<Type, Pattern> &value,
                   const auto &operation) {
  if constexpr (is_expanded<stored_size<Result>, Pattern>) {
    map_fold(result, value, operation,
             std::make_index_sequence<Result.stored>{});
  } else {
    result = narrow<Result>(listed(value));

    for (Type &element : result.data()) {
      element = operation(element);
    }
  }
}
} // namespace fcarouge::sparse_linear_algebra::internal

#endif // FCAROUGE_SPARSE_LINEAR_ALGEBRA_INTERNAL_COMBINE_HPP
