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

#ifndef FCAROUGE_SPARSE_LINEAR_ALGEBRA_ALGORITHM_TRANSPOSED_TPP
#define FCAROUGE_SPARSE_LINEAR_ALGEBRA_ALGORITHM_TRANSPOSED_TPP

#include "fcarouge/sparse_linear_algebra/internal/expression.hpp"
#include "fcarouge/sparse_linear_algebra/internal/utility.hpp"
#include "fcarouge/sparse_linear_algebra/pattern_algebra.hpp"
#include "fcarouge/sparse_linear_algebra_forward.hpp"

#include <array>
#include <cstddef>
#include <utility>

namespace fcarouge {
namespace sparse_linear_algebra::internal {
//! @brief For each stored element of the transposed pattern, the index of its
//! mirrored stored element.
template <auto Pattern>
inline constexpr auto transpose_indexes{[] {
  std::array<std::size_t, position_count<Pattern>> result{};

  for (std::size_t i{0}; i < position_count<Pattern>; ++i) {
    result[transpose_places<Pattern>[i]] = i;
  }

  return result;
}()};

//! @brief The transposed matrix, each copy of a stored element an expression of
//! compile-time indexes, in a single fold expression.
//!
//! @details A loop over the stored elements, through their views, is neither
//! unrolled by GCC at `-O2`, nor is the zero-initialization of its result
//! removed: a small transposition is then several times slower. The expanded
//! copies are folded into a few register moves by every compiler.
template <auto Pattern, typename Type, std::size_t... Elements>
[[nodiscard]] constexpr auto
transpose_fold(const sparse_matrix<Type, Pattern> &value,
               std::index_sequence<Elements...> elements)
    -> sparse_matrix<Type, sparse::pattern_transpose<Pattern>> {
  static_cast<void>(elements);

  constexpr const auto &indexes{transpose_indexes<Pattern>};
  sparse_matrix<Type, sparse::pattern_transpose<Pattern>> result;
  const auto value_elements{value.data()};
  const auto result_elements{result.data()};

  ((result_elements[Elements] = value_elements[indexes[Elements]]), ...);

  return result;
}
} // namespace sparse_linear_algebra::internal

//! @brief The transposed matrix, of the transposed pattern.
//!
//! @details Returns a matrix, by value, rather than a view.
//!
//! @see std::linalg::transposed
//!
//! @complexity Linear in the count of stored elements, `O(nnz)`. Constant
//! space, `O(1)`. At compile time, that of its pattern,
//! `sparse::pattern_transpose`, `O(nnz + c)`.
template <typename Type, sparsity_pattern auto Pattern>
[[nodiscard]] constexpr auto
transposed(const sparse_matrix<Type, Pattern> &value)
    -> sparse_matrix<Type, sparse::pattern_transpose<Pattern>> {
  if constexpr (not sla::is_plain<Pattern>) {
    return sla::evaluate_unary<sparse::pattern_transpose<Pattern>, true,
                               sla::unary::copy>(value, {});
  } else if constexpr (sla::position_count<Pattern> <= sla::fold_size) {
    // A small transposition expands its copies at compile time, in a single
    // fold expression, within Clang's expression nesting limit; a larger one
    // loops.
    return sla::transpose_fold<Pattern>(
        value, std::make_index_sequence<sla::position_count<Pattern>>{});
  } else {
    sparse_matrix<Type, sparse::pattern_transpose<Pattern>> result;
    const auto value_elements{value.data()};
    const auto result_elements{result.data()};

    // Without a structural zero, the storage is row-major: the transposition
    // is the arithmetic of the indexes, in the order of the stored elements of
    // the result, rather than a walk through a table of indexes.
    if constexpr (sla::is_dense<Pattern>) {
      for (std::size_t column{0}; column < Pattern.columns; ++column) {
        for (std::size_t row{0}; row < Pattern.rows; ++row) {
          result_elements[(column * Pattern.rows) + row] =
              value_elements[(row * Pattern.columns) + column];
        }
      }
    } else {
      constexpr const auto &indexes{sla::transpose_indexes<Pattern>};

      for (std::size_t i{0}; i < Pattern.stored; ++i) {
        result_elements[i] = value_elements[indexes[i]];
      }
    }

    return result;
  }
}

//! @brief Transposition of an expression, evaluated first.
//!
//! @complexity That of the evaluation, then linear in the count of stored
//! elements, `O(nnz)`. Constant space beyond the evaluation, `O(1)`.
template <typename Value>
  requires sla::is_expression<Value>
[[nodiscard]] constexpr auto transposed(const Value &value)
    -> sparse_matrix<sla::element_t<Value>,
                     sparse::pattern_transpose<Value::structure>> {
  return transposed(value.eval());
}
} // namespace fcarouge

#endif // FCAROUGE_SPARSE_LINEAR_ALGEBRA_ALGORITHM_TRANSPOSED_TPP
