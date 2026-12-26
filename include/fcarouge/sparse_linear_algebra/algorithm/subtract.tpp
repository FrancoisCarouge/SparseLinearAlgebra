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

#ifndef FCAROUGE_SPARSE_LINEAR_ALGEBRA_ALGORITHM_SUBTRACT_TPP
#define FCAROUGE_SPARSE_LINEAR_ALGEBRA_ALGORITHM_SUBTRACT_TPP

#include "fcarouge/sparse_linear_algebra/internal/combine.hpp"
#include "fcarouge/sparse_linear_algebra/internal/expression.hpp"
#include "fcarouge/sparse_linear_algebra/internal/structure.hpp"
#include "fcarouge/sparse_linear_algebra/internal/utility.hpp"
#include "fcarouge/sparse_linear_algebra/pattern_algebra.hpp"
#include "fcarouge/sparse_linear_algebra_forward.hpp"

namespace fcarouge::sparse_linear_algebra::internal {
//! @brief The difference of the elements stored by both terms.
//!
//! @note The element operations are variable templates of the element type
//! only, not lambdas of the operator: those would be instantiated for every
//! pair of patterns, and never called for a pair without a common position, or
//! without a position stored by the right term only.
template <typename Type>
inline constexpr auto difference{
    [](const Type &left, const Type &right) -> Type { return left - right; }};

//! @brief The element stored by the right term only, negated.
template <typename Type>
inline constexpr auto negated{[](const Type &right) -> Type { return -right; }};
} // namespace fcarouge::sparse_linear_algebra::internal

namespace fcarouge::sparse_linear_algebra::internal {
//! @brief The operation of a subtraction: the difference of two matrices of
//! the same shape.
struct subtraction {
  //! @brief The structure of the result.
  template <auto Lhs, auto Rhs>
  static constexpr auto structure{sparse::pattern_difference<Lhs, Rhs>};

  //! @brief The element of a position both operands store.
  template <typename Type>
  [[nodiscard]] static constexpr auto apply(const Type &lhs, const Type &rhs)
      -> Type {
    return lhs - rhs;
  }

  //! @brief The element of a position the right operand only stores,
  //! negated.
  template <typename Type>
  [[nodiscard]] static constexpr auto apply_rhs_only(const Type &rhs) -> Type {
    return -rhs;
  }

  //! @brief Evaluate the operation of two matrices.
  template <typename Type, auto Lhs, auto Rhs>
  [[nodiscard]] static constexpr auto
  operator()(const sparse_matrix<Type, Lhs> &lhs,
             const sparse_matrix<Type, Rhs> &rhs)
      -> sparse_matrix<Type, sparse::pattern_difference<Lhs, Rhs>> {
    if constexpr (is_plain<Lhs> and is_plain<Rhs>) {
      return combine(lhs, rhs, difference<Type>, negated<Type>);
    } else {
      return evaluate_combine<sparse::pattern_difference<Lhs, Rhs>, true>(lhs,
                                                                          rhs);
    }
  }
};
} // namespace fcarouge::sparse_linear_algebra::internal

namespace fcarouge {
//! @brief Subtraction of two matrices of the same shape, of any patterns.
//!
//! @details The result stores the union of the terms' patterns. An element
//! stored by both terms costs one subtraction, an element stored by the left
//! term only is copied, an element stored by the right term only is negated.
//! Of terms with structural constants or shared elements, the result is of
//! their structure, `pattern_difference`, computed from the values of their
//! positions.
//!
//! @complexity Linear in the count of stored elements of the result,
//! `O(nnz(result))`. Constant space, `O(1)`. At compile time, of terms of
//! stored elements of their own, linear in the counts of stored elements of
//! both terms, `O(nnz(lhs) + nnz(rhs))`.
//!
//! @return The expression of the operation, `sparse_expression`, evaluated
//! when a matrix is made of it.
template <typename Lhs, typename Rhs>
  requires sla::same_shape<Lhs, Rhs>
[[nodiscard]] constexpr auto operator-(const Lhs &lhs, const Rhs &rhs)
    -> sparse_expression<sla::subtraction, Lhs, Rhs> {
  return sparse_expression<sla::subtraction, Lhs, Rhs>{{}, lhs, rhs};
}

//! @brief Subtraction assignment of a matrix, or of an expression evaluated
//! first, of the same shape, whose difference the pattern of the assigned
//! matrix represents.
//!
//! @details Computes the values of `lhs = lhs - rhs`, in place: an element
//! stored by both terms costs one subtraction, an element stored by the
//! assigned matrix only is left untouched. The pattern of a matrix is part of
//! its type and cannot widen: a term storing a position the assigned matrix
//! does not store does not compile, as the element would be lost. Of terms with
//! structural constants or shared elements, the difference is computed apart,
//! then assigned, and compiles where that assignment does: a symmetric matrix
//! takes a symmetric term. The terms may be the same matrix, and an expression
//! may refer to the assigned matrix.
//!
//! @return The assigned matrix.
//!
//! @complexity Linear in the count of stored elements of the right term,
//! `O(nnz(rhs))`. Constant space, `O(1)`. At compile time, linear in the counts
//! of stored elements of both terms, `O(nnz(lhs) + nnz(rhs))`.
template <typename Type, sparsity_pattern auto Lhs, typename Rhs>
  requires(sla::same_shape<sparse_matrix<Type, Lhs>, Rhs> and
           sla::holds_difference<Lhs, Rhs::structure>)
constexpr auto operator-=(sparse_matrix<Type, Lhs> &lhs, const Rhs &rhs)
    -> sparse_matrix<Type, Lhs> & {
  if constexpr (sla::is_plain<Lhs> and sla::is_plain<Rhs::structure>) {
    sla::combine_in_place(lhs, sla::materialize(rhs), sla::difference<Type>);
  } else {
    lhs = lhs - rhs;
  }

  return lhs;
}
} // namespace fcarouge

#endif // FCAROUGE_SPARSE_LINEAR_ALGEBRA_ALGORITHM_SUBTRACT_TPP
