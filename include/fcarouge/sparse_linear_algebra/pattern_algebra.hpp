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

#ifndef FCAROUGE_SPARSE_LINEAR_ALGEBRA_PATTERN_ALGEBRA_HPP
#define FCAROUGE_SPARSE_LINEAR_ALGEBRA_PATTERN_ALGEBRA_HPP

//! @file
//!
//! @brief The pattern algebra: the compile-time computations the operations
//! derive the patterns of their results with.

#include "fcarouge/sparse_linear_algebra/internal/constant.hpp"
#include "fcarouge/sparse_linear_algebra/internal/utility.hpp"
#include "fcarouge/sparse_linear_algebra/pattern.hpp"
#include "fcarouge/sparse_linear_algebra_forward.hpp"

#include <cstddef>
#include <type_traits>

namespace fcarouge::sparse {
//! @name Pattern Algebra
//! @{

//! @brief The positions listed by either pattern of the same shape, each a
//! stored element: the pattern of a sum or a difference without a constant.
//!
//! @complexity Linear in the counts of stored elements of both patterns,
//! `O(nnz(Lhs) + nnz(Rhs))`, at compile time. Space linear in them,
//! `O(nnz(Lhs) + nnz(Rhs))`.
template <sparsity_pattern auto Lhs, sparsity_pattern auto Rhs>
  requires(Lhs.rows == Rhs.rows and Lhs.columns == Rhs.columns)
inline constexpr auto pattern_union{
    sla::to_pattern<Lhs.rows, Lhs.columns,
                    sla::merge_positions<Lhs, Rhs, true>()>()};

//! @brief The positions listed by both patterns of the same shape, each a
//! stored element.
//!
//! @complexity Linear in the counts of stored elements of both patterns,
//! `O(nnz(Lhs) + nnz(Rhs))`, at compile time. Space linear in them,
//! `O(nnz(Lhs) + nnz(Rhs))`.
template <sparsity_pattern auto Lhs, sparsity_pattern auto Rhs>
  requires(Lhs.rows == Rhs.rows and Lhs.columns == Rhs.columns)
inline constexpr auto pattern_intersection{
    sla::to_pattern<Lhs.rows, Lhs.columns,
                    sla::merge_positions<Lhs, Rhs, false>()>()};

//! @brief The transposed pattern, its constants included.
//!
//! @complexity Linear in the counts of stored elements and of columns,
//! `O(nnz + c)`, at compile time. Space linear in them, `O(nnz + c)`.
template <sparsity_pattern auto Pattern>
inline constexpr auto pattern_transpose{[] {
  constexpr auto result{sla::to_pattern<Pattern.columns, Pattern.rows,
                                        sla::transpose_positions<Pattern>()>()};

  if constexpr (sla::has_constants(Pattern)) {
    return pattern<Pattern.columns, Pattern.rows, sla::position_count<Pattern>,
                   true>{shape<Pattern.columns, Pattern.rows>,
                         sla::sorted_positions, result.positions,
                         sla::transpose_constants<Pattern>};
  } else {
    return result;
  }
}()};

//! @brief The pattern of the sum of two matrices of the same shape: the union
//! of the patterns, a constant where no operand stores an element.
//!
//! @details The sum of two constants is the constant the element type rounds it
//! to, which is why the pattern of constants depends on it: without an element
//! type, the sum of patterns with constants does not compile. A sum of zero is
//! a constant of zero, not a structural zero.
//!
//! @tparam Type The element type of the matrices, needed with a constant only.
//!
//! @complexity Linear in the counts of listed positions of both patterns,
//! `O(nnz(Lhs) + nnz(Rhs))`, at compile time. Space linear in them,
//! `O(nnz(Lhs) + nnz(Rhs))`.
template <sparsity_pattern auto Lhs, sparsity_pattern auto Rhs,
          typename Type = void>
  requires(Lhs.rows == Rhs.rows and Lhs.columns == Rhs.columns and
           sla::is_foldable<Type>(Lhs, Rhs))
inline constexpr auto pattern_sum{[] {
  if constexpr (sla::has_constants(Lhs) or sla::has_constants(Rhs)) {
    return sla::fold_constants<
        pattern_union<sla::stored_pattern<Lhs>, sla::stored_pattern<Rhs>>>([] {
      return sla::constants_beside<Type, Lhs, Rhs>() +
             sla::constants_beside<Type, Rhs, Lhs>();
    });
  } else {
    return pattern_union<Lhs, Rhs>;
  }
}()};

//! @brief The pattern of the difference of two matrices of the same shape: as
//! that of their sum, `pattern_sum`.
//!
//! @tparam Type The element type of the matrices, needed with a constant only.
//!
//! @complexity Linear in the counts of listed positions of both patterns,
//! `O(nnz(Lhs) + nnz(Rhs))`, at compile time. Space linear in them,
//! `O(nnz(Lhs) + nnz(Rhs))`.
template <sparsity_pattern auto Lhs, sparsity_pattern auto Rhs,
          typename Type = void>
  requires(Lhs.rows == Rhs.rows and Lhs.columns == Rhs.columns and
           sla::is_foldable<Type>(Lhs, Rhs))
inline constexpr auto pattern_difference{[] {
  if constexpr (sla::has_constants(Lhs) or sla::has_constants(Rhs)) {
    return sla::fold_constants<
        pattern_union<sla::stored_pattern<Lhs>, sla::stored_pattern<Rhs>>>([] {
      return sla::constants_beside<Type, Lhs, Rhs>() -
             sla::constants_beside<Type, Rhs, Lhs>();
    });
  } else {
    return pattern_union<Lhs, Rhs>;
  }
}()};

//! @brief The pattern of a negated matrix: the same, its constants negated.
//!
//! @tparam Type The element type of the matrix, needed with a constant only:
//! the negation of a zero is a negative zero, or a zero of an integer type.
//!
//! @complexity Linear in the count of listed positions, `O(nnz)`, at compile
//! time. Space linear in it, `O(nnz)`.
template <sparsity_pattern auto Pattern, typename Type = void>
  requires(sla::is_foldable<Type>(Pattern))
inline constexpr auto pattern_negation{[] {
  if constexpr (sla::has_constants(Pattern)) {
    return sla::fold_constants<sla::stored_pattern<Pattern>>(
        [] { return -sla::constants_of<Type, Pattern>(); });
  } else {
    return Pattern;
  }
}()};

//! @brief The pattern of a matrix scaled, or divided, by a run-time scalar: the
//! same positions, its constants becoming stored elements.
//!
//! @complexity Linear in the count of listed positions, `O(nnz)`, at compile
//! time. Space linear in it, `O(nnz)`.
template <sparsity_pattern auto Pattern>
inline constexpr auto pattern_scaled{sla::listed_pattern<Pattern>};

//! @brief The count of elementary products of a matrix product.
//!
//! @details The count of the scalar multiplications, not of the stored
//! positions of the result: several products may reach one position.
//!
//! @complexity Linear in the count of stored elements of `Lhs`, and in the
//! count of rows of `Rhs` times the logarithm of its count of stored elements,
//! `O(nnz(Lhs) + k log nnz(Rhs))`, at compile time. Space linear in the count
//! of rows of `Rhs`, `O(k)`.
template <sparsity_pattern auto Lhs, sparsity_pattern auto Rhs>
  requires(Lhs.columns == Rhs.rows)
inline constexpr std::size_t product_term_count{sla::term_count<Lhs, Rhs>};

//! @brief The structural pattern of a matrix product.
//!
//! @details A position is stored whenever a term reaches it, even if the values
//! of the terms may cancel each other out at run time. A position whose terms
//! are all products of constants is a constant, the value the element type
//! rounds it to: without an element type, the product of patterns with
//! constants does not compile. Constants that cancel each other out are a
//! constant of zero, not a structural zero.
//!
//! @tparam Type The element type of the matrices, needed with a constant only.
//!
//! @complexity Linear in the count of positions of the result's shape, and in
//! the count of stored elements of `Lhs` times the count of 64-bit words of a
//! row of the result, `O(rc + nnz(Lhs) ⌈c / 64⌉)`, at compile time. Space of a
//! bit per position of the result's shape and of `Rhs`, `O(rc + kc)`. With a
//! constant, linear in the count of elementary products too.
template <sparsity_pattern auto Lhs, sparsity_pattern auto Rhs,
          typename Type = void>
  requires(Lhs.columns == Rhs.rows and sla::is_foldable<Type>(Lhs, Rhs))
inline constexpr auto pattern_product{[] {
  if constexpr (sla::has_constants(Lhs) or sla::has_constants(Rhs)) {
    return sla::fold_constants<sla::reached_product<Lhs, Rhs>>(
        [] { return sla::product_of_constants<Type, Lhs, Rhs>(); });
  } else if constexpr (not std::is_void_v<Type>) {
    // Without a constant, the pattern of any element type is the same: it is
    // not computed again for each.
    return pattern_product<Lhs, Rhs>;
  } else {
    return sla::to_pattern<Lhs.rows, Rhs.columns,
                           sla::product_positions<Lhs, Rhs>()>();
  }
}()};

//! @brief The structural rank of a pattern: the largest count of its positions
//! no two of which share a row or a column.
//!
//! @details The rank of a matrix is at most the structural rank of its
//! pattern, and equal to it for almost every value of its stored elements. A
//! square matrix of a pattern of a structural rank below its size is singular,
//! whatever the values of its stored elements.
//!
//! @complexity In the worst case, the count of rows times the counts of stored
//! elements and of columns, `O(r(nnz + c))`, an augmenting path search per row,
//! at compile time. In the best case, of a pattern storing its diagonal, the
//! count of rows times the logarithm of the count of stored elements,
//! `O(r log nnz)`. Space linear in the counts of rows and of columns,
//! `O(r + c)`.
template <sparsity_pattern auto Pattern>
inline constexpr std::size_t structural_rank{
    sla::maximum_matching<Pattern>().size};

//! @brief The structural pattern of a matrix division, the quotient `x` of
//! `x * rhs = lhs`, by a square denominator of full structural rank.
//!
//! @details A position is stored whenever the solution reaches it from a stored
//! element of the numerator: a diagonal denominator keeps the numerator's
//! pattern, a triangular one closes it along its substitution, and an
//! irreducible diagonal block of the denominator's block triangular form fills
//! every row of the numerator it reaches. A position is stored even if its
//! value cancels out at run time, or if it is computed from constants only.
//!
//! @complexity In the worst case, the count of columns of `Rhs` times its
//! counts of stored elements and of columns, `O(c(nnz(Rhs) + c))`, for its
//! structural rank, plus the count of rows of `Lhs` times the counts of stored
//! elements and of columns of `Rhs`, `O(r(nnz(Rhs) + c))`, for the reach of its
//! blocks, at compile time. Space of a flag per position of the quotient,
//! `O(rc)`.
template <sparsity_pattern auto Lhs, sparsity_pattern auto Rhs>
  requires(Rhs.rows == Rhs.columns and Lhs.columns == Rhs.rows and
           structural_rank<Rhs> == Rhs.rows)
inline constexpr auto pattern_quotient{
    sla::to_pattern<Lhs.rows, Rhs.columns,
                    sla::quotient_positions<Lhs, Rhs>()>()};

//! @brief Whether a pattern stores every position of another, of the same
//! shape.
//!
//! @complexity Linear in the counts of stored elements of both patterns,
//! `O(nnz(Inner) + nnz(Outer))`, constant for patterns of different shapes,
//! `O(1)`, at compile time. Constant space, `O(1)`.
template <sparsity_pattern auto Inner, sparsity_pattern auto Outer>
inline constexpr bool is_subset_of{[] -> bool {
  if constexpr (Inner.rows != Outer.rows or Inner.columns != Outer.columns) {
    return false;
  } else {
    return sla::lists_positions<Outer, Inner>;
  }
}()};

//! @brief Whether a pattern is square and stores the transposed position of
//! each of its positions.
//!
//! @details A symmetric matrix has a structurally symmetric pattern, but a
//! structurally symmetric pattern does not make its matrix symmetric: the
//! values of the stored elements are not constrained. A rectangular pattern is
//! not structurally symmetric.
//!
//! @complexity Linear in the counts of stored elements and of columns,
//! `O(nnz + c)`, at compile time. Space linear in them, `O(nnz + c)`.
template <sparsity_pattern auto Pattern>
inline constexpr bool is_structurally_symmetric{sla::lists_transposed<Pattern>};

//! @brief The structural pattern of the Cholesky factor `L` of a symmetric
//! positive definite matrix `A = L * transposed(L)`, from the pattern of `A`.
//!
//! @details The factor is lower triangular. It stores the diagonal, the
//! positions of the lower triangle of the pattern, and the positions the
//! elimination fills in. The factor `L` of `A = L * D * transposed(L)`, of a
//! diagonal `D`, has the same pattern. A position is stored even if its value
//! cancels out at run time. The factorization of a positive definite matrix
//! does not pivot: unlike that of a division, the pattern of the factor does
//! not depend on the values of the matrix.
//!
//! The pattern is structurally symmetric and stores its diagonal: a positive
//! definite matrix is symmetric and has a positive diagonal, which a structural
//! zero can never hold.
//!
//! @note The rows and the columns keep the order of the pattern: no
//! permutation reduces the fill-in, so the order of the rows and the columns
//! decides it. The same pattern factors without fill-in when its densest rows
//! and columns come last, and fills the whole lower triangle when they come
//! first.
//!
//! @complexity Quadratic in the count of rows, `O(r²)`, of the scan of the
//! lower triangle, the climbs of the elimination tree being linear in the count
//! of stored elements of the factor, `O(nnz(L))`, at compile time. Space of a
//! bit per position, `O(r²)`.
template <sparsity_pattern auto Pattern>
  requires(is_structurally_symmetric<Pattern> and
           is_subset_of<diagonal<Pattern.rows>, Pattern>)
inline constexpr auto pattern_cholesky{
    sla::to_pattern<Pattern.rows, Pattern.columns,
                    sla::cholesky_positions<Pattern>()>()};

//! @}
} // namespace fcarouge::sparse

namespace fcarouge::sparse_linear_algebra::internal {
//! @brief The pattern two matrices convert to: theirs when it is the same, and
//! otherwise the union of their positions, each a stored element.
template <auto Lhs, auto Rhs>
inline constexpr auto common_pattern{[] {
  if constexpr (Lhs == Rhs) {
    return Lhs;
  } else {
    return sparse::pattern_union<Lhs, Rhs>;
  }
}()};
} // namespace fcarouge::sparse_linear_algebra::internal

#endif // FCAROUGE_SPARSE_LINEAR_ALGEBRA_PATTERN_ALGEBRA_HPP
