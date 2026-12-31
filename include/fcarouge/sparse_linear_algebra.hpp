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

#ifndef FCAROUGE_SPARSE_LINEAR_ALGEBRA_HPP
#define FCAROUGE_SPARSE_LINEAR_ALGEBRA_HPP

//! @file
//!
//! @brief Compile-time sparsity pattern linear algebra.
//!
//! @details The positions of the stored elements are part of the matrix type.
//! Every other element is a structural zero: it occupies no memory and costs no
//! operation. Each operation computes the pattern of its result, and the exact
//! arithmetic terms it needs, at compile time. There is no memory allocation,
//! no exception, no input-output, and every operation is `constexpr`. A pattern
//! without a structural zero behaves as any dense storage.
//!
//! A pattern may also list constants: elements without memory either, whose
//! values are known at compile time. No operation takes a matrix with constants
//! yet.
//!
//! @note Freestanding compatible. The formatting support requires a hosted
//! implementation.
//!
//! @note A structural zero stays an exact zero: no term exists for it. Unlike
//! a dense computation, a non-finite operand does not propagate through it, for
//! example `0 * infinity` is never computed, and is not a not-a-number value.

#include "sparse_linear_algebra/internal/pattern.hpp"
#include "sparse_linear_algebra_forward.hpp"

#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>

#if __STDC_HOSTED__
#include <format>
#endif

namespace fcarouge::sparse {
//! @name Patterns
//! @{

//! @brief The shape of a matrix, the tag type of `shape`.
//!
//! @tparam Rows The count of rows of the matrix.
//! @tparam Columns The count of columns of the matrix.
template <std::size_t Rows, std::size_t Columns> struct shape_tag {
  //! @brief Construct the tag.
  explicit shape_tag() = default;
};

//! @brief The shape of a matrix, the first argument of the construction of a
//! pattern, from which its counts of rows and columns are deduced.
template <std::size_t Rows, std::size_t Columns>
inline constexpr shape_tag<Rows, Columns> shape{};

//! @brief The index of a position a pattern does not store.
inline constexpr std::size_t absent{std::numeric_limits<std::size_t>::max()};

//! @brief The row and column of a stored element.
struct position {
  //! @brief The row of the element.
  std::size_t row{0};

  //! @brief The column of the element.
  std::size_t column{0};

  //! @brief The origin position.
  //!
  //! @complexity Constant time and space, `O(1)`.
  constexpr position() = default;

  //! @brief The position of the given row and column.
  //!
  //! @complexity Constant time and space, `O(1)`.
  constexpr position(std::size_t row_index, std::size_t column_index)
      : row{row_index}, column{column_index} {}

  //! @brief Whether two positions are the same.
  //!
  //! @complexity Constant time and space, `O(1)`.
  [[nodiscard]] friend constexpr auto operator==(const position &lhs,
                                                 const position &rhs)
      -> bool = default;

  //! @brief The row-major order.
  //!
  //! @complexity Constant time and space, `O(1)`.
  [[nodiscard]] friend constexpr auto operator<(const position &lhs,
                                                const position &rhs) -> bool {
    return lhs.row < rhs.row || (lhs.row == rhs.row && lhs.column < rhs.column);
  }
};

//! @brief A constant of a matrix, `{row, column, 1_c}`: an element without
//! memory, whose value is known at compile time.
struct constant {
  //! @brief The row of the constant.
  std::size_t row{0};

  //! @brief The column of the constant.
  std::size_t column{0};

  //! @brief The value of the constant.
  double value{0.};

  //! @brief The unused constant of a pattern without any.
  //!
  //! @complexity Constant time and space, `O(1)`.
  consteval constant() = default;

  //! @brief The constant of the given row, column, and literal.
  //!
  //! @complexity Constant time and space, `O(1)`.
  template <double Value>
  consteval constant(std::size_t row_index, std::size_t column_index,
                     [[maybe_unused]] sla::constant_value<Value> literal)
      : row{row_index}, column{column_index}, value{Value} {}

  //! @brief Whether two constants are the same, of the same representation, as
  //! two template arguments are: the zeros of either sign are not.
  //!
  //! @complexity Constant time and space, `O(1)`.
  [[nodiscard]] friend constexpr auto operator==(const constant &lhs,
                                                 const constant &rhs) -> bool {
    return lhs.row == rhs.row and lhs.column == rhs.column and
           std::bit_cast<std::uint64_t>(lhs.value) ==
               std::bit_cast<std::uint64_t>(rhs.value);
  }
};

//! @brief The positions of the stored elements of a matrix, and its constants.
//!
//! @details A structural type, usable as a template argument, of strictly
//! ascending row-major positions: two equal patterns are one and the same type
//! of matrix, and a stored element's index is its rank among the positions.
//! Its constructors establish that order, from listed positions or from a
//! predicate, and the class template arguments are deduced from them:
//! `pattern{shape<2, 3>, {{0, 2}, {1, 0}}}`. The constants are a list of their
//! own, after the stored positions:
//! `pattern{shape<2, 2>, {{0, 1}}, {{0, 0, 1_c}, {1, 1, 1_c}}}`.
//!
//! @tparam Rows The count of rows of the matrix.
//! @tparam Columns The count of columns of the matrix.
//! @tparam Count The count of stored elements of the matrix.
//! @tparam Constants The count of constants of the matrix, none by default.
template <std::size_t Rows, std::size_t Columns, std::size_t Count,
          std::size_t Constants>
struct pattern {
  //! @brief The count of rows of the matrix.
  std::size_t rows{Rows};

  //! @brief The count of columns of the matrix.
  std::size_t columns{Columns};

  //! @brief The count of stored elements of the matrix: its values in memory.
  std::size_t stored{Count};

  //! @brief The count of constants of the matrix, a constant zero, `0_c`,
  //! included.
  std::size_t constants{Constants};

  //! @brief The count of structural zeros of the matrix: its positions neither
  //! stored nor constant. `stored + constants + zeros` is `rows * columns`.
  std::size_t zeros{(Rows * Columns) - Count - Constants};

  //! @brief The stored positions, in row-major order.
  //!
  //! @details One unused position when none is stored: not every standard
  //! library's empty array is a structural type.
  std::array<position, (Count > 0 ? Count : 1)> positions{};

  //! @brief The constants, in row-major order.
  //!
  //! @details One unused constant when the pattern has none, as for the
  //! positions.
  std::array<constant, (Constants > 0 ? Constants : 1)> constant_values{};

  //! @brief The pattern without any stored position.
  //!
  //! @param dimensions The shape of the matrix.
  //!
  //! @complexity Constant time and space, `O(1)`.
  consteval explicit pattern(shape_tag<Rows, Columns> dimensions)
    requires(Count == 0 and Constants == 0);

  //! @brief The pattern of the given positions, in any order.
  //!
  //! @details A position out of the matrix, or a duplicate position, does not
  //! compile.
  //!
  //! @param dimensions The shape of the matrix.
  //! @param listed The stored positions, in any order.
  //!
  //! @tparam Size The count of the given positions, a template parameter of
  //! its own: an array of no position is not a type.
  //!
  //! @complexity Quadratic in the count of stored elements in the worst case,
  //! `O(nnz²)`, of positions given in descending order, linear in the best
  //! case, `O(nnz)`, of positions given in row-major order. Constant space
  //! beyond the pattern, `O(1)`.
  template <std::size_t Size>
    requires(Size == Count and Constants == 0)
  consteval pattern(shape_tag<Rows, Columns> dimensions,
                    const position (&listed)[Size]);

  //! @brief The pattern of the given constants, in any order, without any
  //! stored position.
  //!
  //! @details A constant out of the matrix, or two at the same position, does
  //! not compile.
  //!
  //! @param dimensions The shape of the matrix.
  //! @param values The constants, in any order.
  //!
  //! @tparam Size The count of the given constants, a template parameter of its
  //! own: an array of no constant is not a type.
  //!
  //! @complexity As the construction from as many positions.
  template <std::size_t Size>
    requires(Count == 0 and Size == Constants)
  consteval pattern(shape_tag<Rows, Columns> dimensions,
                    const constant (&values)[Size]);

  //! @brief The pattern of the given stored positions and constants, each in
  //! any order.
  //!
  //! @details As the construction from either. A constant at a stored position
  //! does not compile.
  //!
  //! @param dimensions The shape of the matrix.
  //! @param listed The stored positions, in any order.
  //! @param values The constants, in any order.
  //!
  //! @tparam Size The count of the given positions.
  //! @tparam ValuesSize The count of the given constants.
  //!
  //! @complexity As the construction from the positions, then from the
  //! constants.
  template <std::size_t Size, std::size_t ValuesSize>
    requires(Size == Count and ValuesSize == Constants)
  consteval pattern(shape_tag<Rows, Columns> dimensions,
                    const position (&listed)[Size],
                    const constant (&values)[ValuesSize]);

  //! @brief The pattern of a row or column vector of the given indexes, in any
  //! order: each index is a position of a single index, its column in a row,
  //! its row in a column.
  //!
  //! @details Only for a vector, as the access by a single index is. An index
  //! out of the vector, or a duplicate index, does not compile.
  //!
  //! @param dimensions The shape of the vector: one row or one column.
  //! @param indexes The stored indexes, in any order.
  //!
  //! @tparam Size The count of the given indexes, a template parameter of its
  //! own: an array of no index is not a type.
  //!
  //! @complexity Quadratic in the count of stored elements in the worst case,
  //! `O(nnz²)`, of indexes given in descending order, linear in the best case,
  //! `O(nnz)`, of indexes given in ascending order. Constant space beyond the
  //! pattern, `O(1)`.
  template <std::size_t Size>
    requires(Size == Count and Constants == 0 and
             ((Rows == 1) != (Columns == 1)))
  consteval pattern(shape_tag<Rows, Columns> dimensions,
                    const sla::listed_index (&indexes)[Size]);

  //! @brief The pattern of positions already in strictly ascending row-major
  //! order.
  //!
  //! @details The construction of the pattern algebra's results: not verified.
  //!
  //! @param dimensions The shape of the matrix.
  //! @param tag The tag of the construction from sorted positions.
  //! @param sorted The positions, in strictly ascending row-major order.
  //!
  //! @complexity Linear in the count of stored elements, `O(nnz)`. Constant
  //! space beyond the pattern, `O(1)`.
  consteval pattern(shape_tag<Rows, Columns> dimensions,
                    sla::sorted_positions_tag tag,
                    const std::array<position, Count> &sorted)
    requires(Count > 0 and Constants == 0);

  //! @brief The pattern of the positions satisfying a predicate.
  //!
  //! @param dimensions The shape of the matrix.
  //! @param predicate A stateless predicate of a row and a column.
  //!
  //! @complexity Linear in the count of positions of the matrix, `O(rc)`.
  //! Constant space beyond the pattern, `O(1)`.
  template <sla::position_predicate Predicate>
    requires(sla::count_of<Rows, Columns, Predicate>() == Count and
             Constants == 0)
  consteval pattern(shape_tag<Rows, Columns> dimensions,
                    const Predicate &predicate);

  //! @brief The index of the first stored position not before the given one.
  //!
  //! @complexity Logarithmic in the count of stored elements, `O(log nnz)`.
  //! Constant space, `O(1)`.
  [[nodiscard]] constexpr auto lower_bound(position value) const -> std::size_t;

  //! @brief The index of the stored element at the given row and column, or
  //! `absent` for a constant or a structural zero.
  //!
  //! @complexity Logarithmic in the count of stored elements, `O(log nnz)`.
  //! Constant space, `O(1)`.
  [[nodiscard]] constexpr auto index_of(std::size_t row,
                                        std::size_t column) const
      -> std::size_t;

  //! @brief Whether the given row and column is a stored element.
  //!
  //! @complexity Logarithmic in the count of stored elements, `O(log nnz)`.
  //! Constant space, `O(1)`.
  [[nodiscard]] constexpr auto stores(std::size_t row, std::size_t column) const
      -> bool;

private:
  //! @brief The pattern of the positions of the listed indexes of a vector:
  //! the pattern of the positions listed in their stead.
  //!
  //! @param dimensions The shape of the vector: one row or one column.
  //! @param indexes The stored indexes, in any order.
  //! @param sequence The sequence of the indexes' order.
  //!
  //! @tparam Size The count of the given indexes.
  //! @tparam Order The order of each index.
  template <std::size_t Size, std::size_t... Order>
  consteval pattern(shape_tag<Rows, Columns> dimensions,
                    const sla::listed_index (&indexes)[Size],
                    std::index_sequence<Order...> sequence);

  //! @brief Place the constants in row-major order, that of the pattern storing
  //! their positions, which verifies them.
  //!
  //! @param dimensions The shape of the matrix.
  //! @param values The constants, in any order.
  //! @param sequence The sequence of the constants' order.
  //!
  //! @tparam Size The count of the given constants.
  //! @tparam Order The order of each constant.
  template <std::size_t Size, std::size_t... Order>
  consteval void place(shape_tag<Rows, Columns> dimensions,
                       const constant (&values)[Size],
                       std::index_sequence<Order...> sequence);

  //! @brief The position of a listed index of a vector: its column in a row,
  //! its row in a column.
  //!
  //! @param listed The listed index.
  [[nodiscard]] static consteval auto
  as_position(const sla::listed_index &listed) -> position;
};

//! @brief Whether two patterns, of any sizes, store the same positions of the
//! same shape, and have the same constants.
//!
//! @complexity Linear in the counts of stored elements and of constants,
//! `O(nnz)`, constant for patterns of different shapes or counts, `O(1)`.
//! Constant space, `O(1)`.
template <std::size_t LhsRows, std::size_t LhsColumns, std::size_t LhsCount,
          std::size_t LhsConstants, std::size_t RhsRows, std::size_t RhsColumns,
          std::size_t RhsCount, std::size_t RhsConstants>
[[nodiscard]] constexpr auto
operator==(const pattern<LhsRows, LhsColumns, LhsCount, LhsConstants> &lhs,
           const pattern<RhsRows, RhsColumns, RhsCount, RhsConstants> &rhs)
    -> bool;

//! @brief Deduce the pattern without any stored position.
template <std::size_t Rows, std::size_t Columns>
pattern(shape_tag<Rows, Columns>) -> pattern<Rows, Columns, 0>;

//! @brief Deduce the pattern of the given positions.
template <std::size_t Rows, std::size_t Columns, std::size_t Count>
pattern(shape_tag<Rows, Columns>, const position (&)[Count])
    -> pattern<Rows, Columns, Count>;

//! @brief Deduce the pattern of the given constants.
template <std::size_t Rows, std::size_t Columns, std::size_t Constants>
pattern(shape_tag<Rows, Columns>, const constant (&)[Constants])
    -> pattern<Rows, Columns, 0, Constants>;

//! @brief Deduce the pattern of the given positions and constants.
template <std::size_t Rows, std::size_t Columns, std::size_t Count,
          std::size_t Constants>
pattern(shape_tag<Rows, Columns>, const position (&)[Count],
        const constant (&)[Constants])
    -> pattern<Rows, Columns, Count, Constants>;

//! @brief Deduce the pattern of the given indexes of a vector.
template <std::size_t Rows, std::size_t Columns, std::size_t Count>
pattern(shape_tag<Rows, Columns>, const sla::listed_index (&)[Count])
    -> pattern<Rows, Columns, Count>;

//! @brief Deduce the pattern of the positions satisfying a predicate.
template <std::size_t Rows, std::size_t Columns,
          sla::position_predicate Predicate>
pattern(shape_tag<Rows, Columns>, Predicate)
    -> pattern<Rows, Columns, sla::count_of<Rows, Columns, Predicate>()>;

//! @brief Every position is stored: a matrix without structural zeros.
//!
//! @complexity Linear in the count of positions of the matrix, `O(rc)`, at
//! compile time.
template <std::size_t Rows, std::size_t Columns>
inline constexpr pattern dense{shape<Rows, Columns>, sla::every};

//! @brief No position is stored: the zero matrix.
//!
//! @complexity Constant time and space, `O(1)`, at compile time.
template <std::size_t Rows, std::size_t Columns>
inline constexpr pattern zero{shape<Rows, Columns>};

//! @brief The positions of the `Lower` sub-diagonals, the main diagonal, and
//! the `Upper` super-diagonals.
//!
//! @complexity Linear in the count of positions of the matrix, `O(rc)`, at
//! compile time.
template <std::size_t Rows, std::size_t Columns, std::size_t Lower,
          std::size_t Upper>
inline constexpr pattern banded{shape<Rows, Columns>,
                                sla::within_band<Lower, Upper>};

//! @brief The main diagonal of a square matrix.
//!
//! @complexity Linear in the count of positions of the matrix, `O(rc)`, at
//! compile time.
template <std::size_t Size>
inline constexpr auto diagonal{banded<Size, Size, 0, 0>};

//! @brief The three central diagonals of a square matrix.
//!
//! @complexity Linear in the count of positions of the matrix, `O(rc)`, at
//! compile time.
template <std::size_t Size>
inline constexpr auto tridiagonal{banded<Size, Size, 1, 1>};

//! @brief The main diagonal and below of a square matrix.
//!
//! @complexity Linear in the count of positions of the matrix, `O(rc)`, at
//! compile time.
template <std::size_t Size>
inline constexpr auto lower_triangular{banded<Size, Size, Size, 0>};

//! @brief The main diagonal and above of a square matrix.
//!
//! @complexity Linear in the count of positions of the matrix, `O(rc)`, at
//! compile time.
template <std::size_t Size>
inline constexpr auto upper_triangular{banded<Size, Size, 0, Size>};

//! @}
} // namespace fcarouge::sparse

// The computations of the patterns and of the operations name the positions
// and the patterns, defined above.
#include "sparse_linear_algebra/internal/utility.hpp"

namespace fcarouge::sparse {
//! @name Pattern Algebra
//! @{

//! @brief The positions stored by either pattern of the same shape: the pattern
//! of a sum or a difference.
//!
//! @complexity Linear in the counts of stored elements of both patterns,
//! `O(nnz(Lhs) + nnz(Rhs))`, at compile time. Space linear in them,
//! `O(nnz(Lhs) + nnz(Rhs))`.
template <sla::stored_only auto Lhs, sla::stored_only auto Rhs>
  requires(Lhs.rows == Rhs.rows and Lhs.columns == Rhs.columns)
inline constexpr auto pattern_union{
    sla::to_pattern<Lhs.rows, Lhs.columns,
                    sla::merge_positions<Lhs, Rhs, true>()>()};

//! @brief The positions stored by both patterns of the same shape.
//!
//! @complexity Linear in the counts of stored elements of both patterns,
//! `O(nnz(Lhs) + nnz(Rhs))`, at compile time. Space linear in them,
//! `O(nnz(Lhs) + nnz(Rhs))`.
template <sla::stored_only auto Lhs, sla::stored_only auto Rhs>
  requires(Lhs.rows == Rhs.rows and Lhs.columns == Rhs.columns)
inline constexpr auto pattern_intersection{
    sla::to_pattern<Lhs.rows, Lhs.columns,
                    sla::merge_positions<Lhs, Rhs, false>()>()};

//! @brief The transposed pattern.
//!
//! @complexity Linear in the counts of stored elements and of columns,
//! `O(nnz + c)`, at compile time. Space linear in them, `O(nnz + c)`.
template <sla::stored_only auto Pattern>
inline constexpr auto pattern_transpose{
    sla::to_pattern<Pattern.columns, Pattern.rows,
                    sla::transpose_positions<Pattern>()>()};

//! @brief The count of elementary products of a matrix product.
//!
//! @details The count of the scalar multiplications, not of the stored
//! positions of the result: several products may reach one position.
//!
//! @complexity Linear in the count of stored elements of `Lhs`, and in the
//! count of rows of `Rhs` times the logarithm of its count of stored elements,
//! `O(nnz(Lhs) + k log nnz(Rhs))`, at compile time. Space linear in the count
//! of rows of `Rhs`, `O(k)`.
template <sla::stored_only auto Lhs, sla::stored_only auto Rhs>
  requires(Lhs.columns == Rhs.rows)
inline constexpr std::size_t product_term_count{sla::term_count<Lhs, Rhs>};

//! @brief The structural pattern of a matrix product.
//!
//! @details A position is stored whenever a term reaches it, even if the values
//! of the terms may cancel each other out at run time.
//!
//! @complexity Linear in the count of positions of the result's shape, and in
//! the count of stored elements of `Lhs` times the count of 64-bit words of a
//! row of the result, `O(rc + nnz(Lhs) ⌈c / 64⌉)`, at compile time. Space of a
//! bit per position of the result's shape and of `Rhs`, `O(rc + kc)`.
template <sla::stored_only auto Lhs, sla::stored_only auto Rhs>
  requires(Lhs.columns == Rhs.rows)
inline constexpr auto pattern_product{
    sla::to_pattern<Lhs.rows, Rhs.columns,
                    sla::product_positions<Lhs, Rhs>()>()};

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
template <sla::stored_only auto Pattern>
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
//! value cancels out at run time.
//!
//! @complexity In the worst case, the count of columns of `Rhs` times its
//! counts of stored elements and of columns, `O(c(nnz(Rhs) + c))`, for its
//! structural rank, plus the count of rows of `Lhs` times the counts of stored
//! elements and of columns of `Rhs`, `O(r(nnz(Rhs) + c))`, for the reach of its
//! blocks, at compile time. Space of a flag per position of the quotient,
//! `O(rc)`.
template <sla::stored_only auto Lhs, sla::stored_only auto Rhs>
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
template <sla::stored_only auto Inner, sla::stored_only auto Outer>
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
template <sla::stored_only auto Pattern>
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
template <sla::stored_only auto Pattern>
  requires(is_structurally_symmetric<Pattern> and
           is_subset_of<diagonal<Pattern.rows>, Pattern>)
inline constexpr auto pattern_cholesky{
    sla::to_pattern<Pattern.rows, Pattern.columns,
                    sla::cholesky_positions<Pattern>()>()};

//! @}
} // namespace fcarouge::sparse

namespace fcarouge {
//! @name Types
//! @{

//! @brief Compile-time sparsity pattern matrix.
//!
//! @details Stores only the elements of the pattern, in row-major order, in
//! place. Every other element is a structural zero: it occupies no memory and
//! costs no operation. A read of a structural zero yields a zero value. A
//! structural zero has no element to refer to, so no write can reach it and no
//! value can be lost: a write to a structural zero does not compile. A pattern
//! without a structural zero behaves as any dense storage.
//!
//! A constant of the pattern, `{row, column, 1_c}`, has no memory either: it
//! reads as its value, and a write to it does not compile. The element type of
//! a matrix with constants is an arithmetic type holding each one exactly.
//!
//! @note Each `@complexity` states the time, then the space beyond the
//! operands and the result. Its Big-O notations count `r` rows, `c` columns,
//! and `nnz` stored elements: of the matrix or the pattern, or of the result of
//! an operation of two operands. `nnz(lhs)` counts the stored elements of an
//! operand, and a product multiplies a `lhs` of `r` rows and `k` columns by a
//! `rhs` of `k` rows and `c` columns. A last sentence states the cost at
//! compile time when it grows with the sizes, as measured on Clang: in steps of
//! the largest constant evaluation, which `-fconstexpr-steps` limits, and in
//! template instantiations or nested expressions.
//!
//! @tparam Type The matrix element type.
//! @tparam Pattern The sparsity pattern of the matrix.
template <typename Type, auto Pattern>
  requires sparsity_pattern<decltype(Pattern)>
class sparse_matrix : private sla::storage<Type, Pattern> {
public:
  static_assert(Pattern.constants == 0 or
                    sla::holds<Type>(Pattern.constant_values),
                "The element type must be an arithmetic type holding every "
                "constant of the pattern exactly.");

  //! @name Public Member Variables
  //! @{

  //! @brief The sparsity pattern of the matrix.
  static constexpr auto structure{Pattern};

  //! @brief The count of rows.
  static constexpr std::size_t rows{Pattern.rows};

  //! @brief The count of columns.
  static constexpr std::size_t columns{Pattern.columns};

  //! @brief The number of dimensions of the matrix: none for a singleton, one
  //! for a row or column vector, two otherwise.
  //!
  //! @details A property of the shape alone, whatever the pattern stores: not
  //! the rank of the matrix in the linear algebra sense, which the
  //! `sparse::structural_rank` of its pattern bounds.
  static constexpr std::size_t rank{sla::rank<rows, columns>};

  //! @}

  //! @name Public Member Functions
  //! @{

  //! @brief Construct a matrix whose stored elements are zeros.
  //!
  //! @complexity Linear in the count of stored elements, `O(nnz)`. Constant
  //! space, `O(1)`.
  constexpr sparse_matrix() = default;

  //! @brief Construct from every row, in order, each a braced list of the value
  //! of every column: the matrix as it reads.
  //!
  //! @details Each stored element converts to the element type without a
  //! loss, each constant is its own `_c` literal, and each structural zero is
  //! the `0_o` literal: a value at a structural zero, even a zero, does not
  //! compile, nor does `0_o` at a stored element, nor does a value the element
  //! type would not hold exactly.
  //!
  //! @complexity Linear in the count of positions, `O(rc)`. Constant space,
  //! `O(1)`. At compile time, a template instantiation per row, `O(r)`.
  using sla::storage<Type, Pattern>::storage;

  //! @brief Construct from every stored element, in row-major order.
  //!
  //! @details Each element converts to the element type without a loss, and
  //! there is at least one: a structural zero takes no value.
  //!
  //! @param stored The stored elements, in row-major order.
  //!
  //! @complexity Linear in the count of stored elements, `O(nnz)`. Constant
  //! space, `O(1)`. At compile time, an expression nested per stored element,
  //! `O(nnz)`: Clang's default expression nesting limit, `-fbracket-depth`,
  //! admits at most 2048 of them.
  template <std::convertible_to<Type>... Values>
    requires(sizeof...(Values) == Pattern.stored and Pattern.stored > 0 and
             (sla::is_lossless<Values, Type> and ...))
  constexpr explicit sparse_matrix(const Values &...stored);

  //! @brief Convert from a matrix whose stored positions are all stored by
  //! this pattern, and whose elements the element type holds exactly, which
  //! cannot lose an element nor a value.
  //!
  //! @details The positions this pattern stores and the other does not are
  //! zero. Between arithmetic types, the element type holds every value of the
  //! other: for example, `float` converts to `double`, `int` to `double`, but
  //! `double` does not convert to `float`, nor `int` to `float`. A class
  //! element type converts implicitly and without a narrowing conversion.
  //!
  //! @tparam OtherType The element type of the other matrix.
  //! @tparam Other The pattern of the other matrix.
  //!
  //! @param other The matrix of a narrower, or the same, pattern.
  //!
  //! @complexity Linear in the count of stored elements, `O(nnz)`. Constant
  //! space, `O(1)`. At compile time, linear in the counts of stored elements of
  //! both patterns, `O(nnz(other) + nnz)`.
  template <typename OtherType, auto Other>
    requires(sla::stored_only<decltype(Other)> and
             sla::stored_only<decltype(Pattern)> and
             sparse::is_subset_of<Other, Pattern> and
             sla::is_lossless<OtherType, Type>)
  constexpr explicit(false)
      sparse_matrix(const sparse_matrix<OtherType, Other> &other);

  //! @brief Construct a row or column vector with a structural zero from every
  //! element, in order: the vector as it reads.
  //!
  //! @details Each stored element converts to the element type without a
  //! loss, and each structural zero is the `0_o` literal, as in the
  //! construction from every row. A vector without a structural zero is
  //! constructed from its stored elements, which are all of its elements.
  //!
  //! @param elements The value of every element, in order.
  //!
  //! @complexity Linear in the count of positions, `O(rc)`. Constant space,
  //! `O(1)`. At compile time, an expression nested per element, `O(rc)`:
  //! Clang's default expression nesting limit, `-fbracket-depth`, admits at
  //! most 2048 of them.
  template <typename... Values>
    requires(sla::pattern_rank<Pattern> == 1 and not sla::is_dense<Pattern> and
             sizeof...(Values) == Pattern.rows * Pattern.columns and
             sla::are_given<Type, Pattern, Values...>)
  constexpr explicit sparse_matrix(const Values &...elements);

  //! @brief Assign the element of a stored singleton.
  //!
  //! @details The value converts to the element type without a loss. A
  //! structural zero singleton has nothing to assign: the write would be
  //! lost, and does not compile.
  //!
  //! @param value The value of the element.
  //!
  //! @complexity Constant time and space, `O(1)`.
  template <typename Value>
    requires(sla::is_stored_singleton<Pattern> and
             sla::is_lossless<Value, Type>)
  constexpr auto operator=(const Value &value) -> sparse_matrix &;

  //! @brief Read the element of a singleton, by value.
  //!
  //! @details A structural zero singleton reads as a zero of the element type.
  //! Explicit, as a matrix is not a scalar: `static_cast<Type>(value)`.
  //!
  //! @complexity Constant time and space, `O(1)`.
  [[nodiscard]] constexpr explicit operator Type() const
    requires(rank == 0);

  //! @brief Read the element of a singleton, by constant value.
  //!
  //! @details A structural zero singleton reads as a zero of the element type.
  //!
  //! @complexity Constant time and space, `O(1)`.
  [[nodiscard]] constexpr auto operator[]() const -> std::add_const_t<Type>
    requires(rank == 0);

  //! @brief The element of a stored singleton.
  //!
  //! @complexity Constant time and space, `O(1)`.
  [[nodiscard]] constexpr auto operator[]() -> Type &
    requires sla::is_stored_singleton<Pattern>;

  //! @brief Read the element of a row or column vector at the given index, by
  //! constant value.
  //!
  //! @details A structural zero reads as a zero of the element type. Selected
  //! for a modifiable vector with a structural zero too, as the read at a
  //! run-time row and column is.
  //!
  //! @param index The index of the element.
  //!
  //! @complexity Logarithmic in the count of stored elements in the worst case,
  //! `O(log nnz)`, constant without a structural zero, `O(1)`. Constant space,
  //! `O(1)`.
  [[nodiscard]] constexpr auto operator[](std::size_t index) const
      -> std::add_const_t<Type>
    requires(rank == 1);

  //! @brief The element of a row or column vector at the given index, without
  //! a structural zero.
  //!
  //! @param index The index of the element.
  //!
  //! @complexity Constant time and space, `O(1)`.
  [[nodiscard]] constexpr auto operator[](std::size_t index) -> Type &
    requires sla::is_dense_vector<Pattern>;

  //! @brief The stored element of a row or column vector at the given
  //! compile-time index.
  //!
  //! @details A structural zero has nothing to refer to, and no such access.
  //!
  //! @tparam Index The index of the element.
  //!
  //! @param index The compile-time index of the element.
  //!
  //! @complexity Constant time and space, `O(1)`.
  template <std::size_t Index>
    requires(sla::pattern_rank<Pattern> == 1 and
             Pattern.stores(Index / Pattern.columns, Index % Pattern.columns))
  [[nodiscard]] constexpr auto
  operator[](std::integral_constant<std::size_t, Index> index) -> Type &;

  //! @brief Read the element of a row or column vector at the given
  //! compile-time index, by constant value.
  //!
  //! @details A structural zero reads as a zero of the element type. Selected
  //! for a structural zero of a modifiable vector too, so that a write to it
  //! does not compile.
  //!
  //! @tparam Index The index of the element.
  //!
  //! @param index The compile-time index of the element.
  //!
  //! @complexity Constant time and space, `O(1)`.
  template <std::size_t Index>
    requires(sla::pattern_rank<Pattern> == 1 and
             Index < Pattern.rows * Pattern.columns)
  [[nodiscard]] constexpr auto
  operator[](std::integral_constant<std::size_t, Index> index) const
      -> std::add_const_t<Type>;

  //! @brief Read the element at the given position, by constant value.
  //!
  //! @details A structural zero reads as a zero of the element type. Selected
  //! for a modifiable matrix with a structural zero too, whose run-time
  //! position may have nothing to refer to: the read is a constant value, not
  //! a reference, so that a write to it, by assignment or by a modifying
  //! member function of an element of a class type, a write that would be
  //! lost, does not compile.
  //!
  //! @param row The row of the element.
  //! @param column The column of the element.
  //!
  //! @complexity Logarithmic in the count of stored elements of the row in the
  //! worst case, `O(log c)`, constant without a structural zero, `O(1)`.
  //! Constant space, `O(1)`.
  [[nodiscard]] constexpr auto operator[](std::size_t row,
                                          std::size_t column) const
      -> std::add_const_t<Type>;

  //! @brief The element at the given position, of a pattern without a
  //! structural zero: every position is addressable, as in any dense storage.
  //!
  //! @param row The row of the element.
  //! @param column The column of the element.
  //!
  //! @complexity Constant time and space, `O(1)`.
  [[nodiscard]] constexpr auto operator[](std::size_t row, std::size_t column)
      -> Type &
    requires sla::is_dense<Pattern>;

  //! @brief The stored element at the given compile-time position.
  //!
  //! @details A structural zero has nothing to refer to, and no such access.
  //! The position's type is the standard type of the compile-time index of a
  //! linear algebra library, for a generic access by position.
  //!
  //! @tparam Row The row of the element.
  //! @tparam Column The column of the element.
  //!
  //! @param row The compile-time row of the element.
  //! @param column The compile-time column of the element.
  //!
  //! @complexity Constant time and space, `O(1)`.
  template <std::size_t Row, std::size_t Column>
    requires(Pattern.stores(Row, Column))
  [[nodiscard]] constexpr auto
  operator[](std::integral_constant<std::size_t, Row> row,
             std::integral_constant<std::size_t, Column> column) -> Type &;

  //! @brief Read the element at the given compile-time position, by constant
  //! value.
  //!
  //! @details A structural zero reads as a zero of the element type. The
  //! position's type is the standard type of the compile-time index of a
  //! linear algebra library, for a generic read by position. Selected for a
  //! structural zero of a modifiable matrix too: the read is a constant value,
  //! not a reference, so that a write to it, by assignment or by a modifying
  //! member function of an element of a class type, a write that would be
  //! lost, does not compile.
  //!
  //! @tparam Row The row of the element.
  //! @tparam Column The column of the element.
  //!
  //! @param row The compile-time row of the element.
  //! @param column The compile-time column of the element.
  //!
  //! @complexity Constant time and space, `O(1)`.
  template <std::size_t Row, std::size_t Column>
    requires(Row < Pattern.rows and Column < Pattern.columns)
  [[nodiscard]] constexpr auto
  operator[](std::integral_constant<std::size_t, Row> row,
             std::integral_constant<std::size_t, Column> column) const
      -> std::add_const_t<Type>;

  //! @brief The stored element at the given compile-time position.
  //!
  //! @details A structural zero has nothing to refer to, and no such access:
  //! the read-only overload reads it, by value.
  //!
  //! @tparam Row The row of the element.
  //! @tparam Column The column of the element.
  //!
  //! @complexity Constant time and space, `O(1)`.
  template <std::size_t Row, std::size_t Column>
    requires(Pattern.stores(Row, Column))
  [[nodiscard]] constexpr auto at() -> Type &;

  //! @brief Read the element at the given compile-time position, by constant
  //! value.
  //!
  //! @details A structural zero reads as a zero of the element type. Selected
  //! for a structural zero of a modifiable matrix too: the read is a constant
  //! value, not a reference, so that a write to it, by assignment or by a
  //! modifying member function of an element of a class type, a write that
  //! would be lost, does not compile.
  //!
  //! @tparam Row The row of the element.
  //! @tparam Column The column of the element.
  //!
  //! @complexity Constant time and space, `O(1)`.
  template <std::size_t Row, std::size_t Column>
    requires(Row < Pattern.rows and Column < Pattern.columns)
  [[nodiscard]] constexpr auto at() const -> std::add_const_t<Type>;

  //! @brief The stored element of a row or column vector at the given
  //! compile-time index.
  //!
  //! @details A structural zero has nothing to refer to, and no such access:
  //! the read-only overload reads it, by value.
  //!
  //! @tparam Index The index of the element.
  //!
  //! @complexity Constant time and space, `O(1)`.
  template <std::size_t Index>
    requires(sla::pattern_rank<Pattern> == 1 and
             Pattern.stores(Index / Pattern.columns, Index % Pattern.columns))
  [[nodiscard]] constexpr auto at() -> Type &;

  //! @brief Read the element of a row or column vector at the given
  //! compile-time index, by constant value.
  //!
  //! @details A structural zero reads as a zero of the element type. Selected
  //! for a structural zero of a modifiable vector too, so that a write to it
  //! does not compile.
  //!
  //! @tparam Index The index of the element.
  //!
  //! @complexity Constant time and space, `O(1)`.
  template <std::size_t Index>
    requires(sla::pattern_rank<Pattern> == 1 and
             Index < Pattern.rows * Pattern.columns)
  [[nodiscard]] constexpr auto at() const -> std::add_const_t<Type>;

  //! @brief The element of a stored singleton, without an index: `at<>()`.
  //!
  //! @details A structural zero singleton has nothing to refer to, and no such
  //! access: the read-only overload reads it, by value.
  //!
  //! @tparam Indexes No index.
  //!
  //! @complexity Constant time and space, `O(1)`.
  template <std::size_t... Indexes>
    requires(sizeof...(Indexes) == 0 and sla::is_stored_singleton<Pattern>)
  [[nodiscard]] constexpr auto at() -> Type &;

  //! @brief Read the element of a singleton, without an index, by constant
  //! value: `at<>()`.
  //!
  //! @details A structural zero singleton reads as a zero of the element type.
  //!
  //! @tparam Indexes No index.
  //!
  //! @complexity Constant time and space, `O(1)`.
  template <std::size_t... Indexes>
    requires(sizeof...(Indexes) == 0 and sla::pattern_rank<Pattern> == 0)
  [[nodiscard]] constexpr auto at() const -> std::add_const_t<Type>;

  //! @brief The stored elements, in row-major order.
  //!
  //! @details A view of the stored elements only: a structural zero has no
  //! element in it. The index of a stored element is its rank among the
  //! positions of the pattern. The view refers to the elements of the matrix,
  //! and is valid as long as the matrix is.
  //!
  //! @complexity Constant time and space.
  [[nodiscard]] constexpr auto data()
      -> std::span<Type, sla::position_count<Pattern>>;

  //! @brief Read the stored elements, in row-major order.
  //!
  //! @details A view of the stored elements only: a structural zero has no
  //! element in it. The index of a stored element is its rank among the
  //! positions of the pattern. The view refers to the elements of the matrix,
  //! and is valid as long as the matrix is.
  //!
  //! @complexity Constant time and space.
  [[nodiscard]] constexpr auto data() const
      -> std::span<const Type, sla::position_count<Pattern>>;

  //! @}

private:
  //! @brief The stored elements, zero-initialized, in row-major order.
  //!
  //! @details A member of the storage base, whose construction from every row
  //! the matrix inherits: a base constructor initializes only the base's own
  //! members.
  using sla::storage<Type, Pattern>::values;
};

//! @brief Compile-time sparsity pattern row vector.
//!
//! @details A matrix of one row, storing the given indexes, in any order. An
//! index out of range or given twice does not compile. Without an index, the
//! zero vector: a dense vector lists every index.
//!
//! @tparam Type The vector element type.
//! @tparam Size The count of elements.
//! @tparam Indexes The indexes of the stored elements.
template <typename Type, std::size_t Size, std::size_t... Indexes>
using sparse_row_vector =
    sparse_matrix<Type, sla::vector_pattern<1, Size, Indexes...>>;

//! @brief Compile-time sparsity pattern column vector.
//!
//! @details A matrix of one column, storing the given indexes, in any order.
//! An index out of range or given twice does not compile. Without an index,
//! the zero vector: a dense vector lists every index.
//!
//! @tparam Type The vector element type.
//! @tparam Size The count of elements.
//! @tparam Indexes The indexes of the stored elements.
template <typename Type, std::size_t Size, std::size_t... Indexes>
using sparse_column_vector =
    sparse_matrix<Type, sla::vector_pattern<Size, 1, Indexes...>>;

//! @}

//! @name Adapters
//! @{

//! @brief Get function argument-dependent lookup overload.
//!
//! @details Also provides support for structured bindings. The element of a
//! row or column vector, or of a singleton, at the index, as `at<Index>()`.
//!
//! @complexity Constant time and space, `O(1)`.
template <std::size_t Index, typename Matrix>
  requires(sla::is_matrix<std::remove_cvref_t<Matrix>> and
           (std::remove_cvref_t<Matrix>::rank <= 1) and
           (Index < std::tuple_size_v<std::remove_cvref_t<Matrix>>))
[[nodiscard]] constexpr auto get(Matrix &&value) -> decltype(auto);
} // namespace fcarouge

//! @brief Common type specialization of two matrices of the same shape.
//!
//! @details The standard common type of the element types, over the union of
//! the patterns. None if a conversion to it could lose a value.
//!
//! @complexity Linear in the counts of stored elements of both patterns,
//! `O(nnz(Lhs) + nnz(Rhs))`, at compile time.
template <typename LhsType, fcarouge::sla::stored_only auto Lhs,
          typename RhsType, fcarouge::sla::stored_only auto Rhs>
  requires(Lhs.rows == Rhs.rows and Lhs.columns == Rhs.columns and
           fcarouge::sla::lossless_common_with<LhsType, RhsType>)
struct std::common_type<fcarouge::sparse_matrix<LhsType, Lhs>,
                        fcarouge::sparse_matrix<RhsType, Rhs>>;

//! @brief Tuple size specialization in support of structured bindings.
//!
//! @details The count of every element of a row or column vector, or of a
//! singleton, structural zeros included. A matrix of two dimensions is not a
//! tuple.
//!
//! @note Matches the `sparse_matrix` template arguments: a constrained
//! arbitrary type would evaluate the constraint in every type's selection.
template <typename Type, auto Pattern>
  requires(fcarouge::sla::pattern_rank<Pattern> <= 1)
struct std::tuple_size<fcarouge::sparse_matrix<Type, Pattern>>;

//! @brief Tuple element specialization in support of structured bindings.
//!
//! @details The element type at a stored element, and the constant element
//! type at a structural zero or a constant.
template <std::size_t Index, typename Type, auto Pattern>
  requires(fcarouge::sla::pattern_rank<Pattern> <= 1 and
           (Index < Pattern.rows * Pattern.columns))
struct std::tuple_element<Index, fcarouge::sparse_matrix<Type, Pattern>>;

#if __STDC_HOSTED__
//! @brief Specialization of the standard formatter for the sparse matrix.
//!
//! @details Formats every element, structural zeros included, so that the
//! format does not depend on the pattern: a singleton as its element, a row
//! vector as a list of elements, a column vector or a matrix as a list of rows.
//!
//! @note Matches the `sparse_matrix` template arguments, as the tuple size
//! does. Requires a hosted implementation.
//!
//! @complexity Linear in the count of positions, each read in logarithmic time
//! in the count of stored elements of its row in the worst case, `O(rc log c)`,
//! in constant time without a structural zero, `O(rc)`. Constant space beyond
//! the output, `O(1)`.
template <typename Type, auto Pattern, typename Char>
struct std::formatter<fcarouge::sparse_matrix<Type, Pattern>, Char>;
#endif // __STDC_HOSTED__

namespace fcarouge {
//! @}

//! @name Literals
//! @{

namespace literals {
//! @brief The structural zero literal, the value of a structural zero in a
//! construction from every row: `0_o`, or `0._o`.
//!
//! @details Does not participate in overload resolution unless the literal is
//! a zero: `1_o` does not compile.
//!
//! @complexity Constant time and space, `O(1)`, at compile time.
template <char... Characters>
  requires(sla::parse({Characters...}) == 0.)
[[nodiscard]] consteval auto operator""_o() noexcept -> sla::structural_zero;

//! @brief The constant literal: a decimal number known at compile time, the
//! value of a constant of a pattern, and of the same position in a construction
//! from every row.
//!
//! @details Its value is the one of the same `double` literal. A literal that
//! is not a decimal number, or beyond 2⁵³ or 22 decimals, does not compile.
//!
//! @complexity Linear in the count of characters, at compile time.
template <char... Characters>
[[nodiscard]] consteval auto operator""_c() noexcept;
} // namespace literals

//! @}
} // namespace fcarouge

#include "sparse_linear_algebra/algorithm/add.tpp"
#include "sparse_linear_algebra/algorithm/divide.tpp"
#include "sparse_linear_algebra/algorithm/dot.tpp"
#include "sparse_linear_algebra/algorithm/equal_to.tpp"
#include "sparse_linear_algebra/algorithm/matrix_frob_norm.tpp"
#include "sparse_linear_algebra/algorithm/matrix_inf_norm.tpp"
#include "sparse_linear_algebra/algorithm/matrix_one_norm.tpp"
#include "sparse_linear_algebra/algorithm/minus.tpp"
#include "sparse_linear_algebra/algorithm/product.tpp"
#include "sparse_linear_algebra/algorithm/subtract.tpp"
#include "sparse_linear_algebra/algorithm/transposed.tpp"
#include "sparse_linear_algebra/common_type.tpp"
#include "sparse_linear_algebra/format.tpp"
#include "sparse_linear_algebra/literals.tpp"
#include "sparse_linear_algebra/pattern.tpp"
#include "sparse_linear_algebra/sparse_linear_algebra.tpp"
#include "sparse_linear_algebra/tuple.tpp"

namespace fcarouge {
//! @name Algorithms
//! @{

template <typename Type, sla::stored_only auto Lhs, sla::stored_only auto Rhs>
  requires((Lhs.rows == 1 or Lhs.columns == 1) and
           (Rhs.rows == 1 or Rhs.columns == 1) and
           Lhs.rows * Lhs.columns == Rhs.rows * Rhs.columns)
[[nodiscard]] constexpr auto dot(const sparse_matrix<Type, Lhs> &lhs,
                                 const sparse_matrix<Type, Rhs> &rhs) -> Type;

template <std::floating_point Type, sla::stored_only auto Pattern>
[[nodiscard]] constexpr auto
matrix_frob_norm(const sparse_matrix<Type, Pattern> &value) -> Type;

template <typename Type, sla::stored_only auto Pattern>
[[nodiscard]] constexpr auto
matrix_inf_norm(const sparse_matrix<Type, Pattern> &value) -> Type;

template <typename Type, sla::stored_only auto Pattern>
[[nodiscard]] constexpr auto
matrix_one_norm(const sparse_matrix<Type, Pattern> &value) -> Type;

template <typename Type, sla::stored_only auto Lhs, sla::stored_only auto Rhs>
  requires(Lhs.rows == Rhs.rows and Lhs.columns == Rhs.columns)
[[nodiscard]] constexpr auto operator==(const sparse_matrix<Type, Lhs> &lhs,
                                        const sparse_matrix<Type, Rhs> &rhs)
    -> bool;

template <typename Type, sla::stored_only auto Lhs, sla::stored_only auto Rhs>
  requires(Lhs.rows == Rhs.rows and Lhs.columns == Rhs.columns)
[[nodiscard]] constexpr auto operator+(const sparse_matrix<Type, Lhs> &lhs,
                                       const sparse_matrix<Type, Rhs> &rhs)
    -> sparse_matrix<Type, sparse::pattern_union<Lhs, Rhs>>;

template <typename Type, sla::stored_only auto Lhs, sla::stored_only auto Rhs>
  requires(Lhs.rows == Rhs.rows and Lhs.columns == Rhs.columns)
[[nodiscard]] constexpr auto operator-(const sparse_matrix<Type, Lhs> &lhs,
                                       const sparse_matrix<Type, Rhs> &rhs)
    -> sparse_matrix<Type, sparse::pattern_union<Lhs, Rhs>>;

template <typename Type, sla::stored_only auto Pattern>
[[nodiscard]] constexpr auto
operator-(const sparse_matrix<Type, Pattern> &value)
    -> sparse_matrix<Type, Pattern>;

template <typename Type, sla::stored_only auto Lhs, sla::stored_only auto Rhs>
  requires(Lhs.columns == Rhs.rows)
[[nodiscard]] constexpr auto operator*(const sparse_matrix<Type, Lhs> &lhs,
                                       const sparse_matrix<Type, Rhs> &rhs)
    -> sparse_matrix<Type, sparse::pattern_product<Lhs, Rhs>>;

template <typename Type, sla::stored_only auto Pattern, typename Scalar>
  requires sla::is_lossless<Scalar, Type>
[[nodiscard]] constexpr auto operator*(const sparse_matrix<Type, Pattern> &lhs,
                                       const Scalar &rhs)
    -> sparse_matrix<Type, Pattern>;

template <typename Type, sla::stored_only auto Pattern, typename Scalar>
  requires sla::is_lossless<Scalar, Type>
[[nodiscard]] constexpr auto operator*(const Scalar &lhs,
                                       const sparse_matrix<Type, Pattern> &rhs)
    -> sparse_matrix<Type, Pattern>;

template <typename Type, sla::stored_only auto Lhs, sla::stored_only auto Rhs>
  requires sparse::is_subset_of<Rhs, Lhs>
constexpr auto operator+=(sparse_matrix<Type, Lhs> &lhs,
                          const sparse_matrix<Type, Rhs> &rhs)
    -> sparse_matrix<Type, Lhs> &;

template <typename Type, sla::stored_only auto Lhs, sla::stored_only auto Rhs>
  requires sparse::is_subset_of<Rhs, Lhs>
constexpr auto operator-=(sparse_matrix<Type, Lhs> &lhs,
                          const sparse_matrix<Type, Rhs> &rhs)
    -> sparse_matrix<Type, Lhs> &;

template <typename Type, sla::stored_only auto Lhs, sla::stored_only auto Rhs>
  requires(Lhs.columns == Rhs.rows) and
          sparse::is_subset_of<sparse::pattern_product<Lhs, Rhs>, Lhs>
constexpr auto operator*=(sparse_matrix<Type, Lhs> &lhs,
                          const sparse_matrix<Type, Rhs> &rhs)
    -> sparse_matrix<Type, Lhs> &;

template <typename Type, sla::stored_only auto Pattern, typename Scalar>
  requires sla::is_lossless<Scalar, Type>
constexpr auto operator*=(sparse_matrix<Type, Pattern> &lhs, const Scalar &rhs)
    -> sparse_matrix<Type, Pattern> &;

template <typename Type, sla::stored_only auto Lhs, sla::stored_only auto Rhs>
  requires(Rhs.rows == Rhs.columns and Lhs.columns == Rhs.rows and
           sparse::structural_rank<Rhs> == Rhs.rows)
[[nodiscard]] constexpr auto operator/(const sparse_matrix<Type, Lhs> &lhs,
                                       const sparse_matrix<Type, Rhs> &rhs)
    -> sparse_matrix<Type, sparse::pattern_quotient<Lhs, Rhs>>;

template <typename Type, sla::stored_only auto Pattern, typename Scalar>
  requires sla::is_lossless<Scalar, Type>
[[nodiscard]] constexpr auto operator/(const sparse_matrix<Type, Pattern> &lhs,
                                       const Scalar &rhs)
    -> sparse_matrix<Type, Pattern>;

template <typename Type, sla::stored_only auto Pattern>
[[nodiscard]] constexpr auto
transposed(const sparse_matrix<Type, Pattern> &value)
    -> sparse_matrix<Type, sparse::pattern_transpose<Pattern>>;

//! @}
} // namespace fcarouge

#endif // FCAROUGE_SPARSE_LINEAR_ALGEBRA_HPP
