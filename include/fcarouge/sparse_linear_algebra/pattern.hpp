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

#ifndef FCAROUGE_SPARSE_LINEAR_ALGEBRA_PATTERN_HPP
#define FCAROUGE_SPARSE_LINEAR_ALGEBRA_PATTERN_HPP

//! @file
//!
//! @brief The sparsity patterns: the positions of the stored elements of a
//! matrix, their construction, and the named patterns.

#include "fcarouge/sparse_linear_algebra_forward.hpp"

#include <array>
#include <concepts>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>

namespace fcarouge {
namespace sparse_linear_algebra::internal {
//! @brief Called by a pattern's invalid construction: never defined, its call
//! ends the constant evaluation, and is the name the compiler's diagnostic
//! reports.
void position_out_of_range_or_duplicate();

//! @brief The tag of the construction of a pattern from positions already in
//! strictly ascending row-major order: the pattern algebra's results, without
//! the verification of listed positions, which a large pattern could not
//! afford within the compilers' constant evaluation limits.
struct sorted_positions_tag {
  //! @brief Construct the tag.
  explicit sorted_positions_tag() = default;
};

//! @brief The tag of the construction of a pattern from sorted positions.
inline constexpr sorted_positions_tag sorted_positions{};

//! @brief The index of the first element not before the given value, from the
//! first index to the last one, excluded, or the last index without any: a
//! binary search of elements in ascending order.
//!
//! @details In place of `std::lower_bound`, whose iterators and comparison
//! object take the search of a large pattern at compile time past Clang's
//! default limit of constant evaluation steps.
//!
//! @complexity Logarithmic in the count `n` of elements searched, `O(log n)`.
//! Constant space, `O(1)`.
template <typename Type, std::size_t Size>
[[nodiscard]] constexpr auto lower_bound(const std::array<Type, Size> &elements,
                                         std::size_t first, std::size_t last,
                                         const Type &value) -> std::size_t {
  std::size_t size{last - first};

  while (size > 0) {
    const std::size_t half{size / 2};

    if (elements[first + half] < value) {
      first += half + 1;
      size -= half + 1;
    } else {
      size = half;
    }
  }

  return first;
}

//! @brief The index of a stored element of a vector, given at the construction
//! of its pattern as a position of a single index: `{{0}, {2}}`.
//!
//! @details An aggregate, of a braced index, as a position is of a braced row
//! and column.
struct listed_index {
  //! @brief The index of the element.
  std::size_t value;
};

//! @brief A value known at compile time, the type of the `_c` literal: the
//! value is the type.
//!
//! @tparam Value The value, whose zeros of either sign are two types.
template <double Value> struct constant_value {
  //! @brief The opposite constant: a literal has no sign of its own.
  [[nodiscard]] consteval auto operator-() const -> constant_value<-Value> {
    return {};
  }
};

//! @brief The predicate of every position.
inline constexpr auto every{[](std::size_t row, std::size_t column) -> bool {
  static_cast<void>(row);
  static_cast<void>(column);

  return true;
}};

//! @brief The predicate of the positions of the `Lower` sub-diagonals, the main
//! diagonal, and the `Upper` super-diagonals.
template <std::size_t Lower, std::size_t Upper>
inline constexpr auto within_band{
    [](std::size_t row, std::size_t column) -> bool {
      return row <= column + Lower && column <= row + Upper;
    }};

//! @brief Concept of a predicate of a row and a column, stateless, so that its
//! type alone determines the positions it selects.
template <typename Predicate>
concept position_predicate =
    std::is_empty_v<Predicate> and std::default_initializable<Predicate> and
    std::predicate<const Predicate &, std::size_t, std::size_t>;

//! @brief The count of the positions of a matrix of the given shape satisfying
//! a stateless predicate.
//!
//! @details A constrained function rather than a variable template, so that a
//! deduction guide naming it with an argument that is not a predicate is a
//! substitution failure, not a hard error, on compilers that substitute the
//! guide's result before checking its constraints.
template <std::size_t Rows, std::size_t Columns, position_predicate Predicate>
[[nodiscard]] consteval auto count_of() -> std::size_t {
  const Predicate predicate{};
  std::size_t result{0};

  for (std::size_t row{0}; row < Rows; ++row) {
    for (std::size_t column{0}; column < Columns; ++column) {
      result += predicate(row, column) ? std::size_t{1} : std::size_t{0};
    }
  }

  return result;
}
} // namespace sparse_linear_algebra::internal

namespace sla = sparse_linear_algebra::internal;

namespace sparse {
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

//! @brief The positions of the stored elements of a matrix.
//!
//! @details A structural type, usable as a template argument, of strictly
//! ascending row-major positions: two equal patterns are one and the same type
//! of matrix, and a stored element's index is its rank among the positions.
//! Its constructors establish that order, from listed positions or from a
//! predicate, and the class template arguments are deduced from them:
//! `pattern{shape<2, 3>, {{0, 2}, {1, 0}}}`.
//!
//! @tparam Rows The count of rows of the matrix.
//! @tparam Columns The count of columns of the matrix.
//! @tparam Count The count of stored elements of the matrix.
template <std::size_t Rows, std::size_t Columns, std::size_t Count>
struct pattern {
  //! @brief The count of rows of the matrix.
  std::size_t rows{Rows};

  //! @brief The count of columns of the matrix.
  std::size_t columns{Columns};

  //! @brief The count of stored elements of the matrix: its values in memory.
  std::size_t stored{Count};

  //! @brief The count of structural zeros of the matrix: its positions reading
  //! no stored element. `stored + zeros` is `rows * columns`.
  std::size_t zeros{(Rows * Columns) - Count};

  //! @brief The stored positions, in row-major order.
  //!
  //! @details One unused position when none is stored: not every standard
  //! library's empty array is a structural type.
  std::array<position, (Count > 0 ? Count : 1)> positions{};

  //! @brief The pattern without any stored position.
  //!
  //! @param dimensions The shape of the matrix.
  //!
  //! @complexity Constant time and space, `O(1)`.
  consteval explicit pattern(
      [[maybe_unused]] shape_tag<Rows, Columns> dimensions)
    requires(Count == 0)
  {}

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
    requires(Size == Count)
  consteval pattern([[maybe_unused]] shape_tag<Rows, Columns> dimensions,
                    const position (&listed)[Size]) {
    for (std::size_t i{0}; i < Count; ++i) {
      const position value{listed[i]};
      std::size_t j{i};

      if (value.row >= Rows || value.column >= Columns) {
        sla::position_out_of_range_or_duplicate();
      }

      for (; j > 0 && value < positions[j - 1]; --j) {
        positions[j] = positions[j - 1];
      }

      if (j > 0 && value == positions[j - 1]) {
        sla::position_out_of_range_or_duplicate();
      }

      positions[j] = value;
    }
  }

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
    requires(Size == Count and ((Rows == 1) != (Columns == 1)))
  consteval pattern(shape_tag<Rows, Columns> dimensions,
                    const sla::listed_index (&indexes)[Size])
      : pattern{dimensions, indexes, std::make_index_sequence<Size>{}} {}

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
  consteval pattern([[maybe_unused]] shape_tag<Rows, Columns> dimensions,
                    [[maybe_unused]] sla::sorted_positions_tag tag,
                    const std::array<position, Count> &sorted)
    requires(Count > 0)
  {
    // Each position is a new value, of its fields: GCC keeps the
    // qualification of a copied constant object in a template argument, and
    // two patterns equal but for it would be two types.
    for (std::size_t i{0}; i < Count; ++i) {
      positions[i] = {sorted[i].row, sorted[i].column};
    }
  }

  //! @brief The pattern of the positions satisfying a predicate.
  //!
  //! @param dimensions The shape of the matrix.
  //! @param predicate A stateless predicate of a row and a column.
  //!
  //! @complexity Linear in the count of positions of the matrix, `O(rc)`.
  //! Constant space beyond the pattern, `O(1)`.
  template <sla::position_predicate Predicate>
    requires(sla::count_of<Rows, Columns, Predicate>() == Count)
  consteval pattern([[maybe_unused]] shape_tag<Rows, Columns> dimensions,
                    const Predicate &predicate) {
    std::size_t index{0};

    for (std::size_t row{0}; row < Rows; ++row) {
      for (std::size_t column{0}; column < Columns; ++column) {
        if (predicate(row, column)) {
          positions[index] = {row, column};
          ++index;
        }
      }
    }
  }

  //! @brief The index of the first stored position not before the given one.
  //!
  //! @complexity Logarithmic in the count of stored elements, `O(log nnz)`.
  //! Constant space, `O(1)`.
  [[nodiscard]] constexpr auto lower_bound(position value) const
      -> std::size_t {
    return sla::lower_bound(positions, 0, Count, value);
  }

  //! @brief The index of the stored element at the given row and column, or
  //! `absent` for a structural zero.
  //!
  //! @complexity Logarithmic in the count of stored elements, `O(log nnz)`.
  //! Constant space, `O(1)`.
  [[nodiscard]] constexpr auto index_of(std::size_t row,
                                        std::size_t column) const
      -> std::size_t {
    const position value{row, column};
    const std::size_t index{lower_bound(value)};

    return index < Count && positions[index] == value ? index : absent;
  }

  //! @brief Whether the given row and column is a stored element.
  //!
  //! @complexity Logarithmic in the count of stored elements, `O(log nnz)`.
  //! Constant space, `O(1)`.
  [[nodiscard]] constexpr auto stores(std::size_t row, std::size_t column) const
      -> bool {
    return index_of(row, column) != absent;
  }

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
                    [[maybe_unused]] std::index_sequence<Order...> sequence)
      : pattern{dimensions, {as_position(indexes[Order])...}} {}

  //! @brief The position of a listed index of a vector: its column in a row,
  //! its row in a column.
  //!
  //! @param listed The listed index.
  [[nodiscard]] static consteval auto
  as_position(const sla::listed_index &listed) -> position {
    if constexpr (Columns == 1) {
      return {listed.value, 0};
    } else {
      return {0, listed.value};
    }
  }
};

//! @brief Whether two patterns, of any sizes, store the same positions of the
//! same shape.
//!
//! @complexity Linear in the count of stored elements, `O(nnz)`, constant for
//! patterns of different shapes or counts of stored elements, `O(1)`. Constant
//! space, `O(1)`.
template <std::size_t LhsRows, std::size_t LhsColumns, std::size_t LhsCount,
          std::size_t RhsRows, std::size_t RhsColumns, std::size_t RhsCount>
[[nodiscard]] constexpr auto
operator==(const pattern<LhsRows, LhsColumns, LhsCount> &lhs,
           const pattern<RhsRows, RhsColumns, RhsCount> &rhs) -> bool {
  if constexpr (LhsRows != RhsRows || LhsColumns != RhsColumns ||
                LhsCount != RhsCount) {
    return false;
  } else {
    return lhs.positions == rhs.positions;
  }
}

//! @brief Deduce the pattern without any stored position.
template <std::size_t Rows, std::size_t Columns>
pattern(shape_tag<Rows, Columns>) -> pattern<Rows, Columns, 0>;

//! @brief Deduce the pattern of the given positions.
template <std::size_t Rows, std::size_t Columns, std::size_t Count>
pattern(shape_tag<Rows, Columns>, const position (&)[Count])
    -> pattern<Rows, Columns, Count>;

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
} // namespace sparse
} // namespace fcarouge

#endif // FCAROUGE_SPARSE_LINEAR_ALGEBRA_PATTERN_HPP
