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
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

namespace fcarouge {
namespace sparse_linear_algebra::internal {
//! @brief Called by a pattern's invalid construction: never defined, its call
//! ends the constant evaluation, and is the name the compiler's diagnostic
//! reports.
void position_out_of_range_or_duplicate();

//! @brief Called by the construction of a pattern with constants from a list
//! without any, or from sorted positions without any: never defined, its call
//! ends the constant evaluation, and is the name the compiler's diagnostic
//! reports.
void no_constant();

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

//! @brief Whether a listed position is a constant, and its value.
//!
//! @details A listed position that is not a constant is a stored element, of a
//! zero value here, so that equal patterns are one type.
struct listed_constant {
  //! @brief Whether the position is a constant.
  bool known{false};

  //! @brief The value of the constant.
  double value{0.};

  //! @brief Whether two listed positions are both stored elements, or both the
  //! same constant.
  //!
  //! @details Of the same representation, as two template arguments are the
  //! same: the zeros of either sign are two constants.
  [[nodiscard]] friend constexpr auto operator==(const listed_constant &lhs,
                                                 const listed_constant &rhs)
      -> bool {
    return lhs.known == rhs.known and
           std::bit_cast<std::uint64_t>(lhs.value) ==
               std::bit_cast<std::uint64_t>(rhs.value);
  }
};

//! @brief The base of the shape of a matrix.
//!
//! @details The deduction of a pattern of constants takes the shape by its
//! base, a lesser match than the shape itself: a list of positions only, which
//! both deductions accept, is the pattern without constants.
template <std::size_t Rows, std::size_t Columns> struct shape_base {};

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

//! @brief The constants one of an identity matrix.
//!
//! @details A variable of its own: MSVC does not evaluate a pattern constructed
//! from the local arrays of an immediately invoked lambda.
template <std::size_t Size>
inline constexpr std::array<listed_constant, Size> ones{
    []() -> std::array<listed_constant, Size> {
      std::array<listed_constant, Size> result{};

      for (listed_constant &element : result) {
        element = {.known = true, .value = 1.};
      }

      return result;
    }()};
} // namespace sparse_linear_algebra::internal

namespace sla = sparse_linear_algebra::internal;

namespace sparse {
//! @name Patterns
//! @{

//! @brief The shape of a matrix, the tag type of `shape`.
//!
//! @tparam Rows The count of rows of the matrix.
//! @tparam Columns The count of columns of the matrix.
template <std::size_t Rows, std::size_t Columns>
struct shape_tag : sla::shape_base<Rows, Columns> {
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

//! @brief A listed position of a pattern: a stored element, `{row, column}`, or
//! a constant, `{row, column, 1_c}`.
struct entry {
  //! @brief The row and column of the element.
  position place;

  //! @brief Whether the element is a constant, and its value.
  sla::listed_constant constant{};

  //! @brief The stored element of the given row and column.
  //!
  //! @complexity Constant time and space, `O(1)`.
  consteval entry(std::size_t row, std::size_t column) : place{row, column} {}

  //! @brief The constant of the given row and column.
  //!
  //! @complexity Constant time and space, `O(1)`.
  template <double Value>
  consteval entry(std::size_t row, std::size_t column,
                  [[maybe_unused]] sla::constant_value<Value> value)
      : place{row, column}, constant{.known = true, .value = Value} {}
};

//! @brief The positions of the elements of a matrix: its stored elements, and
//! its constants, whose values are known at compile time.
//!
//! @details A structural type, usable as a template argument, of strictly
//! ascending row-major positions: two equal patterns are one and the same type
//! of matrix, and a stored element's index is its rank among the stored
//! positions.
//! Its constructors establish that order, from listed positions or from a
//! predicate, and the class template arguments are deduced from them:
//! `pattern{shape<2, 3>, {{0, 2}, {1, 0}}}`.
//!
//! @tparam Rows The count of rows of the matrix.
//! @tparam Columns The count of columns of the matrix.
//! @tparam Count The count of listed positions of the matrix: its stored
//! elements and its constants.
//! @tparam Constants Whether a listed position is a constant: a pattern without
//! constants does not carry their values.
template <std::size_t Rows, std::size_t Columns, std::size_t Count,
          bool Constants>
struct pattern {
  //! @brief The count of rows of the matrix.
  std::size_t rows{Rows};

  //! @brief The count of columns of the matrix.
  std::size_t columns{Columns};

  //! @brief The count of stored elements of the matrix: its values in memory.
  std::size_t stored{Count};

  //! @brief The count of constants of the matrix: listed positions without
  //! memory, whose values are known at compile time, a constant zero, `0_c`,
  //! included.
  std::size_t constants{0};

  //! @brief The count of structural zeros of the matrix: the positions not
  //! listed, `0_o`. `stored + constants + zeros` is `rows * columns`.
  std::size_t zeros{(Rows * Columns) - Count};

  //! @brief The listed positions, in row-major order: the stored elements and
  //! the constants, not the structural zeros.
  //!
  //! @details One unused position when none is stored: not every standard
  //! library's empty array is a structural type.
  std::array<position, (Count > 0 ? Count : 1)> positions{};

  //! @brief Whether each listed position is a constant, and its value, in the
  //! order of `positions`.
  //!
  //! @details Not the values of the stored elements, which are in the matrix: a
  //! stored element is a zero here. One unused value in a pattern without
  //! constants: the values are a part of the name of every type and function of
  //! the pattern, at a cost in the memory of the compiler.
  std::array<sla::listed_constant, (Constants ? Count : 1)> constant_values{};

  //! @brief The pattern without any stored position.
  //!
  //! @param dimensions The shape of the matrix.
  //!
  //! @complexity Constant time and space, `O(1)`.
  consteval explicit pattern(
      [[maybe_unused]] shape_tag<Rows, Columns> dimensions)
    requires(Count == 0 and not Constants)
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
    requires(Size == Count and not Constants)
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

  //! @brief The pattern of the given positions, stored elements or constants,
  //! in any order.
  //!
  //! @details A position out of the matrix, a duplicate position, or a list
  //! without a constant, does not compile: a pattern without constants has one
  //! type.
  //!
  //! @param dimensions The shape of the matrix.
  //! @param listed The positions, stored elements or constants, in any order.
  //!
  //! @tparam Size The count of the given positions, a template parameter of
  //! its own: an array of no position is not a type.
  //!
  //! @complexity As the construction from positions.
  template <std::size_t Size>
    requires(Size == Count and Constants)
  consteval pattern(shape_tag<Rows, Columns> dimensions,
                    const entry (&listed)[Size])
      : pattern{dimensions, listed, std::make_index_sequence<Size>{}} {}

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
    requires(Size == Count and not Constants and
             ((Rows == 1) != (Columns == 1)))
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
    requires(Count > 0 and not Constants)
  {
    // Each position is a new value, of its fields: GCC keeps the
    // qualification of a copied constant object in a template argument, and
    // two patterns equal but for it would be two types.
    for (std::size_t i{0}; i < Count; ++i) {
      positions[i] = {sorted[i].row, sorted[i].column};
    }
  }

  //! @brief The pattern of positions already in strictly ascending row-major
  //! order, stored elements or constants.
  //!
  //! @details The construction of the pattern algebra's results: not verified.
  //!
  //! @param dimensions The shape of the matrix.
  //! @param tag The tag of the construction from sorted positions.
  //! @param sorted The positions, in strictly ascending row-major order.
  //! @param known Whether each position is a constant, and its value.
  //!
  //! @complexity Linear in the count of listed positions, `O(nnz)`. Constant
  //! space beyond the pattern, `O(1)`.
  consteval pattern([[maybe_unused]] shape_tag<Rows, Columns> dimensions,
                    [[maybe_unused]] sla::sorted_positions_tag tag,
                    const std::array<position, Count> &sorted,
                    const std::array<sla::listed_constant, Count> &known)
    requires(Count > 0 and Constants)
  {
    for (std::size_t i{0}; i < Count; ++i) {
      positions[i] = {sorted[i].row, sorted[i].column};
      constant_values[i] = {.known = known[i].known, .value = known[i].value};

      if (known[i].known) {
        --stored;
        ++constants;
      }
    }

    if (stored == Count) {
      sla::no_constant();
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
    requires(sla::count_of<Rows, Columns, Predicate>() == Count and
             not Constants)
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

  //! @brief The index of the first listed position not before the given one.
  //!
  //! @complexity Logarithmic in the count of stored elements, `O(log nnz)`.
  //! Constant space, `O(1)`.
  [[nodiscard]] constexpr auto lower_bound(position value) const
      -> std::size_t {
    return sla::lower_bound(positions, 0, Count, value);
  }

  //! @brief The index of the stored element at the given row and column, or
  //! `absent` for a structural zero or a constant.
  //!
  //! @complexity Logarithmic in the count of listed positions, `O(log nnz)`,
  //! linear with a constant, `O(nnz)`. Constant space, `O(1)`.
  [[nodiscard]] constexpr auto index_of(std::size_t row,
                                        std::size_t column) const
      -> std::size_t {
    const position value{row, column};
    const std::size_t index{lower_bound(value)};

    if (index == Count || positions[index] != value) {
      return absent;
    }

    if constexpr (Constants) {
      if (constant_values[index].known) {
        return absent;
      }

      std::size_t result{0};

      for (std::size_t i{0}; i < index; ++i) {
        result += constant_values[i].known ? std::size_t{0} : std::size_t{1};
      }

      return result;
    } else {
      return index;
    }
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

  //! @brief The pattern of the given positions, stored elements or constants:
  //! the positions in their order, then the constants at their places.
  //!
  //! @param dimensions The shape of the matrix.
  //! @param listed The positions, stored elements or constants, in any order.
  //! @param sequence The order of the positions.
  //!
  //! @tparam Order The order of each position.
  template <std::size_t Size, std::size_t... Order>
  consteval pattern(shape_tag<Rows, Columns> dimensions,
                    const entry (&listed)[Size],
                    [[maybe_unused]] std::index_sequence<Order...> sequence)
      : positions{
            pattern<Rows, Columns, Count>{dimensions, {listed[Order].place...}}
                .positions} {
    // Every element is written, a stored one included: GCC leaves the unwritten
    // elements of an array out of the name of a type, in which two patterns of
    // the same positions would then be the same, or one pattern two types.
    for (const entry &element : listed) {
      constant_values[lower_bound(element.place)] = element.constant;

      if (element.constant.known) {
        --stored;
        ++constants;
      }
    }

    if (stored == Count) {
      sla::no_constant();
    }
  }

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

//! @brief Whether two patterns, of any sizes, list the same positions of the
//! same shape, as stored elements or as the same constants.
//!
//! @complexity Linear in the count of stored elements, `O(nnz)`, constant for
//! patterns of different shapes or counts of stored elements, `O(1)`. Constant
//! space, `O(1)`.
template <std::size_t LhsRows, std::size_t LhsColumns, std::size_t LhsCount,
          bool LhsConstants, std::size_t RhsRows, std::size_t RhsColumns,
          std::size_t RhsCount, bool RhsConstants>
[[nodiscard]] constexpr auto
operator==(const pattern<LhsRows, LhsColumns, LhsCount, LhsConstants> &lhs,
           const pattern<RhsRows, RhsColumns, RhsCount, RhsConstants> &rhs)
    -> bool {
  if constexpr (LhsRows != RhsRows || LhsColumns != RhsColumns ||
                LhsCount != RhsCount || LhsConstants != RhsConstants) {
    return false;
  } else {
    return lhs.positions == rhs.positions &&
           lhs.constant_values == rhs.constant_values;
  }
}

//! @brief Deduce the pattern without any stored position.
template <std::size_t Rows, std::size_t Columns>
pattern(shape_tag<Rows, Columns>) -> pattern<Rows, Columns, 0>;

//! @brief Deduce the pattern of the given positions.
template <std::size_t Rows, std::size_t Columns, std::size_t Count>
pattern(shape_tag<Rows, Columns>, const position (&)[Count])
    -> pattern<Rows, Columns, Count>;

//! @brief Deduce the pattern of the given positions, with constants.
template <std::size_t Rows, std::size_t Columns, std::size_t Count>
pattern(const sla::shape_base<Rows, Columns> &, const entry (&)[Count])
    -> pattern<Rows, Columns, Count, true>;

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

//! @brief The identity matrix: the constant one on the main diagonal, and no
//! stored element.
//!
//! @complexity Linear in the count of positions of the matrix, `O(rc)`, at
//! compile time.
template <std::size_t Size>
inline constexpr pattern<Size, Size, Size, true> identity{
    shape<Size, Size>, sla::sorted_positions, diagonal<Size>.positions,
    sla::ones<Size>};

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
