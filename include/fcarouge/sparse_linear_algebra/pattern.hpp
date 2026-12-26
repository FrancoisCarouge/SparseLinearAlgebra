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
//! @brief The sparsity patterns: the positions of a matrix, how each reads its
//! value, a stored element or a structural constant, their construction, and
//! the named patterns.

#include "fcarouge/sparse_linear_algebra_forward.hpp"

#include <array>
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

//! @brief Called by a pattern listing a structural constant of zero, which is a
//! position not listed: never defined, its call ends the constant evaluation.
void structural_zero_listed_as_constant();

//! @brief Called by a pattern listing a mirror of a position that does not
//! read a stored element of its own: never defined, its call ends the constant
//! evaluation.
void mirror_of_a_position_not_stored();

//! @brief The tag of the construction of a pattern from positions already in
//! strictly ascending row-major order, each a stored element of its own: the
//! pattern algebra's results, without the verification and the numbering of
//! listed entries, which a large pattern could not afford within the
//! compilers' constant evaluation limits.
struct sorted_positions_tag {
  //! @brief Construct the tag.
  explicit sorted_positions_tag() = default;
};

//! @brief The tag of the construction of a pattern from sorted positions.
inline constexpr sorted_positions_tag sorted_positions{};

//! @brief The index of a stored element of a vector, given at the construction
//! of its pattern as a position of a single index: `{{0}, {2}}`.
//!
//! @details An aggregate, of a braced index, as a position is of a braced row
//! and column.
struct listed_index {
  //! @brief The index of the element.
  std::size_t value;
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

//! @brief The row and column of a listed position.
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

//! @brief How a listed position reads its value: a structural constant, or a
//! stored element, as is, negated, conjugated, or both.
//!
//! @details A position not listed is the structural constant zero, a
//! structural zero. Several positions may read the same stored element: the
//! first of them in row-major order reads it as is, and the stored elements are
//! numbered in the row-major order of their first position.
struct element {
  //! @brief Whether the position is a structural constant rather than a stored
  //! element.
  bool constant{false};

  //! @brief The value of a structural constant.
  std::int64_t value{0};

  //! @brief The index of the stored element the position reads.
  std::size_t slot{0};

  //! @brief Whether the position reads the negated stored element.
  bool negated{false};

  //! @brief Whether the position reads the conjugated stored element.
  //!
  //! @details The conjugate of an element type with a `conj` function found by
  //! argument-dependent lookup, the element itself otherwise.
  bool conjugated{false};

  //! @brief Whether two elements read the same value.
  [[nodiscard]] friend constexpr auto operator==(const element &lhs,
                                                 const element &rhs)
      -> bool = default;
};

//! @brief How each listed position of a pattern reads its value, in the order
//! of the positions.
//!
//! @details An integer per position and its kind in three bits of another,
//! rather than an element: a pattern is a template argument, spelled in the
//! name of every entity it instantiates, and the members of an element per
//! position triple the memory MSVC compiles with.
//!
//! @tparam Count The count of listed positions.
template <std::size_t Count> struct element_list {
  //! @brief The count of kinds in a word.
  static constexpr std::size_t kinds_per_word{21};

  //! @brief The value of a structural constant, or the index of the stored
  //! element read.
  std::array<std::int64_t, Count> values{};

  //! @brief The kinds, of three bits each: a constant (1), negated (2),
  //! conjugated (4).
  std::array<std::uint64_t, (Count + kinds_per_word - 1) / kinds_per_word>
      kinds{};

  //! @brief How the position of a listed index reads its value.
  [[nodiscard]] constexpr auto operator[](std::size_t index) const -> element {
    const std::uint64_t kind{kinds[index / kinds_per_word] >>
                             (3U * (index % kinds_per_word))};
    const bool constant{(kind & 1U) != 0};

    return {.constant = constant,
            .value = constant ? values[index] : 0,
            .slot = constant ? 0 : static_cast<std::size_t>(values[index]),
            .negated = (kind & 2U) != 0,
            .conjugated = (kind & 4U) != 0};
  }

  //! @brief Set how the position of a listed index reads its value, once.
  constexpr void set(std::size_t index, const element &value) {
    const std::uint64_t kind{(value.constant ? 1U : 0U) |
                             (value.negated ? 2U : 0U) |
                             (value.conjugated ? 4U : 0U)};

    values[index] =
        value.constant ? value.value : static_cast<std::int64_t>(value.slot);
    kinds[index / kinds_per_word] |= kind << (3U * (index % kinds_per_word));
  }

  //! @brief Whether two lists read the same values.
  [[nodiscard]] friend constexpr auto operator==(const element_list &lhs,
                                                 const element_list &rhs)
      -> bool = default;
};

//! @brief A structural constant, the type of the value of the `_c` literal: an
//! integer known at compile time.
//!
//! @tparam Value The value of the constant.
template <std::int64_t Value> struct structural_constant {
  //! @brief The value of the constant.
  static constexpr std::int64_t value{Value};

  //! @brief The negated constant: `-1_c`.
  [[nodiscard]] constexpr auto operator-() const noexcept
      -> structural_constant<-Value> {
    return {};
  }
};

//! @brief The mirror of a listed position: the position reads the stored
//! element of another, as is, negated, or conjugated.
struct mirror {
  //! @brief The position whose stored element is read.
  position of;

  //! @brief Whether the stored element is read negated.
  bool negated{false};

  //! @brief Whether the stored element is read conjugated.
  bool conjugated{false};

  //! @brief The negated mirror.
  [[nodiscard]] friend constexpr auto operator-(mirror value) -> mirror {
    value.negated = not value.negated;

    return value;
  }

  //! @brief The conjugated mirror.
  [[nodiscard]] friend constexpr auto conj(mirror value) -> mirror {
    value.conjugated = not value.conjugated;

    return value;
  }
};

//! @brief The mirror of the given position: `mirror_of(0, 1)`,
//! `-mirror_of(0, 1)`, `conj(mirror_of(0, 1))`.
[[nodiscard]] constexpr auto mirror_of(std::size_t row, std::size_t column)
    -> mirror {
  return {.of = {row, column}};
}

//! @brief A listed position of the construction of a pattern: a stored element
//! of its own, a structural constant, or the mirror of another position.
struct entry {
  //! @brief The value of a structural constant.
  std::int64_t value{0};

  //! @brief The position.
  position place;

  //! @brief The mirrored position, and how it is read.
  mirror target;

  //! @brief Whether the position is a structural constant.
  bool constant{false};

  //! @brief Whether the position mirrors another.
  bool mirrored{false};

  //! @brief The origin position, of a stored element of its own.
  constexpr entry() = default;

  //! @brief The given row and column, of a stored element of its own.
  constexpr entry(std::size_t row, std::size_t column) : place{row, column} {}

  //! @brief The given row and column, of a structural constant: `1_c`.
  template <std::int64_t Value>
  constexpr entry(std::size_t row, std::size_t column,
                  structural_constant<Value> constant_value)
      : value{constant_value.value}, place{row, column}, constant{true} {}

  //! @brief The given row and column, of the mirror of another position.
  constexpr entry(std::size_t row, std::size_t column, mirror of)
      : place{row, column}, target{of}, mirrored{true} {}
};

//! @brief The positions of a matrix and how each reads its value.
//!
//! @details A structural type, usable as a template argument, of strictly
//! ascending row-major listed positions, each reading a stored element, as is,
//! negated, or conjugated, or a structural constant: two equal patterns are
//! one and the same type of matrix. Every position not listed is a structural
//! zero. Its constructors establish that order, from listed entries or from a
//! predicate, and the class template arguments are deduced from them:
//! `pattern{shape<2, 3>, {{0, 2}, {1, 0}}}`.
//!
//! @tparam Rows The count of rows of the matrix.
//! @tparam Columns The count of columns of the matrix.
//! @tparam Count The count of listed positions of the matrix: the positions of
//! its stored elements, their mirrors, and its structural constants other than
//! zero.
template <std::size_t Rows, std::size_t Columns, std::size_t Count>
struct pattern {
  //! @brief The count of rows of the matrix.
  std::size_t rows{Rows};

  //! @brief The count of columns of the matrix.
  std::size_t columns{Columns};

  //! @brief The count of stored elements of the matrix: its values in memory.
  std::size_t stored{Count};

  //! @brief The count of structural constants of the matrix, structural zeros
  //! included: its positions reading no stored element.
  std::size_t constants{(Rows * Columns) - Count};

  //! @brief The listed positions, in row-major order.
  //!
  //! @details One unused position when none is listed: not every standard
  //! library's empty array is a structural type.
  std::array<position, (Count > 0 ? Count : 1)> positions{};

  //! @brief How each listed position reads its value, in the order of the
  //! positions.
  element_list<(Count > 0 ? Count : 1)> elements{};

  //! @brief The pattern without any listed position.
  //!
  //! @param dimensions The shape of the matrix.
  //!
  //! @complexity Constant time and space, `O(1)`.
  consteval explicit pattern(
      [[maybe_unused]] shape_tag<Rows, Columns> dimensions)
    requires(Count == 0)
  {}

  //! @brief The pattern of the given entries, in any order.
  //!
  //! @details A position out of the matrix, a duplicate position, a listed
  //! constant of zero, or a mirror of a position that is not a stored element
  //! of its own, does not compile. A position of a stored element of its own,
  //! `{0, 2}`, a structural constant, `{0, 0, 1_c}`, or the mirror of another
  //! position, `{1, 0, mirror_of(0, 1)}`, `{1, 0, -mirror_of(0, 1)}`,
  //! `{1, 0, conj(mirror_of(0, 1))}`.
  //!
  //! @param dimensions The shape of the matrix.
  //! @param listed The listed entries, in any order.
  //!
  //! @tparam Size The count of the given entries, a template parameter of its
  //! own: an array of no entry is not a type.
  //!
  //! @complexity Quadratic in the count of listed positions in the worst case,
  //! `O(n²)`, of positions given in descending order, linear in the best case,
  //! `O(n)`, of positions given in row-major order, and logarithmic in it per
  //! mirror, `O(log n)`. Constant space beyond the pattern, `O(1)`.
  template <std::size_t Size>
    requires(Size == Count)
  consteval pattern([[maybe_unused]] shape_tag<Rows, Columns> dimensions,
                    const entry (&listed)[Size]) {
    std::array<entry, Count> sorted{};

    for (std::size_t i{0}; i < Count; ++i) {
      const entry value{listed[i]};
      std::size_t j{i};

      if (value.place.row >= Rows || value.place.column >= Columns ||
          (value.constant && value.value == 0)) {
        if (value.constant && value.value == 0) {
          sla::structural_zero_listed_as_constant();
        }

        sla::position_out_of_range_or_duplicate();
      }

      for (; j > 0 && value.place < sorted[j - 1].place; --j) {
        sorted[j] = sorted[j - 1];
      }

      if (j > 0 && value.place == sorted[j - 1].place) {
        sla::position_out_of_range_or_duplicate();
      }

      sorted[j] = value;
    }

    for (std::size_t i{0}; i < Count; ++i) {
      positions[i] = {sorted[i].place.row, sorted[i].place.column};
    }

    // The stored element of each position reading one: its own listed index,
    // or the index of the position it mirrors.
    std::array<std::size_t, Count> owner{};

    for (std::size_t i{0}; i < Count; ++i) {
      owner[i] = i;

      if (sorted[i].mirrored) {
        const std::size_t target{lower_bound(sorted[i].target.of)};

        if (target >= Count || positions[target] != sorted[i].target.of ||
            sorted[target].constant || sorted[target].mirrored) {
          sla::mirror_of_a_position_not_stored();
        }

        owner[i] = target;
      }
    }

    // Number the stored elements in the row-major order of their first
    // position, which reads its element as is: the other positions read it
    // relative to the first.
    std::array<std::size_t, Count> number{};
    std::array<bool, Count> numbered{};
    std::array<bool, Count> flip_negated{};
    std::array<bool, Count> flip_conjugated{};
    std::size_t next{0};
    std::size_t reading{0};

    for (std::size_t i{0}; i < Count; ++i) {
      if (sorted[i].constant) {
        elements.set(i, {.constant = true, .value = sorted[i].value});
      } else {
        const std::size_t root{owner[i]};
        const bool negated{sorted[i].mirrored && sorted[i].target.negated};
        const bool conjugated{sorted[i].mirrored &&
                              sorted[i].target.conjugated};

        if (not numbered[root]) {
          numbered[root] = true;
          number[root] = next;
          flip_negated[root] = negated;
          flip_conjugated[root] = conjugated;
          ++next;
        }

        elements.set(i, {.slot = number[root],
                         .negated = negated != flip_negated[root],
                         .conjugated = conjugated != flip_conjugated[root]});
        ++reading;
      }
    }

    stored = next;
    constants = (Rows * Columns) - reading;
  }

  //! @brief The pattern of positions already in strictly ascending row-major
  //! order, each a stored element of its own.
  //!
  //! @details The construction of the pattern algebra's results: not verified.
  //!
  //! @param dimensions The shape of the matrix.
  //! @param tag The tag of the construction from sorted positions.
  //! @param sorted The positions, in strictly ascending row-major order.
  //!
  //! @complexity Linear in the count of positions, `O(n)`. Constant space
  //! beyond the pattern, `O(1)`.
  consteval pattern([[maybe_unused]] shape_tag<Rows, Columns> dimensions,
                    [[maybe_unused]] sla::sorted_positions_tag tag,
                    const std::array<position, Count> &sorted)
    requires(Count > 0)
  {
    for (std::size_t i{0}; i < Count; ++i) {
      positions[i] = {sorted[i].row, sorted[i].column};
      elements.set(i, {.slot = i});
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
  //! order, each reading its value as its element says, the stored elements
  //! already numbered in the row-major order of their first positions, each
  //! read as is there.
  //!
  //! @details The construction of the named structured patterns and of the
  //! structures of results: not verified.
  //!
  //! @param dimensions The shape of the matrix.
  //! @param tag The tag of the construction from sorted positions.
  //! @param sorted The positions, in strictly ascending row-major order.
  //! @param read How each position reads its value.
  //!
  //! @complexity Linear in the count of listed positions, `O(n)`. Constant
  //! space beyond the pattern, `O(1)`.
  consteval pattern([[maybe_unused]] shape_tag<Rows, Columns> dimensions,
                    [[maybe_unused]] sla::sorted_positions_tag tag,
                    const std::array<position, Count> &sorted,
                    const std::array<element, Count> &read)
    requires(Count > 0)
  {
    std::size_t slots{0};
    std::size_t reading{0};

    // Each position and element is a new value, of its fields: GCC keeps the
    // qualification of a copied constant object in a template argument, and
    // two patterns equal but for it would be two types.
    for (std::size_t i{0}; i < Count; ++i) {
      positions[i] = {sorted[i].row, sorted[i].column};
      elements.set(i, {.constant = read[i].constant,
                       .value = read[i].value,
                       .slot = read[i].slot,
                       .negated = read[i].negated,
                       .conjugated = read[i].conjugated});

      if (not read[i].constant) {
        slots = read[i].slot + 1 > slots ? read[i].slot + 1 : slots;
        ++reading;
      }
    }

    stored = slots;
    constants = (Rows * Columns) - reading;
  }

  //! @brief The pattern of the positions satisfying a predicate, each of a
  //! stored element of its own.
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
          elements.set(index, {.slot = index});
          ++index;
        }
      }
    }
  }

  //! @brief The index of the first listed position not before the given one.
  //!
  //! @complexity Logarithmic in the count of listed positions, `O(log n)`.
  //! Constant space, `O(1)`.
  [[nodiscard]] constexpr auto lower_bound(position value) const
      -> std::size_t {
    std::size_t first{0};
    std::size_t size{Count};

    while (size > 0) {
      const std::size_t half{size / 2};

      if (positions[first + half] < value) {
        first += half + 1;
        size -= half + 1;
      } else {
        size = half;
      }
    }

    return first;
  }

  //! @brief How the given row and column reads its value: a structural zero
  //! when it is not listed.
  //!
  //! @complexity Logarithmic in the count of listed positions, `O(log n)`.
  //! Constant space, `O(1)`.
  [[nodiscard]] constexpr auto element_at(std::size_t row,
                                          std::size_t column) const -> element {
    const position value{row, column};
    const std::size_t index{lower_bound(value)};

    if (index < Count && positions[index] == value) {
      return elements[index];
    }

    return {.constant = true};
  }

  //! @brief The index of the stored element the given row and column reads, or
  //! `absent` for a structural constant.
  //!
  //! @complexity Logarithmic in the count of listed positions, `O(log n)`.
  //! Constant space, `O(1)`.
  [[nodiscard]] constexpr auto index_of(std::size_t row,
                                        std::size_t column) const
      -> std::size_t {
    const element value{element_at(row, column)};

    return value.constant ? absent : value.slot;
  }

  //! @brief Whether the given row and column reads a stored element.
  //!
  //! @complexity Logarithmic in the count of listed positions, `O(log n)`.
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
  as_position(const sla::listed_index &listed) -> entry {
    if constexpr (Columns == 1) {
      return {listed.value, 0};
    } else {
      return {0, listed.value};
    }
  }
};

//! @brief Whether two patterns, of any sizes, list the same positions of the
//! same shape, reading their values the same way.
//!
//! @complexity Linear in the count of listed positions, `O(n)`, constant for
//! patterns of different shapes or counts of listed positions, `O(1)`.
//! Constant space, `O(1)`.
template <std::size_t LhsRows, std::size_t LhsColumns, std::size_t LhsCount,
          std::size_t RhsRows, std::size_t RhsColumns, std::size_t RhsCount>
[[nodiscard]] constexpr auto
operator==(const pattern<LhsRows, LhsColumns, LhsCount> &lhs,
           const pattern<RhsRows, RhsColumns, RhsCount> &rhs) -> bool {
  if constexpr (LhsRows != RhsRows || LhsColumns != RhsColumns ||
                LhsCount != RhsCount) {
    return false;
  } else {
    return lhs.positions == rhs.positions && lhs.elements == rhs.elements;
  }
}

//! @brief Deduce the pattern without any listed position.
template <std::size_t Rows, std::size_t Columns>
pattern(shape_tag<Rows, Columns>) -> pattern<Rows, Columns, 0>;

//! @brief Deduce the pattern of the given entries.
template <std::size_t Rows, std::size_t Columns, std::size_t Count>
pattern(shape_tag<Rows, Columns>, const entry (&)[Count])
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

namespace sparse_linear_algebra::internal {
//! @brief The count of listed positions of a pattern, its class template
//! argument.
template <typename Pattern> struct listed_count {};

template <std::size_t Rows, std::size_t Columns, std::size_t Count>
struct listed_count<sparse::pattern<Rows, Columns, Count>> {
  static constexpr std::size_t value{Count};
};

//! @brief The count of listed positions of a pattern.
//!
//! @details The bound of every walk over the positions of a pattern, of every
//! table indexed by position, and of every merge of the positions of two
//! patterns. The count of stored elements, `Pattern.stored`, sizes the stored
//! elements and bounds every loop over them: fewer than the listed positions of
//! a pattern with a structural constant or a shared element. Named, for
//! CppCheck, which misparses a member access in a template argument list.
template <auto Pattern>
inline constexpr std::size_t position_count{
    listed_count<std::remove_cvref_t<decltype(Pattern)>>::value};

//! @brief Whether each listed position of a pattern is a stored element of its
//! own, read as is: a pattern of positions only, whose stored elements are its
//! listed positions in row-major order.
template <auto Pattern>
inline constexpr bool is_plain{[] -> bool {
  if (Pattern.stored != position_count<Pattern>) {
    return false;
  }

  for (std::size_t i{0}; i < position_count<Pattern>; ++i) {
    const sparse::element &value{Pattern.elements[i]};

    if (value.constant || value.negated || value.conjugated) {
      return false;
    }
  }

  return true;
}()};

//! @brief Whether every position of a pattern reads a stored element as is:
//! every position has an element to refer to.
template <auto Pattern>
inline constexpr bool is_referenceable{[] -> bool {
  if (Pattern.constants != 0) {
    return false;
  }

  for (std::size_t i{0}; i < position_count<Pattern>; ++i) {
    if (Pattern.elements[i].negated || Pattern.elements[i].conjugated) {
      return false;
    }
  }

  return true;
}()};

//! @brief Whether a position of a pattern reads a stored element as is: a
//! position with an element to refer to.
template <auto Pattern, std::size_t Row, std::size_t Column>
inline constexpr bool reads_as_is{[] -> bool {
  const sparse::element value{Pattern.element_at(Row, Column)};

  return not value.constant && not value.negated && not value.conjugated;
}()};

//! @brief For each listed position of a pattern, the index of its transposed
//! position among the transposed positions in row-major order: of a
//! structurally symmetric pattern, the index of its transposed position.
//!
//! @details A counting sort of the positions by column, linear rather than a
//! lookup per position, within Clang's default constant evaluation step limit
//! on large patterns.
template <auto Pattern>
inline constexpr auto transposed_indexes{[] {
  std::array<std::size_t, Pattern.columns + 1> next{};
  std::array<std::size_t,
             (position_count<Pattern> > 0 ? position_count<Pattern> : 1)>
      result{};

  for (std::size_t i{0}; i < position_count<Pattern>; ++i) {
    ++next[Pattern.positions[i].column + 1];
  }

  for (std::size_t column{0}; column < Pattern.columns; ++column) {
    next[column + 1] += next[column];
  }

  for (std::size_t i{0}; i < position_count<Pattern>; ++i) {
    result[i] = next[Pattern.positions[i].column];
    ++next[Pattern.positions[i].column];
  }

  return result;
}()};

//! @brief Whether a pattern lists the transposed position of each of its
//! positions, a square pattern.
template <auto Pattern>
inline constexpr bool lists_transposed{[] -> bool {
  if (Pattern.rows != Pattern.columns) {
    return false;
  }

  for (std::size_t i{0}; i < position_count<Pattern>; ++i) {
    const sparse::position place{Pattern.positions[i]};

    if (Pattern.positions[transposed_indexes<Pattern>[i]] !=
        sparse::position{place.column, place.row}) {
      return false;
    }
  }

  return true;
}()};

//! @brief The count of positions of a structurally symmetric pattern, without
//! its main diagonal when it is a structural zero.
template <auto Pattern, bool ZeroDiagonal>
inline constexpr std::size_t mirrored_count{[] -> std::size_t {
  std::size_t result{0};

  for (std::size_t i{0}; i < position_count<Pattern>; ++i) {
    const sparse::position place{Pattern.positions[i]};

    result += (ZeroDiagonal && place.row == place.column) ? 0 : 1;
  }

  return result;
}()};

//! @brief The pattern of the positions of a structurally symmetric pattern,
//! each below the main diagonal reading the stored element of its transposed
//! position, negated, conjugated, or both, as given.
template <auto Pattern, bool Negated, bool Conjugated, bool ZeroDiagonal>
[[nodiscard]] consteval auto mirrored_pattern() {
  constexpr std::size_t count{mirrored_count<Pattern, ZeroDiagonal>};

  if constexpr (count == 0) {
    return sparse::pattern{sparse::shape<Pattern.rows, Pattern.columns>};
  } else {
    std::array<sparse::position, count> positions{};
    std::array<sparse::element, count> elements{};
    std::array<std::size_t, position_count<Pattern>> slots{};
    std::size_t index{0};
    std::size_t next{0};

    for (std::size_t i{0}; i < position_count<Pattern>; ++i) {
      const sparse::position place{Pattern.positions[i]};

      if (place.row > place.column) {
        // The transposed position is in an earlier row: already numbered.
        positions[index] = place;
        elements[index] = {.slot = slots[transposed_indexes<Pattern>[i]],
                           .negated = Negated,
                           .conjugated = Conjugated};
        ++index;
      } else if (place.row < place.column || not ZeroDiagonal) {
        slots[i] = next;
        positions[index] = place;
        elements[index] = {.slot = next};
        ++next;
        ++index;
      }
    }

    return sparse::pattern<Pattern.rows, Pattern.columns, count>{
        sparse::shape<Pattern.rows, Pattern.columns>, sorted_positions,
        positions, elements};
  }
}

//! @brief The pattern of the positions of a pattern, each reading the stored
//! element of the first position of its diagonal, in row-major order.
template <auto Pattern> [[nodiscard]] consteval auto toeplitz_pattern() {
  constexpr std::size_t count{position_count<Pattern>};

  if constexpr (count == 0) {
    return sparse::pattern{sparse::shape<Pattern.rows, Pattern.columns>};
  } else {
    std::array<sparse::position, count> positions{};
    std::array<sparse::element, count> elements{};
    std::array<std::size_t, Pattern.rows + Pattern.columns> first{};
    std::array<bool, Pattern.rows + Pattern.columns> seen{};
    std::size_t next{0};

    for (std::size_t i{0}; i < count; ++i) {
      const sparse::position place{Pattern.positions[i]};
      const std::size_t diagonal{place.column + Pattern.rows - place.row};

      if (not seen[diagonal]) {
        seen[diagonal] = true;
        first[diagonal] = next;
        ++next;
      }

      positions[i] = place;
      elements[i] = {.slot = first[diagonal]};
    }

    return sparse::pattern<Pattern.rows, Pattern.columns, count>{
        sparse::shape<Pattern.rows, Pattern.columns>, sorted_positions,
        positions, elements};
  }
}

//! @brief The pattern of a structural constant of one on the main diagonal.
template <std::size_t Size> [[nodiscard]] consteval auto identity_pattern() {
  if constexpr (Size == 0) {
    return sparse::pattern{sparse::shape<0, 0>};
  } else {
    std::array<sparse::position, Size> positions{};
    std::array<sparse::element, Size> elements{};

    for (std::size_t i{0}; i < Size; ++i) {
      positions[i] = {i, i};
      elements[i] = {.constant = true, .value = 1};
    }

    return sparse::pattern<Size, Size, Size>{
        sparse::shape<Size, Size>, sorted_positions, positions, elements};
  }
}
} // namespace sparse_linear_algebra::internal

namespace sparse {
//! @name Patterns
//! @{

//! @brief The symmetric matrix of the positions of a structurally symmetric
//! pattern: each position below the main diagonal reads the stored element of
//! its transposed position.
template <sparsity_pattern auto Pattern>
  requires sla::lists_transposed<Pattern>
inline constexpr auto symmetric{
    sla::mirrored_pattern<Pattern, false, false, false>()};

//! @brief The skew-symmetric matrix of the positions of a structurally
//! symmetric pattern: each position below the main diagonal reads the negated
//! stored element of its transposed position, and the main diagonal is a
//! structural zero.
template <sparsity_pattern auto Pattern>
  requires sla::lists_transposed<Pattern>
inline constexpr auto skew_symmetric{
    sla::mirrored_pattern<Pattern, true, false, true>()};

//! @brief The Hermitian matrix of the positions of a structurally symmetric
//! pattern: each position below the main diagonal reads the conjugated stored
//! element of its transposed position.
//!
//! @note The main diagonal is stored as any element: its values are not
//! constrained to be real.
template <sparsity_pattern auto Pattern>
  requires sla::lists_transposed<Pattern>
inline constexpr auto hermitian{
    sla::mirrored_pattern<Pattern, false, true, false>()};

//! @brief The skew-Hermitian matrix of the positions of a structurally
//! symmetric pattern: each position below the main diagonal reads the negated
//! conjugated stored element of its transposed position.
//!
//! @note The main diagonal is stored as any element: its values are not
//! constrained to be imaginary.
template <sparsity_pattern auto Pattern>
  requires sla::lists_transposed<Pattern>
inline constexpr auto skew_hermitian{
    sla::mirrored_pattern<Pattern, true, true, false>()};

//! @brief The Toeplitz matrix of the positions of a pattern: the positions of a
//! diagonal read the stored element of its first position.
template <sparsity_pattern auto Pattern>
inline constexpr auto toeplitz{sla::toeplitz_pattern<Pattern>()};

//! @brief The scalar matrix: one stored element on the main diagonal of a
//! square matrix.
template <std::size_t Size>
inline constexpr auto scalar{toeplitz<diagonal<Size>>};

//! @brief The identity matrix: the structural constant one on the main
//! diagonal of a square matrix, and no stored element.
template <std::size_t Size>
inline constexpr auto identity{sla::identity_pattern<Size>()};

//! @}
} // namespace sparse
} // namespace fcarouge

#endif // FCAROUGE_SPARSE_LINEAR_ALGEBRA_PATTERN_HPP
