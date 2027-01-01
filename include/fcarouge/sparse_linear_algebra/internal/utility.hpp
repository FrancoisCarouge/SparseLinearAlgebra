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

#ifndef FCAROUGE_SPARSE_LINEAR_ALGEBRA_INTERNAL_UTILITY_HPP
#define FCAROUGE_SPARSE_LINEAR_ALGEBRA_INTERNAL_UTILITY_HPP

//! @file
//!
//! @brief The internal implementation details: the pattern computations the
//! operations derive their results and their arithmetic terms with.

#include "fcarouge/sparse_linear_algebra/pattern.hpp"
#include "fcarouge/sparse_linear_algebra_forward.hpp"

#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <type_traits>
#include <utility>

#if __STDC_HOSTED__

#include <cmath>

#endif

namespace fcarouge::sparse_linear_algebra::internal {
//! @brief Whether a type is a sparse matrix.
template <typename Type> inline constexpr bool is_matrix{false};

template <typename Type, sparsity_pattern auto Pattern>
inline constexpr bool is_matrix<sparse_matrix<Type, Pattern>>{true};

//! @brief Concept of a pattern of stored elements only, without constants.
//!
//! @details The pattern algebra and the operations take no other yet, so that
//! none ignores a constant. Each operation is constrained by it, rather than by
//! the pattern of its result: MSVC does not compile a constraint naming a
//! variable template whose own constraints are not satisfied.
template <typename Type>
concept stored_only = requires(std::remove_cv_t<Type> *value) {
  []<std::size_t Rows, std::size_t Columns, std::size_t Count>(
      sparse::pattern<Rows, Columns, Count> *) {}(value);
};

//! @brief Whether every value of an arithmetic type is exactly a value of
//! another arithmetic type.
//!
//! @details A floating-point type holds every value of a floating-point type of
//! no more digits and no wider exponent range, and of an integer type of no
//! more digits. An integer type holds every value of an integer type of no more
//! digits, unless only the source is signed, and of no floating-point type.
template <typename From, typename To>
consteval auto is_exact_arithmetic() -> bool {
  using from = std::numeric_limits<From>;
  using to = std::numeric_limits<To>;

  if constexpr (std::floating_point<To>) {
    if constexpr (std::floating_point<From>) {
      return from::radix == to::radix and from::digits <= to::digits and
             from::max_exponent <= to::max_exponent and
             from::min_exponent >= to::min_exponent;
    } else {
      return to::radix == 2 and from::digits <= to::digits;
    }
  } else if constexpr (std::floating_point<From>) {
    return false;
  } else {
    return (to::is_signed or not from::is_signed) and
           from::digits <= to::digits;
  }
}

//! @brief Whether a value converts implicitly to a type without a loss.
//!
//! @details Between arithmetic types, when the type holds every value of the
//! value's type exactly. Otherwise, when the value converts implicitly and
//! without a narrowing conversion, the argument of a converting constructor
//! included: a class type states which of its conversions are lossless by
//! which of them are implicit.
//!
//! Partially specialized variable templates rather than immediately invoked
//! templated lambdas, for the constraints' evaluation by MSVC.
template <typename From, typename To,
          bool Arithmetic =
              std::is_arithmetic_v<From> and std::is_arithmetic_v<To>>
inline constexpr bool is_lossless{
    std::is_convertible_v<const From &, To> and
    requires(const From &value) { std::type_identity_t<To[]>{{value}}; }};

template <typename From, typename To>
inline constexpr bool is_lossless<From, To, true>{
    is_exact_arithmetic<From, To>()};

//! @brief Concept of two types converting to their standard common type without
//! a loss.
template <typename Lhs, typename Rhs>
concept lossless_common_with =
    is_lossless<Lhs, std::common_type_t<Lhs, Rhs>> and
    is_lossless<Rhs, std::common_type_t<Lhs, Rhs>>;

//! @brief The count of listed positions of a pattern, its class template
//! argument.
template <typename Pattern> struct listed_count {};

template <std::size_t Rows, std::size_t Columns, std::size_t Count,
          std::size_t Constants>
struct listed_count<sparse::pattern<Rows, Columns, Count, Constants>> {
  static constexpr std::size_t value{Count};
};

//! @brief The count of listed positions of a pattern.
//!
//! @details The bound of every walk over the positions of a pattern, of every
//! table indexed by position, and of every merge of the positions of two
//! patterns. The count of stored elements, `Pattern.stored`, sizes the stored
//! elements and bounds every loop over them. Both counts are equal: each listed
//! position is a stored element of its own. Named, for CppCheck, which
//! misparses a member access in a template argument list.
template <auto Pattern>
inline constexpr std::size_t position_count{
    listed_count<std::remove_cvref_t<decltype(Pattern)>>::value};

//! @brief Whether a pattern stores every position: a pattern without a
//! structural zero nor a constant.
template <auto Pattern>
inline constexpr bool is_dense{position_count<Pattern> ==
                               Pattern.rows * Pattern.columns};

//! @brief The number of dimensions of a matrix of the given shape: none for a
//! singleton, one for a row or column vector, two otherwise.
template <std::size_t Rows, std::size_t Columns>
inline constexpr std::size_t rank{[] -> std::size_t {
  if constexpr ((Rows > 1) and (Columns > 1)) {
    return 2;
  } else if constexpr ((Rows == 1) and (Columns == 1)) {
    return 0;
  } else {
    return 1;
  }
}()};

//! @brief The type of the value of a structural zero in a construction from
//! every row, the result of the `_o` literal.
struct structural_zero {};

//! @brief Called by a literal that is not a decimal number: never defined, its
//! call ends the constant evaluation, and is the name the compiler's diagnostic
//! reports.
void literal_not_a_decimal();

//! @brief Called by a literal of more digits than its value is sure to round
//! only once, likewise.
void literal_too_precise();

//! @brief The value of the characters of a decimal literal.
//!
//! @details The value the compiler gives the same literal without its suffix:
//! the quotient of two integers a `double` holds exactly, a single rounding.
//! Any other literal does not compile.
[[nodiscard]] consteval auto parse(std::initializer_list<char> characters)
    -> double {
  constexpr std::uint64_t largest_exact_integer{
      std::uint64_t{1} << std::numeric_limits<double>::digits};
  constexpr double largest_exact_power{1e22};
  std::uint64_t digits{0};
  double scale{1.};
  bool point{false};

  for (const char character : characters) {
    if (character == '.') {
      point = true;
    } else if (character >= '0' and character <= '9') {
      digits = (digits * 10) + static_cast<std::uint64_t>(character - '0');
      scale *= point ? 10. : 1.;
    } else if (character != '\'') {
      literal_not_a_decimal();
    }

    if (digits > largest_exact_integer or scale > largest_exact_power) {
      literal_too_precise();
    }
  }

  // An integer of several digits and a leading zero is an octal literal.
  if (not point and characters.size() > 1 and *characters.begin() == '0') {
    literal_not_a_decimal();
  }

  return static_cast<double>(digits) / scale;
}

//! @brief Whether a type holds constants exactly: an arithmetic type, each
//! constant converting to it and back to the same representation.
template <typename Type, std::size_t Size>
[[nodiscard]] consteval auto
holds(const std::array<sparse::constant, Size> &values) -> bool {
  if constexpr (std::is_arithmetic_v<Type>) {
    for (const sparse::constant &listed : values) {
      sparse::constant held{listed};

      held.value = static_cast<double>(static_cast<Type>(listed.value));

      if (held != listed) {
        return false;
      }
    }

    return true;
  } else {
    return false;
  }
}

//! @brief The pattern storing the positions of the constants of a pattern.
template <std::size_t Rows, std::size_t Columns, std::size_t Count,
          std::size_t Constants>
  requires(Constants > 0)
[[nodiscard]] consteval auto constant_positions(
    const sparse::pattern<Rows, Columns, Count, Constants> &pattern)
    -> sparse::pattern<Rows, Columns, Constants> {
  std::array<sparse::position, Constants> positions{};

  for (std::size_t i{0}; i < Constants; ++i) {
    positions[i] = {pattern.constant_values[i].row,
                    pattern.constant_values[i].column};
  }

  return {sparse::shape<Rows, Columns>, sorted_positions, positions};
}

//! @brief The constants of a pattern, as the stored elements of a matrix: what
//! a matrix of the pattern reads where it does not store.
template <typename Type, auto Pattern>
inline constexpr auto constants{[] {
  sparse_matrix<Type, constant_positions(Pattern)> result;
  const auto elements{result.data()};

  for (std::size_t i{0}; i < Pattern.constants; ++i) {
    elements[i] = static_cast<Type>(Pattern.constant_values[i].value);
  }

  return result;
}()};

//! @brief The literal given at a linear position a pattern does not store: that
//! of its constant, or the `0_o` literal at a structural zero.
template <auto Pattern, std::size_t Position>
[[nodiscard]] consteval auto literal_at() {
  constexpr std::size_t row{Position / Pattern.columns};
  constexpr std::size_t column{Position % Pattern.columns};

  if constexpr (Pattern.constants == 0) {
    return structural_zero{};
  } else if constexpr (constant_positions(Pattern).stores(row, column)) {
    constexpr double value{
        constants<double, Pattern>.template at<row, column>()};

    return constant_value<value>{};
  } else {
    return structural_zero{};
  }
}

//! @brief Whether a given value is a literal, which is not stored.
template <typename Value>
inline constexpr bool is_literal{std::same_as<Value, structural_zero>};

template <double Value>
inline constexpr bool is_literal<constant_value<Value>>{true};

//! @brief Whether a value may be given at a linear position of a pattern: a
//! structural zero only takes the `_o` literal, a constant only takes its own
//! `_c` literal, a stored element only takes a value converting to the element
//! type without a loss.
//!
//! @details Partially specialized variable templates rather than immediately
//! invoked templated lambdas, for the constraints' evaluation by MSVC.
template <typename Value, typename Type, auto Pattern, std::size_t Position,
          bool Stored = Pattern.stores(Position / Pattern.columns,
                                       Position % Pattern.columns)>
inline constexpr bool is_given_at{is_lossless<Value, Type>};

template <typename Value, typename Type, auto Pattern, std::size_t Position>
inline constexpr bool is_given_at<Value, Type, Pattern, Position, false>{
    std::same_as<Value, decltype(literal_at<Pattern, Position>())>};

template <typename Type, auto Pattern, std::size_t Row, typename Columns,
          typename... Values>
inline constexpr bool are_given_in_row_at{false};

template <typename Type, auto Pattern, std::size_t Row, std::size_t... Columns,
          typename... Values>
inline constexpr bool are_given_in_row_at<
    Type, Pattern, Row, std::index_sequence<Columns...>, Values...>{
    (is_given_at<Values, Type, Pattern, Row * Pattern.columns + Columns> and
     ...)};

//! @brief Whether the values may be given at every column of a row of a
//! pattern, in order.
template <typename Type, auto Pattern, std::size_t Row, typename... Values>
inline constexpr bool are_given_in_row{
    are_given_in_row_at<Type, Pattern, Row, std::index_sequence_for<Values...>,
                        Values...>};

//! @brief Whether the values may be given at every position of a pattern, in
//! row-major order: the first row's columns, then the next row's.
template <typename Type, auto Pattern, typename... Values>
inline constexpr bool are_given{
    are_given_in_row_at<Type, Pattern, 0, std::index_sequence_for<Values...>,
                        Values...>};

//! @brief The count of stored elements of a row of a pattern.
template <auto Pattern, std::size_t Row>
inline constexpr std::size_t stored_in_row{[] consteval -> std::size_t {
  std::size_t count{0};

  for (std::size_t i{0}; i < position_count<Pattern>; ++i) {
    if (Pattern.positions[i].row == Row) {
      ++count;
    }
  }

  return count;
}()};

//! @brief Write a given value into the next stored element, unless it is a
//! literal: the stored elements are the given values in row-major order.
template <typename Type, std::size_t Count, typename Value>
constexpr void store_given(std::array<Type, Count> &stored, std::size_t &index,
                           const Value &value) {
  if constexpr (not is_literal<Value>) {
    stored[index] = static_cast<Type>(value);
    ++index;
  }
}

//! @brief Append the stored elements of a row to the stored elements of a
//! matrix.
template <typename Type, std::size_t Count, std::size_t RowCount>
constexpr void append_row(std::array<Type, Count> &stored, std::size_t &index,
                          const std::array<Type, RowCount> &elements) {
  for (const Type &element : elements) {
    stored[index] = element;
    ++index;
  }
}

//! @brief The stored elements of a row of a matrix, given at every column: a
//! value converting to the element type without a loss at a stored element, the
//! `0_o` literal at a structural zero, its `_c` literal at a constant.
//!
//! @details Implicitly constructed from a braced row of a matrix declaration.
template <typename Type, auto Pattern, std::size_t Row> struct row {
  //! @brief The stored elements of the row, in column order.
  std::array<Type, stored_in_row<Pattern, Row>> elements{};

  //! @brief Construct from the value of every column of the row.
  template <typename... Values>
    requires(sizeof...(Values) == Pattern.columns and
             are_given_in_row<Type, Pattern, Row, Values...>)
  constexpr explicit(false) row(const Values &...values) {
    std::size_t index{0};

    (store_given(elements, index, values), ...);
  }
};

//! @brief The count of rows of a pattern.
//!
//! @details Named, for CppCheck, which misparses a member access in a template
//! argument list.
template <auto Pattern> inline constexpr std::size_t row_count{Pattern.rows};

//! @brief The count of columns of a pattern.
//!
//! @details Named, for CppCheck, which misparses a member access in a template
//! argument list.
template <auto Pattern>
inline constexpr std::size_t column_count{Pattern.columns};

//! @brief The number of dimensions of a matrix of a pattern: none for a
//! singleton, one for a row or column vector, two otherwise.
//!
//! @details Named, for the constraints of the out-of-class member definitions,
//! which are outside the class scope, and for CppCheck.
template <auto Pattern>
inline constexpr std::size_t pattern_rank{
    rank<row_count<Pattern>, column_count<Pattern>>};

//! @brief Whether a pattern is a singleton storing its element.
template <auto Pattern>
inline constexpr bool is_stored_singleton{pattern_rank<Pattern> == 0 and
                                          Pattern.stored == 1};

//! @brief Whether a pattern is a row or column vector storing every element.
template <auto Pattern>
inline constexpr bool is_dense_vector{pattern_rank<Pattern> == 1 and
                                      is_dense<Pattern>};

//! @brief The pattern of a row or column vector storing the given indexes.
//!
//! @details Of the positions of the indexes, rather than of the indexes, so
//! that a vector of one element, a singleton, is one too. A pattern of no index
//! is the shape alone: an array of no position is not a type.
template <std::size_t Rows, std::size_t Columns, std::size_t... Indexes>
inline constexpr auto vector_pattern{[] {
  if constexpr (sizeof...(Indexes) == 0) {
    return sparse::pattern{sparse::shape<Rows, Columns>};
  } else if constexpr (Rows == 1) {
    return sparse::pattern<Rows, Columns, sizeof...(Indexes)>{
        sparse::shape<Rows, Columns>, {sparse::position{0, Indexes}...}};
  } else {
    return sparse::pattern<Rows, Columns, sizeof...(Indexes)>{
        sparse::shape<Rows, Columns>, {sparse::position{Indexes, 0}...}};
  }
}()};

//! @brief For each row of a pattern, the index of its first stored element,
//! then the count of stored elements: the stored elements of a row are
//! contiguous, from its bound to the next.
template <auto Pattern>
inline constexpr auto row_bounds{
    [] -> std::array<std::size_t, row_count<Pattern> + 1> {
      std::array<std::size_t, row_count<Pattern> + 1> result{};

      for (std::size_t row{0}; row <= Pattern.rows; ++row) {
        result[row] = Pattern.lower_bound({row, 0});
      }

      return result;
    }()};

//! @brief The column of each stored element of a pattern, a table of its own.
//!
//! @details A run-time read of a member of a pattern, a template parameter
//! object, places the whole object in the program's data: its shape, its
//! counts, and every position, rows and columns. The run-time code reads the
//! tables it needs instead, the columns here and the row bounds, never the
//! pattern.
template <auto Pattern>
inline constexpr auto columns_table{[] {
  std::array<std::size_t, position_count<Pattern>> result{};

  for (std::size_t i{0}; i < position_count<Pattern>; ++i) {
    result[i] = Pattern.positions[i].column;
  }

  return result;
}()};

//! @brief The listed index of a run-time position, its rank among the listed
//! positions, or `absent` for a structural zero or a position outside the
//! matrix: a binary search of the columns of its row, of the tables, not of the
//! pattern.
//!
//! @details A listed index, where the `index_of` member of a pattern is the
//! index of a stored element. Both are equal: each listed position is a stored
//! element of its own.
//!
//! @complexity Logarithmic in the count of stored elements of the row,
//! `O(log c)`.
template <auto Pattern>
[[nodiscard]] constexpr auto index_of(std::size_t row, std::size_t column)
    -> std::size_t {
  if constexpr (position_count<Pattern> == 0) {
    static_cast<void>(row);
    static_cast<void>(column);

    return sparse::absent;
  } else {
    constexpr const auto &bounds{row_bounds<Pattern>};
    constexpr const auto &columns{columns_table<Pattern>};

    if (row >= Pattern.rows) {
      return sparse::absent;
    }

    const std::size_t end{bounds[row + 1]};
    const std::size_t index{lower_bound(columns, bounds[row], end, column)};

    return index < end and columns[index] == column ? index : sparse::absent;
  }
}

//! @brief The storage of a matrix, and its construction from every row.
//!
//! @details The base of the matrix, so that a matrix is declared as it reads,
//! one braced list per row, with each column checked against the pattern at
//! compile time. A braced list deduces no type, so each row parameter has its
//! own row type, indexed by a class template parameter pack.
template <typename Type, auto Pattern,
          typename Rows = std::make_index_sequence<row_count<Pattern>>>
struct storage;

template <typename Type, auto Pattern, std::size_t... Rows>
struct storage<Type, Pattern, std::index_sequence<Rows...>> {
  //! @brief The stored elements, zero-initialized, in row-major order.
  std::array<Type, Pattern.stored> values{};

  //! @brief Construct a zero matrix.
  constexpr storage() = default;

  //! @brief Construct from every row, in order.
  //!
  //! @param rows The rows, each of the value of every column.
  constexpr explicit storage(const row<Type, Pattern, Rows> &...rows) {
    std::size_t index{0};

    (append_row(values, index, rows.elements), ...);
  }
};

//! @brief A growing list of positions, of a known maximum size, from which the
//! pattern of an operation's result is sized.
template <std::size_t Capacity> struct position_list {
  std::array<sparse::position, (Capacity > 0 ? Capacity : 1)> items{};
  std::size_t size{0};

  constexpr void push(sparse::position value) {
    items[size] = value;
    ++size;
  }
};

//! @brief A list of constants, in ascending order, under construction.
template <std::size_t Capacity> struct constant_list {
  //! @brief The positions of the constants.
  position_list<Capacity> positions{};

  //! @brief The values of the constants, in the order of their positions. One
  //! unused value without a capacity, as for the positions of a pattern.
  std::array<double, (Capacity > 0 ? Capacity : 1)> values{};

  //! @brief Append a constant.
  constexpr void push(sparse::position position, double value) {
    values[positions.size] = value;
    positions.push(position);
  }
};

//! @brief The pattern of the positions of a list.
//!
//! @details The list is in strictly ascending row-major order, by
//! construction: the pattern is constructed from sorted positions, not
//! verified again.
template <std::size_t Rows, std::size_t Columns, auto List>
[[nodiscard]] consteval auto to_pattern()
    -> sparse::pattern<Rows, Columns, List.size> {
  if constexpr (List.size == 0) {
    return sparse::pattern{sparse::shape<Rows, Columns>};
  } else {
    std::array<sparse::position, List.size> items{};

    for (std::size_t i{0}; i < List.size; ++i) {
      items[i] = List.items[i];
    }

    return sparse::pattern<Rows, Columns, List.size>{
        sparse::shape<Rows, Columns>, sorted_positions, items};
  }
}

//! @brief Merge two patterns, keeping the positions of both, or only those in
//! common, in ascending order.
template <auto Lhs, auto Rhs, bool KeepAll>
[[nodiscard]] consteval auto merge_positions() {
  position_list<position_count<Lhs> + position_count<Rhs>> list;
  std::size_t i{0};
  std::size_t j{0};

  while (i < position_count<Lhs> || j < position_count<Rhs>) {
    if (j == position_count<Rhs> ||
        (i < position_count<Lhs> && Lhs.positions[i] < Rhs.positions[j])) {
      if constexpr (KeepAll) {
        list.push(Lhs.positions[i]);
      }
      ++i;
    } else if (i == position_count<Lhs> ||
               Rhs.positions[j] < Lhs.positions[i]) {
      if constexpr (KeepAll) {
        list.push(Rhs.positions[j]);
      }
      ++j;
    } else {
      list.push(Lhs.positions[i]);
      ++i;
      ++j;
    }
  }

  return list;
}

//! @brief The pattern storing every element of a pattern, its constants
//! included: the pattern itself, without a constant.
template <auto Pattern>
inline constexpr auto materialized_pattern{[] {
  if constexpr (Pattern.constants == 0) {
    return Pattern;
  } else {
    return to_pattern<
        row_count<Pattern>, column_count<Pattern>,
        merge_positions<Pattern, constant_positions(Pattern), true>()>();
  }
}()};

//! @brief For each stored element of a pattern, the index of its position in
//! the transposed pattern.
//!
//! @details A counting sort of the positions by column: ascending rows within
//! each column are already what the transposed row-major order requires.
//! Linear in the count of stored elements and of columns, rather than a pass
//! over the stored elements for each column, which exceeds Clang's default
//! constant evaluation step limit on large patterns.
template <auto Pattern>
inline constexpr auto transpose_places{[] {
  std::array<std::size_t, column_count<Pattern> + 1> next{};

  for (std::size_t i{0}; i < position_count<Pattern>; ++i) {
    ++next[Pattern.positions[i].column + 1];
  }

  for (std::size_t column{0}; column < Pattern.columns; ++column) {
    next[column + 1] += next[column];
  }

  std::array<std::size_t, position_count<Pattern>> result{};

  for (std::size_t i{0}; i < position_count<Pattern>; ++i) {
    result[i] = next[Pattern.positions[i].column];
    ++next[Pattern.positions[i].column];
  }

  return result;
}()};

//! @brief The positions of a transposed pattern, in ascending order.
template <auto Pattern> [[nodiscard]] consteval auto transpose_positions() {
  position_list<position_count<Pattern>> list;

  for (std::size_t i{0}; i < position_count<Pattern>; ++i) {
    list.items[transpose_places<Pattern>[i]] = {Pattern.positions[i].column,
                                                Pattern.positions[i].row};
  }

  list.size = position_count<Pattern>;

  return list;
}

//! @brief Whether a pattern stores every position of another, of the same
//! shape.
//!
//! @details A merge of the positions, linear rather than a lookup each, and
//! without constructing their intersection.
template <auto Outer, auto Inner>
inline constexpr bool lists_positions{[] -> bool {
  std::size_t j{0};

  for (std::size_t i{0}; i < position_count<Inner>; ++i) {
    while ((j < position_count<Outer>) &&
           (Outer.positions[j] < Inner.positions[i])) {
      ++j;
    }

    if ((j == position_count<Outer>) ||
        (Outer.positions[j] != Inner.positions[i])) {
      return false;
    }
  }

  return true;
}()};

//! @brief Whether a pattern is square and stores the transposed position of
//! each of its positions.
//!
//! @details Each position is compared to the one at the index of its
//! transposed position: the pattern equals its transposition. Linear, without
//! constructing the transposed pattern.
template <auto Pattern>
inline constexpr bool lists_transposed{[] -> bool {
  if (Pattern.rows != Pattern.columns) {
    return false;
  }

  for (std::size_t i{0}; i < position_count<Pattern>; ++i) {
    const sparse::position place{Pattern.positions[i]};

    if (Pattern.positions[transpose_places<Pattern>[i]] !=
        sparse::position{place.column, place.row}) {
      return false;
    }
  }

  return true;
}()};

//! @brief Whether the constants of patterns can be combined in an element type,
//! which holds each of them.
//!
//! @details Patterns without a constant need no type. A constraint tests that
//! first, and does not name this value for them: every value named after a
//! pattern costs MSVC memory.
template <typename Type, auto... Patterns>
inline constexpr bool is_foldable{
    (holds<Type>(Patterns.constant_values) and ...)};

//! @brief Called by constants overflowing a floating-point element type, as an
//! integer one does: never defined, its call ends the constant evaluation, and
//! is the name the compiler's diagnostic reports.
void constant_overflow();

//! @brief The computed values a constant can hold: a `double` of the same
//! value.
//!
//! @details The others, of an extended precision or of a large integer, are
//! left to the run time.
template <typename Type, auto Pattern>
[[nodiscard]] consteval auto
held_constants(const sparse_matrix<Type, Pattern> &computed) {
  constexpr double integer_limit{9007199254740992.};
  constant_list<position_count<Pattern>> list;
  const auto elements{computed.data()};

  for (std::size_t i{0}; i < Pattern.stored; ++i) {
    const auto value{static_cast<double>(elements[i])};

    if constexpr (std::floating_point<Type>) {
      constexpr Type infinity{std::numeric_limits<Type>::infinity()};

      if (not(-infinity < elements[i] and elements[i] < infinity)) {
        constant_overflow();
      }

      if (static_cast<Type>(value) == elements[i]) {
        list.push(Pattern.positions[i], value);
      }
    } else if (-integer_limit < value and value < integer_limit) {
      list.push(Pattern.positions[i], value);
    }
  }

  return list;
}

//! @brief The pattern of a result: the given constants, and a stored element at
//! each other position of a pattern.
template <auto Pattern, auto Constants>
[[nodiscard]] consteval auto with_constants() {
  constexpr auto stored{[] {
    position_list<position_count<Pattern>> list;
    std::size_t next{0};

    for (std::size_t i{0}; i < position_count<Pattern>; ++i) {
      if (next < Constants.positions.size and
          Constants.positions.items[next] == Pattern.positions[i]) {
        ++next;
      } else {
        list.push(Pattern.positions[i]);
      }
    }

    return list;
  }()};
  constexpr auto places{
      to_pattern<row_count<Pattern>, column_count<Pattern>, stored>()};

  if constexpr (Constants.positions.size == 0) {
    return places;
  } else {
    std::array<sparse::constant, Constants.positions.size> values{};

    for (std::size_t i{0}; i < Constants.positions.size; ++i) {
      values[i].row = Constants.positions.items[i].row;
      values[i].column = Constants.positions.items[i].column;
      values[i].value = Constants.values[i];
    }

    return sparse::pattern<row_count<Pattern>, column_count<Pattern>,
                           stored.size, Constants.positions.size>{
        sorted_positions, places, values};
  }
}

//! @brief The count of elementary products of a matrix product.
template <auto Lhs, auto Rhs>
inline constexpr std::size_t term_count{[] -> std::size_t {
  constexpr const auto &bounds{row_bounds<Rhs>};
  std::size_t result{0};

  for (std::size_t i{0}; i < position_count<Lhs>; ++i) {
    const std::size_t row{Lhs.positions[i].column};

    result += bounds[row + 1] - bounds[row];
  }

  return result;
}()};

//! @brief The count of 64-bit words of a row of reached columns.
template <auto Pattern>
inline constexpr std::size_t word_count{(Pattern.columns + 63) / 64};

//! @brief For each row of a matrix product, the set of its columns reached by
//! at least one term, a bit per column.
//!
//! @details A row of the product reaches the union of the rows of `Rhs` that
//! the stored elements of the same row of `Lhs` select. Linear in the count of
//! stored elements of both patterns, a word of columns at a time, rather than
//! in the count of terms, which exceeds Clang's default constant evaluation
//! step limit on large patterns.
template <auto Lhs, auto Rhs> [[nodiscard]] consteval auto reached_columns() {
  using row_set = std::array<std::uint64_t, word_count<Rhs>>;

  std::array<row_set, row_count<Rhs>> selected{};

  for (std::size_t i{0}; i < position_count<Rhs>; ++i) {
    const auto [row, column]{Rhs.positions[i]};

    selected[row][column / 64] |= std::uint64_t{1} << (column % 64);
  }

  std::array<row_set, row_count<Lhs>> result{};

  for (std::size_t i{0}; i < position_count<Lhs>; ++i) {
    const auto [row, inner]{Lhs.positions[i]};

    for (std::size_t word{0}; word < word_count<Rhs>; ++word) {
      result[row][word] |= selected[inner][word];
    }
  }

  return result;
}

//! @brief The count of positions reached by at least one term of a matrix
//! product.
template <auto Lhs, auto Rhs>
inline constexpr std::size_t product_position_count{[] -> std::size_t {
  std::size_t result{0};

  for (const auto &row : reached_columns<Lhs, Rhs>()) {
    for (const std::uint64_t word : row) {
      result += static_cast<std::size_t>(std::popcount(word));
    }
  }

  return result;
}()};

//! @brief The positions reached by at least one term of a matrix product.
template <auto Lhs, auto Rhs> [[nodiscard]] consteval auto product_positions() {
  position_list<product_position_count<Lhs, Rhs>> list;
  const auto reached{reached_columns<Lhs, Rhs>()};

  for (std::size_t row{0}; row < Lhs.rows; ++row) {
    for (std::size_t column{0}; column < Rhs.columns; ++column) {
      if (((reached[row][column / 64] >> (column % 64)) & 1U) != 0) {
        list.push({row, column});
      }
    }
  }

  return list;
}

//! @brief The pattern of a matrix product, of the stored elements of its
//! factors alone.
//!
//! @details That of `sparse::pattern_product` without its element type: the
//! same value for every type, computed once.
template <auto Lhs, auto Rhs>
inline constexpr auto structural_product{
    to_pattern<row_count<Lhs>, column_count<Rhs>,
               product_positions<Lhs, Rhs>()>()};

//! @brief For each position of `To`, its stored element index in `From`, or
//! `absent`.
//!
//! @details Both patterns store their positions in ascending order: a single
//! merge of their positions finds every index, linear in their counts of
//! stored elements, rather than a search per position, which exceeds Clang's
//! default constant evaluation step limit on large patterns.
template <auto From, auto To>
inline constexpr auto projection{[] {
  std::array<std::size_t, position_count<To>> result{};
  std::size_t index{0};

  for (std::size_t i{0}; i < position_count<To>; ++i) {
    while ((index < position_count<From>) and
           (From.positions[index] < To.positions[i])) {
      ++index;
    }

    result[i] = (index < position_count<From>) and
                        (From.positions[index] == To.positions[i])
                    ? index
                    : sparse::absent;
  }

  return result;
}()};

//! @brief The positions of a matrix product of constants that no stored element
//! of either factor reaches.
template <auto Lhs, auto Rhs>
[[nodiscard]] consteval auto constant_product_positions() {
  constexpr const auto &places{
      structural_product<constant_positions(Lhs), constant_positions(Rhs)>};
  constexpr const auto &reached_by_lhs{
      projection<structural_product<Lhs, materialized_pattern<Rhs>>, places>};
  constexpr const auto &reached_by_rhs{
      projection<structural_product<materialized_pattern<Lhs>, Rhs>, places>};
  position_list<position_count<places>> list;

  for (std::size_t i{0}; i < position_count<places>; ++i) {
    if (reached_by_lhs[i] == sparse::absent and
        reached_by_rhs[i] == sparse::absent) {
      list.push(places.positions[i]);
    }
  }

  return list;
}

//! @brief The pattern of the positions of a matrix product of constants that no
//! stored element of either factor reaches.
template <auto Lhs, auto Rhs>
inline constexpr auto constant_product_pattern{
    to_pattern<row_count<Lhs>, column_count<Rhs>,
               constant_product_positions<Lhs, Rhs>()>()};

//! @brief The matrix product of the constants of two patterns, at the positions
//! no stored element reaches.
//!
//! @details The elementary products of a position accumulate in the order of
//! the run-time product, the first one starting it, and round as they do. Those
//! of the other positions are not computed: an integer overflow of their own,
//! which the stored element may compensate, would end the compilation. They are
//! walked a row at a time, rather than searched for each position, within the
//! compilers' limits of constant evaluation for large products.
template <typename Type, auto Lhs, auto Rhs>
[[nodiscard]] consteval auto constant_product() {
  constexpr const auto &result_pattern{constant_product_pattern<Lhs, Rhs>};
  constexpr const auto &result_bounds{row_bounds<result_pattern>};
  constexpr const auto &lhs_bounds{row_bounds<constant_positions(Lhs)>};
  constexpr const auto &rhs_bounds{row_bounds<constant_positions(Rhs)>};
  sparse_matrix<Type, result_pattern> result;
  std::array<bool, position_count<result_pattern>> started{};
  const auto elements{result.data()};
  const auto lhs_elements{constants<Type, Lhs>.data()};
  const auto rhs_elements{constants<Type, Rhs>.data()};

  for (std::size_t row{0}; row < row_count<Lhs>; ++row) {
    std::array<std::size_t, column_count<Rhs>> indexes{};

    indexes.fill(sparse::absent);

    for (std::size_t i{result_bounds[row]}; i < result_bounds[row + 1]; ++i) {
      indexes[result_pattern.positions[i].column] = i;
    }

    for (std::size_t i{lhs_bounds[row]}; i < lhs_bounds[row + 1]; ++i) {
      const std::size_t inner{Lhs.constant_values[i].column};

      for (std::size_t j{rhs_bounds[inner]}; j < rhs_bounds[inner + 1]; ++j) {
        const std::size_t index{indexes[Rhs.constant_values[j].column]};

        if (index == sparse::absent) {
          continue;
        }

        if (started[index]) {
          elements[index] += lhs_elements[i] * rhs_elements[j];
        } else {
          elements[index] = lhs_elements[i] * rhs_elements[j];
          started[index] = true;
        }
      }
    }
  }

  return result;
}

//! @brief An elementary product of a matrix product, or of a dot product: the
//! index of the result element it accumulates into, and the indexes of its two
//! factors. Or an element of an element-wise operation: the index of its result
//! element, and the indexes of its two operands.
struct term {
  std::size_t result{0};
  std::size_t lhs{0};
  std::size_t rhs{0};
};

//! @brief The most elementary products a fold expression expands.
//!
//! @details An operation expands its table of elementary products at compile
//! time, each product a separate expression of compile-time indexes, in fold
//! expressions of at most this many products: Clang 20 rejects a fold
//! expression beyond its expression nesting limit, 256, and each fold
//! expression is one instantiation, so the compile-time cost stays linear in
//! the products.
inline constexpr std::size_t fold_size{256};

//! @brief The count of fold expressions expanding the given count of products.
template <std::size_t Count>
inline constexpr std::size_t fold_count{(Count + fold_size - 1) / fold_size};

//! @brief The count of products of the given fold expression of the given
//! count of products.
template <std::size_t Count, std::size_t Fold>
inline constexpr std::size_t fold_term_count{
    Count - (Fold * fold_size) < fold_size ? Count - (Fold * fold_size)
                                           : fold_size};

//! @brief The matrix storing every element of a matrix: itself, without a
//! constant.
template <typename Type, auto Pattern>
  requires(Pattern.constants == 0)
[[nodiscard]] constexpr auto
materialized(const sparse_matrix<Type, Pattern> &value)
    -> const sparse_matrix<Type, Pattern> & {
  return value;
}

//! @brief Copy the stored elements of a matrix into the matrix storing its
//! constants too, each copy an expression of compile-time indexes.
template <typename Type, auto Pattern, auto To, std::size_t... Elements>
constexpr void materialize_fold(sparse_matrix<Type, To> &result,
                                const sparse_matrix<Type, Pattern> &value,
                                std::index_sequence<Elements...> elements) {
  static_cast<void>(value);
  static_cast<void>(elements);

  ((result.data()[projection<To, Pattern>[Elements]] = value.data()[Elements]),
   ...);
}

//! @brief The matrix storing every element of a matrix, its constants included.
//!
//! @details The operand of an operation on every element, stored or constant,
//! which then computes as if each was stored. It starts as a matrix known at
//! compile time, whose constants the compilers propagate into the operation. A
//! small matrix expands its copies at compile time, in a single fold
//! expression, within Clang's expression nesting limit; a larger one loops.
template <typename Type, auto Pattern>
  requires(Pattern.constants > 0)
[[nodiscard]] constexpr auto
materialized(const sparse_matrix<Type, Pattern> &value)
    -> sparse_matrix<Type, materialized_pattern<Pattern>> {
  constexpr sparse_matrix<Type, materialized_pattern<Pattern>> initial{
      constants<Type, Pattern>};
  sparse_matrix<Type, materialized_pattern<Pattern>> result{initial};

  if constexpr (Pattern.stored <= fold_size) {
    materialize_fold(result, value, std::make_index_sequence<Pattern.stored>{});
  } else {
    constexpr const auto &indexes{
        projection<materialized_pattern<Pattern>, Pattern>};
    const auto elements{value.data()};
    const auto result_elements{result.data()};

    for (std::size_t i{0}; i < Pattern.stored; ++i) {
      result_elements[indexes[i]] = elements[i];
    }
  }

  return result;
}

//! @brief The counts of positions of a pattern stored by both of two other
//! patterns, by the left one only, and by the right one only.
struct stored_counts {
  std::size_t both{0};
  std::size_t lhs_only{0};
  std::size_t rhs_only{0};
};

//! @brief The counts of positions of `To` stored by both `Lhs` and `Rhs`, by
//! `Lhs` only, and by `Rhs` only.
template <auto Lhs, auto Rhs, auto To>
inline constexpr stored_counts stored_count{[] -> stored_counts {
  constexpr const auto &lhs_indexes{projection<Lhs, To>};
  constexpr const auto &rhs_indexes{projection<Rhs, To>};
  stored_counts result{};

  for (std::size_t i{0}; i < position_count<To>; ++i) {
    const bool in_lhs{lhs_indexes[i] != sparse::absent};
    const bool in_rhs{rhs_indexes[i] != sparse::absent};

    if (in_lhs and in_rhs) {
      ++result.both;
    } else if (in_lhs) {
      ++result.lhs_only;
    } else if (in_rhs) {
      ++result.rhs_only;
    }
  }

  return result;
}()};

//! @brief The elements of an element-wise operation, grouped by the operands
//! storing them.
template <stored_counts Counts> struct stored_table {
  std::array<term, Counts.both> both{};
  std::array<term, Counts.lhs_only> lhs_only{};
  std::array<term, Counts.rhs_only> rhs_only{};
};

//! @brief The positions of `To` stored by both `Lhs` and `Rhs`, by `Lhs` only,
//! and by `Rhs` only: for each, its stored element index in `To`, in `Lhs`, and
//! in `Rhs`, an index of an operand not storing it being `absent`.
//!
//! @details An element-wise operation walks each group, with no run-time branch
//! on `absent`, and never reads an `absent` index.
template <auto Lhs, auto Rhs, auto To>
inline constexpr auto stored_terms{[] {
  constexpr const auto &lhs_indexes{projection<Lhs, To>};
  constexpr const auto &rhs_indexes{projection<Rhs, To>};
  stored_table<stored_count<Lhs, Rhs, To>> result{};
  stored_counts index{};

  for (std::size_t i{0}; i < position_count<To>; ++i) {
    const term element{
        .result = i, .lhs = lhs_indexes[i], .rhs = rhs_indexes[i]};
    const bool in_lhs{element.lhs != sparse::absent};
    const bool in_rhs{element.rhs != sparse::absent};

    if (in_lhs and in_rhs) {
      result.both[index.both] = element;
      ++index.both;
    } else if (in_lhs) {
      result.lhs_only[index.lhs_only] = element;
      ++index.lhs_only;
    } else if (in_rhs) {
      result.rhs_only[index.rhs_only] = element;
      ++index.rhs_only;
    }
  }

  return result;
}()};

//! @brief Copy the stored elements of a matrix from another storing them, each
//! copy an expression of compile-time indexes.
template <typename Type, auto Pattern, auto From, std::size_t... Elements>
constexpr void narrow_fold(sparse_matrix<Type, Pattern> &result,
                           const sparse_matrix<Type, From> &value,
                           std::index_sequence<Elements...> elements) {
  static_cast<void>(result);
  static_cast<void>(value);
  static_cast<void>(elements);

  ((result.data()[Elements] =
        value.data()[projection<From, Pattern>[Elements]]),
   ...);
}

//! @brief The matrix of a pattern, from the matrix storing every element of it:
//! its stored elements alone, as the pattern has its constants.
//!
//! @details The compilers do not compute the elements a small matrix drops: its
//! copies expand at compile time, as those of `materialized`.
template <auto Pattern, typename Type>
[[nodiscard]] constexpr auto
narrowed(const sparse_matrix<Type, materialized_pattern<Pattern>> &value)
    -> sparse_matrix<Type, Pattern> {
  sparse_matrix<Type, Pattern> result;

  if constexpr (Pattern.stored <= fold_size) {
    narrow_fold(result, value, std::make_index_sequence<Pattern.stored>{});
  } else {
    constexpr const auto &indexes{
        projection<materialized_pattern<Pattern>, Pattern>};
    const auto elements{value.data()};
    const auto result_elements{result.data()};

    for (std::size_t i{0}; i < Pattern.stored; ++i) {
      result_elements[i] = elements[indexes[i]];
    }
  }

  return result;
}

//! @brief The position along a vector of the given stored element.
template <auto Pattern>
[[nodiscard]] constexpr auto vector_index(std::size_t i) -> std::size_t {
  return (Pattern.positions[i].row * Pattern.columns) +
         Pattern.positions[i].column;
}

//! @brief The elementary products of the dot product of two vectors, of the
//! same size and of any orientation.
template <auto Lhs, auto Rhs>
inline constexpr auto dot_terms{[] {
  constexpr std::size_t count{[] -> std::size_t {
    std::size_t result{0};

    for (std::size_t i{0}, j{0};
         (i < position_count<Lhs>) && (j < position_count<Rhs>);) {
      if (vector_index<Lhs>(i) < vector_index<Rhs>(j)) {
        ++i;
      } else if (vector_index<Rhs>(j) < vector_index<Lhs>(i)) {
        ++j;
      } else {
        ++result;
        ++i;
        ++j;
      }
    }

    return result;
  }()};
  std::array<term, count> result{};
  std::size_t index{0};

  for (std::size_t i{0}, j{0};
       (i < position_count<Lhs>) && (j < position_count<Rhs>);) {
    if (vector_index<Lhs>(i) < vector_index<Rhs>(j)) {
      ++i;
    } else if (vector_index<Rhs>(j) < vector_index<Lhs>(i)) {
      ++j;
    } else {
      result[index] = {.result = index, .lhs = i, .rhs = j};
      ++index;
      ++i;
      ++j;
    }
  }

  return result;
}()};

//! @brief A maximum matching of the rows and the columns of a pattern: the row
//! matched to each column, or `absent`, and the count of matched pairs.
template <std::size_t Columns> struct matching {
  std::array<std::size_t, Columns> row{};
  std::size_t size{0};
};

//! @brief Match a row to a column, by an augmenting path: a breadth-first
//! search of the columns reachable from the row through the rows of the columns
//! already matched, until a column not matched, then the reassignment of the
//! columns of the path, each to the row it was reached from.
template <auto Pattern>
[[nodiscard]] consteval auto augment(std::size_t start,
                                     matching<Pattern.columns> &matched)
    -> bool {
  std::array<bool, Pattern.columns> visited{};
  std::array<std::size_t, Pattern.columns> previous{};
  std::array<std::size_t, Pattern.columns> queue{};
  std::size_t head{0};
  std::size_t tail{0};
  std::size_t row{start};
  std::size_t from{sparse::absent};

  while (row != sparse::absent) {
    const std::size_t end{Pattern.lower_bound({row + 1, 0})};

    for (std::size_t i{Pattern.lower_bound({row, 0})}; i < end; ++i) {
      const std::size_t column{Pattern.positions[i].column};

      if (not visited[column]) {
        visited[column] = true;
        previous[column] = from;

        if (matched.row[column] == sparse::absent) {
          for (std::size_t current{column}; current != sparse::absent;
               current = previous[current]) {
            matched.row[current] = previous[current] == sparse::absent
                                       ? start
                                       : matched.row[previous[current]];
          }

          return true;
        }

        queue[tail] = column;
        ++tail;
      }
    }

    row = sparse::absent;

    if (head < tail) {
      from = queue[head];
      row = matched.row[from];
      ++head;
    }
  }

  return false;
}

//! @brief A maximum matching of the rows and the columns of a pattern.
//!
//! @details The stored diagonal positions are matched first, so that a pattern
//! storing its diagonal keeps it, then each row left is matched by an
//! augmenting path.
template <auto Pattern>
[[nodiscard]] consteval auto maximum_matching() -> matching<Pattern.columns> {
  matching<Pattern.columns> result{};
  std::array<bool, Pattern.rows> placed{};

  for (std::size_t column{0}; column < Pattern.columns; ++column) {
    result.row[column] = sparse::absent;
  }

  for (std::size_t row{0}; row < Pattern.rows; ++row) {
    if (row < Pattern.columns && Pattern.stores(row, row)) {
      result.row[row] = row;
      placed[row] = true;
      ++result.size;
    }
  }

  for (std::size_t row{0}; row < Pattern.rows; ++row) {
    if (not placed[row] && augment<Pattern>(row, result)) {
      ++result.size;
    }
  }

  return result;
}

//! @brief The block triangular form of the system `x * rhs = lhs`, of a square
//! denominator of full structural rank, read as the system `rhsᵀ * xᵀ = lhsᵀ`
//! of an equation per column of the denominator and an unknown per row.
//!
//! @details Each unknown is matched to an equation storing it, the diagonal of
//! the permuted system. An unknown depends on the other unknowns its matched
//! equation stores. The blocks are the strongly connected components of these
//! dependencies, listed in the order of their solution: a block only depends
//! on the blocks before it.
template <std::size_t Size> struct block_triangular {
  //! @brief The equation, the column of the denominator, of each unknown.
  std::array<std::size_t, Size> equation{};

  //! @brief The unknowns, block by block, in the order of their solution.
  std::array<std::size_t, Size> order{};

  //! @brief The index of each unknown in the order.
  std::array<std::size_t, Size> rank{};

  //! @brief The block of each unknown.
  std::array<std::size_t, Size> block{};

  //! @brief The index in the order of the first unknown of each block, and the
  //! end of the last block.
  std::array<std::size_t, Size + 1> begin{};

  //! @brief The count of blocks.
  std::size_t blocks{0};
};

//! @brief The state of the search for the strongly connected components of the
//! dependencies of the unknowns: Tarjan's algorithm.
template <std::size_t Size> struct component_search {
  std::array<std::size_t, Size> index{};
  std::array<std::size_t, Size> lowest{};
  std::array<bool, Size> stacked{};
  std::array<std::size_t, Size> stack{};
  std::size_t stack_size{0};
  std::size_t visits{0};
  std::size_t ordered{0};
};

//! @brief Number an unknown in the order of its visit, and stack it.
template <std::size_t Size>
consteval void enter_component(std::size_t unknown,
                               component_search<Size> &search) {
  ++search.visits;
  search.index[unknown] = search.visits;
  search.lowest[unknown] = search.visits;
  search.stack[search.stack_size] = unknown;
  ++search.stack_size;
  search.stacked[unknown] = true;
}

//! @brief Close the block of an unknown, the first visited of its block: its
//! unknowns are the stacked ones down to it, ordered ascending.
template <std::size_t Size>
consteval void close_component(std::size_t unknown,
                               component_search<Size> &search,
                               block_triangular<Size> &result) {
  const std::size_t first{search.ordered};
  std::size_t member{sparse::absent};

  result.begin[result.blocks] = first;

  while (member != unknown) {
    --search.stack_size;
    member = search.stack[search.stack_size];
    search.stacked[member] = false;
    result.order[search.ordered] = member;
    result.block[member] = result.blocks;
    ++search.ordered;
  }

  // The unknowns of a block in ascending order: the elimination of a block
  // follows the order of the system.
  for (std::size_t i{first + 1}; i < search.ordered; ++i) {
    const std::size_t moved{result.order[i]};
    std::size_t j{i};

    while (j > first && result.order[j - 1] > moved) {
      result.order[j] = result.order[j - 1];
      --j;
    }

    result.order[j] = moved;
  }

  for (std::size_t i{first}; i < search.ordered; ++i) {
    result.rank[result.order[i]] = i;
  }

  ++result.blocks;
  result.begin[result.blocks] = search.ordered;
}

//! @brief Visit an unknown and its dependencies, the columns of the transposed
//! denominator its matched equation stores, depth first, closing a block at
//! its first visited unknown once its dependencies are closed.
//!
//! @details The depth-first search keeps its own stack of the unknowns being
//! visited, and of the next dependency of each, rather than recursing.
template <auto Transposed>
consteval void visit_component(std::size_t root,
                               component_search<Transposed.rows> &search,
                               block_triangular<Transposed.rows> &result) {
  std::array<std::size_t, Transposed.rows> visiting{};
  std::array<std::size_t, Transposed.rows> next{};
  std::size_t depth{1};

  enter_component(root, search);
  visiting[0] = root;
  next[0] = Transposed.lower_bound({result.equation[root], 0});

  while (depth > 0) {
    const std::size_t unknown{visiting[depth - 1]};
    const std::size_t end{
        Transposed.lower_bound({result.equation[unknown] + 1, 0})};

    if (next[depth - 1] < end) {
      const std::size_t dependency{
          Transposed.positions[next[depth - 1]].column};

      ++next[depth - 1];

      if (search.index[dependency] == 0) {
        enter_component(dependency, search);
        visiting[depth] = dependency;
        next[depth] = Transposed.lower_bound({result.equation[dependency], 0});
        ++depth;
      } else if (search.stacked[dependency] &&
                 search.index[dependency] < search.lowest[unknown]) {
        search.lowest[unknown] = search.index[dependency];
      }
    } else {
      if (search.lowest[unknown] == search.index[unknown]) {
        close_component(unknown, search, result);
      }

      --depth;

      if (depth > 0 &&
          search.lowest[unknown] < search.lowest[visiting[depth - 1]]) {
        search.lowest[visiting[depth - 1]] = search.lowest[unknown];
      }
    }
  }
}

//! @brief The block triangular form of the division by a square matrix of the
//! pattern, of full structural rank.
template <auto Pattern>
inline constexpr auto block_triangular_form{[] consteval {
  constexpr auto transposed{to_pattern<Pattern.columns, Pattern.rows,
                                       transpose_positions<Pattern>()>()};
  constexpr auto matched{maximum_matching<Pattern>()};
  block_triangular<Pattern.rows> result{};
  component_search<Pattern.rows> search{};

  for (std::size_t column{0}; column < Pattern.columns; ++column) {
    result.equation[matched.row[column]] = column;
  }

  for (std::size_t unknown{0}; unknown < Pattern.rows; ++unknown) {
    if (search.index[unknown] == 0) {
      visit_component<transposed>(unknown, search, result);
    }
  }

  return result;
}()};

//! @brief The rows of the quotient `x` of `x * rhs = lhs` storing each of its
//! columns, the unknowns.
//!
//! @details An unknown is reached from the columns of the numerator its matched
//! equation stores, and from the unknowns it depends on. The unknowns of a
//! block depend on each other: they are reached alike.
template <auto Lhs, auto Rhs>
inline constexpr auto quotient_reach{[] {
  constexpr auto form{block_triangular_form<Rhs>};
  constexpr auto transposed{
      to_pattern<Rhs.columns, Rhs.rows, transpose_positions<Rhs>()>()};
  constexpr auto lhs_transposed{
      to_pattern<Lhs.columns, Lhs.rows, transpose_positions<Lhs>()>()};
  std::array<std::array<bool, Lhs.rows>, Rhs.rows> result{};

  for (std::size_t block{0}; block < form.blocks; ++block) {
    std::array<bool, Lhs.rows> reached{};

    for (std::size_t k{form.begin[block]}; k < form.begin[block + 1]; ++k) {
      const std::size_t equation{form.equation[form.order[k]]};
      const std::size_t lhs_end{lhs_transposed.lower_bound({equation + 1, 0})};
      const std::size_t end{transposed.lower_bound({equation + 1, 0})};

      for (std::size_t i{lhs_transposed.lower_bound({equation, 0})};
           i < lhs_end; ++i) {
        reached[lhs_transposed.positions[i].column] = true;
      }

      for (std::size_t i{transposed.lower_bound({equation, 0})}; i < end; ++i) {
        const std::size_t dependency{transposed.positions[i].column};

        for (std::size_t row{0}; row < Lhs.rows; ++row) {
          reached[row] = reached[row] || result[dependency][row];
        }
      }
    }

    for (std::size_t k{form.begin[block]}; k < form.begin[block + 1]; ++k) {
      result[form.order[k]] = reached;
    }
  }

  return result;
}()};

//! @brief The positions of the quotient `x` of `x * rhs = lhs`, in ascending
//! order.
template <auto Lhs, auto Rhs>
[[nodiscard]] consteval auto quotient_positions() {
  constexpr auto reached{quotient_reach<Lhs, Rhs>};
  position_list<Lhs.rows * Rhs.columns> list;

  for (std::size_t row{0}; row < Lhs.rows; ++row) {
    for (std::size_t column{0}; column < Rhs.columns; ++column) {
      if (reached[column][row]) {
        list.push({row, column});
      }
    }
  }

  return list;
}

//! @brief For each row of the Cholesky factor of a pattern, the set of its
//! columns, a bit per column.
//!
//! @details The up-looking symbolic factorization: a row of the factor stores
//! its diagonal, and the columns reached from each column of the lower triangle
//! of the same row of the pattern, by climbing the elimination tree, built
//! along the way, up to the row or to a column already reached for that row.
//! The climbs of a row never visit a column twice: the computation is linear in
//! the stored positions of the factor.
template <auto Pattern> [[nodiscard]] consteval auto cholesky_columns() {
  using row_set = std::array<std::uint64_t, word_count<Pattern>>;

  std::array<row_set, row_count<Pattern>> result{};
  std::array<std::size_t, row_count<Pattern>> parent{};
  std::array<std::size_t, row_count<Pattern>> reached_by{};

  for (std::size_t row{0}; row < Pattern.rows; ++row) {
    const std::size_t end{Pattern.lower_bound({row + 1, 0})};

    parent[row] = sparse::absent;
    reached_by[row] = row;

    for (std::size_t i{Pattern.lower_bound({row, 0})};
         i < end && Pattern.positions[i].column < row; ++i) {
      for (std::size_t column{Pattern.positions[i].column};
           reached_by[column] != row; column = parent[column]) {
        if (parent[column] == sparse::absent) {
          parent[column] = row;
        }

        reached_by[column] = row;
        result[row][column / 64] |= std::uint64_t{1} << (column % 64);
      }
    }

    result[row][row / 64] |= std::uint64_t{1} << (row % 64);
  }

  return result;
}

//! @brief The count of positions of the Cholesky factor of a pattern.
template <auto Pattern>
inline constexpr std::size_t cholesky_position_count{[] -> std::size_t {
  std::size_t result{0};

  for (const auto &row : cholesky_columns<Pattern>()) {
    for (const std::uint64_t word : row) {
      result += static_cast<std::size_t>(std::popcount(word));
    }
  }

  return result;
}()};

//! @brief The positions of the Cholesky factor of a pattern, in ascending
//! order.
template <auto Pattern> [[nodiscard]] consteval auto cholesky_positions() {
  position_list<cholesky_position_count<Pattern>> list;
  const auto reached{cholesky_columns<Pattern>()};

  for (std::size_t row{0}; row < Pattern.rows; ++row) {
    for (std::size_t column{0}; column <= row; ++column) {
      if (((reached[row][column / 64] >> (column % 64)) & 1U) != 0) {
        list.push({row, column});
      }
    }
  }

  return list;
}

//! @brief The absolute value, without a hosted implementation.
template <typename Type>
[[nodiscard]] constexpr auto absolute(const Type &value) -> Type {
  return value < Type{} ? -value : value;
}

//! @brief The square root, without a hosted implementation or at compile time
//! by Newton's method, descending from above the root.
//!
//! @note The result is not guaranteed to be identical to the last digit to
//! that of `std::sqrt`.
template <std::floating_point Type>
[[nodiscard]] constexpr auto square_root(Type value) -> Type {
#if __STDC_HOSTED__
  if (not std::is_constant_evaluated()) {
    return std::sqrt(value);
  }
#endif

  // A zero, a negative, a not-a-number, or an infinite value has no iteration.
  if (not(value > Type{0}) || value > std::numeric_limits<Type>::max()) {
    return value;
  }

  Type estimate{value < Type{1} ? Type{1} : value};
  Type next{(estimate + (value / estimate)) / Type{2}};

  // The estimates decrease strictly until the root, where the iteration stops.
  while (next < estimate) {
    estimate = next;
    next = (estimate + (value / estimate)) / Type{2};
  }

  return estimate;
}
} // namespace fcarouge::sparse_linear_algebra::internal

#endif // FCAROUGE_SPARSE_LINEAR_ALGEBRA_INTERNAL_UTILITY_HPP
