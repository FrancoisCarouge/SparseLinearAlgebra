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

#ifndef FCAROUGE_SPARSE_LINEAR_ALGEBRA_INTERNAL_CONSTANT_HPP
#define FCAROUGE_SPARSE_LINEAR_ALGEBRA_INTERNAL_CONSTANT_HPP

//! @file
//!
//! @brief The operations of patterns with constants, from those of patterns of
//! stored elements only.
//!
//! @details An operand with constants is read as a matrix storing every listed
//! position, its constants written as literal values, and the operation is the
//! one of such matrices: the same operations, in the same order. The library
//! never removes one, a product by a zero included. The compilers do, when the
//! removal preserves the value: a product by one, not by zero, which a
//! not-a-number or an infinity makes a not-a-number.

#include "fcarouge/sparse_linear_algebra/internal/utility.hpp"
#include "fcarouge/sparse_linear_algebra/pattern.hpp"
#include "fcarouge/sparse_linear_algebra_forward.hpp"

#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>

namespace fcarouge::sparse_linear_algebra::internal {
//! @brief The pattern of the listed positions of a pattern, each a stored
//! element.
template <auto Pattern>
inline constexpr auto listed_pattern{[] {
  if constexpr (has_constants(Pattern)) {
    return sparse::pattern<row_count<Pattern>, column_count<Pattern>,
                           position_count<Pattern>>{
        sparse::shape<row_count<Pattern>, column_count<Pattern>>,
        sorted_positions, Pattern.positions};
  } else {
    return Pattern;
  }
}()};

//! @brief Whether the constants of patterns can be combined in an element type:
//! without a constant, no type is needed.
template <typename Type, typename... Patterns>
[[nodiscard]] consteval auto is_foldable(const Patterns &...patterns) -> bool {
  return (not has_constants(patterns) and ...) or
         (std::is_arithmetic_v<Type> and
          (holds_constants<Type>(patterns) and ...));
}

//! @brief The positions of the stored elements of a pattern, in ascending
//! order.
template <auto Pattern> [[nodiscard]] consteval auto stored_positions() {
  position_list<position_count<Pattern>> list;

  for (std::size_t i{0}; i < position_count<Pattern>; ++i) {
    if (not listed_constants<Pattern>[i].known) {
      list.push(Pattern.positions[i]);
    }
  }

  return list;
}

//! @brief The pattern of the stored elements of a pattern, without its
//! constants.
template <auto Pattern>
inline constexpr auto stored_pattern{[] {
  if constexpr (has_constants(Pattern)) {
    return to_pattern<row_count<Pattern>, column_count<Pattern>,
                      stored_positions<Pattern>()>();
  } else {
    return Pattern;
  }
}()};

//! @brief For each stored element of a pattern, its listed index.
template <auto Pattern>
inline constexpr auto stored_indexes{
    projection<listed_pattern<Pattern>, stored_pattern<Pattern>>};

//! @brief For each listed position of a pattern, the index of its stored
//! element, or `absent` for a constant.
template <auto Pattern>
inline constexpr auto stored_ranks{
    projection<stored_pattern<Pattern>, listed_pattern<Pattern>>};

//! @brief The value of each listed constant of a pattern, and a zero for each
//! stored element, in the element type.
template <typename Type, auto Pattern>
inline constexpr auto typed_constants{
    []() -> std::array<Type, position_count<Pattern>> {
      std::array<Type, position_count<Pattern>> result{};

      for (std::size_t i{0}; i < position_count<Pattern>; ++i) {
        result[i] = static_cast<Type>(listed_constants<Pattern>[i].value);
      }

      return result;
    }()};

//! @brief A listed position to read: the index of its stored element, or its
//! constant.
struct operand {
  //! @brief The index of the stored element, or `absent` for a constant.
  std::size_t rank{sparse::absent};

  //! @brief The value of the constant, or a zero for a stored element.
  double constant{0.};
};

//! @brief Each listed position of a pattern, to read.
template <auto Pattern>
inline constexpr auto operands{
    []() -> std::array<operand, position_count<Pattern>> {
      std::array<operand, position_count<Pattern>> result{};

      for (std::size_t i{0}; i < position_count<Pattern>; ++i) {
        result[i] = {.rank = stored_ranks<Pattern>[i],
                     .constant = listed_constants<Pattern>[i].value};
      }

      return result;
    }()};

//! @brief The value of a position to read, of the stored elements of its
//! matrix.
//!
//! @details A function of the position alone, not of the pattern: the positions
//! of the pattern would be a part of the name of each of the reads.
template <operand Operand, typename Type, std::size_t Size>
[[nodiscard]] constexpr auto
read_operand(const std::span<const Type, Size> &elements) -> Type {
  if constexpr (Operand.rank == sparse::absent) {
    static_cast<void>(elements);

    return static_cast<Type>(Operand.constant);
  } else {
    return elements[Operand.rank];
  }
}

//! @brief The value of a listed position: the stored element, or the constant.
template <std::size_t Index, typename Type, auto Pattern>
[[nodiscard]] constexpr auto
listed_element(const sparse_matrix<Type, Pattern> &value) -> Type {
  constexpr std::size_t rank{stored_ranks<Pattern>[Index]};

  if constexpr (rank == sparse::absent) {
    static_cast<void>(value);

    return typed_constants<Type, Pattern>[Index];
  } else {
    return value.data()[rank];
  }
}

//! @brief Whether an operation reads the listed positions of its operands, of
//! the given count, in a single fold expression: with a constant, and within
//! Clang's expression nesting limit.
//!
//! @details The one choice between the two evaluations of an operation, made in
//! the internal function that computes it, never in the public one. Expanded, a
//! constant is a literal value the compilers simplify. A loop over a copy of
//! the listed positions, `listed`, computes the same values, and GCC neither
//! unrolls it at `-O2` nor always removes the copy: it is several times slower
//! on small matrices. Without a constant, `listed` is the matrix itself, and
//! the loop is that of its stored elements.
template <std::size_t Count, auto... Patterns>
inline constexpr bool is_expanded{(has_constants(Patterns) or ...) and
                                  Count <= fold_size};

//! @brief The value of a listed position known at run time only: the stored
//! element, or the constant, or a zero for a structural zero, `absent`.
template <typename Type, auto Pattern>
[[nodiscard]] constexpr auto
read_listed(const sparse_matrix<Type, Pattern> &value, std::size_t index)
    -> Type {
  if constexpr (not has_constants(Pattern)) {
    const auto elements{value.data()};

    return index == sparse::absent ? Type{} : elements[index];
  } else if (index == sparse::absent) {
    return Type{};
  } else if constexpr (Pattern.stored == 0) {
    static_cast<void>(value);

    return typed_constants<Type, Pattern>[index];
  } else {
    constexpr const auto &constants{typed_constants<Type, Pattern>};
    constexpr const auto &ranks{stored_ranks<Pattern>};
    const std::size_t rank{ranks[index]};

    // Compared to the bound rather than to `absent`: GCC then proves the read
    // in bounds, and does not warn of it at `-O3`.
    return rank < Pattern.stored ? value.data()[rank] : constants[index];
  }
}

//! @brief The sum of the absolute values of each row, or of each column, of a
//! matrix of constants, in the order of the listed positions.
//!
//! @param value The matrix.
//! @param elements The indexes of the listed positions.
//!
//! @tparam ByRow Whether the sums are of the rows, rather than of the columns.
template <bool ByRow, typename Type, auto Pattern, std::size_t... Elements>
[[nodiscard]] constexpr auto
absolute_sums(const sparse_matrix<Type, Pattern> &value,
              std::index_sequence<Elements...> elements)
    -> std::array<Type, ByRow ? row_count<Pattern> : column_count<Pattern>> {
  static_cast<void>(elements);

  std::array<Type, ByRow ? row_count<Pattern> : column_count<Pattern>> sums{};

  ((sums[ByRow ? Pattern.positions[Elements].row
               : Pattern.positions[Elements].column] +=
    absolute(listed_element<Elements>(value))),
   ...);

  return sums;
}

//! @brief The matrix of every listed position, stored: each copy an expression
//! of compile-time indexes, through which the compilers propagate the
//! constants.
template <typename Type, auto Pattern, std::size_t... Elements>
[[nodiscard]] constexpr auto
listed_fold(const sparse_matrix<Type, Pattern> &value,
            std::index_sequence<Elements...> elements)
    -> sparse_matrix<Type, listed_pattern<Pattern>> {
  static_cast<void>(elements);

  sparse_matrix<Type, listed_pattern<Pattern>> result;

  ((result.data()[Elements] = listed_element<Elements>(value)), ...);

  return result;
}

//! @brief The matrix of every listed position, stored: the matrix itself,
//! without a constant.
template <typename Type, sparsity_pattern auto Pattern>
  requires(not has_constants(Pattern))
[[nodiscard]] constexpr auto listed(const sparse_matrix<Type, Pattern> &value)
    -> const sparse_matrix<Type, Pattern> & {
  return value;
}

//! @brief The matrix of every listed position, stored.
template <typename Type, sparsity_pattern auto Pattern>
  requires(has_constants(Pattern))
[[nodiscard]] constexpr auto listed(const sparse_matrix<Type, Pattern> &value)
    -> sparse_matrix<Type, listed_pattern<Pattern>> {
  // A single fold expression, within Clang's expression nesting limit; a larger
  // matrix loops.
  if constexpr (position_count<Pattern> <= fold_size) {
    return listed_fold(value,
                       std::make_index_sequence<position_count<Pattern>>{});
  } else {
    constexpr const auto &indexes{stored_indexes<Pattern>};
    constexpr const auto &constants{typed_constants<Type, Pattern>};
    sparse_matrix<Type, listed_pattern<Pattern>> result;

    for (std::size_t i{0}; i < position_count<Pattern>; ++i) {
      result.data()[i] = constants[i];
    }

    std::size_t index{0};

    for (const Type &element : value.data()) {
      result.data()[indexes[index]] = element;
      ++index;
    }

    return result;
  }
}

//! @brief The stored elements of a pattern, from the matrix of its listed
//! positions, in a single fold expression.
template <auto To, typename Type, auto From, std::size_t... Elements>
[[nodiscard]] constexpr auto
narrow_fold(const sparse_matrix<Type, From> &value,
            std::index_sequence<Elements...> elements)
    -> sparse_matrix<Type, To> {
  static_cast<void>(value);
  static_cast<void>(elements);

  sparse_matrix<Type, To> result;

  ((result.data()[Elements] = value.data()[stored_indexes<To>[Elements]]), ...);

  return result;
}

//! @brief The matrix of a pattern, from the matrix of its listed positions: the
//! matrix itself, without a constant.
template <auto To, typename Type, auto From>
  requires(not has_constants(To))
[[nodiscard]] constexpr auto narrow(const sparse_matrix<Type, From> &value)
    -> const sparse_matrix<Type, From> & {
  return value;
}

//! @brief The matrix of a pattern, from the matrix of its listed positions: the
//! values at its constants are dropped, the pattern holding them.
template <auto To, typename Type, auto From>
  requires(has_constants(To))
[[nodiscard]] constexpr auto narrow(const sparse_matrix<Type, From> &value)
    -> sparse_matrix<Type, To> {
  if constexpr (To.stored <= fold_size) {
    return narrow_fold<To>(value, std::make_index_sequence<To.stored>{});
  } else {
    constexpr const auto &indexes{stored_indexes<To>};
    sparse_matrix<Type, To> result;

    for (std::size_t i{0}; i < To.stored; ++i) {
      result.data()[i] = value.data()[indexes[i]];
    }

    return result;
  }
}

//! @brief Convert a stored element of a matrix from the listed position of
//! another, or keep the zero of a structural zero, `absent`.
template <std::size_t Index, typename Type, typename OtherType, auto Other>
constexpr void convert_element(Type &element,
                               const sparse_matrix<OtherType, Other> &other) {
  if constexpr (Index == sparse::absent) {
    static_cast<void>(element);
    static_cast<void>(other);
  } else {
    element = static_cast<Type>(listed_element<Index>(other));
  }
}

//! @brief Convert the stored elements of a matrix from the listed positions of
//! another, in a single fold expression.
template <auto Pattern, typename Type, std::size_t Size, typename OtherType,
          auto Other, std::size_t... Elements>
constexpr void convert_fold(std::array<Type, Size> &values,
                            const sparse_matrix<OtherType, Other> &other,
                            std::index_sequence<Elements...> elements) {
  static_cast<void>(values);
  static_cast<void>(other);
  static_cast<void>(elements);

  (convert_element<projection<Other, stored_pattern<Pattern>>[Elements]>(
       values[Elements], other),
   ...);
}

//! @brief Convert the stored elements of a matrix from the listed positions of
//! another.
template <auto Pattern, typename Type, std::size_t Size, typename OtherType,
          auto Other>
constexpr void convert(std::array<Type, Size> &values,
                       const sparse_matrix<OtherType, Other> &other) {
  if constexpr (not has_constants(Other) and not has_constants(Pattern)) {
    constexpr const auto &table{stored_terms<Other, Pattern, Pattern>};
    const auto other_elements{other.data()};

    for (const term &element : table.both) {
      values[element.result] = static_cast<Type>(other_elements[element.lhs]);
    }
  } else if constexpr (Pattern.stored <= fold_size) {
    convert_fold<Pattern>(values, other,
                          std::make_index_sequence<Pattern.stored>{});
  } else {
    constexpr const auto &indexes{projection<Other, stored_pattern<Pattern>>};

    for (std::size_t i{0}; i < Pattern.stored; ++i) {
      if (indexes[i] < position_count<Other>) {
        values[i] = static_cast<Type>(read_listed(other, indexes[i]));
      }
    }
  }
}

//! @brief Whether the constants of a pattern keep their values in another: each
//! constant of the outer pattern is the same constant of the inner one.
template <auto Inner, auto Outer>
inline constexpr bool keeps_constants{[] -> bool {
  if constexpr (has_constants(Outer)) {
    constexpr const auto &indexes{projection<Inner, Outer>};

    for (std::size_t i{0}; i < position_count<Outer>; ++i) {
      if (listed_constants<Outer>[i].known and
          (indexes[i] == sparse::absent or
           not(listed_constants<Inner>[indexes[i]] ==
               listed_constants<Outer>[i]))) {
        return false;
      }
    }
  }

  return true;
}()};

//! @brief Called by a constant overflowing the element type: never defined, its
//! call ends the constant evaluation, and is the name the compiler's diagnostic
//! reports.
void constant_overflow();

//! @brief Whether a computed value is a constant a pattern can hold, a `double`
//! of the same value.
//!
//! @details A value it cannot hold, of an extended precision or of a large
//! integer, is not folded: its position is stored, and computed at run time. A
//! value overflowing to an infinity does not compile: a compiler may accept it,
//! and the infinity would then be silent.
template <typename Type>
[[nodiscard]] consteval auto is_held(const Type &value) -> bool {
  if constexpr (std::floating_point<Type>) {
    if (value > std::numeric_limits<Type>::max() or
        value < std::numeric_limits<Type>::lowest()) {
      constant_overflow();
    }

    return static_cast<Type>(static_cast<double>(value)) == value;
  } else {
    constexpr int digits{std::numeric_limits<double>::digits};

    if constexpr (std::numeric_limits<Type>::digits <= digits) {
      return true;
    } else {
      constexpr Type limit{Type{1} << digits};

      if constexpr (std::numeric_limits<Type>::is_signed) {
        return value <= limit and value >= -limit;
      } else {
        return value <= limit;
      }
    }
  }
}

//! @brief The matrix of the constants of a pattern, of zeros for its stored
//! elements.
template <typename Type, auto Pattern>
[[nodiscard]] consteval auto constants_of()
    -> sparse_matrix<Type, listed_pattern<Pattern>> {
  return listed(sparse_matrix<Type, Pattern>{});
}

//! @brief The matrix of the constants of a pattern, beside another of the same
//! shape: of zeros for its stored elements, and for its constants where the
//! other stores an element.
//!
//! @details The operand of an element-wise operation folded at compile time: a
//! position either operand stores is computed at run time, its folded value
//! unused, and computed here of zeros only, which cannot overflow an integer
//! type.
template <typename Type, auto Pattern, auto Other>
[[nodiscard]] consteval auto constants_beside()
    -> sparse_matrix<Type, listed_pattern<Pattern>> {
  constexpr const auto &stored_beside{
      projection<stored_pattern<Other>, listed_pattern<Pattern>>};
  sparse_matrix<Type, listed_pattern<Pattern>> result{
      constants_of<Type, Pattern>()};

  for (std::size_t i{0}; i < position_count<Pattern>; ++i) {
    if (stored_beside[i] != sparse::absent) {
      result.data()[i] = Type{};
    }
  }

  return result;
}

//! @brief The positions of a matrix product a stored element of either factor
//! reaches, computed at run time.
template <auto Lhs, auto Rhs>
inline constexpr auto reached_product{[] {
  constexpr auto lhs_reached{to_pattern<
      row_count<Lhs>, column_count<Rhs>,
      product_positions<stored_pattern<Lhs>, listed_pattern<Rhs>>()>()};
  constexpr auto rhs_reached{to_pattern<
      row_count<Lhs>, column_count<Rhs>,
      product_positions<listed_pattern<Lhs>, stored_pattern<Rhs>>()>()};

  return to_pattern<row_count<Lhs>, column_count<Rhs>,
                    merge_positions<lhs_reached, rhs_reached, true>()>();
}()};

//! @brief The matrix product of the constants of two patterns, at each position
//! no stored element reaches, and of zeros elsewhere.
//!
//! @details The terms of a position are summed in the order of the run-time
//! product, the first assigned, as a stored product would compute them. A
//! position a stored element reaches is computed at run time: its terms of
//! constants are not summed here, wherever the stored element is among them, as
//! their partial sums may overflow an integer type where the run-time sum does
//! not. The elementary products are walked a row at a time, rather than
//! searched for each position, within the compilers' constant evaluation limits
//! for as large a product as the run-time one.
template <typename Type, auto Lhs, auto Rhs>
[[nodiscard]] consteval auto product_of_constants() {
  constexpr auto lhs_listed{listed_pattern<Lhs>};
  constexpr auto rhs_listed{listed_pattern<Rhs>};
  constexpr auto result_pattern{
      to_pattern<row_count<Lhs>, column_count<Rhs>,
                 product_positions<lhs_listed, rhs_listed>()>()};
  constexpr const auto &reached{
      projection<reached_product<Lhs, Rhs>, result_pattern>};
  constexpr const auto &lhs_values{typed_constants<Type, Lhs>};
  constexpr const auto &rhs_values{typed_constants<Type, Rhs>};
  constexpr const auto &lhs_bounds{row_bounds<lhs_listed>};
  constexpr const auto &rhs_bounds{row_bounds<rhs_listed>};
  constexpr const auto &bounds{row_bounds<result_pattern>};
  sparse_matrix<Type, result_pattern> result{};
  std::array<bool, position_count<result_pattern>> started{};
  std::array<std::size_t, column_count<Rhs>> places{};
  const auto elements{result.data()};

  for (std::size_t row{0}; row < row_count<Lhs>; ++row) {
    for (std::size_t i{bounds[row]}; i < bounds[row + 1]; ++i) {
      places[result_pattern.positions[i].column] = i;
    }

    for (std::size_t lhs{lhs_bounds[row]}; lhs < lhs_bounds[row + 1]; ++lhs) {
      const std::size_t inner{Lhs.positions[lhs].column};

      for (std::size_t rhs{rhs_bounds[inner]}; rhs < rhs_bounds[inner + 1];
           ++rhs) {
        const std::size_t place{places[Rhs.positions[rhs].column]};

        if (reached[place] != sparse::absent) {
          continue;
        }

        if (started[place]) {
          elements[place] += lhs_values[lhs] * rhs_values[rhs];
        } else {
          elements[place] = lhs_values[lhs] * rhs_values[rhs];
          started[place] = true;
        }
      }
    }
  }

  return result;
}

//! @brief For each position of a result, whether it is a constant, that no
//! stored element reaches, and its value.
template <auto Reached, typename Type, auto Result>
[[nodiscard]] consteval auto
known_constants(const sparse_matrix<Type, Result> &values) {
  std::array<listed_constant, position_count<Result>> known{};

  for (std::size_t i{0}; i < position_count<Result>; ++i) {
    if (projection<Reached, Result>[i] == sparse::absent and
        is_held(values.data()[i])) {
      known[i] = {.known = true,
                  .value = static_cast<double>(values.data()[i])};
    }
  }

  return known;
}

//! @brief Whether any position is a constant.
template <std::size_t Size>
[[nodiscard]] consteval auto
is_any_known(const std::array<listed_constant, Size> &known) -> bool {
  bool result{false};

  for (const listed_constant &constant : known) {
    result = result or constant.known;
  }

  return result;
}

//! @brief The pattern of a result: a constant at each position no stored
//! element reaches.
//!
//! @details The value of a constant is that of the operation itself, evaluated
//! at compile time in the element type of the matrices: the rounding of each of
//! its steps is the one of the run time. A zero value is a constant like any
//! other, not a structural zero: a later product by it is computed.
//!
//! @param operation The operation on the constants of its operands, without a
//! state, as its result is needed to name the type of the pattern: a result
//! without a constant is a pattern without constants.
//!
//! @tparam Reached The pattern of the positions a stored element reaches.
template <auto Reached, typename Operation>
[[nodiscard]] consteval auto
fold_constants([[maybe_unused]] const Operation &operation) {
  constexpr auto values{Operation{}()};
  constexpr auto result{decltype(values)::structure};

  if constexpr (position_count<result> == 0) {
    return result;
  } else {
    constexpr auto known{known_constants<Reached>(values)};

    if constexpr (is_any_known(known)) {
      return sparse::pattern<row_count<result>, column_count<result>,
                             position_count<result>, true>{
          sparse::shape<row_count<result>, column_count<result>>,
          sorted_positions, result.positions, known};
    } else {
      return result;
    }
  }
}
} // namespace fcarouge::sparse_linear_algebra::internal

#endif // FCAROUGE_SPARSE_LINEAR_ALGEBRA_INTERNAL_CONSTANT_HPP
