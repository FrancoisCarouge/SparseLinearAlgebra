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

#ifndef FCAROUGE_SPARSE_LINEAR_ALGEBRA_INTERNAL_STRUCTURE_HPP
#define FCAROUGE_SPARSE_LINEAR_ALGEBRA_INTERNAL_STRUCTURE_HPP

//! @file
//! @brief The structure of the result of an operation on a pattern with
//! structural constants or shared elements, found from the symbolic terms of
//! its elements, and the evaluation of such an operation through its patterns
//! of positions only.

#include "fcarouge/sparse_linear_algebra/internal/utility.hpp"
#include "fcarouge/sparse_linear_algebra/pattern.hpp"
#include "fcarouge/sparse_linear_algebra_forward.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace fcarouge::sparse_linear_algebra::internal {
//! @brief The positions listed by a pattern.
template <auto Pattern> [[nodiscard]] consteval auto listed_positions() {
  position_list<position_count<Pattern>> list;

  for (std::size_t i{0}; i < position_count<Pattern>; ++i) {
    list.push(Pattern.positions[i]);
  }

  return list;
}

//! @brief The pattern of the listed positions of a pattern, each a stored
//! element of its own: the same pattern, for one of stored elements of their
//! own only.
template <auto Pattern>
inline constexpr auto support{
    to_pattern<Pattern.rows, Pattern.columns, listed_positions<Pattern>()>()};

//! @brief A symbol of the symbolic value of an element: a stored element of an
//! operand, conjugated or not, or a scalar operand.
struct symbol {
  //! @brief The operand.
  std::size_t operand{0};

  //! @brief The stored element of the operand.
  std::size_t slot{0};

  //! @brief Whether the stored element is conjugated.
  bool conjugated{false};

  [[nodiscard]] friend constexpr auto operator==(const symbol &lhs,
                                                 const symbol &rhs)
      -> bool = default;

  [[nodiscard]] friend constexpr auto operator<(const symbol &lhs,
                                                const symbol &rhs) -> bool {
    if (lhs.operand != rhs.operand) {
      return lhs.operand < rhs.operand;
    }

    if (lhs.slot != rhs.slot) {
      return lhs.slot < rhs.slot;
    }

    return not lhs.conjugated and rhs.conjugated;
  }
};

//! @brief The most symbols of a symbolic term: a product of two elements, or
//! of an element and a scalar.
inline constexpr std::size_t symbol_capacity{2};

//! @brief A symbolic term: an integer coefficient times a product of symbols,
//! none for a structural constant.
struct symbolic_term {
  //! @brief The integer coefficient.
  std::int64_t coefficient{0};

  //! @brief The count of symbols.
  std::size_t count{0};

  //! @brief The symbols, in ascending order once canonical.
  std::array<symbol, symbol_capacity> symbols{};

  //! @brief Whether two terms are of the same symbols.
  [[nodiscard]] constexpr auto same_symbols(const symbolic_term &other) const
      -> bool {
    if (count != other.count) {
      return false;
    }

    for (std::size_t i{0}; i < count; ++i) {
      if (symbols[i] != other.symbols[i]) {
        return false;
      }
    }

    return true;
  }

  //! @brief The order of the symbols of terms: by count, then the symbols.
  [[nodiscard]] constexpr auto before(const symbolic_term &other) const
      -> bool {
    if (count != other.count) {
      return count < other.count;
    }

    for (std::size_t i{0}; i < count; ++i) {
      if (symbols[i] != other.symbols[i]) {
        return symbols[i] < other.symbols[i];
      }
    }

    return false;
  }
};

//! @brief The symbolic value of an element: a sum of terms.
template <std::size_t Capacity> struct term_list {
  //! @brief The count of terms.
  std::size_t size{0};

  //! @brief The terms.
  std::array<symbolic_term, (Capacity > 0 ? Capacity : 1)> items{};

  //! @brief Append a term.
  constexpr void push(const symbolic_term &value) {
    items[size] = value;
    ++size;
  }

  //! @brief Whether the value is a structural constant: no term of a symbol.
  [[nodiscard]] constexpr auto is_constant() const -> bool {
    for (std::size_t i{0}; i < size; ++i) {
      if (items[i].count > 0) {
        return false;
      }
    }

    return true;
  }

  //! @brief The value of a structural constant.
  [[nodiscard]] constexpr auto constant_value() const -> std::int64_t {
    std::int64_t result{0};

    for (std::size_t i{0}; i < size; ++i) {
      result += items[i].coefficient;
    }

    return result;
  }

  //! @brief The lexicographic order of the values: by size, then the terms.
  [[nodiscard]] constexpr auto before(const term_list &other) const -> bool {
    if (size != other.size) {
      return size < other.size;
    }

    for (std::size_t i{0}; i < size; ++i) {
      if (not items[i].same_symbols(other.items[i])) {
        return items[i].before(other.items[i]);
      }

      if (items[i].coefficient != other.items[i].coefficient) {
        return items[i].coefficient < other.items[i].coefficient;
      }
    }

    return false;
  }

  //! @brief Whether the values are the same.
  [[nodiscard]] constexpr auto same(const term_list &other) const -> bool {
    return not before(other) and not other.before(*this);
  }
};

//! @brief The symbolic term of the element of a position of an operand, if
//! not a structural zero.
consteval void push_element(auto &list, const sparse::element &value,
                            std::size_t operand, std::int64_t sign) {
  if (value.constant) {
    if (value.value != 0) {
      list.push({.coefficient = sign * value.value});
    }
  } else {
    list.push({.coefficient = value.negated ? -sign : sign,
               .count = 1,
               .symbols = {symbol{.operand = operand,
                                  .slot = value.slot,
                                  .conjugated = value.conjugated}}});
  }
}

//! @brief The product of two symbolic terms.
[[nodiscard]] consteval auto multiply(const symbolic_term &lhs,
                                      const symbolic_term &rhs)
    -> symbolic_term {
  symbolic_term result{lhs};

  result.coefficient *= rhs.coefficient;

  for (std::size_t i{0}; i < rhs.count; ++i) {
    result.symbols[result.count] = rhs.symbols[i];
    ++result.count;
  }

  return result;
}

//! @brief The canonical form of a symbolic value: the symbols of each term in
//! ascending order, as multiplication commutes, the terms in ascending order
//! and those of the same symbols merged, as addition commutes. A merged term
//! of a zero coefficient is kept: a cancellation is not a structural zero.
template <std::size_t Capacity>
[[nodiscard]] consteval auto canonical(term_list<Capacity> value)
    -> term_list<Capacity> {
  for (std::size_t t{0}; t < value.size; ++t) {
    symbolic_term &item{value.items[t]};

    if (item.count == symbol_capacity and item.symbols[1] < item.symbols[0]) {
      const symbol first{item.symbols[0]};

      item.symbols[0] = item.symbols[1];
      item.symbols[1] = first;
    }
  }

  for (std::size_t t{1}; t < value.size; ++t) {
    const symbolic_term item{value.items[t]};
    std::size_t u{t};

    for (; u > 0 and item.before(value.items[u - 1]); --u) {
      value.items[u] = value.items[u - 1];
    }

    value.items[u] = item;
  }

  term_list<Capacity> result;

  for (std::size_t t{0}; t < value.size; ++t) {
    if (result.size > 0 and
        result.items[result.size - 1].same_symbols(value.items[t])) {
      result.items[result.size - 1].coefficient += value.items[t].coefficient;
    } else {
      result.push(value.items[t]);
    }
  }

  return result;
}

//! @brief A symbolic value negated, conjugated, or both, in canonical form.
template <std::size_t Capacity>
[[nodiscard]] consteval auto transformed(term_list<Capacity> value,
                                         bool negated, bool conjugated)
    -> term_list<Capacity> {
  for (std::size_t t{0}; t < value.size; ++t) {
    symbolic_term &item{value.items[t]};

    if (negated) {
      item.coefficient = -item.coefficient;
    }

    if (conjugated) {
      for (std::size_t i{0}; i < item.count; ++i) {
        item.symbols[i].conjugated = not item.symbols[i].conjugated;
      }
    }
  }

  return canonical(value);
}

//! @brief How the positions of the result of an operation read their values:
//! the structural zeros, the structural constants, and for each other
//! position, the first position of its stored element and how it reads it.
template <std::size_t Size> struct layout {
  std::array<bool, (Size > 0 ? Size : 1)> zero{};
  std::array<bool, (Size > 0 ? Size : 1)> constant{};
  std::array<std::int64_t, (Size > 0 ? Size : 1)> value{};
  std::array<std::size_t, (Size > 0 ? Size : 1)> first{};
  std::array<bool, (Size > 0 ? Size : 1)> negated{};
  std::array<bool, (Size > 0 ? Size : 1)> conjugated{};
  std::size_t listed{0};
};

//! @brief The layout of the result of an operation, from the symbolic values
//! of the positions of its pattern of positions only: a value of constants
//! only is a structural constant, a zero a structural zero, and positions of
//! the same value up to a negation, a conjugation, or both, share a stored
//! element.
//!
//! @details Each value's key is the least of its four transformed canonical
//! forms, and the positions sorted by key, stably, by merges: those of a key
//! share the stored element of the first of them in row-major order.
//!
//! @complexity Linearithmic in the count of positions, times the count `v` of
//! terms of a value, `O(rc log(rc) v)`, at compile time.
template <typename Operation>
inline constexpr auto structure_layout{[] {
  constexpr auto positions{Operation::positions};
  constexpr std::size_t size{position_count<positions>};
  constexpr std::size_t capacity{Operation::capacity};

  layout<size> result;
  std::array<term_list<capacity>, (size > 0 ? size : 1)> keys{};
  std::array<bool, (size > 0 ? size : 1)> key_negated{};
  std::array<bool, (size > 0 ? size : 1)> key_conjugated{};
  std::array<std::size_t, (size > 0 ? size : 1)> order{};
  std::size_t variables{0};

  for (std::size_t p{0}; p < size; ++p) {
    const term_list<capacity> value{canonical(Operation::terms(p))};

    if (value.is_constant()) {
      result.value[p] = value.constant_value();
      result.zero[p] = result.value[p] == 0;
      result.constant[p] = not result.zero[p];
    } else {
      keys[p] = value;

      for (std::size_t t{1}; t < 4; ++t) {
        const bool negated{(t & 1U) != 0};
        const bool conjugated{(t & 2U) != 0};
        const term_list<capacity> other{
            transformed(value, negated, conjugated)};

        if (other.before(keys[p])) {
          keys[p] = other;
          key_negated[p] = negated;
          key_conjugated[p] = conjugated;
        }
      }

      order[variables] = p;
      ++variables;
    }

    result.listed += result.zero[p] ? std::size_t{0} : std::size_t{1};
  }

  // A stable bottom-up merge sort of the positions of a variable value by key.
  std::array<std::size_t, (size > 0 ? size : 1)> buffer{};

  for (std::size_t width{1}; width < variables; width *= 2) {
    for (std::size_t begin{0}; begin < variables; begin += 2 * width) {
      const std::size_t middle{begin + width < variables ? begin + width
                                                         : variables};
      const std::size_t end{
          begin + (2 * width) < variables ? begin + (2 * width) : variables};
      std::size_t i{begin};
      std::size_t j{middle};

      for (std::size_t k{begin}; k < end; ++k) {
        if (i < middle and
            (j >= end or not keys[order[j]].before(keys[order[i]]))) {
          buffer[k] = order[i];
          ++i;
        } else {
          buffer[k] = order[j];
          ++j;
        }
      }
    }

    for (std::size_t k{0}; k < variables; ++k) {
      order[k] = buffer[k];
    }
  }

  for (std::size_t k{0}; k < variables; ++k) {
    const std::size_t p{order[k]};
    const std::size_t first{(k > 0 and keys[order[k - 1]].same(keys[p]))
                                ? result.first[order[k - 1]]
                                : p};

    result.first[p] = first;
    result.negated[p] = key_negated[p] != key_negated[first];
    result.conjugated[p] = key_conjugated[p] != key_conjugated[first];
  }

  return result;
}()};

//! @brief A part of the symbolic value of a position of an element-wise
//! result: the element of one operand at that position, a structural constant
//! or a stored element, signed by the operation.
struct part {
  bool present{false};
  bool constant{false};
  std::int64_t value{0};
  std::size_t operand{0};
  std::size_t slot{0};
  bool negated{false};
  bool conjugated{false};

  [[nodiscard]] friend constexpr auto operator==(const part &lhs,
                                                 const part &rhs)
      -> bool = default;
};

//! @brief The part of the element of an operand, negated or not: no part for a
//! structural zero.
[[nodiscard]] consteval auto part_of(const sparse::element &value,
                                     std::size_t operand, bool negated)
    -> part {
  if (value.constant) {
    return value.value == 0
               ? part{}
               : part{.present = true,
                      .constant = true,
                      .value = negated ? -value.value : value.value};
  }

  return {.present = true,
          .operand = operand,
          .slot = value.slot,
          .negated = value.negated != negated,
          .conjugated = value.conjugated};
}

//! @brief A part negated, conjugated, or both: a constant is real.
[[nodiscard]] consteval auto transformed(part value, bool negated,
                                         bool conjugated) -> part {
  if (value.constant) {
    value.value = negated ? -value.value : value.value;
  } else if (value.present) {
    value.negated = value.negated != negated;
    value.conjugated = value.conjugated != conjugated;
  }

  return value;
}

//! @brief The layout of the result of an element-wise operation, or of an
//! operation of one operand, of at most two parts per position: positions
//! share a stored element when their parts are the same up to a negation, a
//! conjugation when the operation allows it, or both.
//!
//! @details Two positions sharing a value read the same stored element of an
//! operand: each position is only compared to the first positions of the
//! groups of its first stored element, rather than to every position.
//!
//! @complexity Linear in the count of positions, times the count `g` of
//! groups of a stored element, `O(rc g)`, at compile time.
template <typename Operation>
inline constexpr auto grouped_layout{[] {
  constexpr auto positions{Operation::positions};
  constexpr std::size_t size{position_count<positions>};
  constexpr std::size_t anchors{Operation::anchors + 1};

  layout<size> result;
  std::array<std::array<part, 2>, (size > 0 ? size : 1)> parts{};
  std::array<std::size_t, anchors> head{};
  std::array<std::size_t, (size > 0 ? size : 1)> next{};

  for (std::size_t &value : head) {
    value = sparse::absent;
  }

  for (std::size_t p{0}; p < size; ++p) {
    parts[p] = Operation::parts(p);

    std::size_t anchor{sparse::absent};
    std::int64_t constant{0};

    for (const part &item : parts[p]) {
      if (item.present and item.constant and not Operation::scaled) {
        constant += item.value;
      } else if (item.present and anchor == sparse::absent) {
        // The anchor of a scaled constant is the last, shared by all.
        anchor = item.constant ? anchors - 1
                               : Operation::anchor(item.operand, item.slot);
      }
    }

    if (anchor == sparse::absent) {
      result.value[p] = constant;
      result.zero[p] = constant == 0;
      result.constant[p] = constant != 0;
      result.listed += constant == 0 ? std::size_t{0} : std::size_t{1};
      continue;
    }

    bool found{false};

    for (std::size_t first{head[anchor]}; first != sparse::absent and not found;
         first = next[first]) {
      for (std::size_t t{0}; t < (Operation::conjugable ? 4U : 2U); ++t) {
        const bool negated{(t & 1U) != 0};
        const bool conjugated{(t & 2U) != 0};

        if (transformed(parts[first][0], negated, conjugated) == parts[p][0] and
            transformed(parts[first][1], negated, conjugated) == parts[p][1]) {
          result.first[p] = first;
          result.negated[p] = negated;
          result.conjugated[p] = conjugated;
          found = true;
          break;
        }
      }
    }

    if (not found) {
      result.first[p] = p;
      next[p] = head[anchor];
      head[anchor] = p;
    }

    ++result.listed;
  }

  return result;
}()};

//! @brief The layout of the result of an operation: by symbolic values for a
//! matrix product.
//!
//! @details A class template binding the layout directly, rather than a
//! function returning it: MSVC does not evaluate a reference to a variable
//! template returned by a constant evaluation ("a read of an uninitialized
//! symbol").
template <typename Operation> struct operation_layout {
  static constexpr const auto &value{structure_layout<Operation>};
};

//! @brief The layout of the result of an operation by groups of parts.
template <typename Operation>
  requires requires { Operation::anchors; }
struct operation_layout<Operation> {
  static constexpr const auto &value{grouped_layout<Operation>};
};

//! @brief The pattern of the result of an operation, of its layout.
//!
//! @details An immediate function: it constructs the pattern, by a consteval
//! constructor, of entries that are not constants. MSVC does not evaluate this
//! in a lambda that only becomes immediate by its body ("a read of an
//! uninitialized symbol").
template <typename Operation>
inline constexpr auto structured_pattern{[] consteval {
  constexpr auto positions{Operation::positions};
  constexpr const auto &value{operation_layout<Operation>::value};
  constexpr std::size_t count{value.listed};

  if constexpr (count == 0) {
    return sparse::pattern{sparse::shape<positions.rows, positions.columns>};
  } else {
    sparse::entry items[count]{};
    std::size_t index{0};

    for (std::size_t p{0}; p < position_count<positions>; ++p) {
      const sparse::position place{positions.positions[p]};

      if (value.constant[p]) {
        items[index].place = place;
        items[index].constant = true;
        items[index].value = value.value[p];
        ++index;
      } else if (not value.zero[p]) {
        if (value.first[p] == p) {
          items[index] = {place.row, place.column};
        } else {
          const sparse::position first{positions.positions[value.first[p]]};

          items[index] = {place.row, place.column,
                          sparse::mirror{.of = first,
                                         .negated = value.negated[p],
                                         .conjugated = value.conjugated[p]}};
        }

        ++index;
      }
    }

    return sparse::pattern{sparse::shape<positions.rows, positions.columns>,
                           items};
  }
}()};

//! @brief The element-wise sum, or difference, of two patterns.
template <auto Lhs, auto Rhs, bool Subtract> struct sum_operation {
  static constexpr auto positions{
      to_pattern<Lhs.rows, Lhs.columns, merge_positions<Lhs, Rhs, true>()>()};
  static constexpr std::size_t anchors{Lhs.stored + Rhs.stored};
  static constexpr bool conjugable{true};
  static constexpr bool scaled{false};

  [[nodiscard]] static consteval auto anchor(std::size_t operand,
                                             std::size_t slot) -> std::size_t {
    return operand == 0 ? slot : Lhs.stored + slot;
  }

  //! @brief The listed indexes of each position in the operands, or
  //! `absent`: a merge of their positions, linear rather than a lookup each.
  static constexpr auto sources{[] {
    std::array<std::array<std::size_t, 2>,
               (position_count<positions> > 0 ? position_count<positions> : 1)>
        result{};
    std::size_t i{0};
    std::size_t j{0};

    for (std::size_t k{0}; k < position_count<positions>; ++k) {
      const sparse::position place{positions.positions[k]};

      result[k][0] = sparse::absent;
      result[k][1] = sparse::absent;

      if (i < position_count<Lhs> and Lhs.positions[i] == place) {
        result[k][0] = i;
        ++i;
      }

      if (j < position_count<Rhs> and Rhs.positions[j] == place) {
        result[k][1] = j;
        ++j;
      }
    }

    return result;
  }()};

  [[nodiscard]] static consteval auto parts(std::size_t index)
      -> std::array<part, 2> {
    const std::size_t left{sources[index][0]};
    const std::size_t right{sources[index][1]};

    return {
        left == sparse::absent ? part{} : part_of(Lhs.elements[left], 0, false),
        right == sparse::absent ? part{}
                                : part_of(Rhs.elements[right], 1, Subtract)};
  }
};

//! @brief An operation of one pattern: a negation, a scaling by a scalar of
//! any value, a symbol of its own, or a transposition.
template <auto Pattern, bool Negated, bool Scaled, bool Transposed>
struct unary_operation {
  static constexpr auto positions{[] {
    if constexpr (Transposed) {
      return to_pattern<Pattern.columns, Pattern.rows,
                        transpose_positions<Pattern>()>();
    } else {
      return support<Pattern>;
    }
  }()};
  static constexpr std::size_t anchors{Pattern.stored};
  // A scaled conjugated value is not the conjugated scaled value: the scalar
  // may not be real.
  static constexpr bool conjugable{not Scaled};
  static constexpr bool scaled{Scaled};

  [[nodiscard]] static consteval auto anchor(std::size_t operand,
                                             std::size_t slot) -> std::size_t {
    static_cast<void>(operand);

    return slot;
  }

  //! @brief The listed index in the operand of each position: the same, or,
  //! transposed, the inverse of the transposed indexes.
  static constexpr auto sources{[] {
    std::array<std::size_t,
               (position_count<Pattern> > 0 ? position_count<Pattern> : 1)>
        result{};

    for (std::size_t i{0}; i < position_count<Pattern>; ++i) {
      if constexpr (Transposed) {
        result[transposed_indexes<Pattern>[i]] = i;
      } else {
        result[i] = i;
      }
    }

    return result;
  }()};

  [[nodiscard]] static consteval auto parts(std::size_t index)
      -> std::array<part, 2> {
    return {part_of(Pattern.elements[sources[index]], 0, Negated), part{}};
  }
};

template <auto Pattern>
using negation_operation = unary_operation<Pattern, true, false, false>;

template <auto Pattern>
using scaled_operation = unary_operation<Pattern, false, true, false>;

template <auto Pattern>
using transpose_operation = unary_operation<Pattern, false, false, true>;

//! @brief The most elementary products of a matrix product whose structure is
//! found from the symbolic values of its positions, within the compilers'
//! default constant evaluation limits.
inline constexpr std::size_t symbolic_term_limit{512};

//! @brief Whether a pattern is the identity: the structural constant one on
//! the main diagonal of a square matrix, and nothing else.
template <auto Pattern>
inline constexpr bool is_identity{[] -> bool {
  if (Pattern.rows != Pattern.columns or
      position_count<Pattern> != Pattern.rows) {
    return false;
  }

  for (std::size_t i{0}; i < position_count<Pattern>; ++i) {
    if (Pattern.positions[i].row != Pattern.positions[i].column or
        not Pattern.elements[i].constant or Pattern.elements[i].value != 1) {
      return false;
    }
  }

  return true;
}()};

//! @brief The matrix product of two patterns.
template <auto Lhs, auto Rhs> struct product_operation {
  static constexpr auto positions{
      to_pattern<Lhs.rows, Rhs.columns, product_positions<Lhs, Rhs>()>()};
  static constexpr std::size_t capacity{Lhs.columns};

  [[nodiscard]] static consteval auto terms(std::size_t index)
      -> term_list<capacity> {
    const sparse::position place{positions.positions[index]};
    constexpr const auto &bounds{row_bounds<Lhs>};
    term_list<capacity> result;

    for (std::size_t i{bounds[place.row]}; i < bounds[place.row + 1]; ++i) {
      const std::size_t inner{Lhs.positions[i].column};
      term_list<1> lhs;
      term_list<1> rhs;

      push_element(lhs, Lhs.elements[i], 0, 1);
      push_element(rhs, Rhs.element_at(inner, place.column), 1, 1);

      if (lhs.size > 0 and rhs.size > 0) {
        result.push(multiply(lhs.items[0], rhs.items[0]));
      }
    }

    return result;
  }
};

//! @brief A matrix of the pattern of its listed positions, each a stored
//! element of its own: the value of each position as it reads it.
template <typename Type, auto Pattern>
[[nodiscard]] constexpr auto expand(const sparse_matrix<Type, Pattern> &value)
    -> sparse_matrix<Type, support<Pattern>> {
  if constexpr (is_plain<Pattern>) {
    return value;
  } else {
    sparse_matrix<Type, support<Pattern>> result;
    const auto elements{value.data()};
    const auto result_elements{result.data()};

    for (std::size_t i{0}; i < position_count<Pattern>; ++i) {
      result_elements[i] = read_listed<Pattern>(elements, i);
    }

    return result;
  }
}

//! @brief The most stored elements of the result of an element-wise operation,
//! or of one operand, of a structure, and the most elementary products of a
//! matrix product of a structure, that the evaluation expands at compile time:
//! each value an expression of its own, its reads resolved at compile time,
//! beyond which it loops over its tables.
inline constexpr std::size_t structured_element_limit{1024};
inline constexpr std::size_t structured_term_limit{4096};

//! @brief The value of a listed position of a matrix at a compile-time listed
//! index, or zero for `absent`: its structural constant, or its stored element
//! read as its element says, resolved at compile time.
template <auto Pattern, std::size_t Index, typename Type, std::size_t Count>
[[nodiscard]] constexpr auto read_listed_at(std::span<const Type, Count> values)
    -> Type {
  if constexpr (Index == sparse::absent) {
    return Type{};
  } else {
    static constexpr sparse::element value{elements_table<Pattern>[Index]};

    if constexpr (value.constant) {
      return constant_value<Type, value.value>;
    } else {
      return transform<value>(values[value.slot]);
    }
  }
}

//! @brief The value of a listed position of a matrix, or zero for a position
//! not listed.
template <auto Pattern, typename Type, std::size_t Count>
[[nodiscard]] constexpr auto read_or_zero(std::span<const Type, Count> values,
                                          std::size_t index) -> Type {
  return index == sparse::absent ? Type{} : read_listed<Pattern>(values, index);
}

//! @brief For each stored element of the result of an element-wise operation,
//! the listed indexes of its first position in the operands, or `absent`.
template <auto Result, auto Lhs, auto Rhs>
inline constexpr auto combine_sources{[] {
  std::array<std::array<std::size_t, 2>, stored_count_of<Result>> result{};

  for (std::size_t i{0}; i < Result.stored; ++i) {
    const sparse::position first{first_positions<Result>[i]};

    result[i] = {index_of<Lhs>(first.row, first.column),
                 index_of<Rhs>(first.row, first.column)};
  }

  return result;
}()};

//! @brief The value of a stored element of the result of an element-wise sum,
//! or difference, from the compile-time listed indexes of its first position
//! in the operands.
template <bool Subtract, auto Lhs, auto Rhs, std::size_t Left,
          std::size_t Right, typename Type, std::size_t LhsCount,
          std::size_t RhsCount>
[[nodiscard]] constexpr auto combine_at(std::span<const Type, LhsCount> lhs,
                                        std::span<const Type, RhsCount> rhs)
    -> Type {
  if constexpr (Left == sparse::absent and Subtract) {
    return -read_listed_at<Rhs, Right>(rhs);
  } else if constexpr (Left == sparse::absent) {
    return read_listed_at<Rhs, Right>(rhs);
  } else if constexpr (Right == sparse::absent) {
    return read_listed_at<Lhs, Left>(lhs);
  } else if constexpr (Subtract) {
    return read_listed_at<Lhs, Left>(lhs) - read_listed_at<Rhs, Right>(rhs);
  } else {
    return read_listed_at<Lhs, Left>(lhs) + read_listed_at<Rhs, Right>(rhs);
  }
}

//! @brief A run of stored elements of the result of an element-wise sum, or
//! difference, each an expression of compile-time indexes.
template <auto Result, bool Subtract, std::size_t Fold, typename Type, auto Lhs,
          auto Rhs, std::size_t... Slots>
constexpr void combine_fold(std::span<Type, stored_count_of<Result>> values,
                            const sparse_matrix<Type, Lhs> &lhs,
                            const sparse_matrix<Type, Rhs> &rhs,
                            std::index_sequence<Slots...> slots) {
  static_cast<void>(slots);

  constexpr const auto &sources{combine_sources<Result, Lhs, Rhs>};
  constexpr std::size_t first{Fold * fold_size};
  const auto lhs_elements{lhs.data()};
  const auto rhs_elements{rhs.data()};

  ((values[first + Slots] =
        combine_at<Subtract, Lhs, Rhs, sources[first + Slots][0],
                   sources[first + Slots][1]>(lhs_elements, rhs_elements)),
   ...);
}

//! @brief The element-wise sum, or difference, of two matrices, of the
//! structure of its result: only the first position of each of its stored
//! elements is computed.
template <auto Result, bool Subtract, typename Type, auto Lhs, auto Rhs>
[[nodiscard]] constexpr auto
evaluate_combine(const sparse_matrix<Type, Lhs> &lhs,
                 const sparse_matrix<Type, Rhs> &rhs)
    -> sparse_matrix<Type, Result> {
  sparse_matrix<Type, Result> result;
  const auto result_elements{result.data()};

  if constexpr (Result.stored <= structured_element_limit) {
    [&]<std::size_t... Folds>(std::index_sequence<Folds...>) {
      (combine_fold<Result, Subtract, Folds>(
           result_elements, lhs, rhs,
           std::make_index_sequence<
               fold_term_count<stored_count_of<Result>, Folds>>{}),
       ...);
    }(std::make_index_sequence<fold_count<stored_count_of<Result>>>{});
  } else {
    constexpr const auto &sources{combine_sources<Result, Lhs, Rhs>};
    const auto lhs_elements{lhs.data()};
    const auto rhs_elements{rhs.data()};

    for (std::size_t i{0}; i < Result.stored; ++i) {
      const std::size_t left{sources[i][0]};
      const std::size_t right{sources[i][1]};
      const Type lhs_value{read_or_zero<Lhs>(lhs_elements, left)};
      const Type rhs_value{read_or_zero<Rhs>(rhs_elements, right)};

      if (left == sparse::absent) {
        result_elements[i] = Subtract ? -rhs_value : rhs_value;
      } else if (right == sparse::absent) {
        result_elements[i] = lhs_value;
      } else {
        result_elements[i] =
            Subtract ? lhs_value - rhs_value : lhs_value + rhs_value;
      }
    }
  }

  return result;
}

//! @brief For each stored element of the result of an operation of one
//! operand, the listed index of its first position, or of its transposed
//! position, in the operand.
template <auto Result, auto Pattern, bool Transposed>
inline constexpr auto unary_sources{[] {
  std::array<std::size_t, stored_count_of<Result>> result{};

  for (std::size_t i{0}; i < Result.stored; ++i) {
    const sparse::position first{first_positions<Result>[i]};

    result[i] = Transposed ? index_of<Pattern>(first.column, first.row)
                           : index_of<Pattern>(first.row, first.column);
  }

  return result;
}()};

//! @brief The operations of one matrix and a scalar: the identity of a
//! transposition, a negation, a scaling on the right or on the left, and a
//! division.
//!
//! @details A structure of an integer, rather than a lambda, which an
//! operation of a result without stored elements would never call, an
//! instantiation uncovered.
struct unary {
  static constexpr int copy{0};
  static constexpr int negation{1};
  static constexpr int right_scaling{2};
  static constexpr int left_scaling{3};
  static constexpr int division{4};
};

//! @brief The value of a stored element of the result of an operation of one
//! matrix, from the compile-time listed index of its source position.
template <int Operation, auto Pattern, std::size_t Index, typename Type,
          std::size_t Count>
[[nodiscard]] constexpr auto unary_at(std::span<const Type, Count> values,
                                      const Type &scalar) -> Type {
  const Type element{read_listed_at<Pattern, Index>(values)};

  if constexpr (Operation == unary::negation) {
    return -element;
  } else if constexpr (Operation == unary::right_scaling) {
    return element * scalar;
  } else if constexpr (Operation == unary::left_scaling) {
    return scalar * element;
  } else if constexpr (Operation == unary::division) {
    return element / scalar;
  } else {
    static_cast<void>(scalar);

    return element;
  }
}

//! @brief A run of stored elements of the result of an operation of one
//! matrix, each an expression of compile-time indexes.
template <auto Result, bool Transposed, int Operation, std::size_t Fold,
          typename Type, auto Pattern, std::size_t... Slots>
constexpr void unary_fold(std::span<Type, stored_count_of<Result>> values,
                          const sparse_matrix<Type, Pattern> &value,
                          const Type &scalar,
                          std::index_sequence<Slots...> slots) {
  static_cast<void>(slots);

  constexpr const auto &sources{unary_sources<Result, Pattern, Transposed>};
  constexpr std::size_t first{Fold * fold_size};
  const auto elements{value.data()};

  ((values[first + Slots] =
        unary_at<Operation, Pattern, sources[first + Slots]>(elements, scalar)),
   ...);
}

//! @brief An operation of one matrix, of the structure of its result: only the
//! first position of each of its stored elements is computed, from the value
//! of the operand at that position, or at its transposed position.
template <auto Result, bool Transposed, int Operation, typename Type,
          auto Pattern>
[[nodiscard]] constexpr auto
evaluate_unary(const sparse_matrix<Type, Pattern> &value, const Type &scalar)
    -> sparse_matrix<Type, Result> {
  sparse_matrix<Type, Result> result;
  const auto result_elements{result.data()};

  if constexpr (Result.stored <= structured_element_limit) {
    [&]<std::size_t... Folds>(std::index_sequence<Folds...>) {
      (unary_fold<Result, Transposed, Operation, Folds>(
           result_elements, value, scalar,
           std::make_index_sequence<
               fold_term_count<stored_count_of<Result>, Folds>>{}),
       ...);
    }(std::make_index_sequence<fold_count<stored_count_of<Result>>>{});
  } else {
    constexpr const auto &sources{unary_sources<Result, Pattern, Transposed>};
    const auto elements{value.data()};

    for (std::size_t i{0}; i < Result.stored; ++i) {
      const Type element{read_listed<Pattern>(elements, sources[i])};

      if constexpr (Operation == unary::negation) {
        result_elements[i] = -element;
      } else if constexpr (Operation == unary::right_scaling) {
        result_elements[i] = element * scalar;
      } else if constexpr (Operation == unary::left_scaling) {
        result_elements[i] = scalar * element;
      } else if constexpr (Operation == unary::division) {
        result_elements[i] = element / scalar;
      } else {
        result_elements[i] = element;
      }
    }
  }

  return result;
}

//! @brief An elementary product of the result of a matrix product of a
//! structure: the stored element of the result it adds to, the listed indexes
//! of its factors, and whether it is the first of its element.
struct structured_term {
  std::size_t result{0};
  std::size_t lhs{0};
  std::size_t rhs{0};
  bool first{false};
};

//! @brief The count of elementary products of the first positions of the
//! stored elements of the result of a matrix product.
template <auto Result, auto Lhs, auto Rhs>
inline constexpr std::size_t structured_term_count{[] -> std::size_t {
  constexpr const auto &bounds{row_bounds<Lhs>};
  std::size_t result{0};

  for (std::size_t i{0}; i < Result.stored; ++i) {
    const sparse::position first{first_positions<Result>[i]};

    for (std::size_t j{bounds[first.row]}; j < bounds[first.row + 1]; ++j) {
      result +=
          index_of<Rhs>(columns_table<Lhs>[j], first.column) != sparse::absent
              ? std::size_t{1}
              : std::size_t{0};
    }
  }

  return result;
}()};

//! @brief The elementary products of the first positions of the stored
//! elements of the result of a matrix product, grouped by stored element, in
//! the order of the inner index.
template <auto Result, auto Lhs, auto Rhs>
inline constexpr auto structured_terms{[] {
  constexpr const auto &bounds{row_bounds<Lhs>};
  std::array<structured_term, structured_term_count<Result, Lhs, Rhs>> result{};
  std::size_t index{0};

  for (std::size_t i{0}; i < Result.stored; ++i) {
    const sparse::position first{first_positions<Result>[i]};
    bool starts{true};

    for (std::size_t j{bounds[first.row]}; j < bounds[first.row + 1]; ++j) {
      const std::size_t rhs{index_of<Rhs>(columns_table<Lhs>[j], first.column)};

      if (rhs != sparse::absent) {
        result[index] = {.result = i, .lhs = j, .rhs = rhs, .first = starts};
        starts = false;
        ++index;
      }
    }
  }

  return result;
}()};

//! @brief A run of elementary products of a matrix product of a structure,
//! each an expression of compile-time indexes: the first of its element starts
//! it, the others add to it.
template <auto Result, std::size_t Fold, typename Type, auto Lhs, auto Rhs,
          std::size_t... Terms>
constexpr void
structured_product_fold(std::span<Type, stored_count_of<Result>> values,
                        const sparse_matrix<Type, Lhs> &lhs,
                        const sparse_matrix<Type, Rhs> &rhs,
                        std::index_sequence<Terms...> terms) {
  static_cast<void>(terms);

  constexpr const auto &table{structured_terms<Result, Lhs, Rhs>};
  constexpr std::size_t first{Fold * fold_size};
  const auto lhs_elements{lhs.data()};
  const auto rhs_elements{rhs.data()};

  ((table[first + Terms].first
        ? void(values[table[first + Terms].result] =
                   read_listed_at<Lhs, table[first + Terms].lhs>(lhs_elements) *
                   read_listed_at<Rhs, table[first + Terms].rhs>(rhs_elements))
        : void(values[table[first + Terms].result] +=
               read_listed_at<Lhs, table[first + Terms].lhs>(lhs_elements) *
               read_listed_at<Rhs, table[first + Terms].rhs>(rhs_elements))),
   ...);
}

//! @brief A matrix product, of the structure of its result: only the
//! elementary products of the first position of each of its stored elements
//! are computed, each element starting at its first product.
template <auto Result, typename Type, auto Lhs, auto Rhs>
[[nodiscard]] constexpr auto
evaluate_product(const sparse_matrix<Type, Lhs> &lhs,
                 const sparse_matrix<Type, Rhs> &rhs)
    -> sparse_matrix<Type, Result> {
  constexpr std::size_t count{structured_term_count<Result, Lhs, Rhs>};
  sparse_matrix<Type, Result> result;
  const auto result_elements{result.data()};

  if constexpr (count <= structured_term_limit) {
    [&]<std::size_t... Folds>(std::index_sequence<Folds...>) {
      (structured_product_fold<Result, Folds>(
           result_elements, lhs, rhs,
           std::make_index_sequence<fold_term_count<count, Folds>>{}),
       ...);
    }(std::make_index_sequence<fold_count<count>>{});
  } else {
    const auto lhs_elements{lhs.data()};
    const auto rhs_elements{rhs.data()};

    for (const structured_term &term : structured_terms<Result, Lhs, Rhs>) {
      const Type product{read_listed<Lhs>(lhs_elements, term.lhs) *
                         read_listed<Rhs>(rhs_elements, term.rhs)};

      if (term.first) {
        result_elements[term.result] = product;
      } else {
        result_elements[term.result] += product;
      }
    }
  }

  return result;
}
} // namespace fcarouge::sparse_linear_algebra::internal

#endif // FCAROUGE_SPARSE_LINEAR_ALGEBRA_INTERNAL_STRUCTURE_HPP
