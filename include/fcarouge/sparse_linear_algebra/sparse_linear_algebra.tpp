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

#ifndef FCAROUGE_SPARSE_LINEAR_ALGEBRA_SPARSE_LINEAR_ALGEBRA_TPP
#define FCAROUGE_SPARSE_LINEAR_ALGEBRA_SPARSE_LINEAR_ALGEBRA_TPP

//! @file
//!
//! @brief The member definitions of the compile-time sparsity pattern matrix.

#include "fcarouge/sparse_linear_algebra/internal/structure.hpp"
#include "fcarouge/sparse_linear_algebra/internal/utility.hpp"
#include "fcarouge/sparse_linear_algebra/pattern.hpp"
#include "fcarouge/sparse_linear_algebra/pattern_algebra.hpp"
#include "fcarouge/sparse_linear_algebra_forward.hpp"

#include <array>
#include <concepts>
#include <cstddef>
#include <span>
#include <type_traits>
#include <utility>

namespace fcarouge {
template <typename Type, auto Pattern>
  requires sparsity_pattern<decltype(Pattern)>
template <std::convertible_to<Type>... Values>
  requires(sizeof...(Values) == Pattern.stored and Pattern.stored > 0 and
           (sla::is_lossless<Values, Type> and ...))
constexpr sparse_matrix<Type, Pattern>::sparse_matrix(const Values &...stored) {
  values = std::array<Type, Pattern.stored>{static_cast<Type>(stored)...};
}

template <typename Type, auto Pattern>
  requires sparsity_pattern<decltype(Pattern)>
template <typename OtherType, auto Other>
  requires(sparsity_pattern<decltype(Other)> and
           sla::is_representable<Other, Pattern> and
           sla::is_lossless<OtherType, Type>)
constexpr sparse_matrix<Type, Pattern>::sparse_matrix(
    const sparse_matrix<OtherType, Other> &other) {
  if constexpr (sla::is_plain<Other> and sla::is_plain<Pattern>) {
    constexpr const auto &table{sla::stored_terms<Other, Pattern, Pattern>};
    const auto other_elements{other.data()};

    for (const sla::term &element : table.both) {
      values[element.result] = static_cast<Type>(other_elements[element.lhs]);
    }
  } else if constexpr (sla::stored_count_of<Pattern> <=
                       sla::structured_element_limit) {
    // Each stored element of this pattern is the value of its first position
    // in the other.
    const auto gathered{sla::gather<Pattern, Other>(
        other.data(),
        std::make_index_sequence<sla::stored_count_of<Pattern>>{})};

    for (std::size_t i{0}; i < Pattern.stored; ++i) {
      values[i] = static_cast<Type>(gathered[i]);
    }
  } else {
    constexpr const auto &sources{sla::unary_sources<Pattern, Other, false>};
    const auto other_elements{other.data()};

    for (std::size_t i{0}; i < Pattern.stored; ++i) {
      values[i] = static_cast<Type>(
          sla::read_or_zero<Other>(other_elements, sources[i]));
    }
  }
}

template <typename Type, auto Pattern>
  requires sparsity_pattern<decltype(Pattern)>
template <typename Operation, typename... Operands>
  requires(
      std::same_as<sla::element_t<sparse_expression<Operation, Operands...>>,
                   Type> and
      not std::same_as<
          sparse_matrix<Type,
                        sparse_expression<Operation, Operands...>::structure>,
          sparse_matrix<Type, Pattern>> and
      sla::is_representable<
          sparse_expression<Operation, Operands...>::structure, Pattern>)
constexpr sparse_matrix<Type, Pattern>::sparse_matrix(
    const sparse_expression<Operation, Operands...> &expression)
    : sparse_matrix{expression.eval()} {}

template <typename Type, auto Pattern>
  requires sparsity_pattern<decltype(Pattern)>
template <typename Operation, typename... Operands>
  requires(
      std::same_as<sla::element_t<sparse_expression<Operation, Operands...>>,
                   Type> and
      sla::is_representable<
          sparse_expression<Operation, Operands...>::structure, Pattern>)
constexpr auto sparse_matrix<Type, Pattern>::operator=(
    const sparse_expression<Operation, Operands...> &expression)
    -> sparse_matrix & {
  sla::assign(*this, expression);

  return *this;
}

template <typename Type, auto Pattern>
  requires sparsity_pattern<decltype(Pattern)>
template <typename... Values>
  requires(sla::pattern_rank<Pattern> == 1 and not sla::is_dense<Pattern> and
           sizeof...(Values) == Pattern.rows * Pattern.columns and
           sla::are_given<Type, Pattern, Values...>)
constexpr sparse_matrix<Type, Pattern>::sparse_matrix(
    const Values &...elements) {
  std::size_t index{0};

  (sla::store_given(values, index, elements), ...);
}

template <typename Type, auto Pattern>
  requires sparsity_pattern<decltype(Pattern)>
template <typename Value>
  requires(sla::is_stored_singleton<Pattern> and sla::is_lossless<Value, Type>)
constexpr auto sparse_matrix<Type, Pattern>::operator=(const Value &value)
    -> sparse_matrix & {
  values[0] = static_cast<Type>(value);

  return *this;
}

template <typename Type, auto Pattern>
  requires sparsity_pattern<decltype(Pattern)>
constexpr sparse_matrix<Type, Pattern>::operator Type() const
  requires(rank == 0)
{
  return at<0, 0>();
}

template <typename Type, auto Pattern>
  requires sparsity_pattern<decltype(Pattern)>
constexpr auto sparse_matrix<Type, Pattern>::operator[]() const
    -> std::add_const_t<Type>
  requires(rank == 0)
{
  return at<0, 0>();
}

template <typename Type, auto Pattern>
  requires sparsity_pattern<decltype(Pattern)>
constexpr auto sparse_matrix<Type, Pattern>::operator[]() -> Type &
  requires sla::is_stored_singleton<Pattern>
{
  return values[0];
}

// The index of a vector is its row or its column, whichever the vector spans,
// selected at compile time rather than divided at run time.
template <typename Type, auto Pattern>
  requires sparsity_pattern<decltype(Pattern)>
constexpr auto sparse_matrix<Type, Pattern>::operator[](std::size_t index) const
    -> std::add_const_t<Type>
  requires(rank == 1)
{
  if constexpr (Pattern.columns == 1) {
    return (*this)[index, 0];
  } else {
    return (*this)[0, index];
  }
}

template <typename Type, auto Pattern>
  requires sparsity_pattern<decltype(Pattern)>
constexpr auto sparse_matrix<Type, Pattern>::operator[](std::size_t index)
    -> Type &
  requires sla::is_dense_vector<Pattern>
{
  return values[index];
}

template <typename Type, auto Pattern>
  requires sparsity_pattern<decltype(Pattern)>
template <std::size_t Index>
  requires(sla::pattern_rank<Pattern> == 1 and
           sla::reads_as_is<Pattern, Index / Pattern.columns,
                            Index % Pattern.columns>)
constexpr auto sparse_matrix<Type, Pattern>::operator[](
    std::integral_constant<std::size_t, Index> index) -> Type & {
  static_cast<void>(index);

  return at<Index>();
}

template <typename Type, auto Pattern>
  requires sparsity_pattern<decltype(Pattern)>
template <std::size_t Index>
  requires(sla::pattern_rank<Pattern> == 1 and
           Index < Pattern.rows * Pattern.columns)
constexpr auto sparse_matrix<Type, Pattern>::operator[](
    std::integral_constant<std::size_t, Index> index) const
    -> std::add_const_t<Type> {
  static_cast<void>(index);

  return at<Index>();
}

// A read by value is a constant value: a temporary of a class type would take
// a write, by assignment or by a modifying member function, and lose it. The
// constant qualification is a type trait rather than a spelled `const`, which
// the `readability-const-return-type` check would take for an ineffective
// qualification, as it is on a non-class type.
template <typename Type, auto Pattern>
  requires sparsity_pattern<decltype(Pattern)>
constexpr auto sparse_matrix<Type, Pattern>::operator[](
    std::size_t row, std::size_t column) const -> std::add_const_t<Type> {
  if constexpr (sla::is_dense<Pattern>) {
    return values[(row * Pattern.columns) + column];
  } else if constexpr (sla::is_plain<Pattern>) {
    const std::size_t index{sla::index_of<Pattern>(row, column)};

    return index == sparse::absent ? Type{} : values[index];
  } else {
    return sla::read_at<Pattern>(data(), row, column);
  }
}

template <typename Type, auto Pattern>
  requires sparsity_pattern<decltype(Pattern)>
constexpr auto sparse_matrix<Type, Pattern>::operator[](std::size_t row,
                                                        std::size_t column)
    -> Type &
  requires sla::is_referenceable<Pattern>
{
  if constexpr (sla::is_dense<Pattern>) {
    return values[(row * Pattern.columns) + column];
  } else {
    const std::size_t index{sla::index_of<Pattern>(row, column)};

    return values[sla::slots_table<Pattern>[index]];
  }
}

template <typename Type, auto Pattern>
  requires sparsity_pattern<decltype(Pattern)>
template <std::size_t Row, std::size_t Column>
  requires(sla::reads_as_is<Pattern, Row, Column>)
constexpr auto sparse_matrix<Type, Pattern>::operator[](
    std::integral_constant<std::size_t, Row> row,
    std::integral_constant<std::size_t, Column> column) -> Type & {
  static_cast<void>(row);
  static_cast<void>(column);

  // The element itself, as `at<Row, Column>()`: CppCheck resolves a call to
  // it to its constant overload, which returns a value, and reports a reference
  // to a temporary.
  static constexpr std::size_t index{Pattern.index_of(Row, Column)};

  return values[index];
}

template <typename Type, auto Pattern>
  requires sparsity_pattern<decltype(Pattern)>
template <std::size_t Row, std::size_t Column>
  requires(Row < Pattern.rows and Column < Pattern.columns)
constexpr auto sparse_matrix<Type, Pattern>::operator[](
    std::integral_constant<std::size_t, Row> row,
    std::integral_constant<std::size_t, Column> column) const
    -> std::add_const_t<Type> {
  static_cast<void>(row);
  static_cast<void>(column);

  return at<Row, Column>();
}

template <typename Type, auto Pattern>
  requires sparsity_pattern<decltype(Pattern)>
template <std::size_t Row, std::size_t Column>
  requires(sla::reads_as_is<Pattern, Row, Column>)
constexpr auto sparse_matrix<Type, Pattern>::at() -> Type & {
  static constexpr std::size_t index{Pattern.index_of(Row, Column)};

  return values[index];
}

template <typename Type, auto Pattern>
  requires sparsity_pattern<decltype(Pattern)>
template <std::size_t Row, std::size_t Column>
  requires(Row < Pattern.rows and Column < Pattern.columns)
constexpr auto sparse_matrix<Type, Pattern>::at() const
    -> std::add_const_t<Type> {
  return sla::read<Pattern, Row, Column>(data());
}

template <typename Type, auto Pattern>
  requires sparsity_pattern<decltype(Pattern)>
template <std::size_t Index>
  requires(sla::pattern_rank<Pattern> == 1 and
           sla::reads_as_is<Pattern, Index / Pattern.columns,
                            Index % Pattern.columns>)
constexpr auto sparse_matrix<Type, Pattern>::at() -> Type & {
  return at<Index / Pattern.columns, Index % Pattern.columns>();
}

template <typename Type, auto Pattern>
  requires sparsity_pattern<decltype(Pattern)>
template <std::size_t Index>
  requires(sla::pattern_rank<Pattern> == 1 and
           Index < Pattern.rows * Pattern.columns)
constexpr auto sparse_matrix<Type, Pattern>::at() const
    -> std::add_const_t<Type> {
  return at<Index / Pattern.columns, Index % Pattern.columns>();
}

template <typename Type, auto Pattern>
  requires sparsity_pattern<decltype(Pattern)>
template <std::size_t... Indexes>
  requires(sizeof...(Indexes) == 0 and sla::is_stored_singleton<Pattern>)
constexpr auto sparse_matrix<Type, Pattern>::at() -> Type & {
  return values[0];
}

template <typename Type, auto Pattern>
  requires sparsity_pattern<decltype(Pattern)>
template <std::size_t... Indexes>
  requires(sizeof...(Indexes) == 0 and sla::pattern_rank<Pattern> == 0)
constexpr auto sparse_matrix<Type, Pattern>::at() const
    -> std::add_const_t<Type> {
  return at<0, 0>();
}

template <typename Type, auto Pattern>
  requires sparsity_pattern<decltype(Pattern)>
constexpr auto sparse_matrix<Type, Pattern>::data()
    -> std::span<Type, sla::stored_count_of<Pattern>> {
  return values;
}

template <typename Type, auto Pattern>
  requires sparsity_pattern<decltype(Pattern)>
constexpr auto sparse_matrix<Type, Pattern>::data() const
    -> std::span<const Type, sla::stored_count_of<Pattern>> {
  return values;
}

template <typename Operation, typename... Operands>
constexpr sparse_expression<Operation, Operands...>::sparse_expression(
    const Operation &operation, const Operands &...operands)
    : sla::expression_node<Operation, Operands...>{operation,
                                                   sla::hold(operands)...} {}

template <typename Operation, typename... Operands>
constexpr auto sparse_expression<Operation, Operands...>::eval() const
    -> sparse_matrix<sla::element_t<sparse_expression<Operation, Operands...>>,
                     structure> {
  // Each operation's result is returned, not copied: GCC copies a small matrix
  // returned through each inlined function returning it by value.
  if constexpr (sla::is_fused<sparse_expression>) {
    return sla::fused_evaluate(*this);
  } else if constexpr (sizeof...(Operands) == 1) {
    return this->operation(sla::materialize(sla::operand_of(this->operand)));
  } else {
    return this->operation(sla::materialize(sla::operand_of(this->lhs)),
                           sla::materialize(sla::operand_of(this->rhs)));
  }
}

template <typename Operation, typename... Operands>
constexpr auto
sparse_expression<Operation, Operands...>::operator[](std::size_t row,
                                                      std::size_t column) const
    -> std::add_const_t<
        sla::element_t<sparse_expression<Operation, Operands...>>> {
  return eval()[row, column];
}

template <typename Operation, typename... Operands>
template <std::size_t Row, std::size_t Column>
  requires sla::within<sparse_expression<Operation, Operands...>, Row, Column>
constexpr auto sparse_expression<Operation, Operands...>::operator[](
    std::integral_constant<std::size_t, Row> row,
    std::integral_constant<std::size_t, Column> column) const
    -> std::add_const_t<
        sla::element_t<sparse_expression<Operation, Operands...>>> {
  return eval()[row, column];
}

template <typename Operation, typename... Operands>
template <std::size_t Row, std::size_t Column>
  requires sla::within<sparse_expression<Operation, Operands...>, Row, Column>
constexpr auto sparse_expression<Operation, Operands...>::at() const
    -> std::add_const_t<
        sla::element_t<sparse_expression<Operation, Operands...>>> {
  return eval().template at<Row, Column>();
}
} // namespace fcarouge

#endif // FCAROUGE_SPARSE_LINEAR_ALGEBRA_SPARSE_LINEAR_ALGEBRA_TPP
