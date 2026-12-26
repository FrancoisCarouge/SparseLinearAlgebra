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

#ifndef FCAROUGE_SPARSE_LINEAR_ALGEBRA_INTERNAL_EXPRESSION_HPP
#define FCAROUGE_SPARSE_LINEAR_ALGEBRA_INTERNAL_EXPRESSION_HPP

//! @file
//! @brief The expressions of the operators: their operands, their evaluation
//! operation by operation, and the fused evaluation of a tree of element-wise
//! operations.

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

namespace fcarouge::sparse_linear_algebra::internal {
//! @brief Whether a type is an expression of the operators.
template <typename Type> inline constexpr bool is_expression{false};

template <typename Operation, typename... Operands>
inline constexpr bool is_expression<sparse_expression<Operation, Operands...>>{
    true};

//! @brief The element type of an expression, that of its first operand.
template <typename Operation, typename First, typename... Rest>
struct element<sparse_expression<Operation, First, Rest...>> : element<First> {
};

//! @brief A matrix or an expression: an operand of the operators.
template <typename Type>
concept operand = is_matrix<Type> or is_expression<Type>;

//! @brief Operands of the same element type and of the same shape: the
//! operands of an element-wise operation.
template <typename Lhs, typename Rhs>
concept same_shape = operand<Lhs> and operand<Rhs> and
                     std::same_as<element_t<Lhs>, element_t<Rhs>> and
                     Lhs::structure.rows == Rhs::structure.rows and
                     Lhs::structure.columns == Rhs::structure.columns;

//! @brief Operands of the same element type, the columns of the left one
//! matching the rows of the right one: the factors of a matrix product.
template <typename Lhs, typename Rhs>
concept multipliable = operand<Lhs> and operand<Rhs> and
                       std::same_as<element_t<Lhs>, element_t<Rhs>> and
                       Lhs::structure.columns == Rhs::structure.rows;

//! @brief Operands of the same element type, a numerator and a square
//! denominator of a full structural rank: the operands of a division.
template <typename Lhs, typename Rhs>
concept divisible =
    operand<Lhs> and operand<Rhs> and
    std::same_as<element_t<Lhs>, element_t<Rhs>> and
    Rhs::structure.rows == Rhs::structure.columns and
    Lhs::structure.columns == Rhs::structure.rows and
    sparse::structural_rank<Rhs::structure> == Rhs::structure.rows;

//! @brief Whether a pattern represents the sum of a matrix of that pattern and
//! of one of another: whether the sum may be assigned to the left matrix.
//!
//! @details Of patterns of stored elements of their own, whether the left one
//! lists the positions of the right one, without the pattern of the sum.
template <auto Lhs, auto Rhs>
inline constexpr bool holds_sum{[] -> bool {
  if constexpr (is_plain<Lhs> and is_plain<Rhs>) {
    return is_representable<Rhs, Lhs>;
  } else {
    return is_representable<sparse::pattern_sum<Lhs, Rhs>, Lhs>;
  }
}()};

//! @brief Whether a pattern represents the difference of a matrix of that
//! pattern and of one of another, as `holds_sum`.
template <auto Lhs, auto Rhs>
inline constexpr bool holds_difference{[] -> bool {
  if constexpr (is_plain<Lhs> and is_plain<Rhs>) {
    return is_representable<Rhs, Lhs>;
  } else {
    return is_representable<sparse::pattern_difference<Lhs, Rhs>, Lhs>;
  }
}()};

//! @brief Whether a pattern represents the product of a matrix of that pattern
//! by one of another.
template <auto Lhs, auto Rhs>
inline constexpr bool holds_product{
    is_representable<sparse::pattern_product<Lhs, Rhs>, Lhs>};

//! @brief Whether a pattern represents a matrix of that pattern scaled by any
//! factor.
template <auto Pattern>
inline constexpr bool holds_scaling{
    is_representable<sparse::pattern_scaled<Pattern>, Pattern>};

//! @brief Whether a compile-time position is within the shape of an operand.
template <typename Operand, std::size_t Row, std::size_t Column>
inline constexpr bool within{Operand::structure.rows >
                             Row and Operand::structure.columns > Column};

//! @brief Whether any of the types is an expression.
template <typename... Types>
inline constexpr bool any_expression{(is_expression<Types> or ...)};

//! @brief An operand as an expression holds it: a matrix by its address, an
//! expression by value.
template <typename Type>
using held = std::conditional_t<is_matrix<Type>, const Type *, Type>;

//! @brief Hold an operand: a matrix by its address, an expression by value.
template <typename Type>
[[nodiscard]] constexpr auto hold(const Type &value) -> held<Type> {
  if constexpr (is_matrix<Type>) {
    return &value;
  } else {
    return value;
  }
}

//! @brief The operand a held operand refers to.
template <typename Type>
[[nodiscard]] constexpr auto operand_of(const Type *value) -> const Type & {
  return *value;
}

template <typename Operation, typename... Operands>
[[nodiscard]] constexpr auto
operand_of(const sparse_expression<Operation, Operands...> &value)
    -> const sparse_expression<Operation, Operands...> & {
  return value;
}

//! @brief An operand as a matrix: a matrix itself, an expression evaluated.
template <typename Type>
[[nodiscard]] constexpr auto materialize(const Type &value) -> decltype(auto) {
  if constexpr (is_expression<Type>) {
    return value.eval();
  } else {
    return (value);
  }
}

//! @brief The operations of the expressions, each defined with the algorithm
//! it evaluates: its result structure, `structure`, and its evaluation, a call
//! on matrices.
struct addition;
struct subtraction;
struct negation;
struct multiplication;
struct quotient;
template <typename Type> struct right_scaling;
template <typename Type> struct left_scaling;
template <typename Type> struct scalar_division;

//! @brief Whether an operation is element-wise: the value of each position of
//! its result is that of the same position of its operands.
template <typename Operation> inline constexpr bool is_elementwise{false};

template <> inline constexpr bool is_elementwise<addition>{true};

template <> inline constexpr bool is_elementwise<subtraction>{true};

template <> inline constexpr bool is_elementwise<negation>{true};

template <typename Type>
inline constexpr bool is_elementwise<right_scaling<Type>>{true};

template <typename Type>
inline constexpr bool is_elementwise<left_scaling<Type>>{true};

template <typename Type>
inline constexpr bool is_elementwise<scalar_division<Type>>{true};

//! @brief The operation and the held operands of an expression.
template <typename Operation, typename... Operands> struct expression_node;

template <typename Operation, typename Operand>
struct expression_node<Operation, Operand> {
  Operation operation;
  held<Operand> operand;
};

template <typename Operation, typename Lhs, typename Rhs>
struct expression_node<Operation, Lhs, Rhs> {
  Operation operation;
  held<Lhs> lhs;
  held<Rhs> rhs;
};

//! @brief The operation and the operand types of an expression.
template <typename Node> struct node_traits;

template <typename Operation, typename Operand>
struct node_traits<sparse_expression<Operation, Operand>> {
  static constexpr std::size_t arity{1};
  using operand = Operand;
};

template <typename Operation, typename Lhs, typename Rhs>
struct node_traits<sparse_expression<Operation, Lhs, Rhs>> {
  static constexpr std::size_t arity{2};
  using operation = Operation;
  using lhs = Lhs;
  using rhs = Rhs;
};

//! @brief Whether an expression is of an operation of one operand.
template <typename Node>
inline constexpr bool is_unary{node_traits<Node>::arity == 1};

//! @brief Whether a node of an expression takes part in a fused evaluation: an
//! element-wise operation of patterns of stored elements of their own.
template <typename Node> inline constexpr bool is_fused_node{false};

template <typename Operation, typename... Operands>
  requires(is_elementwise<Operation>)
inline constexpr bool is_fused_node<sparse_expression<Operation, Operands...>>{
    is_plain<sparse_expression<Operation, Operands...>::structure> and
    (is_plain<Operands::structure> and ...)};

//! @brief The count of terminals of a fused evaluation: the operands that are
//! not fused nodes, matrices or other expressions evaluated first.
template <typename Node> inline constexpr std::size_t terminal_count{1};

template <typename Operation, typename... Operands>
  requires(is_fused_node<sparse_expression<Operation, Operands...>>)
inline constexpr std::size_t
    terminal_count<sparse_expression<Operation, Operands...>>{
        (terminal_count<Operands> + ...)};

//! @brief The count of fused nodes of a fused evaluation.
template <typename Node> inline constexpr std::size_t fused_node_count{0};

template <typename Operation, typename... Operands>
  requires(is_fused_node<sparse_expression<Operation, Operands...>>)
inline constexpr std::size_t
    fused_node_count<sparse_expression<Operation, Operands...>>{
        1 + (fused_node_count<Operands> + ...)};

//! @brief The most terminals of a fused evaluation.
//!
//! @details Its positions are grouped by the terminals storing them, a
//! compiled loop for each group: at most `2^fused_terminal_limit - 1` groups.
inline constexpr std::size_t fused_terminal_limit{8};

//! @brief Whether an expression is evaluated fused: a tree of at least two
//! element-wise operations, evaluated in a single pass over the stored
//! elements of its result, without a temporary for its inner operations.
template <typename Node>
inline constexpr bool is_fused{is_fused_node<Node> and
                               fused_node_count<Node> >= 2 and
                               terminal_count<Node> <= fused_terminal_limit};

//! @brief A row of a fused evaluation: the index of a stored element of the
//! result, then its index in each terminal, or `absent`.
template <std::size_t Terminals>
using fused_row = std::array<std::size_t, Terminals + 1>;

//! @brief Fill the indexes of the terminals of a node in the rows of a fused
//! evaluation, its first terminal at the given offset.
template <typename Node, std::size_t Offset, auto Result, std::size_t Terminals>
constexpr void
fill_terminals(std::array<fused_row<Terminals>, position_count<Result>> &rows) {
  if constexpr (not is_fused_node<Node>) {
    constexpr const auto &indexes{projection<Node::structure, Result>};

    for (std::size_t i{0}; i < position_count<Result>; ++i) {
      rows[i][Offset + 1] = indexes[i];
    }
  } else if constexpr (is_unary<Node>) {
    fill_terminals<typename node_traits<Node>::operand, Offset, Result,
                   Terminals>(rows);
  } else {
    using lhs = node_traits<Node>::lhs;
    using rhs = node_traits<Node>::rhs;

    fill_terminals<lhs, Offset, Result, Terminals>(rows);
    fill_terminals<rhs, Offset + terminal_count<lhs>, Result, Terminals>(rows);
  }
}

//! @brief The terminals storing a row of a fused evaluation, one bit each.
template <std::size_t Terminals>
[[nodiscard]] constexpr auto mask_of(const fused_row<Terminals> &row)
    -> std::size_t {
  std::size_t mask{0};

  for (std::size_t terminal{0}; terminal < Terminals; ++terminal) {
    if (row[terminal + 1] != sparse::absent) {
      mask |= std::size_t{1} << terminal;
    }
  }

  return mask;
}

//! @brief The rows of a fused evaluation, in the order of the result's stored
//! elements.
template <typename Node>
inline constexpr auto fused_rows{[] {
  constexpr auto result{Node::structure};
  std::array<fused_row<terminal_count<Node>>, position_count<result>> rows{};

  for (std::size_t i{0}; i < position_count<result>; ++i) {
    rows[i][0] = i;
  }

  fill_terminals<Node, 0, result, terminal_count<Node>>(rows);

  return rows;
}()};

//! @brief The counts of a fused evaluation: of its groups of rows of the same
//! terminals, and whether every terminal is of the result's pattern.
struct fused_counts {
  std::size_t groups{0};
  bool same{true};
};

template <typename Node>
inline constexpr fused_counts fused_count{[] -> fused_counts {
  constexpr std::size_t terminals{terminal_count<Node>};
  std::array<bool, std::size_t{1} << terminals> seen{};
  fused_counts result{};

  for (const auto &row : fused_rows<Node>) {
    const std::size_t mask{mask_of<terminals>(row)};

    if (not seen[mask]) {
      seen[mask] = true;
      ++result.groups;
    }

    for (std::size_t terminal{0}; terminal < terminals; ++terminal) {
      result.same = result.same and row[terminal + 1] == row[0];
    }
  }

  return result;
}()};

//! @brief The rows of a fused evaluation grouped by the terminals storing
//! them, the groups in the order of their first rows: the terminals of each
//! group, and the bounds of its rows.
template <std::size_t Terminals, std::size_t Count, std::size_t Groups>
struct fused_table {
  std::array<fused_row<Terminals>, Count> rows{};
  std::array<std::size_t, Groups> masks{};
  std::array<std::size_t, Groups + 1> bounds{};
};

template <typename Node>
inline constexpr auto fused_groups{[] {
  constexpr std::size_t terminals{terminal_count<Node>};
  constexpr std::size_t count{position_count<Node::structure>};
  constexpr std::size_t groups{fused_count<Node>.groups};
  constexpr const auto &rows{fused_rows<Node>};
  fused_table<terminals, count, groups> result{};
  std::array<std::size_t, std::size_t{1} << terminals> group_of{};
  std::array<std::size_t, groups> sizes{};
  std::size_t next{0};

  group_of.fill(groups);

  for (const auto &row : rows) {
    const std::size_t mask{mask_of<terminals>(row)};

    if (group_of[mask] == groups) {
      group_of[mask] = next;
      result.masks[next] = mask;
      ++next;
    }

    ++sizes[group_of[mask]];
  }

  for (std::size_t group{0}; group < groups; ++group) {
    result.bounds[group + 1] = result.bounds[group] + sizes[group];
  }

  std::array<std::size_t, groups> filled{};

  for (const auto &row : rows) {
    const std::size_t group{group_of[mask_of<terminals>(row)]};

    result.rows[result.bounds[group] + filled[group]] = row;
    ++filled[group];
  }

  return result;
}()};

//! @brief The prepared tree of a fused evaluation: a matrix terminal by its
//! address, another expression terminal evaluated, a fused node its operation
//! and its prepared operands.
template <typename Node> struct fused_prepared {
  sparse_matrix<element_t<Node>, Node::structure> matrix;

  constexpr explicit fused_prepared(const Node &node) : matrix{node.eval()} {}

  [[nodiscard]] constexpr auto values() const { return matrix.data(); }
};

template <typename Type, auto Pattern>
struct fused_prepared<sparse_matrix<Type, Pattern>> {
  const sparse_matrix<Type, Pattern> *matrix;

  constexpr explicit fused_prepared(const sparse_matrix<Type, Pattern> &node)
      : matrix{&node} {}

  [[nodiscard]] constexpr auto values() const { return matrix->data(); }
};

template <typename Operation, typename Operand>
  requires(is_fused_node<sparse_expression<Operation, Operand>>)
struct fused_prepared<sparse_expression<Operation, Operand>> {
  Operation operation;
  fused_prepared<Operand> operand;

  constexpr explicit fused_prepared(
      const sparse_expression<Operation, Operand> &node)
      : operation{node.operation}, operand{operand_of(node.operand)} {}
};

template <typename Operation, typename Lhs, typename Rhs>
  requires(is_fused_node<sparse_expression<Operation, Lhs, Rhs>>)
struct fused_prepared<sparse_expression<Operation, Lhs, Rhs>> {
  Operation operation;
  fused_prepared<Lhs> lhs;
  fused_prepared<Rhs> rhs;

  constexpr explicit fused_prepared(
      const sparse_expression<Operation, Lhs, Rhs> &node)
      : operation{node.operation}, lhs{operand_of(node.lhs)},
        rhs{operand_of(node.rhs)} {}
};

//! @brief The index of every terminal of a fused evaluation whose terminals
//! are all of the result's pattern: the index of the result's element.
struct direct_index {
  std::size_t index{0};

  template <std::size_t Terminal>
  [[nodiscard]] constexpr auto at() const -> std::size_t {
    return index;
  }
};

//! @brief The index of each terminal of a fused evaluation, from its row.
template <std::size_t Terminals> struct row_index {
  const fused_row<Terminals> *row;

  template <std::size_t Terminal>
  [[nodiscard]] constexpr auto at() const -> std::size_t {
    return (*row)[Terminal + 1];
  }
};

//! @brief Whether any of the given count of terminals from the given offset is
//! stored at the rows of the given terminals.
template <std::size_t Mask, std::size_t Offset, std::size_t Count>
inline constexpr bool any_stored{
    ((Mask >> Offset) & ((std::size_t{1} << Count) - 1)) != 0};

//! @brief The value of a fused node at a row of the given terminals, as its
//! operations compute it: an operand that stores none of them is a structural
//! zero, never computed, as in the evaluation operation by operation.
template <std::size_t Mask, std::size_t Offset, typename Node, typename Index>
[[nodiscard]] constexpr auto fused_value(const fused_prepared<Node> &node,
                                         const Index &index)
    -> element_t<Node> {
  if constexpr (not is_fused_node<Node>) {
    return node.values()[index.template at<Offset>()];
  } else if constexpr (is_unary<Node>) {
    return node.operation.apply(
        fused_value<Mask, Offset, typename node_traits<Node>::operand>(
            node.operand, index));
  } else {
    using operation = node_traits<Node>::operation;
    using lhs = node_traits<Node>::lhs;
    using rhs = node_traits<Node>::rhs;
    constexpr std::size_t right{Offset + terminal_count<lhs>};

    if constexpr (not any_stored<Mask, right, terminal_count<rhs>>) {
      return fused_value<Mask, Offset, lhs>(node.lhs, index);
    } else if constexpr (not any_stored<Mask, Offset, terminal_count<lhs>>) {
      return operation::apply_rhs_only(
          fused_value<Mask, right, rhs>(node.rhs, index));
    } else {
      return operation::apply(fused_value<Mask, Offset, lhs>(node.lhs, index),
                              fused_value<Mask, right, rhs>(node.rhs, index));
    }
  }
}

//! @brief Evaluate the rows of a group of a fused evaluation.
template <typename Node, std::size_t Group, typename Result>
constexpr void fused_group(Result &result,
                           const fused_prepared<Node> &prepared) {
  constexpr const auto &table{fused_groups<Node>};
  constexpr std::size_t mask{table.masks[Group]};
  const auto elements{result.data()};

  for (std::size_t i{table.bounds[Group]}; i < table.bounds[Group + 1]; ++i) {
    const auto &row{table.rows[i]};

    elements[row[0]] = fused_value<mask, 0, Node>(
        prepared, row_index<terminal_count<Node>>{&row});
  }
}

//! @brief The fused evaluation of a tree of element-wise operations: each
//! stored element of the result computed once, from the elements of its
//! terminals, without a temporary for the inner operations.
template <typename Node>
[[nodiscard]] constexpr auto fused_evaluate(const Node &node)
    -> sparse_matrix<element_t<Node>, Node::structure> {
  const fused_prepared<Node> prepared{node};
  sparse_matrix<element_t<Node>, Node::structure> result;

  if constexpr (fused_count<Node>.same) {
    constexpr std::size_t all{(std::size_t{1} << terminal_count<Node>)-1};

    const auto elements{result.data()};

    for (std::size_t i{0}; i < position_count<Node::structure>; ++i) {
      elements[i] = fused_value<all, 0, Node>(prepared, direct_index{i});
    }
  } else {
    [&]<std::size_t... Group>(std::index_sequence<Group...>) {
      (fused_group<Node, Group>(result, prepared), ...);
    }(std::make_index_sequence<fused_count<Node>.groups>{});
  }

  return result;
}

//! @brief Assign the evaluation of an expression to a matrix: fused, or
//! operation by operation, each operand evaluated first.
//!
//! @details Each operation's result is assigned, not returned: GCC copies a
//! small matrix returned through each inlined function returning it by value,
//! which a stack and a program image would grow by.
template <typename Type, auto Pattern, typename Operation, typename... Operands>
constexpr void
assign(sparse_matrix<Type, Pattern> &target,
       const sparse_expression<Operation, Operands...> &expression) {
  using node = sparse_expression<Operation, Operands...>;

  if constexpr (not std::same_as<sparse_matrix<Type, node::structure>,
                                 sparse_matrix<Type, Pattern>>) {
    target = sparse_matrix<Type, Pattern>{expression.eval()};
  } else if constexpr (is_fused<node>) {
    target = fused_evaluate(expression);
  } else if constexpr (sizeof...(Operands) == 1) {
    target = expression.operation(materialize(operand_of(expression.operand)));
  } else {
    target = expression.operation(materialize(operand_of(expression.lhs)),
                                  materialize(operand_of(expression.rhs)));
  }
}
} // namespace fcarouge::sparse_linear_algebra::internal

#endif // FCAROUGE_SPARSE_LINEAR_ALGEBRA_INTERNAL_EXPRESSION_HPP
