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
//! @note Freestanding compatible. The formatting support requires a hosted
//! implementation.
//!
//! @note A structural zero stays an exact zero: no term exists for it. Unlike
//! a dense computation, a non-finite operand does not propagate through it, for
//! example `0 * infinity` is never computed, and is not a not-a-number value.

#include "sparse_linear_algebra/internal/expression.hpp"
#include "sparse_linear_algebra/internal/utility.hpp"
#include "sparse_linear_algebra/pattern.hpp"
#include "sparse_linear_algebra/pattern_algebra.hpp"
#include "sparse_linear_algebra_forward.hpp"

#include <array>
#include <concepts>
#include <cstddef>
#include <span>
#include <type_traits>
#include <utility>

namespace fcarouge {
//! @name Types
//! @{

//! @brief Compile-time sparsity pattern matrix.
//!
//! @details Stores only the stored elements of the pattern, in the row-major
//! order of their first positions, in place. Every other position is a
//! structural constant, a structural zero when not listed: it occupies no
//! memory and costs no operation. Several positions may read the same stored
//! element, as is, negated, or conjugated: a symmetric matrix stores its upper
//! triangle only. A read of a structural constant yields its value. A
//! structural constant has no element to refer to, nor a position reading its
//! stored element negated or conjugated, so no write can reach it and no value
//! can be lost: a write to it does not compile. A write to a position reading
//! its stored element as is writes the element every position reading it
//! shares: the last write wins. A pattern without a structural constant or a
//! shared element behaves as any dense storage.
//!
//! @note Each `@complexity` states the time, then the space beyond the
//! operands and the result. Its Big-O notations count `r` rows, `c` columns,
//! and `nnz` stored elements: of the matrix or the pattern, or of the result of
//! an operation of two operands. `nnz(lhs)` counts the stored elements of an
//! operand, and a product multiplies a `lhs` of `r` rows and `k` columns by a
//! `rhs` of `k` rows and `c` columns. `n` counts the listed positions of a
//! pattern, as many as its stored elements unless positions share them. A last
//! sentence states the cost at compile time when it grows with the sizes, as
//! measured on Clang: in steps of the largest constant evaluation, which
//! `-fconstexpr-steps` limits, and in template instantiations or nested
//! expressions.
//!
//! @tparam Type The matrix element type.
//! @tparam Pattern The sparsity pattern of the matrix.
template <typename Type, auto Pattern>
  requires sparsity_pattern<decltype(Pattern)>
class sparse_matrix : private sla::storage<Type, Pattern> {
public:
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

  //! @brief Construct a zero matrix.
  //!
  //! @complexity Linear in the count of stored elements, `O(nnz)`. Constant
  //! space, `O(1)`.
  constexpr sparse_matrix() = default;

  //! @brief Construct from every row, in order, each a braced list of the value
  //! of every column: the matrix as it reads.
  //!
  //! @details The first position of each stored element converts to the
  //! element type without a loss, another position reading it is the `_m`
  //! placeholder, each structural constant is its `_c` literal, `1_c`, and a
  //! structural zero is `0_c` or `0_o`: a value at a structural constant or a
  //! mirrored position, even a zero, does not compile, nor does a placeholder
  //! at the first position of a stored element, nor does a value the element
  //! type would not hold exactly.
  //!
  //! @complexity Linear in the count of positions, `O(rc)`. Constant space,
  //! `O(1)`. At compile time, a template instantiation per row, `O(r)`.
  using sla::storage<Type, Pattern>::storage;

  //! @brief Construct from every stored element, in the row-major order of
  //! their first positions.
  //!
  //! @details Each element converts to the element type without a loss, and
  //! there is at least one: a structural constant takes no value, nor a
  //! mirrored position.
  //!
  //! @param stored The stored elements, in the row-major order of their first
  //! positions.
  //!
  //! @complexity Linear in the count of stored elements, `O(nnz)`. Constant
  //! space, `O(1)`. At compile time, an expression nested per stored element,
  //! `O(nnz)`: Clang's default expression nesting limit, `-fbracket-depth`,
  //! admits at most 2048 of them.
  template <std::convertible_to<Type>... Values>
    requires(sizeof...(Values) == Pattern.stored and Pattern.stored > 0 and
             (sla::is_lossless<Values, Type> and ...))
  constexpr explicit sparse_matrix(const Values &...stored);

  //! @brief Convert from a matrix whose every value this pattern represents,
  //! and whose elements the element type holds exactly, which cannot lose an
  //! element nor a value.
  //!
  //! @details This pattern's structural constants are the other's, and the
  //! positions sharing a stored element of this pattern read the same stored
  //! element of the other the same way, or the same structural constants: a
  //! symmetric matrix converts to a dense one, and not the other way around.
  //! Between patterns of stored elements of their own only, the positions this
  //! pattern stores and the other does not are zero. Between arithmetic types,
  //! the element type holds every value of the other: for example, `float`
  //! converts to `double`, `int` to `double`, but `double` does not convert to
  //! `float`, nor `int` to `float`. A class element type converts implicitly
  //! and without a narrowing conversion.
  //!
  //! @tparam OtherType The element type of the other matrix.
  //! @tparam Other The pattern of the other matrix.
  //!
  //! @param other The matrix of a pattern this pattern represents.
  //!
  //! @complexity Linear in the count of stored elements, `O(nnz)`. Constant
  //! space, `O(1)`. At compile time, linear in the counts of stored elements of
  //! both patterns, `O(nnz(other) + nnz)`.
  template <typename OtherType, auto Other>
    requires(sparsity_pattern<decltype(Other)> and
             sla::is_representable<Other, Pattern> and
             sla::is_lossless<OtherType, Type>)
  constexpr explicit(false)
      sparse_matrix(const sparse_matrix<OtherType, Other> &other);

  //! @brief Evaluate an expression whose every value this pattern represents,
  //! of another structure than its own.
  //!
  //! @details An expression converts to a matrix of its own structure by its
  //! conversion function, and to a matrix of a pattern representing its
  //! structure by this constructor: a sum of symmetric matrices to a dense
  //! one, and not the other way around.
  //!
  //! @param expression The expression of a structure this pattern represents.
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
  constexpr explicit(false) sparse_matrix(
      const sparse_expression<Operation, Operands...> &expression);

  //! @brief Assign the evaluation of an expression whose every value this
  //! pattern represents.
  //!
  //! @details The expression is evaluated into a new matrix before it is
  //! assigned: the matrix may be one of its operands, as in
  //! `p = f * p * transposed(f)`.
  //!
  //! @param expression The expression of a structure this pattern represents.
  //!
  //! @return This matrix.
  template <typename Operation, typename... Operands>
    requires(
        std::same_as<sla::element_t<sparse_expression<Operation, Operands...>>,
                     Type> and
        sla::is_representable<
            sparse_expression<Operation, Operands...>::structure, Pattern>)
  constexpr auto
  operator=(const sparse_expression<Operation, Operands...> &expression)
      -> sparse_matrix &;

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
  //! @details A structural constant reads as its value, a structural zero as a
  //! zero of the element type, a mirrored position as its stored element,
  //! negated or conjugated as it reads it. Selected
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
  //! @details A structural constant has nothing to refer to, nor a position
  //! reading its stored element negated or conjugated, and no such access.
  //!
  //! @tparam Index The index of the element.
  //!
  //! @param index The compile-time index of the element.
  //!
  //! @complexity Constant time and space, `O(1)`.
  template <std::size_t Index>
    requires(sla::pattern_rank<Pattern> == 1 and
             sla::reads_as_is<Pattern, Index / Pattern.columns,
                              Index % Pattern.columns>)
  [[nodiscard]] constexpr auto
  operator[](std::integral_constant<std::size_t, Index> index) -> Type &;

  //! @brief Read the element of a row or column vector at the given
  //! compile-time index, by constant value.
  //!
  //! @details A structural constant reads as its value, a structural zero as a
  //! zero of the element type, a mirrored position as its stored element,
  //! negated or conjugated as it reads it. Selected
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
  //! @details A structural constant reads as its value, a structural zero as a
  //! zero of the element type, a mirrored position as its stored element,
  //! negated or conjugated as it reads it. Selected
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

  //! @brief The element at the given position, of a pattern whose every
  //! position reads a stored element as is: every position is addressable, as
  //! in any dense storage, and the positions sharing an element refer to it.
  //!
  //! @param row The row of the element.
  //! @param column The column of the element.
  //!
  //! @complexity Constant without a structural constant or a shared element,
  //! `O(1)`, logarithmic in the count of listed positions of the row otherwise,
  //! `O(log c)`. Constant space, `O(1)`.
  [[nodiscard]] constexpr auto operator[](std::size_t row, std::size_t column)
      -> Type &
    requires sla::is_referenceable<Pattern>;

  //! @brief The stored element at the given compile-time position.
  //!
  //! @details A structural constant has nothing to refer to, nor a position
  //! reading its stored element negated or conjugated, and no such access.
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
    requires(sla::reads_as_is<Pattern, Row, Column>)
  [[nodiscard]] constexpr auto
  operator[](std::integral_constant<std::size_t, Row> row,
             std::integral_constant<std::size_t, Column> column) -> Type &;

  //! @brief Read the element at the given compile-time position, by constant
  //! value.
  //!
  //! @details A structural constant reads as its value, a structural zero as a
  //! zero of the element type, a mirrored position as its stored element,
  //! negated or conjugated as it reads it. The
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
  //! @details A structural constant has nothing to refer to, nor a position
  //! reading its stored element negated or conjugated, and no such access: the
  //! read-only overload reads it, by value. A position sharing its stored
  //! element refers to it: the last write wins.
  //!
  //! @tparam Row The row of the element.
  //! @tparam Column The column of the element.
  //!
  //! @complexity Constant time and space, `O(1)`.
  template <std::size_t Row, std::size_t Column>
    requires(sla::reads_as_is<Pattern, Row, Column>)
  [[nodiscard]] constexpr auto at() -> Type &;

  //! @brief Read the element at the given compile-time position, by constant
  //! value.
  //!
  //! @details A structural constant reads as its value, a structural zero as a
  //! zero of the element type, a mirrored position as its stored element,
  //! negated or conjugated as it reads it. Selected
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
  //! @details A structural constant has nothing to refer to, nor a position
  //! reading its stored element negated or conjugated, and no such access: the
  //! read-only overload reads it, by value. A position sharing its stored
  //! element refers to it: the last write wins.
  //!
  //! @tparam Index The index of the element.
  //!
  //! @complexity Constant time and space, `O(1)`.
  template <std::size_t Index>
    requires(sla::pattern_rank<Pattern> == 1 and
             sla::reads_as_is<Pattern, Index / Pattern.columns,
                              Index % Pattern.columns>)
  [[nodiscard]] constexpr auto at() -> Type &;

  //! @brief Read the element of a row or column vector at the given
  //! compile-time index, by constant value.
  //!
  //! @details A structural constant reads as its value, a structural zero as a
  //! zero of the element type, a mirrored position as its stored element,
  //! negated or conjugated as it reads it. Selected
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

  //! @brief The stored elements, in the row-major order of their first
  //! positions.
  //!
  //! @details A view of the stored elements only: a structural constant has no
  //! element in it, and positions sharing an element have one. The index of a
  //! stored element is its rank among the first positions of the stored
  //! elements. The view refers to the elements of the matrix, and is valid as
  //! long as the matrix is.
  //!
  //! @complexity Constant time and space.
  [[nodiscard]] constexpr auto data()
      -> std::span<Type, sla::stored_count_of<Pattern>>;

  //! @brief Read the stored elements, in the row-major order of their first
  //! positions.
  //!
  //! @details A view of the stored elements only: a structural constant has no
  //! element in it, and positions sharing an element have one. The index of a
  //! stored element is its rank among the first positions of the stored
  //! elements. The view refers to the elements of the matrix, and is valid as
  //! long as the matrix is.
  //!
  //! @complexity Constant time and space.
  [[nodiscard]] constexpr auto data() const
      -> std::span<const Type, sla::stored_count_of<Pattern>>;

  //! @}

private:
  //! @brief The stored elements, zero-initialized, in the row-major order of
  //! their first positions.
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

//! @brief An expression of the operators on sparse matrices, evaluated when a
//! matrix is made of it.
//!
//! @details Every arithmetic operator returns an expression: `a + b * c` holds
//! its operands, matrices by their addresses and inner expressions by value,
//! and computes nothing until it is evaluated. An expression of element-wise
//! operations of patterns of stored elements of their own evaluates in a
//! single pass over the stored elements of its result, without a temporary for
//! its inner operations; a matrix product or a division evaluates its operands
//! first. An assignment evaluates into a new matrix before it assigns it:
//! `p = f * p * transposed(f)` is safe.
//!
//! @warning An expression refers to the matrices of its operands: kept beyond
//! them, as by `auto c = a + b;` of a temporary operand, it dangles. Evaluate
//! it into a matrix, with `eval()` or by a matrix type.
//!
//! @tparam Operation The operation of the expression.
//! @tparam Operands The operands of the operation, matrices or expressions.
template <typename Operation, typename... Operands>
class sparse_expression : public sla::expression_node<Operation, Operands...> {
public:
  //! @name Public Member Variables
  //! @{

  //! @brief The structure of the result of the expression, that of the
  //! operation of the operands' structures.
  static constexpr auto structure{
      Operation::template structure<Operands::structure...>};

  //! @}

  //! @name Public Member Functions
  //! @{

  //! @brief Construct the expression of an operation of its operands.
  //!
  //! @param operation The operation, with its scalar operand, if any.
  //! @param operands The operands, held by address for a matrix.
  constexpr explicit sparse_expression(const Operation &operation,
                                       const Operands &...operands);

  //! @brief Evaluate the expression into a matrix of its structure.
  //!
  //! @complexity That of its operations, each stored element of a fused
  //! expression computed once.
  [[nodiscard]] constexpr auto eval() const -> sparse_matrix<
      sla::element_t<sparse_expression<Operation, Operands...>>, structure>;

  //! @brief Evaluate the expression into a matrix of its structure.
  //!
  //! @details Defined in the class: MSVC does not parse an out-of-class
  //! conversion function whose type names the class's `structure`.
  constexpr explicit(false) operator sparse_matrix<
      sla::element_t<sparse_expression<Operation, Operands...>>, structure>()
      const {
    return eval();
  }

  //! @brief Read the element at the given position, by constant value.
  //!
  //! @param row The row of the element.
  //! @param column The column of the element.
  //!
  //! @complexity That of `eval()`: the expression is evaluated for each read.
  [[nodiscard]] constexpr auto operator[](std::size_t row,
                                          std::size_t column) const
      -> std::add_const_t<
          sla::element_t<sparse_expression<Operation, Operands...>>>;

  //! @brief Read the element at the given compile-time position, by constant
  //! value.
  //!
  //! @tparam Row The row of the element.
  //! @tparam Column The column of the element.
  //!
  //! @param row The compile-time row of the element.
  //! @param column The compile-time column of the element.
  //!
  //! @complexity That of `eval()`: the expression is evaluated for each read.
  template <std::size_t Row, std::size_t Column>
    requires sla::within<sparse_expression<Operation, Operands...>, Row, Column>
  [[nodiscard]] constexpr auto
  operator[](std::integral_constant<std::size_t, Row> row,
             std::integral_constant<std::size_t, Column> column) const
      -> std::add_const_t<
          sla::element_t<sparse_expression<Operation, Operands...>>>;

  //! @brief Read the element at the given compile-time position, by constant
  //! value.
  //!
  //! @tparam Row The row of the element.
  //! @tparam Column The column of the element.
  //!
  //! @complexity That of `eval()`: the expression is evaluated for each read.
  template <std::size_t Row, std::size_t Column>
    requires sla::within<sparse_expression<Operation, Operands...>, Row, Column>
  [[nodiscard]] constexpr auto at() const -> std::add_const_t<
      sla::element_t<sparse_expression<Operation, Operands...>>>;

  //! @}
};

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
//! @details The standard common type of the element types, over the pattern of
//! the two that represents every value of the other, or else over the union of
//! their positions, each a stored element of its own: the common type of a
//! symmetric matrix and itself is itself, of a symmetric and a diagonal one
//! symmetric, of a symmetric and a lower triangular one dense. None if a
//! conversion to it could lose a value.
//!
//! @complexity Linear in the counts of stored elements of both patterns,
//! `O(nnz(Lhs) + nnz(Rhs))`, at compile time, for patterns of stored elements
//! of their own.
template <typename LhsType, auto Lhs, typename RhsType, auto Rhs>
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
//! @details The element type at a position reading its stored element as is,
//! and the constant element type at a structural constant or a negated or
//! conjugated mirror.
template <std::size_t Index, typename Type, auto Pattern>
  requires(fcarouge::sla::pattern_rank<Pattern> <= 1 and
           (Index < Pattern.rows * Pattern.columns))
struct std::tuple_element<Index, fcarouge::sparse_matrix<Type, Pattern>>;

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
  requires sla::is_zero_literal<Characters...>
[[nodiscard]] consteval auto operator""_o() noexcept -> sla::structural_zero;

//! @brief The structural constant literal, the value of a structural constant
//! in a construction from every row, and of a listed position of a pattern:
//! `1_c`, `0_c`, or negated, `-1_c`.
//!
//! @details Does not participate in overload resolution unless the literal is
//! a decimal integer: `1.5_c` does not compile.
template <char... Characters>
  requires sla::is_integer_literal<Characters...>
[[nodiscard]] consteval auto operator""_c() noexcept
    -> sparse::structural_constant<sla::integer_of<Characters...>>;

//! @brief The mirror placeholder, the value of a position reading the stored
//! element of an earlier position, in a construction from every row.
inline constexpr sla::mirrored_element _m{};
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
#include "sparse_linear_algebra/sparse_linear_algebra.tpp"
#include "sparse_linear_algebra/tuple.tpp"

namespace fcarouge {
//! @name Algorithms
//! @{

template <typename Type, sparsity_pattern auto Lhs, sparsity_pattern auto Rhs>
  requires((Lhs.rows == 1 or Lhs.columns == 1) and
           (Rhs.rows == 1 or Rhs.columns == 1) and
           Lhs.rows * Lhs.columns == Rhs.rows * Rhs.columns)
[[nodiscard]] constexpr auto dot(const sparse_matrix<Type, Lhs> &lhs,
                                 const sparse_matrix<Type, Rhs> &rhs) -> Type;

template <typename Lhs, typename Rhs>
  requires(sla::operand<Lhs> and sla::operand<Rhs> and
           sla::any_expression<Lhs, Rhs> and
           std::same_as<sla::element_t<Lhs>, sla::element_t<Rhs>> and
           (Lhs::structure.rows == 1 or Lhs::structure.columns == 1) and
           (Rhs::structure.rows == 1 or Rhs::structure.columns == 1) and
           Lhs::structure.rows * Lhs::structure.columns ==
               Rhs::structure.rows * Rhs::structure.columns)
[[nodiscard]] constexpr auto dot(const Lhs &lhs, const Rhs &rhs)
    -> sla::element_t<Lhs>;

template <std::floating_point Type, sparsity_pattern auto Pattern>
[[nodiscard]] constexpr auto
matrix_frob_norm(const sparse_matrix<Type, Pattern> &value) -> Type;

template <typename Value>
  requires(sla::is_expression<Value> and
           std::floating_point<sla::element_t<Value>>)
[[nodiscard]] constexpr auto matrix_frob_norm(const Value &value)
    -> sla::element_t<Value>;

template <typename Type, sparsity_pattern auto Pattern>
[[nodiscard]] constexpr auto
matrix_inf_norm(const sparse_matrix<Type, Pattern> &value) -> Type;

template <typename Value>
  requires sla::is_expression<Value>
[[nodiscard]] constexpr auto matrix_inf_norm(const Value &value)
    -> sla::element_t<Value>;

template <typename Type, sparsity_pattern auto Pattern>
[[nodiscard]] constexpr auto
matrix_one_norm(const sparse_matrix<Type, Pattern> &value) -> Type;

template <typename Value>
  requires sla::is_expression<Value>
[[nodiscard]] constexpr auto matrix_one_norm(const Value &value)
    -> sla::element_t<Value>;

template <typename Type, sparsity_pattern auto Lhs, sparsity_pattern auto Rhs>
  requires(Lhs.rows == Rhs.rows and Lhs.columns == Rhs.columns)
[[nodiscard]] constexpr auto operator==(const sparse_matrix<Type, Lhs> &lhs,
                                        const sparse_matrix<Type, Rhs> &rhs)
    -> bool;

template <typename Lhs, typename Rhs>
  requires(sla::same_shape<Lhs, Rhs> and sla::any_expression<Lhs, Rhs>)
[[nodiscard]] constexpr auto operator==(const Lhs &lhs, const Rhs &rhs) -> bool;

template <typename Lhs, typename Rhs>
  requires sla::same_shape<Lhs, Rhs>
[[nodiscard]] constexpr auto operator+(const Lhs &lhs, const Rhs &rhs)
    -> sparse_expression<sla::addition, Lhs, Rhs>;

template <typename Lhs, typename Rhs>
  requires sla::same_shape<Lhs, Rhs>
[[nodiscard]] constexpr auto operator-(const Lhs &lhs, const Rhs &rhs)
    -> sparse_expression<sla::subtraction, Lhs, Rhs>;

template <typename Value>
  requires sla::operand<Value>
[[nodiscard]] constexpr auto operator-(const Value &value)
    -> sparse_expression<sla::negation, Value>;

template <typename Lhs, typename Rhs>
  requires sla::multipliable<Lhs, Rhs>
[[nodiscard]] constexpr auto operator*(const Lhs &lhs, const Rhs &rhs)
    -> sparse_expression<sla::multiplication, Lhs, Rhs>;

template <typename Lhs, typename Scalar>
  requires(sla::operand<Lhs> and sla::is_lossless<Scalar, sla::element_t<Lhs>>)
[[nodiscard]] constexpr auto operator*(const Lhs &lhs, const Scalar &rhs)
    -> sparse_expression<sla::right_scaling<sla::element_t<Lhs>>, Lhs>;

template <typename Scalar, typename Rhs>
  requires(sla::operand<Rhs> and sla::is_lossless<Scalar, sla::element_t<Rhs>>)
[[nodiscard]] constexpr auto operator*(const Scalar &lhs, const Rhs &rhs)
    -> sparse_expression<sla::left_scaling<sla::element_t<Rhs>>, Rhs>;

template <typename Type, sparsity_pattern auto Lhs, typename Rhs>
  requires(sla::same_shape<sparse_matrix<Type, Lhs>, Rhs> and
           sla::holds_sum<Lhs, Rhs::structure>)
constexpr auto operator+=(sparse_matrix<Type, Lhs> &lhs, const Rhs &rhs)
    -> sparse_matrix<Type, Lhs> &;

template <typename Type, sparsity_pattern auto Lhs, typename Rhs>
  requires(sla::same_shape<sparse_matrix<Type, Lhs>, Rhs> and
           sla::holds_difference<Lhs, Rhs::structure>)
constexpr auto operator-=(sparse_matrix<Type, Lhs> &lhs, const Rhs &rhs)
    -> sparse_matrix<Type, Lhs> &;

template <typename Type, sparsity_pattern auto Lhs, typename Rhs>
  requires(sla::multipliable<sparse_matrix<Type, Lhs>, Rhs> and
           sla::holds_product<Lhs, Rhs::structure>)
constexpr auto operator*=(sparse_matrix<Type, Lhs> &lhs, const Rhs &rhs)
    -> sparse_matrix<Type, Lhs> &;

template <typename Type, sparsity_pattern auto Pattern, typename Scalar>
  requires(sla::is_lossless<Scalar, Type> and sla::holds_scaling<Pattern>)
constexpr auto operator*=(sparse_matrix<Type, Pattern> &lhs, const Scalar &rhs)
    -> sparse_matrix<Type, Pattern> &;

template <typename Lhs, typename Rhs>
  requires sla::divisible<Lhs, Rhs>
[[nodiscard]] constexpr auto operator/(const Lhs &lhs, const Rhs &rhs)
    -> sparse_expression<sla::quotient, Lhs, Rhs>;

template <typename Lhs, typename Scalar>
  requires(sla::operand<Lhs> and sla::is_lossless<Scalar, sla::element_t<Lhs>>)
[[nodiscard]] constexpr auto operator/(const Lhs &lhs, const Scalar &rhs)
    -> sparse_expression<sla::scalar_division<sla::element_t<Lhs>>, Lhs>;

template <typename Type, sparsity_pattern auto Pattern>
[[nodiscard]] constexpr auto
transposed(const sparse_matrix<Type, Pattern> &value)
    -> sparse_matrix<Type, sparse::pattern_transpose<Pattern>>;

template <typename Value>
  requires sla::is_expression<Value>
[[nodiscard]] constexpr auto transposed(const Value &value)
    -> sparse_matrix<sla::element_t<Value>,
                     sparse::pattern_transpose<Value::structure>>;

//! @}
} // namespace fcarouge

#endif // FCAROUGE_SPARSE_LINEAR_ALGEBRA_HPP
