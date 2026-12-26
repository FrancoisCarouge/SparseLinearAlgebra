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

#ifndef FCAROUGE_SPARSE_LINEAR_ALGEBRA_ALGORITHM_PRODUCT_TPP
#define FCAROUGE_SPARSE_LINEAR_ALGEBRA_ALGORITHM_PRODUCT_TPP

#include "fcarouge/sparse_linear_algebra/internal/combine.hpp"
#include "fcarouge/sparse_linear_algebra/internal/constant.hpp"
#include "fcarouge/sparse_linear_algebra/internal/utility.hpp"
#include "fcarouge/sparse_linear_algebra/pattern_algebra.hpp"
#include "fcarouge/sparse_linear_algebra_forward.hpp"

#include <array>
#include <cstddef>
#include <span>
#include <type_traits>
#include <utility>

namespace fcarouge {
namespace sparse_linear_algebra::internal {
//! @brief The elementary products of a matrix product, grouped by result
//! element, in the order of the stored elements of the left factor within each
//! group.
template <auto Lhs, auto Rhs>
inline constexpr auto product_terms{
    [] -> std::array<term, sparse::product_term_count<Lhs, Rhs>> {
      constexpr auto result_pattern{sparse::pattern_product<Lhs, Rhs>};
      std::array<term, sparse::product_term_count<Lhs, Rhs>> listed{};
      std::array<std::size_t, result_pattern.stored + 1> next{};
      std::size_t index{0};

      for (std::size_t i{0}; i < position_count<Lhs>; ++i) {
        const auto [row, inner]{Lhs.positions[i]};
        const std::size_t inner_end{row_bounds<Rhs>[inner + 1]};

        for (std::size_t j{row_bounds<Rhs>[inner]}; j < inner_end; ++j) {
          listed[index] = {
              .result = result_pattern.index_of(row, Rhs.positions[j].column),
              .lhs = i,
              .rhs = j};
          ++next[listed[index].result + 1];
          ++index;
        }
      }

      // A stable counting sort by result element: the first position of each
      // group, then the terms in their listed order.
      for (std::size_t i{0}; i < result_pattern.stored; ++i) {
        next[i + 1] += next[i];
      }

      std::array<term, sparse::product_term_count<Lhs, Rhs>> result{};

      for (const term &element : listed) {
        result[next[element.result]] = element;
        ++next[element.result];
      }

      return result;
    }()};

//! @brief Whether each elementary product of a matrix product, in the order of
//! its table, is the first of its result element, which it starts rather than
//! adds to.
template <auto Lhs, auto Rhs>
inline constexpr auto product_term_starts{
    [] -> std::array<bool, sparse::product_term_count<Lhs, Rhs>> {
      constexpr const auto &table{product_terms<Lhs, Rhs>};
      std::array<bool, sparse::product_term_count<Lhs, Rhs>> result{};

      for (std::size_t i{0}; i < sparse::product_term_count<Lhs, Rhs>; ++i) {
        result[i] = i == 0 || table[i - 1].result != table[i].result;
      }

      return result;
    }()};

//! @brief The count of fold expressions expanding the elementary products of
//! a matrix product.
template <auto Lhs, auto Rhs>
inline constexpr std::size_t product_fold_count{
    fold_count<sparse::product_term_count<Lhs, Rhs>>};

//! @brief The count of elementary products of a fold expression of a matrix
//! product.
template <auto Lhs, auto Rhs, std::size_t Fold>
inline constexpr std::size_t product_fold_term_count{
    fold_term_count<sparse::product_term_count<Lhs, Rhs>, Fold>};

//! @brief Accumulate an elementary product of listed positions, unless its
//! result is a constant.
//!
//! @details The constants are read in the expression: the compiler simplifies
//! what keeps the value, a product by one, by two, or by a negative one.
//!
//! @tparam Rank The index of the stored element of the result, or `absent`.
//! @tparam Starts Whether the term is the first of its result.
//! @tparam Lhs The position of the left-hand side to read.
//! @tparam Rhs The position of the right-hand side to read.
template <std::size_t Rank, bool Starts, operand Lhs, operand Rhs,
          typename Type, std::size_t ResultSize, std::size_t LhsSize,
          std::size_t RhsSize>
constexpr void accumulate_term(const std::span<Type, ResultSize> &result,
                               const std::span<const Type, LhsSize> &lhs,
                               const std::span<const Type, RhsSize> &rhs) {
  if constexpr (Rank == sparse::absent) {
    static_cast<void>(result);
    static_cast<void>(lhs);
    static_cast<void>(rhs);
  } else if constexpr (Starts) {
    result[Rank] = read_operand<Lhs>(lhs) * read_operand<Rhs>(rhs);
  } else {
    result[Rank] += read_operand<Lhs>(lhs) * read_operand<Rhs>(rhs);
  }
}

//! @brief Accumulate a run of elementary products into their result elements.
//!
//! @details Each elementary product is a separate expression of compile-time
//! indexes, rather than a loop over a table of indexes loaded from memory: the
//! compilers keep the result elements in registers. The first product of a
//! result element starts it, and the others accumulate into it, in the order
//! of the table: no addition to a zero, which would turn a negative zero
//! product into a positive zero. A constant of a factor is a literal value of
//! its products, and the products of a constant of the result are not computed.
template <std::size_t Fold, auto Lhs, auto Rhs, auto Result, typename Type,
          std::size_t... Terms>
constexpr void product_fold(sparse_matrix<Type, Result> &result,
                            const sparse_matrix<Type, Lhs> &lhs,
                            const sparse_matrix<Type, Rhs> &rhs,
                            std::index_sequence<Terms...> terms) {
  static_cast<void>(terms);

  constexpr const auto &table{
      product_terms<listed_pattern<Lhs>, listed_pattern<Rhs>>};
  constexpr const auto &starts{
      product_term_starts<listed_pattern<Lhs>, listed_pattern<Rhs>>};
  constexpr std::size_t first{Fold * fold_size};

  if constexpr (has_constants(Lhs) or has_constants(Rhs)) {
    constexpr const auto &ranks{stored_ranks<Result>};
    constexpr const auto &lhs_operands{operands<Lhs>};
    constexpr const auto &rhs_operands{operands<Rhs>};
    const auto result_elements{result.data()};
    const auto lhs_elements{lhs.data()};
    const auto rhs_elements{rhs.data()};

    (accumulate_term<ranks[table[first + Terms].result], starts[first + Terms],
                     lhs_operands[table[first + Terms].lhs],
                     rhs_operands[table[first + Terms].rhs]>(
         result_elements, lhs_elements, rhs_elements),
     ...);
  } else {
    ((starts[first + Terms] ? result.data()[table[first + Terms].result] =
                                  lhs.data()[table[first + Terms].lhs] *
                                  rhs.data()[table[first + Terms].rhs]
                            : result.data()[table[first + Terms].result] +=
                              lhs.data()[table[first + Terms].lhs] *
                              rhs.data()[table[first + Terms].rhs]),
     ...);
  }
}

//! @brief The most elementary products a matrix product expands at compile
//! time, beyond which it accumulates them in a loop.
//!
//! @details The expanded products keep the small products in registers, where
//! a loop over the stored elements is several times slower. Each expanded
//! product is an expression of its own, and the compilers' time and memory
//! grow with them: beyond a few thousand, their cost bounds the size of the
//! products a program can compile, while the loop's run time catches up with
//! the expanded products'.
inline constexpr std::size_t unrolled_term_limit{4096};

//! @brief Accumulate the elementary products of a row of a matrix product, by
//! column of the result.
//!
//! @details The first product of a result element starts its accumulator, the
//! others accumulate into it, in the order of the stored elements of the left
//! factor, the order of the expanded products: both compute the same values.
template <auto Lhs, auto Rhs, typename Type>
constexpr void accumulate_row(std::array<Type, column_count<Rhs>> &accumulator,
                              std::array<bool, column_count<Rhs>> &started,
                              const sparse_matrix<Type, Lhs> &lhs,
                              const sparse_matrix<Type, Rhs> &rhs,
                              std::size_t row) {
  constexpr const auto &lhs_bounds{row_bounds<Lhs>};
  constexpr const auto &rhs_bounds{row_bounds<Rhs>};
  constexpr const auto &lhs_columns{columns_table<Lhs>};
  constexpr const auto &rhs_columns{columns_table<Rhs>};
  const auto lhs_elements{lhs.data()};
  const auto rhs_elements{rhs.data()};

  for (std::size_t i{lhs_bounds[row]}; i < lhs_bounds[row + 1]; ++i) {
    const std::size_t inner{lhs_columns[i]};

    for (std::size_t j{rhs_bounds[inner]}; j < rhs_bounds[inner + 1]; ++j) {
      const std::size_t column{rhs_columns[j]};

      if (started[column]) {
        accumulator[column] += lhs_elements[i] * rhs_elements[j];
      } else {
        accumulator[column] = lhs_elements[i] * rhs_elements[j];
        started[column] = true;
      }
    }
  }
}

//! @brief A matrix product, of all its elementary products, accumulated a row
//! of the result at a time.
//!
//! @details For each row of the left factor, each stored element scales the row
//! of the right factor it selects into an accumulator of a row of the result,
//! whose stored elements are then gathered. The compile-time tables are the row
//! bounds and the columns of the patterns, linear in their stored elements,
//! rather than the elementary products.
template <auto Lhs, auto Rhs, typename Type>
[[nodiscard]] constexpr auto row_product(const sparse_matrix<Type, Lhs> &lhs,
                                         const sparse_matrix<Type, Rhs> &rhs)
    -> sparse_matrix<Type, sparse::pattern_product<Lhs, Rhs>> {
  constexpr auto result_pattern{sparse::pattern_product<Lhs, Rhs>};
  constexpr const auto &result_bounds{row_bounds<result_pattern>};
  constexpr const auto &result_columns{columns_table<result_pattern>};

  sparse_matrix<Type, result_pattern> result;
  std::array<Type, column_count<Rhs>> accumulator{};
  std::array<bool, column_count<Rhs>> started{};
  const auto result_elements{result.data()};

  for (std::size_t row{0}; row < Lhs.rows; ++row) {
    accumulate_row(accumulator, started, lhs, rhs, row);

    for (std::size_t k{result_bounds[row]}; k < result_bounds[row + 1]; ++k) {
      const std::size_t column{result_columns[k]};

      result_elements[k] = accumulator[column];
      started[column] = false;
    }
  }

  return result;
}

//! @brief A matrix product of factors with constants, accumulated a row at a
//! time: that of the matrices of their listed positions, stored.
template <auto Lhs, auto Rhs, typename Type>
  requires(has_constants(Lhs) or has_constants(Rhs))
[[nodiscard]] constexpr auto row_product(const sparse_matrix<Type, Lhs> &lhs,
                                         const sparse_matrix<Type, Rhs> &rhs)
    -> sparse_matrix<Type, sparse::pattern_product<Lhs, Rhs, Type>> {
  return narrow<sparse::pattern_product<Lhs, Rhs, Type>>(
      row_product(listed(lhs), listed(rhs)));
}

//! @brief A matrix product, of all its elementary products.
template <auto Lhs, auto Rhs, typename Type, std::size_t... Folds>
[[nodiscard]] constexpr auto product(const sparse_matrix<Type, Lhs> &lhs,
                                     const sparse_matrix<Type, Rhs> &rhs,
                                     std::index_sequence<Folds...> folds)
    -> sparse_matrix<Type, sparse::pattern_product<Lhs, Rhs, Type>> {
  static_cast<void>(folds);

  sparse_matrix<Type, sparse::pattern_product<Lhs, Rhs, Type>> result;

  (product_fold<Folds>(result, lhs, rhs,
                       std::make_index_sequence<product_fold_term_count<
                           listed_pattern<Lhs>, listed_pattern<Rhs>, Folds>>{}),
   ...);

  return result;
}

//! @brief The operation scaling an element by a factor on its right.
//!
//! @details A function of the element type only, as `sum` is.
template <typename Type>
[[nodiscard]] constexpr auto right_scaling(const Type &factor) {
  return [&factor](const Type &element) -> Type { return element * factor; };
}

//! @brief The operation scaling an element by a factor on its left.
//!
//! @details A function of the element type only, as `sum` is.
template <typename Type>
[[nodiscard]] constexpr auto left_scaling(const Type &factor) {
  return [&factor](const Type &element) -> Type { return factor * element; };
}

//! @brief The index of the first elementary product of each row of a matrix
//! product, and their count.
//!
//! @details From the patterns alone, rather than from the table of elementary
//! products, whose evaluation is near Clang's limit at its largest.
template <auto Lhs, auto Rhs>
inline constexpr auto product_row_term_bounds{
    [] -> std::array<std::size_t, row_count<Lhs> + 1> {
      std::array<std::size_t, row_count<Lhs> + 1> result{};

      for (std::size_t i{0}; i < position_count<Lhs>; ++i) {
        const auto [row, inner]{Lhs.positions[i]};

        result[row + 1] += row_bounds<Rhs>[inner + 1] - row_bounds<Rhs>[inner];
      }

      for (std::size_t row{0}; row < Lhs.rows; ++row) {
        result[row + 1] += result[row];
      }

      return result;
    }()};

//! @brief The count of elementary products of a row of a matrix product.
template <auto Lhs, auto Rhs, std::size_t Row>
inline constexpr std::size_t product_row_term_count{
    product_row_term_bounds<Lhs, Rhs>[Row + 1] -
    product_row_term_bounds<Lhs, Rhs>[Row]};

//! @brief The count of stored elements of a row of a matrix product.
template <auto Product, std::size_t Row>
inline constexpr std::size_t product_row_size{row_bounds<Product>[Row + 1] -
                                              row_bounds<Product>[Row]};

//! @brief The stored elements of the left factor at positions its product does
//! not store, the zeros of a product in place.
template <auto Lhs, auto Product>
inline constexpr auto product_zeros{
    []
    -> std::array<std::size_t, position_count<Lhs> - position_count<Product>> {
      constexpr const auto &indexes{projection<Product, Lhs>};
      std::array<std::size_t, position_count<Lhs> - position_count<Product>>
          result{};
      std::size_t count{0};

      for (std::size_t i{0}; i < position_count<Lhs>; ++i) {
        if (indexes[i] == sparse::absent) {
          result[count] = i;
          ++count;
        }
      }

      return result;
    }()};

//! @brief The index in the left factor of a stored element of its product.
//!
//! @details The same index for the same pattern, rather than a read of a table
//! of every index, which the program would hold.
template <auto Lhs, auto Product>
[[nodiscard]] constexpr auto product_index(std::size_t index) -> std::size_t {
  if constexpr (Lhs == Product) {
    return index;
  } else {
    return projection<Lhs, Product>[index];
  }
}

//! @brief Whether a product of a left factor is computed apart, then assigned,
//! rather than in place.
//!
//! @details Each expanded row of a product in place is an instantiation naming
//! both patterns, whose compile time and memory grow with the square of the
//! rows: beyond the rows of a fold expression, the product is expanded apart.
//! So is a product of factors with constants, which no longer reads them in
//! place.
template <auto Lhs, auto Rhs>
inline constexpr bool is_product_apart{
    has_constants(Lhs) or has_constants(Rhs) or
    (sparse::product_term_count<Lhs, Rhs> <= unrolled_term_limit and
     (row_count<Lhs> > fold_size))};

//! @brief Replace a row of the left factor by that of its product.
//!
//! @details The buffer, of that row alone, keeps its elements in registers,
//! when the elementary products of the row expand in the same function: a
//! function per run of them leaves the buffer in memory, several times slower.
//! They expand as the initializers of a list, evaluated in order, whose count
//! the bracket depth of the compilers does not limit, unlike that of a fold
//! expression. A row of the product only reads the same row of the left factor:
//! the replaced rows are no longer read.
template <auto Lhs, auto Rhs, std::size_t Row, typename Type,
          std::size_t... Terms>
constexpr void product_row_in_place(sparse_matrix<Type, Lhs> &lhs,
                                    const sparse_matrix<Type, Rhs> &rhs,
                                    std::index_sequence<Terms...> terms) {
  static_cast<void>(terms);

  if constexpr (sizeof...(Terms) > 0) {
    constexpr auto product_pattern{sparse::pattern_product<Lhs, Rhs>};
    constexpr const auto &table{product_terms<Lhs, Rhs>};
    constexpr const auto &starts{product_term_starts<Lhs, Rhs>};
    constexpr std::size_t offset{row_bounds<product_pattern>[Row]};
    constexpr std::size_t first{product_row_term_bounds<Lhs, Rhs>[Row]};
    const auto lhs_elements{lhs.data()};
    const auto rhs_elements{rhs.data()};
    std::array<Type, product_row_size<product_pattern, Row>> buffer{};

    static_cast<void>(std::array<bool, sizeof...(Terms)>{
        (static_cast<void>(starts[first + Terms]
                               ? buffer[table[first + Terms].result - offset] =
                                     lhs_elements[table[first + Terms].lhs] *
                                     rhs_elements[table[first + Terms].rhs]
                               : buffer[table[first + Terms].result - offset] +=
                                 lhs_elements[table[first + Terms].lhs] *
                                 rhs_elements[table[first + Terms].rhs]),
         true)...});

    for (std::size_t i{0}; i < buffer.size(); ++i) {
      lhs_elements[product_index<Lhs, product_pattern>(offset + i)] = buffer[i];
    }
  }
}

//! @brief A matrix product in place of its left factor, of all its elementary
//! products, a row at a time.
template <auto Lhs, auto Rhs, typename Type, std::size_t... Rows>
constexpr void product_in_place(sparse_matrix<Type, Lhs> &lhs,
                                const sparse_matrix<Type, Rhs> &rhs,
                                std::index_sequence<Rows...> rows) {
  static_cast<void>(rows);

  (product_row_in_place<Lhs, Rhs, Rows>(
       lhs, rhs,
       std::make_index_sequence<product_row_term_count<Lhs, Rhs, Rows>>{}),
   ...);
}

//! @brief A matrix product in place of its left factor, accumulated a row at a
//! time.
template <auto Lhs, auto Rhs, typename Type>
constexpr void row_product_in_place(sparse_matrix<Type, Lhs> &lhs,
                                    const sparse_matrix<Type, Rhs> &rhs) {
  constexpr auto product_pattern{sparse::pattern_product<Lhs, Rhs>};
  constexpr const auto &bounds{row_bounds<product_pattern>};
  constexpr const auto &columns{columns_table<product_pattern>};

  std::array<Type, column_count<Rhs>> accumulator{};
  std::array<bool, column_count<Rhs>> started{};
  const auto lhs_elements{lhs.data()};

  for (std::size_t row{0}; row < Lhs.rows; ++row) {
    accumulate_row(accumulator, started, lhs, rhs, row);

    for (std::size_t i{bounds[row]}; i < bounds[row + 1]; ++i) {
      const std::size_t column{columns[i]};

      lhs_elements[product_index<Lhs, product_pattern>(i)] =
          accumulator[column];
      started[column] = false;
    }
  }
}

//! @brief Scale each column of a matrix by its element of a diagonal matrix.
//!
//! @details A diagonal matrix is scaled element by element, possibly by itself.
//! Otherwise, the diagonal is copied first: the compilers vectorize the loops
//! knowing that no write changes it. A dense matrix is scaled by whole rows,
//! without a table of columns.
template <auto Lhs, auto Rhs, typename Type>
constexpr void scale_columns(sparse_matrix<Type, Lhs> &lhs,
                             const sparse_matrix<Type, Rhs> &rhs) {
  const auto lhs_elements{lhs.data()};

  if constexpr (Lhs == Rhs) {
    const auto rhs_elements{rhs.data()};

    for (std::size_t i{0}; i < Lhs.stored; ++i) {
      lhs_elements[i] = lhs_elements[i] * rhs_elements[i];
    }
  } else {
    const sparse_matrix<Type, Rhs> diagonal{rhs};
    const auto factors{diagonal.data()};

    if constexpr (is_dense<Lhs>) {
      for (std::size_t row{0}; row < Lhs.rows; ++row) {
        for (std::size_t column{0}; column < Lhs.columns; ++column) {
          const std::size_t index{(row * Lhs.columns) + column};

          lhs_elements[index] = lhs_elements[index] * factors[column];
        }
      }
    } else {
      constexpr const auto &columns{columns_table<Lhs>};

      for (std::size_t i{0}; i < Lhs.stored; ++i) {
        lhs_elements[i] = lhs_elements[i] * factors[columns[i]];
      }
    }
  }
}

//! @brief A matrix product in place of its left factor, the right factor being
//! another matrix.
//!
//! @details The products expand at compile time up to the limit of the
//! multiplication, beyond which they accumulate in a loop. The elements the
//! product does not store are zeros, as assigning it makes them.
template <auto Lhs, auto Rhs, typename Type>
constexpr void multiply_in_place(sparse_matrix<Type, Lhs> &lhs,
                                 const sparse_matrix<Type, Rhs> &rhs) {
  if constexpr (sparse::product_term_count<Lhs, Rhs> > unrolled_term_limit) {
    row_product_in_place(lhs, rhs);
  } else {
    product_in_place(lhs, rhs, std::make_index_sequence<row_count<Lhs>>{});
  }

  constexpr auto product_pattern{sparse::pattern_product<Lhs, Rhs>};

  for (const std::size_t index : product_zeros<Lhs, product_pattern>) {
    lhs.data()[index] = Type{};
  }
}

} // namespace sparse_linear_algebra::internal

//! @brief Matrix multiplication, of matrices and vectors of compatible shapes,
//! of any patterns.
//!
//! @details The result stores the structural product of the factors' patterns:
//! a position reached by at least one elementary product. Only the elementary
//! products the patterns admit are computed.
//!
//! @complexity Linear in the count of stored elements of the result and of
//! elementary products `t`, `product_term_count`, `O(nnz(result) + t)`.
//! Constant space up to 4096 elementary products, `O(1)`, expanded at compile
//! time, linear in the count of columns of the result beyond, `O(c)`, an
//! accumulator each. At compile time, slightly more than linear in the count of
//! elementary products, `O(t log t)`, up to 4096 of them, about 800000 steps,
//! near Clang's default limit of 1048576, and that of its pattern,
//! `sparse::pattern_product`, `O(rc + nnz(lhs) ⌈c / 64⌉)`, beyond.
template <typename Type, sparsity_pattern auto Lhs, sparsity_pattern auto Rhs>
  requires(Lhs.columns == Rhs.rows)
[[nodiscard]] constexpr auto operator*(const sparse_matrix<Type, Lhs> &lhs,
                                       const sparse_matrix<Type, Rhs> &rhs)
    -> sparse_matrix<Type, sparse::pattern_product<Lhs, Rhs, Type>> {
  constexpr auto lhs_listed{sla::listed_pattern<Lhs>};
  constexpr auto rhs_listed{sla::listed_pattern<Rhs>};

  if constexpr (sparse::product_term_count<lhs_listed, rhs_listed> <=
                sla::unrolled_term_limit) {
    return sla::product(lhs, rhs,
                        std::make_index_sequence<
                            sla::product_fold_count<lhs_listed, rhs_listed>>{});
  } else {
    return sla::row_product(lhs, rhs);
  }
}

//! @brief Scaling by a scalar factor, on the right, of the same pattern.
//!
//! @details The factor converts to the element type without a loss: a
//! scalar the element type would not hold exactly does not compile, for
//! example a `double` factor of a `float` matrix.
//!
//! @note A structural zero stays an exact zero, whatever the factor: see the
//! note on non-finite values.
//!
//! @complexity Linear in the count of stored elements, `O(nnz)`. Constant
//! space, `O(1)`.
template <typename Type, sparsity_pattern auto Pattern, typename Scalar>
  requires sla::is_lossless<Scalar, Type>
[[nodiscard]] constexpr auto operator*(const sparse_matrix<Type, Pattern> &lhs,
                                       const Scalar &rhs)
    -> sparse_matrix<Type, sparse::pattern_scaled<Pattern>> {
  const Type factor{static_cast<Type>(rhs)};

  sparse_matrix<Type, sparse::pattern_scaled<Pattern>> result;

  sla::map(result, lhs, sla::right_scaling(factor));

  return result;
}

//! @brief Scaling by a scalar factor, on the left, of the same pattern.
//!
//! @details The factor converts to the element type without a loss: a
//! scalar the element type would not hold exactly does not compile, for
//! example a `double` factor of a `float` matrix.
//!
//! @note A structural zero stays an exact zero, whatever the factor: see the
//! note on non-finite values.
//!
//! @complexity Linear in the count of stored elements, `O(nnz)`. Constant
//! space, `O(1)`.
template <typename Type, sparsity_pattern auto Pattern, typename Scalar>
  requires sla::is_lossless<Scalar, Type>
[[nodiscard]] constexpr auto operator*(const Scalar &lhs,
                                       const sparse_matrix<Type, Pattern> &rhs)
    -> sparse_matrix<Type, sparse::pattern_scaled<Pattern>> {
  const Type factor{static_cast<Type>(lhs)};

  sparse_matrix<Type, sparse::pattern_scaled<Pattern>> result;

  sla::map(result, rhs, sla::left_scaling(factor));

  return result;
}

//! @brief Multiplication assignment by a matrix, whose product stores no
//! position the assigned matrix does not store.
//!
//! @details Computes the values of `lhs = lhs * rhs`, in place, a row at a
//! time: a row of the product only depends on the same row of the assigned
//! matrix. A position the product does not store becomes a zero. The pattern of
//! a matrix is part of its type and cannot widen: a product storing a position
//! the assigned matrix does not store does not compile, as the element would be
//! lost, for example that of two tridiagonal matrices, or of another shape. A
//! constant of the assigned matrix cannot change either: a product of another
//! value at its position does not compile. The factors may be the same matrix.
//!
//! @return The assigned matrix.
//!
//! @complexity Linear in the count of stored elements of the assigned matrix
//! and of elementary products `t`, `product_term_count`, `O(nnz(lhs) + t)`.
//! Linear space in the count of columns, `O(c)`, a row of the product or a
//! diagonal right factor, and that of a copy, `O(nnz(rhs))`, when the factors
//! have the same pattern. Beyond 256 rows, up to 4096 elementary products, that
//! of the multiplication's result, `O(nnz(lhs))`, which is then assigned, as
//! with a constant. At compile time, that of the multiplication operator, and
//! an instantiation per row, up to 256 rows, `O(r)`.
template <typename Type, sparsity_pattern auto Lhs, sparsity_pattern auto Rhs>
  requires(Lhs.columns == Rhs.rows) and
          sparse::is_subset_of<sparse::pattern_product<Lhs, Rhs, Type>, Lhs> and
          sla::keeps_constants<sparse::pattern_product<Lhs, Rhs, Type>, Lhs>
constexpr auto operator*=(sparse_matrix<Type, Lhs> &lhs,
                          const sparse_matrix<Type, Rhs> &rhs)
    -> sparse_matrix<Type, Lhs> & {
  if constexpr (Rhs == sparse::diagonal<sla::column_count<Rhs>>) {
    sla::scale_columns(lhs, rhs);
  } else if constexpr (sla::is_product_apart<Lhs, Rhs>) {
    lhs = lhs * rhs;
  } else if constexpr (Lhs == Rhs) {
    // Only factors of the same pattern, thus of the same type, can be the same
    // matrix: the right factor would then change with each row of the product.
    // A copy whether or not they are, as a test would expand the product twice.
    const sparse_matrix<Type, Rhs> factor{rhs};

    sla::multiply_in_place(lhs, factor);
  } else {
    sla::multiply_in_place(lhs, rhs);
  }

  return lhs;
}

//! @brief Scaling assignment by a scalar factor, of the same pattern.
//!
//! @details Computes the values of `lhs = lhs * rhs`, in place. The factor
//! converts to the element type without a loss: a scalar the element type
//! would not hold exactly does not compile, for example a `double` factor of a
//! `float` matrix. A matrix with constants does not compile either, as a factor
//! known at run time only would change them. The factor may be an element of
//! the assigned matrix.
//!
//! @note A structural zero stays an exact zero, whatever the factor: see the
//! note on non-finite values.
//!
//! @return The assigned matrix.
//!
//! @complexity Linear in the count of stored elements, `O(nnz)`. Constant
//! space, `O(1)`.
template <typename Type, sparsity_pattern auto Pattern, typename Scalar>
  requires(sla::is_lossless<Scalar, Type> and not sla::has_constants(Pattern))
constexpr auto operator*=(sparse_matrix<Type, Pattern> &lhs, const Scalar &rhs)
    -> sparse_matrix<Type, Pattern> & {
  // A copy, before the first element changes: the factor may be one of them.
  const Type factor{static_cast<Type>(rhs)};

  for (Type &element : lhs.data()) {
    element = element * factor;
  }

  return lhs;
}
} // namespace fcarouge

#endif // FCAROUGE_SPARSE_LINEAR_ALGEBRA_ALGORITHM_PRODUCT_TPP
