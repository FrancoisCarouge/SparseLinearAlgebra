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

//! @brief Accumulate a run of elementary products into their result elements.
//!
//! @details Each elementary product is a separate expression of compile-time
//! indexes, rather than a loop over a table of indexes loaded from memory: the
//! compilers keep the result elements in registers. The first product of a
//! result element starts it, and the others accumulate into it, in the order
//! of the table: no addition to a zero, which would turn a negative zero
//! product into a positive zero.
template <auto Lhs, auto Rhs, std::size_t Fold, typename Type,
          std::size_t... Terms>
constexpr void
product_fold(sparse_matrix<Type, sparse::pattern_product<Lhs, Rhs>> &result,
             const sparse_matrix<Type, Lhs> &lhs,
             const sparse_matrix<Type, Rhs> &rhs,
             std::index_sequence<Terms...> terms) {
  static_cast<void>(terms);

  constexpr const auto &table{product_terms<Lhs, Rhs>};
  constexpr const auto &starts{product_term_starts<Lhs, Rhs>};
  constexpr std::size_t first{Fold * fold_size};

  ((starts[first + Terms] ? result.data()[table[first + Terms].result] =
                                lhs.data()[table[first + Terms].lhs] *
                                rhs.data()[table[first + Terms].rhs]
                          : result.data()[table[first + Terms].result] +=
                            lhs.data()[table[first + Terms].lhs] *
                            rhs.data()[table[first + Terms].rhs]),
   ...);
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

//! @brief A matrix product, of all its elementary products, accumulated a row
//! of the result at a time.
//!
//! @details For each row of the left factor, each stored element scales the row
//! of the right factor it selects into an accumulator of a row of the result,
//! whose stored elements are then gathered. The first product of a result
//! element starts its accumulator, the others accumulate into it, in the order
//! of the stored elements of the left factor, the order of the expanded
//! products: both compute the same values. The compile-time tables are the row
//! bounds and the columns of the patterns, linear in their stored elements,
//! rather than the elementary products.
template <auto Lhs, auto Rhs, typename Type>
[[nodiscard]] constexpr auto row_product(const sparse_matrix<Type, Lhs> &lhs,
                                         const sparse_matrix<Type, Rhs> &rhs)
    -> sparse_matrix<Type, sparse::pattern_product<Lhs, Rhs>> {
  constexpr auto result_pattern{sparse::pattern_product<Lhs, Rhs>};
  constexpr const auto &lhs_bounds{row_bounds<Lhs>};
  constexpr const auto &rhs_bounds{row_bounds<Rhs>};
  constexpr const auto &result_bounds{row_bounds<result_pattern>};
  constexpr const auto &lhs_columns{columns_table<Lhs>};
  constexpr const auto &rhs_columns{columns_table<Rhs>};
  constexpr const auto &result_columns{columns_table<result_pattern>};

  sparse_matrix<Type, result_pattern> result;
  std::array<Type, column_count<Rhs>> accumulator{};
  std::array<bool, column_count<Rhs>> started{};
  const auto lhs_elements{lhs.data()};
  const auto rhs_elements{rhs.data()};
  const auto result_elements{result.data()};

  for (std::size_t row{0}; row < Lhs.rows; ++row) {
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

    for (std::size_t k{result_bounds[row]}; k < result_bounds[row + 1]; ++k) {
      const std::size_t column{result_columns[k]};

      result_elements[k] = accumulator[column];
      started[column] = false;
    }
  }

  return result;
}

//! @brief A matrix product, of all its elementary products.
template <auto Lhs, auto Rhs, typename Type, std::size_t... Folds>
[[nodiscard]] constexpr auto product(const sparse_matrix<Type, Lhs> &lhs,
                                     const sparse_matrix<Type, Rhs> &rhs,
                                     std::index_sequence<Folds...> folds)
    -> sparse_matrix<Type, sparse::pattern_product<Lhs, Rhs>> {
  static_cast<void>(folds);

  sparse_matrix<Type, sparse::pattern_product<Lhs, Rhs>> result;

  (product_fold<Lhs, Rhs, Folds>(
       result, lhs, rhs,
       std::make_index_sequence<product_fold_term_count<Lhs, Rhs, Folds>>{}),
   ...);

  return result;
}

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

//! @brief Accumulate a run of elementary products of factors with constants.
template <std::size_t Fold, auto Lhs, auto Rhs, auto Result, typename Type,
          std::size_t... Terms>
constexpr void listed_product_fold(sparse_matrix<Type, Result> &result,
                                   const sparse_matrix<Type, Lhs> &lhs,
                                   const sparse_matrix<Type, Rhs> &rhs,
                                   std::index_sequence<Terms...> terms) {
  static_cast<void>(terms);

  constexpr const auto &table{
      product_terms<listed_pattern<Lhs>, listed_pattern<Rhs>>};
  constexpr const auto &starts{
      product_term_starts<listed_pattern<Lhs>, listed_pattern<Rhs>>};
  constexpr const auto &ranks{stored_ranks<Result>};
  constexpr const auto &lhs_operands{operands<Lhs>};
  constexpr const auto &rhs_operands{operands<Rhs>};
  constexpr std::size_t first{Fold * fold_size};
  const auto result_elements{result.data()};
  const auto lhs_elements{lhs.data()};
  const auto rhs_elements{rhs.data()};

  (accumulate_term<ranks[table[first + Terms].result], starts[first + Terms],
                   lhs_operands[table[first + Terms].lhs],
                   rhs_operands[table[first + Terms].rhs]>(
       result_elements, lhs_elements, rhs_elements),
   ...);
}

//! @brief A matrix product of factors with constants, of all its elementary
//! products, in the order of the product of the same factors stored.
template <auto Lhs, auto Rhs, typename Type, std::size_t... Folds>
[[nodiscard]] constexpr auto listed_product(const sparse_matrix<Type, Lhs> &lhs,
                                            const sparse_matrix<Type, Rhs> &rhs,
                                            std::index_sequence<Folds...> folds)
    -> sparse_matrix<Type, sparse::pattern_product<Lhs, Rhs, Type>> {
  static_cast<void>(folds);

  sparse_matrix<Type, sparse::pattern_product<Lhs, Rhs, Type>> result;

  (listed_product_fold<Folds>(
       result, lhs, rhs,
       std::make_index_sequence<product_fold_term_count<
           listed_pattern<Lhs>, listed_pattern<Rhs>, Folds>>{}),
   ...);

  return result;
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
  if constexpr (sla::has_constants(Lhs) or sla::has_constants(Rhs)) {
    constexpr auto lhs_listed{sla::listed_pattern<Lhs>};
    constexpr auto rhs_listed{sla::listed_pattern<Rhs>};

    if constexpr (sparse::product_term_count<lhs_listed, rhs_listed> <=
                  sla::unrolled_term_limit) {
      return sla::listed_product(
          lhs, rhs,
          std::make_index_sequence<
              sla::product_fold_count<lhs_listed, rhs_listed>>{});
    } else {
      return sla::narrow<sparse::pattern_product<Lhs, Rhs, Type>>(
          sla::listed(lhs) * sla::listed(rhs));
    }
  } else if constexpr (sparse::product_term_count<Lhs, Rhs> <=
                       sla::unrolled_term_limit) {
    return sla::product(
        lhs, rhs,
        std::make_index_sequence<sla::product_fold_count<Lhs, Rhs>>{});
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

  if constexpr (sla::has_constants(Pattern)) {
    return sla::map_listed<sparse::pattern_scaled<Pattern>>(
        lhs,
        [&factor](const Type &element) -> Type { return element * factor; });
  } else {
    sparse_matrix<Type, Pattern> result{lhs};

    for (Type &element : result.data()) {
      element = element * factor;
    }

    return result;
  }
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

  if constexpr (sla::has_constants(Pattern)) {
    return sla::map_listed<sparse::pattern_scaled<Pattern>>(
        rhs,
        [&factor](const Type &element) -> Type { return factor * element; });
  } else {
    sparse_matrix<Type, Pattern> result{rhs};

    for (Type &element : result.data()) {
      element = factor * element;
    }

    return result;
  }
}
} // namespace fcarouge

#endif // FCAROUGE_SPARSE_LINEAR_ALGEBRA_ALGORITHM_PRODUCT_TPP
