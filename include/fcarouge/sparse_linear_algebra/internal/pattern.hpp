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

#ifndef FCAROUGE_SPARSE_LINEAR_ALGEBRA_INTERNAL_PATTERN_HPP
#define FCAROUGE_SPARSE_LINEAR_ALGEBRA_INTERNAL_PATTERN_HPP

//! @file
//!
//! @brief The construction of the sparsity patterns: its tags, its
//! predicates, and its verification.

#include <array>
#include <concepts>
#include <cstddef>
#include <type_traits>

namespace fcarouge::sparse_linear_algebra::internal {
//! @brief Called by a pattern's invalid construction: never defined, its call
//! ends the constant evaluation, and is the name the compiler's diagnostic
//! reports.
void position_out_of_range_or_duplicate();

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
} // namespace fcarouge::sparse_linear_algebra::internal

namespace fcarouge {
namespace sla = sparse_linear_algebra::internal;
} // namespace fcarouge

#endif // FCAROUGE_SPARSE_LINEAR_ALGEBRA_INTERNAL_PATTERN_HPP
