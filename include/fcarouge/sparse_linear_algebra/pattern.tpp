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

#ifndef FCAROUGE_SPARSE_LINEAR_ALGEBRA_PATTERN_TPP
#define FCAROUGE_SPARSE_LINEAR_ALGEBRA_PATTERN_TPP

//! @file
//!
//! @brief The member definitions of the sparsity pattern, declared in
//! `sparse_linear_algebra.hpp`.

#include "fcarouge/sparse_linear_algebra/internal/pattern.hpp"
#include "fcarouge/sparse_linear_algebra_forward.hpp"

#include <array>
#include <cstddef>
#include <utility>

namespace fcarouge::sparse {
template <std::size_t Rows, std::size_t Columns, std::size_t Count>
consteval pattern<Rows, Columns, Count>::pattern(
    [[maybe_unused]] shape_t<Rows, Columns> dimensions)
  requires(Count == 0)
{}

template <std::size_t Rows, std::size_t Columns, std::size_t Count>
template <std::size_t Size>
  requires(Size == Count)
consteval pattern<Rows, Columns, Count>::pattern(
    [[maybe_unused]] shape_t<Rows, Columns> dimensions,
    const position (&listed)[Size]) {
  for (std::size_t i{0}; i < Count; ++i) {
    const position value{listed[i]};
    std::size_t j{i};

    if (value.row >= Rows || value.column >= Columns) {
      sparse_linear_algebra::internal::position_out_of_range_or_duplicate();
    }

    for (; j > 0 && value < positions[j - 1]; --j) {
      positions[j] = positions[j - 1];
    }

    if (j > 0 && value == positions[j - 1]) {
      sparse_linear_algebra::internal::position_out_of_range_or_duplicate();
    }

    positions[j] = value;
  }
}

template <std::size_t Rows, std::size_t Columns, std::size_t Count>
template <std::size_t Size>
  requires(Size == Count and ((Rows == 1) != (Columns == 1)))
consteval pattern<Rows, Columns, Count>::pattern(
    shape_t<Rows, Columns> dimensions,
    const sparse_linear_algebra::internal::listed_index (&indexes)[Size])
    : pattern{dimensions, indexes, std::make_index_sequence<Size>{}} {}

template <std::size_t Rows, std::size_t Columns, std::size_t Count>
consteval pattern<Rows, Columns, Count>::pattern(
    [[maybe_unused]] shape_t<Rows, Columns> dimensions,
    [[maybe_unused]] sparse_linear_algebra::internal::sorted_positions_t tag,
    const std::array<position, Count> &sorted)
  requires(Count > 0)
{
  // Each position is a new value, of its fields: GCC keeps the
  // qualification of a copied constant object in a template argument, and
  // two patterns equal but for it would be two types.
  for (std::size_t i{0}; i < Count; ++i) {
    positions[i] = {sorted[i].row, sorted[i].column};
  }
}

template <std::size_t Rows, std::size_t Columns, std::size_t Count>
template <sparse_linear_algebra::internal::position_predicate Predicate>
  requires(
      sparse_linear_algebra::internal::count_of<Rows, Columns, Predicate>() ==
      Count)
consteval pattern<Rows, Columns, Count>::pattern(
    [[maybe_unused]] shape_t<Rows, Columns> dimensions,
    const Predicate &predicate) {
  std::size_t index{0};

  for (std::size_t row{0}; row < Rows; ++row) {
    for (std::size_t column{0}; column < Columns; ++column) {
      if (predicate(row, column)) {
        positions[index] = {row, column};
        ++index;
      }
    }
  }
}

template <std::size_t Rows, std::size_t Columns, std::size_t Count>
constexpr auto pattern<Rows, Columns, Count>::lower_bound(position value) const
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

template <std::size_t Rows, std::size_t Columns, std::size_t Count>
constexpr auto pattern<Rows, Columns, Count>::index_of(std::size_t row,
                                                       std::size_t column) const
    -> std::size_t {
  const position value{row, column};
  const std::size_t index{lower_bound(value)};

  return index < Count && positions[index] == value ? index : absent;
}

template <std::size_t Rows, std::size_t Columns, std::size_t Count>
constexpr auto pattern<Rows, Columns, Count>::stores(std::size_t row,
                                                     std::size_t column) const
    -> bool {
  return index_of(row, column) != absent;
}

template <std::size_t Rows, std::size_t Columns, std::size_t Count>
template <std::size_t Size, std::size_t... Order>
consteval pattern<Rows, Columns, Count>::pattern(
    shape_t<Rows, Columns> dimensions,
    const sparse_linear_algebra::internal::listed_index (&indexes)[Size],
    [[maybe_unused]] std::index_sequence<Order...> sequence)
    : pattern{dimensions, {as_position(indexes[Order])...}} {}

template <std::size_t Rows, std::size_t Columns, std::size_t Count>
consteval auto pattern<Rows, Columns, Count>::as_position(
    const sparse_linear_algebra::internal::listed_index &listed) -> position {
  if constexpr (Columns == 1) {
    return {listed.value, 0};
  } else {
    return {0, listed.value};
  }
}

template <std::size_t LhsRows, std::size_t LhsColumns, std::size_t LhsCount,
          std::size_t RhsRows, std::size_t RhsColumns, std::size_t RhsCount>
constexpr auto operator==(const pattern<LhsRows, LhsColumns, LhsCount> &lhs,
                          const pattern<RhsRows, RhsColumns, RhsCount> &rhs)
    -> bool {
  if constexpr (LhsRows != RhsRows || LhsColumns != RhsColumns ||
                LhsCount != RhsCount) {
    return false;
  } else {
    return lhs.positions == rhs.positions;
  }
}
} // namespace fcarouge::sparse

#endif // FCAROUGE_SPARSE_LINEAR_ALGEBRA_PATTERN_TPP
