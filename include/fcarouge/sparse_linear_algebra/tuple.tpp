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

#ifndef FCAROUGE_SPARSE_LINEAR_ALGEBRA_TUPLE_TPP
#define FCAROUGE_SPARSE_LINEAR_ALGEBRA_TUPLE_TPP

//! @file
//!
//! @brief The tuple protocol definitions, declared and documented in
//! `sparse_linear_algebra.hpp`.

#include "fcarouge/sparse_linear_algebra/internal/utility.hpp"
#include "fcarouge/sparse_linear_algebra_forward.hpp"

#include <cstddef>
#include <type_traits>
#include <utility>

template <typename Type, auto Pattern>
  requires(fcarouge::sparse_linear_algebra::internal::pattern_rank<Pattern> <=
           1)
struct std::tuple_size<fcarouge::sparse_matrix<Type, Pattern>>
    : std::integral_constant<
          std::size_t,
          fcarouge::sparse_linear_algebra::internal::row_count<Pattern> *
              fcarouge::sparse_linear_algebra::internal::column_count<
                  Pattern>> {};

template <std::size_t Index, typename Type, auto Pattern>
  requires(fcarouge::sparse_linear_algebra::internal::pattern_rank<Pattern> <=
               1 and
           (Index < Pattern.rows * Pattern.columns))
struct std::tuple_element<Index, fcarouge::sparse_matrix<Type, Pattern>> {
  using type = std::conditional_t<Pattern.stores(Index / Pattern.columns,
                                                 Index % Pattern.columns),
                                  Type, std::add_const_t<Type>>;
};

namespace fcarouge {
template <std::size_t Index, typename Matrix>
  requires(sparse_linear_algebra::internal::is_matrix<
               std::remove_cvref_t<Matrix>> and
           (std::remove_cvref_t<Matrix>::rank <= 1) and
           (Index < std::tuple_size_v<std::remove_cvref_t<Matrix>>))
[[nodiscard]] constexpr auto get(Matrix &&value) -> decltype(auto) {
  using matrix = std::remove_cvref_t<Matrix>;

  return (std::forward<Matrix>(value)
              .template at<Index / matrix::columns, Index % matrix::columns>());
}
} // namespace fcarouge

#endif // FCAROUGE_SPARSE_LINEAR_ALGEBRA_TUPLE_TPP
