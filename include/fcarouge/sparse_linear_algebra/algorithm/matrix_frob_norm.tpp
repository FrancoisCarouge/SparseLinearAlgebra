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

#ifndef FCAROUGE_SPARSE_LINEAR_ALGEBRA_ALGORITHM_MATRIX_FROB_NORM_TPP
#define FCAROUGE_SPARSE_LINEAR_ALGEBRA_ALGORITHM_MATRIX_FROB_NORM_TPP

#include "fcarouge/sparse_linear_algebra/internal/constant.hpp"
#include "fcarouge/sparse_linear_algebra/internal/utility.hpp"
#include "fcarouge/sparse_linear_algebra_forward.hpp"

#include <concepts>
#include <cstddef>
#include <utility>

namespace fcarouge {
namespace sparse_linear_algebra::internal {
//! @brief The sum of the squares of the listed positions, in their order, in a
//! single fold expression.
template <typename Type, auto Pattern, std::size_t... Elements>
[[nodiscard]] constexpr auto
sum_of_squares_fold(const sparse_matrix<Type, Pattern> &value,
                    std::index_sequence<Elements...> elements) -> Type {
  static_cast<void>(elements);

  Type result{};

  ((result +=
    listed_element<Elements>(value) * listed_element<Elements>(value)),
   ...);

  return result;
}

//! @brief The sum of the squares of the listed positions, in their order.
template <typename Type, auto Pattern>
[[nodiscard]] constexpr auto
sum_of_squares(const sparse_matrix<Type, Pattern> &value) -> Type {
  if constexpr (is_expanded<position_count<Pattern>, Pattern>) {
    return sum_of_squares_fold(
        value, std::make_index_sequence<position_count<Pattern>>{});
  } else {
    const auto &stored{listed(value)};
    Type result{};

    for (const Type &element : stored.data()) {
      result += element * element;
    }

    return result;
  }
}
} // namespace sparse_linear_algebra::internal

//! @brief The Frobenius norm of a matrix.
//!
//! @details The square root of the sum of the squares of the stored elements.
//! Only for a floating-point element type: an integer has no exact square root.
//!
//! @note At compile time, and on a freestanding implementation, the square
//! root is the library's own, whose result is not guaranteed to be identical
//! to the last digit to that of `std::sqrt`.
//!
//! @see std::linalg::matrix_frob_norm
//!
//! @complexity Linear in the count of stored elements, `O(nnz)`. Constant
//! space, `O(1)`.
template <std::floating_point Type, sparsity_pattern auto Pattern>
[[nodiscard]] constexpr auto
matrix_frob_norm(const sparse_matrix<Type, Pattern> &value) -> Type {
  return sla::square_root(sla::sum_of_squares(value));
}
} // namespace fcarouge

#endif // FCAROUGE_SPARSE_LINEAR_ALGEBRA_ALGORITHM_MATRIX_FROB_NORM_TPP
