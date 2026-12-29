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

#ifndef FCAROUGE_SPARSE_LINEAR_ALGEBRA_COMMON_TYPE_TPP
#define FCAROUGE_SPARSE_LINEAR_ALGEBRA_COMMON_TYPE_TPP

//! @file
//!
//! @brief The common type definition, declared and documented in
//! `sparse_linear_algebra.hpp`.

#include "fcarouge/sparse_linear_algebra/internal/utility.hpp"
#include "fcarouge/sparse_linear_algebra/pattern_algebra.hpp"
#include "fcarouge/sparse_linear_algebra_forward.hpp"

#include <type_traits>

template <typename LhsType, fcarouge::sla::stored_only auto Lhs,
          typename RhsType, fcarouge::sla::stored_only auto Rhs>
  requires(Lhs.rows == Rhs.rows and Lhs.columns == Rhs.columns and
           fcarouge::sla::lossless_common_with<LhsType, RhsType>)
struct std::common_type<fcarouge::sparse_matrix<LhsType, Lhs>,
                        fcarouge::sparse_matrix<RhsType, Rhs>> {
  using type =
      fcarouge::sparse_matrix<std::common_type_t<LhsType, RhsType>,
                              fcarouge::sparse::pattern_union<Lhs, Rhs>>;
};

#endif // FCAROUGE_SPARSE_LINEAR_ALGEBRA_COMMON_TYPE_TPP
