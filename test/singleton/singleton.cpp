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

#include "fcarouge/sparse_linear_algebra.hpp"

#include <cassert>
#include <concepts>

namespace fcarouge::test {
namespace {
using singleton = sparse_matrix<double, sparse::dense<1, 1>>;
using empty_singleton = sparse_matrix<double, sparse::zero<1, 1>>;

template <typename Matrix>
concept writable = requires(Matrix value) {
  { value[] } -> std::same_as<double &>;
  { value.template at<>() } -> std::same_as<double &>;
};

template <typename Matrix>
concept readable = requires(const Matrix value) {
  { value[] } -> std::same_as<double>;
  { value.template at<>() } -> std::same_as<double>;
};

template <typename Matrix, typename Element>
concept assignable_from =
    requires(Matrix value, const Element &element) { value = element; };

//! @test Verifies the singleton is read without an index, but only a stored
//! singleton has a reference for a write, or an assignment of its element.
static_assert(readable<singleton>);
static_assert(readable<empty_singleton>);
static_assert(writable<singleton>);
static_assert(not writable<empty_singleton>);
static_assert(assignable_from<singleton, double>);
static_assert(not assignable_from<empty_singleton, double>);

//! @test Verifies the singleton converts to its element explicitly only, and
//! only the singleton does.
static_assert(std::constructible_from<double, singleton>);
static_assert(std::constructible_from<double, empty_singleton>);
static_assert(not std::convertible_to<singleton, double>);
static_assert(not std::constructible_from<
              double, sparse_matrix<double, sparse::dense<2, 1>>>);

//! @test Verifies a lossy assignment of the element does not compile.
static_assert(
    not assignable_from<sparse_matrix<float, sparse::dense<1, 1>>, double>);
static_assert(assignable_from<singleton, int>);

//! @test Verifies the singleton matrix, stored or a structural zero.
[[maybe_unused]] const auto test{
    [] -> int {
      // Not a constant expression: every operation below is `constexpr`, and
      // this test would otherwise be evaluated at compile time, and never at
      // run time.
      [[maybe_unused]] const volatile int run_time{0};

      assert(run_time == 0);

      singleton value{2.};
      const singleton other{5.};
      const empty_singleton none;

      assert((value.at<0, 0>() == 2.));
      assert((value[0, 0] == 2.));

      value.at<0, 0>() = 3.;

      assert((value.at<0, 0>() == 3.));

      value[0, 0] = 4.;

      assert((value.at<0, 0>() == 4.));

      // Without an index, and as its element.
      assert(value[] == 4.);
      assert(value.at<>() == 4.);
      assert(static_cast<double>(value) == 4.);
      assert(other[] == 5.);
      assert(other.at<>() == 5.);

      value[] = 6.;

      assert(value.at<>() == 6.);

      value.at<>() = 7.;

      assert(value[] == 7.);

      value = 4;

      assert(static_cast<double>(value) == 4.);

      // Arithmetic is on the element.
      assert(((value + other).at<0, 0>() == 9.));
      assert(((value - other).at<0, 0>() == -1.));
      assert(((value * other).at<0, 0>() == 20.));
      assert(((value * 2.).at<0, 0>() == 8.));
      assert(((value / 2.).at<0, 0>() == 2.));
      assert((transposed(value) == value));
      assert(dot(value, other) == 20.);

      // A structural zero singleton reads, and operates, as a zero.
      assert((none.at<0, 0>() == 0.));
      assert(none[] == 0.);
      assert(none.at<>() == 0.);
      assert(static_cast<double>(none) == 0.);
      assert((none == singleton{0.}));
      assert(((none + other) == other));
      assert(((none * other).at<0, 0>() == 0.));
      assert(dot(none, other) == 0.);

      return 0;
    }(),
};
} // namespace
} // namespace fcarouge::test
