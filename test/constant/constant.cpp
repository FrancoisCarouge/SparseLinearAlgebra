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
#include <cstddef>
#include <tuple>
#include <type_traits>

namespace fcarouge::test {
namespace {
using literals::operator""_c;
using literals::operator""_o;
using sparse::pattern;
using sparse::shape;

//! @brief A constant velocity transition: only its time step is stored.
inline constexpr pattern transition{shape<2, 2>,
                                    {{0, 0, 1_c}, {0, 1}, {1, 1, 1_c}}};

using transition_matrix = sparse_matrix<double, transition>;

//! @test Verifies a constant is listed, not stored, and takes no memory.
static_assert(transition.stored == 1);
static_assert(transition.constants == 2);
static_assert(transition.zeros == 1);
static_assert(transition.stores(0, 1));
static_assert(not transition.stores(0, 0));
static_assert(sizeof(transition_matrix) == sizeof(double));
static_assert(sparse::identity<3>.stored == 0);
static_assert(sparse::identity<3>.constants == 3);
static_assert(sparse::identity<3>.zeros == 6);
static_assert(pattern{shape<1, 2>, {{0, 0, 0_c}}}.constants == 1);
static_assert(pattern{shape<1, 2>, {{0, 0, 0_c}}}.zeros == 1);

//! @test Verifies only a pattern with a constant carries the constants: without
//! one, a listed pattern, or the pattern of a result, is the type it would be
//! of stored elements only.
static_assert(std::same_as<decltype(transition), const pattern<2, 2, 3, true>>);
static_assert(
    std::same_as<decltype(pattern{shape<2, 2>, {{0, 1}}}), pattern<2, 2, 1>>);
static_assert(
    std::same_as<sparse_matrix<double, sparse::pattern_scaled<transition>>,
                 sparse_matrix<double, sparse::upper_triangular<2>>>);
static_assert(
    std::same_as<
        sparse_matrix<double, sparse::pattern_sum<transition,
                                                  sparse::dense<2, 2>, double>>,
        sparse_matrix<double, sparse::dense<2, 2>>>);

//! @test Verifies the listing order does not change the pattern, and the values
//! of the constants do.
static_assert(transition ==
              pattern{shape<2, 2>, {{1, 1, 1_c}, {0, 1}, {0, 0, 1_c}}});
static_assert(transition !=
              pattern{shape<2, 2>, {{0, 0, 1_c}, {0, 1}, {1, 1, 2_c}}});
static_assert(transition != pattern{shape<2, 2>, {{0, 0}, {0, 1}, {1, 1}}});
static_assert(sparse::identity<2> ==
              pattern{shape<2, 2>, {{0, 0, 1_c}, {1, 1, 1_c}}});

//! @test Verifies a constant of zero is not a structural zero, and the zeros of
//! either sign are two constants.
static_assert(pattern{shape<1, 1>, {{0, 0, 0_c}}} != sparse::zero<1, 1>);
static_assert(pattern{shape<1, 1>, {{0, 0, 0_c}}} !=
              pattern{shape<1, 1>, {{0, 0, -0_c}}});

//! @test Verifies the construction from every row, and the reads.
inline constexpr transition_matrix motion{{1_c, 0.5}, //
                                          {0_o, 1_c}};

static_assert(motion == transition_matrix{0.5});
static_assert(motion.at<0, 0>() == 1.);
static_assert(motion.at<0, 1>() == 0.5);
static_assert(motion.at<1, 0>() == 0.);
static_assert(motion[0, 0] == 1.);
static_assert(motion[0, 1] == 0.5);
static_assert(motion[1, 0] == 0.);
static_assert(motion[1, 1] == 1.);

//! @test Verifies a constant converts to a stored element, not the reverse, nor
//! to another constant.
using stored_matrix = sparse_matrix<double, sparse::pattern_scaled<transition>>;
inline constexpr pattern other{shape<2, 2>, {{0, 0, 1_c}, {0, 1}, {1, 1, 2_c}}};
using other_matrix = sparse_matrix<double, other>;

static_assert(stored_matrix{motion} == motion);
static_assert(sparse_matrix<double, sparse::dense<2, 2>>{motion} == motion);
static_assert(std::constructible_from<stored_matrix, transition_matrix>);
static_assert(not std::constructible_from<transition_matrix, stored_matrix>);
static_assert(not std::constructible_from<other_matrix, transition_matrix>);

//! @test Verifies the common type of a matrix of constants and of itself keeps
//! them, and with another stores them.
static_assert(
    std::same_as<std::common_type_t<transition_matrix, transition_matrix>,
                 transition_matrix>);
static_assert(std::same_as<std::common_type_t<transition_matrix, other_matrix>,
                           stored_matrix>);

//! @test Verifies the operations keep the constants they compute.
static_assert(decltype(motion * motion)::structure == transition);
static_assert((motion * motion).at<0, 1>() == 1.);
static_assert(decltype(transposed(motion))::structure.stored == 1);
static_assert(transposed(motion).at<1, 0>() == 0.5);
static_assert(decltype(-motion)::structure.stored == 1);
static_assert((-motion).at<0, 0>() == -1.);
static_assert(decltype(motion * 2.)::structure.stored == 3);
static_assert((motion * 2.).at<0, 0>() == 2.);

//! @test Verifies an integer element type.
inline constexpr sparse_matrix<int, transition> counts{3};

static_assert((counts * counts).at<0, 1>() == 6);
static_assert((counts + counts).at<0, 0>() == 2);

//! @test Verifies the tuple of a vector: a constant is of a constant type.
inline constexpr pattern row_pattern{shape<1, 3>, {{0, 0, 2.5_c}, {0, 2}}};
using row = sparse_matrix<double, row_pattern>;

static_assert(std::same_as<std::tuple_element_t<0, row>, const double>);
static_assert(std::same_as<std::tuple_element_t<2, row>, double>);

//! @test Verifies the writes to the stored elements, at run time.
[[maybe_unused]] const auto test{[] -> int {
  // Not a constant expression: see the other tests.
  [[maybe_unused]] const volatile int run_time{0};

  assert(run_time == 0);

  transition_matrix value;

  value.at<0, 1>() = 0.25;

  // A position read at run time is searched, a constant not being stored.
  const volatile std::size_t first_row{0};

  assert(transition.index_of(first_row, 1) == 0);
  assert(transition.index_of(first_row, 0) == sparse::absent);

  assert(value.data().size() == 1);
  assert((value[0, 0] == 1.));
  assert((value[0, 1] == 0.25));
  assert((value[1, 0] == 0.));

  const row vector{4.};
  const auto [first, second, third]{vector};

  assert(first == 2.5);
  assert(second == 0.);
  assert(third == 4.);

  return 0;
}()};
} // namespace
} // namespace fcarouge::test
