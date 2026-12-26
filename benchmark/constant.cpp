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

#include "fcarouge/realtime.hpp"
#include "fcarouge/sparse_linear_algebra.hpp"

#include <nanobench.h>

#include <array>
#include <cstddef>
#include <format>
#include <fstream>
#include <ios>

namespace fcarouge::benchmark {
namespace {
//! @brief The benchmark measures, prints, and tears down its counters past its
//! entry point: it opts out of the real-time verification for its lifetime.
const not_realtime opt_out;

//! @brief Nanoseconds in a second, nanobench measuring elapsed time in seconds.
constexpr double nanoseconds_per_second{1e9};

//! @brief Percent in a ratio, nanobench reporting its median absolute
//! percentage error as a ratio.
constexpr double percent_per_ratio{100.};

//! @brief The positions of the transition of a constant velocity motion, of as
//! many positions as velocities: the diagonal, and a time step from each
//! velocity to its position.
template <std::size_t Size>
constexpr auto is_transition{[](std::size_t row, std::size_t column) -> bool {
  return row == column || row + (Size / 2) == column;
}};

//! @brief The transition, its ones stored.
template <std::size_t Size>
constexpr auto stored_transition{
    sparse::pattern{sparse::shape<Size, Size>, is_transition<Size>}};

//! @brief The ones of the diagonal of the transition, as constants.
template <std::size_t Size>
[[nodiscard]] consteval auto make_transition_values() {
  std::array<sla::listed_constant, stored_transition<Size>.positions.size()>
      values{};
  std::size_t index{0};

  for (const auto &[row, column] : stored_transition<Size>.positions) {
    if (row == column) {
      values.at(index) = {.known = true, .value = 1.};
    }

    ++index;
  }

  return values;
}

template <std::size_t Size>
constexpr auto transition_values{make_transition_values<Size>()};

//! @brief The transition, its ones constants.
template <std::size_t Size>
constexpr sparse::pattern<Size, Size, Size + (Size / 2), true>
    constant_transition{sparse::shape<Size, Size>, sla::sorted_positions,
                        stored_transition<Size>.positions,
                        transition_values<Size>};

//! @brief Fill the stored elements of a matrix with distinct values.
void fill(auto &value) {
  double element{1.25};

  for (double &stored : value.data()) {
    stored = element;
    element += 0.375;
  }
}

//! @brief Measure an operation, appended as a Markdown table row of its median
//! elapsed time in nanoseconds and its median absolute percentage error in
//! percent.
void bench(const char *title, std::size_t size, const auto &operation) {
  ankerl::nanobench::Bench runner;
  runner.output(nullptr).title(title).run(operation);

  const auto &result{runner.results().front()};
  std::ofstream results{"results.txt", std::ios::app};
  results << std::format(
      "| {} | {}x{} | {:.2f} | {:.2f} |\n", title, size, size,
      result.median(ankerl::nanobench::Result::Measure::elapsed) *
          nanoseconds_per_second,
      result.medianAbsolutePercentError(
          ankerl::nanobench::Result::Measure::elapsed) *
          percent_per_ratio);
}

//! @brief The predictions of a state `F x` and of a covariance `F P Fᵀ`, the
//! operands read again at every iteration.
template <std::size_t Size, auto Transition>
void predict(const char *state_title, const char *covariance_title) {
  sparse_matrix<double, Transition> motion;
  sparse_matrix<double, sparse::dense<Size, 1>> state;
  sparse_matrix<double, sparse::dense<Size, Size>> covariance;

  fill(motion);
  fill(state);
  fill(covariance);

  bench(state_title, Size, [&motion, &state]() -> void {
    ankerl::nanobench::doNotOptimizeAway(motion);
    ankerl::nanobench::doNotOptimizeAway(state);
    const auto result{motion * state};
    ankerl::nanobench::doNotOptimizeAway(result);
  });
  bench(covariance_title, Size, [&motion, &covariance]() -> void {
    ankerl::nanobench::doNotOptimizeAway(motion);
    ankerl::nanobench::doNotOptimizeAway(covariance);
    const auto result{motion * covariance * transposed(motion)};
    ankerl::nanobench::doNotOptimizeAway(result);
  });
}
} // namespace
} // namespace fcarouge::benchmark

//! @benchmark The prediction of a state and of its covariance, by a transition
//! whose ones are stored, and by the same transition whose ones are constants.
auto main() -> int {
  constexpr std::size_t size{${SIZE}};

  fcarouge::benchmark::predict<size,
                               fcarouge::benchmark::stored_transition<size>>(
      "state, stored ones", "covariance, stored ones");
  fcarouge::benchmark::predict<size,
                               fcarouge::benchmark::constant_transition<size>>(
      "state, constant ones", "covariance, constant ones");

  return 0;
}
