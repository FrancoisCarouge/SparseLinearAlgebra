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

#include <cstddef>
#include <cstdlib>
#include <format>
#include <fstream>
#include <ios>
#include <random>
#include <string>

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

//! @brief The median elapsed time in nanoseconds of an operation updating its
//! left operand, and its median absolute percentage error in percent, as two
//! Markdown table cells.
//!
//! @details Both operands escape before the operation and the updated one
//! after it, the memory clobbered: the compiler can neither assume their values
//! nor drop a write.
auto measure(const char *title, auto lhs, const auto &rhs,
             const auto &operation) -> std::string {
  ankerl::nanobench::Bench runner;

  runner.output(nullptr).title(title).run([&lhs, &rhs, &operation]() -> void {
    ankerl::nanobench::doNotOptimizeAway(&rhs);
    ankerl::nanobench::doNotOptimizeAway(lhs.data().data());
    operation(lhs, rhs);
    ankerl::nanobench::doNotOptimizeAway(lhs.data().data());
  });

  const auto &result{runner.results().front()};

  return std::format(
      "{:.2f} | {:.2f}",
      result.median(ankerl::nanobench::Result::Measure::elapsed) *
          nanoseconds_per_second,
      result.medianAbsolutePercentError(
          ankerl::nanobench::Result::Measure::elapsed) *
          percent_per_ratio);
}

//! @brief An operation and its assignment, then its compound assignment, from
//! the same operands, appended as a Markdown table row.
void bench(const char *title, std::size_t size, const auto &lhs,
           const auto &rhs, const auto &binary, const auto &compound) {
  const std::string assigned{measure(title, lhs, rhs, binary)};
  const std::string in_place{measure(title, lhs, rhs, compound)};
  std::ofstream results{"compound_assignment.txt", std::ios::app};

  results << std::format("| {} | {}x{} | {} | {} |\n", title, size, size,
                         assigned, in_place);
}

//! @brief A matrix of random stored elements.
template <auto Pattern>
[[nodiscard]] auto random() -> sparse_matrix<double, Pattern> {
  sparse_matrix<double, Pattern> result;
  std::random_device device;
  std::mt19937 generator{device()};
  std::uniform_real_distribution<> distribution{1., 2.};

  for (double &element : result.data()) {
    element = distribution(generator);
  }

  return result;
}

//! @brief A matrix of the values of the identity.
template <auto Pattern>
[[nodiscard]] auto identity() -> sparse_matrix<double, Pattern> {
  sparse_matrix<double, Pattern> result;

  for (std::size_t i{0}; i < Pattern.stored; ++i) {
    result.data()[i] =
        Pattern.positions[i].row == Pattern.positions[i].column ? 1. : 0.;
  }

  return result;
}

constexpr auto add{[](auto &lhs, const auto &rhs) -> void { lhs = lhs + rhs; }};
constexpr auto add_assign{
    [](auto &lhs, const auto &rhs) -> void { lhs += rhs; }};
constexpr auto subtract{
    [](auto &lhs, const auto &rhs) -> void { lhs = lhs - rhs; }};
constexpr auto subtract_assign{
    [](auto &lhs, const auto &rhs) -> void { lhs -= rhs; }};
constexpr auto multiply{
    [](auto &lhs, const auto &rhs) -> void { lhs = lhs * rhs; }};
constexpr auto multiply_assign{
    [](auto &lhs, const auto &rhs) -> void { lhs *= rhs; }};
} // namespace
} // namespace fcarouge::benchmark

//! @benchmark Each compound assignment against the assignment of its operation,
//! of one size.
//!
//! @details The right operands are neutral, of zeros, of the identity, or a one
//! the compiler cannot assume: the updated operand neither diverges nor decays
//! into subnormal numbers, however many iterations.
auto main() -> int {
  namespace benchmark = fcarouge::benchmark;
  namespace sparse = fcarouge::sparse;
  using fcarouge::sparse_matrix;

  constexpr std::size_t size{${SIZE}};
  constexpr auto dense{sparse::dense<size, size>};
  constexpr auto diagonal{sparse::diagonal<size>};
  constexpr auto upper{sparse::upper_triangular<size>};

  const auto matrix{benchmark::random<dense>()};
  const sparse_matrix<double, dense> dense_zeros;
  const sparse_matrix<double, diagonal> diagonal_zeros;
  const auto dense_identity{benchmark::identity<dense>()};
  const auto diagonal_identity{benchmark::identity<diagonal>()};
  const auto upper_identity{benchmark::identity<upper>()};
  const double one{1.};

  benchmark::bench("dense += dense", size, matrix, dense_zeros, benchmark::add,
                   benchmark::add_assign);
  benchmark::bench("dense += diagonal", size, matrix, diagonal_zeros,
                   benchmark::add, benchmark::add_assign);
  benchmark::bench("dense -= dense", size, matrix, dense_zeros,
                   benchmark::subtract, benchmark::subtract_assign);
  benchmark::bench("dense -= diagonal", size, matrix, diagonal_zeros,
                   benchmark::subtract, benchmark::subtract_assign);
  benchmark::bench("dense *= scalar", size, matrix, one, benchmark::multiply,
                   benchmark::multiply_assign);
  benchmark::bench("dense *= diagonal", size, matrix, diagonal_identity,
                   benchmark::multiply, benchmark::multiply_assign);
  benchmark::bench("dense *= dense", size, matrix, dense_identity,
                   benchmark::multiply, benchmark::multiply_assign);
  benchmark::bench("upper *= upper", size, benchmark::random<upper>(),
                   upper_identity, benchmark::multiply,
                   benchmark::multiply_assign);

  return EXIT_SUCCESS;
}
