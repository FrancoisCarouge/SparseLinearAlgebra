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

#ifndef FCAROUGE_BENCHMARK_HPP
#define FCAROUGE_BENCHMARK_HPP

//! @file
//! @brief The common operands and results of the sparse library comparison.

#include <nanobench.h>

#include <cstddef>
#include <format>
#include <fstream>
#include <ios>
#include <random>
#include <string_view>
#include <utility>
#include <vector>

namespace fcarouge::benchmark {
//! @brief Nanoseconds in a second, nanobench measuring elapsed time in seconds.
inline constexpr double nanoseconds_per_second{1e9};

//! @brief Percent in a ratio, nanobench reporting its median absolute
//! percentage error as a ratio.
inline constexpr double percent_per_ratio{100.};

//! @brief The stored positions of a square tridiagonal matrix of the given
//! order, sorted by their major index, then their minor index.
//!
//! @details The pattern is symmetric: the positions are the column and row
//! indexes of a compressed sparse column layout, and the row and column indexes
//! of a compressed sparse row layout.
inline auto tridiagonal(std::size_t size)
    -> std::vector<std::pair<std::size_t, std::size_t>> {
  std::vector<std::pair<std::size_t, std::size_t>> positions;
  for (std::size_t major{0}; major < size; ++major) {
    for (std::size_t minor{major == 0 ? 0 : major - 1};
         minor <= major + 1 && minor < size; ++minor) {
      positions.emplace_back(major, minor);
    }
  }
  return positions;
}

//! @brief Uniformly distributed random elements in [0, 1).
class random_element {
public:
  //! @brief The next random element.
  auto operator()() -> double { return distribution(generator); }

private:
  std::mt19937 generator{std::random_device{}()};
  std::uniform_real_distribution<> distribution{0., 1.};
};

//! @brief Appends the measurement of the square operands of the given order to
//! the results of the operation, the `<operation>.txt` file.
//!
//! @details The result is a Markdown table row of the library's title, the
//! order, the median elapsed time in nanoseconds, and the median absolute
//! percentage error in percent.
inline void record(const ankerl::nanobench::Bench &runner,
                   std::string_view operation, std::size_t size) {
  const auto &result{runner.results().front()};
  std::ofstream results{std::format("{}.txt", operation), std::ios::app};
  results << std::format(
      "| {} | {}x{} | {:.2f} | {:.2f} |\n", runner.title(), size, size,
      result.median(ankerl::nanobench::Result::Measure::elapsed) *
          nanoseconds_per_second,
      result.medianAbsolutePercentError(
          ankerl::nanobench::Result::Measure::elapsed) *
          percent_per_ratio);
}
} // namespace fcarouge::benchmark

#endif // FCAROUGE_BENCHMARK_HPP
