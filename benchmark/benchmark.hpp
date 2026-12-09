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
//!
//! @brief The common operands, verification, and results of the sparse library
//! comparison.

#include <nanobench.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <format>
#include <fstream>
#include <functional>
#include <ios>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace fcarouge::benchmark {
//! @brief Nanoseconds in a second, nanobench measuring elapsed time in seconds.
inline constexpr double nanoseconds_per_second{1e9};

//! @brief Percent in a ratio, nanobench reporting its median absolute
//! percentage error as a ratio.
inline constexpr double percent_per_ratio{100.};

//! @brief The relative tolerance of a verified product element, the libraries
//! summing their terms in different orders.
inline constexpr double tolerance{1e-12};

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

//! @brief The operands of the product of a square tridiagonal matrix and a
//! right-hand side of the same order, of random elements.
//!
//! @details Each library builds its own operands from these elements, stored
//! in column-major order, a structural zero stored as zero, and verifies its
//! product against their product.
struct operands {
  //! @brief The order of the operands.
  std::size_t size{0};

  //! @brief The count of columns of the right-hand side.
  std::size_t columns{0};

  //! @brief The elements of the tridiagonal left-hand side.
  std::vector<double> lhs;

  //! @brief The elements of the right-hand side.
  std::vector<double> rhs;
};

//! @brief The element of the left-hand side at the given position.
inline auto left(const operands &data, std::size_t row, std::size_t column)
    -> double {
  return data.lhs[(column * data.size) + row];
}

//! @brief The element of the right-hand side at the given position.
inline auto right(const operands &data, std::size_t row, std::size_t column)
    -> double {
  return data.rhs[(column * data.size) + row];
}

//! @brief An operand of a product: the left-hand side or the right-hand side.
using side = auto (*)(const operands &, std::size_t, std::size_t) -> double;

//! @brief The operands of a tridiagonal matrix of the given order and a dense
//! right-hand side of the given count of columns.
inline auto dense_operands(std::size_t size, std::size_t columns) -> operands {
  random_element random;
  operands data{.size = size,
                .columns = columns,
                .lhs = std::vector<double>(size * size),
                .rhs = std::vector<double>(size * columns)};
  for (const auto &[column, row] : tridiagonal(size)) {
    data.lhs[(column * size) + row] = random();
  }
  std::ranges::generate(data.rhs, std::ref(random));
  return data;
}

//! @brief The operands of two tridiagonal matrices of the given order.
inline auto tridiagonal_operands(std::size_t size) -> operands {
  random_element random;
  operands data{.size = size,
                .columns = size,
                .lhs = std::vector<double>(size * size),
                .rhs = std::vector<double>(size * size)};
  for (const auto &[column, row] : tridiagonal(size)) {
    data.lhs[(column * size) + row] = random();
    data.rhs[(column * size) + row] = random();
  }
  return data;
}

//! @brief Verifies the given product, in column-major order, against the
//! product of the operands by definition.
inline void verify(const operands &data, const std::vector<double> &product) {
  assert(product.size() == data.size * data.columns);
  for (std::size_t column{0}; column < data.columns; ++column) {
    for (std::size_t row{0}; row < data.size; ++row) {
      double expected{0.};
      for (std::size_t term{row == 0 ? 0 : row - 1};
           term <= row + 1 && term < data.size; ++term) {
        expected += left(data, row, term) * right(data, term, column);
      }
      [[maybe_unused]] const double error{
          std::abs(product[(column * data.size) + row] - expected)};
      assert(error <= tolerance * (1. + std::abs(expected)));
    }
  }
}

//! @brief Appends the measurement of the operands of the given order to the
//! results of the operation, the `<operation>.txt` file.
//!
//! @details The result is a Markdown table row of the library's title, the
//! order, the median elapsed time in nanoseconds, the median absolute
//! percentage error in percent, and the median count of instructions, where
//! the hardware performance counters are available.
inline void record(const ankerl::nanobench::Bench &runner,
                   std::string_view operation, std::size_t size) {
  using measure = ankerl::nanobench::Result::Measure;

  const auto &result{runner.results().front()};
  std::ofstream results{std::format("{}.txt", operation), std::ios::app};
  results << std::format(
      "| {} | {}x{} | {:.2f} | {:.2f} | {} |\n", runner.title(), size, size,
      result.median(measure::elapsed) * nanoseconds_per_second,
      result.medianAbsolutePercentError(measure::elapsed) * percent_per_ratio,
      result.has(measure::instructions)
          ? std::format("{:.0f}", result.median(measure::instructions))
          : std::string{"-"});
}
} // namespace fcarouge::benchmark

#endif // FCAROUGE_BENCHMARK_HPP
