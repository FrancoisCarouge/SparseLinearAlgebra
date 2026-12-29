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

//! @file
//!
//! @brief The plots of the sparse library comparison.

#include "fcarouge/realtime.hpp"

#include <matplot/core/figure_registry.h>
#include <matplot/core/legend.h>
#include <matplot/freestanding/axes_functions.h>
#include <matplot/util/colors.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <format>
#include <fstream>
#include <iterator>
#include <map>
#include <ranges>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace fcarouge::benchmark {
namespace {
//! @brief The plot reads files and drives gnuplot: it opts out of the real-time
//! verification for its lifetime.
const not_realtime opt_out;

//! @brief A measured operation: its results file and its plot are named after
//! it.
struct operation {
  std::string_view name;
  std::string_view title;
};

//! @brief The measured operations.
constexpr std::array operations{
    operation{.name = "spmv", .title = "Sparse Matrix-Vector Product (SpMV)"},
    operation{.name = "spmm",
              .title = "Sparse Matrix-Dense Matrix Product (SpMM)"},
    operation{.name = "spgemm",
              .title = "Sparse Matrix-Sparse Matrix Product (SpGEMM)"}};

//! @brief The title of the library's results.
constexpr std::string_view library{"SparseLinearAlgebra"};

//! @brief The green of the library's diagrams.
constexpr std::string_view green{"#1a7f37"};

//! @brief The pastel tones of the other libraries, in their legend order.
constexpr std::array pastels{"#9ecae1", "#fdae6b", "#bcbddc", "#fa9fb5"};

//! @brief The line widths of the library and of the other libraries.
//! @{
constexpr float library_width{4.F};
constexpr float other_width{1.5F};
//! @}

//! @brief The matrix orders of the axis ticks.
const std::vector<double> ticks{1., 50., 100., 150., 200., 250., 300.};

//! @brief The fixed range of the elapsed time axis of every plot, in
//! nanoseconds, so that the plots of different platforms compare side by side.
constexpr std::array<double, 2> time_range{0.1, 1'000'000.};

//! @brief The position of the axes in the figure, left, bottom, width, and
//! height, lowered from Matplot++'s default for the three lines of the title
//! and its stamp.
constexpr std::array<float, 4> position{.13F, .11F, .775F, .78F};

//! @brief The stamp of the plots: their generation time, the commit of the
//! code configured, the compiler and its version, configured by CMake, the
//! standard library implementation, read from the `standard_library.txt` file,
//! and the system of the benchmarks, configured by CMake.
auto stamp() -> std::string {
  std::ifstream file{"standard_library.txt"};
  std::string standard_library{"Unknown standard library"};
  std::getline(file, standard_library);

  const auto text{std::format(
      "Generated {:%Y-%m-%d %H:%M:%S} UTC, commit {}\n{} {}, {}, {} {} {}",
      std::chrono::floor<std::chrono::seconds>(
          std::chrono::system_clock::now()),
      "${COMMIT}", "${CMAKE_CXX_COMPILER_ID}", "${CMAKE_CXX_COMPILER_VERSION}",
      standard_library, "${CMAKE_SYSTEM_NAME}", "${CMAKE_SYSTEM_VERSION}",
      "${CMAKE_SYSTEM_PROCESSOR}")};

  // Matplot++ quotes the title for gnuplot, whose enhanced text mode reads
  // `_`, `^`, `@`, `&`, `~`, `{`, and `}` as markup, such as the subscript of
  // the `x86_64` processor: each one is escaped, and a new line is a gnuplot
  // escape sequence.
  std::string escaped;
  for (const char character : text) {
    if (character == '\n') {
      escaped += "\\n";
    } else {
      if (std::string_view{"_^@&~{}"}.contains(character)) {
        escaped += "\\\\";
      }
      escaped += character;
    }
  }

  return escaped;
}

//! @brief A library's median elapsed times, by matrix order.
using series = std::vector<std::pair<double, double>>;

//! @brief The given text without its leading and trailing spaces.
auto trim(std::string_view text) -> std::string_view {
  const auto first{text.find_first_not_of(' ')};
  if (first == std::string_view::npos) {
    return {};
  }
  return text.substr(first, text.find_last_not_of(' ') - first + 1);
}

//! @brief The given text in lower case.
auto lower(std::string_view text) -> std::string {
  std::string lowered;
  std::ranges::transform(
      text, std::back_inserter(lowered), [](char character) -> char {
        return static_cast<char>(
            std::tolower(static_cast<unsigned char>(character)));
      });
  return lowered;
}

//! @brief The fastest median elapsed time of each library, by matrix order,
//! read from the results of the given operation, of every run, in legend order:
//! the library first, then the other libraries in case-insensitive alphabetical
//! order.
auto read(std::string_view name)
    -> std::vector<std::pair<std::string, series>> {
  std::map<std::string, std::map<double, double>> libraries;
  std::ifstream results{std::format("{}.txt", name)};
  std::string line;
  while (std::getline(results, line)) {
    std::vector<std::string> fields;
    for (const auto field : line | std::views::split('|')) {
      const auto text{trim(std::string_view{field.begin(), field.end()})};
      if (!text.empty()) {
        fields.emplace_back(text);
      }
    }
    if (fields.size() < 3) {
      continue;
    }
    const auto order{std::stod(fields[1].substr(0, fields[1].find('x')))};
    const auto time{std::stod(fields[2])};
    auto &fastest{libraries[fields[0]].try_emplace(order, time).first->second};
    fastest = std::min(fastest, time);
  }

  std::vector<std::pair<std::string, series>> ordered;
  ordered.reserve(libraries.size());
  for (const auto &[title, times] : libraries) {
    ordered.emplace_back(title, series{std::from_range, times});
  }
  std::ranges::sort(ordered, [](const auto &lhs, const auto &rhs) -> bool {
    return std::pair{lhs.first != library, lower(lhs.first)} <
           std::pair{rhs.first != library, lower(rhs.first)};
  });
  return ordered;
}

//! @brief Plots the median elapsed time of each library by matrix order of the
//! given operation, into the `<operation>.png` file, under its generation
//! stamp.
void plot(const operation &measured, std::string_view generation) {
  const auto figure{matplot::figure(true)};
  figure->size(1200, 800);
  const auto axes{figure->current_axes()};
  axes->position(position);
  axes->hold(true);

  std::size_t pastel{0};
  for (const auto &[title, points] : read(measured.name)) {
    std::vector<double> orders;
    std::vector<double> times;
    for (const auto &[order, time] : points) {
      orders.push_back(order);
      times.push_back(time);
    }
    const auto line{axes->plot(orders, times, "-")};
    if (title == library) {
      line->display_name(std::format("{{/:Bold {}}}", title));
      line->color(matplot::to_array(green));
      line->line_width(library_width);
    } else {
      line->display_name(title);
      line->color(matplot::to_array(pastels.at(pastel++ % pastels.size())));
      line->line_width(other_width);
    }
  }

  // A gnuplot escape sequence, as Matplot++ quotes the title for gnuplot.
  axes->title(std::format("{}\\n{}", measured.title, generation));
  axes->xlabel("Matrix Order N");
  axes->ylabel("Median Elapsed Time (ns)");
  matplot::legend(axes)->location(matplot::legend::general_alignment::topleft);
  axes->grid(true);
  axes->y_axis().scale(matplot::axis_type::axis_scale::log);
  axes->ylim(time_range);
  axes->xlim({ticks.front(), ticks.back()});
  axes->xticks(ticks);
  figure->save(std::format("{}.png", measured.name));
}
} // namespace
} // namespace fcarouge::benchmark

//! @benchmark The plots of the sparse library comparison, from the results of
//! its benchmarks.
auto main() -> int {
  const auto generation{fcarouge::benchmark::stamp()};

  for (const auto &measured : fcarouge::benchmark::operations) {
    fcarouge::benchmark::plot(measured, generation);
  }

  return EXIT_SUCCESS;
}
