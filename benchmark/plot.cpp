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
//! @brief The plots of the sparse library comparison.

#include "fcarouge/realtime.hpp"

#include <matplot/core/figure_registry.h>
#include <matplot/core/legend.h>
#include <matplot/freestanding/axes_functions.h>
#include <matplot/util/colors.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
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

//! @brief The marker sizes of the library and of the other libraries.
//! @{
constexpr float library_marker{7.F};
constexpr float other_marker{4.F};
//! @}

//! @brief The matrix orders of the axis ticks.
const std::vector<double> ticks{1., 2., 4., 8., 16., 32., 64., 128., 256.};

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

//! @brief The median elapsed times of each library, by matrix order, read from
//! the results of the given operation, in legend order: the library first,
//! then the other libraries in case-insensitive alphabetical order.
auto read(std::string_view name)
    -> std::vector<std::pair<std::string, series>> {
  std::map<std::string, series> libraries;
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
    libraries[fields[0]].emplace_back(order, std::stod(fields[2]));
  }

  std::vector<std::pair<std::string, series>> ordered{std::from_range,
                                                      std::move(libraries)};
  for (auto &[title, points] : ordered) {
    std::ranges::sort(points);
  }
  std::ranges::sort(ordered, [](const auto &lhs, const auto &rhs) -> bool {
    return std::pair{lhs.first != library, lower(lhs.first)} <
           std::pair{rhs.first != library, lower(rhs.first)};
  });
  return ordered;
}

//! @brief Plots the median elapsed time of each library by matrix order of the
//! given operation, into the `<operation>.png` file.
void plot(const operation &measured) {
  const auto figure{matplot::figure(true)};
  figure->size(1200, 800);
  const auto axes{figure->current_axes()};
  axes->hold(true);

  std::size_t pastel{0};
  for (const auto &[title, points] : read(measured.name)) {
    std::vector<double> orders;
    std::vector<double> times;
    for (const auto &[order, time] : points) {
      orders.push_back(order);
      times.push_back(time);
    }
    const auto line{axes->plot(orders, times, "o-")};
    if (title == library) {
      line->display_name(std::format("{{/:Bold {}}}", title));
      line->color(matplot::to_array(green));
      line->line_width(library_width);
      line->marker_size(library_marker);
    } else {
      line->display_name(title);
      line->color(matplot::to_array(pastels.at(pastel++ % pastels.size())));
      line->line_width(other_width);
      line->marker_size(other_marker);
    }
    line->marker_face(true);
  }

  axes->title(std::string{measured.title});
  axes->xlabel("Matrix Order N");
  axes->ylabel("Median Elapsed Time (ns)");
  matplot::legend(axes)->location(matplot::legend::general_alignment::topleft);
  axes->grid(true);
  axes->x_axis().scale(matplot::axis_type::axis_scale::log);
  axes->y_axis().scale(matplot::axis_type::axis_scale::log);
  axes->xlim({ticks.front(), ticks.back()});
  axes->xticks(ticks);
  figure->save(std::format("{}.png", measured.name));
}
} // namespace
} // namespace fcarouge::benchmark

//! @benchmark The plots of the sparse library comparison, from the results of
//! its benchmarks.
auto main() -> int {
  for (const auto &measured : fcarouge::benchmark::operations) {
    fcarouge::benchmark::plot(measured);
  }

  return 0;
}
