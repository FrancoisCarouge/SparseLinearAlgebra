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
//! @brief The standard library implementation of the benchmarks, for the
//! stamp of their plots.

#include <cstdlib>
#include <format>
#include <fstream>
#include <string>
#include <version>

namespace fcarouge::benchmark {
namespace {
//! @brief The name and version of the standard library implementation the
//! program is built with.
auto standard_library() -> std::string {
#if defined(_LIBCPP_VERSION)
  // libc++ encodes its version as the major, minor, and patch versions of
  // two decimal digits each.
  constexpr int major_scale{10'000};
  constexpr int minor_scale{100};

  return std::format("libc++ {}.{}.{}", _LIBCPP_VERSION / major_scale,
                     _LIBCPP_VERSION % major_scale / minor_scale,
                     _LIBCPP_VERSION % minor_scale);
#elif defined(_GLIBCXX_RELEASE)
  return std::format("libstdc++ {} ({})", _GLIBCXX_RELEASE, __GLIBCXX__);
#elif defined(_MSVC_STL_VERSION)
  return std::format("Microsoft STL {} ({})", _MSVC_STL_VERSION,
                     _MSVC_STL_UPDATE);
#else
  return "Unknown standard library";
#endif
}
} // namespace
} // namespace fcarouge::benchmark

//! @benchmark Writes the standard library implementation of the benchmarks,
//! built with their options, into the `standard_library.txt` file.
auto main() -> int {
  std::ofstream file{"standard_library.txt"};
  file << fcarouge::benchmark::standard_library() << '\n';

  return file.good() ? EXIT_SUCCESS : EXIT_FAILURE;
}
