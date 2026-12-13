## François Carouge / Sparse Linear Algebra

Most matrices of estimation, control, and simulation problems are mostly zeros, and their structure is known before the program runs: a diagonal noise, a triangular transition, a banded stencil. Ordinary dense linear algebra stores and multiplies those zeros anyway, and ordinary sparse linear algebra discovers them at run time, with memory allocations and indirections. This library is a C++ compile-time sparsity pattern linear algebra: the positions of the stored elements are part of the matrix type. Every other element is a structural zero, occupying no memory and costing no operation. Each operation computes the pattern of its result, and the exact arithmetic terms it needs, at compile time. There is no memory allocation, no exception, no input-output, and every operation is `constexpr`, freestanding, and real-time.

```cpp
using band = sparse_matrix<double, tridiagonal<3>>;

// Stores 7 of the 9 elements.
band value{{1.0, 2.0, 0_o},  //
           {3.0, 4.0, 5.0},  //
           {0_o, 6.0, 7.0}}; //

value.at<1, 2>() = 8.;     // Writes a stored element.
// value.at<0, 2>() = 8.;  // Does not compile: a structural zero.

std::println("{}", value * value); // Computes 17 of the 27 products.

// [[ 7, 10, 16],
//  [15, 70, 88],
//  [18, 66, 97]]
```

[![Pipeline](https://github.com/FrancoisCarouge/SparseLinearAlgebra/actions/workflows/pipeline.yml/badge.svg)](https://github.com/FrancoisCarouge/SparseLinearAlgebra/actions/workflows/pipeline.yml)
[![Freestanding](https://github.com/FrancoisCarouge/SparseLinearAlgebra/actions/workflows/freestanding.yml/badge.svg)](https://github.com/FrancoisCarouge/SparseLinearAlgebra/actions/workflows/freestanding.yml)
[![Sanitizer](https://github.com/FrancoisCarouge/SparseLinearAlgebra/actions/workflows/sanitizer.yml/badge.svg)](https://github.com/FrancoisCarouge/SparseLinearAlgebra/actions/workflows/sanitizer.yml)
[![Format](https://github.com/FrancoisCarouge/SparseLinearAlgebra/actions/workflows/format.yml/badge.svg)](https://github.com/FrancoisCarouge/SparseLinearAlgebra/actions/workflows/format.yml)
[![ClangTidy](https://github.com/FrancoisCarouge/SparseLinearAlgebra/actions/workflows/clang_tidy.yml/badge.svg)](https://github.com/FrancoisCarouge/SparseLinearAlgebra/actions/workflows/clang_tidy.yml)
[![CppCheck](https://github.com/FrancoisCarouge/SparseLinearAlgebra/actions/workflows/cppcheck.yml/badge.svg)](https://github.com/FrancoisCarouge/SparseLinearAlgebra/actions/workflows/cppcheck.yml)
[![Coverity Scan](https://github.com/FrancoisCarouge/SparseLinearAlgebra/actions/workflows/coverity.yml/badge.svg)](https://scan.coverity.com/projects/francoiscarouge-sparselinearalgebra)
[![Doxygen](https://github.com/FrancoisCarouge/SparseLinearAlgebra/actions/workflows/doxygen.yml/badge.svg)](https://github.com/FrancoisCarouge/SparseLinearAlgebra/actions/workflows/doxygen.yml)
[![Valgrind](https://github.com/FrancoisCarouge/SparseLinearAlgebra/actions/workflows/valgrind_memory.yml/badge.svg)](https://github.com/FrancoisCarouge/SparseLinearAlgebra/actions/workflows/valgrind_memory.yml)
[![Public Domain](https://img.shields.io/badge/License-Public%20Domain%20%F0%9F%94%97-brightgreen)](https://raw.githubusercontent.com/francoiscarouge/SparseLinearAlgebra/master/LICENSE.txt)
[![License Scan](https://app.fossa.com/api/projects/git%2Bgithub.com%2FFrancoisCarouge%2FSparseLinearAlgebra.svg?type=shield)](https://app.fossa.com/projects/git%2Bgithub.com%2FFrancoisCarouge%2FSparseLinearAlgebra?ref=badge_shield)
[![OpenSSF Baseline](https://www.bestpractices.dev/projects/17275/baseline)](https://www.bestpractices.dev/projects/17275)
[![Deploy Unit Test Code Coverage](https://github.com/FrancoisCarouge/SparseLinearAlgebra/actions/workflows/deploy_coverage.yml/badge.svg)](https://francoiscarouge.github.io/SparseLinearAlgebra/unit_test_coverage.xhtml)
[![Deploy Doxygen](https://github.com/FrancoisCarouge/SparseLinearAlgebra/actions/workflows/deploy_doxygen.yml/badge.svg)](https://francoiscarouge.github.io/SparseLinearAlgebra/index.xhtml)
[![Sponsor](https://img.shields.io/badge/Support-Sponsor%20%F0%9F%94%97-brightgreen)](http://paypal.me/francoiscarouge)
[![Discussions](https://img.shields.io/github/discussions/FrancoisCarouge/SparseLinearAlgebra)](https://github.com/FrancoisCarouge/SparseLinearAlgebra/discussions)

## Installation & Usage

See [INSTALL.md](https://github.com/FrancoisCarouge/SparseLinearAlgebra/blob/master/INSTALL.md) for installation instructions. Only the `include/` folder is the library: `cmake --install` and the release packages deliver it, with its CMake package configuration, and nothing else. The `support/`, `sample/`, `test/`, and `benchmark/` folders are development examples and tooling, not part of the delivered library.

## Samples

| Use Case | Sample |
| --- | --- |
| Constant velocity prediction | [Usage example: `sample/constant_velocity.cpp`](https://github.com/FrancoisCarouge/SparseLinearAlgebra/blob/master/sample/constant_velocity.cpp). |
| Heat diffusion stencil | [Usage example: `sample/heat_diffusion.cpp`](https://github.com/FrancoisCarouge/SparseLinearAlgebra/blob/master/sample/heat_diffusion.cpp). |

## Reference

### Layers

![Where Sparse Linear Algebra sits in the technical stack: below the application and its optional typed or estimation libraries, building on the C++ language alone and storing arithmetic element types.](https://francoiscarouge.github.io/SparseLinearAlgebra/sparse_linear_algebra/layers.svg)

The library is the compile-time sparsity layer between the application and the C++ language, without dependency.

### CMake

Link against the CMake target `fcarouge-sparse-linear-algebra::slinalg`.

### Include

Include the library header in your sources:

```cpp
#include "fcarouge/sparse_linear_algebra.hpp"
```

For forward declarations only, include instead:

```cpp
#include "fcarouge/sparse_linear_algebra_forward.hpp"
```

The library is header-only and has no dependency. A single-header amalgamation, `sparse_linear_algebra.h`, is also [published](https://francoiscarouge.github.io/SparseLinearAlgebra/amalgamate/fcarouge/sparse_linear_algebra.h).

### Public API

![The public API of Sparse Linear Algebra: the sparse_matrix class template, its member variables, construction, and element access, the sparse::pattern it is built on with its vocabulary and predefined patterns, the concept, the operations and the pattern algebra computing their result patterns, the structural zero literal, and the adapters to the standard library: the formatter, the common type, and the tuple protocol.](https://francoiscarouge.github.io/SparseLinearAlgebra/sparse_linear_algebra/api.svg)

Every public class, function, type, and constant of the library at a glance, detailed in the reference below.

### Namespace

The `sparse_matrix` class, its operations, and the `sparsity_pattern` concept live in the `fcarouge` namespace, and the `0_o` structural zero and `1_c` constant literals in the `fcarouge::literals` namespace. The patterns and their algebra live in the `fcarouge::sparse` namespace. Import them with a using-declaration or namespace alias as your project's style prefers.

### Class Sparse Matrix

Compile-time sparsity pattern matrix. Stores the elements of the pattern in place, in row-major order. Every other element is a structural zero, which reads as a zero, or a [constant](#constant-literal), which reads as its value: a write to either does not compile.

Also documented in the [fcarouge/sparse_linear_algebra.hpp](https://github.com/FrancoisCarouge/SparseLinearAlgebra/blob/master/include/fcarouge/sparse_linear_algebra.hpp) header.

#### Declaration

```cpp
namespace fcarouge {
template <typename Type, auto Pattern>
  requires sparsity_pattern<decltype(Pattern)>
class sparse_matrix;
}
```

#### Template Parameters

| Template Parameter | Definition |
| --- | --- |
| `Type` | The type of the stored elements. |
| `Pattern` | The sparsity pattern of the matrix. |

#### Vector Types

| Alias | Definition |
| --- | --- |
| `sparse_row_vector<Type, Size, Indexes...>` | The matrix of one row storing the given indexes, in any order. Without an index, the zero vector. An index out of range or given twice does not compile. |
| `sparse_column_vector<Type, Size, Indexes...>` | The matrix of one column storing the given indexes, in any order. Without an index, the zero vector. An index out of range or given twice does not compile. |

#### Member Variables

| Member Variable | Definition |
| --- | --- |
| `structure` | Static. The sparsity pattern of the matrix. |
| `rows` | Static. The `std::size_t` count of rows. |
| `columns` | Static. The `std::size_t` count of columns. |
| `rank` | Static. The `std::size_t` number of dimensions: `0` for a singleton, `1` for a row or column vector, `2` otherwise. A property of the shape, not the linear algebra rank of the matrix. |

#### Member Functions

| Member Function | Definition |
| --- | --- |
| `(default constructor)` | Construct a zero matrix. |
| `(explicit constructor)` | Construct from every stored element, in row-major order. `Type` holds each one exactly, and there is at least one. |
| `(explicit constructor)` | Construct from every row, each a braced list of every column: each stored element a value `Type` holds exactly, each structural zero the [`0_o` literal](#structural-zero-literal). |
| `(conversion constructor)` | Implicitly convert from a matrix of the same shape, whose stored positions this pattern all stores, and whose element type `Type` holds every value of exactly. |
| `(explicit constructor)` | Construct a row or column vector with a structural zero from every element, in order: each stored element a value `Type` holds exactly, each structural zero `0_o`. |
| `operator=(value)` | Assign the element of a stored singleton, a value `Type` holds exactly. |
| `explicit operator Type() const` | Read the element of a singleton. A structural zero reads as `Type{}`. |
| `at<Row, Column>()` | Access the stored element at the compile-time position, by reference. Only for a stored element. |
| `at<Row, Column>() const` | Read the element at the compile-time position, by constant value. A structural zero reads as `Type{}`. |
| `operator[row, column] const` | Read the element at the run-time position, by constant value. A structural zero reads as `Type{}`. |
| `operator[row, column]` | Access the element at the run-time position, by reference. Only without a structural zero. |
| `operator[std::integral_constant<std::size_t, Row>, std::integral_constant<std::size_t, Column>]` | Access the stored element at the compile-time position, by reference. Only for a stored element. The generic access of a linear algebra library by compile-time position. |
| `operator[std::integral_constant<std::size_t, Row>, std::integral_constant<std::size_t, Column>] const` | Read the element at the compile-time position, by constant value. A structural zero reads as `Type{}`. The generic read of a linear algebra library by compile-time position. |
| `at<Index>()`, `operator[index]`, `operator[std::integral_constant<std::size_t, Index>]`, and their `const` | The accesses of a row or column vector by a single index, as those by a row and a column. |
| `at<>()`, `operator[]`, and their `const` | The accesses of a singleton without an index, as those by a row and a column. |
| `data()` and its `const` | Access the stored elements, in row-major order, as a `std::span` of the count of stored elements, of constant elements for a constant matrix. A structural zero has no element in it. |

### Class Pattern

The positions of the stored elements of a matrix. A structural type, usable as a template argument, of strictly ascending row-major positions: two equal patterns are one and the same type of matrix. Its [constructors](#patterns) establish that order, and its class template arguments are deduced from them.

#### Declaration

```cpp
namespace fcarouge::sparse {
struct position;

inline constexpr std::size_t absent;

template <std::size_t Rows, std::size_t Columns, std::size_t Count,
          bool Constants = false>
struct pattern;

template <std::size_t Rows, std::size_t Columns>
struct shape_tag;

template <std::size_t Rows, std::size_t Columns>
inline constexpr shape_tag<Rows, Columns> shape;
}
```

#### Template Parameters

| Template Parameter | Definition |
| --- | --- |
| `Rows` | The count of rows of the matrix. |
| `Columns` | The count of columns of the matrix. |
| `Count` | The count of listed positions of the matrix: its stored elements and its constants. |
| `Constants` | Whether a listed position is a constant. |

#### Member Variables

| Member Variable | Definition |
| --- | --- |
| `rows` | The count of rows. |
| `columns` | The count of columns. |
| `stored` | The count of stored elements: the values in memory. |
| `constants` | The count of constants: listed positions without memory, whose values are known at compile time, a constant zero `0_c` included. |
| `zeros` | The count of structural zeros: the positions not listed, `0_o`. `stored + constants + zeros` is `rows * columns`. |
| `positions` | The `std::array` of the listed positions, in row-major order: the stored elements and the constants, not the structural zeros. A `position` has a `row` and a `column`. |
| `constant_values` | In a pattern with constants, the `std::array` of the same size and order as `positions`. Each element tells whether the position is a constant, `known`, and its `value`, zero for a stored element. These are not the values of the stored elements, which only the matrix has: see `data()`. |

For example, the pattern `{shape<2, 2>, {{0, 0, 1_c}, {0, 1}, {1, 1, 1_c}}}` has one stored element, two constants, and one structural zero:

| Position | Kind | In `positions` and `constant_values` | Counted in |
| --- | --- | --- | --- |
| `0, 0` | Constant one | `positions[0]`, `constant_values[0]` is `{true, 1.}` | `constants` |
| `0, 1` | Stored element | `positions[1]`, `constant_values[1]` is `{false, 0.}` | `stored` |
| `1, 0` | Structural zero | Not listed | `zeros` |
| `1, 1` | Constant one | `positions[2]`, `constant_values[2]` is `{true, 1.}` | `constants` |

Here `stored` is 1, `constants` is 2, and `zeros` is 1.

An empty pattern has one unused element in `positions`, and a pattern without constants one unused element in `constant_values`.

#### Member Functions

| Member Function | Definition |
| --- | --- |
| `(constructor)` | Construct from the shape of the matrix, `shape<R, C>`, and the stored positions or a predicate: see [Patterns](#patterns). Not default-constructible, and not an aggregate. |
| `lower_bound(position)` | The index of the first listed position not before the given one. |
| `index_of(row, column)` | The index of the stored element at the given position, or `absent` for a structural zero or a constant. |
| `stores(row, column)` | Whether the given position is a stored element. |
| `operator==` | Whether two patterns, of any sizes, list the same positions of the same shape, as stored elements or as the same constants. |

### Patterns

A pattern is constructed at compile time from the shape of its matrix, `shape<R, C>`, and its stored positions, or a predicate selecting them. A row or column vector also takes its stored indexes, each a position of a single index: `pattern{shape<1, 4>, {{0}, {2}}}` is `pattern{shape<1, 4>, {{0, 0}, {0, 2}}}`. The count of stored elements is deduced, as are the counts of rows and columns: `pattern{shape<2, 3>, {{0, 2}, {1, 0}}}` is a `pattern<2, 3, 2>`. A pattern with a constant has a fourth argument, `true`: `pattern{shape<2, 3>, {{0, 2, 1_c}, {1, 0}}}` is a `pattern<2, 3, 2, true>`.

| Pattern | Example | Definition |
| --- | --- | --- |
| `pattern{shape<R, C>}` | ![A 4 by 6 pattern without position.](https://francoiscarouge.github.io/SparseLinearAlgebra/sparse_linear_algebra/pattern/make_pattern_empty.svg) | No position. |
| `pattern{shape<R, C>, {{i, j}, ...}}` | ![A 4 by 6 pattern of five listed positions.](https://francoiscarouge.github.io/SparseLinearAlgebra/sparse_linear_algebra/pattern/make_pattern_listed.svg) | The listed positions, in any order. A duplicate or out-of-range position does not compile. |
| `pattern{shape<R, C>, {{i, j, 1_c}, ...}}` | `{{0, 0, 1_c}, {0, 1}, {1, 1, 1_c}}`: two constants, and a stored element. | The listed positions, each a stored element or a constant of the [`_c` literal](#constant-literal). |
| `pattern{shape<R, C>, predicate}` | ![A 4 by 6 pattern of the positions whose row and column sum to a multiple of three.](https://francoiscarouge.github.io/SparseLinearAlgebra/sparse_linear_algebra/pattern/generate.svg) | The positions satisfying a stateless predicate of a row and a column. |
| `pattern{shape<1, C>, {{j}, ...}}`, `pattern{shape<R, 1>, {{i}, ...}}` | ![A row vector pattern of size 6 of the listed indexes 0, 3, and 5.](https://francoiscarouge.github.io/SparseLinearAlgebra/sparse_linear_algebra/pattern/make_pattern_indexed.svg) | The listed indexes of a row or column vector, in any order. A duplicate or out-of-range index does not compile, nor does an index of a matrix that is not a vector. |
| `dense<R, C>` | ![A dense 4 by 6 pattern: every position.](https://francoiscarouge.github.io/SparseLinearAlgebra/sparse_linear_algebra/pattern/dense.svg) | Every position: a matrix without structural zeros. |
| `zero<R, C>` | ![A zero 4 by 6 pattern: no position.](https://francoiscarouge.github.io/SparseLinearAlgebra/sparse_linear_algebra/pattern/zero.svg) | No position: the zero matrix. |
| `banded<R, C, L, U>` | ![A 6 by 6 banded pattern of one sub-diagonal and two super-diagonals.](https://francoiscarouge.github.io/SparseLinearAlgebra/sparse_linear_algebra/pattern/banded.svg) | The `L` sub-diagonals, the main diagonal, and the `U` super-diagonals. |
| `diagonal<N>` | ![A 6 by 6 diagonal pattern.](https://francoiscarouge.github.io/SparseLinearAlgebra/sparse_linear_algebra/pattern/diagonal.svg) | The main diagonal of a square matrix. |
| `identity<N>` | `{{0, 0, 1_c}, {1, 1, 1_c}}`: `identity<2>`. | The constant one on the main diagonal of a square matrix, without any stored element. |
| `tridiagonal<N>` | ![A 6 by 6 tridiagonal pattern.](https://francoiscarouge.github.io/SparseLinearAlgebra/sparse_linear_algebra/pattern/tridiagonal.svg) | The three central diagonals of a square matrix. |
| `lower_triangular<N>` | ![A 6 by 6 lower triangular pattern.](https://francoiscarouge.github.io/SparseLinearAlgebra/sparse_linear_algebra/pattern/lower_triangular.svg) | The main diagonal and below of a square matrix. |
| `upper_triangular<N>` | ![A 6 by 6 upper triangular pattern.](https://francoiscarouge.github.io/SparseLinearAlgebra/sparse_linear_algebra/pattern/upper_triangular.svg) | The main diagonal and above of a square matrix. |

The examples draw the stored positions filled and the structural zeros empty: the listed positions `{{0, 1}, {1, 4}, {2, 0}, {2, 3}, {3, 5}}`, the predicate `(i + j) % 3 == 0`, the indexes `{{0}, {3}, {5}}`, and the band `banded<6, 6, 1, 2>`.

### Pattern Algebra

The operations use these compile-time computations to find which positions of their result are stored. Each is a variable template of the `fcarouge::sparse` namespace, which you can also use directly, for example in a `static_assert`.

| Variable | Example | Definition |
| --- | --- | --- |
| `pattern_union<Lhs, Rhs>` | ![The union of a first row and a last column: the first row and the last column.](https://francoiscarouge.github.io/SparseLinearAlgebra/sparse_linear_algebra/pattern_algebra/pattern_union.svg) | The positions stored by either pattern. It is the pattern of a sum or a difference without constants. Both patterns have the same shape. |
| `pattern_sum<Lhs, Rhs, Type>`, `pattern_difference<Lhs, Rhs, Type>` | `pattern_sum<identity<2>, identity<2>, double>`: the constant two on the diagonal. | The pattern of a sum or a difference of matrices of element type `Type`. A position no stored element reaches is a constant. Both patterns have the same shape. |
| `pattern_negation<Pattern, Type>` | `pattern_negation<identity<2>, double>`: the constant minus one on the diagonal. | The pattern with its constants negated. |
| `pattern_scaled<Pattern>` | `pattern_scaled<identity<2>>`: `diagonal<2>`. | The pattern with its constants stored: that of a matrix scaled by a run-time scalar. |
| `pattern_intersection<Lhs, Rhs>` | ![The intersection of a lower and an upper triangular pattern: the diagonal.](https://francoiscarouge.github.io/SparseLinearAlgebra/sparse_linear_algebra/pattern_algebra/pattern_intersection.svg) | The positions stored by both patterns. Both patterns have the same shape. |
| `pattern_transpose<Pattern>` | ![The transpose of a 2 by 3 pattern: a 3 by 2 pattern.](https://francoiscarouge.github.io/SparseLinearAlgebra/sparse_linear_algebra/pattern_algebra/pattern_transpose.svg) | The pattern with its rows and columns swapped. |
| `pattern_product<Lhs, Rhs>` | ![The product of two tridiagonal patterns: a band of two sub-diagonals and two super-diagonals.](https://francoiscarouge.github.io/SparseLinearAlgebra/sparse_linear_algebra/pattern_algebra/pattern_product.svg) | The pattern of the matrix product `Lhs * Rhs`. A position is stored when at least one elementary product adds to it, even if the values could cancel out at run time. With constants, `pattern_product<Lhs, Rhs, Type>` takes the element type, and a position no stored element reaches is a constant. |
| `product_term_count<Lhs, Rhs>` | ![The product of two 3 by 3 tridiagonal patterns: 17 elementary products.](https://francoiscarouge.github.io/SparseLinearAlgebra/sparse_linear_algebra/pattern_algebra/product_term_count.svg) | The count of elementary products of the matrix product `Lhs * Rhs`. The example shows the count reaching each position. |
| `structural_rank<Pattern>` | ![A pattern of structural rank 2.](https://francoiscarouge.github.io/SparseLinearAlgebra/sparse_linear_algebra/pattern_algebra/structural_rank.svg) | The most stored positions that can be picked with no two in the same row or column. When a square pattern's structural rank is below its size, every matrix of that pattern is singular, whatever its values. |
| `pattern_quotient<Lhs, Rhs>` | ![The division of a row of one position by an upper triangular pattern: a full row.](https://francoiscarouge.github.io/SparseLinearAlgebra/sparse_linear_algebra/pattern_algebra/pattern_quotient.svg) | The pattern of the division `Lhs / Rhs`: the `x` solving `x * Rhs = Lhs`. `Rhs` is square, of full structural rank. A position is stored when solving the equation reaches it. |
| `pattern_cholesky<Pattern>` | ![The Cholesky factor of an arrow pattern, of a dense first row and column: the whole lower triangle, filled in.](https://francoiscarouge.github.io/SparseLinearAlgebra/sparse_linear_algebra/pattern_algebra/pattern_cholesky.svg) | The pattern of the lower triangular factor `L` of a symmetric positive definite matrix, `A = L * transposed(L)`. `Pattern` is structurally symmetric and stores its diagonal. A position is stored when the elimination reaches it. The order of the rows and columns decides the fill-in: the example fills the whole lower triangle, and the same arrow with its dense row and column last fills nothing. |
| `is_subset_of<Inner, Outer>` | ![The diagonal pattern is a subset of the tridiagonal pattern.](https://francoiscarouge.github.io/SparseLinearAlgebra/sparse_linear_algebra/pattern_algebra/is_subset_of.svg) | Whether `Outer` stores every position that `Inner` stores. Patterns of different shapes are not subsets. |
| `is_structurally_symmetric<Pattern>` | ![A pattern that mirrors itself across its main diagonal, and one that does not.](https://francoiscarouge.github.io/SparseLinearAlgebra/sparse_linear_algebra/pattern_algebra/is_structurally_symmetric.svg) | Whether the pattern is square and is its own mirror image across the main diagonal. It is about positions only: a matrix of this pattern may still have different values at mirrored positions. |

The sum, the difference, the negation, and the product of patterns with constants need the element type of the matrices, which decides how the constants round. Without it, they do not compile.

The examples draw the stored positions filled and the structural zeros empty. The dots mark the positions the structural rank picks, and the dashed line is the main diagonal.

### Structural Zero Literal

```cpp
namespace fcarouge::literals {
template <char... Characters>
[[nodiscard]] consteval auto operator""_o() noexcept;
}
```

The value of a structural zero in a construction from every row, so that the declaration reads as the matrix. A value at a structural zero, even `0.`, does not compile, nor does `0_o` at a stored element. The literal is a zero only, `0_o` or `0._o`: `1_o` does not compile.

```cpp
using literals::operator""_o;

const sparse_matrix<double, lower_triangular<2>> value{{1., 0_o}, //
                                                       {2., 3.}}; //
```

### Constant Literal

```cpp
namespace fcarouge::literals {
template <char... Characters>
[[nodiscard]] consteval auto operator""_c() noexcept;
}
```

A decimal number known at compile time. It lists a constant in a pattern, and takes the same place in a construction from every row.

No value is special to the library: every constant saves its memory and its load. The compilers also simplify the arithmetic where the value allows it: a product by one, by a negative one, or by two is no multiplication. A product by zero remains, as an infinity or a not-a-number must reach the result.

```cpp
using literals::operator""_c;
using literals::operator""_o;

constexpr pattern transition{shape<2, 2>, {{0, 0, 1_c}, {0, 1}, {1, 1, 1_c}}};

const sparse_matrix<double, transition> motion{{1_c, 0.1},  // Stores 0.1 only.
                                               {0_o, 1_c}}; //
```

A constant is a value like a stored one, a zero included: see [Structural Zero or Constant Zero](#structural-zero-or-constant-zero). The element type, an arithmetic type, holds each constant exactly: `0.1_c` is a constant of a `double` matrix, not of a `float` one. The literal has no exponent, at most 22 decimals, and its digits without the point are at most 2⁵³.

A sum, a difference, a negation, or a product of constants only is a constant, computed at compile time in the element type: its value is that of the same operation at run time. A quotient is stored, and so is a scaling by a scalar, a run-time value. A result overflowing the element type does not compile. A position a stored element takes part in is computed at run time only, its constants included: it compiles as the same stored values do. A result a `double` does not hold, of a `long double` or a large integer, is stored and computed at run time.

### Structural Zero or Constant Zero

Both read as a zero, take no memory, and reject a write. They differ in what an operation does with them:

- A **structural zero** is the absence of an element. The operations skip it.
- A **constant zero**, `0_c`, is an element whose value is zero. The operations compute with it.

| | Structural Zero | Constant Zero |
| --- | --- | --- |
| In a pattern | The position is not listed. | `{i, j, 0_c}` |
| In a construction from every row | `0_o` | `0_c` |
| Times a finite value | Skipped: a zero. | A zero, of the sign of the product. |
| Times an infinity or a not-a-number | Skipped: the non-finite value does not reach the result. | A not-a-number, as for a stored zero. |
| Result position reached by it alone | A structural zero. | A stored element, or a constant from constants. |
| Run-time cost | None. | The product by zero usually remains: the compiler may not remove it. |
| Converts to | A structural zero, a stored zero, but not a constant. | The same constant, or a stored zero. |

**Use a structural zero by default.** It says that two quantities are unrelated by design: the position of one axis does not depend on the velocity of another, a triangular matrix has nothing on its other side. It is the faster choice, and it keeps the results sparse.

**Use a constant zero when the relation exists and its coefficient is zero.** An infinity or a not-a-number in the other factor then reaches the result, as in ordinary dense linear algebra. Choose it when you watch the result to detect a divergence or an invalid input, and that input is only multiplied by this zero.

The consequence shows with a diverged input:

```cpp
constexpr pattern skipped{shape<1, 2>, {{0, 1, 1_c}}};
constexpr pattern computed{shape<1, 2>, {{0, 0, 0_c}, {0, 1, 1_c}}};

const sparse_matrix<double, dense<2, 1>> input{infinity, 2.};

sparse_matrix<double, skipped>{} * input;  // 2: the infinity is not seen.
sparse_matrix<double, computed>{} * input; // Not-a-number: it is.
```

The library never turns one into the other. Constants that cancel each other out, `1_c` and `-1_c` in a sum, leave a constant zero. To skip it in later operations, declare the pattern without that position.

### Element Access

A structural zero has nothing to refer to. A read is by constant value, and a write that would be lost does not compile, whatever the value and the element type: neither an assignment nor a modifying member function of an element of a class type reaches a read. A pattern without a structural zero is an ordinary dense storage.

| Access | Stored Element | Structural Zero |
| --- | --- | --- |
| Read: `at<i, j>()`, `operator[i, j]` | Yes. | Yes, by constant value. A zero of the element type. |
| Write: `at<i, j>() = value` | Yes. | Does not compile. |
| Write: `operator[i, j] = value` | Without a structural zero only: its position is only known at run time. | Does not compile. |
| Construction from the stored elements | Yes, in row-major order. | Takes no value. |
| Construction from every row | Yes, of a value `Type` holds exactly. | Yes, `0_o`. |
| Conversion from a matrix of a narrower pattern | Yes. | Yes, zero. |

A row or column vector is also accessed by a single index, `at<i>()` and `operator[i]`, and constructed from every element, `{1., 0_o, 3.}`; a singleton is accessed without an index, `at<>()` and `operator[]`, and explicitly converts to its element. The same rules apply.

A row or column vector, and a singleton, is also a tuple of every element, structural zeros included, decomposed by a structured binding, `auto &[x, y, z]{vector};`, or accessed by `get<i>(vector)`. The same rules apply: a binding of a structural zero is a constant zero.

The rejections of the writes and of the constructions are compile errors, which a `requires` expression detects. To ask whether a position can be written, use `decltype(value)::structure.stores(i, j)`.

### Operations

The operations below are supported, named after those of `std::linalg`. They return their results by value, except the compound assignments, which update their left operand and compile only where its pattern can hold the result: every position of it, and its own constants unchanged.

| Operation | Definition |
| --- | --- |
| `+` | Adds two matrices of the same shape. The union of the patterns. A position of constants only is a constant. |
| `-` | Subtracts two matrices of the same shape. The union of the patterns. A position of constants only is a constant. Unary, negates a matrix. The same pattern, its constants negated. |
| `*` | Multiplies two matrices. The structural product of the patterns. A position of constants only is a constant. Or scales a matrix by a scalar `Type` holds exactly. The same pattern, its constants stored. |
| `/` | Divides by a square matrix of full structural rank: the solution `x` of `x * rhs = lhs`. The structural quotient of the patterns, every position stored. Or divides a matrix by a scalar `Type` holds exactly. The same pattern, its constants stored. |
| `+=` | Adds a matrix in place. The pattern of the left operand, which stores every position of the right operand. |
| `-=` | Subtracts a matrix in place. The pattern of the left operand, which stores every position of the right operand. |
| `*=` | Multiplies by a matrix in place. The pattern of the left operand, which stores every position of the product. Or scales a matrix without constants by a scalar `Type` holds exactly. The same pattern. |
| `==` | Compares every position of two matrices of the same shape: a structural zero equals a stored zero. No pattern: returns a boolean. |
| `transposed` | Exchanges the rows and columns of a matrix. The transposed pattern. Returns a matrix, not a view. |
| `dot` | Sums the products of the elements of two vectors of the same size, of any orientation. No pattern: returns an element. |
| `matrix_frob_norm` | Computes the square root of the sum of the squared elements, floating-point only. No pattern: returns an element. |
| `matrix_one_norm` | Computes the largest absolute column sum. No pattern: returns an element. |
| `matrix_inf_norm` | Computes the largest absolute row sum. No pattern: returns an element. |
| Construction from every row | Constructs a matrix from its stored elements and `0_o` structural zeros. The pattern of the matrix. |
| Read of an element at a run-time position | Reads any element, by constant value at a structural zero. No pattern: returns an element. |
| Access of an element at a compile-time position | Reads any element, or writes a stored one. No pattern: returns an element. |

The following are not supported yet:

- The `std::linalg` out-parameter algorithms: `add`, `matrix_product`, `matrix_rank_1_update`, `matrix_vector_product`, and `scale`.

### Concepts

| Concept | Definition |
| --- | --- |
| `sparsity_pattern` | Concept of a compile-time sparsity pattern. |

### Adapters

| Adapter | Definition |
| --- | --- |
| `std::common_type` | The common element type over the union of the patterns, if lossless. |
| `std::formatter` | See [Format](#format). |
| `std::tuple_size`, `std::tuple_element`, `get` | The tuple protocol of the vectors and singletons. See [Element Access](#element-access). |

### Format

A matrix formats every element, structural zeros included, so the format does not depend on the pattern: a singleton as its element, a row vector as a list of elements, a column vector or a matrix as a list of rows. Hosted implementation only.

```cpp
const sparse_matrix<double, diagonal<2>> value{1., 2.5};

std::println("{}", value); // [[1, 0], [0, 2.5]]
```

## More

### Use Cases

The library serves fixed-size computations whose structure is known at compile time and whose budget is tight: embedded, real-time, safety-critical, or high-rate software, where a dense computation wastes most of its operations on zeros and a run-time sparse computation is not an option.

- **Estimation and filtering**: diagonal noises, triangular or block transitions, and selection observation models of Kalman filters.
- **Guidance, navigation, and control**: decoupled axes and cascaded loops whose gain and dynamics matrices are block or band structured.
- **Simulation**: finite difference stencils, banded Jacobians, and explicit time integration.
- **Robotics**: kinematic chains whose Jacobians only couple neighboring joints.
- **Linear algebra backend**: a storage of fixed patterns beneath a typed linear algebra facade.

### Selected Tradeoffs

In theory there is no difference between theory and practice, while in practice there is. The following engineering tradeoffs have been selected for this library implementation:

- **Fixed structure.** The sparsity pattern is part of the type. The compiler computes the indexes, the result patterns, and the terms of each operation, so a matrix stores only its values. The cost is compile time, and an element that cancels out to zero at run time stays stored.
- **Structural zeros are never computed.** A non-finite operand does not propagate through a structural zero: it stays a zero where a dense `0 * infinity` is not-a-number. The exception is an irreducible block of a division's denominator, eliminated densely with partial pivoting, a structural zero taking part as a zero.
- **Constants round as the run time does by default.** A constant result is computed at compile time in the element type, rounded to nearest, and its value is that of IEEE 754 arithmetic. It may differ from the run time when the program changes the rounding mode, or when the compiler contracts a product and a sum into a fused multiply-add. It raises no floating-point exception flag. Compiler options that assume finite values, such as `-ffast-math`, lose the not-a-number and infinity values with or without constants.
- **Constants do not become structural zeros.** Constants that cancel each other out leave the constant zero, not a structural zero: a later product by an infinity stays a not-a-number, the sign of a divergence.
- **Signed zeros follow the computed terms.** A sum of products starts at its first product, not at a zero: negative zero products sum to a negative zero, where `std::linalg::dot` and the BLAS give a positive zero. An element stored by one operand only is copied, or negated as a subtrahend, and an empty sum is a positive zero (IEEE 754 §9.4).
- **Only lossless implicit conversions.** A scalar or a matrix converts implicitly only to a type holding all its values: `float` to `double`, not back, so `0.5F`, not `0.5`, scales a `float` matrix. A lossy conversion is an explicit `static_cast`. Matrices of different element types do not mix, and a class's own conversion operator escapes the check.
- **Freestanding.** No hosted-only header, exception, run-time type information, or memory allocation, as the freestanding and bare-metal Cortex-M4 builds verify. Only the formatting support needs a hosted implementation. At compile time and when freestanding, the Frobenius norm uses its own square root, which may differ from `std::sqrt` in the last digit.
- **Bounded compile time.** The compile-time cost suits up to about ten thousand stored elements: the pattern operations and a dense product are verified at 100 x 100. A division by an irreducible denominator fills a dense quotient, verified up to a 48 x 48 tridiagonal denominator.

### Roadmap & Vision

The library's patterns, pattern algebra, and matrix are stable in practice but not yet frozen. The longer-term ambition is to be the compile-time sparse storage beneath typed linear algebra facades, where dimensional and semantic type safety meets structural sparsity, and beneath state estimation filters.

Toward version 1.0:

- Integrate as a typed linear algebra backend, with strong element types.
- Solve: the determinant, and factorizations reused across divisions by the same matrix.
- Interoperate with `std::mdspan` and the `std::linalg` out-parameter algorithms.
- Compose block patterns from smaller patterns.
- Stabilize the public API.

### Lessons Learned

**The pattern is in the type**, not in the object. A run-time sparse format stores its indexes beside its values and pays an indirection for each element. A compile-time pattern stores nothing but its values: the indexes, the result patterns, and the exact list of elementary products of each operation are constants of the program, computed once, by the compiler. The run-time code reads none of the pattern itself, only the tables it needs: a run-time read of a pattern, a template parameter object, would place all of it in the program, every position included.

**A structural zero has nothing to refer to.** A reference to a structural zero would either write to nowhere, silently losing a value, or need a run-time check. Element writes are therefore compile-time positions only, and a run-time position is read by constant value: a read by value alone would still take the assignment of an element of a class type, to a temporary, and lose it. A pattern without structural zeros is an ordinary dense storage, with every element addressable.

**A structural zero is not a stored zero.** It is a property of the type: the product of a structural zero and an infinity is never computed. A stored zero is a value, which may become non-zero, and multiplies as any other value.

**A constant belongs to an element type.** The square of a constant is not the same value in `float` and in `double`. A pattern computed without the element type would hold a value the run time never computes: the pattern of a result with constants takes it as a parameter, and does not compile without it.

**Construction states the structure.** A value given for a structural zero, even a zero, is a defect: it says the author expected an element there. The `0_o` literal makes the intent explicit and checks it at compile time, at no run-time cost.

### Performance

The cost of an operation follows its count of stored elements and of elementary products, not its shape. See the [benchmarks](https://github.com/FrancoisCarouge/SparseLinearAlgebra/blob/master/benchmark/README.md).

The [embedded footprint](https://francoiscarouge.github.io/SparseLinearAlgebra/footprint.xhtml) reports the flash, RAM, and worst-case stack sizes of the operations of dense, tridiagonal, and diagonal patterns on a bare-metal Arm Cortex-M4 target.

### Projects

The library is used in projects:

- [Typed Linear Algebra](https://github.com/FrancoisCarouge/TypedLinearAlgebra): A typed linear algebra library, using this library as a sparse backend.

*Your project link here!*

### Resources

1. D. Withopf, "Compile-time Is the New Constexpr: Leveraging Compile-time Sparsity for Vectors and Matrices," presented at C++Now, Aspen, CO, USA, May 2023. [Online]. Available: <https://schedule.cppnow.org/session/2023/compile-time-is-the-new-constexpr-leveraging-compile-time-sparsity-for-vectors-and-matrices/>
2. M. Hoemmen, "std::linalg: Linear Algebra Coming to Standard C++" (WG21 P1673), presented at CppCon, Aurora, CO, USA, Oct. 2023. [Online]. Available: <https://www.youtube.com/watch?v=-UXHMlAMXNk>
3. T. A. Davis, *Direct Methods for Sparse Linear Systems*. Philadelphia, PA, USA: SIAM, 2006.

### Third Party Acknowledgement

The library is designed, developed, and tested with the help of third-party tools and services acknowledged and thanked here:

- [actionlint](https://github.com/rhysd/actionlint) for GitHub Actions workflow linting.
- [actions-gh-pages](https://github.com/peaceiris/actions-gh-pages) to upload the documentation to GitHub pages.
- [Arm GNU Toolchain](https://developer.arm.com/Tools%20and%20Software/GNU%20Toolchain) for bare-metal Arm cross-compilation.
- [check-jsonschema](https://github.com/python-jsonschema/check-jsonschema) for workflow, Dependabot, and citation file schema validation.
- [Clang](https://clang.llvm.org) for compilation and code sanitizers.
- [clang-format](https://clang.llvm.org/docs/ClangFormat.html) for code formatting.
- [clang-tidy](https://clang.llvm.org/extra/clang-tidy/) for static analysis.
- [CMake](https://cmake.org) for build automation.
- [cmakefmt](https://cmakefmt.dev) for pretty CMake list files.
- [CodeQL](https://codeql.github.com) for code scanning.
- [codespell](https://github.com/codespell-project/codespell) for spell checking.
- [Coverity Scan](https://scan.coverity.com/projects/francoiscarouge-sparselinearalgebra) for static analysis.
- [cppcheck](https://cppcheck.sourceforge.io) for static analysis.
- [Doxygen](https://doxygen.nl) for documentation generation.
- [Doxygen Awesome](https://github.com/jothepro/doxygen-awesome-css) for pretty documentation.
- [FOSSA](https://fossa.com) for license scanning.
- [GCC](https://gcc.gnu.org) for compilation and code sanitizers.
- [gitleaks](https://github.com/gitleaks/gitleaks) for secret scanning.
- [lcov](http://ltp.sourceforge.net/coverage/lcov.php) to process coverage information.
- [MSVC](https://docs.microsoft.com/en-US/cpp/windows/latest-supported-vc-redist) for compilation and code sanitizers.
- [nanobench](https://github.com/martinus/nanobench) for benchmarking.
- [OpenSSF Scorecard](https://github.com/ossf/scorecard) for supply-chain security assessment.
- [pre-commit](https://pre-commit.com) for repository hygiene hooks.
- [Valgrind](https://valgrind.org) to check for correct memory management.

### Contributors

Thank you to everyone who has contributed code, tests, or documentation!

- [François Carouge](https://github.com/FrancoisCarouge) — creator and maintainer.

See [CONTRIBUTORS.md](https://github.com/FrancoisCarouge/SparseLinearAlgebra/blob/master/CONTRIBUTORS.md) for the full, credited list, [CHANGELOG.md](https://github.com/FrancoisCarouge/SparseLinearAlgebra/blob/master/CHANGELOG.md) for notable changes, and [CONTRIBUTING.md](https://github.com/FrancoisCarouge/SparseLinearAlgebra/blob/master/CONTRIBUTING.md) to join.

### Sponsors

Become a sponsor today! Support this project with coffee and infrastructure!

[![Sponsor](https://img.shields.io/badge/Support-Sponsor-brightgreen)](http://paypal.me/francoiscarouge)

<!--! @cond GITHUB
-->
<a href="https://www.star-history.com/?repos=francoiscarouge%2Fsparselinearalgebra&type=timeline&logscale=&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=francoiscarouge/sparselinearalgebra&type=timeline&theme=dark&logscale&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=francoiscarouge/sparselinearalgebra&type=timeline&logscale&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=francoiscarouge/sparselinearalgebra&type=timeline&logscale&legend=top-left" />
 </picture>
</a>
<!--! @endcond -->

#### Corporations & Institutions

*Your group logo and link here!*

#### Individuals

*Your name and link here!*

Thanks everyone!

### Commercial Support & Consulting

Need help integrating, tuning, or extending sparse linear algebra in your product? Commercial support, consulting, training, and custom development are available. [Get in touch](https://www.linkedin.com/in/francoiscarouge/).

## License

<img align="right" width="100" src="https://opensource.org/wp-content/uploads/2006/09/OSIApproved.png" alt="Open Source Initiative Approved License">

SparseLinearAlgebra is public domain:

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

For more information, please refer to <https://unlicense.org>
