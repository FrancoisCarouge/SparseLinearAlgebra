# Changelog

All notable changes to SparseLinearAlgebra are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Constants: the `_c` literal lists a decimal number known at compile time in a pattern, `{0, 1, 0.5_c}`. It takes no memory, and a sum, a difference, a negation, or a product of constants only is a constant, computed in the element type.
- A pattern counts its stored elements, constants, and structural zeros apart: `stored`, `constants`, and `zeros`, which add up to `rows * columns`. Its `constant_values` tell which listed position is a constant, and its value.
- The `identity` named pattern, and the `pattern_sum`, `pattern_difference`, `pattern_negation`, and `pattern_scaled` pattern algebra. `pattern_product` takes the element type of patterns with constants.
- The compound assignments `+=` and `-=` by a matrix, and `*=` by a matrix or a scalar, in place, where the pattern of the assigned matrix stores the result's.
- The vectors and singletons: their access by a single index or none, the construction of a vector from every element and of its pattern from its indexes, the assignment and conversion of a singleton from and to its element, and the `sparse_row_vector` and `sparse_column_vector` aliases.
- The tuple protocol of the vectors and singletons, for structured bindings.
- The `std::common_type` of two matrices, if lossless.
- The `rows`, `columns`, and `rank` constants of a matrix.
- Benchmarks of the sparse products against Eigen, SuiteSparse, and oneMKL.

### Changed

- Requires CMake 4.5, up from 4.3.
- The `count` of a pattern is renamed `stored`.
- The stored elements of a matrix are private: the `data()` view replaces the `values` member.
- A value, or a matrix, converts implicitly to another element type only without a loss: `float` to `double` now compiles, and `0.1` scaling a `float` matrix no longer does.
- A read by value is constant: a write to it, which would be lost, does not compile for a class element type either.
- A transposition of at most 256 stored elements expands at compile time: it takes less stack, and more flash past about 32 elements.
- A sum of elementary products, of a matrix or a dot product, starts at its first product rather than adding it to a zero: a negative zero product stays a negative zero, and each result element takes an addition fewer.
- The one norm of a pattern with structural zeros, and a run-time read of an element, take less flash: their run-time code reads only the columns and the row bounds of the pattern, never the pattern itself. A run-time read searches the row of the element only.

## [0.2.0] - 2026-11-27

### Added

- Division by a matrix, through its block triangular form.
- Pattern algebra: the `is_structurally_symmetric` predicate and the `pattern_cholesky` structural pattern of the Cholesky factor.
- An embedded Arm Cortex-M4 footprint page and gate.

### Changed

- The `sparsity_pattern` concept moved to the `fcarouge` namespace.
- The matrix and dot products expand into one bounded sum per result element, and accumulate by rows beyond a term limit.
- Constant-time reads of a compile-time position of a constant matrix, and of a run-time position of a constant dense matrix.
- The element-wise operations walk the positions grouped by the operands storing them; the transposition, the norms, and the division compute their indexes.
- The product and transposed patterns compute in linear time in the stored elements.

## [0.1.0] - 2026-11-07

### Added

- Compile-time sparsity patterns: `position`, `pattern`, the `sparsity_pattern` concept, the construction of a pattern from its `shape` and its listed positions or a predicate, and the `dense`, `zero`, `banded`, `diagonal`, `tridiagonal`, `lower_triangular`, and `upper_triangular` named patterns.
- Pattern algebra: `pattern_union`, `pattern_intersection`, `pattern_transpose`, `pattern_product`, `product_term_count`, and `is_subset_of`.
- The `sparse_matrix` storing only the elements of its pattern, with its compile-time `at<Row, Column>()` and run-time `operator[]` element accesses, and its construction from every row with the `0_o` structural zero literal.
- Operations: `+`, `-`, unary `-`, `*` of matrices and by a scalar, `/` by a scalar, `==`, `transposed`, `dot`, `matrix_frob_norm`, `matrix_inf_norm`, and `matrix_one_norm`, each of a result pattern and arithmetic terms computed at compile time.
- `std::formatter` support, on a hosted implementation.
- Freestanding, real-time, and constant expression support: no memory allocation, no exception, no input-output.
- Samples, benchmarks, single-header amalgamation, CMake and pkg-config packages, and AI agent guidance (`AGENTS.md`).
