# Changelog

All notable changes to SparseLinearAlgebra are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Constants: the `_c` literal, `1_c` or `0.5_c`, lists a value known at compile time in a pattern. It takes no memory, and a result of constants only is a constant, computed in the element type.
- A pattern counts its stored elements, constants, and structural zeros apart: `stored`, `constants`, and `zeros`, which add up to `rows * columns`. Its `constant_values` tell which listed position is a constant, and its value.
- The `identity` named pattern, and the `pattern_sum`, `pattern_difference`, `pattern_negation`, and `pattern_scaled` pattern algebra. `pattern_product` takes the element type of patterns with constants.

### Changed

- Requires CMake 4.5, up from 4.3.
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
