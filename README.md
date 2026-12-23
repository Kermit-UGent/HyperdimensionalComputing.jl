<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/logo-name-dark.svg">
    <img src="docs/src/assets/logo-name.svg" alt="HyperdimensionalComputing.jl" width="600">
  </picture>
</p>

<p align="center">
  <a href="https://KERMIT-UGent.github.io/HyperdimensionalComputing.jl/stable"><img src="https://img.shields.io/badge/docs-stable-blue.svg" alt="Stable"></a>
  <a href="https://KERMIT-UGent.github.io/HyperdimensionalComputing.jl/dev"><img src="https://img.shields.io/badge/docs-dev-blue.svg" alt="Dev"></a>
  <a href="https://github.com/KERMIT-UGent/HyperdimensionalComputing.jl/actions"><img src="https://github.com/KERMIT-UGent/HyperdimensionalComputing.jl/actions/workflows/test.yml/badge.svg" alt="Build Status"></a>
  <a href="https://github.com/fredrikekre/Runic.jl"><img src="https://img.shields.io/badge/code_style-%E1%9A%B1%E1%9A%A2%E1%9A%BE%E1%9B%81%E1%9A%B2-black" alt="code style: runic"></a>
</p>

A Julia package for hyperdimensional computing (HDC) and vector symbolic
architectures (VSA). Patterns and data structures are encoded as
high-dimensional vectors (typically 10,000 dimensions) and combined with
algebraic operations.

HyperdimensionalComputing.jl provides:

- seven hypervector types behind a shared `AbstractHV` interface;
- core VSA primitives and structural combinators and extensible stateful encoders;
- inference-time functions, such as `similarity` metrics and `nearest_neighbor` lookup.

The package is under active development; expect breaking changes.

## Installation

From the Julia REPL:

```julia
using Pkg
Pkg.add("HyperdimensionalComputing")
```

## Documentation

See the [documentation](https://KERMIT-UGent.github.io/HyperdimensionalComputing.jl/stable)
for tutorials, examples, and the API reference, or follow the standalone
[HDC tutorial](https://github.com/Kermit-UGent/HDC_tutorial).

## Citing

If you use this package in research, please cite:

> Stock, M., Van Criekinge, W., Boeckaerts, D., Taelman, S., Van Haeverbeke, M., Dewulf, P.,
> De Baets, B. (2024). Hyperdimensional computing: A fast, robust, and interpretable paradigm for
> biological data. *PLOS Computational Biology* 20(9), e1012426.
> [doi:10.1371/journal.pcbi.1012426](https://doi.org/10.1371/journal.pcbi.1012426)

## License

MIT License.
