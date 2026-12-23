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

- seven hypervector types (`BinaryHV`, `BipolarHV`, `TernaryHV`, `RealHV`,
  `GradedHV`, `GradedBipolarHV`, `FHRR`) behind a shared `AbstractHV`
  interface;
- core VSA operations (`bundle` / `+`, `bind` / `*`, `unbind` / `/`,
  `shift` / `ρ`, `perturbate`) and structural combinators (`multiset`,
  `multibind`, `bundlesequence`, `bindsequence`, `hashtable`, `crossproduct`,
  `ngrams`, `graph`);
- token, sequence (`KMer`, `NGram`, `Sequence`, `BagOfSymbols`), and stateful
  numeric/feature encoders (`LevelEncoder`, `RandomProjection`), along with
  `similarity` metrics and `nearest_neighbor` lookup.

The package is under active development; expect breaking changes.

## Installation

HyperdimensionalComputing.jl is not yet registered. From the Julia REPL:

```julia
using Pkg
Pkg.add(url="https://github.com/Kermit-UGent/HyperdimensionalComputing.jl", rev="main")
```

## Documentation

See the [documentation](https://KERMIT-UGent.github.io/HyperdimensionalComputing.jl/dev)
for tutorials, examples, and the API reference.

## License

MIT License.
