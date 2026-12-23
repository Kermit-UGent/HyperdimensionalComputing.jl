# Developer guide

## Formatting

We use [Runic.jl](https://github.com/fredrikekre/Runic.jl) to format the
`HyperdimensionalComputing.jl` codebase. We recommend installing
[pre-commit](https://pre-commit.com/) to automatically set up pre-commit hooks that check code
formatting. To install the pre-commit hooks, run `pre-commit install` in the root directory.
After installation, the hooks will run automatically on each commit.

Since implementing comprehensive development tooling can be challenging, pull requests that
don't follow Runic.jl formatting will be automatically revised with review comments indicating
the required changes. We strongly encourage contributors to format their code before submitting
pull requests, as large unformatted PRs can be difficult to review and may cause significant
delays in the review process.

## Implementing a new `AbstractHV` subtype

To add a new hypervector type `MyHV <: AbstractHV{T}`, implement the following interface:

### Required (`src/types.jl`)
- **Struct**: `struct MyHV{...} <: AbstractHV{T}` with a backing vector field `v` (concrete field types only — parameterize any distribution or metadata field).
- **Random constructor**: `MyHV(; D = 10_000, seed = nothing, rng = Random.default_rng(), ...)` drawing `D` random elements.
- **Validated data constructor**: `MyHV(v::AbstractVector{<:Real})` (or complex) validating every element against the type's domain and throwing `ArgumentError` on invalid input.
- **Helpers**:
  - `Base.copy(hv::MyHV)` (required if `MyHV` has extra fields or a validating outer constructor).
  - `eldist(::Type{<:MyHV})` (and `eldist(hv::MyHV)` if instances carry a `distr` field).
  - `empty_vector(hv::MyHV)` (accumulator buffer for `bundle`, if different from `zero(hv.v)`).
  - `normalize!(hv::MyHV)` (if bundling can leave the canonical domain).
  - `vectype(::MyHV)` (`HVBitVec` for `BitVector` storage, `HVByteVec` by default).

### Operations (`src/operations.jl`)
- `bundle(hv1::MyHV, hdvs, r; kwargs...)` — m-way superposition of all inputs in `hdvs`.
- `Base.bind(hv1::MyHV, hv2::MyHV)` — association operator (`*`).
- `unbind(hv1::MyHV, hv2::MyHV)` — inverse of `bind` (`/`), if different from `bind` (or throw `ArgumentError` if not invertible).
- `shift(hv::MyHV, k = 1)` — direct non-allocating-when-zero circular shift (`iszero(k) ? hv : ...`).
- If `MyHV` is parametric, add it to the family-level loop for `==` and `isequal`.

### Inference & Display (`src/inference.jl`, `src/representations.jl`)
- `similarity(u::MyHV, v::MyHV)` — default similarity metric.
- `similaritymetric(::Type{<:MyHV})` (`:cosine` by default, override to `:jaccard` for non-negative types).
- `chancesimilarity(::Type{<:MyHV})` (`0.0` by default, `1/3` for Jaccard types).
- `Base.summary(io::IO, hv::MyHV)` — concise header line for REPL display.

### Encoders (`src/encode.jl`)
- `nonlinearity(::Type{<:MyHV}, z, rp)` — maps `z = R * x` into `MyHV` for `RandomProjection`.

### Tests
- Add `MyHV` to the type loops in `test/types.jl`, `test/operations.jl`, `test/encoding.jl`, `test/inference.jl`, and `test/representations.jl`.
- Verify `Aqua.test_all` and `ExplicitImports` pass in `test/qa.jl`.
