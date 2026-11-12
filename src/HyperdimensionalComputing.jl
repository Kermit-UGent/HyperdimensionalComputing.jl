"""
    HyperdimensionalComputing

Vector Symbolic Architectures (VSA) for hyperdimensional computing: representing
information as high-dimensional vectors, where the sheer dimensionality makes
independently drawn vectors quasi-orthogonal and so lets a single vector carry a
composite structure.

Everything is built from three primitives, composed to encode arbitrary data:

- [`bundle`](@ref) (`+`) superposes hypervectors into one similar to each input
- [`bind`](@ref) (`*`) associates hypervectors into one dissimilar to its inputs,
  inverted by [`unbind`](@ref) (`/`)
- [`shift`](@ref) (`ρ`) permutes a hypervector to encode position

The package is layered. *Primitives* are the three operations above, plus
[`perturbate`](@ref). *Combinators* take hypervectors and return a hypervector
([`multiset`](@ref), [`hashtable`](@ref), [`ngrams`](@ref), [`graph`](@ref), and
the sequence encoders). *Encoders* take raw data and return a hypervector:
[`encode`](@ref) is the canonical entry point, with
[`AbstractEncoding`](@ref) strategies for sequences and the stateful
[`LevelEncoder`](@ref) and [`RandomProjection`](@ref) for scalars and feature
vectors.

Seven element algebras are available as subtypes of [`AbstractHV`](@ref):
[`BinaryHV`](@ref), [`BipolarHV`](@ref), [`TernaryHV`](@ref), [`RealHV`](@ref),
[`GradedHV`](@ref), [`GradedBipolarHV`](@ref) and [`FHRR`](@ref). All default to
`D = 10_000`. See [`AbstractHV`](@ref) for the constructor convention they share.

Compare hypervectors with [`similarity`](@ref) (`δ`) and search with
[`nearest_neighbor`](@ref); read any similarity score against
[`chancesimilarity`](@ref), which gives the score of an unrelated pair.
"""
module HyperdimensionalComputing

using Random
using Distributions
import LinearAlgebra
import LinearAlgebra: norm, dot

include("types.jl")
export AbstractHV,
    BinaryHV,
    BipolarHV,
    GradedBipolarHV,
    RealHV,
    GradedHV,
    TernaryHV,
    FHRR

include("representations.jl")
export unicodeheatmap,
    unicodehistogram

include("operations.jl")
export bundle,
    bind,
    unbind,
    shift!,
    shift,
    ρ,
    ρ!,
    perturbate,
    perturbate!,
    normalize,
    normalize!,
    norm,
    dot

include("encoding.jl")
export multiset,
    multibind,
    bundlesequence,
    bindsequence,
    hashtable,
    crossproduct,
    ngrams,
    graph

include("encode.jl")
export encode,
    decode,
    AbstractEncoding,
    KMer,
    NGram,
    Sequence,
    BagOfSymbols,
    AbstractEncoder,
    LevelEncoder,
    RandomProjection,
    rethreshold

include("inference.jl")
export similarity,
    δ,
    similaritymetric,
    chancesimilarity,
    nearest_neighbor


end
