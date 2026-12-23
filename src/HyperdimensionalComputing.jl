module HyperdimensionalComputing

using Random: Random, AbstractRNG, Xoshiro, bitrand, shuffle!
using Distributions: Bernoulli, Beta, Binomial, Distribution, Normal, cdf
using Statistics: mean, quantile, std
using LinearAlgebra: LinearAlgebra, BLAS, dot, norm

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
