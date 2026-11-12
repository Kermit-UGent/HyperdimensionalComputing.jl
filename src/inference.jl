#=
This file implements all similarity metrics + modules for finding the closest match.
=#

using LinearAlgebra

"""
    dot(u::AbstractHV, v::AbstractHV)

Inner product of two hypervectors, computed over their element *values*.

[`BipolarHV`](@ref) stores its ±1 elements as a `BitVector` with `true ↦ -1`, so
the dot product of the stored bits is not the dot product of the elements; this
method applies the correction that recovers the ±1 inner product.

# Examples

```jldoctest
julia> u = BipolarHV([1, -1, 1, -1]);

julia> dot(u, u)
4

julia> dot(u, BipolarHV([1, 1, 1, 1]))   # orthogonal
0
```
"""
LinearAlgebra.dot(u::AbstractHV, v::AbstractHV) = dot(u.v, v.v)

LinearAlgebra.dot(u::BipolarHV, v::BipolarHV) = 4dot(u.v, v.v) - 2sum(u.v) - 2sum(v.v) + length(u)

sim_cos(u::AbstractVector, v::AbstractVector) = dot(u, v) / (norm(u) * norm(v))
sim_cos(u::AbstractVector{<:Integer}, v::AbstractVector{<:Integer}) = begin
    u64 = Int64.(u)
    v64 = Int64.(v)
    dot(u64, v64) / (norm(u64) * norm(v64))
end

sim_jacc(u::AbstractVector, v::AbstractVector) = dot(u, v) / sum(ui + vi - ui * vi for (ui, vi) in zip(u, v))

dist_hamming(u::AbstractVector, v::AbstractVector) = sum(abs(ui - vi) for (ui, vi) in zip(u, v))

similarity(u::BipolarHV, v::BipolarHV) = sim_cos(u, v)
similarity(u::TernaryHV, v::TernaryHV) = sim_cos(u, v)
similarity(u::GradedBipolarHV, v::GradedBipolarHV) = sim_cos(u, v)
similarity(u::RealHV, v::RealHV) = sim_cos(u, v)
similarity(u::BinaryHV, v::BinaryHV) = sim_jacc(u, v)
similarity(u::GradedHV, v::GradedHV) = sim_jacc(u, v)
similarity(u::FHRR, v::FHRR) = real(dot(u.v, v.v)) / length(u)

"""
    similaritymetric(HV)
    similaritymetric(hv::AbstractHV)

Which metric [`similarity`](@ref) uses for hypervectors of type `HV`, as a `Symbol`.

`:jaccard` for [`BinaryHV`](@ref) and [`GradedHV`](@ref), whose elements are
non-negative, and `:cosine` for the types that can take negative values --
[`BipolarHV`](@ref), [`TernaryHV`](@ref), [`RealHV`](@ref),
[`GradedBipolarHV`](@ref) and [`FHRR`](@ref). (For `FHRR` the normalized real part
of the Hermitian inner product *is* the cosine similarity, since every element has
unit modulus.)

Use together with [`chancesimilarity`](@ref), which tells you what an
*unrelated* pair scores under that metric -- the number you need to judge whether a
given similarity is large.

# Examples

```jldoctest
julia> similaritymetric(BinaryHV), similaritymetric(BipolarHV)
(:jaccard, :cosine)

julia> similaritymetric(BinaryHV(; D = 10))   # also works on an instance
:jaccard
```

# See also

[`similarity`](@ref), [`chancesimilarity`](@ref)
"""
similaritymetric(::Type{<:AbstractHV}) = :cosine
similaritymetric(::Type{BinaryHV}) = :jaccard
similaritymetric(::Type{<:GradedHV}) = :jaccard
similaritymetric(hv::AbstractHV) = similaritymetric(typeof(hv))

"""
    chancesimilarity(HV)
    chancesimilarity(hv::AbstractHV)

The expected [`similarity`](@ref) between two *independent random* hypervectors of
type `HV`: the value that means "unrelated".

This is the baseline you need to interpret a similarity score, and it is **not
always zero**. Under cosine (see [`similaritymetric`](@ref)) unrelated hypervectors
score `0.0`, but under Jaccard they score `1/3` -- so a similarity of `0.35` is
strong evidence of a relationship for a [`BipolarHV`](@ref) and no evidence at all
for a [`BinaryHV`](@ref).

!!! note
    The value assumes hypervectors built with the type's default element
    distribution. Passing a custom `distr` to [`RealHV`](@ref), [`GradedHV`](@ref)
    or [`GradedBipolarHV`](@ref) can shift the baseline: a distribution that is not
    centred makes random vectors point in a common direction, raising the chance
    level above zero.

# Examples

```jldoctest
julia> chancesimilarity(BipolarHV)
0.0

julia> chancesimilarity(BinaryHV)      # Jaccard: unrelated is 1/3, not 0
0.3333333333333333
```

# See also

[`similarity`](@ref), [`similaritymetric`](@ref)
"""
chancesimilarity(::Type{<:AbstractHV}) = 0.0
chancesimilarity(::Type{BinaryHV}) = 1 / 3
chancesimilarity(::Type{<:GradedHV}) = 1 / 3
chancesimilarity(hv::AbstractHV) = chancesimilarity(typeof(hv))

"""
    similarity(u::AbstractHV, v::AbstractHV)
    similarity(u::AbstractVector, v::AbstractVector; method::Symbol)

Measure how alike two (hyper)vectors are, as a scalar. Aliased as [`δ`](@ref).

For two hypervectors of the same type, the metric is chosen by dispatch and
reported by [`similaritymetric`](@ref): cosine for the types that take negative
values, Jaccard for [`BinaryHV`](@ref) and [`GradedHV`](@ref). Interpret the
result against [`chancesimilarity`](@ref), which gives the score of an unrelated
pair — `0.0` under cosine but `1/3` under Jaccard, so a raw number means little
on its own.

For plain vectors `method` is **required** and selects the metric explicitly:
`:cosine`, `:jaccard`, or `:hamming` (which returns `length(u)` minus the Hamming
distance, so larger is more similar). It can also be passed for hypervectors to
override the type's default. Both vectors must have the same length.

# Examples

```jldoctest
julia> u = BipolarHV([1, 1, 1, -1, -1, -1]);

julia> v = BipolarHV([1, 1, -1, -1, 1, -1]);

julia> round(similarity(u, v); digits = 4)   # cosine, by dispatch
0.3333

julia> similarity(BinaryHV([1, 1, 0, 0]), BinaryHV([1, 0, 0, 0]))   # Jaccard
0.5
```

On plain vectors the metric has to be named:

```jldoctest
julia> similarity([1, 0, 1], [1, 1, 1]; method = :hamming)
2
```

# See also

[`similaritymetric`](@ref), [`chancesimilarity`](@ref), [`nearest_neighbor`](@ref)
"""
function similarity(u::AbstractVector, v::AbstractVector; method::Symbol)
    @assert length(u) == length(v) "Vectors have to be of the same length"
    methods = [:cosine, :jaccard, :hamming]
    @assert method ∈ methods "`method` has to be one of $methods"
    if method == :cosine
        return sim_cos(u, v)
    elseif method == :jaccard
        return sim_jacc(u, v)
    elseif method == :hamming
        return length(u) - dist_hamming(u, v)
    end
end

"""
    similarity(hvs::AbstractVector{<:AbstractHV}; [method])

Compute the full pairwise similarity matrix of `hvs`, using the same metric as
the two-argument [`similarity`](@ref). Returns a symmetric `n × n`
`Matrix{Float64}` with `S[i, j] == similarity(hvs[i], hvs[j])`.

# Examples

```jldoctest
julia> u = BipolarHV([1, 1, 1, -1, -1, -1]);

julia> v = BipolarHV([1, 1, -1, -1, 1, -1]);

julia> round.(similarity([u, v]); digits = 4)
2×2 Matrix{Float64}:
 1.0     0.3333
 0.3333  1.0
```
"""
function similarity(hvs::AbstractVector{<:AbstractHV}; kwargs...)
    n = length(hvs)
    S = zeros(n, n)
    for i in 1:n
        for j in i:n
            S[i, j] = S[j, i] = similarity(hvs[i], hvs[j]; kwargs...)
        end
    end
    return S
end

"""
    similarity(u::AbstractHV; [method])

Return a function equivalent to `v -> similarity(u, v)`, for mapping a fixed
hypervector against many others. Keyword arguments are forwarded to each call.

# Examples

```jldoctest
julia> u = BipolarHV([1, 1, 1, -1, -1, -1]);

julia> v = BipolarHV([1, 1, -1, -1, 1, -1]);

julia> round(similarity(u)(v); digits = 4)
0.3333
```
"""
similarity(u::AbstractHV; kwargs...) = v -> similarity(u, v; kwargs...)


"""
    δ(u::AbstractHV, v::AbstractHV; [method])
    δ(u::AbstractHV; [method])
    δ(hvs::AbstractVector{<:AbstractHV}; [method])

Alias for [`similarity`](@ref), which documents every form and its return value.

# Examples

```jldoctest
julia> u = BipolarHV([1, 1, 1, -1, -1, -1]);

julia> v = BipolarHV([1, 1, -1, -1, 1, -1]);

julia> δ(u, v) == similarity(u, v)
true
```
"""
const δ = similarity


nearest_neighbor(u::AbstractHV, collection; kwargs...) =
    maximum(
    (similarity(u, xi; kwargs...), i, xi)
        for (i, xi) in enumerate(collection)
)

nearest_neighbor(u::AbstractHV, collection::Dict; kwargs...) =
    maximum((similarity(u, xi; kwargs...), k, xi) for (k, xi) in collection)

"""
    nearest_neighbor(u::AbstractHV, collection; kwargs...)
    nearest_neighbor(u::AbstractHV, collection, k::Int; kwargs...)

Find the element of `collection` most similar to `u`, by [`similarity`](@ref).
This is the clean-up step that recovers a stored hypervector from a noisy one,
such as the result of unbinding a [`hashtable`](@ref).

The two forms return different shapes:

- without `k`, a single tuple `(τ, i, xi)` — the similarity, the index, and the
  matching hypervector itself
- with `k`, a `Vector` of the `k` best `(τ, i)` pairs sorted by decreasing
  similarity, **without** the third element

`i` is the index into `collection`, or its key when `collection` is a `Dict`.
Keyword arguments are forwarded to [`similarity`](@ref), so `method` selects the
metric in place of the type's default.

# Examples

```jldoctest nearestneighbor
julia> vs = [BipolarHV(; D = 10_000, seed = i) for i in 1:3];

julia> q = perturbate(vs[2], 0.2; rng = Xoshiro(7));   # a noisy copy of vs[2]

julia> τ, i, xi = nearest_neighbor(q, vs);

julia> i, xi == vs[2], round(τ; digits = 2)
(2, true, 0.6)
```

With `k`, the pairs carry no hypervector:

```jldoctest nearestneighbor
julia> [i for (τ, i) in nearest_neighbor(q, vs, 2)]
2-element Vector{Int64}:
 2
 1
```

For a `Dict`, the index is the key:

```jldoctest nearestneighbor
julia> nearest_neighbor(q, Dict("apple" => vs[1], "pear" => vs[2]))[2]
"pear"
```

# See also

[`similarity`](@ref), [`chancesimilarity`](@ref)
"""
function nearest_neighbor(u::AbstractHV, collection, k::Int; kwargs...)
    sims = [
        (similarity(u, xi; kwargs...), i)
            for (i, xi) in enumerate(collection)
    ]
    return partialsort!(sims, 1:k, rev = true)
end

function nearest_neighbor(u::AbstractHV, collection::Dict, k::Int; kwargs...)
    sims = [
        (similarity(u, xi; kwargs...), i)
            for (i, xi) in collection
    ]
    return partialsort!(sims, 1:k, rev = true)
end
