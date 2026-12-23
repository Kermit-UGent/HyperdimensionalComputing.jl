#=
This file implements all similarity metrics + modules for finding the closest match.
=#

LinearAlgebra.dot(u::HV, v::HV) where {HV <: AbstractHV} = dot(u.v, v.v)
LinearAlgebra.dot(u::BipolarHV, v::BipolarHV) = length(u) - 2 * dist_hamming(u.v, v.v)

function _sim_cos_fused(u::AbstractVector{T1}, v::AbstractVector{T2}) where {T1, T2}
    length(u) == length(v) || throw(DimensionMismatch("Vectors have to be of the same length"))
    T = promote_type(T1, T2)
    Acc = T <: Integer ? promote_type(T, Int64) : T
    d = zero(Acc)
    nu = zero(Acc)
    nv = zero(Acc)
    @inbounds @simd for i in eachindex(u, v)
        ui = Acc(u[i])
        vi = Acc(v[i])
        d += ui * vi
        nu += ui * ui
        nv += vi * vi
    end
    Out = T <: Integer ? Float64 : T
    return Out(d) / (sqrt(Out(nu)) * sqrt(Out(nv)))
end

sim_cos(u::AbstractVector, v::AbstractVector) = dot(u, v) / (norm(u) * norm(v))
sim_cos(u::AbstractVector{<:Integer}, v::AbstractVector{<:Integer}) = _sim_cos_fused(u, v)
sim_cos(u::BipolarHV, v::BipolarHV) = dot(u, v) / length(u)
sim_cos(u::TernaryHV, v::TernaryHV) = _sim_cos_fused(u.v, v.v)
sim_cos(u::RealHV, v::RealHV) = _sim_cos_fused(u.v, v.v)
sim_cos(u::GradedBipolarHV, v::GradedBipolarHV) = _sim_cos_fused(u.v, v.v)

sim_jacc(u::AbstractVector, v::AbstractVector) = dot(u, v) / sum(ui + vi - ui * vi for (ui, vi) in zip(u, v))
function sim_jacc(u::BitVector, v::BitVector)
    length(u) == length(v) || throw(DimensionMismatch("Vectors have to be of the same length"))
    ac, bc = u.chunks, v.chunks
    inter = 0
    uni = 0
    @inbounds @simd for i in eachindex(ac, bc)
        a = ac[i]
        b = bc[i]
        inter += count_ones(a & b)
        uni += count_ones(a | b)
    end
    return inter / uni
end
sim_jacc(u::BinaryHV, v::BinaryHV) = sim_jacc(u.v, v.v)

function dist_hamming(u::AbstractVector, v::AbstractVector)
    length(u) == length(v) || throw(DimensionMismatch("Vectors have to be of the same length"))
    d = 0
    for (ui, vi) in zip(u, v)
        d += ui != vi
    end
    return d
end
function dist_hamming(u::BitVector, v::BitVector)
    length(u) == length(v) || throw(DimensionMismatch("Vectors have to be of the same length"))
    ac, bc = u.chunks, v.chunks
    d = 0
    @inbounds @simd for i in eachindex(ac, bc)
        d += count_ones(ac[i] ⊻ bc[i])
    end
    return d
end
dist_hamming(u::BinaryHV, v::BinaryHV) = dist_hamming(u.v, v.v)
dist_hamming(u::BipolarHV, v::BipolarHV) = dist_hamming(u.v, v.v)

similarity(u::BipolarHV, v::BipolarHV) = dot(u, v) / length(u)
similarity(u::TernaryHV, v::TernaryHV) = _sim_cos_fused(u.v, v.v)
similarity(u::GradedBipolarHV, v::GradedBipolarHV) = _sim_cos_fused(u.v, v.v)
similarity(u::RealHV, v::RealHV) = _sim_cos_fused(u.v, v.v)
similarity(u::BinaryHV, v::BinaryHV) = sim_jacc(u.v, v.v)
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

Compute the similarity between two hypervectors or plain vectors.

For two hypervectors of the same type, `method` may be omitted and a type-specific
default is used (`:cosine` for types that can take negative values, `:jaccard` for
non-negative types — see [`similaritymetric`](@ref)). When `method` is passed
explicitly (required for plain vectors), it must be one of `:cosine`, `:jaccard`,
or `:hamming` (the normalized match fraction `1 - d / length(u)` in `[0, 1]`).
"""
function similarity(u::AbstractVector, v::AbstractVector; method::Symbol)
    length(u) == length(v) || throw(DimensionMismatch("Vectors have to be of the same length"))
    if method === :cosine
        return sim_cos(u, v)
    elseif method === :jaccard
        return sim_jacc(u, v)
    elseif method === :hamming
        return 1 - dist_hamming(u, v) / length(u)
    else
        throw(ArgumentError("`method` has to be one of (:cosine, :jaccard, :hamming), got $(repr(method))"))
    end
end

"""
    similarity(hvs::AbstractVector{<:AbstractHV}; [method])

Compute the pairwise similarity matrix for a vector of hypervectors using
the similarity metric defined by the two-argument [`similarity`](@ref).
"""
function similarity(hvs::AbstractVector{<:AbstractHV}; kwargs...)
    n = length(hvs)
    S = zeros(n, n)
    inds = eachindex(hvs)
    for (i, ki) in enumerate(inds)
        hi = hvs[ki]
        for (j, kj) in enumerate(inds)
            j < i && continue
            S[i, j] = S[j, i] = similarity(hi, hvs[kj]; kwargs...)
        end
    end
    return S
end

"""
    similarity(u::AbstractHV; [method])

Create a function that computes the similarity between its argument and `u`
using `similarity`, i.e. a function equivalent to `v -> similarity(u, v)`.
"""
similarity(u::AbstractHV; kwargs...) = v -> similarity(u, v; kwargs...)


"""
    δ(u::AbstractHV, v::AbstractHV; [method])
    δ(u::AbstractHV; [method])
    δ(hvs::AbstractVector{<:AbstractHV}; [method])

Alias for `similarity`. See `similarity` for the main documentation.
"""
const δ = similarity


function nearest_neighbor(u::AbstractHV, collection; kwargs...)
    best_sim = -Inf
    best_i = 0
    local best_x
    first_iter = true
    for (i, xi) in enumerate(collection)
        s = similarity(u, xi; kwargs...)
        if first_iter || s > best_sim
            best_sim = s
            best_i = i
            best_x = xi
            first_iter = false
        end
    end
    first_iter && throw(ArgumentError("collection must be non-empty"))
    return (best_sim, best_i, best_x)
end

function nearest_neighbor(u::AbstractHV, collection::AbstractDict; kwargs...)
    isempty(collection) && throw(ArgumentError("collection must be non-empty"))
    best_sim = -Inf
    local best_k, best_x
    first_iter = true
    for (k, xi) in collection
        s = similarity(u, xi; kwargs...)
        if first_iter || s > best_sim
            best_sim = s
            best_k = k
            best_x = xi
            first_iter = false
        end
    end
    return (best_sim, best_k, best_x)
end

"""
    nearest_neighbor(u::AbstractHV, collection[, k::Int]; kwargs...)

Returns the element of `collection` that is most similar to `u`.

Function outputs `(τ, i, xi)` with `τ` the highest similarity value,
`i` the index (or key if `collection` is an `AbstractDict`) of the closest
neighbor and `xi` the closest vector. `kwargs` are forwarded to [`similarity`](@ref).

If a number `k` is given, the `k` closest neighbors are returned as a sorted
list of `(τ, i)`.
"""
function nearest_neighbor(u::AbstractHV, collection, k::Int; kwargs...)
    sims = [
        (similarity(u, xi; kwargs...), i)
            for (i, xi) in enumerate(collection)
    ]
    return partialsort!(sims, 1:k; by = first, rev = true)
end

function nearest_neighbor(u::AbstractHV, collection::AbstractDict, k::Int; kwargs...)
    sims = [
        (similarity(u, xi; kwargs...), i)
            for (i, xi) in collection
    ]
    return partialsort!(sims, 1:k; by = first, rev = true)
end
