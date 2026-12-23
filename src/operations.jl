#=
operations.jl; This file implements operations that can be done on hypervectors to enable them to encode text-based data.
=#

#=

| Operation            | symbol | remark                                                                                                          |
| -------------------- | ------ | --------------------------------------------------------------------------------------------------------------- |
| Bundling/aggregating | `+`    | combines the information of two vectors into a new vector similar to both                                       |
| Binding              | `*`    | mapping, combines the two vectors in something different from both, preserves distance, distributes of bundling |
| Shifting             | `ρ`    | Permutation (in practice cyclic shifting), distributes over addition, conserves distance                        |
=#

"""
    grad2bipol(x::Number)

Maps a graded number in [0, 1] to the [-1, 1] interval.
"""
grad2bipol(x::Real) = 2x - one(x)


"""
bipol2grad(x::Number)

Maps a bipolar number in [-1, 1] to the [0, 1] interval.
"""
bipol2grad(x::Real) = (x + one(x)) / 2

three_pi(x, y) = abs(x - y) == 1 ? zero(x) : x * y / (x * y + (one(x) - x) * (one(y) - y))
fuzzy_xor(x, y) = (one(x) - x) * y + x * (one(y) - y)

three_pi_bipol(x, y) = grad2bipol(three_pi(bipol2grad(x), bipol2grad(y)))
fuzzy_xor_bipol(x, y) = -(x * y) + zero(x)

# BUNDLE
# ------

# binary and bipolar: use majority
#
# When an even number of hypervectors is bundled, positions with an equal number
# of votes for each state are ties that have to be resolved. To keep bundling
# deterministic (identical inputs always yield the same result) while avoiding
# the positional bias a fixed per-index rule would introduce, ties are broken
# with a local RNG seeded from the aggregated votes `r`, which depends on every
# input hypervector. Pass `rng` to override the seed (e.g. reproducible draws
# from a caller-controlled stream), or `rng = Random.default_rng()` to recover
# the previous, non-deterministic behaviour.
@inline function _ensure_same_hv(::Type{HV}, hv) where {HV <: AbstractHV}
    hv isa HV || throw(
        ArgumentError("cannot bundle hypervectors of different types: expected $HV, got $(typeof(hv))")
    )
    return nothing
end

function bundle(::V, hdvs, r; rng::Union{Nothing, AbstractRNG} = nothing) where {V <: Union{BinaryHV, BipolarHV}}
    m = 0
    for hv in hdvs
        _ensure_same_hv(V, hv)
        r .+= hv.v
        m += 1
    end
    if iseven(m)  # break ties
        tie_rng = isnothing(rng) ? Xoshiro(hash(r)) : rng
        r .+= bitrand(tie_rng, length(r))
    end
    out = BitVector(undef, length(r)) # #76: allocate BitVector directly
    out .= r .> m / 2
    return V(out)
end

# ternary: accumulate in Int to prevent overflow on narrow element types (e.g. Int8),
# no normalization by default
function bundle(
        ::TernaryHV{T}, hdvs, r;
        normalize = false
    ) where {T}
    for hv in hdvs
        _ensure_same_hv(TernaryHV{T}, hv)
        r .+= hv.v
    end
    normalize && return TernaryHV{T}(clamp!(r, -1, 1))
    return all(x -> typemin(T) ≤ x ≤ typemax(T), r) ? TernaryHV{T}(r) : TernaryHV{eltype(r)}(r)
end

# realhv: just add + rescale with sqrt m
function bundle(hv1::HV, hdvs, r) where {HV <: RealHV}
    m = 0
    for hv in hdvs
        _ensure_same_hv(HV, hv)
        r .+= hv.v
        m += 1
    end
    r ./= sqrt(m)
    return RealHV(r, hv1.distr)
end

function bundle(hv1::HV, hdvs, r) where {HV <: GradedHV}
    for hv in hdvs
        _ensure_same_hv(HV, hv)
        r .= three_pi.(r, hv.v)
    end
    return GradedHV(r, hv1.distr)
end

function bundle(hv1::HV, hdvs, r) where {HV <: GradedBipolarHV}
    for hv in hdvs
        _ensure_same_hv(HV, hv)
        r .= three_pi_bipol.(r, hv.v)
    end
    return GradedBipolarHV(r, hv1.distr)
end

function bundle(::HV, hdvs, r) where {HV <: FHRR}
    for hv in hdvs
        _ensure_same_hv(HV, hv)
        r .+= hv.v
    end
    r .= _unit_phasor.(r)
    return _fhrr_unchecked(r)
end

"""
    bundle(hvs; kwargs...)

Bundle (superpose) a collection of hypervectors into a single hypervector that is
similar to every input. Overloaded as the `+` operator.

The aggregation rule depends on the hypervector type: majority vote with
deterministic tie-breaking ([`BinaryHV`](@ref), [`BipolarHV`](@ref)), elementwise
addition ([`TernaryHV`](@ref), [`RealHV`](@ref)), fuzzy aggregation
([`GradedHV`](@ref), [`GradedBipolarHV`](@ref)) or phasor addition ([`FHRR`](@ref)).

!!! warning "Bundling is m-way, not pairwise"
    `bundle` combines **all** its inputs in one go, and for most types the result depends
    on how many there are -- a majority vote over `m` inputs, a `1/√m` rescaling, a
    renormalization. Bundling is therefore *not* associative for [`BinaryHV`](@ref),
    [`BipolarHV`](@ref), [`RealHV`](@ref) and [`FHRR`](@ref) (it is for
    [`TernaryHV`](@ref) and the graded types, whose rules happen to be associative).

    Three spellings do the right thing, because each reaches `bundle` with every input at
    once: `bundle(hvs)`, `sum(hvs)`, and chained `x + y + z` (Julia parses a chain of `+`
    as a single variadic call).

    Folding pairwise does **not**: `(x + y) + z`, `reduce(+, hvs)` and `foldl(+, hvs)`
    bundle a bundle. The result is heavily biased towards the last inputs and loses the
    defining property that a bundle is equally similar to each of its parts.

# See also

[`bind`](@ref), [`similarity`](@ref)
"""
function bundle(hdvs; kwargs...)
    hv = first(hdvs)
    r = empty_vector(hv)
    return bundle(hv, hdvs, r; kwargs...)
end

Base.:+(u::AbstractHV) = copy(u)
Base.:+(u::HV, v::HV, vs::HV...) where {HV <: AbstractHV} = bundle((u, v, vs...))

# `sum` on a collection of hypervectors means bundling them, all at once. Without this
# method Base would fold pairwise with `+`, which bundles a bundle and biases the result
# towards the last elements (see the warning on `bundle`).
Base.sum(hvs::AbstractArray{<:AbstractHV}) = bundle(hvs)
Base.sum(hvs::Tuple{Vararg{AbstractHV}}) = bundle(hvs)

# BINDING
# -------
"""
    bind(hv1, hv2)
    bind(hvs::AbstractVector{<:AbstractHV})

Bind (associate) hypervectors into a single hypervector that is dissimilar to its
inputs while preserving distances. Overloaded as the `*` operator and inverted by
[`unbind`](@ref) (`/`) — except for [`RealHV`](@ref), whose binding is not exactly
invertible.

The binding rule depends on the hypervector type: XOR of the stored bits, which is
self-inverse ([`BinaryHV`](@ref), [`BipolarHV`](@ref)), elementwise multiplication
([`TernaryHV`](@ref), [`RealHV`](@ref)), fuzzy XOR ([`GradedHV`](@ref),
[`GradedBipolarHV`](@ref)) or complex multiplication ([`FHRR`](@ref)).

# See also

[`bundle`](@ref), [`unbind`](@ref), [`similarity`](@ref)
"""
Base.bind(hv1::HV, hv2::HV) where {HV <: AbstractHV} = HV(hv1.v .* hv2.v)  # default
Base.bind(hv1::BinaryHV, hv2::BinaryHV) = BinaryHV(hv1.v .⊻ hv2.v)
Base.bind(hv1::BipolarHV, hv2::BipolarHV) = BipolarHV(hv1.v .⊻ hv2.v)
Base.bind(hv1::TernaryHV{T}, hv2::TernaryHV{T}) where {T} = TernaryHV{T}(hv1.v .* hv2.v)  # inner: operands may hold accumulated counts
Base.bind(hv1::HV, hv2::HV) where {HV <: RealHV} = RealHV(hv1.v .* hv2.v, hv1.distr)
Base.bind(hv1::HV, hv2::HV) where {HV <: GradedHV} = GradedHV(fuzzy_xor.(hv1.v, hv2.v), hv1.distr)
Base.bind(hv1::HV, hv2::HV) where {HV <: GradedBipolarHV} = GradedBipolarHV(fuzzy_xor_bipol.(hv1.v, hv2.v), hv1.distr)
Base.bind(hv1::HV, hv2::HV) where {HV <: FHRR} = _fhrr_unchecked(hv1.v .* hv2.v)
Base.:*(hv1::HV, hv2::HV) where {HV <: AbstractHV} = bind(hv1, hv2)
Base.bind(hvs::AbstractVector{<:AbstractHV}) = prod(hvs)
Base.bind(hvs::Tuple{Vararg{AbstractHV}}) = prod(hvs)


"""
    unbind(hv1, hv2)

Unbind `hv2` from `hv1`, inverting [`bind`](@ref): `unbind(bind(x, y), y)` recovers
`x`. Overloaded as the `/` operator.

For the XOR- and multiplication-based types ([`BinaryHV`](@ref), [`BipolarHV`](@ref),
[`TernaryHV`](@ref)) binding is self-inverse, so `unbind` is simply `bind`; the same
fallback gives approximate fuzzy unbinding for [`GradedHV`](@ref) and
[`GradedBipolarHV`](@ref). [`FHRR`](@ref) unbinds exactly via elementwise complex
division.

!!! warning
    Real-valued MAP binding is not exactly invertible, so `unbind` **throws** for
    [`RealHV`](@ref). Recover bound information with [`similarity`](@ref) against
    candidate hypervectors, or use [`FHRR`](@ref) or [`BipolarHV`](@ref) if you
    need exact unbinding.

# See also

[`bind`](@ref), [`bundle`](@ref), [`similarity`](@ref)
"""
unbind(hv1::HV, hv2::HV) where {HV <: AbstractHV} = bind(hv1, hv2)
unbind(hv1::HV, hv2::HV) where {HV <: FHRR} = _fhrr_unchecked(hv1.v .* conj.(hv2.v))
unbind(::HV, ::HV) where {HV <: RealHV} = throw(
    ArgumentError(
        "real-valued MAP binding is not exactly invertible; recover bound " *
            "information with `similarity` against candidate hypervectors, or use " *
            "`FHRR` or `BipolarHV` if you need exact unbinding"
    )
)
Base.:/(hv1::HV, hv2::HV) where {HV <: AbstractHV} = unbind(hv1, hv2)


# SHIFTING
# --------

# Shifting / Permutation
"""
    shift!(hv::AbstractHV, k::Int)

Permutes hypervector in-place by a specified number of shifts.

This operations is used to assign an order to hypervectors.

## Extended help

- For `k == 0`, this is no-op; it returns the input hypervector as is.
"""
shift!(hv::AbstractHV, k = 1) = (iszero(k) || circshift!(hv.v, k); hv)


"""
    shift(hv::AbstractHV, k::Int)

Permutes hypervector by a specified number of shifts. 

This operations is used to assign an order to hypervectors.
"""
shift(hv::AbstractHV, k = 1) = iszero(k) ? hv : shift!(copy(hv), k)
shift(hv::TernaryHV{T}, k = 1) where {T} = iszero(k) ? hv : TernaryHV{T}(circshift(hv.v, k))
shift(hv::RealHV, k = 1) = iszero(k) ? hv : RealHV(circshift(hv.v, k), hv.distr)
shift(hv::GradedHV, k = 1) = iszero(k) ? hv : GradedHV(circshift(hv.v, k), hv.distr)
shift(hv::GradedBipolarHV, k = 1) = iszero(k) ? hv : GradedBipolarHV(circshift(hv.v, k), hv.distr)
shift(hv::FHRR, k = 1) = iszero(k) ? hv : _fhrr_unchecked(circshift(hv.v, k))

function shift!(hv::V, k = 1) where {V <: Union{BinaryHV, BipolarHV}}
    iszero(k) && return hv
    v = similar(hv.v)  # empty bitvector
    hv.v .= circshift!(v, hv.v, k)
    return hv
end

function shift(hv::V, k = 1) where {V <: Union{BinaryHV, BipolarHV}}
    iszero(k) && return hv
    v = similar(hv.v)  # empty bitvector
    return V(circshift!(v, hv.v, k))
end

"""
    ρ(hv::AbstractHV, k::Int = 1)

Alias of [`shift`](@ref).
"""
ρ(hv::AbstractHV, k = 1) = shift(hv, k)

"""
    ρ!(hv::AbstractHV, k::Int = 1)

Alias of [`shift!`](@ref).
"""
ρ!(hv::AbstractHV, k = 1) = shift!(hv, k)


# Comparison
# Hypervectors of DIFFERENT types are never equal, even when their element
# values coincide numerically (`true == 1` would otherwise make an all-true
# BinaryHV equal an all-+1 BipolarHV, whose stored bits are the exact
# opposite). Within one type, equality compares storage — a bijection to the
# elements for every type — and TernaryHV{Int8} == TernaryHV{Int64} etc. still
# compare by value via the family methods. Comparisons against plain
# AbstractVectors keep Base's elementwise semantics, and hashing stays on the
# AbstractArray element-based fallback so that `isequal(hv, v::Vector)` implies
# equal hashes (a type-salted hash would break that contract).
Base.:(==)(::AbstractHV, ::AbstractHV) = false
Base.isequal(::AbstractHV, ::AbstractHV) = false
Base.:(==)(u::HV, v::HV) where {HV <: AbstractHV} = u.v == v.v
Base.isequal(u::HV, v::HV) where {HV <: AbstractHV} = isequal(u.v, v.v)
for T in (:TernaryHV, :RealHV, :GradedHV, :GradedBipolarHV, :FHRR)
    @eval Base.:(==)(u::$T, v::$T) = u.v == v.v
    @eval Base.isequal(u::$T, v::$T) = isequal(u.v, v.v)
end

"""
    Base.isapprox(u::AbstractHV, v::AbstractHV, atol=length(u)/100, ptol=0.01)

Measures when two hypervectors are similar (have more elements in common than expected
by chance).

One can specify either:
- `atol=N/100` number of matches more than due to chance needed for being assumed similar
- `ptol=0.01` threshold for seeing that many matches due to chance
"""
function Base.isapprox(u::T, v::T; atol = length(u) / 100, ptol = 0.01) where {T <: Union{BinaryHV, BipolarHV}}
    length(u) == length(v) || throw(DimensionMismatch("Vectors have to be of equal length"))
    N = length(u)
    missmatches = sum(ui != vi for (ui, vi) in zip(u, v))
    matches = N - missmatches
    # probability of seeing fewer mismatches due to chance
    pval = cdf(Binomial(N, 0.5), missmatches)
    return pval < ptol || matches - N / 2 > atol
end

"""
    Base.isapprox(u::AbstractHV, v::AbstractHV; ptol = 1e-10, N_bootstrap = 500)

Measures when two hypervectors are similar (have more elements in common than expected
by chance) using the L1 distance. Uses a bootstrap to construct a null distribution.

One can specify either:
- `ptol = 1e-10`: threshold for seeing that small a distance due to chance
- `N_bootstrap = 500`: number of samples for bootstrapping
"""
function Base.isapprox(u::T, v::T; ptol = 1.0e-10, N_bootstrap = 500) where {T <: AbstractHV}
    length(u) == length(v) || throw(DimensionMismatch("Vectors have to be of equal length"))
    N = length(u)
    # bootstrap to find the zero distr
    B = [abs(rand(u) - rand(v)) for _ in 1:N_bootstrap]
    Bmean = N * mean(B)
    Bstd = sqrt(N) * std(B)
    # L1 distance
    d = sum(abs(ui - vi) for (ui, vi) in zip(u, v))
    if iszero(Bstd)
        return d < Bmean
    end
    # probability of seeing fewer mismatches due to chance
    pval = cdf(Normal(Bmean, Bstd), d)
    return pval < ptol
end


# Perturbation
function randbv(n::Int, m::Int; rng::AbstractRNG = Random.default_rng())
    v = falses(n)
    v[1:m] .= true
    return shuffle!(rng, v)
end

function randbv(n::Int, p::Number; rng::AbstractRNG = Random.default_rng())
    0 ≤ p ≤ 1 || throw(DomainError(p, "p should be a valid probability in [0, 1]"))
    return randbv(n, round(Int, p * n); rng = rng)
end

function randbv(n::Int, I; rng::AbstractRNG = Random.default_rng())
    v = falses(n)
    v[I] .= true
    return v
end

function perturbate!(::Type{HVByteVec}, hv::HV, I, dist = eldist(hv); rng::AbstractRNG = Random.default_rng()) where {HV <: AbstractHV}
    hv.v[I] .= rand(rng, dist, length(I))
    return hv
end

function perturbate!(::Type{HVByteVec}, hv::HV, M::BitVector, dist = eldist(hv); rng::AbstractRNG = Random.default_rng()) where {HV <: AbstractHV}
    hv.v[M] .= rand(rng, dist, sum(M))
    return hv
end

function perturbate!(::Type{HVByteVec}, hv::HV, p::Number, args...; rng::AbstractRNG = Random.default_rng()) where {HV <: AbstractHV}
    return perturbate!(hv, randbv(length(hv), p; rng = rng), args...; rng = rng)
end

# FHRR elements live on the complex unit circle, so perturbation resamples the
# phase at the selected positions instead of drawing from `eldist` (which would
# produce invalid, non-unit-modulus elements).
function perturbate!(::Type{HVByteVec}, hv::FHRR{Complex{R}}, I::AbstractVector{<:Integer}; rng::AbstractRNG = Random.default_rng()) where {R}
    hv.v[I] .= cis.(R(2π) .* rand(rng, R, length(I)))
    return hv
end

function perturbate!(::Type{HVByteVec}, hv::FHRR{Complex{R}}, M::BitVector; rng::AbstractRNG = Random.default_rng()) where {R}
    hv.v[M] .= cis.(R(2π) .* rand(rng, R, sum(M)))
    return hv
end

function perturbate!(::Type{HVBitVec}, hv::AbstractHV, binargs; rng::AbstractRNG = Random.default_rng())
    n = length(hv)
    M = randbv(n, binargs; rng = rng)
    hv.v .⊻= M
    return hv
end

"""
    perturbate!(hv::AbstractHV, n::Int; rng = Random.default_rng())
    perturbate!(hv::AbstractHV, p::Real; rng = Random.default_rng())
    perturbate!(hv::AbstractHV, I; rng = Random.default_rng())

Perturbate `hv` in-place by flipping or resampling `n` random positions, a fraction
`p ∈ [0, 1]` of positions, or the indices/mask `I`.

Refer to [`perturbate`](@ref) for example use cases.
"""
perturbate!(hv, args...; rng::AbstractRNG = Random.default_rng()) = perturbate!(vectype(hv), hv, args...; rng = rng)

"""
    perturbate(hv::AbstractHV, n::Int; rng = Random.default_rng())
    perturbate(hv::AbstractHV, p::Real; rng = Random.default_rng())
    perturbate(hv::AbstractHV, I; rng = Random.default_rng())

Return a copy of `hv` perturbated by flipping or resampling `n` random positions,
a fraction `p ∈ [0, 1]` of positions, or the indices/mask `I`.

# Examples

```julia-repl
julia> v = BinaryHV(ones(10))
10-element BinaryHV with 10 true and 0 false:
 1
 1
 1
 1
 1
 1
 1
 1
 1
 1

julia> perturbate(v, 1)
10-element BinaryHV with 9 true and 1 false:
 1
 1
 1
 1
 1
 0
 1
 1
 1
 1

julia> perturbate(v, 0.5)
10-element BinaryHV with 5 true and 5 false:
 0
 1
 1
 0
 1
 0
 0
 1
 0
 1

julia> perturbate(v, [1,2,3])
10-element BinaryHV with 7 true and 3 false:
 0
 0
 0
 1
 1
 1
 1
 1
 1
 1
```
"""
perturbate(hv::AbstractHV, args...; rng::AbstractRNG = Random.default_rng(), kwargs...) = perturbate!(copy(hv), args...; rng = rng, kwargs...)

# OTHER
# -----
"""
    ^(hv::FHRR, x::Real)
    ^(hv::FHRR, x::Number)

Raise every phasor element of an [`FHRR`](@ref) hypervector to the power `x`.
For real `x`, this scales each element's phase by `x` while staying on the complex
unit circle, enabling fractional-power encoding of continuous values.
"""
Base.:^(hv::FHRR, x::Real) = _fhrr_unchecked(cis.(real(eltype(hv))(x) .* atan.(imag.(hv.v), real.(hv.v))))
Base.:^(hv::FHRR, x::Number) = FHRR(hv.v .^ x)
