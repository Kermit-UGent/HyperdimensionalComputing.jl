"""
    multiset(vs::AbstractVector{<:T})::T where {T <: AbstractHV}

Multiset of input hypervectors, bundles all the input hypervectors together.

# Arguments
- `vs::AbstractVector{<:AbstractHV}`: Hypervectors

# Example
```julia-repl
julia> vs = BinaryHV.('a':'j'; D = 10)  # a hypervector for each character
10-element Vector{BinaryHV}:
 10-element BinaryHV with 5 true and 5 false
 10-element BinaryHV with 6 true and 4 false
 10-element BinaryHV with 3 true and 7 false
 10-element BinaryHV with 6 true and 4 false
 10-element BinaryHV with 3 true and 7 false
 10-element BinaryHV with 6 true and 4 false
 10-element BinaryHV with 4 true and 6 false
 10-element BinaryHV with 3 true and 7 false
 10-element BinaryHV with 5 true and 5 false
 10-element BinaryHV with 3 true and 7 false

julia> multiset(vs)
10-element BinaryHV with 3 true and 7 false:
 1
 0
 0
 0
 0
 0
 1
 1
 0
 0
```

# Extended help

This encoding is based on the following mathematical notation:

```math
\\bigoplus_{i=1}^{m} V_i
```

where \$V\$ is the hypervector collection, \$m\$ is the size of the hypervector collection,
\$i\$ is the position of the entry in the collection, and \$\\oplus\$ is the bundling operation.

# References

- [Torchhd documentation](https://torchhd.readthedocs.io/en/stable/generated/torchhd.multiset.html)

# See also

- [`multibind`](@ref): Multibind encoding, binding-variant of this encoder
"""
function multiset(vs::AbstractVector{<:T})::T where {T <: AbstractHV}
    return bundle(vs)
end

"""
    multibind(vs::AbstractVector{<:AbstractHV})

Binding of multiple hypervectors, binds all the input hypervectors together.

# Arguments
- `vs::AbstractVector{<:AbstractHV}`: Hypervectors

# Examples
```julia-repl
julia> vs = BinaryHV.('a':'j'; D = 10);  # a hypervector for each character

julia> multibind(vs)
10-element BinaryHV with 4 true and 6 false:
 1
 0
 0
 0
 0
 0
 1
 0
 1
 1
```

# Extended help

This encoding is based on the following mathematical notation:

```math
\\bigotimes_{i=1}^{m} V_i
```

where \$V\$ is the hypervector collection, \$m\$ is the size of the hypervector collection,
\$i\$ is the position of the entry in the collection, and \$\\otimes\$ is the binding operation.

# References

- [Torchhd documentation](https://torchhd.readthedocs.io/en/stable/generated/torchhd.multibind.html)

# See also

- [`multiset`](@ref): Multiset encoding, bundling-variant of this encoder
"""
function multibind(vs::AbstractVector{<:AbstractHV})
    return bind(vs)
end


"""
    bundlesequence(vs::AbstractVector{<:AbstractHV})

Bundling-based sequence. The first value is not permuted, the last value is permuted n-1 times.

# Arguments
- `vs::AbstractVector{<:AbstractHV}`: Hypervector sequence

# Examples
```julia-repl
julia> vs = BinaryHV.('a':'j'; D = 10);  # a hypervector for each character

julia> bundlesequence(vs)
10-element BinaryHV with 4 true and 6 false:
 0
 0
 0
 1
 1
 0
 1
 1
 0
 0
```

# Extended help

This encoding is based on the following mathematical notation:

```math
\\bigoplus_{i=1}^{m} \\rho(V_i, i-1)
```

where \$V\$ is the hypervector collection, \$m\$ is the size of the hypervector collection,
\$i\$ is the position of the entry in the collection, and \$\\oplus\$ and \$\\rho\$ are the
bundling and shift operations.

# References

- [Torchhd documentation](https://torchhd.readthedocs.io/en/stable/generated/torchhd.bundle_sequence.html)

# See also

- [`bindsequence`](@ref): Binding-sequence encoding, binding-variant of this encoder
"""
function bundlesequence(vs::AbstractVector{<:AbstractHV})
    isempty(vs) && throw(ArgumentError("sequence must be non-empty"))
    length(vs) == 1 && return copy(first(vs))
    return bundle(shift(hv, i - 1) for (i, hv) in enumerate(vs))
end

"""
    bindsequence(vs::AbstractVector{<:AbstractHV})

Binding-based sequence. The first value is not permuted, the last value is permuted n-1 times.

# Arguments
- `vs::AbstractVector{<:AbstractHV}`: Hypervector sequence

# Examples
```julia-repl
julia> vs = BinaryHV.('a':'j'; D = 10);  # a hypervector for each character

julia> bindsequence(vs)
10-element BinaryHV with 6 true and 4 false:
 1
 0
 0
 1
 1
 0
 0
 1
 1
 1
```

# Extended help

This encoding is based on the following mathematical notation:

```math
\\bigotimes_{i=1}^{m} \\rho(V_i, i-1)
```

where \$V\$ is the hypervector collection, \$m\$ is the size of the hypervector collection,
\$i\$ is the position of the entry in the collection, and \$\\otimes\$ and \$\\rho\$ are the
binding and shift operations.

# References

- [Torchhd documentation](https://torchhd.readthedocs.io/en/stable/generated/torchhd.bind_sequence.html)

# See also

- [`bundlesequence`](@ref): Bundle-sequence encoding, bundling-variant of this encoder
"""
function _bind_inplace!(acc::BitVector, src::BitVector, ::Type{<:Union{BinaryHV, BipolarHV}})
    acc .⊻= src
    return acc
end
function _bind_inplace!(acc::Vector, src::Vector, ::Type{<:Union{TernaryHV, RealHV, FHRR}})
    acc .*= src
    return acc
end
function _bind_inplace!(acc::Vector, src::Vector, ::Type{<:GradedHV})
    acc .= fuzzy_xor.(acc, src)
    return acc
end
function _bind_inplace!(acc::Vector, src::Vector, ::Type{<:GradedBipolarHV})
    acc .= fuzzy_xor_bipol.(acc, src)
    return acc
end

_wrap_bind_acc(acc, hv::HV) where {HV <: Union{BinaryHV, BipolarHV}} = HV(acc)
_wrap_bind_acc(acc, ::TernaryHV) = TernaryHV{eltype(acc)}(acc)
_wrap_bind_acc(acc, hv::RealHV) = RealHV(acc, hv.distr)
_wrap_bind_acc(acc, hv::GradedHV) = GradedHV(acc, hv.distr)
_wrap_bind_acc(acc, hv::GradedBipolarHV) = GradedBipolarHV(acc, hv.distr)
_wrap_bind_acc(acc, ::FHRR) = _fhrr_unchecked(acc)

function _bindsequence_with_scratch(vs::AbstractVector{<:AbstractHV}, scratch)
    hv1 = first(vs)
    HV = typeof(hv1)
    acc = copy(hv1.v)
    k = 0
    for hv in vs
        if k > 0
            circshift!(scratch, hv.v, k)
            _bind_inplace!(acc, scratch, HV)
        end
        k += 1
    end
    return _wrap_bind_acc(acc, hv1)
end

function bindsequence(vs::AbstractVector{<:AbstractHV})
    isempty(vs) && throw(ArgumentError("sequence must be non-empty"))
    length(vs) == 1 && return copy(first(vs))
    hv1 = first(vs)
    scratch = similar(hv1.v)
    return _bindsequence_with_scratch(vs, scratch)
end

"""
    hashtable(keys::T, values::T) where {T <: AbstractVector{<:AbstractHV}}

Hash table from keys-values hypervector pairs. Keys and values must be the same length in order
to encode as hypervector.

# Arguments
- `keys::AbstractVector{<:AbstractHV}`: Keys hypervectors
- `values::AbstractVector{<:AbstractHV}`: Values hypervectors

# Example
```julia-repl
julia> ks = BinaryHV.([:name, :age, :city]; D = 10);  # key hypervectors

julia> vs = BinaryHV.(["Alice", "42", "Ghent"]; D = 10);  # value hypervectors

julia> hashtable(ks, vs)
10-element BinaryHV with 3 true and 7 false:
 0
 0
 0
 1
 1
 0
 0
 0
 1
 0
```

# Extended help

This encoding is based on the following mathematical notation:

```math
\\bigoplus_{i=1}^{m} K_i \\otimes V_i
```

where \$K\$ and \$V\$ are the key and value hypervector collections, \$m\$ is the size of the
hypervector collection, \$i\$ is the position of the entry in the collection, and \$\\otimes\$
and \$\\oplus\$ are the binding and bundling operations.

# References

- [Torchhd documentation](https://torchhd.readthedocs.io/en/stable/generated/torchhd.hash_table.html)
"""
function hashtable(keys::T, values::T) where {T <: AbstractVector{<:AbstractHV}}
    length(keys) == length(values) ||
        throw(DimensionMismatch("Number of keys and values must be equal"))
    return bundle(bind(k, v) for (k, v) in zip(keys, values))
end

"""
    crossproduct(U::T, V::T) where {T <: AbstractVector{<:AbstractHV}}

Cross product between two sets of hypervectors.


# Arguments
- `U::AbstractVector{<:AbstractHV}`: Hypervectors
- `V::AbstractVector{<:AbstractHV}`: Hypervectors

# Examples
```julia-repl
julia> us = BinaryHV.('a':'e'; D = 10);

julia> vs = BinaryHV.('v':'z'; D = 10);

julia> crossproduct(us, vs)
10-element BinaryHV with 5 true and 5 false:
 0
 1
 0
 1
 0
 0
 1
 1
 1
 0
```

# Extended help

This encoding strategy first creates a multiset from both input hypervector sets,
which are then bound together to generate all cross products, i.e.

```math
U_1 \\times V_1 + U_1 \\times V_2 + ... + U_1 \\times V_m + ... + U_n \\times V_m
```

This encoding is based on the following formula:

```math
\\bigoplus_{i=1}^{m} U_i \\ \\otimes \\ \\bigoplus_{i=1}^{n} V_i
```

where \$U\$ and \$V\$ are collections of hypervectors, \$m\$ and \$n\$ are the sizes of the U and V collections,
\$i\$ is the position in the hypervector collection, and \$\\oplus\$ and \$\\otimes\$ are the bundling
and binding operations.

# References

- [Torchhd documentation](https://torchhd.readthedocs.io/en/stable/generated/torchhd.cross_product.html)
"""
function crossproduct(U::T, V::T) where {T <: AbstractVector{<:AbstractHV}}
    # TODO: This should be bundled without normalizing
    return bind(multiset(U), multiset(V))
end

"""
    ngrams(vs::AbstractVector{<:AbstractHV}, n::Int = 3)

Creates a hypervector with the _n_-gram statistics of the input.

# Arguments
- `vs::AbstractVector{<:AbstractHV}`: Hypervector collection
- `n::Int = 3`: _n_-gram size

# Examples
```julia-repl
julia> vs = BinaryHV.('a':'j'; D = 10);  # a hypervector for each character

julia> ngrams(vs)
10-element BinaryHV with 5 true and 5 false:
 1
 0
 0
 1
 0
 1
 0
 0
 1
 1
```

# Extended help

This encoding is defined by the following mathematical notation:

```math
\\bigoplus_{i=1}^{m-n+1}\\bigotimes_{j=0}^{n-1}\\rho^{j}(V_{i+j})
```

where \$V\$ is the collection of hypervectors, \$m\$ is the number of hypervectors in the
collection \$V\$, \$n\$ is the window size, \$i\$ is the position in the sequence, \$j\$ is the
offset within the _n_-gram, and \$\\oplus\$, \$\\otimes\$ and \$\\rho\$ are the bundling, binding
and shift operations.

!!! note
    - For `n = 1` this is equivalent to [`multiset`](@ref)
    - For `n = m` this is equivalent to [`bindsequence`](@ref)

# See also

- [`multiset`](@ref): Multiset encoding, equivalent to `ngrams(vs, 1)`
- [`bindsequence`](@ref): Bind-sequence encoding, equivalent to `ngrams(vs, length(vs))`

# References

- [Torchhd documentation](https://torchhd.readthedocs.io/en/stable/generated/torchhd.ngrams.html)
"""
function ngrams(vs::AbstractVector{<:AbstractHV}, n::Int = 3)
    l = length(vs)
    1 ≤ n ≤ l || throw(ArgumentError("`n` must satisfy 1 ≤ n ≤ $l, got $n"))
    n == 1 && return multiset(vs)
    scratch = similar(first(vs).v)
    lo = firstindex(vs)
    hi = lastindex(vs) - n + 1
    return bundle(
        _bindsequence_with_scratch(@view(vs[f:(f + n - 1)]), scratch) for f in lo:hi
    )
end

"""
    graph(source::T, target::T; directed::Bool = false)

Graph for `source`-`target` pairs. Can be directed or undirected.

# Arguments
- `source::AbstractVector{<:AbstractHV}`: Set of source node hypervectors
- `target::AbstractVector{<:AbstractHV}`: Set of target node hypervectors
- `directed::Bool = false`: Whether the graph is directed or not

# Example

```julia-repl
julia> V = [BinaryHV(i; D = 10) for i in 1:7];

julia> E = [1 2; 1 3; 1 4; 2 3; 2 4; 3 4; 4 5; 5 6; 6 7]; # Lollipop graph

julia> graph(V[E[:, 1]], V[E[:, 2]])
10-element BinaryHV with 7 true and 3 false:
 1
 1
 0
 1
 1
 1
 0
 0
 1
 1
```

# Extended help

This encoding is based on the following mathematical notation:

*Undirected graphs*
```math
\\bigoplus_{i=1}^{E} V_i \\otimes V_j
```

*Directed graphs*
```math
\\bigoplus_{i=1}^{E} V_i \\otimes \\rho(V_j)
```

where \$V\$ is the node hypervector, \$i\$ and \$j\$ refer to the source and target nodes,
\$E\$ is the set of edges between nodes in the graph, and \$\\otimes\$,
\$\\oplus\$ and \$\\rho\$ are the binding, bundling and shift operations.

# See also

- [`hashtable`](@ref): Hash table encoding, underlying encoding strategy of this encoder.

# References

- [Torchhd documentation](https://torchhd.readthedocs.io/en/stable/generated/torchhd.graph.html)

"""
function graph(source::T, target::T; directed::Bool = false) where {T <: AbstractVector{<:AbstractHV}}
    length(source) == length(target) ||
        throw(DimensionMismatch("`source` and `target` must be the same length"))
    return directed ? hashtable(source, shift.(target, 1)) : hashtable(source, target)
end
