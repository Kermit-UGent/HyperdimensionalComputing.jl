"""
    multiset(vs::AbstractVector{<:T})::T where {T <: AbstractHV}

Bundle all input hypervectors together, representing them as an unordered set.
Returns a single hypervector of the same type as the inputs, similar to each of
them.

Order does not matter, since bundling is commutative. For an order-sensitive
variant, see [`bundlesequence`](@ref).

# Arguments
- `vs::AbstractVector{<:AbstractHV}`: Hypervectors

# Examples
```jldoctest
julia> vs = [BinaryHV(; D = 10, seed = i) for i in 1:5];

julia> multiset(vs)
10-element BinaryHV with 4 true and 6 false:
 0
 0
 0
 1
 0
 1
 0
 1
 1
 0
```

The multiset stays similar to every member, and ignores their order:

```jldoctest
julia> vs = [BinaryHV(; D = 10_000, seed = i) for i in 1:5];

julia> all(similarity(multiset(vs), v) > chancesimilarity(BinaryHV) for v in vs)
true

julia> multiset(vs) == multiset(reverse(vs))
true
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

Bind all input hypervectors together. Returns a single hypervector of the same
type as the inputs, quasi-orthogonal to each of them.

Order does not matter, since binding is commutative. For an order-sensitive
variant, see [`bindsequence`](@ref).

# Arguments
- `vs::AbstractVector{<:AbstractHV}`: Hypervectors

# Examples
```jldoctest
julia> vs = [BinaryHV(; D = 10, seed = i) for i in 1:5];

julia> multibind(vs)
10-element BinaryHV with 6 true and 4 false:
 1
 1
 1
 0
 1
 1
 0
 0
 0
 1
```

For the self-inverse types, unbinding the rest recovers the remaining input:

```jldoctest
julia> vs = [BinaryHV(; D = 10_000, seed = i) for i in 1:5];

julia> multibind(vs) / multibind(vs[2:end]) == vs[1]
true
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

Encode an ordered sequence by bundling its shifted members. Returns a single
hypervector of the same type as the inputs.

Entry `i` is shifted `i - 1` times before bundling, so the first entry is not
permuted and the last is permuted `length(vs) - 1` times. The shifts make the
encoding order-sensitive, while bundling keeps the result similar to each shifted
member — unlike [`bindsequence`](@ref), which is quasi-orthogonal to them.

# Arguments
- `vs::AbstractVector{<:AbstractHV}`: Hypervector sequence

# Examples
```jldoctest
julia> vs = [BinaryHV(; D = 10, seed = i) for i in 1:5];

julia> bundlesequence(vs)
10-element BinaryHV with 4 true and 6 false:
 1
 1
 0
 0
 0
 0
 0
 1
 0
 1
```

Order matters, so reversing the sequence changes the encoding:

```jldoctest
julia> vs = [BinaryHV(; D = 10_000, seed = i) for i in 1:5];

julia> bundlesequence(vs) == bundlesequence(reverse(vs))
false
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
    @assert length(vs) > 1 "Can't bundle sequence of a single hypervector"
    return bundle([shift(hv, i - 1) for (i, hv) in enumerate(vs)])
end

"""
    bindsequence(vs::AbstractVector{<:AbstractHV})

Encode an ordered sequence by binding its shifted members. Returns a single
hypervector of the same type as the inputs.

Entry `i` is shifted `i - 1` times before binding, so the first entry is not
permuted and the last is permuted `length(vs) - 1` times. The shifts make the
encoding order-sensitive. The result is quasi-orthogonal to every input, unlike
[`bundlesequence`](@ref), which stays similar to them.

# Arguments
- `vs::AbstractVector{<:AbstractHV}`: Hypervector sequence

# Examples
```jldoctest
julia> vs = [BinaryHV(; D = 10, seed = i) for i in 1:5];

julia> bindsequence(vs)
10-element BinaryHV with 6 true and 4 false:
 1
 1
 0
 0
 1
 1
 1
 0
 0
 1
```

Order matters, so reversing the sequence changes the encoding:

```jldoctest
julia> vs = [BinaryHV(; D = 10_000, seed = i) for i in 1:5];

julia> bindsequence(vs) == bindsequence(reverse(vs))
false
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
function bindsequence(vs::AbstractVector{<:AbstractHV})
    @assert length(vs) > 1 "Can't bind sequence of a single hypervector"
    return bind([shift(hv, i - 1) for (i, hv) in enumerate(vs)])
end

"""
    hashtable(keys::T, values::T) where {T <: AbstractVector{<:AbstractHV}}

Encode key-value hypervector pairs as a single hypervector of the same type as
the inputs. `keys` and `values` must have equal length.

Each pair is bound together and the pairs are bundled. Unbinding the result by a
key recovers a noisy copy of its value, which [`nearest_neighbor`](@ref) can then
clean up against the known values.

# Arguments
- `keys::AbstractVector{<:AbstractHV}`: Key hypervectors
- `values::AbstractVector{<:AbstractHV}`: Value hypervectors

# Examples
```jldoctest
julia> ks = [BinaryHV(; D = 10, seed = i) for i in 1:3];

julia> vs = [BinaryHV(; D = 10, seed = 10i) for i in 1:3];

julia> hashtable(ks, vs)
10-element BinaryHV with 4 true and 6 false:
 1
 0
 0
 1
 1
 0
 0
 0
 0
 1
```

Unbind by a key to look its value back up:

```jldoctest
julia> ks = [BinaryHV(; D = 10_000, seed = i) for i in 1:3];

julia> vs = [BinaryHV(; D = 10_000, seed = 10i) for i in 1:3];

julia> h = hashtable(ks, vs);

julia> nearest_neighbor(h / ks[2], vs)[2]   # recovers the second value
2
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
    @assert length(keys) == length(values) "Number of keys and values aren't equal"
    return bundle(map(prod, zip(keys, values)))
end

"""
    crossproduct(U::T, V::T) where {T <: AbstractVector{<:AbstractHV}}

Encode the cross product of two sets of hypervectors. Returns a single hypervector
of the same type as the inputs.

Each set is bundled into a multiset and the two multisets are bound. Because
binding distributes over bundling, the result represents every pair `(U_i, V_j)`
at once.

# Arguments
- `U::AbstractVector{<:AbstractHV}`: Hypervectors
- `V::AbstractVector{<:AbstractHV}`: Hypervectors

# Examples
```jldoctest
julia> us = [BinaryHV(; D = 10, seed = i) for i in 1:3];

julia> vs = [BinaryHV(; D = 10, seed = 100i) for i in 1:3];

julia> crossproduct(us, vs)
10-element BinaryHV with 7 true and 3 false:
 0
 1
 1
 1
 1
 1
 0
 0
 1
 1
```

The cross product is the binding of the two multisets:

```jldoctest
julia> us = [BinaryHV(; D = 10_000, seed = i) for i in 1:3];

julia> vs = [BinaryHV(; D = 10_000, seed = 100i) for i in 1:3];

julia> crossproduct(us, vs) == bind(multiset(us), multiset(vs))
true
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

Encode the _n_-gram statistics of a hypervector sequence. Returns a single
hypervector of the same type as the inputs.

Each of the `m - n + 1` sliding windows of width `n` is encoded as an ordered
sequence with [`bindsequence`](@ref), and the windows are then bundled. The
result captures which local patterns occur without recording where they occur,
which is what makes it useful for text and biological sequences.

# Arguments
- `vs::AbstractVector{<:AbstractHV}`: Hypervector collection
- `n::Int = 3`: _n_-gram size, `1 ≤ n ≤ length(vs)`

# Examples
```jldoctest
julia> vs = [BinaryHV(; D = 10, seed = i) for i in 1:5];

julia> ngrams(vs, 3)
10-element BinaryHV with 7 true and 3 false:
 1
 0
 1
 1
 1
 1
 1
 0
 1
 0
```

Equivalently, bundle the bind-sequence of every window:

```jldoctest
julia> vs = [BinaryHV(; D = 10_000, seed = i) for i in 1:5];

julia> ngrams(vs, 3) == multiset([bindsequence(vs[i:(i + 2)]) for i in 1:3])
true
```

# Extended help

This encoding is defined by the following mathematical notation:

```math
\\bigoplus_{i=1}^{m-n+1}\\bigotimes_{j=1}^{n}\\rho^{j-1}(V_{i+j-1})
```

where \$V\$ is the collection of hypervectors, \$m\$ is the number of hypervectors in the
collection \$V\$, \$n\$ is the window size, \$i\$ is the position in the sequence, \$j\$ is the
position in the _n_-gram, and \$\\oplus\$, \$\\otimes\$ and \$\\rho\$ are the bundling, binding
and shift operations.

!!! note
    - For `n = 1` use `multiset()` instead
    - For `n = m` use `bindsequence()` instead

# See also

- [`multiset`](@ref): Multiset encoding, equivalent to `ngrams(vs, 1)`
- [`bindsequence`](@ref): Bind-sequence encoding, equivalent to `ngrams(vs, length(vs))`

# References

- [Torchhd documentation](https://torchhd.readthedocs.io/en/stable/generated/torchhd.ngrams.html)
"""
function ngrams(vs::AbstractVector{<:AbstractHV}, n::Int = 3)
    l = length(vs)
    p = l - n + 1
    @assert 1 <= n <= length(vs) "`n` must be 1 ≤ n ≤ $l"
    return map(
        s -> bindsequence(s),
        (vs[f:(f + (n - 1))] for f in 1:p)
    ) |> multiset
end

"""
    graph(source, target; directed::Bool = false)

Encode a graph given as `source`-`target` node hypervector pairs, one pair per edge.
Returns a single hypervector of the same type as the nodes.

Each edge is the binding of its two endpoints, and the graph is the bundle of its
edges. Binding is commutative, so an undirected edge is symmetric in its endpoints;
`directed = true` shifts the target first, breaking that symmetry so that the two
orientations of an edge encode differently.

# Arguments
- `source::AbstractVector{<:AbstractHV}`: Source node hypervectors, one per edge
- `target::AbstractVector{<:AbstractHV}`: Target node hypervectors, one per edge

# Keyword arguments
- `directed::Bool = false`: Whether the edges are directed

# Examples

```jldoctest
julia> V = [BinaryHV(; D = 10, seed = i) for i in 1:5];  # one hypervector per node

julia> graph(V[[1, 1, 2, 3]], V[[2, 3, 3, 4]])  # edges 1-2, 1-3, 2-3, 3-4
10-element BinaryHV with 3 true and 7 false:
 0
 0
 1
 0
 0
 0
 0
 1
 0
 1
```

Direction is encoded by shifting the target, so the two orientations differ:

```jldoctest
julia> V = [BinaryHV(; D = 10_000, seed = i) for i in 1:4];

julia> graph(V[1:2], V[3:4]) == graph(V[1:2], V[3:4]; directed = true)
false
```

# Extended help

This encoding is based on the following mathematical notation:

*Undirected graphs*
```math
\\bigoplus_{(i,j) \\in E} V_i \\otimes V_j
```

*Directed graphs*
```math
\\bigoplus_{(i,j) \\in E} V_i \\otimes \\rho(V_j)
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
    @assert length(source) == length(target) "`source` and `target` must be the same length"
    return hashtable(source, shift.(target, convert(Int, directed)))
end
