using LinearAlgebra: dot, norm
using OffsetArrays: OffsetVector
using Statistics: mean
using Test

@testset "inference" begin

    import HyperdimensionalComputing: sim_cos, sim_jacc, dist_hamming

    @testset "BinaryHV" begin
        x = BinaryHV([true, false, true, true])
        y = BinaryHV([false, false, false, true])

        @test similarity(x, y) ≈ 1 / 3 ≈ sim_jacc(x.v, y.v)
        @test similarity(x, y) == δ(x)(y)
        @test dist_hamming(x, y) == 2
        @test similarity(x, y; method = :hamming) == 0.5

        # issue #76: non-64-aligned length checks BitVector chunk tail bits
        a = BinaryHV(; D = 130, seed = 1)
        b = BinaryHV(; D = 130, seed = 2)
        @test similarity(a, b) ≈ dot(a.v, b.v) / sum(ai | bi for (ai, bi) in zip(a.v, b.v))
        @test dist_hamming(a, b) == count(a.v .!= b.v)
    end

    @testset "GradedHV" begin
        x = GradedHV([0.1, 0.4, 0.6, 0.8])
        y = GradedHV([0.9, 0.8, 0.1, 0.3])

        @test similarity(x, y) ≈ sim_jacc(x.v, y.v) ≈ dot(x.v, y.v) / sum(xi + yi - xi * yi for (xi, yi) in zip(x, y))
        @test similarity(x, y) == δ(x)(y)
    end

    @testset "BipolarHV" begin
        x = BipolarHV([1, -1, -1, -1])
        y = BipolarHV([-1, -1, 1, -1])

        xd = collect(x)
        yd = collect(y)

        @test similarity(x, y) ≈ sim_cos(x, y) ≈ dot(xd, yd) / norm(xd) / norm(yd)
        @test similarity(x, y) == δ(x)(y)
    end

    @testset "TernaryHV" begin
        x = TernaryHV([1, -1, -1, -0])
        y = TernaryHV([-1, -0, 1, -1])

        xd = collect(x)
        yd = collect(y)

        @test similarity(x, y) ≈ sim_cos(x.v, y.v) ≈ dot(xd, yd) / norm(xd) / norm(yd)
        @test similarity(x, y) == δ(x)(y)

        z = TernaryHV{Int8}(vcat(fill(Int8(1), 150), fill(Int8(-1), 150)))
        @test similarity(z, z) ≈ 1
        @test similarity(z.v, z.v; method = :cosine) ≈ 1
    end

    @testset "GradedBipolarHV" begin
        x = GradedBipolarHV([0.1, -0.4, 0.6, 0.8])
        y = GradedBipolarHV([0.9, 0.8, -0.1, -0.3])

        xd = collect(x)
        yd = collect(y)

        @test similarity(x, y) ≈ sim_cos(x.v, y.v) ≈ dot(xd, yd) / norm(xd) / norm(yd)
        @test similarity(x, y) == δ(x)(y)
    end

    @testset "RealHV" begin
        x = RealHV([0.1, -0.4, 0.6, 0.8])
        y = RealHV([0.9, 0.8, -0.1, -0.3])

        xd = collect(x)
        yd = collect(y)

        @test similarity(x, y) ≈ sim_cos(x.v, y.v) ≈ dot(xd, yd) / norm(xd) / norm(yd)
        @test similarity(x, y) == δ(x)(y)
    end

    @testset "δ alias" begin
        @test isconst(HyperdimensionalComputing, :δ)   # regression (TODO §1.7)
        @test δ === similarity
    end

    @testset "similarity metric traits" begin
        @test similaritymetric(BinaryHV) == :jaccard
        @test similaritymetric(GradedHV) == :jaccard
        for HV in [BipolarHV, TernaryHV, RealHV, GradedBipolarHV, FHRR]
            @test similaritymetric(HV) == :cosine
        end
        ## instance forms agree with the type forms
        @test similaritymetric(BinaryHV(; D = 10)) == :jaccard
        @test chancesimilarity(BinaryHV(; D = 10)) == chancesimilarity(BinaryHV)

        ## the documented baseline must match what unrelated hypervectors actually score
        for HV in [BinaryHV, BipolarHV, TernaryHV, RealHV, GradedHV, GradedBipolarHV, FHRR]
            measured = mean(similarity(HV(; D = 5_000), HV(; D = 5_000)) for _ in 1:50)
            @test isapprox(measured, chancesimilarity(HV); atol = 0.02)
        end

        ## FHRR's similarity really is cosine, as the docstring claims
        a, b = FHRR(; D = 1000), FHRR(; D = 1000)
        av, bv = collect(a), collect(b)
        @test similarity(a, b) ≈ real(dot(av, bv)) / (norm(av) * norm(bv))
    end

    @testset "Similarity matrix" begin
        for HV in (BinaryHV, BipolarHV, TernaryHV, RealHV, GradedHV, GradedBipolarHV, FHRR)
            hvs = [HV(; D = 100, seed = i) for i in 1:8]
            M = similarity(hvs)
            @test M isa Matrix{Float64}
            @test size(M) == (8, 8)
            @test M ≈ M'
            ref = [similarity(u, v) for u in hvs, v in hvs]
            @test M ≈ ref
            # OffsetVector works across both bit-chunk and BLAS paths
            @test similarity(OffsetVector(hvs, -3:4)) ≈ M
            # Explicit method kwarg bypasses default BLAS path
            M_ham = similarity(hvs; method = :hamming)
            @test M_ham ≈ [similarity(u, v; method = :hamming) for u in hvs, v in hvs]
        end

        # Issue #80: empty collections, zero-vector edge cases, length and type checks
        @test size(similarity(TernaryHV{Int}[])) == (0, 0)
        @test size(similarity(GradedHV[])) == (0, 0)
        @test size(similarity(FHRR{ComplexF64}[])) == (0, 0)

        z1 = TernaryHV(zeros(Int, 10))
        z2 = TernaryHV(zeros(Int, 10))
        nz = TernaryHV(ones(Int, 10))
        S_zero = similarity([z1, z2, nz])
        @test S_zero == [1.0 1.0 0.0; 1.0 1.0 0.0; 0.0 0.0 1.0]

        @test_throws DimensionMismatch similarity([TernaryHV(; D = 10), TernaryHV(; D = 20)])
        @test_throws ArgumentError similarity(TernaryHV[TernaryHV{Int8}(Int8[1, -1]), TernaryHV{Int64}([1, -1])])
    end

    @testset "NN" begin
        x = BinaryHV(trues(5))

        collection = [BinaryHV([i ≤ k for i in 1:5]) for k in 1:5]

        @test nearest_neighbor(x, collection)[2] == 5
        top2 = nearest_neighbor(x, collection, 2)
        @test Set(last.(top2)) == Set([4, 5])

        dict = Dict(zip("abcde", collection))
        @test nearest_neighbor(x, dict)[2] == 'e'
        top2 = nearest_neighbor(x, dict, 2)
        @test Set(last.(top2)) == Set("de")
    end

    # issue #76: similarity hot paths must not allocate
    @testset "zero-allocation similarity" begin
        check_zero_alloc(u, v) = (similarity(u, v); @allocated similarity(u, v))
        @test check_zero_alloc(BinaryHV(; D = 1000, seed = 1), BinaryHV(; D = 1000, seed = 2)) == 0
        @test check_zero_alloc(BipolarHV(; D = 1000, seed = 1), BipolarHV(; D = 1000, seed = 2)) == 0
        @test check_zero_alloc(TernaryHV{Int32}(; D = 1000, seed = 1), TernaryHV{Int32}(; D = 1000, seed = 2)) == 0
        @test check_zero_alloc(RealHV(randn(Float32, 1000)), RealHV(randn(Float32, 1000))) == 0
    end

    @testset "issue #75 inference fixes" begin
        # Cross-type dot computes true elementwise dot product
        @test dot(BinaryHV(trues(4)), BipolarHV(ones(Int, 4))) == 4

        # :hamming returns normalized match fraction in [0, 1] for BipolarHV and RealHV
        bp1 = BipolarHV([1, -1, 1, -1])
        bp2 = BipolarHV([-1, 1, -1, 1])
        @test similarity(bp1, bp2; method = :hamming) == 0.0
        @test similarity(bp1, bp1; method = :hamming) == 1.0
        @test similarity(RealHV([1.0, 2.0, 3.0, 4.0]), RealHV([1.0, 0.0, 3.0, 0.0]); method = :hamming) == 0.5

        # Typed exceptions and mixed-parameter incompatibility
        @test_throws DimensionMismatch similarity(BinaryHV(; D = 4), BinaryHV(; D = 8); method = :hamming)
        @test_throws ArgumentError similarity(bp1, bp2; method = :unknown)
        @test_throws ArgumentError similarity(TernaryHV{Int8}(Int8[1, -1]), TernaryHV{Int64}([1, -1]))
        @test_throws ArgumentError similarity(FHRR(; D = 4, T = Float32), FHRR(; D = 4, T = Float64))
        @test_throws ArgumentError similarity(BinaryHV(; D = 4), BipolarHV(; D = 4))

        # OffsetArrays in similarity matrix
        levels = LevelEncoder(RealHV, (0, 1), 5; D = 50, seed = 1).levels
        @test similarity(OffsetVector(levels, -2:2)) == similarity(levels)

        # nearest_neighbor handles ties with unorderable keys and AbstractDict (IdDict)
        v = BinaryHV(trues(4))
        tied = Dict(1 + 2im => v, 3 + 4im => v)
        τ, k, nn = nearest_neighbor(v, tied)
        @test τ ≈ 1.0 && k in keys(tied) && nn == v
        @test length(nearest_neighbor(v, tied, 2)) == 2

        idd = IdDict(:a => BinaryHV(trues(4)), :b => BinaryHV(falses(4)))
        @test nearest_neighbor(v, idd)[2] === :a
        @test length(nearest_neighbor(v, idd, 2)) == 2
    end
end
