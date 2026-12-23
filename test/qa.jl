using Aqua: Aqua
using ExplicitImports:
    check_all_explicit_imports_via_owners,
    check_all_qualified_accesses_via_owners,
    check_no_implicit_imports,
    check_no_stale_explicit_imports
using HyperdimensionalComputing
using Test

@testset "QA (Aqua & ExplicitImports)" begin
    Aqua.test_all(HyperdimensionalComputing)
    @test check_no_implicit_imports(HyperdimensionalComputing) === nothing
    @test check_no_stale_explicit_imports(HyperdimensionalComputing) === nothing
    @test check_all_explicit_imports_via_owners(HyperdimensionalComputing) === nothing
    @test check_all_qualified_accesses_via_owners(HyperdimensionalComputing) === nothing
end
