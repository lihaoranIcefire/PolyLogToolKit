using Test

# Load the source module directly. This repository does not currently define a
# Julia package environment, so the tests can run with Julia's bundled Test stdlib.
include(joinpath(@__DIR__, "..", "src", "PolyLogToolKit.jl"))
using .LogToolKit

@testset "PolyLogToolKit" begin
    @testset "helper functions" begin
        @test ordered_partitions(4, 2) == [[1, 3], [2, 2], [3, 1]]
        @test findfirst_subsequence((1, 1, 2, 3, 4, 3), [1, 3]) == [1, 4]
        @test findfirst_subsequence((1, 2), (1, 5)) === nothing
    end

    @testset "multiple polylogarithm symbols" begin
        h = Li((1,), (1,))
        @test h isa HSymb
        @test h.args == (1, 1, 1)
        @test h.weight == 1
        @test_throws ArgumentError Li((1, 2), (1,))
    end

    @testset "iterated integral mapping" begin
        # This is the base case used by the notebook's implementation of Phi.
        @test Phi(ISymb(1, 1, 2), 1) == 1
    end

    @testset "inversion map notebook example" begin
        # Regression test for the invLi example displayed in the notebook.
        expected = raw"[x_{1}]_{2}+[x_{2}]_{2}-[x_{1},x_{2}]_{1,1}+\frac{1}{2}[x_{1}]_{0}^{2}-[x_{1}]_{1}[x_{1\to 3}]_{0}-[x_{1}]_{0}[x_{1\to 3}]_{0}+[x_{1}]_{1}[x_{2}]_{1}+[x_{1}]_{0}[x_{2}]_{1}-[x_{1\to 3}]_{0}[x_{2}]_{1}"
        @test latex_repr(invLi((1, 1), (1, 2))) == expected
    end

    @testset "weight-17 fundamental column notebook example" begin
        column = fundamental_column(Li(ntuple(_ -> 1, 17), tuple(1:17...)))

        @test length(column) == 131072
        @test latex_repr(complementary_entry(column[2123], column[4])) ==
              "-I(a_{0},a_{1},a_{3})I(a_{3},a_{14},a_{15},a_{18})"
        @test MonodromyMatrixEntry(column[end], column[2], 1) == 1
    end

    @testset "monodromy matrix notebook example" begin
        expected = [
            1  0  0  0  0  0  0  0;
           -1  1  0  0  0  0  0  0;
            0  0  1  0  0  0  0  0;
            0  0  0  1  0  0  0  0;
            1  0  0  0  1  0  0  0;
            0  0  0  0  0  1  0  0;
            0  0  0  0  0  0  1  0;
            0  0  0  0  0  0  0  1;
        ]
        @test MonodromyMatrix(Li((3, 1), (1, 2)), 1, 2) == expected
    end

    @testset "variation matrix entries" begin
        # Full expected matrix for the Li((1, 1), (1, 2)) example from the
        # notebook. Compare rendered symbols so this checks every entry while
        # avoiding implementation details of ISymb's stored function fields.
        h = Li((1, 1), (1, 2))
        variation = VariationMatrix(h)
        expected = [
            "1"                         "0"                         "0"                         "0";
            "-I(a_{0},a_{1},a_{3})"     "1"                         "0"                         "0";
            "-I(a_{0},a_{2},a_{3})"     "0"                         "1"                         "0";
            "I(a_{0},a_{1},a_{2},a_{3})" "-I(a_{0},a_{1})I(a_{1},a_{2},a_{3})" "-I(a_{2},a_{3})I(a_{0},a_{1},a_{2})" "1";
        ]

        @test size(variation) == (4, 4)
        @test map(latex_repr, variation) == expected
    end

    @testset "larger notebook variation example" begin
        # Keep a structural regression check for the notebook's (3, 1) example.
        h = Li((3, 1), (1, 2))
        column = fundamental_column(h)
        variation = VariationMatrix(h)

        @test length(column) == 8
        @test first(column) == 1
        @test size(variation) == (8, 8)
        @test all(variation[i, i] == 1 for i in axes(variation, 1))
        @test all(iszero(variation[i, j]) for i in axes(variation, 1), j in axes(variation, 2) if i < j)
        @test latex_repr(variation[end, 2]) == "-I(a_{0},a_{1})I(a_{1},0^{2},a_{2},a_{3})"

        phi_variation = Phi(variation, 2)
        @test size(phi_variation) == (8, 8)
        @test latex_repr(phi_variation[end, 2]) ==
              raw"-[x_{1}]_{3}+[x_{2}]_{3}-[x_{1\to 3}]_{0}[x_{2}]_{2}-\frac{1}{6}[x_{1}]_{0}^{3}+\frac{1}{2}[x_{1\to 3}]_{0}^{2}[x_{2}]_{1}"
    end

    @testset "weight-six Phi notebook example" begin
        phi_variation = Phi(VariationMatrix(Li(ntuple(_ -> 1, 6), tuple(1:6...))), 6)
        result = latex_repr(phi_variation[end, 2])

        @test size(phi_variation) == (64, 64)
        @test startswith(result, "-315[x_{1}]_{5}+21[x_{2}]_{5}-21[x_{1},x_{2}]_{1,4}")
        @test occursin("[x_{1},x_{2},x_{3}]_{1,1,3}", result)
        @test endswith(result,
            raw"+[x_{1\to 3}]_{0}[x_{2}]_{1}[x_{1\to 5}]_{0}[x_{4}]_{1}[x_{6}]_{1}")
    end
end
