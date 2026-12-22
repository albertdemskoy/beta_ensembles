using Test
using Random
using Statistics

include(joinpath(@__DIR__, "..", "discrete_two_component_sampling.jl"))

@testset "discrete two-component β=1 and β=4 sampler" begin
    @test is_legal_discrete_twocomponent([1, 2, 3], [])
    @test is_legal_discrete_twocomponent([], [1,3,5])

    @test is_legal_discrete_twocomponent([7,8,9], [1,3,5])
    @test is_legal_discrete_twocomponent([1,4,7], [2,5,8])
    
    @test !is_legal_discrete_twocomponent([0, 1, 2], [])
    @test !is_legal_discrete_twocomponent([], [0,2,4])

    # Simple move
    @test is_legal_discrete_twocomponent([1, 2, 3], [4,6,8])
    @test _is_legal_discrete_l_move([1,2,3], [4,6,8], 3, 9)

    # Test a sub-chain of a 2x2 and that all moves reversible
    @test is_legal_discrete_twocomponent([1, 2], [3, 5])
    @test _is_legal_discrete_l_move([1,2], [3,5], 2, 6)
    @test _is_legal_discrete_l_move([1,2], [3,6], 2, 5)
    # test a jump
    @test _is_legal_discrete_k_move([1,2], [3,6], 2, 5)
    @test _is_legal_discrete_k_move([1,5], [3,6], 2, 2)
    @test _is_legal_discrete_l_move([1,2], [3,6], 1, 4)
    # Test some illegal moves
    @test !_is_legal_discrete_k_move([1,2], [3,5], 2, 4)
    @test !_is_legal_discrete_k_move([1,2], [3,5], 1, 0)
    @test !_is_legal_discrete_k_move([1,2], [3,5], 2, 3)
    @test !_is_legal_discrete_l_move([1,2], [3,5], 1, 2)

    @testset "well defined log ratios" begin
    end

    @testset "samples remain legal" begin
        w(x) = (0.9)^x
        result = sample_discrete_twocomponent(50, 50, w; burnin_sweeps=5000, n_samples=20000,rng=MersenneTwister(3))
        @test size(result.samples_k) == (50, 20000)
        @test size(result.samples_l) == (50, 20000)
        # println(first(zip(eachcol(result.samples_k),eachcol(result.samples_l))))
        
        wrapped_check((k,l)) = is_legal_discrete_twocomponent(k,l)
        zipped_columns = convert(Vector{Tuple{Vector, Vector}}, [v for v in zip(eachcol(result.samples_k), eachcol(result.samples_l))])
        print(last((zipped_columns)))
        @test all(wrapped_check, zipped_columns)
        @test 0 < result.acceptance_rate <= 1
        println(result.acceptance_rate)
    end

end