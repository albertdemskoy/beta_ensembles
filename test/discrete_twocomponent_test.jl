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

end