using Test
using Random
using Statistics

include(joinpath(@__DIR__, "..", "discrete_beta_ensemble_sampling.jl"))

@testset "discrete beta=4 sampler" begin
    @test is_legal_discrete_beta4_configuration([])
    @test is_legal_discrete_beta4_configuration([1, 3, 5])
    @test !is_legal_discrete_beta4_configuration([1, 2, 5])
    @test !is_legal_discrete_beta4_configuration([0, 3, 5])

    @testset "invalid local moves do not mutate the state" begin
        k = [1, 3, 5]
        original = copy(k)
        @test !_discrete_beta4_attempt!(MersenneTwister(1), k, 1, -1, log(0.5))
        @test k == original
        @test !_discrete_beta4_attempt!(MersenneTwister(2), k, 2, -1, log(0.5))
        @test k == original
    end

    @testset "incremental ratio matches full density" begin
        q = 0.5
        k = [1, 4, 7]
        proposed = 5
        incremental = _discrete_beta4_logratio(k, 2, proposed, log(q))
        proposed_k = copy(k)
        proposed_k[2] = proposed
        exact = log_discrete_beta4_density(proposed_k, q) -
                log_discrete_beta4_density(k, q)
        @test incremental ≈ exact
    end

    @testset "samples remain legal" begin
        result = sample_discrete_beta4(3, 0.5; burnin_sweeps=20, n_samples=100,
                                       rng=MersenneTwister(3))
        @test size(result.samples) == (3, 100)
        @test all(is_legal_discrete_beta4_configuration, eachcol(result.samples))
        @test 0 <= result.acceptance_rate <= 1
    end

    @testset "one-particle geometric moment" begin
        q = 0.5
        result = sample_discrete_beta4(1, q; burnin_sweeps=1_000, n_samples=50_000,
                                       rng=MersenneTwister(4))
        @test mean(result.samples) ≈ 1 / (1 - q) atol=0.12
    end
end
