using Pkg
Pkg.activate(".")

using Tables
using DataFrames
using CSV

include("library/discrete_twocomponent_sampling.jl")

if abspath(PROGRAM_FILE) == @__FILE__    
    
    nk = 50
    nl = 50
    
    w(x) = (0.9)^x

    (
        samples_k,
        samples_l,
        acceptance_rate,
        accepted,proposals
    ) = sample_discrete_twocomponent(50, 50, w; burnin_sweeps=5000, n_samples=20000,rng=MersenneTwister(3))
    

    histogram_plot = Plots.barhist(vec(samples_k)/N, bins=bin_range, normalize=:pdf)
    Plots.barhist(vec(samples_l)/N, bins=bin_range, normalize=:pdf)
    Plots.savefig(histogram_plot, "plots/twocomponent_histogram")
end