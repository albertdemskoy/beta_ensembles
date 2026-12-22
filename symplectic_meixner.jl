using Pkg
Pkg.activate(".")

using Tables
using DataFrames
using CSV

include("library/discrete_beta_ensemble_sampling.jl")

function discrete_equilibrium_density(a, b, x)
    if x < a
        return 1/2
    end
    if x < b
        return (1/(pi)) * acos(sqrt(b*(x-a)) / sqrt(x*(b-a)))
    end 
    return 0
end

if abspath(PROGRAM_FILE) == @__FILE__    
    # Random.seed!(1)
    N = 2048

    q = 0.1
    a = 2*tanh(-log(q)/4)
    b = 2*coth(-log(q)/4)

    bin_range = range(0, b, length=50)
    # cdf_evaluated
    xs = range(0, b, length=100)
    dens(x) = discrete_equilibrium_density(a,b, x)
    densities = dens.(xs)

    
    (samples, acceptance_rate, accepted, proposals) = sample_discrete_beta4(N, q; burnin_sweeps=10000, n_samples=40000)
    histogram_plot = Plots.barhist(vec(samples)/N, bins=bin_range, normalize=:pdf)
    Plots.plot!(xs, densities)
    
    CSV.write("example_discrete_sample.csv", Tables.table(samples), writeheader=false)

    Plots.savefig(histogram_plot, "plots/discrete_histogram")
end
