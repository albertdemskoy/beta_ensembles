using Pkg
Pkg.activate(".")

using Base.Threads
using Tables
using DataFrames
using CSV

include("beta_ensemble_theory.jl")
include("beta_ensemble_sampling.jl")
include("discrete_beta_ensemble_sampling.jl")
include("sixv_beta_ensemble.jl")

function find_empirical_first_moment(N::Integer, β::Real, zeta::Real) 
    current_V(x) = (2 / β) * my_V(zeta, x)
    current_rho(x) = my_rho(zeta, x)
    X = sample_loggas(current_V, β, N) 

    return first_moment(X)    
end

function test_first_moments()
    N, β = 32, 4.0

    rho_first_moment(zet) = n_integrate(x -> x * my_rho(zet, x), my_endpoints(zet))
    
    zetas = range(-0.85, 0.85, length=512)

    conj_inner_prod(zeta) = n_integrate(
        x -> (my_rho_zetaderiv(zeta, x) * log(my_rho(zeta, x)) ),
        my_endpoints(zeta), 
        0)

    first_moment_fluc(zet) = N*(find_empirical_first_moment(N, β, zet) - rho_first_moment(zet))

    conj_inner_prods = conj_inner_prod.(zetas)
    actual_fluc_tasks = [] 
    map(zetas) do zet
        task = @spawn first_moment_fluc(zet)
        push!(actual_fluc_tasks, task)
    end
    actual_flucs = fetch.(actual_fluc_tasks)
    
    myplot = Plots.plot(zetas, [conj_inner_prods, actual_flucs])
    Plots.savefig(myplot, "conjectured_subleading_deriv")
end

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
