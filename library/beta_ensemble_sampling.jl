using AdvancedHMC, LogDensityProblems, LogDensityProblemsAD, ForwardDiff
using Random, Statistics, UnicodePlots
using Integrals
using Plots

include("utils.jl")

# p(x) ∝ ∏_{i<j}|x_i-x_j|^β exp(-(βN/2) Σ V(x_i))
struct LogGas{F}
    V::F
    β::Float64
    N::Int
end

function LogDensityProblems.logdensity(g::LogGas, x)
    s = zero(eltype(x))
    @inbounds for i in 2:g.N, j in 1:i-1
        s += log(abs(x[i] - x[j]))
    end
    g.β * s - (g.β * g.N / 2) * sum(g.V, x)
end
LogDensityProblems.dimension(g::LogGas) = g.N
LogDensityProblems.capabilities(::Type{<:LogGas}) = LogDensityProblems.LogDensityOrder{0}()

function sample_loggas(V, β, N; n_samples=1000, n_adapts=100, rng=Random.default_rng())
    gas = LogGas(V, float(β), N)
    model = AdvancedHMC.LogDensityModel(ADgradient(:ForwardDiff, gas))
    x0 = collect(range(-1.5, 1.5; length=N)) .+ 0.01 .* randn(rng, N)

    metric = DiagEuclideanMetric(N)
    ham = Hamiltonian(metric, model)
    integrator = Leapfrog(find_good_stepsize(ham, x0))
    kernel = HMCKernel(Trajectory{MultinomialTS}(integrator, GeneralisedNoUTurn()))
    adaptor = StanHMCAdaptor(MassMatrixAdaptor(metric), StepSizeAdaptor(0.8, integrator))

    chain, _ = sample(rng, ham, kernel, x0, n_samples, adaptor, n_adapts;
                      progress=false, drop_warmup=true)
    return reduce(hcat, chain)  # N × n_samples
    
end

function empirical_stieltjes(z::Complex, xs::Vector)
    return mean(1 ./ (z .- xs))
end

function cumulant_stieltjes(z::Complex, X::Matrix)
    xs = vec(X)
    return mean(1 ./ (z .- xs))
end

function empirical_T(z::Complex, xs::Vector, V::Function)
    forward_diffs = map(x -> ForwardDiff.derivative(V, x), xs)
    holo_d = holo_derivative(V, z)
    return mean((holo_d .- forward_diffs) ./ (z .- xs))
end

function empirical_T(mu::Real, xs::Vector, V::Function)
    forward_diffs = map(x -> ForwardDiff.derivative(V, x), xs)
    fixed_d = ForwardDiff.Derivative(V, mu) 
    return mean((fixed_d .- forward_diffs) ./ (z .- xs))
end

function cumulant_T(z::Complex, X::Matrix, V::Function)
    t = @elapsed begin
        xs = vec(X)
        forward_diffs = map(x -> ForwardDiff.derivative(V, x), xs)
        holo_d = holo_derivative(V, z)
        result = mean( (holo_d .- forward_diffs) ./ (z .- xs))
    end
    return result
end

function cumulant_T(mu::Real, X::Matrix, V::Function)
    xs = vec(X)
    forward_diffs = map(x -> ForwardDiff.derivative(V, x), xs)
    fixed_d = ForwardDiff.Derivative(V, mu)
    return mean((fixed_d .- forward_diffs) ./ (z .- xs))
end

function first_moment(X::Matrix)
    # M = num samples => num columns
    xs = vec(X)
    return mean(xs) 
end

