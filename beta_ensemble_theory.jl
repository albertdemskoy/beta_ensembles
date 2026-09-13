using AdvancedHMC, LogDensityProblems, LogDensityProblemsAD, ForwardDiff
using Random, Statistics, UnicodePlots
using Integrals

include("utils.jl")

function find_P(V::Function, z::Complex, domain::Tuple{Real,Real}) 
    (a,b) = domain
    problem = IntegralProblem(
        (x, p) -> 
        (holo_derivative(V, z) - ForwardDiff.derivative(V, x))/(z-x) * 1/ sqrt( (b-x) * (x-a) ), (a,b))
    sol = Integrals.solve(problem, QuadGKJL())
    return sol.u /(2 * π)
end

function find_P(V::Function, mu::Real, domain::Tuple{Real,Real}) 
    (a,b) = domain
    problem = IntegralProblem(
        (x, p) -> 
        (ForwardDiff.derivative(V, mu) - ForwardDiff.derivative(V, x))/(mu-x) * 1/ sqrt((b-x)*(x-a)), (a,b))
    sol = Integrals.solve(problem, QuadGKJL())
    return sol.u /(π)
end

function find_rho(V::Function, x::Real, a::Real, b::Real)
    PFunc(z) = find_P(V, z, (a, b))
    indicator(x, (a,b)) * (1/(2 * π)) * sqrt((b-x)*(x-a))*PFunc(x)
end


function omega(V::Function, z::Complex, domain::Tuple{Real, Real})
    (a,b) = domain
    local_P(z) = find_P(V, z, domain)
    (1 / 2) * (holo_derivative(V, z) - local_P(z) * sqrt((z-a)*(z-b)))
end 

function stieltjes_transform(f::Function, z::Complex, domain::Tuple{Real, Real})
    return n_integrate(x -> f(x)/(z-x), domain)
end 

function stieltjes_transform(f::Function, z::Complex, domain::Tuple{Real, Real}, sing::Real)
    return n_integrate(x -> f(x)/(z - x), domain, sing)
end 

function find_T(V::Function, rho::Function, z::Complex, domain::Tuple{Real,Real}) 
    (a,b) = domain
    integrand(x) = ((holo_derivative(V, z) - ForwardDiff.derivative(V, x))/(z-x)) * rho(x) 
    return n_integrate(integrand, (a,b))
end

function find_T(V::Function, rho::Function, z::Complex, domain::Tuple{Real,Real}, sing::Real) 
    (a,b) = domain
    integrand(x) = ((holo_derivative(V, z) - ForwardDiff.derivative(V, x))/(z-x)) * rho(x) 
    return n_integrate(integrand, (a,b), sing)
end

