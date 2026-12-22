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
    Plots.savefig(myplot, "plots/conjectured_subleading_deriv")
end

if abspath(PROGRAM_FILE) == @__FILE__    
   test_first_moments()
end