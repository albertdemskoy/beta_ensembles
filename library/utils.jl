function contour_integrate(f::Function, corners::Vector)
    local total = 0
    n = length(corners)
    
    for i = 1 : n
        if i ==n
            p1 = corners[n]
            p2 = corners[1]
        else
            p1 = corners[i]
            p2 = corners[i+1]
        end

        problem = IntegralProblem(
            (z, _) -> f(z), (p1, p2)
        )
        sol = Integrals.solve(problem, QuadGKJL())
        total = total + sol.u
    end

    return total
end

function n_integrate(f::Function, domain::Tuple{Real, Real}, sing::Real)
    epsilon = 10^(-12)

    (a,b) = domain
    left_problem = IntegralProblem((x, p) -> f(x), (a + epsilon,sing - epsilon))
    left_sol = Integrals.solve(left_problem, QuadGKJL())

    right_problem = IntegralProblem((x, p) -> f(x), (sing + epsilon, b - epsilon))
    right_sol = Integrals.solve(right_problem, QuadGKJL())

    return left_sol.u + right_sol.u
end


function n_integrate(f::Function, domain::Tuple{Real, Real})
    (a,b) = domain
    problem = IntegralProblem((x, p) -> f(x), (a,b))
    sol = Integrals.solve(problem, QuadGKJL())
    return sol.u
end

function holo_derivative(f::Function, z::Complex)
    x, y = reim(z)
    dudx = ForwardDiff.derivative(x_ -> real( f(complex(x_, y))), x)
    dudy = ForwardDiff.derivative(y_ -> real( f(complex(x, y_))), y)
    return complex(dudx,-dudy)
end

function heaviside(x::Real)
    return (sign(x) + 1)/2
end

function indicator(x::Real, domain::Tuple{Real, Real})
    (a,b) = domain
    return heaviside(x - a) * heaviside(b-x) 
end