include("utils.jl")

function my_V(zeta::Real, z::Complex)
    return (sign(real(z)) * z - (zeta) * z)
end
function my_V(zeta::Real, x::Real)
    return (abs(x) - (zeta) * x)
end

function my_approx_V(t::Real, gamma::Real, epsilon::Real, z::Complex)
    return (sqrt(z^2 + epsilon^2) - (t/gamma) * z)
end
function my_approx_V(t::Real, gamma::Real, epsilon::Real, x::Real)
    return (sqrt(x^2 + epsilon^2) - (t/gamma) * x)
end

function my_endpoints(zeta::Real)
    return (-2*π*tan( (π/4) * (1 - zeta)), 2*π*tan((π/4) * (1 + zeta)))
end

function my_rho(zeta::Real, x::Real)
    (a,b) = my_endpoints(zeta) 
    if (x <= a) || (x >= b) 
        return 0
    end
    return  (1/π^2) * log( (sqrt(b*(x-a)) + sqrt(-a*(b-x))) / (sqrt(abs(x)*(b-a))))
end

function my_rho_zetaderiv(zeta::Real, x::Real)
    (a,b) = my_endpoints(zeta) 
    if (x <= a) || (x >= b) 
        return 0
    end
    # return ForwardDiff.derivative(zeta -> my_rho(zeta, x), zeta)
    return ( x - (a+b)/2 ) / (4 * π * sqrt((2*π + (a*x)/(2*pi))*((2*π + (b*x)/(2*pi)))))
end

