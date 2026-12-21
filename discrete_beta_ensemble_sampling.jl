using Random

"""
    is_legal_discrete_beta4_configuration(k)

Return whether `k` is an ordered configuration of positive integer particles
whose adjacent particles are separated by at least two sites.
"""
function is_legal_discrete_beta4_configuration(k::AbstractVector{<:Integer})
    isempty(k) && return false
    k[1] >= 1 || return false
    @inbounds for i in 2:length(k)
        k[i] - k[i - 1] >= 2 || return false
    end
    return true
end

function _check_discrete_beta4_parameters(n::Integer, q::Real,
                                          burnin_sweeps::Integer, n_samples::Integer)
    n >= 1 || throw(ArgumentError("n must be positive"))
    0 < q < 1 || throw(ArgumentError("q must lie strictly between 0 and 1"))
    burnin_sweeps >= 0 || throw(ArgumentError("burnin_sweeps must be nonnegative"))
    n_samples >= 0 || throw(ArgumentError("n_samples must be nonnegative"))
    return nothing
end

@inline function _discrete_beta4_pair_logterm(d::Integer)
    absd = abs(float(d))
    absd >= 2 || return -Inf
    return 2 * log(absd) + log(absd^2 - 1)
end

"""
    log_discrete_beta4_density(k, q)

Evaluate the unnormalised log-density of the geometric discrete beta-four
ensemble.  `k` must be a legal ordered configuration and `q` must satisfy
`0 < q < 1`; the omitted normalising constant is independent of `k`.
"""
function log_discrete_beta4_density(k::AbstractVector{<:Integer}, q::Real)
    is_legal_discrete_beta4_configuration(k) ||
        throw(ArgumentError("k must be positive, ordered, and have gaps of at least two"))
    0 < q < 1 || throw(ArgumentError("q must lie strictly between 0 and 1"))

    result = sum((ki - 1) * log(q) for ki in k)
    @inbounds for i in 2:length(k), j in 1:i-1
        result += _discrete_beta4_pair_logterm(k[i] - k[j])
    end
    return result
end

@inline function _is_legal_discrete_beta4_move(k::Vector{Int}, i::Int, proposed::Int)
    proposed >= 1 || return false
    i > 1 && proposed - k[i - 1] < 2 && return false
    i < length(k) && k[i + 1] - proposed < 2 && return false
    return true
end

function _discrete_beta4_logratio(k::Vector{Int}, i::Int, proposed::Int, logq::Real)
    current = k[i]
    result = (proposed - current) * logq
    @inbounds for j in eachindex(k)
        j == i && continue
        result += _discrete_beta4_pair_logterm(proposed - k[j])
        result -= _discrete_beta4_pair_logterm(current - k[j])
    end
    return result
end

"""Attempt one specified local Metropolis proposal and return whether it was accepted."""
function _discrete_beta4_attempt!(rng::AbstractRNG, k::Vector{Int}, i::Int,
                                  direction::Int, logq::Real)
    
    direction == -1 || direction == 1 || throw(ArgumentError("direction must be -1 or 1"))

    proposed = k[i] + direction
    _is_legal_discrete_beta4_move(k, i, proposed) || return false

    logratio = _discrete_beta4_logratio(k, i, proposed, logq)
    if logratio >= 0 || log(rand(rng)) < logratio
        k[i] = proposed
        return true
    end
    return false
end

function sample_discrete_beta4(n::Integer, q::Real;
                               burnin_sweeps::Integer=1_000,
                               n_samples::Integer=1_000,
                               rng::AbstractRNG=Random.default_rng()) 
    _check_discrete_beta4_parameters(n, q, burnin_sweeps, n_samples)

    k = collect(1:2:(2 * n - 1))
    samples = Matrix{Int}(undef, n, n_samples)
    accepted = 0
    proposals = 0
    logq = log(q)

    for sweep in 1:(burnin_sweeps + n_samples)
        for _ in 1:n
            i = rand(rng, 1:n)
            direction = rand(rng, Bool) ? 1 : -1
            accepted += Int(_discrete_beta4_attempt!(rng, k, i, direction, logq))
            proposals += 1
        end
        if sweep > burnin_sweeps
            samples[:, sweep - burnin_sweeps] = k
        end
    end

    return (samples=samples,
            acceptance_rate=accepted / proposals,
            accepted=accepted,
            proposals=proposals)
end
