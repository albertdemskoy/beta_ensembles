using Random

function sample_discrete_twocomponent(nk::Integer, nl::Integer, w::Function;
                               burnin_sweeps::Integer=1_000,
                               n_samples::Integer=1_000,
                               rng::AbstractRNG=Random.default_rng()) 
    
    # start with all l's to the right of all k's
    k = collect(1:(nk))
    l = collect(nk+1:2:(2*nl + nk - 1))

    # start with all l's to the left of all k's
    k = collect(2*nl:(2*nl - 1 + nk))
    l = collect(1:2:(2*nl - 1))

    samples_k = Matrix{Int}(undef, nk, n_samples)
    samples_l = Matrix{Int}(undef, nl, n_samples)
    
    accepted = 0
    proposals = 0

    for sweep in 1:(burnin_sweeps + n_samples)
        for _ in 1:(nk+nl)
            is_k = rand(rng, 1:(nk + nl)) > nk
            i = is_k ? rand(rng, 1:nk) : rand(rng, 1:nl)            
            direction = rand(rng, Bool) ? 1 : -1
            if (!is_k && direction == 1 && i == 2)
                time_to_break = true
            end
            accepted += is_k ? Int(_discrete_k_attempt!(rng, k, l, i, direction, w)) : Int(_discrete_l_attempt!(rng, k, l, i, direction, w)) 
            proposals += 1
        end
        if sweep > burnin_sweeps
            samples_k[:, sweep - burnin_sweeps] = k
            samples_l[:, sweep - burnin_sweeps] = l
        end
    end

    return (samples_k=samples_k,
            samples_l=samples_l,
            acceptance_rate=accepted / proposals,
            accepted=accepted,
            proposals=proposals)
end

function _discrete_k_attempt!(rng::AbstractRNG, k::Vector, l::Vector, i::Int, direction::Int, w::Function)
    # let proposed
    can_jump = false
    if direction == 1
        for j in eachindex(l)
            if (l[j] == k[i] + 1) && (j == length(l) || l[j+1] >= l[j] + 3)
                can_jump = true
            end
        end

        proposed = can_jump ? k[i] + 3 : k[i] + 1
    elseif direction == -1
        for j in eachindex(l)
            if (l[j] == k[i] - 2) && (j == 1 || (l[j-1] <= l[j] - 3))
                can_jump = true
            end
        end

        proposed = can_jump ? k[i] - 3 : k[i] - 1
    end

    _is_legal_discrete_k_move(k,l,i,proposed) || return false

    logratio = _discrete_twocomponent_k_logratio(k, l, i, proposed, w)
    if logratio >= 0 || log(rand(rng)) < logratio
        k[i] = proposed
        return true
    end
    return false
end

function _discrete_l_attempt!(rng::AbstractRNG, k::Vector, l::Vector,
                                    i::Int, direction::Int, w::Function)
    
    proposed = l[i] + direction

    _is_legal_discrete_l_move(k,l,i,proposed) || return false

    logratio = _discrete_twocomponent_l_logratio(k, l, i, proposed, w)
    if logratio >= 0 || log(rand(rng)) < logratio
        l[i] = proposed
        return true
    end
    return false
end

function _discrete_twocomponent_k_logratio(k::Vector{Int}, l::Vector{Int}, i::Int, proposed::Int, w::Function)
    current = k[i]
    result = log(w(proposed)) - log(w(current))
    @inbounds for j in eachindex(k)
        j == i && continue
        result += _discrete_beta1_pair_logterm(proposed - k[j])
        result -= _discrete_beta1_pair_logterm(current - k[j])
    end
    @inbounds for j in eachindex(l)
        result += _discrete_mixed_logterm(proposed, l[j])
        result -= _discrete_mixed_logterm(current, l[j])
    end

    return result
end

function _discrete_twocomponent_l_logratio(k::Vector{Int}, l::Vector{Int}, i::Int, proposed::Int, w::Function)
    current = l[i]
    result = log(w(proposed)w(proposed+1)) - log(w(current)w(current+1))
    @inbounds for j in eachindex(l)
        j == i && continue
        result += _discrete_beta4_pair_logterm(proposed - l[j])
        result -= _discrete_beta4_pair_logterm(current - l[j])
    end
    @inbounds for j in eachindex(k)
        result += _discrete_mixed_logterm(k[j], proposed)
        result -= _discrete_mixed_logterm(k[j], proposed)
    end

    return result
end

function log_discrete_twocomponent_density(k::Vector, l::Vector, w::Function)
    is_legal_discrete_twocomponent(k,l) ||
        throw(ArgumentError("k and l are not a permitted vector pair"))
    
    
    result = sum(log(w(ki)) for ki in k) + sum(log(w(li)) + log(w(li+1)) for li in l)
    @inbounds for j in 2:length(k), i in 1:j-1
        result += _discrete_beta1_pair_logterm(k[j] - k[i])
    end
    @inbounds for j in 2:length(l), i in 1:j-1
        result += _discrete_beta4_pair_logterm(l[j] - l[i])
    end
    @inbounds for i in 1:length(k), j in 1:length(l)
        result += _discrete_beta4_mixed_logterm(k[i], l[j])
    end
    return result
end

function _discrete_beta4_pair_logterm(d::Integer)
    absd = abs(float(d))
    absd >= 2 || return -Inf
    return 2 * log(absd) + log(absd^2 - 1)
end

function _discrete_beta1_pair_logterm(d::Integer)
    absd = abs(float(d))
    absd >= 1 || return -Inf
    return log(absd)
end

function _discrete_mixed_logterm(k::Integer, l::Integer)
    absd = abs(float(l-k))
    (absd >= 1 && (l - k + 1) != 0) || return -Inf
    return log((l-k)*(l - k + 1))
end

function _is_legal_discrete_k_move(k::Vector{Int}, l::Vector{Int}, i::Int, proposed::Int)
    proposed >= 1 || return false
    i > 1 && proposed - k[i - 1] < 1 && return false
    i < length(k) && k[i + 1] - proposed < 1 && return false
    for i in 1:length(l)
        (proposed == l[i] || proposed == l[i] + 1) && return false
    end
    return true
end

function _is_legal_discrete_l_move(k::Vector{Int}, l::Vector{Int}, i::Int, proposed::Int)
    proposed >= 1 || return false
    i > 1 && proposed - l[i - 1] < 2 && return false
    i < length(k) && l[i + 1] - proposed < 2 && return false
    for i in 1:length(k)
        (k[i] == proposed  || k[i] == proposed + 1) && return false
    end
    return true
end

function is_legal_discrete_twocomponent(k::Vector, l::Vector)
    isempty(k) || k[1] >= 1 || return false
    isempty(l) || l[1] >= 1 || return false
    
    @inbounds for i in 2:length(k)
        k[i] - k[i - 1] >= 1 || return false
    end
    @inbounds for i in 2:length(l)
        l[i] - l[i - 1] >= 2 || return false
    end
    
    @inbounds for i in 1:length(k), j in 1:length(l)
        abs(l[j] - k[i]) > 0 || return false
        abs(l[j] + 1 - k[i]) > 0 || return false
    end
    return true
end