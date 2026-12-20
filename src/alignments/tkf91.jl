struct TKF91{T<:Real}
    λ::T
    μ::T
    δ::T
    function TKF91(λ::T, μ::T, δ::T) where {T<:Real}
        0 < λ && 0 < δ || throw(ArgumentError("TKF91 needs 0 < λ and 0 < δ"))
        new{T}(λ, μ, δ)
    end
end
TKF91(λ::Real, μ::Real, δ::Real) = TKF91(promote(λ, μ, δ)...)
TKF91(λ::Real, μ::Real) = TKF91(λ, μ, μ - λ)
TKF91(; λ, μ=nothing, δ=nothing) = isnothing(δ) ? TKF91(λ, μ) : TKF91(λ, λ + δ, δ)

log_birth_death_ratio(tkf) = log1p(-tkf.δ / tkf.μ)

length_statdist(tkf::TKF91) = Geometric(tkf.δ / tkf.μ)

function fragment_logprobabilities(tkf::TKF91, t)
    (; λ, μ, δ) = tkf
    lκ = log_birth_death_ratio(tkf)
    # lα = log ℙ[link survives for time t]
    lα = @. -μ * t
    # lβ = log ℙ[surviving link gives at least one birth in time t]
    lβ = @. lκ + log1mexp(-δ * t) - log1mexp(lκ - δ * t)
    # lγ = log ℙ[dying link gives at least one birth in time t]
    lγ = (t -> μ * t > 1e-5 ?
        -δ * t + log(λ * expm1(-μ * t) - μ * expm1(-λ * t)) - log(μ) - log1mexp(lκ - δ * t) - log1mexp(-μ * t) :
        log(λ * t / 2 - λ * t^2 * (2λ + 5μ) / 12)).(t)
    return (; lα, lβ, lγ)
end

struct TKF91State{D} <: AlignmentState
    ancestor::Bool
    descendants::NTuple{D, Bool}
    matched::NTuple{D, Bool}
end

column(state::TKF91State) = (state.ancestor, state.descendants...)

num_rows(::Type{<:TKF91State{D}}) where {D} = D + 1

insertion_branch(state::TKF91State) = state.ancestor ? 0 : findfirst(state.descendants)

# the convention is that insertions across branches at the same site
# are sorted by branch index
pending_matches(matched::NTuple{D, Bool}, branch) where {D} = ntuple(k -> k > branch && matched[k], Val(D))

match_logprobability(matched, lαs) = sum((m ? la : log1mexp(la) for (m, la) in zip(matched, lαs)); init=0.0)

# log probability that the next event on a branch is an insertion
# if the current fragment is an insertion or a match, the next one is one with prob β
# if the current fragment is a deletion, the next one is an insertion with prob γ
insertion_logprobability(state::TKF91State, branch, lβs, lγs) =
    branch == insertion_branch(state) || state.matched[branch] ? lβs[branch] : lγs[branch]
no_insertion_logprobability(state::TKF91State, branches, lβs, lγs) =
    sum(branch -> log1mexp(insertion_logprobability(state, branch, lβs, lγs)), branches; init=zero(eltype(lβs)))

# log probability of transitioning from a fragment with start column `from`
# to a fragment with start column `to`
function next_logprobability(from::TKF91State, to::TKF91State, tkf::TKF91, lβs, lγs)
    first_branch = max(insertion_branch(from), 1)
    # no insertions && new ancestral fragment gets spawned
    to.ancestor && return no_insertion_logprobability(from, first_branch:length(lβs), lβs, lγs) + log_birth_death_ratio(tkf)

    branch = insertion_branch(to)
    (branch < first_branch || to.matched != pending_matches(from.matched, branch)) && return eltype(lβs)(-Inf)
    # no insertions before `branch` and insertion at `branch`
    return no_insertion_logprobability(from, first_branch:branch-1, lβs, lγs) + insertion_logprobability(from, branch, lβs, lγs)
end

# no insertions and no fragment spawning
end_logprobability(from::TKF91State, tkf::TKF91, lβs, lγs) =
    no_insertion_logprobability(from, max(insertion_branch(from), 1):length(lβs), lβs, lγs) + log(tkf.δ) - log(tkf.μ)

function drop_row(link::TKF91State{D}, row) where {D}
    row == 1 && return TKF91State(false, link.descendants, ntuple(_ -> false, D))
    unset(flags) = Base.setindex(flags, false, row - 1)
    return TKF91State(link.ancestor, unset(link.descendants), unset(link.matched))
end

immortal_link(D) = TKF91State(true, ntuple(_ -> true, D), ntuple(_ -> true, D))

function with_row(link::TKF91State{D}, row, predecessors) where {D}
    if row == 1
        ancestral = TKF91State(true, link.descendants, link.descendants)
        count(link.descendants) == 1 || return [ancestral]
        branch = findfirst(link.descendants)
        return unique([ancestral; [TKF91State(false, link.descendants, pending_matches((predecessor isa Start ? immortal_link(D) : predecessor).descendants, branch))
                                   for predecessor in predecessors]])
    end
    set(flags) = Base.setindex(flags, true, row - 1)
    link.ancestor && return [link, TKF91State(true, set(link.descendants), set(link.matched))]
    row - 1 > insertion_branch(link) || return [link]
    return [link, TKF91State(false, link.descendants, set(link.matched))]
end

function row_only_links(D, row, predecessors)
    row == 1 && return [TKF91State(true, ntuple(_ -> false, D), ntuple(_ -> false, D))]
    return unique([TKF91State(false, ntuple(==(row - 1), D), pending_matches((predecessor isa Start ? immortal_link(D) : predecessor).matched, row - 1))
                   for predecessor in predecessors])
end

function link_states(D)
    scenarios = vec(collect(Iterators.product(ntuple(_ -> (true, false), D)...)))
    ancestral = [TKF91State(true, matched, matched) for matched in scenarios]
    insertions = unique([TKF91State(false, ntuple(k -> k == branch, D), pending_matches(matched, branch))
                         for matched in scenarios for branch in 1:D])
    return [ancestral; insertions]
end

transition_probability(tkf::TKF91, ts::AbstractVector, from, to) = transition_probability(tkf, fragment_logprobabilities(tkf, ts), from, to)
function transition_probability(tkf::TKF91, (; lα, lβ, lγ)::NamedTuple, from::TKF91State, to::TKF91State)
    return exp(next_logprobability(from, to, tkf, lβ, lγ) + (to.ancestor ? match_logprobability(to.matched, lα) : 0.0))
end
transition_probability(tkf::TKF91, (; lβ, lγ)::NamedTuple, from::TKF91State, ::End) = exp(end_logprobability(from, tkf, lβ, lγ))
transition_probability(tkf::TKF91, logprobabilities::NamedTuple, ::Start, to) =
    transition_probability(tkf, logprobabilities, immortal_link(length(logprobabilities.lα)), to)

function transition_probabilities(tkf::TKF91, (; lα, lβ, lγ)::NamedTuple, links::AbstractVector{<:TKF91State})
    birth_death = log_birth_death_ratio(tkf)
    no_insertions = [cumsum([zero(eltype(lβ)); [log1mexp(insertion_logprobability(from, branch, lβ, lγ)) for branch in eachindex(lβ)]]) for from in links]
    matches = [to.ancestor ? match_logprobability(to.matched, lα) : zero(eltype(lα)) for to in links]
    function link_transition(from, no_insertion, to, match)
        first_branch = max(insertion_branch(from), 1)
        to.ancestor && return exp(no_insertion[end] - no_insertion[first_branch] + birth_death + match)
        branch = insertion_branch(to)
        (branch < first_branch || to.matched != pending_matches(from.matched, branch)) && return zero(first(no_insertion))
        return exp(no_insertion[branch] - no_insertion[first_branch] + insertion_logprobability(from, branch, lβ, lγ))
    end
    return [link_transition(from, no_insertion, to, match) for (from, no_insertion) in zip(links, no_insertions), (to, match) in zip(links, matches)]
end

AlignmentHMM(tkf::TKF91, ts::AbstractVector) = AlignmentHMM(tkf, ts, Val(length(ts)))

function AlignmentHMM(tkf::TKF91, ts::AbstractVector, ::Val{D}) where {D}
    states = link_states(D)
    logprobabilities = fragment_logprobabilities(tkf, ts)
    probability(from, to) = transition_probability(tkf, logprobabilities, from, to)
    return AlignmentHMM(states, probability.(Ref(Start()), states), probability.(states, permutedims(states)),
                        probability.(states, Ref(End())), probability(Start(), End()))
end
