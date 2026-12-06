@kwdef struct TKF91{T<:Real}
    λ::T
    μ::T
    function TKF91(λ::T, μ::T) where {T<:Real}
        0 < λ < μ || throw(ArgumentError("TKF91 needs 0 < λ < μ"))
        new{T}(λ, μ)
    end
end
TKF91(λ::Real, μ::Real) = TKF91(promote(λ, μ)...)

length_statdist(tkf::TKF91) = Geometric(1 - tkf.λ / tkf.μ)

function fragment_probabilities(tkf::TKF91, t)
    (; λ, μ) = tkf
    # α = ℙ[link survives for time t]
    α = @. exp(-μ * t)
    # β = ℙ[surviving link gives at least one birth in time t]
    β = @. λ * -expm1((λ - μ) * t) / (μ - λ * exp((λ - μ) * t))
    # γ = ℙ[dying link gives at least one birth in time t]
    γ = @. ifelse(μ * t > 1e-5,
        exp((λ - μ) * t) * (λ * expm1(-μ * t) - μ * expm1(-λ * t)) / ((μ - λ * exp((λ - μ) * t)) * -expm1(-μ * t)),
        λ * t / 2 - λ * t^2 * (2λ + 5μ) / 12)
    return (; α, β, γ)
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
pending_matches(matched::NTuple{D, Bool}, branch) where {D} = ntuple(k -> k > branch && matched[k], D)

match_probability(matched, αs) = prod((m ? a : 1 - a for (m,a) in zip(matched, αs)); init=1.0)

# probability that the next event on a branch is an insertion
# if the current fragment is an insertion or a match, the next one is one with prob β
# if the current fragment is a deletion, the next one is an insertion with prob γ
insertion_probabilities(state::TKF91State, βs, γs) =
    [branch == insertion_branch(state) || state.matched[branch] ? βs[branch] : γs[branch] for branch in eachindex(βs)]

# probability of transitioning from a fragment with start column `from`
# to a fragment with start column `to`
function next_probability(from::TKF91State, to::TKF91State, tkf::TKF91, βs, γs)
    insertions = insertion_probabilities(from, βs, γs)
    first_branch = max(insertion_branch(from), 1)
    # no insertions && new ancestral fragment gets spawned
    to.ancestor && return prod(1 .- insertions[first_branch:end]) * tkf.λ / tkf.μ

    branch = insertion_branch(to)
    (branch < first_branch || to.matched != pending_matches(from.matched, branch)) && return zero(eltype(insertions))
    # no insertions before `branch` and insertion at `branch`
    return prod(1 .- insertions[first_branch:branch-1]) * insertions[branch]
end

# no insertions and no fragment spawning
end_probability(from::TKF91State, tkf::TKF91, βs, γs) =
    prod(1 .- insertion_probabilities(from, βs, γs)[max(insertion_branch(from), 1):end]) * (1 - tkf.λ / tkf.μ)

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

function transition_probability(tkf::TKF91, ts, from::TKF91State, to::TKF91State)
    (; α, β, γ) = fragment_probabilities(tkf, ts)
    return next_probability(from, to, tkf, β, γ) * (to.ancestor ? match_probability(to.matched, α) : 1.0)
end
function transition_probability(tkf::TKF91, ts, from::TKF91State, ::End)
    (; β, γ) = fragment_probabilities(tkf, ts)
    return end_probability(from, tkf, β, γ)
end
transition_probability(tkf::TKF91, ts, ::Start, to) = transition_probability(tkf, ts, immortal_link(length(ts)), to)

AlignmentHMM(tkf::TKF91, ts::AbstractVector) = AlignmentHMM(tkf, ts, Val(length(ts)))

function AlignmentHMM(tkf::TKF91, ts::AbstractVector, ::Val{D}) where {D}
    states = link_states(D)
    probability(from, to) = transition_probability(tkf, ts, from, to)
    return AlignmentHMM(states, probability.(Ref(Start()), states), probability.(states, permutedims(states)),
                        probability.(states, Ref(End())), probability(Start(), End()))
end
