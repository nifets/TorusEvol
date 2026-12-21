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

birth_death_ratio(tkf) = exp(ULogarithmic, log1p(-tkf.δ / tkf.μ))

length_statdist(tkf::TKF91) = Geometric(tkf.δ / tkf.μ)

survival(rate, t) = exp(ULogarithmic, -rate * t)

function fragment_probabilities(tkf::TKF91, t)
    (; λ, μ, δ) = tkf
    κ = birth_death_ratio(tkf)
    α = survival.(μ, t)
    β = @. κ * (1 - survival(δ, t)) / (1 - κ * survival(δ, t))
    γ = (t -> μ * t > 1e-5 ?
        survival(δ, t) * ULogarithmic(λ * expm1(-μ * t) - μ * expm1(-λ * t)) / (μ * (1 - κ * survival(δ, t)) * (1 - survival(μ, t))) :
        ULogarithmic(λ * t / 2 - λ * t^2 * (2λ + 5μ) / 12)).(t)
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
pending_matches(matched::NTuple{D, Bool}, branch) where {D} = ntuple(k -> k > branch && matched[k], Val(D))

match_probability(matched, αs) = prod((m ? α : 1 - α for (m, α) in zip(matched, αs)); init=one(eltype(αs)))

# probability that the next event on a branch is an insertion
# if the current fragment is an insertion or a match, the next one is one with prob β
# if the current fragment is a deletion, the next one is an insertion with prob γ
insertion_probability(state::TKF91State, branch, βs, γs) =
    branch == insertion_branch(state) || state.matched[branch] ? βs[branch] : γs[branch]
no_insertion_probability(state::TKF91State, branches, βs, γs) =
    prod(branch -> 1 - insertion_probability(state, branch, βs, γs), branches; init=one(eltype(βs)))

# probability of transitioning from a fragment with start column `from`
# to a fragment with start column `to`
function next_probability(from::TKF91State, to::TKF91State, tkf::TKF91, βs, γs)
    first_branch = max(insertion_branch(from), 1)
    # no insertions && new ancestral fragment gets spawned
    to.ancestor && return no_insertion_probability(from, first_branch:length(βs), βs, γs) * birth_death_ratio(tkf)

    branch = insertion_branch(to)
    (branch < first_branch || to.matched != pending_matches(from.matched, branch)) && return zero(eltype(βs))
    # no insertions before `branch` and insertion at `branch`
    return no_insertion_probability(from, first_branch:branch-1, βs, γs) * insertion_probability(from, branch, βs, γs)
end

# no insertions and no fragment spawning
end_probability(from::TKF91State, tkf::TKF91, βs, γs) =
    no_insertion_probability(from, max(insertion_branch(from), 1):length(βs), βs, γs) * (tkf.δ / tkf.μ)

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

transition_probability(tkf::TKF91, ts::AbstractVector, from, to) = transition_probability(tkf, fragment_probabilities(tkf, ts), from, to)
transition_probability(tkf::TKF91, (; α, β, γ)::NamedTuple, from::TKF91State, to::TKF91State) =
    float(next_probability(from, to, tkf, β, γ) * (to.ancestor ? match_probability(to.matched, α) : one(eltype(α))))
transition_probability(tkf::TKF91, (; β, γ)::NamedTuple, from::TKF91State, ::End) = float(end_probability(from, tkf, β, γ))
transition_probability(tkf::TKF91, fragments::NamedTuple, ::Start, to) =
    transition_probability(tkf, fragments, immortal_link(length(fragments.α)), to)

function transition_probabilities(tkf::TKF91, (; α, β, γ)::NamedTuple, links::AbstractVector{<:TKF91State})
    birth_death = birth_death_ratio(tkf)
    no_insertions = [cumprod([one(eltype(β)); [1 - insertion_probability(from, branch, β, γ) for branch in eachindex(β)]]) for from in links]
    matches = [to.ancestor ? match_probability(to.matched, α) : one(eltype(α)) for to in links]
    function link_transition(from, no_insertion, to, match)
        first_branch = max(insertion_branch(from), 1)
        to.ancestor && return float(no_insertion[end] / no_insertion[first_branch] * birth_death * match)
        branch = insertion_branch(to)
        (branch < first_branch || to.matched != pending_matches(from.matched, branch)) && return zero(float(first(no_insertion)))
        return float(no_insertion[branch] / no_insertion[first_branch] * insertion_probability(from, branch, β, γ))
    end
    return [link_transition(from, no_insertion, to, match) for (from, no_insertion) in zip(links, no_insertions), (to, match) in zip(links, matches)]
end

AlignmentHMM(tkf::TKF91, ts::AbstractVector) = AlignmentHMM(tkf, ts, Val(length(ts)))

function AlignmentHMM(tkf::TKF91, ts::AbstractVector, ::Val{D}) where {D}
    states = link_states(D)
    fragments = fragment_probabilities(tkf, ts)
    probability(from, to) = transition_probability(tkf, fragments, from, to)
    return AlignmentHMM(states, probability.(Ref(Start()), states), probability.(states, permutedims(states)),
                        probability.(states, Ref(End())), probability(Start(), End()))
end
