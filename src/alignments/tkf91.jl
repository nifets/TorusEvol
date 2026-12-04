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
    γ = @. ifelse(μ * t > 1e-5, 1 - μ * β / (λ * (1 - α)),
        λ * t / 2 - λ * t^2 * (2λ + 5μ) / 12)
    return (; α, β, γ)
end

struct TKF91State{D} <: AlignmentState
    ancestor::Bool
    descendants::NTuple{D, Bool}
    matched::NTuple{D, Bool}
end

column(state::TKF91State) = (state.ancestor, state.descendants...)

num_sequences(::Type{<:TKF91State{D}}) where {D} = D + 1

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
    (branch < first_branch || to.matched != pending_matches(from.matched, branch)) && return 0.0
    # no insertions before `branch` and insertion at `branch`
    return prod(1 .- insertions[first_branch:branch-1]) * insertions[branch]
end

# no insertions and no fragment spawning
end_probability(from::TKF91State, tkf::TKF91, βs, γs) =
    prod(1 .- insertion_probabilities(from, βs, γs)[max(insertion_branch(from), 1):end]) * (1 - tkf.λ / tkf.μ)

function AlignmentHMM(tkf::TKF91, ts::AbstractVector)
    D = length(ts)
    αs, βs, γs = fragment_probabilities(tkf, ts)
    scenarios = vec(collect(Iterators.product(ntuple(_ -> (true, false), D)...)))
    ancestral = [(TKF91State(true, matched, matched), match_probability(matched, αs)) for matched in scenarios]
    insertions = unique([(TKF91State(false, ntuple(k -> k == branch, D), pending_matches(matched, branch)), 1.0)
                         for matched in scenarios for branch in 1:D])
    states, weights = first.([ancestral; insertions]), last.([ancestral; insertions])
    immortal_link = TKF91State(true, ntuple(_ -> true, D), ntuple(_ -> true, D))
    p_start = [next_probability(immortal_link, to, tkf, βs, γs) * w for (to, w) in zip(states, weights)]
    transitions = [next_probability(from, to, tkf, βs, γs) * w for from in states, (to, w) in zip(states, weights)]
    p_end = [end_probability(from, tkf, βs, γs) for from in states]
    return AlignmentHMM(states, p_start, transitions, p_end, end_probability(immortal_link, tkf, βs, γs))
end
