@kwdef struct TKF92{T<:Real}
    λ::T
    μ::T
    r::T
    function TKF92(λ::T, μ::T, r::T) where {T<:Real}
        0 < λ < μ || throw(ArgumentError("TKF92 needs 0 < λ < μ"))
        0 <= r < 1 || throw(ArgumentError("TKF92 needs 0 ≤ r < 1"))
        new{T}(λ, μ, r)
    end
end
TKF92(λ::Real, μ::Real, r::Real) = TKF92(promote(λ, μ, r)...)

function statdist(tkf::TKF92)
    κ = tkf.λ / tkf.μ
    return MixtureModel([Dirac(0), Geometric((1 - κ) * (1 - tkf.r)) + 1], [1 - κ, κ])
end

function fragment_probabilities(tkf::TKF92, t)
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

struct TKF92State{D,R} <: AlignmentState
    ancestor::Bool
    descendants::NTuple{D, Bool}
    matched::NTuple{D, Bool}
    regimes::R
end

column(state::TKF92State) = (state.ancestor, state.descendants...)

insertion_branch(state::TKF92State) = state.ancestor ? 0 : findfirst(state.descendants)

Alignment(path::AbstractVector{<:TKF92State{D}}) where {D} =
    Alignment(BitMatrix([column(state)[row] for row in 1:D+1, state in path]))

# the convention is that insertions across branches at the same site
# are sorted by branch index
pending_matches(matched::NTuple{D, Bool}, branch) where {D} = ntuple(k -> k > branch && matched[k], D)

match_probability(matched, αs) = prod(m ? a : 1 - a for (m,a) in zip(matched, αs))

# probability that the next event on a branch is an insertion
# if the current fragment is an insertion or a match, the next one is one with prob β
# if the current fragment is a deletion, the next one is an insertion with prob γ
insertion_probabilities(state::TKF92State, βs, γs) =
    [branch == insertion_branch(state) || state.matched[branch] ? βs[branch] : γs[branch] for branch in eachindex(βs)]

# probability of transitioning from a fragment with start column `from`
# to a fragment with start column `to`
function next_probability(from::TKF92State, to::TKF92State, tkf::TKF92, βs, γs)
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
end_probability(from::TKF92State, tkf::TKF92, βs, γs) =
    prod(1 .- insertion_probabilities(from, βs, γs)[max(insertion_branch(from), 1):end]) * (1 - tkf.λ / tkf.μ)

ancestral_regimes(process, matched, ts) = LabelledCategorical([nothing], [1.0])
inserted_regimes(process, branch, D) = LabelledCategorical([nothing], [1.0])

function ancestral_regimes(p::RegimeProcess, matched, ts)
    ancestors = regime_statdist(p)
    branch(present, t, ancestor) = present ? regime_transdist(p, t, ancestor) : LabelledCategorical([(0, false)], [1.0])
    configurations = [(ancestor, transitions)
        for ancestor in support(ancestors)
        for transitions in Iterators.product((support(branch(m, t, ancestor)) for (m, t) in zip(matched, ts))...)]
    ps = [pdf(ancestors, ancestor) * prod(pdf(branch(m, t, ancestor), transition) for (m, t, transition) in zip(matched, ts, transitions); init=1.0)
                     for (ancestor, transitions) in configurations]
    labels = [((ancestor, first.(transitions)...), last.(transitions)) for (ancestor, transitions) in configurations]
    return LabelledCategorical(labels, ps)
end

function inserted_regimes(p::RegimeProcess, branch, D)
    regimes = support(regime_statdist(p))
    labels = [(ntuple(row -> row == branch + 1 ? regime : 0, D + 1), ntuple(_ -> false, D)) for regime in regimes]
    return LabelledCategorical(labels, probs(regime_statdist(p)))
end

function AlignmentHMM(tkf::TKF92, process, ts::AbstractVector)
    D = length(ts)
    r = tkf.r
    αs, βs, γs = fragment_probabilities(tkf, ts)
    options(d) = [(regimes, pdf(d, regimes)) for regimes in support(d) if pdf(d, regimes) > 0]
    scenarios = vec(collect(Iterators.product(ntuple(_ -> (true, false), D)...)))

    ancestral = [(TKF92State(true, matched, matched, regimes),
        match_probability(matched, αs) * p_regime)
        for matched in scenarios for (regimes, p_regime) in options(ancestral_regimes(process, matched, ts))]

    insertions = unique([(TKF92State(false, ntuple(k -> k == branch, D),
                                     pending_matches(matched, branch), regimes),
                          p_regime)
        for matched in scenarios for branch in 1:D
        for (regimes, p_regime) in options(inserted_regimes(process, branch, D))])
    states, weights = first.([ancestral; insertions]), last.([ancestral; insertions])
    immortal_link = TKF92State(true, ntuple(_ -> true, D), ntuple(_ -> true, D), nothing)
    p_start = [next_probability(immortal_link, to, tkf, βs, γs) * w
        for (to, w) in zip(states, weights)]
    transitions = [(1-r) * next_probability(from, to, tkf, βs, γs) * w + r * (from==to)
        for from in states, (to, w) in zip(states, weights)]
    p_end = [(1-r) * end_probability(from, tkf, βs, γs) for from in states]
    return AlignmentHMM(states, p_start, transitions, p_end, end_probability(immortal_link, tkf, βs, γs))
end

AlignmentHMM(tkf::TKF92, ts::AbstractVector) = AlignmentHMM(tkf, nothing, ts)
