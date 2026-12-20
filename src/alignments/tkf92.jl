struct TKF92{T<:Real}
    λ::T
    μ::T
    δ::T
    r::T
    function TKF92(λ::T, μ::T, δ::T, r::T) where {T<:Real}
        0 < λ && 0 < δ || throw(ArgumentError("TKF92 needs 0 < λ and 0 < δ"))
        0 <= r < 1 || throw(ArgumentError("TKF92 needs 0 ≤ r < 1"))
        new{T}(λ, μ, δ, r)
    end
end
TKF92(λ::Real, μ::Real, δ::Real, r::Real) = TKF92(promote(λ, μ, δ, r)...)
TKF92(λ::Real, μ::Real, r::Real) = TKF92(λ, μ, μ - λ, r)
TKF92(; λ, μ=nothing, δ=nothing, r) = isnothing(δ) ? TKF92(λ, μ, r) : TKF92(λ, λ + δ, δ, r)

links(tkf::TKF92) = TKF91(tkf.λ, tkf.μ, tkf.δ)

function length_statdist(tkf::TKF92)
    deletion_excess = tkf.δ / tkf.μ
    return MixtureModel([Dirac(0), Geometric(deletion_excess * (1 - tkf.r)) + 1], [deletion_excess, 1 - deletion_excess])
end

struct TKF92State{D,R} <: AlignmentState
    link::TKF91State{D}
    regimes::R
end
column(state::TKF92State) = column(state.link)
num_rows(::Type{<:TKF92State{D}}) where {D} = D + 1

fragment_regime_dist(::Nothing, column, ts) = LabelledCategorical([nothing], [1.0])

const FragmentRegimes{D} = Tuple{Int,NTuple{D,RegimeTransition}}
fragment_regimes_type(::Nothing, D) = Nothing
fragment_regimes_type(::RegimeProcess, D) = FragmentRegimes{D}

function fragment_regime_dist(p::RegimeProcess, column::NTuple{N, Bool}, ts) where {N}
    anc, descs = first(column), Base.tail(column)
    regimes = regime_statdist(p)
    if !anc
        branch = findfirst(descs)
        fragment_regimes = FragmentRegimes{N-1}[(0, ntuple(d -> d == branch ? RegimeTransition(Jump, regime) : RegimeTransition(Absent), N - 1))
            for regime in support(regimes)]
        return LabelledCategorical(fragment_regimes, probs(regimes))
    end
    transition_dist(present, t, regime) = present ? regime_transdist(p, t, regime) : LabelledCategorical([RegimeTransition(Absent)], [1.0])
    fragment_regimes = FragmentRegimes{N-1}[(regime, transitions)
        for regime in support(regimes)
        for transitions in Iterators.product((support(transition_dist(present, t, regime)) for (present, t) in zip(descs, ts))...)]
    return LabelledCategorical(fragment_regimes, [fragment_regime_pdf(p, column, regimes, ts) for regimes in fragment_regimes])
end

fragment_regime_pdf(::Nothing, column, regimes, ts) = 1.0

function fragment_regime_pdf(p::RegimeProcess, column::Tuple, regimes, ts)
    regime, transitions = regimes
    descs = Base.tail(column)
    first(column) || return pdf(regime_statdist(p), inserted_regime(regimes, findfirst(descs)))
    return pdf(regime_statdist(p), regime) *
           prod(pdf(regime_transdist(p, t, regime), transition)
                for (present, t, transition) in zip(descs, ts, transitions) if present; init=1.0)
end

drop_row(::Nothing, row) = nothing
function drop_row((regime, transitions)::FragmentRegimes, row)
    row == 1 && return (0, transitions)
    return (regime, Base.setindex(transitions, RegimeTransition(Absent), row - 1))
end

drop_row(state::TKF92State, row) = TKF92State(drop_row(state.link, row), drop_row(state.regimes, row))

ancestral_regime((ancestor, transitions)) = ancestor
branch_transition((ancestor, transitions), branch) = transitions[branch]
inserted_regime((ancestor, transitions), branch) = transitions[branch].destination

function regime_column(state::TKF92State)
    descendants = findall(Base.tail(column(state)))
    regime, transitions = state.regimes
    return (regime, descendants, [transitions[d] for d in descendants])
end

fragment_probability(tkf::TKF92, logprobabilities, process, ts, from, to::TKF92State) =
    transition_probability(links(tkf), logprobabilities, from, to.link) * fragment_regime_pdf(process, column(to), to.regimes, ts)

transition_probability(tkf::TKF92, process, ts, from, to) = transition_probability(tkf, fragment_logprobabilities(links(tkf), ts), process, ts, from, to)
transition_probability(tkf::TKF92, logprobabilities::NamedTuple, process, ts, from::TKF92State, to::TKF92State) =
    (1 - tkf.r) * fragment_probability(tkf, logprobabilities, process, ts, from.link, to) + tkf.r * (from == to)
transition_probability(tkf::TKF92, logprobabilities::NamedTuple, process, ts, ::Start, to::TKF92State) =
    fragment_probability(tkf, logprobabilities, process, ts, Start(), to)
transition_probability(tkf::TKF92, logprobabilities::NamedTuple, process, ts, from::TKF92State, ::End) =
    (1 - tkf.r) * transition_probability(links(tkf), logprobabilities, from.link, End())
transition_probability(tkf::TKF92, logprobabilities::NamedTuple, process, ts, ::Start, ::End) =
    transition_probability(links(tkf), logprobabilities, Start(), End())
transition_probability(tkf::TKF92, logprobabilities::NamedTuple, process, ts, from, to) = 0.0

link(::Start) = Start()
link(state::TKF92State) = state.link

with_row(::Nothing, link, process, ts, row) = [nothing]
function with_row((regime, transitions)::FragmentRegimes, link, process, ts, row)
    if row == 1
        link.ancestor && return [(ancestor_regime, transitions) for ancestor_regime in support(regime_statdist(process))]
        return transitions[insertion_branch(link)].kind == Jump ? [(0, transitions)] : []
    end
    branch = row - 1
    link.ancestor && link.descendants[branch] || return [(regime, transitions)]
    return [(regime, Base.setindex(transitions, transition, branch))
            for transition in support(regime_transdist(process, ts[branch], regime))]
end

with_row(state::TKF92State{D}, process, ts, row, predecessors) where {D} =
    [TKF92State{D,fragment_regimes_type(process, D)}(state_link, regimes)
     for state_link in with_row(state.link, row, Iterators.map(link, predecessors))
     for regimes in with_row(state.regimes, state_link, process, ts, row)]

row_only_states(process, ts, row, predecessors) =
    [TKF92State{length(ts),fragment_regimes_type(process, length(ts))}(state_link, regimes)
     for state_link in row_only_links(length(ts), row, link.(predecessors))
     for regimes in support(fragment_regime_dist(process, column(state_link), ts))]

AlignmentHMM(tkf::TKF92, process, ts::AbstractVector) =
    AlignmentHMM(tkf, process, ts, TKF92State{length(ts), fragment_regimes_type(process, length(ts))})

function transition_probabilities(tkf::TKF92, process, ts, states)
    link_model = links(tkf)
    logprobabilities = fragment_logprobabilities(link_model, ts)
    distinct_links = unique(state.link for state in states)
    link_indices = Dict(link => index for (index, link) in enumerate(distinct_links))
    indices = [link_indices[state.link] for state in states]
    regime_probabilities = [fragment_regime_pdf(process, column(state), state.regimes, ts) for state in states]
    link_transitions = transition_probabilities(link_model, logprobabilities, distinct_links)
    starts = [transition_probability(link_model, logprobabilities, Start(), link) for link in distinct_links][indices] .* regime_probabilities
    stays = (1 - tkf.r) .* link_transitions[indices, indices] .* permutedims(regime_probabilities)
    stays[diagind(stays)] .+= tkf.r
    ends = (1 - tkf.r) .* [transition_probability(link_model, logprobabilities, link, End()) for link in distinct_links][indices]
    return (; starts, stays, ends, empty=transition_probability(link_model, logprobabilities, Start(), End()))
end

function AlignmentHMM(tkf::TKF92, process, ts::AbstractVector, ::Type{State}) where {D,State<:TKF92State{D}}
    candidates = [State(link, regimes) for link in link_states(D)
                  for regimes in support(fragment_regime_dist(process, column(link), ts))]
    states = filter(state -> fragment_regime_pdf(process, column(state), state.regimes, ts) > 0, candidates)
    (; starts, stays, ends, empty) = transition_probabilities(tkf, process, ts, states)
    return AlignmentHMM(states, starts, stays, ends, empty)
end

AlignmentHMM(tkf::TKF92, ts::AbstractVector) = AlignmentHMM(tkf, nothing, ts)
