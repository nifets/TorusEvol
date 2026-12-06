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

links(tkf::TKF92) = TKF91(tkf.λ, tkf.μ)

function length_statdist(tkf::TKF92)
    κ = tkf.λ / tkf.μ
    return MixtureModel([Dirac(0), Geometric((1 - κ) * (1 - tkf.r)) + 1], [1 - κ, κ])
end

struct TKF92State{D,R} <: AlignmentState
    link::TKF91State{D}
    regimes::R
end
column(state::TKF92State) = column(state.link)
num_rows(::Type{<:TKF92State{D}}) where {D} = D + 1

fragment_regime_dist(::Nothing, column, ts) = LabelledCategorical([nothing], [1.0])

const FragmentRegimes{D} = Tuple{Int,NTuple{D,Union{Nothing,Stay,Jump}}}
fragment_regimes_type(::Nothing, D) = Nothing
fragment_regimes_type(::RegimeProcess, D) = FragmentRegimes{D}

function fragment_regime_dist(p::RegimeProcess, column::NTuple{N, Bool}, ts) where {N}
    anc, descs = first(column), Base.tail(column)
    regimes = regime_statdist(p)
    if !anc
        branch = findfirst(descs)
        fragment_regimes = FragmentRegimes{N-1}[(0, ntuple(d -> d == branch ? Jump(regime) : nothing, N - 1))
            for regime in support(regimes)]
        return LabelledCategorical(fragment_regimes, probs(regimes))
    end
    transition_dist(present, t, regime) = present ? regime_transdist(p, t, regime) : LabelledCategorical([nothing], [1.0])
    fragment_regimes = FragmentRegimes{N-1}[(regime, transitions)
        for regime in support(regimes)
        for transitions in Iterators.product((support(transition_dist(present, t, regime)) for (present, t) in zip(descs, ts))...)]
    return LabelledCategorical(fragment_regimes, [exp(fragment_regime_logpdf(p, column, regimes, ts)) for regimes in fragment_regimes])
end

fragment_regime_logpdf(::Nothing, column, regimes, ts) = 0.0

function fragment_regime_logpdf(p::RegimeProcess, column::Tuple, regimes, ts)
    regime, transitions = regimes
    descs = Base.tail(column)
    first(column) || return logpdf(regime_statdist(p), inserted_regime(regimes, findfirst(descs)))
    return logpdf(regime_statdist(p), regime) +
           sum(logpdf(regime_transdist(p, t, regime), transition)
               for (present, t, transition) in zip(descs, ts, transitions) if present; init=0.0)
end

drop_row(::Nothing, row) = nothing
function drop_row((regime, transitions)::FragmentRegimes, row)
    row == 1 && return (0, transitions)
    return (regime, Base.setindex(transitions, nothing, row - 1))
end

drop_row(state::TKF92State, row) = TKF92State(drop_row(state.link, row), drop_row(state.regimes, row))

ancestral_regime((ancestor, transitions)) = ancestor
branch_transition((ancestor, transitions), branch) = transitions[branch]
inserted_regime((ancestor, transitions), branch) = transitions[branch].destination

struct ColumnEmission{N}
    present::NTuple{N,Bool}
    logpdfs::Array{Float64,N}
end

function column_emission(stardist_tables, statdist_tables, o::ObservedState{<:TKF92State{N}}) where {N}
    state = o.state
    present = Base.tail(column(state))
    lengths = ntuple(d -> length(first(statdist_tables)[d]), N)
    axis(values, d) = reshape(values, ntuple(k -> k == d ? length(values) : 1, N))
    if state.link.ancestor
        regime, transitions = state.regimes
        regimes = ntuple(d -> present[d] ? destination(regime, transitions[d]) : 0, N)
        shared = ntuple(d -> present[d] && transitions[d] isa Stay, N)
        star = reshape(stardist_tables[regime][shared], ntuple(d -> shared[d] ? lengths[d] : 1, N))
    else
        regimes = ntuple(d -> present[d] ? inserted_regime(state.regimes, d) : 0, N)
        shared = ntuple(_ -> false, N)
        star = zeros(ntuple(_ -> 1, N))
    end
    independent = [axis(statdist_tables[regimes[d]][d], d) for d in findall(present) if !shared[d]]
    return ColumnEmission(present, reduce((table, terms) -> table .+ terms, independent; init=star))
end

column_logpdf(e::ColumnEmission, positions) =
    e.logpdfs[CartesianIndex(map((position, present) -> present ? position : 1, positions, e.present))]

function column_logpdf(p::RegimeProcess, ts, sequences, o::ObservedState{<:TKF92State}, positions;
                       quadrature_rule::QuadratureRule=Grid())
    state = o.state
    present = findall(Base.tail(column(state)))
    sites = [sequences[d][positions[d]] for d in present]
    if !state.link.ancestor
        inserted = inserted_regime(state.regimes, only(present))
        site = only(sites)
        return coalesce(site.regime, inserted) == inserted ?
            logpdf(coordinate_statdist(p, inserted), site.coordinates, Marginalise(quadrature_rule)) : -Inf
    end
    regime, transitions = state.regimes
    present_transitions = Union{Stay,Jump}[transitions[d] for d in present]
    all(coalesce(site.regime, destination(regime, transition)) == destination(regime, transition)
        for (site, transition) in zip(sites, present_transitions)) || return -Inf
    return logpdf(coordinate_stardist(p, ts[present], regime, present_transitions; quadrature_rule),
                  [site.coordinates for site in sites])
end

fragment_probability(tkf::TKF92, process, ts, from, to::TKF92State) =
    transition_probability(links(tkf), ts, from, to.link) * exp(fragment_regime_logpdf(process, column(to), to.regimes, ts))

transition_probability(tkf::TKF92, process, ts, from::TKF92State, to::TKF92State) =
    (1 - tkf.r) * fragment_probability(tkf, process, ts, from.link, to) + tkf.r * (from == to)
transition_probability(tkf::TKF92, process, ts, ::Start, to::TKF92State) =
    fragment_probability(tkf, process, ts, Start(), to)
transition_probability(tkf::TKF92, process, ts, from::TKF92State, ::End) =
    (1 - tkf.r) * transition_probability(links(tkf), ts, from.link, End())
transition_probability(tkf::TKF92, process, ts, ::Start, ::End) =
    transition_probability(links(tkf), ts, Start(), End())
transition_probability(tkf::TKF92, process, ts, from, to) = 0.0

link(::Start) = Start()
link(state::TKF92State) = state.link

with_row(::Nothing, link, process, ts, row) = [nothing]
function with_row((regime, transitions)::FragmentRegimes, link, process, ts, row)
    if row == 1
        link.ancestor && return [(ancestor_regime, transitions) for ancestor_regime in support(regime_statdist(process))]
        return transitions[insertion_branch(link)] isa Jump ? [(0, transitions)] : []
    end
    branch = row - 1
    link.ancestor && link.descendants[branch] || return [(regime, transitions)]
    return [(regime, Base.setindex(transitions, transition, branch))
            for transition in support(regime_transdist(process, ts[branch], regime))]
end

with_row(state::TKF92State{D}, process, ts, row, predecessors) where {D} =
    [TKF92State{D,fragment_regimes_type(process, D)}(state_link, regimes)
     for state_link in with_row(state.link, row, link.(predecessors))
     for regimes in with_row(state.regimes, state_link, process, ts, row)]

row_only_states(process, ts, row, predecessors) =
    [TKF92State{length(ts),fragment_regimes_type(process, length(ts))}(state_link, regimes)
     for state_link in row_only_links(length(ts), row, link.(predecessors))
     for regimes in support(fragment_regime_dist(process, column(state_link), ts))]

function AlignmentHMM(tkf::TKF92, process, ts::AbstractVector)
    State = TKF92State{length(ts),fragment_regimes_type(process, length(ts))}
    candidates = [State(link, regimes) for link in link_states(length(ts))
                  for regimes in support(fragment_regime_dist(process, column(link), ts))]
    regime_logpdfs = [fragment_regime_logpdf(process, column(state), state.regimes, ts) for state in candidates]
    states, regime_probabilities = candidates[isfinite.(regime_logpdfs)], exp.(filter(isfinite, regime_logpdfs))
    links_hmm = AlignmentHMM(links(tkf), ts)
    link_indices = Dict(link => index for (index, link) in enumerate(links_hmm.states))
    indices = [link_indices[state.link] for state in states]
    L = links_hmm.transitions
    return AlignmentHMM(states, L[1, indices] .* regime_probabilities,
                        (1 - tkf.r) .* L[indices, indices] .* permutedims(regime_probabilities) .+ tkf.r .* (states .== permutedims(states)),
                        (1 - tkf.r) .* L[indices, end], L[1, end])
end

AlignmentHMM(tkf::TKF92, ts::AbstractVector) = AlignmentHMM(tkf, nothing, ts)
