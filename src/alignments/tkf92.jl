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
num_sequences(::Type{<:TKF92State{D}}) where {D} = D + 1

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
    ps = [pdf(regimes, regime) * prod(pdf(transition_dist(present, t, regime), transition)
                                      for (present, t, transition) in zip(descs, ts, transitions); init=1.0)
          for (regime, transitions) in fragment_regimes]
    return LabelledCategorical(fragment_regimes, ps)
end

ancestral_regime((ancestor, transitions)) = ancestor
branch_transition((ancestor, transitions), branch) = transitions[branch]
inserted_regime((ancestor, transitions), branch) = transitions[branch].destination

struct ColumnEmission{N}
    present::NTuple{N,Bool}
    logpdfs::Array{Float64,N}
end

function column_emission(p::RegimeProcess, star_logpdf_tables::AbstractVector{<:AbstractDict{NTuple{N,Bool},Array{Float64,N}}}, stationary, sequences, o::ObservedState{<:TKF92State{N}}) where {N}
    state = o.state
    present = Base.tail(column(state))
    if state.link.ancestor
        regime, transitions = state.regimes
        regimes = ntuple(d -> present[d] ? destination(regime, transitions[d]) : 0, N)
        shared = filter(d -> present[d] && transitions[d] isa Stay, 1:N)
        star = star_logpdf_tables[regime][ntuple(d -> d in shared, N)]
    else
        regimes = ntuple(d -> present[d] ? inserted_regime(state.regimes, d) : 0, N)
        shared = Int[]
        star = zeros(ntuple(_ -> 1, N))
    end
    axis(values, d) = reshape(values, ntuple(k -> k == d ? length(values) : 1, N))
    independent = [axis(stationary[regimes[d]][d], d) for d in findall(present) if !(d in shared)]
    pinned = [axis([coalesce(r, regimes[d]) == regimes[d] ? 0.0 : -Inf for r in sequences[d].regimes], d) for d in findall(present)]
    return ColumnEmission(present, reduce((table, terms) -> table .+ terms, [independent; pinned]; init=star))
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

function AlignmentHMM(tkf::TKF92, process, ts::AbstractVector)
    links_hmm = AlignmentHMM(links(tkf), ts)
    A = links_hmm.transitions
    finish = length(links_hmm.states)
    options(link) = let dist = fragment_regime_dist(process, column(link), ts)
        [(regimes, p) for (regimes, p) in zip(support(dist), probs(dist)) if p > 0]
    end
    State = TKF92State{length(ts),fragment_regimes_type(process, length(ts))}
    entries = [(s, State(link, regimes), p)
               for (s, link) in enumerate(links_hmm.states) if link isa TKF91State
               for (regimes, p) in options(link)]
    indices, states, weights = getindex.(entries, 1), getindex.(entries, 2), getindex.(entries, 3)
    p_start = A[1, indices] .* weights
    transitions = [(1 - tkf.r) * A[from, to] * weight + tkf.r * (i == j)
                   for (i, from) in enumerate(indices), (j, (to, weight)) in enumerate(zip(indices, weights))]
    p_end = (1 - tkf.r) .* A[indices, finish]
    return AlignmentHMM(states, p_start, transitions, p_end, A[1, finish])
end

AlignmentHMM(tkf::TKF92, ts::AbstractVector) = AlignmentHMM(tkf, nothing, ts)
