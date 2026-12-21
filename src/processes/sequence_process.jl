struct SequenceVariate <: VariateForm end

struct RegimeSequence{R<:AbstractVector{<:Union{Integer,Missing}},C<:AbstractVector} <: AbstractVector{RegimeState}
    regimes::R
    coordinates::C
    function RegimeSequence(regimes::R, coordinates::C) where {R<:AbstractVector{<:Union{Integer,Missing}},C<:AbstractVector}
        length(regimes) == length(coordinates) || throw(DimensionMismatch("regimes and coordinates must have equal length"))
        new{R,C}(regimes, coordinates)
    end
end
RegimeSequence(sites::AbstractVector{<:RegimeState}) =
    RegimeSequence([site.regime for site in sites], [site.coordinates for site in sites])

Base.size(s::RegimeSequence) = size(s.regimes)
Base.getindex(s::RegimeSequence, i::Int) = RegimeState(s.regimes[i], s.coordinates[i])
Base.getindex(s::RegimeSequence, indices::AbstractVector{<:Integer}) =
    RegimeSequence(s.regimes[indices], s.coordinates[indices])

struct SequenceProcess{I<:TKF92,R<:RegimeProcess} <: AbstractProcess{Distribution{SequenceVariate,ValueSupport},Distribution{SequenceVariate,ValueSupport}}
    indel_model::I
    site_process::R
end
SequenceProcess(indel_model::TKF92, site_process::AbstractProcess) = SequenceProcess(indel_model, ProductProcess(site_process))

stationary_coordinates(rng::AbstractRNG, p::RegimeProcess, regime::Integer) = rand(rng, coordinate_statdist(p, regime))

struct SequenceStationary{P<:SequenceProcess} <: Distribution{SequenceVariate,ValueSupport}
    process::P
end
statdist(sp::SequenceProcess) = SequenceStationary(sp)

function Base.rand(rng::AbstractRNG, d::SequenceStationary)
    (; indel_model, site_process) = d.process
    path = rand(rng, AlignmentHMM(indel_model, site_process, Float64[]))
    regimes = Int[ancestral_regime(state.regimes) for state in path]
    return RegimeSequence(regimes, [stationary_coordinates(rng, site_process, regime) for regime in regimes])
end

struct SequenceTransition{P<:SequenceProcess,T<:Real,A<:RegimeSequence,M<:AlignmentHMM,Q<:AlignmentPosterior} <: Distribution{SequenceVariate,ValueSupport}
    process::P
    t::T
    ancestor::A
    model::M
    posterior::Q
end

struct PinnedRegimeEmissions{S,R} <: ColumnEmissions{ULogarithmic{Float64}}
    states::S
    regimes::R
end

Distributions.pdf(e::PinnedRegimeEmissions, s, (i,)) =
    ancestral_regime(e.states[s].state.regimes) == e.regimes[i] ? one(ULogarithmic{Float64}) : zero(ULogarithmic{Float64})

function transdist(sp::SequenceProcess, t, ancestor::RegimeSequence{<:AbstractVector{<:Integer}})
    model = AlignmentHMM(sp.indel_model, sp.site_process, [t])
    observed = marginal(model, (1,))
    posterior = AlignmentPosterior(observed, PinnedRegimeEmissions(observed.states, ancestor.regimes), (length(ancestor),))
    return SequenceTransition(sp, t, ancestor, model, posterior)
end

function descendant_site(rng::AbstractRNG, p::RegimeProcess, t, state::TKF92State, ancestor_site, branch)
    if !first(column(state))
        regime = inserted_regime(state.regimes, branch)
        return RegimeState(regime, stationary_coordinates(rng, p, regime))
    end
    (; regime, coordinates) = ancestor_site
    transition = branch_transition(state.regimes, branch)
    return RegimeState(destination(regime, transition), rand(rng, coordinate_transdist(p, t, coordinates, regime, transition)))
end

function Base.rand(rng::AbstractRNG, d::SequenceTransition)
    (; process, t, ancestor, model, posterior) = d
    path = rand(rng, PathConditional(model, (1,), rand(rng, posterior)))
    sites = [descendant_site(rng, process.site_process, t, state, first(column(state)) ? ancestor[first(pos)] : nothing, 1)
             for (state, pos) in zip(path, site_positions(path)) if last(column(state))]
    return RegimeSequence(sites)
end

function rand_with_alignment(rng::AbstractRNG, d::StarDistribution{<:SequenceProcess})
    (; indel_model, site_process) = d.process
    alignment_path = rand(rng, AlignmentHMM(indel_model, site_process, d.ts))
    ancestor_sites = [first(column(state)) ?
                      RegimeState(ancestral_regime(state.regimes), stationary_coordinates(rng, site_process, ancestral_regime(state.regimes))) :
                      nothing for state in alignment_path]
    descendants = [RegimeSequence([descendant_site(rng, site_process, t, state, ancestor_site, branch)
                                   for (state, ancestor_site) in zip(alignment_path, ancestor_sites) if column(state)[branch + 1]])
                   for (branch, t) in enumerate(d.ts)]
    return (; alignment_path, ancestor=RegimeSequence(RegimeState[site for site in ancestor_sites if site !== nothing]), descendants)
end
rand_with_alignment(d::StarDistribution{<:SequenceProcess}) = rand_with_alignment(Random.default_rng(), d)

Base.rand(rng::AbstractRNG, d::StarDistribution{<:SequenceProcess}) = rand_with_alignment(rng, d).descendants

struct RegimeColumnEmission{N,P}
    stayed::NTuple{N,Bool} # descendants whose site didn't get reset
    stardist_pdfs::Array{P,N}
    statdist_pdfs::Vector{Tuple{Int,Vector{P}}}
end

function column_emission(stardist_tables, statdist_tables, o::ObservedState{<:TKF92State{N}}) where {N}
    state = o.state
    present = Base.tail(column(state))
    lengths = ntuple(d -> length(first(statdist_tables)[d]), N)
    if state.link.ancestor
        regime, transitions = state.regimes
        regimes = ntuple(d -> present[d] ? destination(regime, transitions[d]) : 0, N)
        stayed = ntuple(d -> present[d] && transitions[d].kind == Stay, N)
        stardist_pdfs = reshape(stardist_tables[regime][stayed], ntuple(d -> stayed[d] ? lengths[d] : 1, N))
    else
        regimes = ntuple(d -> present[d] ? inserted_regime(state.regimes, d) : 0, N)
        stayed = ntuple(_ -> false, N)
        stardist_pdfs = ones(ULogarithmic{Float64}, ntuple(_ -> 1, N))
    end
    statdist_pdfs = [(d, statdist_tables[regimes[d]][d]) for d in findall(present) if !stayed[d]]
    P = promote_type(eltype(stardist_pdfs), (eltype(pdfs) for (_, pdfs) in statdist_pdfs)...)
    return RegimeColumnEmission(stayed, convert(Array{P,N}, stardist_pdfs), Tuple{Int,Vector{P}}[statdist_pdfs...])
end

struct RegimeColumnEmissions{P,E<:RegimeColumnEmission{<:Any,P}} <: ColumnEmissions{P}
    columns::Vector{E}
end
RegimeColumnEmissions(columns::Vector{E}) where {N,P,E<:RegimeColumnEmission{N,P}} = RegimeColumnEmissions{P,E}(columns)

Distributions.pdf(emissions::RegimeColumnEmissions, s, positions) = column_pdf(emissions.columns[s - 1], positions)

stardist_index(e::RegimeColumnEmission, positions) = CartesianIndex(map((position, stayed) -> stayed ? position : 1, positions, e.stayed))

column_pdf(e::RegimeColumnEmission, positions) =
    prod((pdfs[positions[d]] for (d, pdfs) in e.statdist_pdfs); init=e.stardist_pdfs[stardist_index(e, positions)])

struct AncestorRowEmissions{Q<:RegimeStarQuadrature,P}
    quadrature::Q
    positions::P
end

struct DescendantRowEmissions{Q<:RegimeStarQuadrature,O,S}
    quadrature::Q
    row::Int
    others::O
    stays::S
end

regime_column_at(state, position) =
    ((regime, descendants, transitions) = regime_column(state); (regime, descendants, transitions, [position[d] for d in descendants]))

Distributions.pdf(e::AncestorRowEmissions, state, k, i) = column_pdf(e.quadrature, regime_column_at(state, e.positions[k])...)

function Distributions.pdf(e::DescendantRowEmissions, state, k, i)
    column(state)[e.row] || return e.others[k]
    d = e.row - 1
    regime, transitions = state.regimes
    transition = transitions[d]
    jump = e.quadrature.statdist_pdfs[destination(regime, transition)][d][i]
    state.link.ancestor || return jump
    return transition.kind == Stay ? e.stays[regime][k, i] : e.others[k] * jump
end

function row_column_emissions(q::RegimeStarQuadrature, alignment_path, row)
    observed_path = filter(any ∘ column, [drop_row(state, row) for state in alignment_path])
    positions = [Base.tail(position) for position in site_positions(observed_path)]
    row == 1 && return AncestorRowEmissions(q, positions)
    columns = [regime_column_at(state, position) for (state, position) in zip(observed_path, positions)]
    return DescendantRowEmissions(q, row, [column_pdf(q, column...) for column in columns],
                                  [stay_pdfs(q, regime, columns, row - 1) for regime in eachindex(q.quadratures)])
end

function column_emissions(sp::SequenceProcess, ts::AbstractVector{<:Real}, sequences::AbstractVector, model::AlignmentHMM;
                          quadrature_rule::QuadratureRule=Grid())
    p = sp.site_process
    N = length(ts)
    stardist_tables = [Dict(stayed => stardist_pdfs(p, ts, sequences, regime, findall(stayed); quadrature_rule)
                            for stayed in Iterators.product(ntuple(_ -> (false, true), N)...))
                       for regime in eachindex(p.regimes)]
    statdist_tables = [[statdist_pdfs(p, sequence, regime; quadrature_rule) for sequence in sequences] for regime in eachindex(p.regimes)]
    P = promote_type((eltype(table) for tables in stardist_tables for table in values(tables))...,
                     (eltype(table) for tables in statdist_tables for table in tables)...)
    stardist_tables = [Dict(stayed => AbstractArray{P}(table) for (stayed, table) in tables) for tables in stardist_tables]
    statdist_tables = [[convert(Vector{P}, table) for table in tables] for tables in statdist_tables]
    return RegimeColumnEmissions([column_emission(stardist_tables, statdist_tables, state) for state in model.states[2:end-1]])
end

function AlignmentPosterior(sp::SequenceProcess, ts::AbstractVector{<:Real}, sequences::AbstractVector;
                            quadrature_rule::QuadratureRule=Grid())
    model = marginal(AlignmentHMM(sp.indel_model, sp.site_process, ts), ntuple(d -> d + 1, length(ts)))
    return AlignmentPosterior(model, column_emissions(sp, ts, sequences, model; quadrature_rule), Tuple(length.(sequences)))
end

function Distributions.logpdf(d::StarDistribution{<:SequenceProcess}, descendants::AbstractVector{<:RegimeSequence})
    model = marginal(AlignmentHMM(d.process.indel_model, d.process.site_process, d.ts), ntuple(k -> k + 1, length(d.ts)))
    return log_evidence(model, column_emissions(d.process, d.ts, descendants, model; d.quadrature_rule), Tuple(length.(descendants)))
end
