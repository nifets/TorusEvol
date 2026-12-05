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
function transdist(sp::SequenceProcess, t, ancestor::RegimeSequence{<:AbstractVector{<:Integer}})
    model = AlignmentHMM(sp.indel_model, sp.site_process, [t])
    observed = marginal(model, (1,))
    pinned_regimes(s, (i,)) = ancestral_regime(observed.states[s].state.regimes) == ancestor.regimes[i] ? 0.0 : -Inf
    posterior = AlignmentPosterior(observed, pinned_regimes, (length(ancestor),))
    return SequenceTransition(sp, t, ancestor, model, posterior)
end

function descendant_site(rng::AbstractRNG, p::RegimeProcess, t, state::TKF92State, ancestor, i)
    if !first(column(state))
        regime = inserted_regime(state.regimes, 1)
        return RegimeState(regime, stationary_coordinates(rng, p, regime))
    end
    (; regime, coordinates) = ancestor[i]
    transition = branch_transition(state.regimes, 1)
    return RegimeState(destination(regime, transition), rand(rng, coordinate_transdist(p, t, coordinates, regime, transition)))
end

function Base.rand(rng::AbstractRNG, d::SequenceTransition)
    (; process, t, ancestor, model, posterior) = d
    path = rand(rng, PathConditional(model, (1,), rand(rng, posterior)))
    sites = [descendant_site(rng, process.site_process, t, state, ancestor, first(pos))
             for (state, pos) in zip(path, site_positions(path)) if last(column(state))]
    return RegimeSequence(sites)
end

function AlignmentPosterior(sp::SequenceProcess, ts::AbstractVector{<:Real}, sequences::AbstractVector;
                            quadrature_rule::QuadratureRule=Grid())
    p = sp.site_process
    model = marginal(AlignmentHMM(sp.indel_model, p, ts), ntuple(d -> d + 1, length(ts)))
    quadratures = [ntuple(c -> StarQuadrature(regime[c], ts, [[site.coordinates[c] for site in sequence] for sequence in sequences]; quadrature_rule), length(regime))
                   for regime in p.regimes]
    marginalise = Marginalise(quadrature_rule)
    stationary = [[[logpdf(coordinate_statdist(p, regime), site.coordinates, marginalise) for site in sequence] for sequence in sequences]
                  for regime in eachindex(p.regimes)]
    N = length(ts)
    star_logpdf_tables = [Dict(shared => sum(reshape(star_logpdfs(quadrature, findall(shared)), ntuple(d -> shared[d] ? length(sequences[d]) : 1, N))
                                for quadrature in regime_quadratures)
                  for shared in Iterators.product(ntuple(_ -> (false, true), N)...))
             for regime_quadratures in quadratures]
    emissions = [column_emission(p, star_logpdf_tables, stationary, sequences, state) for state in model.states[2:end-1]]
    observed_column_logpdf(s, positions) = column_logpdf(emissions[s - 1], positions)
    return AlignmentPosterior(model, observed_column_logpdf, Tuple(length.(sequences)))
end

Distributions.logpdf(d::StarDistribution{<:SequenceProcess}, descendants::AbstractVector{<:RegimeSequence}) =
    AlignmentPosterior(d.process, d.ts, descendants; d.quadrature_rule).log_evidence
