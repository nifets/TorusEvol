struct SequenceVariate <: VariateForm end

struct RegimeSequence{C<:AbstractVector} <: AbstractVector{NamedTuple{(:regime, :coordinates)}}
    regimes::Vector{Int}
    coordinates::C
    function RegimeSequence(regimes::AbstractVector{<:Integer}, coordinates::C) where {C<:AbstractVector}
        length(regimes) == length(coordinates) || throw(DimensionMismatch("regimes and coordinates must have equal length"))
        new{C}(collect(Int, regimes), coordinates)
    end
end
RegimeSequence(sites::AbstractVector{<:NamedTuple{(:regime, :coordinates)}}) =
    RegimeSequence(Int[site.regime for site in sites], [site.coordinates for site in sites])

Base.size(s::RegimeSequence) = size(s.regimes)
Base.getindex(s::RegimeSequence, i::Int) = (; regime=s.regimes[i], coordinates=s.coordinates[i])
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
function transdist(sp::SequenceProcess, t, ancestor::RegimeSequence)
    model = AlignmentHMM(sp.indel_model, sp.site_process, [t])
    pinned_regimes(o, (i,)) = ancestral_regime(o.state.regimes) == ancestor.regimes[i] ? 0.0 : -Inf
    posterior = AlignmentPosterior(marginalise(model, (1,)), pinned_regimes, (length(ancestor),))
    return SequenceTransition(sp, t, ancestor, model, posterior)
end

function descendant_site(rng::AbstractRNG, p::RegimeProcess, t, state::TKF92State, ancestor, i)
    if !first(column(state))
        regime = inserted_regime(state.regimes, 1)
        return (; regime, coordinates=stationary_coordinates(rng, p, regime))
    end
    (; regime, coordinates) = ancestor[i]
    transition = branch_transition(state.regimes, 1)
    return (; regime=destination(regime, transition), coordinates=rand(rng, coordinate_transdist(p, t, coordinates, regime, transition)))
end

function Base.rand(rng::AbstractRNG, d::SequenceTransition)
    (; process, t, ancestor, model, posterior) = d
    path = rand(rng, PathConditional(model, (1,), rand(rng, posterior)))
    sites = [descendant_site(rng, process.site_process, t, state, ancestor, first(pos))
             for (state, pos) in zip(path, site_positions(path)) if last(column(state))]
    return RegimeSequence(Int[site.regime for site in sites], [site.coordinates for site in sites])
end

function AlignmentPosterior(sp::SequenceProcess, ts::AbstractVector{<:Real}, sequences::AbstractVector;
                            quadrature_rule::QuadratureRule=Grid())
    model = AlignmentHMM(sp.indel_model, sp.site_process, ts)
    observed_column_logpdf(o, positions) = column_logpdf(sp.site_process, ts, sequences, o, positions; quadrature_rule)
    return AlignmentPosterior(marginalise(model, ntuple(d -> d+1, length(ts))), observed_column_logpdf, Tuple(length.(sequences)))
end

Distributions.logpdf(d::StarDistribution{<:SequenceProcess}, descendants::AbstractVector) =
    AlignmentPosterior(d.process, d.ts, descendants; d.quadrature_rule).log_evidence

function Base.rand(rng::AbstractRNG, d::StarDistribution{<:SequenceProcess})
    ancestor = rand(rng, statdist(d.process))
    return [rand(rng, transdist(d.process, t, ancestor)).coordinates for t in d.ts]
end

Distributions.logpdf(d::StarDistribution{<:SequenceProcess}, descendants::AbstractVector) =
    AlignmentPosterior(d.process, d.ts, descendants).log_evidence

function Base.rand(rng::AbstractRNG, d::StarDistribution{<:SequenceProcess})
    ancestor = rand(rng, statdist(d.process))
    return [rand(rng, transdist(d.process, t, ancestor)).coordinates for t in d.ts]
end
