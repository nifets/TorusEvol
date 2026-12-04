struct SequenceVariate <: VariateForm end

struct SequenceProcess{I<:TKF92,R<:RegimeProcess} <: AbstractProcess{Distribution{SequenceVariate,ValueSupport},Distribution{SequenceVariate,ValueSupport}}
    indel_model::I
    site_process::R
end
SequenceProcess(indel_model::TKF92, site_process::AbstractProcess) = SequenceProcess(indel_model, ProductProcess(site_process))

stationary_site(rng::AbstractRNG, p::RegimeProcess, regime::Integer) =
    (regime, rand(rng, coordinate_statdist(p, regime))...)

struct SequenceStationary{P<:SequenceProcess} <: Distribution{SequenceVariate,ValueSupport}
    process::P
end
statdist(sp::SequenceProcess) = SequenceStationary(sp)

function Base.rand(rng::AbstractRNG, d::SequenceStationary)
    (; indel_model, site_process) = d.process
    path = rand(rng, AlignmentHMM(indel_model, site_process, Float64[]))
    return [stationary_site(rng, site_process, ancestral_regime(state.regimes)) for state in path]
end

struct SequenceTransition{P<:SequenceProcess,T<:Real,A<:AbstractVector{<:Tuple},M<:AlignmentHMM,Q<:AlignmentPosterior} <: Distribution{SequenceVariate,ValueSupport}
    process::P
    t::T
    ancestor::A
    model::M
    posterior::Q
end
function transdist(sp::SequenceProcess, t, ancestor::AbstractVector{<:Tuple})
    model = AlignmentHMM(sp.indel_model, sp.site_process, [t])
    pinned_regimes(o, (i,)) = ancestral_regime(o.state.regimes) == first(ancestor[i]) ? 0.0 : -Inf
    posterior = AlignmentPosterior(marginalise(model, (1,)), pinned_regimes, (length(ancestor),))
    return SequenceTransition(sp, t, ancestor, model, posterior)
end

function descendant_site(rng::AbstractRNG, p::RegimeProcess, t, state::TKF92State, ancestor, i)
    first(column(state)) || return stationary_site(rng, p, inserted_regime(state.regimes, 1))
    regime, coords = first(ancestor[i]), Base.tail(ancestor[i])
    trans = branch_transition(state.regimes, 1)
    return (destination(regime, trans), rand(rng, coordinate_transdist(p, t, coords, regime, trans))...)
end

function Base.rand(rng::AbstractRNG, d::SequenceTransition)
    (; process, t, ancestor, model, posterior) = d
    path = rand(rng, PathConditional(model, (1,), rand(rng, posterior)))
    return [descendant_site(rng, process.site_process, t, state, ancestor, first(pos))
            for (state, pos) in zip(path, site_positions(path)) if last(column(state))]
end
