abstract type AlignmentState end
function column end

struct Start <: AlignmentState end
struct End <: AlignmentState end

predecessor(pos, state) = pos - CartesianIndex(column(state))
predecessor(pos, ::Union{Start,End}) = pos

Alignment(path::AbstractVector{S}) where {S<:AlignmentState} =
    Alignment(BitMatrix(reduce(hcat, collect.(column.(path)); init=falses(num_sequences(S), 0))))

site_positions(path::AbstractVector{S}) where {S<:AlignmentState} =
    accumulate((pos, state) -> pos .+ column(state), path; init=ntuple(_ -> 0, num_sequences(S)))

struct PathVariate <: VariateForm end

struct AlignmentHMM{S<:AlignmentState,T<:Real} <: DiscreteDistribution{PathVariate}
    states::Vector{Union{Start,S,End}}
    transitions::Matrix{T}
end

function AlignmentHMM(states::AbstractVector{S}, p_start::AbstractVector{<:Real},
                      transitions::AbstractMatrix{<:Real}, p_end::AbstractVector{<:Real},
                      p_empty::Real) where {S<:AlignmentState}
    n = length(states)
    full = [0 p_start' p_empty
            zeros(n) transitions p_end
            0 zeros(n)' 1]
    all(≥(0), full) || throw(ArgumentError("transition probabilities must be nonnegative"))
    all(≈(1), sum(full; dims=2)) || throw(ArgumentError("transition probabilities must sum to 1 per state"))
    return AlignmentHMM{S,eltype(full)}(Union{Start,S,End}[Start(); states; End()], full)
end

function Base.rand(rng::AbstractRNG, model::AlignmentHMM{S}) where {S}
    s=1
    path = S[]
    while true
        s = rand(rng, Categorical(model.transitions[s, :]))
        model.states[s] isa End && return path
        push!(path, model.states[s])
    end
end

function Distributions.logpdf(model::AlignmentHMM, path::AbstractVector{<:AlignmentState})
    index = Dict(state => s for (s, state) in enumerate(model.states))
    indices = [1; [index[state] for state in path]; length(model.states)]
    return sum(log(model.transitions[from, to]) for (from, to) in zip(indices[1:end-1], indices[2:end]))
end

struct AlignmentPosterior{M<:AlignmentHMM,T<:AbstractArray,L<:Real} <: DiscreteDistribution{PathVariate}
    model::M
    forward_matrix::T
    log_evidence::L # P(data | model)
end

# forward algorithm
# logp_emission(state, pos)::Real
function AlignmentPosterior(model::AlignmentHMM, logp_emission, lengths::Tuple)
    lP = log.(model.transitions)
    lattice = CartesianIndices(lengths .+ 1)
    table = fill(convert(eltype(lP), -Inf), size(lattice)..., length(model.states))
    table[first(lattice), 1] = 0 # first state is Start
    for pos in lattice, (s, state) in enumerate(model.states)
        state isa Start && continue
        prev = predecessor(pos, state)
        prev in lattice || continue
        lp_emission = state isa End ? 0.0 : logp_emission(state, Tuple(pos - first(lattice)))
        table[pos, s] = @views logsumexp(table[prev, :] .+ lP[:, s]) + lp_emission
    end
    return AlignmentPosterior(model, table, table[last(lattice), length(model.states)])
end

# backward algorithm
function Base.rand(rng::AbstractRNG,
    posterior::AlignmentPosterior{<:AlignmentHMM{S}}) where {S}
    model, table = posterior.model, posterior.forward_matrix
    lP = log.(model.transitions)
    pos = last(CartesianIndices(size(table)[1:end-1]))
    s = length(model.states)
    path = S[]
    while !(model.states[s] isa Start)
        model.states[s] isa End || push!(path, model.states[s])
        pos = predecessor(pos, model.states[s])
        s = rand(rng, Categorical(softmax(table[pos, :] .+ lP[:, s])))
    end
    return reverse!(path)
end
