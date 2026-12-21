abstract type AlignmentState end
function column end

struct Start <: AlignmentState end
struct End <: AlignmentState end

predecessor(pos, state) = pos - CartesianIndex(column(state))
predecessor(pos, ::Union{Start,End}) = pos

Alignment(path::AbstractVector{S}) where {S<:AlignmentState} =
    Alignment(BitMatrix(reduce(hcat, collect.(column.(path)); init=falses(num_rows(S), 0))))

site_positions(path::AbstractVector{S}) where {S<:AlignmentState} =
    accumulate((pos, state) -> pos .+ column(state), path; init=ntuple(_ -> 0, num_rows(S)))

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
    all(≥(-eps()), full) || throw(ArgumentError("transition probabilities must be nonnegative"))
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
    all(state -> haskey(index, state), path) || return -Inf
    indices = [1; [index[state] for state in path]; length(model.states)]
    return sum(log(model.transitions[from, to]) for (from, to) in zip(indices[1:end-1], indices[2:end]))
end

struct AlignmentPosterior{M<:AlignmentHMM,T<:AbstractArray,L<:Real} <: DiscreteDistribution{PathVariate}
    model::M
    forward_matrix::T
    evidence::L
end

abstract type ColumnEmissions{P} end

function AlignmentPosterior!(table::AbstractArray, model::AlignmentHMM, emissions::ColumnEmissions,
                             state_sets=[eachindex(model.states)], set_at=pos -> 1)
    lattice = CartesianIndices(size(table)[1:end-1])
    origin = first(lattice)
    ending = length(model.states)
    offsets = [predecessor(origin, state) - origin for state in model.states]
    incoming = permutedims(model.transitions)
    groups = [findall(==(offset), offsets[2:ending-1]) .+ 1 for offset in unique(offsets[2:ending-1])]
    sources = [filter(!=(ending), collect(states)) for states in state_sets]
    targets = [[intersect(group, states) for group in groups] for states in state_sets]
    table .= zero(eltype(table))
    table[origin, 1] = one(eltype(table))
    for pos in lattice, (group, into) in zip(groups, targets[set_at(pos)])
        previous = pos + offsets[first(group)]
        previous in lattice || continue
        from = sources[set_at(previous)]
        cell = view(table, pos, into)
        mul!(cell, view(incoming, into, from), view(table, previous, from))
        for (k, s) in enumerate(into)
            cell[k] *= pdf(emissions, s, Tuple(pos - origin))
        end
    end
    for pos in lattice
        from = sources[set_at(pos)]
        mul!(view(table, pos, ending:ending), view(incoming, ending:ending, from), view(table, pos, from))
    end
    return AlignmentPosterior(model, table, table[last(lattice), ending])
end

AlignmentPosterior(model::AlignmentHMM, emissions::ColumnEmissions{P}, lengths::Tuple) where {P} =
    AlignmentPosterior!(zeros(promote_type(P, ULogarithmic{eltype(model.transitions)}), (lengths .+ 1)..., length(model.states)), model, emissions)

log_evidence(posterior::AlignmentPosterior) = log(posterior.evidence)
log_evidence(model::AlignmentHMM, emissions::ColumnEmissions, lengths::Tuple) = log_evidence(AlignmentPosterior(model, emissions, lengths))

function Base.rand(rng::AbstractRNG, posterior::AlignmentPosterior{<:AlignmentHMM{S}}) where {S}
    model, table = posterior.model, posterior.forward_matrix
    pos = last(CartesianIndices(size(table)[1:end-1]))
    s = length(model.states)
    path = S[]
    while !(model.states[s] isa Start)
        model.states[s] isa End || push!(path, model.states[s])
        pos = predecessor(pos, model.states[s])
        weights = [model.states[source] isa End ? zero(table[pos, source]) : table[pos, source] * model.transitions[source, s] for source in eachindex(model.states)]
        s = rand(rng, Categorical(float.(weights ./ sum(weights))))
    end
    return reverse!(path)
end

function posterior_marginals!(backward_matrix::AbstractArray, posterior::AlignmentPosterior, emissions::ColumnEmissions)
    (; model, forward_matrix, evidence) = posterior
    lattice = CartesianIndices(size(forward_matrix)[1:end-1])
    origin = first(lattice)
    ending = length(model.states)
    emitting = 2:ending - 1
    offsets = [predecessor(origin, state) - origin for state in model.states]
    transitions = model.transitions
    outgoing = zeros(eltype(backward_matrix), ending)
    flows = zeros(eltype(backward_matrix), ending, ending)
    backward_matrix .= zero(eltype(backward_matrix))
    backward_matrix[last(lattice), :] .= transitions[:, end]
    for pos in reverse(lattice)
        pos == last(lattice) && continue
        for t in emitting
            next = pos - offsets[t]
            outgoing[t] = next in lattice ? pdf(emissions, t, Tuple(next - origin)) * backward_matrix[next, t] : zero(evidence)
        end
        mul!(view(backward_matrix, pos, :), view(transitions, :, emitting), view(outgoing, emitting))
        flows .+= view(forward_matrix, pos, :) .* transpose(outgoing)
    end
    flows[:, end] .= forward_matrix[last(lattice), :]
    flows[end, end] = zero(evidence)
    transition_counts = float.(flows .* transitions ./ evidence)
    return (; backward_matrix, transition_counts)
end
