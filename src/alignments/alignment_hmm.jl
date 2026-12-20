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
    log_evidence::L # P(data | model)
end

# forward algorithm
# column_logpdf(state index, pos)::Real
function AlignmentPosterior!(table::AbstractArray{<:Real}, model::AlignmentHMM, column_logpdf)
    lattice = CartesianIndices(size(table)[1:end-1])
    table .= -Inf
    table[first(lattice), 1] = 0 # first state is Start
    offset(s) = predecessor(first(lattice), model.states[s])
    groups = [(; states, transitions=permutedims(model.transitions[:, states]), sums=zeros(eltype(table), length(states)))
              for states in (filter(s -> offset(s) == o, 2:length(model.states)) for o in unique(offset.(2:length(model.states))))]
    scaled = zeros(eltype(table), length(model.states))
    lp_column(s, pos) = model.states[s] isa End ? 0.0 : column_logpdf(s, Tuple(pos - first(lattice)))
    for pos in lattice
        for (; states, transitions, sums) in groups
            prev = predecessor(pos, model.states[first(states)])
            prev in lattice || continue
            previous = @view table[prev, :]
            shift = maximum(previous)
            isfinite(shift) || continue
            mul!(sums, transitions, scaled .= exp.(previous .- shift))
            for (k, s) in enumerate(states)
                table[pos, s] = log(sums[k]) + shift + lp_column(s, pos)
            end
        end
    end
    return AlignmentPosterior(model, table, table[last(lattice), length(model.states)])
end

# sparse forward algorithm over only possible_states(pos)
function AlignmentPosterior!(table::AbstractArray{<:Real}, model::AlignmentHMM, column_logpdf, possible_states)
    lattice = CartesianIndices(size(table)[1:end-1])
    origin = first(lattice)
    offsets = [predecessor(origin, state) - origin for state in model.states]
    scaled = similar(table)
    shifts = similar(table, size(lattice))
    function scale!(pos)
        shift = maximum(source -> table[pos, source], possible_states(pos); init=oftype(first(table), -Inf))
        shifts[pos] = shift
        for source in possible_states(pos)
            scaled[pos, source] = isfinite(shift) ? exp(table[pos, source] - shift) : zero(shift)
        end
    end
    function incoming(pos, s)
        isfinite(shifts[pos]) || return shifts[pos]
        total = zero(shifts[pos])
        for source in possible_states(pos)
            total += scaled[pos, source] * model.transitions[source, s]
        end
        return iszero(total) ? oftype(total, -Inf) : shifts[pos] + log(total)
    end
    table .= -Inf
    table[origin, 1] = 0
    for pos in lattice
        for s in possible_states(pos)
            s == 1 && continue
            previous = pos + offsets[s]
            previous in lattice && (table[pos, s] = column_logpdf(s, Tuple(pos - origin)) + incoming(previous, s))
        end
        scale!(pos)
    end
    return AlignmentPosterior(model, table, incoming(last(lattice), length(model.states)))
end

AlignmentPosterior(model::AlignmentHMM, column_logpdf, lengths::Tuple) =
    AlignmentPosterior!(zeros(eltype(model.transitions), (lengths .+ 1)..., length(model.states)), model, column_logpdf)

abstract type ColumnEmissions{T<:Real} end

AlignmentPosterior(model::AlignmentHMM, column_logpdf::ColumnEmissions{T}, lengths::Tuple) where {T} =
    AlignmentPosterior!(zeros(T, (lengths .+ 1)..., length(model.states)), model, column_logpdf)

log_evidence(model::AlignmentHMM, column_logpdf, lengths::Tuple) = AlignmentPosterior(model, column_logpdf, lengths).log_evidence

# backward sampling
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

function posterior_marginals!(backward_matrix::AbstractArray{Float64}, posterior::AlignmentPosterior, column_logpdf)
    (; model, forward_matrix, log_evidence) = posterior
    lattice = CartesianIndices(size(forward_matrix)[1:end-1])
    origin = first(lattice)
    num_states = length(model.states)
    offsets = [CartesianIndex(column(state)) for state in model.states[2:end-1]]
    groups = [(; offset, indices, transitions=model.transitions[:, indices], unweighted_counts=zeros(num_states, length(indices)), logpdfs=zeros(length(indices)))
              for (offset, indices) in ((o, [s + 1 for s in eachindex(offsets) if offsets[s] == o]) for o in unique(offsets))]
    accumulated, sums, scaled_forward = fill(-Inf, num_states), zeros(num_states), zeros(num_states)
    backward_matrix .= -Inf
    backward_matrix[last(lattice), :] .= log.(model.transitions[:, num_states])
    for pos in Iterators.drop(reverse(lattice), 1)
        accumulated .= -Inf
        forward_shift = maximum(@view forward_matrix[pos, :])
        scaled_forward .= exp.(@view(forward_matrix[pos, :]) .- forward_shift)
        for (; offset, indices, transitions, unweighted_counts, logpdfs) in groups
            next = pos + offset
            next in lattice || continue
            map!(s -> column_logpdf(s, Tuple(next - origin)) + backward_matrix[next, s], logpdfs, indices)
            shift = maximum(logpdfs)
            isfinite(shift) || continue
            mul!(sums, transitions, logpdfs .= exp.(logpdfs .- shift))
            accumulated .= logaddexp.(accumulated, log.(sums) .+ shift)
            isfinite(forward_shift) && BLAS.ger!(exp(forward_shift + shift - log_evidence), scaled_forward, logpdfs, unweighted_counts)
        end
        backward_matrix[pos, :] .= accumulated
    end
    transition_counts = zeros(num_states, num_states)
    for (; indices, transitions, unweighted_counts) in groups
        transition_counts[:, indices] .= transitions .* unweighted_counts
    end
    emitting = 1:num_states-1
    transition_counts[emitting, num_states] .= exp.(forward_matrix[last(lattice), emitting] .+ log.(model.transitions[emitting, num_states]) .- log_evidence)
    return (; backward_matrix, transition_counts)
end

function expected_logjoint(model::AlignmentHMM, column_logpdf, posterior::AlignmentPosterior,
                           backward_matrix::AbstractArray{<:Real}, transition_counts::AbstractMatrix{<:Real})
    (; forward_matrix, log_evidence) = posterior
    lattice = CartesianIndices(size(forward_matrix)[1:end-1])
    total = sum(count * log(prob) for (count, prob) in zip(transition_counts, model.transitions) if count > 0)
    for s in 2:length(model.states)-1, pos in lattice
        prob = exp(forward_matrix[pos, s] + backward_matrix[pos, s] - log_evidence)
        prob > 0 && (total += prob * column_logpdf(s, Tuple(pos - first(lattice))))
    end
    return total
end
