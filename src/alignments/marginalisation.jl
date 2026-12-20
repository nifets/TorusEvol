struct ObservedState{S<:AlignmentState,N} <: AlignmentState
    state::S
    observed::NTuple{N,Int}
end
num_rows(::Type{<:ObservedState{S,N}}) where {S,N} = N

column(o::ObservedState) = map(sequence -> column(o.state)[sequence], o.observed)
drop_row(o::ObservedState, row) = drop_row(o.state, row)
unobserved(state) = state
unobserved(o::ObservedState) = o.state

silent(state, observed::NTuple{N,Int}) where {N} = !any(column(ObservedState(state, observed)))
silent(::Union{Start,End}, observed::NTuple{N,Int}) where {N} = false

function silent_split(model::AlignmentHMM, observed::NTuple{N,Int}) where {N}
    A = model.transitions
    kept = findall(state -> !silent(state, observed), model.states)
    hidden = findall(state -> silent(state, observed), model.states)
    # probability of transitioning from a hidden state to a kept state,
    # with 0 or more stops in other hidden states
    # A_HK + A_HH·A_HK + A_HH² + ... = (I+A_HH+A_HH²+...) = (I-A_HH)⁻¹·A_HK
    exit_probs = (I - A[hidden, hidden]) \ A[hidden, kept]
    return (; A, kept, hidden, exit_probs)
end

function marginal(model::AlignmentHMM{S}, observed::NTuple{N,Int}) where {S,N}
    allunique(observed) && all(in(1:num_rows(S)), observed) ||
        throw(ArgumentError("observed must be distinct row indices"))
    A, kept, hidden, exit_probs = silent_split(model, observed)
    kept_transitions = A[kept, kept]
    mul!(kept_transitions, A[kept, hidden], exit_probs, true, true)
    kept_transitions .= max.(kept_transitions, 0)
    states = ObservedState{S,N}[ObservedState(state, observed) for state in model.states[kept[2:end-1]]]
    return AlignmentHMM{ObservedState{S,N},eltype(kept_transitions)}(Union{Start,ObservedState{S,N},End}[Start(); states; End()], kept_transitions)
end

struct PathConditional{M<:AlignmentHMM,N,P<:AbstractVector{<:ObservedState},T<:Real} <: DiscreteDistribution{PathVariate}
    model::M
    observed::NTuple{N,Int}
    observed_path::P
    kept::Vector{Int}
    hidden::Vector{Int}
    exit_probs::Matrix{T}
    kept_transitions::Matrix{T}
end

PathConditional(model::AlignmentHMM, observed::NTuple{N,Int}, observed_path::AbstractVector{<:ObservedState}) where {N} =
    PathConditional(model, observed, observed_path, marginal(model, observed))

function PathConditional(model::AlignmentHMM, observed::NTuple{N,Int}, observed_path::AbstractVector{<:ObservedState}, marginal_model::AlignmentHMM) where {N}
    (; kept, hidden, exit_probs) = silent_split(model, observed)
    return PathConditional(model, observed, observed_path, kept, hidden, exit_probs, marginal_model.transitions)
end

state_indices(model::AlignmentHMM, path) =
    [1; Int[findfirst(==(state), model.states) for state in path]; length(model.states)]

kept_indices(d::PathConditional) = state_indices(d.model, [o.state for o in d.observed_path])

function silent_bridge(rng::AbstractRNG, d::PathConditional, from, to)
    A = d.model.transitions
    exit_to = d.exit_probs[:, findfirst(==(to), d.kept)]
    run, current = Int[], from
    while true
        weights = [A[current, to]; A[current, d.hidden] .* exit_to]
        choice = rand(rng, Categorical(weights ./ sum(weights)))
        choice == 1 && return run
        current = d.hidden[choice-1]
        push!(run, current)
    end
end

function Base.rand(rng::AbstractRNG, d::PathConditional{<:AlignmentHMM{S}}) where {S}
    indices = kept_indices(d)
    path_indices = mapreduce(((from, to),) -> [silent_bridge(rng, d, from, to); to], vcat,
                             zip(indices[1:end-1], indices[2:end]))
    return S[d.model.states[i] for i in path_indices[1:end-1]]
end

transition_logpdf(transitions, indices) =
    sum(log(transitions[from, to]) for (from, to) in zip(indices[1:end-1], indices[2:end]))

function Distributions.logpdf(d::PathConditional, path::AbstractVector{<:AlignmentState})
    indices = state_indices(d.model, path)
    kept_path = filter(in(d.kept), indices)
    kept_path == kept_indices(d) || return -Inf
    positions = [findfirst(==(s), d.kept) for s in kept_path]
    return transition_logpdf(d.model.transitions, indices) - transition_logpdf(d.kept_transitions, positions)
end
