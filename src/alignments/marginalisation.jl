struct ObservedState{S<:AlignmentState,N} <: AlignmentState
    state::S
    observed::NTuple{N,Int}
end
num_sequences(::Type{<:ObservedState{S,N}}) where {S,N} = N

column(o::ObservedState) = map(sequence -> column(o.state)[sequence], o.observed)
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

function marginalise(model::AlignmentHMM{S}, observed::NTuple{N,Int}) where {S,N}
    allunique(observed) && all(in(1:num_sequences(S)), observed) ||
        throw(ArgumentError("observed must be distinct sequence indices"))
    A, kept, hidden, exit_probs = silent_split(model, observed)
    kept_transitions = max.(A[kept, kept] + A[kept, hidden] * exit_probs, 0)
    states = [ObservedState(state, observed) for state in model.states[kept[2:end-1]]]
    return AlignmentHMM(states, kept_transitions[1,2:end-1], kept_transitions[2:end-1,2:end-1],
        kept_transitions[2:end-1, end], kept_transitions[1,end])
end

