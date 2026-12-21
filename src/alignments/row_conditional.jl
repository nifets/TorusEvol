struct ConstrainedState{S<:AlignmentState} <: AlignmentState
    state::S
    row::Int # 1 for ancestor >= 2 for descendants
end

column(c::ConstrainedState) = (any(column(drop_row(c.state, c.row))), c.row != 1 && column(unobserved(c.state))[c.row])
num_rows(::Type{<:ConstrainedState}) = 2

const ConstrainedAlignmentHMM{S,T} = AlignmentHMM{ConstrainedState{S},T}

function ConstrainedAlignmentHMM(tkf, process, ts, alignment_path, row)
    projections = unique(filter(any ∘ column, [drop_row(state, row) for state in alignment_path]))
    predecessors = unique(link, [Start(); projections])
    observed_states = unique(reduce(vcat, (with_row(projection, process, ts, row, predecessors) for projection in projections)))
    states = unique([observed_states; row_only_states(process, ts, row, unique(link, [Start(); observed_states]))])
    (; starts, stays, ends, empty) = transition_probabilities(tkf, process, ts, states)
    transitions = [zero(empty) starts' empty
                   zeros(eltype(stays), length(states)) stays ends
                   zero(empty) zeros(eltype(stays), length(states))' zero(empty)]
    S = eltype(states)
    return ConstrainedAlignmentHMM{S,eltype(transitions)}(Union{Start,ConstrainedState{S},End}[Start(); ConstrainedState.(states, row); End()], transitions)
end

constrained_row(model::ConstrainedAlignmentHMM) = first(state.row for state in model.states if state isa ConstrainedState)

struct RowConditionalEmissions{P,S,E} <: ColumnEmissions{P}
    states::S
    row_emissions::E
end
RowConditionalEmissions{P}(states::S, row_emissions::E) where {P,S,E} = RowConditionalEmissions{P,S,E}(states, row_emissions)

Distributions.pdf(e::RowConditionalEmissions, s, (k, i)) = pdf(e.row_emissions, e.states[s], k, i)

function row_conditional!(table::AbstractArray{<:Any,3}, constrained::ConstrainedAlignmentHMM, alignment_path, row_emissions)
    row = constrained_row(constrained)
    model = marginal(constrained, (1, 2))
    states = [state isa ObservedState ? state.state.state : nothing for state in model.states]
    projections = [state === nothing ? nothing : drop_row(state, row) for state in states]
    observed_projections = filter(any ∘ column, [drop_row(state, row) for state in alignment_path])
    row_only = findall(projection -> projection !== nothing && !any(column(projection)), projections)
    groups = Dict(projection => findall(==(projection), projections) for projection in unique(observed_projections))
    possible_states_at = [[[1]; row_only], [[groups[projection]; row_only] for projection in observed_projections]...]
    return AlignmentPosterior!(table, model, RowConditionalEmissions{eltype(table)}(states, row_emissions),
                               possible_states_at, pos -> first(Tuple(pos)))
end

row_conditional(constrained::ConstrainedAlignmentHMM, alignment_path, row_emissions, sites::Integer) =
    row_conditional!(zeros(ULogarithmic{eltype(constrained.transitions)}, count(state -> any(column(drop_row(state, constrained_row(constrained)))), alignment_path) + 1,
                           sites + 1, count(state -> !silent(state, (1, 2)), constrained.states)),
                     constrained, alignment_path, row_emissions)
