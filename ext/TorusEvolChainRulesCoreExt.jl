module TorusEvolChainRulesCoreExt

using TorusEvol, ChainRulesCore
import TorusEvol: AlignmentPosterior, AlignmentHMM, ColumnEmissions, RegimeColumnEmissions, log_evidence, posterior_marginals!, stardist_index

function ChainRulesCore.rrule(::typeof(log_evidence), model::AlignmentHMM, column_logpdf::ColumnEmissions, lengths::Tuple)
    posterior = AlignmentPosterior(model, column_logpdf, lengths)
    (; backward_matrix, transition_counts) = posterior_marginals!(similar(posterior.forward_matrix), posterior, column_logpdf)
    state_probabilities = exp.(posterior.forward_matrix .+ backward_matrix .- posterior.log_evidence)
    function log_evidence_pullback(Δ)
        Δtransitions = map((count, prob) -> count > 0 ? Δ * count / prob : zero(prob), transition_counts, model.transitions)
        return NoTangent(), Tangent{typeof(model)}(; transitions=Δtransitions),
               emissions_tangent(column_logpdf, Δ .* state_probabilities), NoTangent()
    end
    return posterior.log_evidence, log_evidence_pullback
end

function emissions_tangent(emissions::RegimeColumnEmissions, weights::AbstractArray)
    lattice = CartesianIndices(size(weights)[1:end-1])
    columns = map(enumerate(emissions.columns)) do (k, column)
        stardist = zero(column.stardist_logpdfs)
        statdist = [zero(logpdfs) for (_, logpdfs) in column.statdist_logpdfs]
        for pos in lattice
            weight = weights[pos, k + 1]
            weight > 0 || continue
            positions = Tuple(pos - first(lattice))
            stardist[stardist_index(column, positions)] += weight
            for (tangent, (d, _)) in zip(statdist, column.statdist_logpdfs)
                tangent[positions[d]] += weight
            end
        end
        Tangent{typeof(column)}(; stardist_logpdfs=stardist,
                                statdist_logpdfs=[Tangent{typeof(entry)}(NoTangent(), tangent)
                                                  for (entry, tangent) in zip(column.statdist_logpdfs, statdist)])
    end
    return Tangent{typeof(emissions)}(; columns)
end

end
