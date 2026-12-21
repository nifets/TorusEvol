module TorusEvolChainRulesCoreExt

using TorusEvol, ChainRulesCore
import TorusEvol: AlignmentPosterior, AlignmentHMM, ColumnEmissions, RegimeColumnEmissions, log_evidence, posterior_marginals!, stardist_index

function ChainRulesCore.rrule(::typeof(log_evidence), model::AlignmentHMM, emissions::ColumnEmissions, lengths::Tuple)
    posterior = AlignmentPosterior(model, emissions, lengths)
    (; backward_matrix, transition_counts) = posterior_marginals!(similar(posterior.forward_matrix), posterior, emissions)
    state_probabilities = float.(posterior.forward_matrix .* backward_matrix ./ posterior.evidence)
    function log_evidence_pullback(Δ)
        Δtransitions = map((count, prob) -> count > 0 ? Δ * count / prob : zero(prob), transition_counts, model.transitions)
        return NoTangent(), Tangent{typeof(model)}(; transitions=Δtransitions),
               emissions_tangent(emissions, Δ .* state_probabilities), NoTangent()
    end
    return log_evidence(posterior), log_evidence_pullback
end

pdf_tangents(weights::AbstractArray, pdfs::AbstractArray) = map((weight, pdf) -> iszero(weight) ? zero(weight / pdf) : weight / pdf, weights, pdfs)

function emissions_tangent(emissions::RegimeColumnEmissions, weights::AbstractArray)
    lattice = CartesianIndices(size(weights)[1:end-1])
    columns = map(enumerate(emissions.columns)) do (k, column)
        stardist = zeros(size(column.stardist_pdfs))
        statdist = [zeros(length(pdfs)) for (_, pdfs) in column.statdist_pdfs]
        for pos in lattice
            weight = weights[pos, k + 1]
            weight > 0 || continue
            positions = Tuple(pos - first(lattice))
            stardist[stardist_index(column, positions)] += weight
            for (tangent, (d, _)) in zip(statdist, column.statdist_pdfs)
                tangent[positions[d]] += weight
            end
        end
        Tangent{typeof(column)}(; stardist_pdfs=pdf_tangents(stardist, column.stardist_pdfs),
                                statdist_pdfs=[Tangent{typeof(entry)}(NoTangent(), pdf_tangents(tangent, last(entry)))
                                               for (entry, tangent) in zip(column.statdist_pdfs, statdist)])
    end
    return Tangent{typeof(emissions)}(; columns)
end

end
